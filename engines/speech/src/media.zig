//! Zero-copy Apple Silicon UMA media decoder (`AVAssetReader` + `AudioToolbox` + fast in-memory WAV).
//! Decodes `.mp4`, `.mov`, `.m4a`, `.mp3`, `.aac`, `.flac`, and `.wav` directly into a
//! `16,384`-byte page-aligned 16 kHz mono `f32` buffer ready for `MetalCtx.wrapNoCopy`.
const std = @import("std");
const core = @import("../../../core/root.zig");
const metal = core.metal;

pub const target_sample_rate: u32 = 16_000;
pub const apple_page_bytes: usize = 16_384;

const CDecodedAudio = extern struct {
    page_aligned_samples: ?[*]f32,
    num_samples: usize,
    aligned_byte_len: usize,
    source_sample_rate: u32,
    source_channels: u32,
    duration_seconds: f64,
};

extern "c" fn kiln_media_decode_16k_mono(
    file_path: [*:0]const u8,
    out: *CDecodedAudio,
    err_buf: [*]u8,
    err_buf_cap: usize,
) bool;

extern "c" fn kiln_media_free_audio(audio: *CDecodedAudio) void;

extern "c" fn kiln_media_write_aac_m4a(
    file_path: [*:0]const u8,
    samples_16k: [*]const f32,
    num_samples: usize,
    err_buf: [*]u8,
    err_buf_cap: usize,
) bool;

pub fn roundUpPage(n: usize) usize {
    if (n == 0) return apple_page_bytes;
    const rem = n % apple_page_bytes;
    return if (rem == 0) n else n + (apple_page_bytes - rem);
}

pub const DecodedMedia = struct {
    raw_ptr: [*]align(apple_page_bytes) u8,
    num_samples: usize,
    aligned_byte_len: usize,
    source_sample_rate: u32,
    source_channels: u32,
    duration_seconds: f64,

    pub fn allocPageAlignedSamples(num_samples: usize, src_rate: u32, src_ch: u32) !DecodedMedia {
        const needed = try std.math.mul(usize, num_samples, @sizeOf(f32));
        const aligned_len = roundUpPage(needed);
        var mem: ?*anyopaque = null;
        if (std.c.posix_memalign(&mem, apple_page_bytes, aligned_len) != 0 or mem == null) {
            return error.OutOfMemory;
        }
        const ptr: [*]align(apple_page_bytes) u8 = @ptrCast(@alignCast(mem.?));
        @memset(ptr[0..aligned_len], 0);
        return .{
            .raw_ptr = ptr,
            .num_samples = num_samples,
            .aligned_byte_len = aligned_len,
            .source_sample_rate = src_rate,
            .source_channels = src_ch,
            .duration_seconds = @as(f64, @floatFromInt(num_samples)) / @as(f64, @floatFromInt(target_sample_rate)),
        };
    }

    pub fn deinit(self: *DecodedMedia) void {
        std.c.free(self.raw_ptr);
        self.* = undefined;
    }

    pub fn samplesMut(self: *DecodedMedia) []f32 {
        const fptr: [*]f32 = @ptrCast(@alignCast(self.raw_ptr));
        return fptr[0..self.num_samples];
    }

    pub fn samples(self: *const DecodedMedia) []const f32 {
        const fptr: [*]const f32 = @ptrCast(@alignCast(self.raw_ptr));
        return fptr[0..self.num_samples];
    }

    pub fn alignedBytes(self: *const DecodedMedia) []u8 {
        return self.raw_ptr[0..self.aligned_byte_len];
    }

    /// Maps the decoded 16 kHz PCM buffer into Metal Unified Memory with zero copies.
    /// Caller must keep `DecodedMedia` alive until GPU execution finishes and `MetalBuf.deinit()` runs.
    pub fn wrapMetalNoCopy(self: *const DecodedMedia, ctx: metal.MetalCtx) !metal.MetalBuf {
        return ctx.wrapNoCopy(self.alignedBytes());
    }
};

fn dupeZStr(allocator: std.mem.Allocator, s: []const u8) ![:0]u8 {
    const buf = try allocator.allocSentinel(u8, s.len, 0);
    @memcpy(buf[0..s.len], s);
    return buf;
}

/// Decodes any local video or audio file (`.mp4`, `.mov`, `.m4a`, `.mp3`, `.wav`, `.aac`, `.flac`)
/// via macOS `AVAssetReader` + `AudioToolbox` directly into a 16 KiB-aligned 16 kHz mono buffer.
pub fn decodeMediaFile(allocator: std.mem.Allocator, file_path: []const u8) !DecodedMedia {
    const path_z = try dupeZStr(allocator, file_path);
    defer allocator.free(path_z);

    var c_out: CDecodedAudio = std.mem.zeroes(CDecodedAudio);
    var err_buf: [512]u8 = @splat(0);
    if (!kiln_media_decode_16k_mono(path_z.ptr, &c_out, &err_buf, err_buf.len)) {
        return error.MediaDecodeFailed;
    }
    const raw = c_out.page_aligned_samples orelse return error.MediaDecodeFailed;
    if (c_out.aligned_byte_len == 0 or (c_out.aligned_byte_len % apple_page_bytes) != 0) {
        kiln_media_free_audio(&c_out);
        return error.UnalignedMediaBuffer;
    }
    return .{
        .raw_ptr = @ptrCast(@alignCast(raw)),
        .num_samples = c_out.num_samples,
        .aligned_byte_len = c_out.aligned_byte_len,
        .source_sample_rate = c_out.source_sample_rate,
        .source_channels = c_out.source_channels,
        .duration_seconds = c_out.duration_seconds,
    };
}

/// Writes an MPEG-4 AAC `.m4a` container from 16 kHz mono float32 samples using `AVAssetWriter`.
pub fn writeAacM4aFile(allocator: std.mem.Allocator, file_path: []const u8, samples_16k: []const f32) !void {
    const path_z = try dupeZStr(allocator, file_path);
    defer allocator.free(path_z);

    var err_buf: [512]u8 = @splat(0);
    const dummy: [1]f32 = .{0.0};
    const ptr = if (samples_16k.len > 0) samples_16k.ptr else &dummy;
    if (!kiln_media_write_aac_m4a(path_z.ptr, ptr, samples_16k.len, &err_buf, err_buf.len)) {
        return error.MediaEncodeFailed;
    }
}

/// Pure-Zig in-memory RIFF WAV decoder (PCM16 or IEEE Float32, 1..8 channels, arbitrary sample rate)
/// downmixing + resampling directly into a 16 KiB-aligned 16 kHz mono buffer without touching disk.
pub fn decodeWavBytes16kMono(bytes: []const u8) !DecodedMedia {
    if (bytes.len < 44 or !std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..12], "WAVE")) {
        return error.InvalidWavHeader;
    }
    const riff_end = @min(bytes.len, @as(usize, std.mem.readInt(u32, bytes[4..8], .little)) + 8);
    var fmt_chunk: ?[]const u8 = null;
    var data_chunk: ?[]const u8 = null;
    var off: usize = 12;
    while (off + 8 <= riff_end) {
        const tag = bytes[off..][0..4];
        const sz: usize = std.mem.readInt(u32, bytes[off + 4 ..][0..4], .little);
        off += 8;
        if (off + sz > riff_end) break;
        if (std.mem.eql(u8, tag, "fmt ") and fmt_chunk == null) fmt_chunk = bytes[off .. off + sz];
        if (std.mem.eql(u8, tag, "data") and data_chunk == null) data_chunk = bytes[off .. off + sz];
        off += sz + (sz & 1);
    }

    const fmt = fmt_chunk orelse return error.MissingWavFmt;
    const pcm = data_chunk orelse return error.MissingWavData;
    if (fmt.len < 16) return error.InvalidWavFmt;

    const audio_fmt = std.mem.readInt(u16, fmt[0..2], .little); // 1 = PCM, 3 = IEEE float
    const channels = std.mem.readInt(u16, fmt[2..4], .little);
    const sample_rate = std.mem.readInt(u32, fmt[4..8], .little);
    const bits_per_sample = std.mem.readInt(u16, fmt[14..16], .little);

    if (channels == 0 or channels > 8 or sample_rate == 0) return error.UnsupportedWavLayout;
    const bytes_per_sample: usize = switch (audio_fmt) {
        1 => if (bits_per_sample == 16) 2 else if (bits_per_sample == 24) 3 else return error.UnsupportedWavBitDepth,
        3 => if (bits_per_sample == 32) 4 else return error.UnsupportedWavBitDepth,
        else => return error.UnsupportedWavEncoding,
    };

    const frame_stride = @as(usize, channels) * bytes_per_sample;
    const in_frames = pcm.len / frame_stride;
    if (in_frames == 0) return DecodedMedia.allocPageAlignedSamples(0, sample_rate, channels);

    const readMonoFrame = struct {
        fn get(buf: []const u8, frame: usize, chs: u16, bps: usize, afmt: u16) f32 {
            const base = frame * @as(usize, chs) * bps;
            var sum: f32 = 0.0;
            for (0..chs) |c| {
                const p = base + c * bps;
                const v: f32 = if (afmt == 3)
                    @bitCast(std.mem.readInt(u32, buf[p..][0..4], .little))
                else if (bps == 2)
                    @as(f32, @floatFromInt(std.mem.readInt(i16, buf[p..][0..2], .little))) / 32768.0
                else blk: {
                    const b0: i32 = buf[p];
                    const b1: i32 = buf[p + 1];
                    const b2: i32 = @as(i8, @bitCast(buf[p + 2]));
                    const s24: i32 = b0 | (b1 << 8) | (b2 << 16);
                    break :blk @as(f32, @floatFromInt(s24)) / 8388608.0;
                };
                sum += v;
            }
            return sum / @as(f32, @floatFromInt(chs));
        }
    }.get;

    if (sample_rate == target_sample_rate) {
        var out = try DecodedMedia.allocPageAlignedSamples(in_frames, sample_rate, channels);
        errdefer out.deinit();
        const dst = out.samplesMut();
        for (0..in_frames) |f| {
            dst[f] = readMonoFrame(pcm, f, channels, bytes_per_sample, audio_fmt);
        }
        return out;
    }

    const ratio = @as(f64, @floatFromInt(sample_rate)) / @as(f64, @floatFromInt(target_sample_rate));
    const out_frames: usize = @max(1, @as(usize, @intFromFloat(@floor(@as(f64, @floatFromInt(in_frames)) / ratio))));
    var out = try DecodedMedia.allocPageAlignedSamples(out_frames, sample_rate, channels);
    errdefer out.deinit();
    const dst = out.samplesMut();

    for (0..out_frames) |of| {
        const src_pos = @as(f64, @floatFromInt(of)) * ratio;
        const idx0: usize = @min(in_frames - 1, @as(usize, @intFromFloat(@floor(src_pos))));
        const idx1: usize = @min(in_frames - 1, idx0 + 1);
        const frac: f32 = @floatCast(src_pos - @floor(src_pos));
        const s0 = readMonoFrame(pcm, idx0, channels, bytes_per_sample, audio_fmt);
        const s1 = readMonoFrame(pcm, idx1, channels, bytes_per_sample, audio_fmt);
        dst[of] = s0 + frac * (s1 - s0);
    }
    return out;
}

/// Computes the streaming SHA-256 hex digest of a media file on disk for `source.json` provenance.
pub fn sha256FileHex(io: std.Io, file_path: []const u8) ![64]u8 {
    var file = try std.Io.Dir.cwd().openFile(io, file_path, .{});
    defer file.close(io);

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var read_buf: [65536]u8 = undefined;
    var rdr = file.reader(io, &read_buf);
    while (true) {
        const chunk = rdr.interface.take(4096) catch |err| switch (err) {
            error.EndOfStream => {
                const rem = rdr.interface.buffered();
                if (rem.len > 0) {
                    hasher.update(rem);
                    rdr.interface.toss(rem.len);
                }
                break;
            },
            else => return err,
        };
        hasher.update(chunk);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return std.fmt.bytesToHex(digest, .lower);
}
