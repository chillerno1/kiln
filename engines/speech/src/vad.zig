//! GPU Voice Activity Detection (`speech_vad_frame_stats`) + Valley-Seeking Window Splitter
//! + Uniform NAX Batch Packer (`B = 64` windows).
const std = @import("std");
const core = @import("../../../core/root.zig");
const metal = core.metal;
const gemm = core.gemm;
const speech_abi = @import("speech_abi");
const mel = @import("mel.zig");

pub const frame_seconds: f64 = @as(f64, @floatFromInt(mel.hop_length)) / @as(f64, @floatFromInt(mel.sample_rate)); // 0.010 s

pub const SpeechSpan = struct {
    start_frame: u32,
    end_frame: u32, // exclusive

    pub fn numFrames(self: SpeechSpan) u32 {
        return self.end_frame - self.start_frame;
    }

    pub fn startSec(self: SpeechSpan) f64 {
        return @as(f64, @floatFromInt(self.start_frame)) * frame_seconds;
    }

    pub fn endSec(self: SpeechSpan) f64 {
        return @as(f64, @floatFromInt(self.end_frame)) * frame_seconds;
    }
};

pub const VadConfig = struct {
    min_speech_frames: u32 = 18,    // 180 ms
    min_silence_frames: u32 = 30,   // 300 ms hangover
    pad_frames: u32 = 10,           // 100 ms pre/post collar
    max_window_frames: u32 = 3000,  // 30.0 s max ASR encoder window
    min_split_search_frames: u32 = 2200, // search quiet breath valley in [22s..30s]
    energy_margin_db: f32 = 0.55,   // log10 units (~5.5 dB above noise floor)
    min_abs_voice_log10: f32 = -5.5, // absolute silence guard (-55 dBFS)
};

pub const GpuVad = struct {
    k_stats: metal.KernelId,
    n_mels: u32,

    pub fn init(ctx: metal.MetalCtx, n_mels: u32) !GpuVad {
        const k = try ctx.getKernel("speech_vad_frame_stats");
        try (try ctx.pipelineInfo(k)).checkGate(256, 32768);
        return .{ .k_stats = k, .n_mels = n_mels };
    }

    pub fn detect(
        self: *const GpuVad,
        allocator: std.mem.Allocator,
        ctx: metal.MetalCtx,
        mel_bf16_buf: *const metal.MetalBuf,
        num_frames: u32,
        cfg: VadConfig,
    ) !struct { spans: []SpeechSpan, gpu_ms: f64, active_speech_ratio: f64 } {
        if (num_frames == 0) {
            return .{ .spans = try allocator.alloc(SpeechSpan, 0), .gpu_ms = 0.0, .active_speech_ratio = 0.0 };
        }

        const stats_buf = try ctx.allocShared(@as(usize, num_frames) * @sizeOf([2]f32));
        defer stats_buf.deinit();

        // Voice band: ~120 Hz to ~3800 Hz in Slaney 80 or 128 mel scale.
        const lo_bin: u32 = if (self.n_mels >= 128) 4 else 3;
        const hi_bin: u32 = if (self.n_mels >= 128) 92 else 58;
        const p: speech_abi.SpeechVadParams = .{
            .num_frames = num_frames,
            .n_mels = self.n_mels,
            .voice_bin_lo = lo_bin,
            .voice_bin_hi = hi_bin,
        };

        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(mel_bf16_buf, 0, 0);
        ctx.setBuf(&stats_buf, 0, 1);
        ctx.setParams(speech_abi.SpeechVadParams, &p, 2);
        ctx.dispatchThreadgroups(
            self.k_stats,
            .{ std.math.divCeil(u32, num_frames, 256) catch unreachable, 1, 1 },
            .{ 256, 1, 1 },
        );
        const gpu_ms = try ctx.commitWait();

        const raw_stats = stats_buf.asSlice([2]f32)[0..num_frames];
        const spans = try segmentFromFrameStats(allocator, raw_stats, cfg);

        var active_frames: usize = 0;
        for (spans) |sp| active_frames += sp.numFrames();
        const ratio = @as(f64, @floatFromInt(active_frames)) / @as(f64, @floatFromInt(num_frames));
        return .{ .spans = spans, .gpu_ms = gpu_ms, .active_speech_ratio = ratio };
    }
};

/// Deterministic adaptive noise-floor + hangover hysteresis VAD + breath-valley window splitter.
pub fn segmentFromFrameStats(
    allocator: std.mem.Allocator,
    stats: []const [2]f32,
    cfg: VadConfig,
) ![]SpeechSpan {
    if (stats.len == 0) return allocator.alloc(SpeechSpan, 0);

    // Estimate 15th-percentile background noise floor (subsampled to <= 4096 points for O(1) cost).
    const step = @max(@as(usize, 1), stats.len / 4096);
    var sample_energies: std.ArrayList(f32) = .empty;
    defer sample_energies.deinit(allocator);

    var idx: usize = 0;
    while (idx < stats.len) : (idx += step) {
        try sample_energies.append(allocator, stats[idx][0]);
    }
    std.mem.sort(f32, sample_energies.items, {}, std.sort.asc(f32));
    const p15 = sample_energies.items[(sample_energies.items.len * 15) / 100];
    const p85 = sample_energies.items[(sample_energies.items.len * 85) / 100];

    // If dynamic range is flat and below absolute floor, entire clip is silence.
    if (p85 < cfg.min_abs_voice_log10 and (p85 - p15) < 0.25) {
        return allocator.alloc(SpeechSpan, 0);
    }
    const thresh = @max(cfg.min_abs_voice_log10, p15 + cfg.energy_margin_db);

    var raw_spans: std.ArrayList(SpeechSpan) = .empty;
    defer raw_spans.deinit(allocator);

    var in_speech = false;
    var speech_start: u32 = 0;
    var silence_run: u32 = 0;
    const total_frames: u32 = @intCast(stats.len);

    for (stats, 0..) |st, f_usize| {
        const f: u32 = @intCast(f_usize);
        const active = (st[0] >= thresh) or (st[0] >= thresh - 0.25 and st[1] >= 1.15);
        if (active) {
            if (!in_speech) {
                in_speech = true;
                speech_start = f;
            }
            silence_run = 0;
        } else if (in_speech) {
            silence_run += 1;
            if (silence_run >= cfg.min_silence_frames) {
                const speech_end = f + 1 - silence_run;
                if (speech_end > speech_start and (speech_end - speech_start) >= cfg.min_speech_frames) {
                    try raw_spans.append(allocator, .{
                        .start_frame = speech_start -| cfg.pad_frames,
                        .end_frame = @min(total_frames, speech_end + cfg.pad_frames),
                    });
                }
                in_speech = false;
                silence_run = 0;
            }
        }
    }
    if (in_speech) {
        const speech_end = total_frames -| silence_run;
        if (speech_end > speech_start and (speech_end - speech_start) >= cfg.min_speech_frames) {
            try raw_spans.append(allocator, .{
                .start_frame = speech_start -| cfg.pad_frames,
                .end_frame = @min(total_frames, speech_end + cfg.pad_frames),
            });
        }
    }

    // Coalesce overlapping padded collars and split spans exceeding `max_window_frames` at quietest valley.
    var out: std.ArrayList(SpeechSpan) = .empty;
    errdefer out.deinit(allocator);

    var i: usize = 0;
    while (i < raw_spans.items.len) {
        var cur = raw_spans.items[i];
        i += 1;
        while (i < raw_spans.items.len and raw_spans.items[i].start_frame <= cur.end_frame) {
            cur.end_frame = @max(cur.end_frame, raw_spans.items[i].end_frame);
            i += 1;
        }

        var cursor = cur.start_frame;
        while (cur.end_frame - cursor > cfg.max_window_frames) {
            const search_lo = cursor + @min(cfg.min_split_search_frames, cfg.max_window_frames / 2);
            const search_hi = cursor + cfg.max_window_frames;
            var best_cut = search_hi;
            var min_e: f32 = std.math.inf(f32);
            var s = search_lo;
            while (s < search_hi) : (s += 1) {
                if (stats[s][0] < min_e) {
                    min_e = stats[s][0];
                    best_cut = s;
                }
            }
            try out.append(allocator, .{ .start_frame = cursor, .end_frame = best_cut });
            cursor = best_cut;
        }
        if (cur.end_frame > cursor) {
            try out.append(allocator, .{ .start_frame = cursor, .end_frame = cur.end_frame });
        }
    }

    return out.toOwnedSlice(allocator);
}

pub const PackedBatch = struct {
    batch_size: u32,
    window_frames: u32, // Padded uniform frame length across batch (multiple of 8 for 8x subsampling)
    n_mels: u32,
    mel_bf16: metal.MetalBuf, // [batch_size, window_frames, n_mels] BF16
    spans: []SpeechSpan,      // Slice view into caller's spans for this batch

    pub fn deinit(self: *PackedBatch) void {
        self.mel_bf16.deinit();
        self.* = undefined;
    }
};

/// Packs up to `max_batch` VAD speech spans into a contiguous `[B, T_win, n_mels]` BF16 buffer
/// so all `B` speech segments execute simultaneously on Metal 4.0 NAX `matmul2d` tensor cores.
pub fn packBatchWindowBf16(
    ctx: metal.MetalCtx,
    full_mel_bf16: []const u16,
    n_mels: u32,
    spans_slice: []SpeechSpan,
) !PackedBatch {
    std.debug.assert(spans_slice.len > 0);
    var max_f: u32 = 8;
    for (spans_slice) |sp| max_f = @max(max_f, sp.numFrames());
    // Align window_frames up to multiple of 8 (required by FastConformer 8x subsampling & Whisper 2x).
    const win_frames: u32 = ((max_f + 7) / 8) * 8;
    const b_sz: u32 = @intCast(spans_slice.len);
    const total_elems = @as(usize, b_sz) * win_frames * n_mels;

    const buf = try ctx.allocShared(total_elems * @sizeOf(u16));
    errdefer buf.deinit();
    const dst = buf.asSlice(u16)[0..total_elems];
    const pad_val = gemm.f32ToBf16(-10.0); // log10(1e-10) silence floor
    @memset(dst, pad_val);

    for (spans_slice, 0..) |sp, bi| {
        const len_f = sp.numFrames();
        const src_off = @as(usize, sp.start_frame) * n_mels;
        const dst_off = bi * @as(usize, win_frames) * n_mels;
        const copy_elems = @as(usize, len_f) * n_mels;
        @memcpy(dst[dst_off .. dst_off + copy_elems], full_mel_bf16[src_off .. src_off + copy_elems]);
    }

    return .{
        .batch_size = b_sz,
        .window_frames = win_frames,
        .n_mels = n_mels,
        .mel_bf16 = buf,
        .spans = spans_slice,
    };
}
