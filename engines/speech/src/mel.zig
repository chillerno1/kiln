//! Shared GPU STFT + Slaney Log-Mel Spectrogram Frontend (`80` and `128` Mel bins).
//! Feeds both `parakeet-tdt-0.6b-v3` (128 mels) and `whisper-large-v3-turbo` (128 mels).
//! Includes both Rung 0 (2-pass unfused HBM STFT + dense Mel) and Rung 1 (single-dispatch
//! threadgroup Radix-2 512-pt FFT in SRAM + sparse Mel) plus an IEEE-754 `f64` reference for Gate 1.
const std = @import("std");
const core = @import("../../../core/root.zig");
const metal = core.metal;
const gemm = core.gemm;
const speech_abi = @import("speech_abi");

pub const sample_rate: u32 = 16_000;
pub const win_length: u32 = 400; // 25 ms @ 16 kHz
pub const hop_length: u32 = 160; // 10 ms @ 16 kHz
pub const n_fft: u32 = 512;      // Radix-2 FFT size (400-sample Hann zero-padded to 512)
pub const n_freq: u32 = n_fft / 2 + 1; // 257
pub const default_log_floor: f32 = 1e-10;

/// Slaneypiecewise linear-below-1kHz / log-above-1kHz Hz -> Mel scale (`librosa` / Whisper / NeMo default).
pub fn hzToMelSlaney(hz: f64) f64 {
    const f_sp = 200.0 / 3.0;
    const min_log_hz = 1000.0;
    const min_log_mel = min_log_hz / f_sp; // 15.0
    const logstep = @log(6.4) / 27.0;
    if (hz < min_log_hz) return hz / f_sp;
    return min_log_mel + @log(hz / min_log_hz) / logstep;
}

pub fn melToHzSlaney(mel: f64) f64 {
    const f_sp = 200.0 / 3.0;
    const min_log_hz = 1000.0;
    const min_log_mel = min_log_hz / f_sp;
    const logstep = @log(6.4) / 27.0;
    if (mel < min_log_mel) return f_sp * mel;
    return min_log_hz * @exp(logstep * (mel - min_log_mel));
}

pub fn frameCountForSamples(num_samples: usize) u32 {
    if (num_samples == 0) return 0;
    return @intCast(num_samples / hop_length + 1);
}

pub const FilterbankTables = struct {
    n_mels: u32,
    hann: [win_length]f32,
    dense_weights: []f32, // [n_mels * n_freq]
    sparse_filters: []speech_abi.SpeechSparseMelFilter, // [n_mels]
    sparse_weights: []f32,

    pub fn init(allocator: std.mem.Allocator, n_mels: u32) !FilterbankTables {
        std.debug.assert(n_mels == 80 or n_mels == 128);
        var hann: [win_length]f32 = undefined;
        for (0..win_length) |i| {
            const phase = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(win_length));
            hann[i] = @floatCast(0.5 - 0.5 * @cos(phase));
        }

        const dense = try allocator.alloc(f32, @as(usize, n_mels) * n_freq);
        errdefer allocator.free(dense);
        @memset(dense, 0.0);

        const mel_min = hzToMelSlaney(0.0);
        const mel_max = hzToMelSlaney(@as(f64, @floatFromInt(sample_rate)) * 0.5);
        var mel_pts = try allocator.alloc(f64, n_mels + 2);
        defer allocator.free(mel_pts);
        var hz_pts = try allocator.alloc(f64, n_mels + 2);
        defer allocator.free(hz_pts);

        for (0..(n_mels + 2)) |i| {
            const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_mels + 1));
            mel_pts[i] = mel_min + frac * (mel_max - mel_min);
            hz_pts[i] = melToHzSlaney(mel_pts[i]);
        }

        const sparse_filters = try allocator.alloc(speech_abi.SpeechSparseMelFilter, n_mels);
        errdefer allocator.free(sparse_filters);
        var sparse_list: std.ArrayList(f32) = .empty;
        errdefer sparse_list.deinit(allocator);

        for (0..n_mels) |m| {
            const f_left = hz_pts[m];
            const f_center = hz_pts[m + 1];
            const f_right = hz_pts[m + 2];
            const enorm = 2.0 / (f_right - f_left);

            var first_nz: ?u32 = null;
            var last_nz: u32 = 0;

            for (0..n_freq) |b| {
                const freq = @as(f64, @floatFromInt(b * sample_rate)) / @as(f64, @floatFromInt(n_fft));
                const lower = (freq - f_left) / @max(f_center - f_left, 1e-12);
                const upper = (f_right - freq) / @max(f_right - f_center, 1e-12);
                const w = @max(0.0, @min(lower, upper)) * enorm;
                const wf: f32 = @floatCast(w);
                dense[m * n_freq + b] = wf;
                if (wf > 0.0) {
                    if (first_nz == null) first_nz = @intCast(b);
                    last_nz = @intCast(b);
                }
            }

            if (first_nz) |s_bin| {
                const cnt = last_nz - s_bin + 1;
                const w_off: u32 = @intCast(sparse_list.items.len);
                for (s_bin..(last_nz + 1)) |b| {
                    try sparse_list.append(allocator, dense[m * n_freq + b]);
                }
                sparse_filters[m] = .{
                    .start_bin = s_bin,
                    .count = cnt,
                    .weight_offset = w_off,
                    ._pad0 = 0,
                };
            } else {
                sparse_filters[m] = .{ .start_bin = 0, .count = 0, .weight_offset = 0, ._pad0 = 0 };
            }
        }

        return .{
            .n_mels = n_mels,
            .hann = hann,
            .dense_weights = dense,
            .sparse_filters = sparse_filters,
            .sparse_weights = try sparse_list.toOwnedSlice(allocator),
        };
    }

    pub fn deinit(self: *FilterbankTables, allocator: std.mem.Allocator) void {
        allocator.free(self.dense_weights);
        allocator.free(self.sparse_filters);
        allocator.free(self.sparse_weights);
        self.* = undefined;
    }
};

pub const GpuMelFrontend = struct {
    n_mels: u32,
    k_unfused_stft: metal.KernelId,
    k_unfused_mel: metal.KernelId,
    k_fused_bf16: metal.KernelId,
    k_fused_f32: metal.KernelId,
    hann_buf: metal.MetalBuf,
    dense_buf: metal.MetalBuf,
    sparse_filters_buf: metal.MetalBuf,
    sparse_weights_buf: metal.MetalBuf,

    pub fn init(allocator: std.mem.Allocator, ctx: metal.MetalCtx, n_mels: u32) !GpuMelFrontend {
        var tables = try FilterbankTables.init(allocator, n_mels);
        defer tables.deinit(allocator);

        const k_unfused_stft = try ctx.getKernel("speech_stft_power_unfused_f32");
        const k_unfused_mel = try ctx.getKernel("speech_mel_dense_log10_bf16");
        const k_fused_bf16 = try ctx.getKernel("speech_fused_stft_logmel_bf16");
        const k_fused_f32 = try ctx.getKernel("speech_fused_stft_logmel_f32");

        // Enforce static Metal 4.0 PipelineInfo resource gates (`kb/SKILL.md` Rule 2.1).
        try (try ctx.pipelineInfo(k_unfused_stft)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k_unfused_mel)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k_fused_bf16)).checkGate(256, 32768);
        try (try ctx.pipelineInfo(k_fused_f32)).checkGate(256, 32768);

        const hann_buf = try ctx.allocShared(tables.hann.len * @sizeOf(f32));
        errdefer hann_buf.deinit();
        @memcpy(hann_buf.asSlice(f32)[0..tables.hann.len], &tables.hann);

        const dense_buf = try ctx.allocShared(tables.dense_weights.len * @sizeOf(f32));
        errdefer dense_buf.deinit();
        @memcpy(dense_buf.asSlice(f32)[0..tables.dense_weights.len], tables.dense_weights);

        const sf_bytes = std.mem.sliceAsBytes(tables.sparse_filters);
        const sparse_filters_buf = try ctx.allocShared(sf_bytes.len);
        errdefer sparse_filters_buf.deinit();
        @memcpy(sparse_filters_buf.bytes()[0..sf_bytes.len], sf_bytes);

        const sparse_weights_buf = try ctx.allocShared(@max(tables.sparse_weights.len, 1) * @sizeOf(f32));
        errdefer sparse_weights_buf.deinit();
        if (tables.sparse_weights.len > 0) {
            @memcpy(sparse_weights_buf.asSlice(f32)[0..tables.sparse_weights.len], tables.sparse_weights);
        }

        return .{
            .n_mels = n_mels,
            .k_unfused_stft = k_unfused_stft,
            .k_unfused_mel = k_unfused_mel,
            .k_fused_bf16 = k_fused_bf16,
            .k_fused_f32 = k_fused_f32,
            .hann_buf = hann_buf,
            .dense_buf = dense_buf,
            .sparse_filters_buf = sparse_filters_buf,
            .sparse_weights_buf = sparse_weights_buf,
        };
    }

    pub fn deinit(self: *GpuMelFrontend) void {
        self.hann_buf.deinit();
        self.dense_buf.deinit();
        self.sparse_filters_buf.deinit();
        self.sparse_weights_buf.deinit();
        self.* = undefined;
    }

    pub fn paramsFor(self: *const GpuMelFrontend, num_samples: usize) speech_abi.SpeechStftMelParams {
        return .{
            .num_samples = @intCast(num_samples),
            .num_frames = frameCountForSamples(num_samples),
            .win_length = win_length,
            .hop_length = hop_length,
            .n_fft = n_fft,
            .n_freq = n_freq,
            .n_mels = self.n_mels,
            .log_floor = default_log_floor,
        };
    }

    /// Encodes Rung 1 single-dispatch fused in-SRAM Radix-2 FFT + Sparse Slaney Log-Mel (BF16)
    /// into an already-open `MTLComputeCommandEncoder`.
    pub fn encodeFusedBf16(
        self: *const GpuMelFrontend,
        ctx: metal.MetalCtx,
        pcm_buf: *const metal.MetalBuf,
        mel_out_bf16: *const metal.MetalBuf,
        num_samples: usize,
    ) void {
        const p = self.paramsFor(num_samples);
        if (p.num_frames == 0) return;
        ctx.setBuf(pcm_buf, 0, 0);
        ctx.setBuf(&self.hann_buf, 0, 1);
        ctx.setBuf(&self.sparse_filters_buf, 0, 2);
        ctx.setBuf(&self.sparse_weights_buf, 0, 3);
        ctx.setBuf(mel_out_bf16, 0, 4);
        ctx.setParams(speech_abi.SpeechStftMelParams, &p, 5);
        ctx.dispatchThreadgroups(self.k_fused_bf16, .{ p.num_frames, 1, 1 }, .{ 256, 1, 1 });
    }

    /// Runs Rung 1 fused STFT + Log-Mel (`BF16`) synchronously and returns hardware GPU ms.
    pub fn runFusedBf16(
        self: *const GpuMelFrontend,
        ctx: metal.MetalCtx,
        pcm_buf: *const metal.MetalBuf,
        mel_out_bf16: *const metal.MetalBuf,
        num_samples: usize,
    ) !f64 {
        try ctx.begin(false);
        errdefer ctx.discard();
        self.encodeFusedBf16(ctx, pcm_buf, mel_out_bf16, num_samples);
        return ctx.commitWait();
    }

    /// Runs Rung 1 fused STFT + Log-Mel (`F32`) synchronously for high-precision parity testing.
    pub fn runFusedF32(
        self: *const GpuMelFrontend,
        ctx: metal.MetalCtx,
        pcm_buf: *const metal.MetalBuf,
        mel_out_f32: *const metal.MetalBuf,
        num_samples: usize,
    ) !f64 {
        const p = self.paramsFor(num_samples);
        try ctx.begin(false);
        errdefer ctx.discard();
        if (p.num_frames > 0) {
            ctx.setBuf(pcm_buf, 0, 0);
            ctx.setBuf(&self.hann_buf, 0, 1);
            ctx.setBuf(&self.sparse_filters_buf, 0, 2);
            ctx.setBuf(&self.sparse_weights_buf, 0, 3);
            ctx.setBuf(mel_out_f32, 0, 4);
            ctx.setParams(speech_abi.SpeechStftMelParams, &p, 5);
            ctx.dispatchThreadgroups(self.k_fused_f32, .{ p.num_frames, 1, 1 }, .{ 256, 1, 1 });
        }
        return ctx.commitWait();
    }

    /// Runs Rung 0 unfused 2-pass STFT power to HBM `[T, 257]` + dense Mel projection (`BF16`)
    /// as the control arm for `pairedAbba` hill-climbing.
    pub fn runUnfusedControlBf16(
        self: *const GpuMelFrontend,
        ctx: metal.MetalCtx,
        pcm_buf: *const metal.MetalBuf,
        power_scratch_f32: *const metal.MetalBuf,
        mel_out_bf16: *const metal.MetalBuf,
        num_samples: usize,
    ) !f64 {
        const p = self.paramsFor(num_samples);
        try ctx.begin(false);
        errdefer ctx.discard();
        if (p.num_frames > 0) {
            ctx.setBuf(pcm_buf, 0, 0);
            ctx.setBuf(&self.hann_buf, 0, 1);
            ctx.setBuf(power_scratch_f32, 0, 2);
            ctx.setParams(speech_abi.SpeechStftMelParams, &p, 3);
            ctx.dispatchThreadgroups(
                self.k_unfused_stft,
                .{ std.math.divCeil(u32, p.n_freq, 32) catch unreachable, std.math.divCeil(u32, p.num_frames, 4) catch unreachable, 1 },
                .{ 32, 4, 1 },
            );

            ctx.setBuf(power_scratch_f32, 0, 0);
            ctx.setBuf(&self.dense_buf, 0, 1);
            ctx.setBuf(mel_out_bf16, 0, 2);
            ctx.setParams(speech_abi.SpeechStftMelParams, &p, 3);
            ctx.dispatchThreadgroups(
                self.k_unfused_mel,
                .{ std.math.divCeil(u32, p.n_mels, 32) catch unreachable, std.math.divCeil(u32, p.num_frames, 4) catch unreachable, 1 },
                .{ 32, 4, 1 },
            );
        }
        return ctx.commitWait();
    }
};

fn reflectIndex(idx_in: isize, n_in: usize) usize {
    if (n_in <= 1) return 0;
    const n: isize = @intCast(n_in);
    var idx = idx_in;
    if (idx < 0) idx = -idx;
    if (idx >= n) idx = 2 * n - 2 - idx;
    return @intCast(std.math.clamp(idx, 0, n - 1));
}

/// Exact IEEE-754 double-precision CPU reference STFT + Slaney Log-Mel for Gate 1 verification.
pub fn cpuReferenceLogMel(
    allocator: std.mem.Allocator,
    pcm: []const f32,
    n_mels: u32,
) ![]f32 {
    var tables = try FilterbankTables.init(allocator, n_mels);
    defer tables.deinit(allocator);

    const n_frames = frameCountForSamples(pcm.len);
    const out = try allocator.alloc(f32, @as(usize, n_frames) * n_mels);
    errdefer allocator.free(out);

    var power: [n_freq]f64 = undefined;
    const half_win: isize = @intCast(win_length / 2);

    for (0..n_frames) |f| {
        const center: isize = @intCast(f * hop_length);
        for (0..n_freq) |b| {
            var re: f64 = 0.0;
            var im: f64 = 0.0;
            const omega = -2.0 * std.math.pi * @as(f64, @floatFromInt(b)) / @as(f64, @floatFromInt(n_fft));
            for (0..win_length) |j| {
                const s_idx = reflectIndex(center + @as(isize, @intCast(j)) - half_win, pcm.len);
                const x = @as(f64, pcm[s_idx]) * @as(f64, tables.hann[j]);
                const ang = omega * @as(f64, @floatFromInt(j));
                re += x * @cos(ang);
                im += x * @sin(ang);
            }
            power[b] = re * re + im * im;
        }
        for (0..n_mels) |m| {
            var acc: f64 = 0.0;
            for (0..n_freq) |b| {
                acc += power[b] * @as(f64, tables.dense_weights[m * n_freq + b]);
            }
            const clamped = @max(acc, @as(f64, default_log_floor));
            out[f * n_mels + m] = @floatCast(@log10(clamped));
        }
    }
    return out;
}

pub fn cosineSimilarityF32(a: []const f32, b: []const f32) f64 {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const xf: f64 = x;
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na <= 0.0 or nb <= 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

pub fn cosineSimilarityBf16VsF32(a_bf16: []const u16, b_f32: []const f32) f64 {
    std.debug.assert(a_bf16.len == b_f32.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a_bf16, b_f32) |xb, y| {
        const xf: f64 = gemm.bf16ToF32(xb);
        const yf: f64 = y;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if (na <= 0.0 or nb <= 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}
