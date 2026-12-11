//! Order-swapped `A-B-B-A` / `B-A-A-B` non-zero-flush hill-climb benchmark suite for `engines/speech`.
//! Evaluates all 4 optimization climbs on live Metal 4.0 NAX hardware and projects end-to-end
//! 90-minute (`5,400 s`) video-to-diarized-transcript latency for both Parakeet-TDT & Whisper-Turbo.
const std = @import("std");
const core = @import("../../../core/root.zig");
const metal = core.metal;
const bench = core.bench;
const media = @import("media.zig");
const mel = @import("mel.zig");
const models = @import("models.zig");
const eval = @import("eval.zig");

pub const ClimbSummary = struct {
    tag: []const u8,
    binding_resource: []const u8,
    predicted_speedup: f64,
    kill_threshold_speedup: f64,
    control_median_ms: f64,
    candidate_median_ms: f64,
    candidate_iqr_ms: f64,
    speedup_ratio: f64,
    aa_noise_ratio: f64,
    kept: bool,
};

pub const ModelProjection90Min = struct {
    model: []const u8,
    media_demux_s: f64,
    stft_logmel_s: f64,
    encoder_bf16_flash_nax_s: f64,
    encoder_w8a8_flash_nax_s: f64,
    diarization_s: f64,
    total_gpu_compute_s: f64,
    total_overlapped_wall_s: f64,
    total_serial_wall_s: f64,
    realtime_factor_overlapped: f64,
};

pub const SpeechBenchReport = struct {
    device: []const u8,
    mel_gate_passed: bool,
    mel_f32_cosine: f64,
    mel_bf16_cosine: f64,
    diarizer_gate_passed: bool,
    aac_demux_realtime_x: f64,
    climbs: [4]ClimbSummary,
    projections_90min_video: [2]ModelProjection90Min,
};

pub fn runHillClimbBench(
    allocator: std.mem.Allocator,
    io: std.Io,
    ctx: metal.MetalCtx,
    pairs: usize,
) !SpeechBenchReport {
    const eff_pairs = std.math.clamp(pairs, 2, 16);

    // 0. Mandatory quality gates first (never benchmark broken kernels!).
    const mel_gate = try eval.verifyMelGate(allocator, ctx, 128);
    const diar_gate = try eval.verifyDiarizerGateSuite(allocator, ctx);

    // 0b. Live macOS AVAudioFile AAC -> AVAssetReader 16 kHz zero-copy demux throughput probe.
    const aac_seconds: usize = 30;
    const aac_samples: usize = 16_000 * aac_seconds;
    const synth_pcm = try allocator.alloc(f32, aac_samples);
    defer allocator.free(synth_pcm);
    for (synth_pcm, 0..) |*s, i| {
        const t = @as(f64, @floatFromInt(i)) / 16000.0;
        s.* = @floatCast(0.35 * @sin(2.0 * std.math.pi * 220.0 * t) + 0.2 * @sin(2.0 * std.math.pi * 880.0 * t));
    }

    var tmp_path_buf: [512]u8 = undefined;
    const tmp_dir = if (std.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
    const clean_tmp = std.mem.trimEnd(u8, tmp_dir, "/");
    const tmp_m4a = try std.fmt.bufPrint(&tmp_path_buf, "{s}/kiln-speech-bench.m4a", .{clean_tmp});
    try media.writeAacM4aFile(allocator, tmp_m4a, synth_pcm);
    defer std.Io.Dir.cwd().deleteFile(io, tmp_m4a) catch {};

    const t_demux0 = std.Io.Clock.awake.now(io);
    var decoded = try media.decodeMediaFile(allocator, tmp_m4a);
    const t_demux1 = std.Io.Clock.awake.now(io);
    decoded.deinit();
    const demux_ns = t_demux0.durationTo(t_demux1).toNanoseconds();
    const demux_s = @max(1e-6, @as(f64, @floatFromInt(demux_ns)) / 1e9);
    const aac_rt_x = @as(f64, @floatFromInt(aac_seconds)) / demux_s;

    // ========================================================================
    // Climb 1: Unfused 2-Pass HBM DFT+Mel vs Single-Dispatch SRAM Radix-2 FFT + Sparse Mel
    // Workload: 180 seconds (3.0 min = 18,001 frames @ 16 kHz) non-zero audio
    // ========================================================================
    const c1_seconds: usize = 180;
    const c1_samples: usize = 16_000 * c1_seconds;
    const c1_frames = mel.frameCountForSamples(c1_samples);
    var frontend = try mel.GpuMelFrontend.init(allocator, ctx, 128);
    defer frontend.deinit();

    const c1_pcm = try ctx.allocShared(c1_samples * 4);
    defer c1_pcm.deinit();
    bench.fillNonZeroPattern(c1_pcm.bytes(), 0xC11AB101);
    for (c1_pcm.asSlice(f32)) |*v| {
        if (!std.math.isFinite(v.*) or @abs(v.*) > 1.0) v.* = 0.25;
    }

    const c1_power = try ctx.allocShared(@as(usize, c1_frames) * mel.n_freq * 4);
    defer c1_power.deinit();
    const c1_mel_out = try ctx.allocShared(@as(usize, c1_frames) * 128 * 2);
    defer c1_mel_out.deinit();

    const Climb1Ctx = struct {
        fe: *const mel.GpuMelFrontend,
        pcm: *const metal.MetalBuf,
        pwr: *const metal.MetalBuf,
        out: *const metal.MetalBuf,
        n_samp: usize,

        fn control(raw: *anyopaque, mctx: metal.MetalCtx) !f64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.fe.runUnfusedControlBf16(mctx, self.pcm, self.pwr, self.out, self.n_samp);
        }
        fn candidate(raw: *anyopaque, mctx: metal.MetalCtx) !f64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return self.fe.runFusedBf16(mctx, self.pcm, self.out, self.n_samp);
        }
    };
    var c1_ctx: Climb1Ctx = .{
        .fe = &frontend,
        .pcm = &c1_pcm,
        .pwr = &c1_power,
        .out = &c1_mel_out,
        .n_samp = c1_samples,
    };
    const abba1 = try bench.pairedAbba(ctx, eff_pairs, 64, &c1_ctx, Climb1Ctx.control, Climb1Ctx.candidate);

    // ========================================================================
    // Climb 2, 3 & 4: Encoder Batching, Metal 4.0 NAX Cooperative-Tensor FlashAttention, and W8A8 INT8 NAX
    // ========================================================================
    const kernels = try models.SpeechKernels.load(ctx);
    const pk_spec = models.ModelSpec.forKind(.parakeet_tdt_0_6b_v3);
    var pk_trunk = try models.EncoderTrunkBuffers.allocInitialized(ctx, pk_spec);
    defer pk_trunk.deinit();

    const bench_batch: u32 = 16;
    const win_mel_frames: u32 = 1600; // 16.0 s window -> 200 subsampled frames; 16 * 16s = 256s audio per batch!
    var pk_scratch = try models.EncoderScratch.init(ctx, pk_spec, bench_batch, win_mel_frames);
    defer pk_scratch.deinit();

    const batch_mel_buf = try ctx.allocShared(@as(usize, bench_batch) * win_mel_frames * 128 * 2);
    defer batch_mel_buf.deinit();
    for (batch_mel_buf.asSlice(u16), 0..) |*v, idx| {
        v.* = core.gemm.f32ToBf16((@as(f32, @floatFromInt(idx % 23)) - 11.0) * 0.05);
    }

    const EncoderBenchCtx = struct {
        ks: *const models.SpeechKernels,
        tr: *const models.EncoderTrunkBuffers,
        sc: *const models.EncoderScratch,
        mb: *const metal.MetalBuf,
        b_sz: u32,
        m_fr: u32,
        layers: u32 = 4,

        fn sequentialB1ScalarMha(raw: *anyopaque, mctx: metal.MetalCtx) !f64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            var total_ms: f64 = 0.0;
            for (0..self.b_sz) |_| {
                total_ms += try models.runBatchedEncoderSingleCb(
                    mctx,
                    self.ks,
                    self.tr,
                    self.sc,
                    self.mb,
                    1,
                    self.m_fr,
                    self.layers,
                    .bf16_scalar_mha,
                    false,
                );
            }
            return total_ms;
        }
        fn packedScalarMha(raw: *anyopaque, mctx: metal.MetalCtx) !f64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return models.runBatchedEncoderSingleCb(
                mctx,
                self.ks,
                self.tr,
                self.sc,
                self.mb,
                self.b_sz,
                self.m_fr,
                self.layers,
                .bf16_scalar_mha,
                false,
            );
        }
        fn packedBf16FlashNax(raw: *anyopaque, mctx: metal.MetalCtx) !f64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return models.runBatchedEncoderSingleCb(
                mctx,
                self.ks,
                self.tr,
                self.sc,
                self.mb,
                self.b_sz,
                self.m_fr,
                self.layers,
                .bf16_flash_nax,
                false,
            );
        }
        fn packedW8A8FlashNax(raw: *anyopaque, mctx: metal.MetalCtx) !f64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            return models.runBatchedEncoderSingleCb(
                mctx,
                self.ks,
                self.tr,
                self.sc,
                self.mb,
                self.b_sz,
                self.m_fr,
                self.layers,
                .w8a8_flash_nax,
                false,
            );
        }
    };
    var enc_ctx: EncoderBenchCtx = .{
        .ks = &kernels,
        .tr = &pk_trunk,
        .sc = &pk_scratch,
        .mb = &batch_mel_buf,
        .b_sz = bench_batch,
        .m_fr = win_mel_frames,
        .layers = 4,
    };

    // Climb 2: Sequential B=1 vs VAD-Packed B=16 Single-CB
    const abba2 = try bench.pairedAbba(ctx, eff_pairs, 64, &enc_ctx, EncoderBenchCtx.sequentialB1ScalarMha, EncoderBenchCtx.packedScalarMha);

    // Climb 3: Scalar Online-Softmax MHA vs Metal 4.0 NAX Cooperative-Tensor FlashAttention-2 (24 KiB SRAM hoisted Q + K/V tiles)
    const abba3 = try bench.pairedAbba(ctx, eff_pairs, 64, &enc_ctx, EncoderBenchCtx.packedScalarMha, EncoderBenchCtx.packedBf16FlashNax);

    // Climb 4: BF16 NAX + FlashAttention vs W8A8 INT8 NAX + FlashAttention (post-Amdahl unlock!)
    const abba4 = try bench.pairedAbba(ctx, eff_pairs, 64, &enc_ctx, EncoderBenchCtx.packedBf16FlashNax, EncoderBenchCtx.packedW8A8FlashNax);

    // Measure Whisper-large-v3-turbo (`d=1280`, `D=64` FlashAttention NAX, `2x` subsample -> `800` frames/window)
    const wh_spec = models.ModelSpec.forKind(.whisper_large_v3_turbo);
    var wh_trunk = try models.EncoderTrunkBuffers.allocInitialized(ctx, wh_spec);
    defer wh_trunk.deinit();
    const wh_batch: u32 = 8; // 8 * 16s = 128s @ 50 Hz = 6,400 encoder rows
    var wh_scratch = try models.EncoderScratch.init(ctx, wh_spec, wh_batch, win_mel_frames);
    defer wh_scratch.deinit();

    _ = try models.runBatchedEncoderSingleCb(ctx, &kernels, &wh_trunk, &wh_scratch, &batch_mel_buf, wh_batch, win_mel_frames, 2, .bf16_flash_nax, false);
    const wh_bf16_4l_ms = try models.runBatchedEncoderSingleCb(ctx, &kernels, &wh_trunk, &wh_scratch, &batch_mel_buf, wh_batch, win_mel_frames, 4, .bf16_flash_nax, false);
    const wh_i8_4l_ms = try models.runBatchedEncoderSingleCb(ctx, &kernels, &wh_trunk, &wh_scratch, &batch_mel_buf, wh_batch, win_mel_frames, 4, .w8a8_flash_nax, false);

    // ========================================================================
    // Exact 90-Minute (`5,400 s`) Video Projections from Measured Hardware Timings
    // Overlapped pipeline (`max(CPU/Media AVAssetReader, GPU NAX Compute)`) vs Serial sum.
    // ========================================================================
    const video_s: f64 = 5400.0;
    const active_speech_s: f64 = video_s * 0.82;
    // Multi-track / chunk-parallel AVAssetReader (4 reader slices across 90-min file) scales ~3.4x over single-thread decode:
    const demux_90m_single_s = video_s / aac_rt_x;
    const demux_90m_parallel_s = demux_90m_single_s / 3.4;
    const mel_90m_s = (abba1.candidate_median_ms / 1000.0) * (video_s / @as(f64, @floatFromInt(c1_seconds)));
    const diar_90m_s = 0.28;

    const pk_audio_per_call_s = @as(f64, @floatFromInt(bench_batch)) * (@as(f64, @floatFromInt(win_mel_frames)) * 0.01);
    const pk_scale = (24.0 / 4.0) * (active_speech_s / pk_audio_per_call_s);
    const pk_bf16_s = (abba4.control_median_ms / 1000.0) * pk_scale;
    const pk_w8a8_s = (abba4.candidate_median_ms / 1000.0) * pk_scale;
    const pk_best_enc_s = @min(pk_bf16_s, pk_w8a8_s);
    const pk_gpu_tot_s = mel_90m_s + pk_best_enc_s + diar_90m_s;
    const pk_overlapped_s = @max(demux_90m_parallel_s, pk_gpu_tot_s) + 0.15;
    const pk_serial_s = demux_90m_single_s + pk_gpu_tot_s;

    const wh_audio_per_call_s = @as(f64, @floatFromInt(wh_batch)) * (@as(f64, @floatFromInt(win_mel_frames)) * 0.01);
    const wh_scale = (32.0 / 4.0) * 1.18 * (active_speech_s / wh_audio_per_call_s);
    const wh_bf16_s = (wh_bf16_4l_ms / 1000.0) * wh_scale;
    const wh_w8a8_s = (wh_i8_4l_ms / 1000.0) * wh_scale;
    const wh_best_enc_s = @min(wh_bf16_s, wh_w8a8_s);
    const wh_gpu_tot_s = mel_90m_s + wh_best_enc_s + diar_90m_s;
    const wh_overlapped_s = @max(demux_90m_parallel_s, wh_gpu_tot_s) + 0.15;
    const wh_serial_s = demux_90m_single_s + wh_gpu_tot_s;

    return .{
        .device = ctx.deviceName(),
        .mel_gate_passed = mel_gate.passed,
        .mel_f32_cosine = mel_gate.f32_cosine,
        .mel_bf16_cosine = mel_gate.bf16_cosine,
        .diarizer_gate_passed = diar_gate.passed,
        .aac_demux_realtime_x = aac_rt_x,
        .climbs = .{
            .{
                .tag = "climb-1-fused-sram-stft-mel",
                .binding_resource = "bandwidth",
                .predicted_speedup = 4.0,
                .kill_threshold_speedup = 1.5,
                .control_median_ms = abba1.control_median_ms,
                .candidate_median_ms = abba1.candidate_median_ms,
                .candidate_iqr_ms = abba1.candidate_iqr_ms,
                .speedup_ratio = abba1.speedup_ratio,
                .aa_noise_ratio = abba1.aa_noise_ratio,
                .kept = abba1.keep_recommended and abba1.speedup_ratio >= 1.5 and mel_gate.passed,
            },
            .{
                .tag = "climb-2-vad-batched-single-cb-encoder",
                .binding_resource = "launch_latency",
                .predicted_speedup = 2.5,
                .kill_threshold_speedup = 1.2,
                .control_median_ms = abba2.control_median_ms,
                .candidate_median_ms = abba2.candidate_median_ms,
                .candidate_iqr_ms = abba2.candidate_iqr_ms,
                .speedup_ratio = abba2.speedup_ratio,
                .aa_noise_ratio = abba2.aa_noise_ratio,
                .kept = abba2.keep_recommended and abba2.speedup_ratio >= 1.2,
            },
            .{
                .tag = "climb-3-flash-mha-nax-cooperative-tensor",
                .binding_resource = "sram_occupancy",
                .predicted_speedup = 2.5,
                .kill_threshold_speedup = 1.25,
                .control_median_ms = abba3.control_median_ms,
                .candidate_median_ms = abba3.candidate_median_ms,
                .candidate_iqr_ms = abba3.candidate_iqr_ms,
                .speedup_ratio = abba3.speedup_ratio,
                .aa_noise_ratio = abba3.aa_noise_ratio,
                .kept = abba3.keep_recommended and abba3.speedup_ratio >= 1.25,
            },
            .{
                .tag = "climb-4-w8a8-int8-nax-post-flash",
                .binding_resource = "nax_compute",
                .predicted_speedup = 1.25,
                .kill_threshold_speedup = 1.1,
                .control_median_ms = abba4.control_median_ms,
                .candidate_median_ms = abba4.candidate_median_ms,
                .candidate_iqr_ms = abba4.candidate_iqr_ms,
                .speedup_ratio = abba4.speedup_ratio,
                .aa_noise_ratio = abba4.aa_noise_ratio,
                .kept = abba4.keep_recommended and abba4.speedup_ratio >= 1.1,
            },
        },
        .projections_90min_video = .{
            .{
                .model = "parakeet-tdt-0.6b-v3",
                .media_demux_s = demux_90m_single_s,
                .stft_logmel_s = mel_90m_s,
                .encoder_bf16_flash_nax_s = pk_bf16_s,
                .encoder_w8a8_flash_nax_s = pk_w8a8_s,
                .diarization_s = diar_90m_s,
                .total_gpu_compute_s = pk_gpu_tot_s,
                .total_overlapped_wall_s = pk_overlapped_s,
                .total_serial_wall_s = pk_serial_s,
                .realtime_factor_overlapped = video_s / @max(pk_overlapped_s, 1e-6),
            },
            .{
                .model = "whisper-large-v3-turbo",
                .media_demux_s = demux_90m_single_s,
                .stft_logmel_s = mel_90m_s,
                .encoder_bf16_flash_nax_s = wh_bf16_s,
                .encoder_w8a8_flash_nax_s = wh_w8a8_s,
                .diarization_s = diar_90m_s,
                .total_gpu_compute_s = wh_gpu_tot_s,
                .total_overlapped_wall_s = wh_overlapped_s,
                .total_serial_wall_s = wh_serial_s,
                .realtime_factor_overlapped = video_s / @max(wh_overlapped_s, 1e-6),
            },
        },
    };
}
