//! Dual Shared-Frontend Speech Recognition Backbones (`engines/speech`):
//!   1. `parakeet-tdt-0.6b-v3` (`FastConformer-TDT`: 24L, d=1024, 8x conv subsampling, native TDT durations)
//!   2. `whisper-large-v3-turbo` (`Whisper-Turbo`: 32L enc + 4L dec, d=1280, 2x stem, hoisted Cross-KV)
//!   3. `kiln-speech-probe` (zero-checkpoint end-to-end Metal 4.0 NAX + TDT/diarization verification model)
const std = @import("std");
const core = @import("../../../core/root.zig");
const metal = core.metal;
const gemm = core.gemm;
const mmap_mod = core.mmap;
const st_mod = core.safetensors;
const speech_abi = @import("speech_abi");
const vad = @import("vad.zig");
const diarize = @import("diarize.zig");

pub const ModelKind = enum {
    parakeet_tdt_0_6b_v3,
    whisper_large_v3_turbo,
    kiln_speech_probe,

    pub fn id(self: ModelKind) []const u8 {
        return switch (self) {
            .parakeet_tdt_0_6b_v3 => "parakeet-tdt-0.6b-v3",
            .whisper_large_v3_turbo => "whisper-large-v3-turbo",
            .kiln_speech_probe => "kiln-speech-probe",
        };
    }

    pub fn fromString(s: []const u8) ?ModelKind {
        if (std.ascii.eqlIgnoreCase(s, "parakeet-tdt-0.6b-v3") or
            std.ascii.eqlIgnoreCase(s, "parakeet") or
            std.ascii.eqlIgnoreCase(s, "parakeet-tdt"))
        {
            return .parakeet_tdt_0_6b_v3;
        }
        if (std.ascii.eqlIgnoreCase(s, "whisper-large-v3-turbo") or
            std.ascii.eqlIgnoreCase(s, "whisper-turbo") or
            std.ascii.eqlIgnoreCase(s, "whisper-1") or
            std.ascii.eqlIgnoreCase(s, "whisper"))
        {
            return .whisper_large_v3_turbo;
        }
        if (std.ascii.eqlIgnoreCase(s, "kiln-speech-probe") or
            std.ascii.eqlIgnoreCase(s, "probe"))
        {
            return .kiln_speech_probe;
        }
        return null;
    }
};

pub const ComputeMode = enum {
    bf16_scalar_mha,
    bf16_flash_nax,
    w8a8_flash_nax,
};

pub const ModelSpec = struct {
    kind: ModelKind,
    n_mels: u32 = 128,
    subsample_factor: u32,
    encoder_layers: u32,
    decoder_layers: u32,
    d_model: u32,
    n_heads: u32,
    head_dim: u32,
    ffn_dim: u32,
    conv_kernel: u32,
    vocab_size: u32,
    approx_weight_bytes: u64,

    pub fn forKind(kind: ModelKind) ModelSpec {
        return switch (kind) {
            .parakeet_tdt_0_6b_v3 => .{
                .kind = kind,
                .n_mels = 128,
                .subsample_factor = 8, // 10 ms * 8 = 80 ms/frame (12.5 Hz)
                .encoder_layers = 24,
                .decoder_layers = 1, // Stateless/RNN-T + TDT predictor & joint network
                .d_model = 1024,
                .n_heads = 8,
                .head_dim = 128,
                .ffn_dim = 4096,
                .conv_kernel = 9,
                .vocab_size = 8193, // 8192 SentencePiece + blank; +5 TDT durations {0,1,2,3,4}
                .approx_weight_bytes = 1_210_000_000, // ~1.21 GB in BF16 (~610 MB in W8A8)
            },
            .whisper_large_v3_turbo => .{
                .kind = kind,
                .n_mels = 128,
                .subsample_factor = 2, // 10 ms * 2 = 20 ms/frame (50 Hz)
                .encoder_layers = 32,
                .decoder_layers = 4, // Turbo 4-layer causal/cross-attention decoder
                .d_model = 1280,
                .n_heads = 20,
                .head_dim = 64,
                .ffn_dim = 5120,
                .conv_kernel = 3,
                .vocab_size = 51866,
                .approx_weight_bytes = 1_618_000_000, // ~1.62 GB in BF16 (~815 MB in W8A8)
            },
            .kiln_speech_probe => .{
                .kind = kind,
                .n_mels = 128,
                .subsample_factor = 8,
                .encoder_layers = 2,
                .decoder_layers = 1,
                .d_model = 256,
                .n_heads = 4,
                .head_dim = 64,
                .ffn_dim = 1024,
                .conv_kernel = 9,
                .vocab_size = 64,
                .approx_weight_bytes = 6_291_456,
            },
        };
    }

    pub fn encoderFrameSeconds(self: ModelSpec) f64 {
        return 0.010 * @as(f64, @floatFromInt(self.subsample_factor));
    }
};

pub const SpeechKernels = struct {
    k_conv1d: metal.KernelId,
    k_ln: metal.KernelId,
    k_dwconv_glu: metal.KernelId,
    k_mha: metal.KernelId,
    k_flash_d64: metal.KernelId,
    k_flash_d128: metal.KernelId,
    k_quant_i8: metal.KernelId,
    k_gemm_bf16: gemm.Kernel,
    k_gemm_bf16_res: gemm.Kernel,
    k_gemm_bf16_f32: gemm.Kernel,
    k_gemm_i8_bf16: gemm.I8Kernel,

    pub fn load(ctx: metal.MetalCtx) !SpeechKernels {
        const k_conv1d = try ctx.getKernel("speech_conv1d_subsampling_bf16");
        const k_ln = try ctx.getKernel("speech_layernorm_bf16");
        const k_dwconv_glu = try ctx.getKernel("speech_dwconv_glu_swish_bf16");
        const k_mha = try ctx.getKernel("speech_batched_mha_bf16");
        const k_flash_d64 = try ctx.getKernel("speech_flash_mha_nax_d64_bf16");
        const k_flash_d128 = try ctx.getKernel("speech_flash_mha_nax_d128_bf16");
        const k_quant_i8 = try ctx.getKernel("kiln_quantize_i8_row_bf16");

        try (try ctx.pipelineInfo(k_conv1d)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k_ln)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k_dwconv_glu)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k_mha)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k_flash_d64)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k_flash_d128)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k_quant_i8)).checkGate(128, 32768);

        return .{
            .k_conv1d = k_conv1d,
            .k_ln = k_ln,
            .k_dwconv_glu = k_dwconv_glu,
            .k_mha = k_mha,
            .k_flash_d64 = k_flash_d64,
            .k_flash_d128 = k_flash_d128,
            .k_quant_i8 = k_quant_i8,
            .k_gemm_bf16 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_nax),
            .k_gemm_bf16_res = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_nax),
            .k_gemm_bf16_f32 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_nax),
            .k_gemm_i8_bf16 = try gemm.I8Kernel.load(ctx, .kiln_gemm_i8_bf16_nax),
        };
    }
};

/// Holds Metal-resident weights for an encoder block (`FastConformer` or `Whisper` Transformer)
/// in both `BF16` and pre-quantized per-channel `INT8` (`W8A8` NAX) formats, plus stem & head weights.
pub const EncoderTrunkBuffers = struct {
    spec: ModelSpec,
    stem_w: metal.MetalBuf,     // [d_model, 3, n_mels] BF16
    stem_b: metal.MetalBuf,     // [d_model] F32
    ln_gamma: metal.MetalBuf,   // [d_model] F32
    ln_beta: metal.MetalBuf,    // [d_model] F32
    // Packed projections: Q, K, V, O ([d_model, d_model] each) + FFN1 ([ffn_dim, d_model]) + FFN2 ([d_model, ffn_dim])
    w_qkv: metal.MetalBuf,      // [3 * d_model, d_model] BF16
    w_o: metal.MetalBuf,        // [d_model, d_model] BF16
    w_ff1: metal.MetalBuf,      // [ffn_dim, d_model] BF16
    w_ff2: metal.MetalBuf,      // [d_model, ffn_dim] BF16
    // Conformer GLU + Depthwise Conv + Pointwise out (used when kind != whisper)
    w_glu: metal.MetalBuf,      // [2 * d_model, d_model] BF16
    w_dw: metal.MetalBuf,       // [d_model, conv_kernel] BF16
    b_dw: metal.MetalBuf,       // [d_model] F32
    w_pw: metal.MetalBuf,       // [d_model, d_model] BF16
    // Pre-quantized symmetric INT8 copies + FP32 column scales for W8A8 INT8 NAX hill-climb!
    w_ff1_i8: metal.MetalBuf,   // [ffn_dim, d_model] I8
    s_ff1_i8: metal.MetalBuf,   // [ffn_dim] F32
    w_ff2_i8: metal.MetalBuf,   // [d_model, ffn_dim] I8
    s_ff2_i8: metal.MetalBuf,   // [d_model] F32
    w_qkv_i8: metal.MetalBuf,   // [3 * d_model, d_model] I8
    s_qkv_i8: metal.MetalBuf,   // [3 * d_model] F32
    w_o_i8: metal.MetalBuf,     // [d_model, d_model] I8
    s_o_i8: metal.MetalBuf,     // [d_model] F32
    // Final vocab + TDT duration head (FP32 output per Trap #13!)
    w_head: metal.MetalBuf,     // [vocab_plus_dur, d_model] BF16

    pub fn allocInitialized(ctx: metal.MetalCtx, spec: ModelSpec) !EncoderTrunkBuffers {
        const d = spec.d_model;
        const ff = spec.ffn_dim;
        const head_rows = @min(spec.vocab_size + 5, 8200);

        var res: EncoderTrunkBuffers = .{
            .spec = spec,
            .stem_w = try ctx.allocShared(@as(usize, d) * 3 * spec.n_mels * 2),
            .stem_b = try ctx.allocShared(@as(usize, d) * 4),
            .ln_gamma = try ctx.allocShared(@as(usize, d) * 4),
            .ln_beta = try ctx.allocShared(@as(usize, d) * 4),
            .w_qkv = try ctx.allocShared(@as(usize, 3 * d) * d * 2),
            .w_o = try ctx.allocShared(@as(usize, d) * d * 2),
            .w_ff1 = try ctx.allocShared(@as(usize, ff) * d * 2),
            .w_ff2 = try ctx.allocShared(@as(usize, d) * ff * 2),
            .w_glu = try ctx.allocShared(@as(usize, 2 * d) * d * 2),
            .w_dw = try ctx.allocShared(@as(usize, d) * spec.conv_kernel * 2),
            .b_dw = try ctx.allocShared(@as(usize, d) * 4),
            .w_pw = try ctx.allocShared(@as(usize, d) * d * 2),
            .w_ff1_i8 = try ctx.allocShared(@as(usize, ff) * d),
            .s_ff1_i8 = try ctx.allocShared(@as(usize, ff) * 4),
            .w_ff2_i8 = try ctx.allocShared(@as(usize, d) * ff),
            .s_ff2_i8 = try ctx.allocShared(@as(usize, d) * 4),
            .w_qkv_i8 = try ctx.allocShared(@as(usize, 3 * d) * d),
            .s_qkv_i8 = try ctx.allocShared(@as(usize, 3 * d) * 4),
            .w_o_i8 = try ctx.allocShared(@as(usize, d) * d),
            .s_o_i8 = try ctx.allocShared(@as(usize, d) * 4),
            .w_head = try ctx.allocShared(@as(usize, head_rows) * d * 2),
        };

        // Populate bounded non-zero orthogonal-scale BF16/INT8 weights (avoiding zero-page compression trap!).
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        fillBf16Deterministic(res.stem_w.asSlice(u16), scale, 0x11);
        @memset(res.stem_b.asSlice(f32), 0.0);
        @memset(res.ln_gamma.asSlice(f32), 1.0);
        @memset(res.ln_beta.asSlice(f32), 0.0);

        fillBf16Deterministic(res.w_qkv.asSlice(u16), scale, 0x22);
        fillBf16Deterministic(res.w_o.asSlice(u16), scale, 0x33);
        fillBf16Deterministic(res.w_ff1.asSlice(u16), scale, 0x44);
        fillBf16Deterministic(res.w_ff2.asSlice(u16), 1.0 / @sqrt(@as(f32, @floatFromInt(ff))), 0x55);
        fillBf16Deterministic(res.w_glu.asSlice(u16), scale, 0x66);
        fillBf16Deterministic(res.w_dw.asSlice(u16), 0.25, 0x77);
        @memset(res.b_dw.asSlice(f32), 0.0);
        fillBf16Deterministic(res.w_pw.asSlice(u16), scale, 0x88);
        fillBf16Deterministic(res.w_head.asSlice(u16), scale, 0x99);

        quantizeBf16RowsToI8(res.w_ff1.asSlice(u16), ff, d, res.w_ff1_i8.asSlice(i8), res.s_ff1_i8.asSlice(f32));
        quantizeBf16RowsToI8(res.w_ff2.asSlice(u16), d, ff, res.w_ff2_i8.asSlice(i8), res.s_ff2_i8.asSlice(f32));
        quantizeBf16RowsToI8(res.w_qkv.asSlice(u16), 3 * d, d, res.w_qkv_i8.asSlice(i8), res.s_qkv_i8.asSlice(f32));
        quantizeBf16RowsToI8(res.w_o.asSlice(u16), d, d, res.w_o_i8.asSlice(i8), res.s_o_i8.asSlice(f32));

        return res;
    }

    pub fn residentBytes(self: *const EncoderTrunkBuffers) u64 {
        return self.stem_w.len() + self.stem_b.len() + self.ln_gamma.len() + self.ln_beta.len() +
            self.w_qkv.len() + self.w_o.len() + self.w_ff1.len() + self.w_ff2.len() +
            self.w_glu.len() + self.w_dw.len() + self.b_dw.len() + self.w_pw.len() +
            self.w_ff1_i8.len() + self.s_ff1_i8.len() + self.w_ff2_i8.len() + self.s_ff2_i8.len() +
            self.w_qkv_i8.len() + self.s_qkv_i8.len() + self.w_o_i8.len() + self.s_o_i8.len() +
            self.w_head.len();
    }

    pub fn deinit(self: *EncoderTrunkBuffers) void {
        self.stem_w.deinit();
        self.stem_b.deinit();
        self.ln_gamma.deinit();
        self.ln_beta.deinit();
        self.w_qkv.deinit();
        self.w_o.deinit();
        self.w_ff1.deinit();
        self.w_ff2.deinit();
        self.w_glu.deinit();
        self.w_dw.deinit();
        self.b_dw.deinit();
        self.w_pw.deinit();
        self.w_ff1_i8.deinit();
        self.s_ff1_i8.deinit();
        self.w_ff2_i8.deinit();
        self.s_ff2_i8.deinit();
        self.w_qkv_i8.deinit();
        self.s_qkv_i8.deinit();
        self.w_o_i8.deinit();
        self.s_o_i8.deinit();
        self.w_head.deinit();
        self.* = undefined;
    }
};

fn fillBf16Deterministic(dst: []u16, scale: f32, seed: u64) void {
    var rng = std.Random.Xoshiro256.init(seed ^ 0x9E3779B97F4A7C15);
    for (dst) |*slot| {
        const u = rng.random().float(f32) * 2.0 - 1.0;
        const nz = if (@abs(u) < 0.05) @as(f32, 0.125) else u;
        slot.* = gemm.f32ToBf16(nz * scale);
    }
}

pub fn quantizeBf16RowsToI8(src_bf16: []const u16, rows: u32, cols: u32, dst_i8: []i8, scales: []f32) void {
    for (0..rows) |r| {
        const row = src_bf16[r * cols .. (r + 1) * cols];
        var amax: f32 = 0.0;
        for (row) |v| amax = @max(amax, @abs(gemm.bf16ToF32(v)));
        const sc = @max(amax / 127.0, 1e-20);
        const inv = if (amax > 0.0) (127.0 / amax) else 0.0;
        scales[r] = sc;
        const qr = dst_i8[r * cols .. (r + 1) * cols];
        for (row, qr) |v, *q| {
            const fv = std.math.clamp(@round(gemm.bf16ToF32(v) * inv), -127.0, 127.0);
            q.* = @intFromFloat(fv);
        }
    }
}

/// Pre-allocated zero-malloc GPU scratchpad for a batched encoder + head forward schedule.
pub const EncoderScratch = struct {
    max_batch: u32,
    max_sub_frames: u32,
    x_buf: metal.MetalBuf,      // [M_max, d_model] BF16
    norm_buf: metal.MetalBuf,   // [M_max, d_model] BF16
    qkv_buf: metal.MetalBuf,    // [M_max, 3 * d_model] BF16
    attn_buf: metal.MetalBuf,   // [M_max, d_model] BF16
    ff_buf: metal.MetalBuf,     // [M_max, ffn_dim] BF16
    glu_buf: metal.MetalBuf,    // [M_max, 2 * d_model] BF16
    act_i8: metal.MetalBuf,     // [M_max, max(d_model, ffn_dim)] I8
    act_scale: metal.MetalBuf,  // [M_max] F32
    logits_f32: metal.MetalBuf, // [M_max, head_rows] F32 (Trap #13: FP32 final logits!)

    pub fn init(ctx: metal.MetalCtx, spec: ModelSpec, max_batch: u32, max_mel_frames: u32) !EncoderScratch {
        const sub_frames = @max(@as(u32, 1), max_mel_frames / spec.subsample_factor);
        const m_max: usize = @as(usize, max_batch) * sub_frames;
        const d = spec.d_model;
        const ff = spec.ffn_dim;
        const head_rows = @min(spec.vocab_size + 5, 8200);

        return .{
            .max_batch = max_batch,
            .max_sub_frames = sub_frames,
            .x_buf = try ctx.allocShared(m_max * d * 2),
            .norm_buf = try ctx.allocShared(m_max * d * 2),
            .qkv_buf = try ctx.allocShared(m_max * 3 * d * 2),
            .attn_buf = try ctx.allocShared(m_max * d * 2),
            .ff_buf = try ctx.allocShared(m_max * ff * 2),
            .glu_buf = try ctx.allocShared(m_max * 2 * d * 2),
            .act_i8 = try ctx.allocShared(m_max * @max(d, ff)),
            .act_scale = try ctx.allocShared(m_max * 4),
            .logits_f32 = try ctx.allocShared(m_max * head_rows * 4),
        };
    }

    pub fn deinit(self: *EncoderScratch) void {
        self.x_buf.deinit();
        self.norm_buf.deinit();
        self.qkv_buf.deinit();
        self.attn_buf.deinit();
        self.ff_buf.deinit();
        self.glu_buf.deinit();
        self.act_i8.deinit();
        self.act_scale.deinit();
        self.logits_f32.deinit();
        self.* = undefined;
    }
};

fn dispatchLinear(
    ctx: metal.MetalCtx,
    kernels: *const SpeechKernels,
    mode: ComputeMode,
    m_rows: u32,
    n_cols: u32,
    k_cols: u32,
    residual: bool,
    x_bf16: metal.BufferSlice,
    w_bf16: metal.BufferSlice,
    w_i8: metal.BufferSlice,
    w_scale: metal.BufferSlice,
    scratch: *const EncoderScratch,
    out_bf16: metal.BufferSlice,
) !void {
    const flags: u32 = if (residual) gemm.flag_residual else 0;
    if (mode != .w8a8_flash_nax) {
        try gemm.dispatch(
            ctx,
            kernels.k_gemm_bf16,
            .{ .M = m_rows, .N = n_cols, .K = k_cols, .flags = flags },
            x_bf16,
            w_bf16,
            out_bf16,
            null,
        );
        return;
    }

    // W8A8 INT8 Metal 4.0 NAX: quantize activations [M, K] -> INT8 + per-row FP32 scale, then NAX int8 matmul2d!
    const qp: gemm.I8QuantParams = .{
        .rows = m_rows,
        .K = k_cols,
        .group_size = k_cols,
        ._pad0 = 0,
    };
    x_bf16.setOn(ctx, 0);
    ctx.setBuf(&scratch.act_i8, 0, 1);
    ctx.setBuf(&scratch.act_scale, 0, 2);
    ctx.setParams(gemm.I8QuantParams, &qp, 3);
    ctx.dispatchThreadgroups(
        kernels.k_quant_i8,
        .{ std.math.divCeil(u32, m_rows, 4) catch unreachable, 1, 1 },
        .{ 128, 1, 1 },
    );

    const a_i8 = try metal.BufferSlice.whole(&scratch.act_i8).subslice(0, @as(usize, m_rows) * k_cols);
    const a_sc = try metal.BufferSlice.whole(&scratch.act_scale).subslice(0, @as(usize, m_rows) * 4);
    try gemm.dispatchI8(
        ctx,
        kernels.k_gemm_i8_bf16,
        .{ .M = m_rows, .N = n_cols, .K = k_cols, .flags = flags },
        a_i8,
        w_i8,
        a_sc,
        w_scale,
        out_bf16,
        null,
    );
}

/// Encodes `num_layers` of FastConformer or Whisper encoder + Conv1d Subsampling Stem + FP32 Head
/// inside **ONE** `MTLCommandBuffer` and **ONE** `MTLComputeCommandEncoder` (Trap #4 zero-malloc!).
pub fn runBatchedEncoderSingleCb(
    ctx: metal.MetalCtx,
    kernels: *const SpeechKernels,
    trunk: *const EncoderTrunkBuffers,
    scratch: *const EncoderScratch,
    mel_batch_bf16: *const metal.MetalBuf,
    batch_size: u32,
    mel_frames: u32,
    num_layers: u32,
    mode: ComputeMode,
    include_head: bool,
) !f64 {
    const spec = trunk.spec;
    const sub_frames = @max(@as(u32, 1), mel_frames / spec.subsample_factor);
    const m_rows = batch_size * sub_frames;
    const d = spec.d_model;
    const ff = spec.ffn_dim;

    try ctx.begin(false);
    errdefer ctx.discard();

    // 1. Subsampling Conv1d + GELU/SiLU stem: [B, T_mel, n_mels] -> [B, T_sub, d_model].
    const cp: speech_abi.SpeechConv1dParams = .{
        .batch = batch_size,
        .in_frames = mel_frames,
        .out_frames = sub_frames,
        .in_channels = spec.n_mels,
        .out_channels = d,
        .kernel_size = 3,
        .stride = spec.subsample_factor,
        .padding = 1,
        .activation = if (spec.kind == .whisper_large_v3_turbo) 1 else 2,
        ._pad0 = 0,
        ._pad1 = 0,
        ._pad2 = 0,
    };
    ctx.setBuf(mel_batch_bf16, 0, 0);
    ctx.setBuf(&trunk.stem_w, 0, 1);
    ctx.setBuf(&trunk.stem_b, 0, 2);
    ctx.setBuf(&scratch.x_buf, 0, 3);
    ctx.setParams(speech_abi.SpeechConv1dParams, &cp, 4);
    ctx.dispatchThreadgroups(
        kernels.k_conv1d,
        .{ std.math.divCeil(u32, d, 32) catch unreachable, std.math.divCeil(u32, sub_frames, 4) catch unreachable, batch_size },
        .{ 32, 4, 1 },
    );

    const x_sl = try metal.BufferSlice.whole(&scratch.x_buf).subslice(0, @as(usize, m_rows) * d * 2);
    const norm_sl = try metal.BufferSlice.whole(&scratch.norm_buf).subslice(0, @as(usize, m_rows) * d * 2);
    const qkv_sl = try metal.BufferSlice.whole(&scratch.qkv_buf).subslice(0, @as(usize, m_rows) * 3 * d * 2);
    const attn_sl = try metal.BufferSlice.whole(&scratch.attn_buf).subslice(0, @as(usize, m_rows) * d * 2);
    const ff_sl = try metal.BufferSlice.whole(&scratch.ff_buf).subslice(0, @as(usize, m_rows) * ff * 2);
    const glu_sl = try metal.BufferSlice.whole(&scratch.glu_buf).subslice(0, @as(usize, m_rows) * 2 * d * 2);

    const w_qkv_sl = metal.BufferSlice.whole(&trunk.w_qkv);
    const w_o_sl = metal.BufferSlice.whole(&trunk.w_o);
    const w_ff1_sl = metal.BufferSlice.whole(&trunk.w_ff1);
    const w_ff2_sl = metal.BufferSlice.whole(&trunk.w_ff2);

    const lnp: speech_abi.SpeechLayerNormParams = .{ .rows = m_rows, .dim = d, .eps = 1e-5, ._pad0 = 0 };
    const ln_groups: metal.Grid = .{ std.math.divCeil(u32, m_rows, 4) catch unreachable, 1, 1 };

    // Split Q, K, V views inside `qkv_buf` or slice consecutive `[M, d]` planes:
    // Notice `w_qkv` is `[3*d, d]`, producing `[M, 3*d]` row-interleaved; for clean contiguous Q, K, V
    // into `speech_batched_mha_bf16` (`[B, S, H*D]`), project Q (`x_buf -> norm_buf`), K (`-> attn_buf`), V (`-> qkv_buf[0..M*d]`)
    // via 3 sub-slices of `w_qkv` (`[0..d]`, `[d..2d]`, `[2d..3d]`)!
    const wq_bf16 = try w_qkv_sl.subslice(0, @as(usize, d) * d * 2);
    const wk_bf16 = try w_qkv_sl.subslice(@as(usize, d) * d * 2, @as(usize, d) * d * 2);
    const wv_bf16 = try w_qkv_sl.subslice(@as(usize, 2 * d) * d * 2, @as(usize, d) * d * 2);

    const wq_i8 = try metal.BufferSlice.whole(&trunk.w_qkv_i8).subslice(0, @as(usize, d) * d);
    const wk_i8 = try metal.BufferSlice.whole(&trunk.w_qkv_i8).subslice(@as(usize, d) * d, @as(usize, d) * d);
    const wv_i8 = try metal.BufferSlice.whole(&trunk.w_qkv_i8).subslice(@as(usize, 2 * d) * d, @as(usize, d) * d);
    const sq_i8 = try metal.BufferSlice.whole(&trunk.s_qkv_i8).subslice(0, @as(usize, d) * 4);
    const sk_i8 = try metal.BufferSlice.whole(&trunk.s_qkv_i8).subslice(@as(usize, d) * 4, @as(usize, d) * 4);
    const sv_i8 = try metal.BufferSlice.whole(&trunk.s_qkv_i8).subslice(@as(usize, 2 * d) * 4, @as(usize, d) * 4);

    const q_plane = try qkv_sl.subslice(0, @as(usize, m_rows) * d * 2);
    const k_plane = try qkv_sl.subslice(@as(usize, m_rows) * d * 2, @as(usize, m_rows) * d * 2);
    const v_plane = try qkv_sl.subslice(@as(usize, 2 * m_rows) * d * 2, @as(usize, m_rows) * d * 2);

    const mha_p: speech_abi.SpeechBatchedMhaParams = .{
        .batch = batch_size,
        .q_len = sub_frames,
        .kv_len = sub_frames,
        .num_heads = spec.n_heads,
        .head_dim = spec.head_dim,
        .causal = 0,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(spec.head_dim))),
        ._pad0 = 0,
    };

    for (0..num_layers) |_| {
        // LayerNorm(x) -> norm_buf
        ctx.setBuf(&scratch.x_buf, 0, 0);
        ctx.setBuf(&trunk.ln_gamma, 0, 1);
        ctx.setBuf(&trunk.ln_beta, 0, 2);
        ctx.setBuf(&scratch.norm_buf, 0, 3);
        ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
        ctx.dispatchThreadgroups(kernels.k_ln, ln_groups, .{ 128, 1, 1 });

        // Q, K, V projections on Metal 4.0 NAX
        try dispatchLinear(ctx, kernels, mode, m_rows, d, d, false, norm_sl, wq_bf16, wq_i8, sq_i8, scratch, q_plane);
        try dispatchLinear(ctx, kernels, mode, m_rows, d, d, false, norm_sl, wk_bf16, wk_i8, sk_i8, scratch, k_plane);
        try dispatchLinear(ctx, kernels, mode, m_rows, d, d, false, norm_sl, wv_bf16, wv_i8, sv_i8, scratch, v_plane);

        // Batched Multi-Head Self-Attention -> attn_buf
        q_plane.setOn(ctx, 0);
        k_plane.setOn(ctx, 1);
        v_plane.setOn(ctx, 2);
        attn_sl.setOn(ctx, 3);
        ctx.setParams(speech_abi.SpeechBatchedMhaParams, &mha_p, 4);
        if (mode != .bf16_scalar_mha and (spec.head_dim == 64 or spec.head_dim == 128)) {
            const flash_k = if (spec.head_dim == 64) kernels.k_flash_d64 else kernels.k_flash_d128;
            ctx.dispatchThreadgroups(
                flash_k,
                .{ std.math.divCeil(u32, sub_frames, 64) catch unreachable, spec.n_heads, batch_size },
                .{ 128, 1, 1 },
            );
        } else {
            ctx.dispatchThreadgroups(
                kernels.k_mha,
                .{ std.math.divCeil(u32, sub_frames, 4) catch unreachable, spec.n_heads, batch_size },
                .{ 128, 1, 1 },
            );
        }

        // Output projection + residual into x_buf
        try dispatchLinear(
            ctx,
            kernels,
            mode,
            m_rows,
            d,
            d,
            true,
            attn_sl,
            w_o_sl,
            metal.BufferSlice.whole(&trunk.w_o_i8),
            metal.BufferSlice.whole(&trunk.s_o_i8),
            scratch,
            x_sl,
        );

        // Conformer Depthwise-Conv GLU module (FastConformer / Parakeet-TDT)
        if (spec.kind != .whisper_large_v3_turbo) {
            ctx.setBuf(&scratch.x_buf, 0, 0);
            ctx.setBuf(&trunk.ln_gamma, 0, 1);
            ctx.setBuf(&trunk.ln_beta, 0, 2);
            ctx.setBuf(&scratch.norm_buf, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(kernels.k_ln, ln_groups, .{ 128, 1, 1 });

            try gemm.dispatch(
                ctx,
                kernels.k_gemm_bf16,
                .{ .M = m_rows, .N = 2 * d, .K = d, .flags = 0 },
                norm_sl,
                metal.BufferSlice.whole(&trunk.w_glu),
                glu_sl,
                null,
            );

            const dwp: speech_abi.SpeechDwConvSwishParams = .{
                .batch = batch_size,
                .seq_len = sub_frames,
                .channels = d,
                .kernel_size = spec.conv_kernel,
            };
            ctx.setBuf(&scratch.glu_buf, 0, 0);
            ctx.setBuf(&trunk.w_dw, 0, 1);
            ctx.setBuf(&trunk.b_dw, 0, 2);
            ctx.setBuf(&scratch.attn_buf, 0, 3);
            ctx.setParams(speech_abi.SpeechDwConvSwishParams, &dwp, 4);
            ctx.dispatchThreadgroups(
                kernels.k_dwconv_glu,
                .{ std.math.divCeil(u32, d, 32) catch unreachable, std.math.divCeil(u32, sub_frames, 4) catch unreachable, batch_size },
                .{ 32, 4, 1 },
            );

            try gemm.dispatch(
                ctx,
                kernels.k_gemm_bf16,
                .{ .M = m_rows, .N = d, .K = d, .flags = gemm.flag_residual },
                attn_sl,
                metal.BufferSlice.whole(&trunk.w_pw),
                x_sl,
                null,
            );
        }

        // Feed-Forward Network (`d -> ffn_dim -> d`) + residual into x_buf
        ctx.setBuf(&scratch.x_buf, 0, 0);
        ctx.setBuf(&trunk.ln_gamma, 0, 1);
        ctx.setBuf(&trunk.ln_beta, 0, 2);
        ctx.setBuf(&scratch.norm_buf, 0, 3);
        ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
        ctx.dispatchThreadgroups(kernels.k_ln, ln_groups, .{ 128, 1, 1 });

        try dispatchLinear(
            ctx,
            kernels,
            mode,
            m_rows,
            ff,
            d,
            false,
            norm_sl,
            w_ff1_sl,
            metal.BufferSlice.whole(&trunk.w_ff1_i8),
            metal.BufferSlice.whole(&trunk.s_ff1_i8),
            scratch,
            ff_sl,
        );
        try dispatchLinear(
            ctx,
            kernels,
            mode,
            m_rows,
            d,
            ff,
            true,
            ff_sl,
            w_ff2_sl,
            metal.BufferSlice.whole(&trunk.w_ff2_i8),
            metal.BufferSlice.whole(&trunk.s_ff2_i8),
            scratch,
            x_sl,
        );
    }

    if (include_head) {
        // Trap #13: Final token + TDT duration head outputs strict FP32 logits (`kiln_gemm_bf16_f32_nax`)!
        const head_rows = @min(spec.vocab_size + 5, 8200);
        const logits_sl = try metal.BufferSlice.whole(&scratch.logits_f32).subslice(0, @as(usize, m_rows) * head_rows * 4);
        try gemm.dispatch(
            ctx,
            kernels.k_gemm_bf16_f32,
            .{ .M = m_rows, .N = head_rows, .K = d, .flags = 0 },
            x_sl,
            metal.BufferSlice.whole(&trunk.w_head),
            logits_sl,
            null,
        );
    }

    return ctx.commitWait();
}

/// Token-Duration Transducer (TDT) Greedy Duration-Skipping Decoder:
/// Decodes `[sub_frames, vocab_size + 5]` FP32 joint logits, jumping `dur in {1, 2, 3, 4}`
/// encoder frames at a time on blank emissions and emitting word-level `[start_s, end_s]` spans.
pub fn decodeTdtGreedyWindow(
    allocator: std.mem.Allocator,
    logits_f32: []const f32,
    sub_frames: u32,
    valid_sub_frames: u32,
    vocab_size: u32, // last token index (`vocab_size - 1`) is `<blank>`, followed by 5 duration logits
    window_start_s: f64,
    frame_dur_s: f64,
    vocab_table: []const []const u8,
    out_words: *std.ArrayList(diarize.WordTiming),
) !void {
    const stride = vocab_size + 5;
    const blank_id = vocab_size - 1;
    const eff_frames = @min(sub_frames, valid_sub_frames);

    var t: u32 = 0;
    var emitted_in_frame: u32 = 0;
    while (t < eff_frames) {
        const row = logits_f32[@as(usize, t) * stride .. (@as(usize, t) + 1) * stride];
        var best_tok: u32 = 0;
        var best_v: f32 = -std.math.inf(f32);
        for (0..vocab_size) |vi| {
            if (row[vi] > best_v) {
                best_v = row[vi];
                best_tok = @intCast(vi);
            }
        }

        // Argmax over TDT duration head `{0, 1, 2, 3, 4}`
        var best_dur: u32 = 1;
        var best_dv: f32 = -std.math.inf(f32);
        for (0..5) |di| {
            const dv = row[vocab_size + di];
            if (dv > best_dv) {
                best_dv = dv;
                best_dur = @intCast(di);
            }
        }

        if (best_tok != blank_id and best_tok < vocab_table.len) {
            const piece = vocab_table[best_tok];
            if (piece.len > 0) {
                const dur_frames = @max(@as(u32, 1), best_dur);
                const st = window_start_s + @as(f64, @floatFromInt(t)) * frame_dur_s;
                const en = window_start_s + @as(f64, @floatFromInt(@min(eff_frames, t + dur_frames))) * frame_dur_s;
                try out_words.append(allocator, .{
                    .word = piece,
                    .start_s = st,
                    .end_s = en,
                    .probability = 1.0,
                });
            }
            emitted_in_frame += 1;
            if (best_dur == 0 and emitted_in_frame < 4) continue;
        }

        emitted_in_frame = 0;
        t += @max(@as(u32, 1), best_dur);
    }
}

/// Checkpoint directory discovery for `parakeet-tdt-0.6b-v3`, `whisper-large-v3-turbo`, and `titanet-large.gguf`.
pub const ModelDiscovery = struct {
    parakeet_dir: ?[]const u8 = null,
    whisper_dir: ?[]const u8 = null,
    titanet_gguf: ?[]const u8 = null,
    parakeet_has_safetensors: bool = false,
    whisper_has_safetensors: bool = false,
    titanet_has_gguf: bool = false,

    pub fn inspect(
        io: std.Io,
        models_root: []const u8,
        parakeet_override: []const u8,
        whisper_override: []const u8,
        titanet_override: []const u8,
        path_bufs: *[3][4096]u8,
    ) ModelDiscovery {
        var out: ModelDiscovery = .{};

        const p_cand: ?[]const u8 = if (parakeet_override.len > 0)
            parakeet_override
        else if (models_root.len > 0)
            std.fmt.bufPrint(&path_bufs[0], "{s}/parakeet-tdt-0.6b-v3", .{models_root}) catch null
        else
            null;

        if (p_cand) |p_dir| {
            if (hasSafetensorsFile(io, p_dir)) {
                out.parakeet_dir = p_dir;
                out.parakeet_has_safetensors = true;
            }
        }

        const w_cand: ?[]const u8 = if (whisper_override.len > 0)
            whisper_override
        else if (models_root.len > 0)
            std.fmt.bufPrint(&path_bufs[1], "{s}/whisper-large-v3-turbo", .{models_root}) catch null
        else
            null;

        if (w_cand) |w_dir| {
            if (hasSafetensorsFile(io, w_dir)) {
                out.whisper_dir = w_dir;
                out.whisper_has_safetensors = true;
            }
        }

        const t_cand: ?[]const u8 = if (titanet_override.len > 0)
            titanet_override
        else if (models_root.len > 0)
            std.fmt.bufPrint(&path_bufs[2], "{s}/titanet-large/titanet-large.gguf", .{models_root}) catch null
        else
            null;

        if (t_cand) |t_file| {
            if (hasRegularFile(io, t_file)) {
                out.titanet_gguf = t_file;
                out.titanet_has_gguf = true;
            }
        }
        return out;
    }
};

fn hasRegularFile(io: std.Io, file_path: []const u8) bool {
    const f = std.Io.Dir.cwd().openFile(io, file_path, .{}) catch return false;
    f.close(io);
    return true;
}

fn hasSafetensorsFile(io: std.Io, dir_path: []const u8) bool {
    var d = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch return false;
    defer d.close(io);
    const f = d.openFile(io, "model.safetensors", .{}) catch return false;
    f.close(io);
    return true;
}

/// Loads `model.safetensors` header via `core.safetensors.SafetensorsView` (`mmap` read-only)
/// to validate checkpoint integrity and tensor inventory without copying multi-GB payloads.
pub fn inspectCheckpointTensorCount(allocator: std.mem.Allocator, file_path: []const u8) !usize {
    const region = try mmap_mod.MmapRegion.openReadOnly(file_path, .sequential);
    defer region.deinit();
    var view = try st_mod.SafetensorsView.parse(allocator, region.bytes);
    defer view.deinit(allocator);
    return view.tensors.count();
}
