//! Real-Weight `whisper-large-v3-turbo` (`809M` params: 32L Encoder + 4L Decoder, `d=1280`, 128-Mel)
//! Metal 4.0 (NAX) Inference Engine for `engines/speech`.
//! Loads HuggingFace `openai/whisper-large-v3-turbo` (`model.safetensors` + `tokenizer.json`) directly,
//! runs exact `n_fft=400` Slaney 128-Mel extraction, 32-layer FlashAttention-2 NAX encoder, hoisted
//! Cross-Attention KV across all 4 decoder layers, and timestamp-aware autoregressive decoding.
const std = @import("std");
const core = @import("../../../core/root.zig");
const metal = core.metal;
const gemm = core.gemm;
const mmap_mod = core.mmap;
const st_mod = core.safetensors;
const speech_abi = @import("speech_abi");
const mel_mod = @import("mel.zig");
const tok_mod = @import("tokenizer.zig");
const diarize = @import("diarize.zig");

extern "c" fn kiln_speech_sgemm_nn(
    m: c_int,
    n: c_int,
    k: c_int,
    a: [*]const f32,
    b: [*]const f32,
    c: [*]f32,
) void;

pub const d_model: u32 = 1280;
pub const n_heads: u32 = 20;
pub const head_dim: u32 = 64;
pub const ffn_dim: u32 = 5120;
pub const enc_layers: usize = 32;
pub const dec_layers: usize = 4;
pub const n_mels: u32 = 128;
pub const whisper_n_fft: u32 = 400;
pub const whisper_n_freq: u32 = 201;
pub const max_source_frames: u32 = 3000; // 30.0 s @ 100 Hz
pub const max_enc_pos: u32 = 1500;       // 30.0 s @ 50 Hz (after stride-2 conv2)
pub const max_dec_pos: u32 = 448;
pub const vocab_size: u32 = 51866;

const EncLayer = struct {
    attn_ln_w: metal.MetalBuf,
    attn_ln_b: metal.MetalBuf,
    q_w: metal.MetalBuf,
    q_b: metal.MetalBuf,
    k_w: metal.MetalBuf, // Whisper encoder/decoder k_proj has no bias!
    v_w: metal.MetalBuf,
    v_b: metal.MetalBuf,
    out_w: metal.MetalBuf,
    out_b: metal.MetalBuf,
    ffn_ln_w: metal.MetalBuf,
    ffn_ln_b: metal.MetalBuf,
    fc1_w: metal.MetalBuf,
    fc1_b: metal.MetalBuf,
    fc2_w: metal.MetalBuf,
    fc2_b: metal.MetalBuf,

    fn deinit(self: *EncLayer) void {
        self.attn_ln_w.deinit();
        self.attn_ln_b.deinit();
        self.q_w.deinit();
        self.q_b.deinit();
        self.k_w.deinit();
        self.v_w.deinit();
        self.v_b.deinit();
        self.out_w.deinit();
        self.out_b.deinit();
        self.ffn_ln_w.deinit();
        self.ffn_ln_b.deinit();
        self.fc1_w.deinit();
        self.fc1_b.deinit();
        self.fc2_w.deinit();
        self.fc2_b.deinit();
    }
};

const DecLayer = struct {
    self_ln_w: metal.MetalBuf,
    self_ln_b: metal.MetalBuf,
    sq_w: metal.MetalBuf,
    sq_b: metal.MetalBuf,
    sk_w: metal.MetalBuf,
    sv_w: metal.MetalBuf,
    sv_b: metal.MetalBuf,
    sout_w: metal.MetalBuf,
    sout_b: metal.MetalBuf,

    cross_ln_w: metal.MetalBuf,
    cross_ln_b: metal.MetalBuf,
    cq_w: metal.MetalBuf,
    cq_b: metal.MetalBuf,
    ck_w: metal.MetalBuf,
    cv_w: metal.MetalBuf,
    cv_b: metal.MetalBuf,
    cout_w: metal.MetalBuf,
    cout_b: metal.MetalBuf,

    ffn_ln_w: metal.MetalBuf,
    ffn_ln_b: metal.MetalBuf,
    fc1_w: metal.MetalBuf,
    fc1_b: metal.MetalBuf,
    fc2_w: metal.MetalBuf,
    fc2_b: metal.MetalBuf,

    fn deinit(self: *DecLayer) void {
        self.self_ln_w.deinit();
        self.self_ln_b.deinit();
        self.sq_w.deinit();
        self.sq_b.deinit();
        self.sk_w.deinit();
        self.sv_w.deinit();
        self.sv_b.deinit();
        self.sout_w.deinit();
        self.sout_b.deinit();
        self.cross_ln_w.deinit();
        self.cross_ln_b.deinit();
        self.cq_w.deinit();
        self.cq_b.deinit();
        self.ck_w.deinit();
        self.cv_w.deinit();
        self.cv_b.deinit();
        self.cout_w.deinit();
        self.cout_b.deinit();
        self.ffn_ln_w.deinit();
        self.ffn_ln_b.deinit();
        self.fc1_w.deinit();
        self.fc1_b.deinit();
        self.fc2_w.deinit();
        self.fc2_b.deinit();
    }
};

pub const WhisperTurboModel = struct {
    allocator: std.mem.Allocator,
    tok: tok_mod.SpeechTokenizer,

    // Precomputed `n_fft=400` Hann window + AMX DFT [400x201] + Slaney [201x128] Mel matrices
    hann_400: [400]f32,
    mel_400: []f32,   // [128 * 201]
    mel_400_t: []f32, // [201 * 128]
    dft_cos: []f32,   // [400 * 201]
    dft_sin: []f32,   // [400 * 201]

    // Kernels
    k_conv1d: metal.KernelId,
    k_ln: metal.KernelId,
    k_flash_d64: metal.KernelId,
    k_mha: metal.KernelId,
    k_act: metal.KernelId,
    k_add: metal.KernelId,
    k_gemm_bf16: gemm.Kernel,
    k_gemm_decode: gemm.Kernel,
    k_gemm_f32_decode: gemm.Kernel,

    // Encoder weights
    conv1_w: metal.MetalBuf, // Transposed [1280, 3, 128] BF16 for speech_conv1d_subsampling_bf16
    conv1_b: metal.MetalBuf, // [1280] F32
    conv2_w: metal.MetalBuf, // Transposed [1280, 3, 1280] BF16
    conv2_b: metal.MetalBuf, // [1280] F32
    enc_pos: metal.MetalBuf, // [1500, 1280] BF16
    enc_ln_w: metal.MetalBuf,
    enc_ln_b: metal.MetalBuf,
    enc: [enc_layers]EncLayer,

    // Decoder weights
    embed_tokens_bf16: metal.MetalBuf, // [51866, 1280] BF16 (also tied output head!)
    dec_pos_f32: []f32,                // [448 * 1280] host F32 for instant 1-token step embedding sum
    embed_tokens_f16: []u16,           // [51866 * 1280] host F16 copy for O(1) token lookup
    dec_ln_w: metal.MetalBuf,
    dec_ln_b: metal.MetalBuf,
    dec: [dec_layers]DecLayer,

    // Reusable single-window scratch buffers (`zero-malloc` during inference!)
    mel_in_bf16: metal.MetalBuf,   // [3000, 128] BF16
    conv1_out: metal.MetalBuf,     // [3000, 1280] BF16
    enc_x: metal.MetalBuf,         // [1500, 1280] BF16
    enc_norm: metal.MetalBuf,      // [1500, 1280] BF16
    enc_q: metal.MetalBuf,         // [1500, 1280] BF16
    enc_k: metal.MetalBuf,         // [1500, 1280] BF16
    enc_v: metal.MetalBuf,         // [1500, 1280] BF16
    enc_attn: metal.MetalBuf,      // [1500, 1280] BF16
    enc_ff: metal.MetalBuf,        // [1500, 5120] BF16

    // Hoisted Cross-KV `[4][1500, 1280]` + Causal Self-KV `[4][448, 1280]`
    cross_k: [dec_layers]metal.MetalBuf,
    cross_v: [dec_layers]metal.MetalBuf,
    self_k: [dec_layers]metal.MetalBuf,
    self_v: [dec_layers]metal.MetalBuf,
    dec_x: metal.MetalBuf,         // [8, 1280] BF16
    dec_norm: metal.MetalBuf,      // [8, 1280] BF16
    dec_q: metal.MetalBuf,         // [8, 1280] BF16
    dec_attn: metal.MetalBuf,      // [8, 1280] BF16
    dec_ff: metal.MetalBuf,        // [8, 5120] BF16
    logits_f32: metal.MetalBuf,    // [8, 51866] F32

    pub fn load(allocator: std.mem.Allocator, io: std.Io, ctx: metal.MetalCtx, model_dir: []const u8) !*WhisperTurboModel {
        var path_buf: [4096]u8 = undefined;
        const tok_path = try std.fmt.bufPrint(&path_buf, "{s}/tokenizer.json", .{model_dir});
        var tok = try tok_mod.SpeechTokenizer.loadFromFile(allocator, io, tok_path);
        errdefer tok.deinit();

        const st_path = try std.fmt.bufPrint(&path_buf, "{s}/model.safetensors", .{model_dir});
        const region = try mmap_mod.MmapRegion.openReadOnly(st_path, .sequential);
        defer region.deinit();
        var view = try st_mod.SafetensorsView.parse(allocator, region.bytes);
        defer view.deinit(allocator);

        const self = try allocator.create(WhisperTurboModel);
        errdefer allocator.destroy(self);

        self.allocator = allocator;
        self.tok = tok;
        self.mel_400 = try buildSlaneyMel400(allocator, &self.hann_400);
        errdefer allocator.free(self.mel_400);
        self.mel_400_t = try allocator.alloc(f32, whisper_n_freq * n_mels);
        errdefer allocator.free(self.mel_400_t);
        for (0..n_mels) |m| {
            for (0..whisper_n_freq) |b| {
                self.mel_400_t[b * n_mels + m] = self.mel_400[m * whisper_n_freq + b];
            }
        }
        self.dft_cos = try allocator.alloc(f32, 400 * whisper_n_freq);
        errdefer allocator.free(self.dft_cos);
        self.dft_sin = try allocator.alloc(f32, 400 * whisper_n_freq);
        errdefer allocator.free(self.dft_sin);
        for (0..400) |j| {
            for (0..whisper_n_freq) |b| {
                const k_mod = (b * j) % 400;
                const ang = -2.0 * std.math.pi * @as(f64, @floatFromInt(k_mod)) / 400.0;
                self.dft_cos[j * whisper_n_freq + b] = @floatCast(@cos(ang));
                self.dft_sin[j * whisper_n_freq + b] = @floatCast(@sin(ang));
            }
        }

        self.k_conv1d = try ctx.getKernel("speech_conv1d_subsampling_bf16");
        self.k_ln = try ctx.getKernel("speech_layernorm_bf16");
        self.k_flash_d64 = try ctx.getKernel("speech_flash_mha_nax_d64_bf16");
        self.k_mha = try ctx.getKernel("speech_batched_mha_bf16");
        self.k_act = try ctx.getKernel("speech_activation_inplace_bf16");
        self.k_add = try ctx.getKernel("speech_add_scaled_bf16");
        self.k_gemm_bf16 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_nax);
        self.k_gemm_decode = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_decode);
        self.k_gemm_f32_decode = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_decode);

        self.conv1_w = try uploadConv1dTransposedBf16(ctx, &view, "model.encoder.conv1.weight", d_model, n_mels, 3);
        self.conv1_b = try uploadTensorF32(ctx, &view, "model.encoder.conv1.bias");
        self.conv2_w = try uploadConv1dTransposedBf16(ctx, &view, "model.encoder.conv2.weight", d_model, d_model, 3);
        self.conv2_b = try uploadTensorF32(ctx, &view, "model.encoder.conv2.bias");
        self.enc_pos = try uploadTensorBf16(ctx, &view, "model.encoder.embed_positions.weight");
        self.enc_ln_w = try uploadTensorF32(ctx, &view, "model.encoder.layer_norm.weight");
        self.enc_ln_b = try uploadTensorF32(ctx, &view, "model.encoder.layer_norm.bias");

        var nbuf: [160]u8 = undefined;
        for (0..enc_layers) |l| {
            self.enc[l] = .{
                .attn_ln_w = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn_layer_norm.weight", .{l}),
                .attn_ln_b = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn_layer_norm.bias", .{l}),
                .q_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn.q_proj.weight", .{l}),
                .q_b = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn.q_proj.bias", .{l}),
                .k_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn.k_proj.weight", .{l}),
                .v_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn.v_proj.weight", .{l}),
                .v_b = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn.v_proj.bias", .{l}),
                .out_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn.out_proj.weight", .{l}),
                .out_b = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.self_attn.out_proj.bias", .{l}),
                .ffn_ln_w = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.final_layer_norm.weight", .{l}),
                .ffn_ln_b = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.final_layer_norm.bias", .{l}),
                .fc1_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.encoder.layers.{d}.fc1.weight", .{l}),
                .fc1_b = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.fc1.bias", .{l}),
                .fc2_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.encoder.layers.{d}.fc2.weight", .{l}),
                .fc2_b = try uploadFmtF32(ctx, &view, &nbuf, "model.encoder.layers.{d}.fc2.bias", .{l}),
            };
        }

        self.embed_tokens_bf16 = try uploadTensorBf16(ctx, &view, "model.decoder.embed_tokens.weight");
        self.dec_pos_f32 = try readHostTensorF32(allocator, &view, "model.decoder.embed_positions.weight");
        errdefer allocator.free(self.dec_pos_f32);
        self.embed_tokens_f16 = try readHostTensorBf16Bits(allocator, &view, "model.decoder.embed_tokens.weight");
        errdefer allocator.free(self.embed_tokens_f16);

        self.dec_ln_w = try uploadTensorF32(ctx, &view, "model.decoder.layer_norm.weight");
        self.dec_ln_b = try uploadTensorF32(ctx, &view, "model.decoder.layer_norm.bias");

        for (0..dec_layers) |l| {
            self.dec[l] = .{
                .self_ln_w = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn_layer_norm.weight", .{l}),
                .self_ln_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn_layer_norm.bias", .{l}),
                .sq_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn.q_proj.weight", .{l}),
                .sq_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn.q_proj.bias", .{l}),
                .sk_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn.k_proj.weight", .{l}),
                .sv_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn.v_proj.weight", .{l}),
                .sv_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn.v_proj.bias", .{l}),
                .sout_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn.out_proj.weight", .{l}),
                .sout_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.self_attn.out_proj.bias", .{l}),

                .cross_ln_w = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn_layer_norm.weight", .{l}),
                .cross_ln_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn_layer_norm.bias", .{l}),
                .cq_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn.q_proj.weight", .{l}),
                .cq_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn.q_proj.bias", .{l}),
                .ck_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn.k_proj.weight", .{l}),
                .cv_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn.v_proj.weight", .{l}),
                .cv_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn.v_proj.bias", .{l}),
                .cout_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn.out_proj.weight", .{l}),
                .cout_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.encoder_attn.out_proj.bias", .{l}),

                .ffn_ln_w = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.final_layer_norm.weight", .{l}),
                .ffn_ln_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.final_layer_norm.bias", .{l}),
                .fc1_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.fc1.weight", .{l}),
                .fc1_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.fc1.bias", .{l}),
                .fc2_w = try uploadFmtBf16(ctx, &view, &nbuf, "model.decoder.layers.{d}.fc2.weight", .{l}),
                .fc2_b = try uploadFmtF32(ctx, &view, &nbuf, "model.decoder.layers.{d}.fc2.bias", .{l}),
            };
        }

        // Allocate reusable GPU scratchpad
        self.mel_in_bf16 = try ctx.allocShared(max_source_frames * n_mels * 2);
        self.conv1_out = try ctx.allocShared(max_source_frames * d_model * 2);
        self.enc_x = try ctx.allocShared(max_enc_pos * d_model * 2);
        self.enc_norm = try ctx.allocShared(max_enc_pos * d_model * 2);
        self.enc_q = try ctx.allocShared(max_enc_pos * d_model * 2);
        self.enc_k = try ctx.allocShared(max_enc_pos * d_model * 2);
        self.enc_v = try ctx.allocShared(max_enc_pos * d_model * 2);
        self.enc_attn = try ctx.allocShared(max_enc_pos * d_model * 2);
        self.enc_ff = try ctx.allocShared(max_enc_pos * ffn_dim * 2);

        for (0..dec_layers) |l| {
            self.cross_k[l] = try ctx.allocShared(max_enc_pos * d_model * 2);
            self.cross_v[l] = try ctx.allocShared(max_enc_pos * d_model * 2);
            self.self_k[l] = try ctx.allocShared(max_dec_pos * d_model * 2);
            self.self_v[l] = try ctx.allocShared(max_dec_pos * d_model * 2);
        }
        self.dec_x = try ctx.allocShared(8 * d_model * 2);
        self.dec_norm = try ctx.allocShared(8 * d_model * 2);
        self.dec_q = try ctx.allocShared(8 * d_model * 2);
        self.dec_attn = try ctx.allocShared(8 * d_model * 2);
        self.dec_ff = try ctx.allocShared(8 * ffn_dim * 2);
        self.logits_f32 = try ctx.allocShared(8 * vocab_size * 4);

        return self;
    }

    pub fn deinit(self: *WhisperTurboModel) void {
        const alloc = self.allocator;
        self.tok.deinit();
        alloc.free(self.mel_400);
        alloc.free(self.mel_400_t);
        alloc.free(self.dft_cos);
        alloc.free(self.dft_sin);
        self.conv1_w.deinit();
        self.conv1_b.deinit();
        self.conv2_w.deinit();
        self.conv2_b.deinit();
        self.enc_pos.deinit();
        self.enc_ln_w.deinit();
        self.enc_ln_b.deinit();
        for (&self.enc) |*l| l.deinit();

        self.embed_tokens_bf16.deinit();
        alloc.free(self.dec_pos_f32);
        alloc.free(self.embed_tokens_f16);
        self.dec_ln_w.deinit();
        self.dec_ln_b.deinit();
        for (&self.dec) |*l| l.deinit();

        self.mel_in_bf16.deinit();
        self.conv1_out.deinit();
        self.enc_x.deinit();
        self.enc_norm.deinit();
        self.enc_q.deinit();
        self.enc_k.deinit();
        self.enc_v.deinit();
        self.enc_attn.deinit();
        self.enc_ff.deinit();
        for (0..dec_layers) |l| {
            self.cross_k[l].deinit();
            self.cross_v[l].deinit();
            self.self_k[l].deinit();
            self.self_v[l].deinit();
        }
        self.dec_x.deinit();
        self.dec_norm.deinit();
        self.dec_q.deinit();
        self.dec_attn.deinit();
        self.dec_ff.deinit();
        self.logits_f32.deinit();
        alloc.destroy(self);
    }

    /// Transcribes a <= 30.0 s 16 kHz PCM window starting at `window_start_s` into word-level timings.
    pub fn transcribeWindow(
        self: *WhisperTurboModel,
        ctx: metal.MetalCtx,
        pcm_window: []const f32,
        window_start_s: f64,
        language: ?[]const u8,
        out_words: *std.ArrayList(diarize.WordTiming),
    ) !f64 {
        const win_duration_s = @as(f64, @floatFromInt(pcm_window.len)) / 16000.0;

        // 1. Exact OpenAI Whisper 30-second (`480,000` sample -> `3,000` frame) `n_fft=400` log-mel normalization
        try self.extractWhisper30sMelBf16(pcm_window, self.mel_in_bf16.asSlice(u16)[0 .. max_source_frames * n_mels]);

        // 2. Single-Command-Buffer 32-Layer FlashAttention-2 NAX Encoder + Hoisted 4-Layer Cross-KV!
        try ctx.begin(false);
        errdefer ctx.discard();

        // conv1: [1, 3000, 128] -> [1, 3000, 1280] + GELU
        const c1p: speech_abi.SpeechConv1dParams = .{
            .batch = 1,
            .in_frames = max_source_frames,
            .out_frames = max_source_frames,
            .in_channels = n_mels,
            .out_channels = d_model,
            .kernel_size = 3,
            .stride = 1,
            .padding = 1,
            .activation = 1,
            ._pad0 = 0,
            ._pad1 = 0,
            ._pad2 = 0,
        };
        ctx.setBuf(&self.mel_in_bf16, 0, 0);
        ctx.setBuf(&self.conv1_w, 0, 1);
        ctx.setBuf(&self.conv1_b, 0, 2);
        ctx.setBuf(&self.conv1_out, 0, 3);
        ctx.setParams(speech_abi.SpeechConv1dParams, &c1p, 4);
        ctx.dispatchThreadgroups(self.k_conv1d, .{ d_model / 32, (max_source_frames + 3) / 4, 1 }, .{ 32, 4, 1 });

        // conv2: [1, 3000, 1280] -> [1, 1500, 1280] + GELU
        const c2p: speech_abi.SpeechConv1dParams = .{
            .batch = 1,
            .in_frames = max_source_frames,
            .out_frames = max_enc_pos,
            .in_channels = d_model,
            .out_channels = d_model,
            .kernel_size = 3,
            .stride = 2,
            .padding = 1,
            .activation = 1,
            ._pad0 = 0,
            ._pad1 = 0,
            ._pad2 = 0,
        };
        ctx.setBuf(&self.conv1_out, 0, 0);
        ctx.setBuf(&self.conv2_w, 0, 1);
        ctx.setBuf(&self.conv2_b, 0, 2);
        ctx.setBuf(&self.enc_x, 0, 3);
        ctx.setParams(speech_abi.SpeechConv1dParams, &c2p, 4);
        ctx.dispatchThreadgroups(self.k_conv1d, .{ d_model / 32, (max_enc_pos + 3) / 4, 1 }, .{ 32, 4, 1 });

        // Add sinusoidal `embed_positions[1500, 1280]`
        const pos_add_p: speech_abi.SpeechElemwiseParams = .{
            .count = max_enc_pos * d_model,
            .alpha = 1.0,
            .mode = 0,
            ._pad0 = 0,
        };
        ctx.setBuf(&self.enc_pos, 0, 0);
        ctx.setBuf(&self.enc_x, 0, 1);
        ctx.setParams(speech_abi.SpeechElemwiseParams, &pos_add_p, 2);
        ctx.dispatchThreadgroups(self.k_add, .{ (max_enc_pos * d_model + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        const lnp_enc: speech_abi.SpeechLayerNormParams = .{ .rows = max_enc_pos, .dim = d_model, .eps = 1e-5, ._pad0 = 0 };
        const ln_enc_grid: metal.Grid = .{ (max_enc_pos + 3) / 4, 1, 1 };
        const mha_enc_p: speech_abi.SpeechBatchedMhaParams = .{
            .batch = 1,
            .q_len = max_enc_pos,
            .kv_len = max_enc_pos,
            .num_heads = n_heads,
            .head_dim = head_dim,
            .causal = 0,
            .scale = 0.125, // 1 / sqrt(64)
            ._pad0 = 0,
        };
        const act_enc_p: speech_abi.SpeechElemwiseParams = .{ .count = max_enc_pos * ffn_dim, .alpha = 1.0, .mode = 0, ._pad0 = 0 };

        const x_sl = metal.BufferSlice.whole(&self.enc_x);
        const norm_sl = metal.BufferSlice.whole(&self.enc_norm);
        const q_sl = metal.BufferSlice.whole(&self.enc_q);
        const k_sl = metal.BufferSlice.whole(&self.enc_k);
        const v_sl = metal.BufferSlice.whole(&self.enc_v);
        const attn_sl = metal.BufferSlice.whole(&self.enc_attn);
        const ff_sl = metal.BufferSlice.whole(&self.enc_ff);

        for (&self.enc) |*layer| {
            // Self-Attn LN
            ctx.setBuf(&self.enc_x, 0, 0);
            ctx.setBuf(&layer.attn_ln_w, 0, 1);
            ctx.setBuf(&layer.attn_ln_b, 0, 2);
            ctx.setBuf(&self.enc_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp_enc, 4);
            ctx.dispatchThreadgroups(self.k_ln, ln_enc_grid, .{ 128, 1, 1 });

            // Q (+bias), K (no bias), V (+bias)
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = max_enc_pos, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 }, norm_sl, metal.BufferSlice.whole(&layer.q_w), q_sl, metal.BufferSlice.whole(&layer.q_b));
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = max_enc_pos, .N = d_model, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&layer.k_w), k_sl, null);
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = max_enc_pos, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 }, norm_sl, metal.BufferSlice.whole(&layer.v_w), v_sl, metal.BufferSlice.whole(&layer.v_b));

            // Metal 4.0 NAX Cooperative-Tensor FlashAttention-2
            ctx.setBuf(&self.enc_q, 0, 0);
            ctx.setBuf(&self.enc_k, 0, 1);
            ctx.setBuf(&self.enc_v, 0, 2);
            ctx.setBuf(&self.enc_attn, 0, 3);
            ctx.setParams(speech_abi.SpeechBatchedMhaParams, &mha_enc_p, 4);
            ctx.dispatchThreadgroups(self.k_flash_d64, .{ (max_enc_pos + 63) / 64, n_heads, 1 }, .{ 128, 1, 1 });

            // out_proj + bias + residual
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = max_enc_pos, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 | gemm.flag_residual }, attn_sl, metal.BufferSlice.whole(&layer.out_w), x_sl, metal.BufferSlice.whole(&layer.out_b));

            // FFN LN -> fc1 -> exact erf-GELU -> fc2 + residual
            ctx.setBuf(&self.enc_x, 0, 0);
            ctx.setBuf(&layer.ffn_ln_w, 0, 1);
            ctx.setBuf(&layer.ffn_ln_b, 0, 2);
            ctx.setBuf(&self.enc_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp_enc, 4);
            ctx.dispatchThreadgroups(self.k_ln, ln_enc_grid, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = max_enc_pos, .N = ffn_dim, .K = d_model, .flags = gemm.flag_bias_f32 }, norm_sl, metal.BufferSlice.whole(&layer.fc1_w), ff_sl, metal.BufferSlice.whole(&layer.fc1_b));
            ctx.setBuf(&self.enc_ff, 0, 0);
            ctx.setParams(speech_abi.SpeechElemwiseParams, &act_enc_p, 1);
            ctx.dispatchThreadgroups(self.k_act, .{ (max_enc_pos * ffn_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = max_enc_pos, .N = d_model, .K = ffn_dim, .flags = gemm.flag_bias_f32 | gemm.flag_residual }, ff_sl, metal.BufferSlice.whole(&layer.fc2_w), x_sl, metal.BufferSlice.whole(&layer.fc2_b));
        }

        // Final encoder LayerNorm -> enc_norm
        ctx.setBuf(&self.enc_x, 0, 0);
        ctx.setBuf(&self.enc_ln_w, 0, 1);
        ctx.setBuf(&self.enc_ln_b, 0, 2);
        ctx.setBuf(&self.enc_norm, 0, 3);
        ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp_enc, 4);
        ctx.dispatchThreadgroups(self.k_ln, ln_enc_grid, .{ 128, 1, 1 });

        // Hoist all 4 Decoder Cross-Attention K & V projections `[1500, 1280]` inside the SAME encoder CB!
        for (0..dec_layers) |dl| {
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = max_enc_pos, .N = d_model, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&self.dec[dl].ck_w), metal.BufferSlice.whole(&self.cross_k[dl]), null);
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = max_enc_pos, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 }, norm_sl, metal.BufferSlice.whole(&self.dec[dl].cv_w), metal.BufferSlice.whole(&self.cross_v[dl]), metal.BufferSlice.whole(&self.dec[dl].cv_b));
        }
        var total_gpu_ms = try ctx.commitWait();

        // 3. 4-Layer Autoregressive Decoder (`[<|startoftranscript|>, <|lang|>, <|transcribe|>]`)
        const lang_tok = self.tok.languageTokenId(language);
        const prompt = [3]u32{ self.tok.sot_id, lang_tok, self.tok.transcribe_id };

        // Prefill the 3-token prompt in a single M=3 step
        total_gpu_ms += try self.decodeStep(ctx, &prompt, 0);

        var generated: std.ArrayList(u32) = .empty;
        defer generated.deinit(self.allocator);

        // Pick first token at prompt position 2 (`logits_f32[2 * vocab_size .. 3 * vocab_size]`)
        var next_tok = selectNextWhisperToken(&self.tok, self.logits_f32.asSlice(f32)[2 * vocab_size .. 3 * vocab_size], generated.items);
        var pos: u32 = 3;

        while (pos < max_dec_pos - 1 and next_tok != self.tok.eot_id) {
            try generated.append(self.allocator, next_tok);
            // Stop if repeats spiral (classic Whisper silence hallucination guard)
            if (hasRepetitionLoop(generated.items)) break;

            const single = [1]u32{next_tok};
            total_gpu_ms += try self.decodeStep(ctx, &single, pos);
            pos += 1;
            next_tok = selectNextWhisperToken(&self.tok, self.logits_f32.asSlice(f32)[0..vocab_size], generated.items);
        }

        // 4. Convert Whisper timestamp-bracketed token stream into timed UTF-8 words!
        try self.emitWhisperWords(generated.items, window_start_s, win_duration_s, out_words);
        return total_gpu_ms;
    }

    fn decodeStep(self: *WhisperTurboModel, ctx: metal.MetalCtx, step_tokens: []const u32, start_pos: u32) !f64 {
        const m: u32 = @intCast(step_tokens.len);
        std.debug.assert(m >= 1 and m <= 4);

        // Build `embed_tokens[tok] + embed_positions[start_pos + r]` directly into `dec_x` UMA!
        const dst_bf16 = self.dec_x.asSlice(u16)[0 .. @as(usize, m) * d_model];
        for (step_tokens, 0..) |tok_id, r| {
            const safe_tok = @min(tok_id, vocab_size - 1);
            const p_idx = @min(start_pos + @as(u32, @intCast(r)), max_dec_pos - 1);
            const emb_row = self.embed_tokens_f16[@as(usize, safe_tok) * d_model .. (@as(usize, safe_tok) + 1) * d_model];
            const pos_row = self.dec_pos_f32[@as(usize, p_idx) * d_model .. (@as(usize, p_idx) + 1) * d_model];
            const out_row = dst_bf16[r * d_model .. (r + 1) * d_model];
            for (0..d_model) |c| {
                out_row[c] = gemm.f32ToBf16(gemm.bf16ToF32(emb_row[c]) + pos_row[c]);
            }
        }

        const kv_len = start_pos + m;
        const x_sl = try metal.BufferSlice.whole(&self.dec_x).subslice(0, @as(usize, m) * d_model * 2);
        const norm_sl = try metal.BufferSlice.whole(&self.dec_norm).subslice(0, @as(usize, m) * d_model * 2);
        const q_sl = try metal.BufferSlice.whole(&self.dec_q).subslice(0, @as(usize, m) * d_model * 2);
        const attn_sl = try metal.BufferSlice.whole(&self.dec_attn).subslice(0, @as(usize, m) * d_model * 2);
        const ff_sl = try metal.BufferSlice.whole(&self.dec_ff).subslice(0, @as(usize, m) * ffn_dim * 2);

        const lnp: speech_abi.SpeechLayerNormParams = .{ .rows = m, .dim = d_model, .eps = 1e-5, ._pad0 = 0 };
        const act_p: speech_abi.SpeechElemwiseParams = .{ .count = m * ffn_dim, .alpha = 1.0, .mode = 0, ._pad0 = 0 };

        const cross_mha_p: speech_abi.SpeechBatchedMhaParams = .{
            .batch = 1,
            .q_len = m,
            .kv_len = max_enc_pos,
            .num_heads = n_heads,
            .head_dim = head_dim,
            .causal = 0,
            .scale = 0.125,
            ._pad0 = 0,
        };

        try ctx.begin(false);
        errdefer ctx.discard();

        for (0..dec_layers) |dl| {
            const layer = &self.dec[dl];
            // 1. Causal Self-Attention (writes directly into `self_k[dl][start_pos..kv_len]`, `self_v[dl][start_pos..kv_len]`)
            ctx.setBuf(&self.dec_x, 0, 0);
            ctx.setBuf(&layer.self_ln_w, 0, 1);
            ctx.setBuf(&layer.self_ln_b, 0, 2);
            ctx.setBuf(&self.dec_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(self.k_ln, .{ 1, 1, 1 }, .{ 128, 1, 1 });

            const k_dst = try metal.BufferSlice.whole(&self.self_k[dl]).subslice(@as(usize, start_pos) * d_model * 2, @as(usize, m) * d_model * 2);
            const v_dst = try metal.BufferSlice.whole(&self.self_v[dl]).subslice(@as(usize, start_pos) * d_model * 2, @as(usize, m) * d_model * 2);

            try gemm.dispatch(ctx, self.k_gemm_decode, .{ .M = m, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 }, norm_sl, metal.BufferSlice.whole(&layer.sq_w), q_sl, metal.BufferSlice.whole(&layer.sq_b));
            try gemm.dispatch(ctx, self.k_gemm_decode, .{ .M = m, .N = d_model, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&layer.sk_w), k_dst, null);
            try gemm.dispatch(ctx, self.k_gemm_decode, .{ .M = m, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 }, norm_sl, metal.BufferSlice.whole(&layer.sv_w), v_dst, metal.BufferSlice.whole(&layer.sv_b));

            // If M==1, attend over all `0..kv_len` (causal=0 since kv_len == pos+1); if M>1 (prefill at start_pos==0), causal=1!
            const self_mha_p: speech_abi.SpeechBatchedMhaParams = .{
                .batch = 1,
                .q_len = m,
                .kv_len = kv_len,
                .num_heads = n_heads,
                .head_dim = head_dim,
                .causal = if (m > 1) 1 else 0,
                .scale = 0.125,
                ._pad0 = 0,
            };
            ctx.setBuf(&self.dec_q, 0, 0);
            ctx.setBuf(&self.self_k[dl], 0, 1);
            ctx.setBuf(&self.self_v[dl], 0, 2);
            ctx.setBuf(&self.dec_attn, 0, 3);
            ctx.setParams(speech_abi.SpeechBatchedMhaParams, &self_mha_p, 4);
            ctx.dispatchThreadgroups(self.k_mha, .{ 1, n_heads, 1 }, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_decode, .{ .M = m, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 | gemm.flag_residual }, attn_sl, metal.BufferSlice.whole(&layer.sout_w), x_sl, metal.BufferSlice.whole(&layer.sout_b));

            // 2. Cross-Attention over Hoisted Encoder KV `[1500, 1280]`
            ctx.setBuf(&self.dec_x, 0, 0);
            ctx.setBuf(&layer.cross_ln_w, 0, 1);
            ctx.setBuf(&layer.cross_ln_b, 0, 2);
            ctx.setBuf(&self.dec_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(self.k_ln, .{ 1, 1, 1 }, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_decode, .{ .M = m, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 }, norm_sl, metal.BufferSlice.whole(&layer.cq_w), q_sl, metal.BufferSlice.whole(&layer.cq_b));

            ctx.setBuf(&self.dec_q, 0, 0);
            ctx.setBuf(&self.cross_k[dl], 0, 1);
            ctx.setBuf(&self.cross_v[dl], 0, 2);
            ctx.setBuf(&self.dec_attn, 0, 3);
            ctx.setParams(speech_abi.SpeechBatchedMhaParams, &cross_mha_p, 4);
            ctx.dispatchThreadgroups(self.k_mha, .{ 1, n_heads, 1 }, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_decode, .{ .M = m, .N = d_model, .K = d_model, .flags = gemm.flag_bias_f32 | gemm.flag_residual }, attn_sl, metal.BufferSlice.whole(&layer.cout_w), x_sl, metal.BufferSlice.whole(&layer.cout_b));

            // 3. FFN
            ctx.setBuf(&self.dec_x, 0, 0);
            ctx.setBuf(&layer.ffn_ln_w, 0, 1);
            ctx.setBuf(&layer.ffn_ln_b, 0, 2);
            ctx.setBuf(&self.dec_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(self.k_ln, .{ 1, 1, 1 }, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_decode, .{ .M = m, .N = ffn_dim, .K = d_model, .flags = gemm.flag_bias_f32 }, norm_sl, metal.BufferSlice.whole(&layer.fc1_w), ff_sl, metal.BufferSlice.whole(&layer.fc1_b));
            ctx.setBuf(&self.dec_ff, 0, 0);
            ctx.setParams(speech_abi.SpeechElemwiseParams, &act_p, 1);
            ctx.dispatchThreadgroups(self.k_act, .{ (m * ffn_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_decode, .{ .M = m, .N = d_model, .K = ffn_dim, .flags = gemm.flag_bias_f32 | gemm.flag_residual }, ff_sl, metal.BufferSlice.whole(&layer.fc2_w), x_sl, metal.BufferSlice.whole(&layer.fc2_b));
        }

        // Final Decoder LayerNorm + Tied FP32 Vocab Head (`embed_tokens_bf16`)
        ctx.setBuf(&self.dec_x, 0, 0);
        ctx.setBuf(&self.dec_ln_w, 0, 1);
        ctx.setBuf(&self.dec_ln_b, 0, 2);
        ctx.setBuf(&self.dec_norm, 0, 3);
        ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
        ctx.dispatchThreadgroups(self.k_ln, .{ 1, 1, 1 }, .{ 128, 1, 1 });

        const logits_sl = try metal.BufferSlice.whole(&self.logits_f32).subslice(0, @as(usize, m) * vocab_size * 4);
        try gemm.dispatch(ctx, self.k_gemm_f32_decode, .{ .M = m, .N = vocab_size, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&self.embed_tokens_bf16), logits_sl, null);

        return ctx.commitWait();
    }

    fn emitWhisperWords(
        self: *const WhisperTurboModel,
        tokens: []const u32,
        win_start_s: f64,
        win_dur_s: f64,
        out_words: *std.ArrayList(diarize.WordTiming),
    ) !void {
        const ts_base = self.tok.timestamp_begin_id;
        var timed: std.ArrayList(tok_mod.TimedToken) = .empty;
        defer timed.deinit(self.allocator);

        var i: usize = 0;
        var seg_start: f64 = 0.0;
        while (i < tokens.len) {
            if (tokens[i] >= ts_base) {
                seg_start = @as(f64, @floatFromInt(tokens[i] - ts_base)) * 0.020;
                i += 1;
                continue;
            }
            const span_start_idx = i;
            while (i < tokens.len and tokens[i] < ts_base) : (i += 1) {}
            const seg_end: f64 = if (i < tokens.len and tokens[i] >= ts_base) blk: {
                const t = @as(f64, @floatFromInt(tokens[i] - ts_base)) * 0.020;
                i += 1;
                break :blk @max(seg_start + 0.04, @min(win_dur_s, t));
            } else @max(seg_start + 0.04, win_dur_s);

            const count = i - span_start_idx - @as(usize, if (i > span_start_idx and tokens[i - 1] >= ts_base) 1 else 0);
            const slice = tokens[span_start_idx .. span_start_idx + count];
            if (slice.len > 0) {
                const dt = (seg_end - seg_start) / @as(f64, @floatFromInt(slice.len));
                for (slice, 0..) |tid, k| {
                    try timed.append(self.allocator, .{
                        .id = tid,
                        .start_s = win_start_s + seg_start + @as(f64, @floatFromInt(k)) * dt,
                        .end_s = win_start_s + seg_start + @as(f64, @floatFromInt(k + 1)) * dt,
                    });
                }
            }
            seg_start = seg_end;
        }

        try self.tok.decodeTimedWords(self.allocator, timed.items, out_words);
    }

    fn extractWhisper30sMelBf16(self: *const WhisperTurboModel, pcm: []const f32, dst_bf16: []u16) !void {
        // Pad/truncate to 480,000 samples (30.0 s) with reflect padding of 200 samples at edges.
        const n_30s: usize = 480_000;
        const copy_n = @min(pcm.len, n_30s);
        const active_frames: usize = @min(max_source_frames, copy_n / 160 + 4);

        const log_mel = try self.allocator.alloc(f32, max_source_frames * n_mels);
        defer self.allocator.free(log_mel);

        const win_mat = try self.allocator.alloc(f32, active_frames * 400);
        defer self.allocator.free(win_mat);
        const re_mat = try self.allocator.alloc(f32, active_frames * whisper_n_freq);
        defer self.allocator.free(re_mat);
        const im_mat = try self.allocator.alloc(f32, active_frames * whisper_n_freq);
        defer self.allocator.free(im_mat);

        for (0..active_frames) |f| {
            const center: isize = @intCast(f * 160);
            const w_row = win_mat[f * 400 .. (f + 1) * 400];
            for (0..400) |j| {
                var idx = center + @as(isize, @intCast(j)) - 200;
                if (idx < 0) idx = -idx;
                if (idx >= @as(isize, @intCast(n_30s))) idx = 2 * @as(isize, @intCast(n_30s)) - 2 - idx;
                const u_idx: usize = @intCast(std.math.clamp(idx, 0, @as(isize, @intCast(n_30s - 1))));
                const s: f32 = if (u_idx < copy_n) pcm[u_idx] else 0.0;
                w_row[j] = s * self.hann_400[j];
            }
        }

        // Apple Silicon AMX (`cblas_sgemm`): [active_frames, 400] x [400, 201] -> power -> [active_frames, 128]
        kiln_speech_sgemm_nn(@intCast(active_frames), @intCast(whisper_n_freq), 400, win_mat.ptr, self.dft_cos.ptr, re_mat.ptr);
        kiln_speech_sgemm_nn(@intCast(active_frames), @intCast(whisper_n_freq), 400, win_mat.ptr, self.dft_sin.ptr, im_mat.ptr);
        for (re_mat, im_mat) |*r, im| {
            r.* = r.* * r.* + im * im;
        }
        kiln_speech_sgemm_nn(@intCast(active_frames), @intCast(n_mels), @intCast(whisper_n_freq), re_mat.ptr, self.mel_400_t.ptr, log_mel.ptr);

        var global_max: f32 = -10.0;
        for (log_mel[0 .. active_frames * n_mels]) |*v| {
            const lv = @log10(@max(v.*, 1e-10));
            v.* = lv;
            if (lv > global_max) global_max = lv;
        }
        for (active_frames..max_source_frames) |f| {
            @memset(log_mel[f * n_mels .. (f + 1) * n_mels], -10.0);
        }

        const floor_v = global_max - 8.0;
        for (log_mel, dst_bf16) |lv, *dst| {
            const clamped = @max(lv, floor_v);
            dst.* = gemm.f32ToBf16((clamped + 4.0) * 0.25);
        }
    }
};

fn selectNextWhisperToken(tok: *const tok_mod.SpeechTokenizer, logits: []const f32, prev: []const u32) u32 {
    const ts_begin = tok.timestamp_begin_id;
    const eot = tok.eot_id;

    // Whisper timestamp grammar rules (`ApplyTimestampRules` from HuggingFace):
    // 1. Very first generated token MUST be `<|0.00|>` (`timestamp_begin_id`).
    if (prev.len == 0) return ts_begin;

    const last_was_ts = prev[prev.len - 1] >= ts_begin;
    const penult_was_ts = if (prev.len >= 2) (prev[prev.len - 2] >= ts_begin) else false;

    // Find highest monotonic timestamp emitted so far so timestamps never move backward.
    var max_ts_seen: u32 = ts_begin;
    for (prev) |p| {
        if (p >= ts_begin and p > max_ts_seen) max_ts_seen = p;
    }

    // 2. Two timestamps in a row: if the last token was a timestamp and the one before it was ALSO a timestamp
    //    (or start of sequence), the next token MUST be a text token (or EOT)!
    const must_be_text = last_was_ts and (prev.len == 1 or penult_was_ts);

    var best_text_id: u32 = eot;
    var best_text_v: f32 = -std.math.inf(f32);
    for (0..eot) |i| {
        if (logits[i] > best_text_v) {
            best_text_v = logits[i];
            best_text_id = @intCast(i);
        }
    }
    const eot_v = logits[eot];
    if (!last_was_ts or prev.len > 1) {
        if (eot_v > best_text_v) {
            best_text_v = eot_v;
            best_text_id = eot;
        }
    }

    if (must_be_text) return best_text_id;

    // Also check if sum/max of valid monotonic timestamps beats best text token
    var best_ts_id: u32 = max_ts_seen;
    var best_ts_v: f32 = -std.math.inf(f32);
    const min_next_ts = if (last_was_ts) max_ts_seen + 1 else max_ts_seen;
    var t_id: usize = min_next_ts;
    while (t_id < vocab_size) : (t_id += 1) {
        if (logits[t_id] > best_ts_v) {
            best_ts_v = logits[t_id];
            best_ts_id = @intCast(t_id);
        }
    }

    return if (best_ts_v > best_text_v) best_ts_id else best_text_id;
}

fn hasRepetitionLoop(tokens: []const u32) bool {
    if (tokens.len < 24) return false;
    // Detect 1-, 2-, 3-, or 4-gram repeated 6 times consecutively at the tail.
    inline for (.{ 1, 2, 3, 4 }) |pat_len| {
        const tail = tokens[tokens.len - pat_len * 6 ..];
        var all_match = true;
        for (1..6) |rep| {
            if (!std.mem.eql(u32, tail[0..pat_len], tail[rep * pat_len .. (rep + 1) * pat_len])) {
                all_match = false;
                break;
            }
        }
        if (all_match) return true;
    }
    return false;
}

fn buildSlaneyMel400(allocator: std.mem.Allocator, hann_out: *[400]f32) ![]f32 {
    for (0..400) |i| {
        const phase = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / 400.0;
        hann_out[i] = @floatCast(0.5 - 0.5 * @cos(phase));
    }
    const dense = try allocator.alloc(f32, @as(usize, n_mels) * whisper_n_freq);
    @memset(dense, 0.0);

    const mel_min = mel_mod.hzToMelSlaney(0.0);
    const mel_max = mel_mod.hzToMelSlaney(8000.0);
    var hz_pts: [n_mels + 2]f64 = undefined;
    for (0..(n_mels + 2)) |i| {
        const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_mels + 1));
        hz_pts[i] = mel_mod.melToHzSlaney(mel_min + frac * (mel_max - mel_min));
    }
    for (0..n_mels) |m| {
        const fl = hz_pts[m];
        const fc = hz_pts[m + 1];
        const fr = hz_pts[m + 2];
        const enorm = 2.0 / (fr - fl);
        for (0..whisper_n_freq) |b| {
            const freq = @as(f64, @floatFromInt(b * 16000)) / 400.0;
            const lo = (freq - fl) / @max(fc - fl, 1e-12);
            const hi = (fr - freq) / @max(fr - fc, 1e-12);
            dense[m * whisper_n_freq + b] = @floatCast(@max(0.0, @min(lo, hi)) * enorm);
        }
    }
    return dense;
}

// ============================================================================
// Safetensors -> Metal BF16 / F32 Upload Helpers (Shared by Whisper & Parakeet)
// ============================================================================

pub fn readScalarAt(tv: st_mod.TensorView, idx: usize) f32 {
    return switch (tv.dtype) {
        .F32 => @bitCast(std.mem.readInt(u32, tv.data[idx * 4 ..][0..4], .little)),
        .F16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, tv.data[idx * 2 ..][0..2], .little)))),
        .BF16 => gemm.bf16ToF32(std.mem.readInt(u16, tv.data[idx * 2 ..][0..2], .little)),
        else => 0.0,
    };
}

pub fn uploadTensorBf16(ctx: metal.MetalCtx, view: *const st_mod.SafetensorsView, name: []const u8) !metal.MetalBuf {
    const tv = view.get(name) orelse return error.MissingSafetensorsWeight;
    const n = tv.numel();
    const buf = try ctx.allocShared(@max(n, 1) * 2);
    errdefer buf.deinit();
    const dst = buf.asSlice(u16)[0..n];
    if (tv.dtype == .BF16) {
        @memcpy(std.mem.sliceAsBytes(dst), tv.data[0 .. n * 2]);
    } else {
        for (0..n) |i| dst[i] = gemm.f32ToBf16(readScalarAt(tv, i));
    }
    return buf;
}

pub fn uploadTensorF32(ctx: metal.MetalCtx, view: *const st_mod.SafetensorsView, name: []const u8) !metal.MetalBuf {
    const tv = view.get(name) orelse return error.MissingSafetensorsWeight;
    const n = tv.numel();
    const buf = try ctx.allocShared(@max(n, 1) * 4);
    errdefer buf.deinit();
    const dst = buf.asSlice(f32)[0..n];
    if (tv.dtype == .F32) {
        @memcpy(std.mem.sliceAsBytes(dst), tv.data[0 .. n * 4]);
    } else {
        for (0..n) |i| dst[i] = readScalarAt(tv, i);
    }
    return buf;
}

fn uploadConv1dTransposedBf16(
    ctx: metal.MetalCtx,
    view: *const st_mod.SafetensorsView,
    name: []const u8,
    oc: usize,
    ic: usize,
    ks: usize,
) !metal.MetalBuf {
    const tv = view.get(name) orelse return error.MissingSafetensorsWeight;
    std.debug.assert(tv.numel() == oc * ic * ks);
    const buf = try ctx.allocShared(oc * ks * ic * 2);
    errdefer buf.deinit();
    const dst = buf.asSlice(u16)[0 .. oc * ks * ic];
    for (0..oc) |o| {
        for (0..ic) |c| {
            for (0..ks) |k| {
                const src_idx = (o * ic + c) * ks + k;
                const dst_idx = (o * ks + k) * ic + c;
                dst[dst_idx] = gemm.f32ToBf16(readScalarAt(tv, src_idx));
            }
        }
    }
    return buf;
}

pub fn readHostTensorF32(allocator: std.mem.Allocator, view: *const st_mod.SafetensorsView, name: []const u8) ![]f32 {
    const tv = view.get(name) orelse return error.MissingSafetensorsWeight;
    const n = tv.numel();
    const dst = try allocator.alloc(f32, n);
    for (0..n) |i| dst[i] = readScalarAt(tv, i);
    return dst;
}

fn readHostTensorBf16Bits(allocator: std.mem.Allocator, view: *const st_mod.SafetensorsView, name: []const u8) ![]u16 {
    const tv = view.get(name) orelse return error.MissingSafetensorsWeight;
    const n = tv.numel();
    const dst = try allocator.alloc(u16, n);
    for (0..n) |i| dst[i] = gemm.f32ToBf16(readScalarAt(tv, i));
    return dst;
}

pub fn uploadFmtBf16(ctx: metal.MetalCtx, view: *const st_mod.SafetensorsView, buf: *[160]u8, comptime fmt: []const u8, args: anytype) !metal.MetalBuf {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return uploadTensorBf16(ctx, view, name);
}

pub fn uploadFmtF32(ctx: metal.MetalCtx, view: *const st_mod.SafetensorsView, buf: *[160]u8, comptime fmt: []const u8, args: anytype) !metal.MetalBuf {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return uploadTensorF32(ctx, view, name);
}
