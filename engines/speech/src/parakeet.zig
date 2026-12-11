//! Real-Weight `parakeet-tdt-0.6b-v3` (`600M` params: 24L FastConformer `d=1024`, 8x 2D-Conv Subsampling,
//! 2L LSTM Predictor `d=640`, Token-Duration Transducer Joint Head `8193 + 5` durations)
//! Metal 4.0 (NAX) Inference Engine for `engines/speech`.
//! Loads HuggingFace `nvidia/parakeet-tdt-0.6b-v3` (`model.safetensors` + `tokenizer.json`) directly.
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
const whisper_mod = @import("whisper.zig");

extern "c" fn kiln_speech_sgemm_nn(
    m: c_int,
    n: c_int,
    k: c_int,
    a: [*]const f32,
    b: [*]const f32,
    c: [*]f32,
) void;

pub const n_mels: u32 = 128;
pub const n_fft: u32 = 512;
pub const n_freq: u32 = 257;
pub const win_length: u32 = 400;
pub const hop_length: u32 = 160;

pub const sub_channels: u32 = 256;
pub const sub_flat_dim: u32 = 4096; // 256 * (128 / 8)
pub const d_model: u32 = 1024;
pub const n_heads: u32 = 8;
pub const head_dim: u32 = 128;
pub const ffn_dim: u32 = 4096;
pub const conv_kernel: u32 = 9;
pub const num_layers: usize = 24;

pub const dec_dim: usize = 640;
pub const lstm_gates: usize = 2560; // 4 * 640 (i, f, g, o)
pub const vocab_size: usize = 8193;
pub const blank_id: u32 = 8192;
pub const num_durations: usize = 5; // {0, 1, 2, 3, 4}
pub const joint_dim: usize = vocab_size + num_durations; // 8198

pub const max_mel_frames: u32 = 3200; // up to 32.0 s per VAD window
pub const max_sub_frames: u32 = 404;
pub const max_rel_pos: u32 = 2 * max_sub_frames - 1;

const ConformerLayer = struct {
    norm_ff1_w: metal.MetalBuf,
    norm_ff1_b: metal.MetalBuf,
    ff1_w1: metal.MetalBuf, // [4096, 1024] BF16
    ff1_w2: metal.MetalBuf, // [1024, 4096] BF16

    norm_attn_w: metal.MetalBuf,
    norm_attn_b: metal.MetalBuf,
    q_w: metal.MetalBuf,     // [1024, 1024] BF16
    k_w: metal.MetalBuf,     // [1024, 1024] BF16
    v_w: metal.MetalBuf,     // [1024, 1024] BF16
    rel_k_w: metal.MetalBuf, // [1024, 1024] BF16
    o_w: metal.MetalBuf,     // [1024, 1024] BF16
    bias_u: metal.MetalBuf,  // [8, 128] F32
    bias_v: metal.MetalBuf,  // [8, 128] F32

    norm_conv_w: metal.MetalBuf,
    norm_conv_b: metal.MetalBuf,
    pw1_w: metal.MetalBuf,    // [2048, 1024] BF16 (squeezed from [2048, 1024, 1])
    dw_w: metal.MetalBuf,     // [1024, 9] BF16 (squeezed from [1024, 1, 9])
    bn_gamma: metal.MetalBuf, // [1024] F32 folded BatchNorm1d scale
    bn_beta: metal.MetalBuf,  // [1024] F32 folded BatchNorm1d bias
    pw2_w: metal.MetalBuf,    // [1024, 1024] BF16 (squeezed from [1024, 1024, 1])

    norm_ff2_w: metal.MetalBuf,
    norm_ff2_b: metal.MetalBuf,
    ff2_w1: metal.MetalBuf, // [4096, 1024] BF16
    ff2_w2: metal.MetalBuf, // [1024, 4096] BF16

    norm_out_w: metal.MetalBuf,
    norm_out_b: metal.MetalBuf,

    fn deinit(self: *ConformerLayer) void {
        self.norm_ff1_w.deinit();
        self.norm_ff1_b.deinit();
        self.ff1_w1.deinit();
        self.ff1_w2.deinit();
        self.norm_attn_w.deinit();
        self.norm_attn_b.deinit();
        self.q_w.deinit();
        self.k_w.deinit();
        self.v_w.deinit();
        self.rel_k_w.deinit();
        self.o_w.deinit();
        self.bias_u.deinit();
        self.bias_v.deinit();
        self.norm_conv_w.deinit();
        self.norm_conv_b.deinit();
        self.pw1_w.deinit();
        self.dw_w.deinit();
        self.bn_gamma.deinit();
        self.bn_beta.deinit();
        self.pw2_w.deinit();
        self.norm_ff2_w.deinit();
        self.norm_ff2_b.deinit();
        self.ff2_w1.deinit();
        self.ff2_w2.deinit();
        self.norm_out_w.deinit();
        self.norm_out_b.deinit();
    }
};

pub const ParakeetTdtModel = struct {
    allocator: std.mem.Allocator,
    tok: tok_mod.SpeechTokenizer,

    // Preprocessor tables (symmetric Hann 400 + Slaney 128x257 Mel + RelPos inv_freq)
    hann_sym_400: [400]f32,
    mel_512: []f32, // [128 * 257]
    inv_freq: [512]f32,

    // Metal 4.0 Kernels
    k_conv2d: metal.KernelId,
    k_ctf_to_tcf: metal.KernelId,
    k_ln: metal.KernelId,
    k_act: metal.KernelId,
    k_add_scaled: metal.KernelId,
    k_relpos_mha: metal.KernelId,
    k_conv_mod: metal.KernelId,
    k_gemm_bf16: gemm.Kernel,
    k_gemm_bf16_f32: gemm.Kernel,

    // 2D Conv Subsampling weights (`encoder.subsampling`)
    sub0_w: metal.MetalBuf, // [256, 1, 3, 3] F32
    sub0_b: metal.MetalBuf, // [256] F32
    sub2_w: metal.MetalBuf, // [256, 1, 3, 3] F32 (depthwise)
    sub2_b: metal.MetalBuf, // [256] F32
    sub3_w: metal.MetalBuf, // [256, 256, 1, 1] F32
    sub3_b: metal.MetalBuf, // [256] F32
    sub5_w: metal.MetalBuf, // [256, 1, 3, 3] F32 (depthwise)
    sub5_b: metal.MetalBuf, // [256] F32
    sub6_w: metal.MetalBuf, // [256, 256, 1, 1] F32
    sub6_b: metal.MetalBuf, // [256] F32
    sub_lin_w: metal.MetalBuf, // [1024, 4096] BF16
    sub_lin_b: metal.MetalBuf, // [1024] F32

    // 24 FastConformer Blocks + Encoder Projector
    layers: [num_layers]ConformerLayer,
    enc_proj_w: metal.MetalBuf, // [640, 1024] BF16
    enc_proj_b: metal.MetalBuf, // [640] F32

    // Host FP32 2-Layer LSTM Predictor + TDT Joint Head (runs ~30 sparse steps per window with zero CB latency!)
    dec_embed: []f32,     // [8193 * 640]
    lstm_w_ih0: []f32,    // [2560 * 640]
    lstm_w_hh0: []f32,    // [2560 * 640]
    lstm_b0: []f32,       // [2560] (bias_ih_l0 + bias_hh_l0 pre-summed)
    lstm_w_ih1: []f32,    // [2560 * 640]
    lstm_w_hh1: []f32,    // [2560 * 640]
    lstm_b1: []f32,       // [2560] (bias_ih_l1 + bias_hh_l1 pre-summed)
    dec_proj_w: []f32,    // [640 * 640]
    dec_proj_b: []f32,    // [640]
    joint_w: []f32,       // [8198 * 640]
    joint_b: []f32,       // [8198]

    // Pre-allocated zero-malloc GPU scratchpad
    sub_buf_a: metal.MetalBuf,      // max([1, 3200, 128], [256, 801, 32]) F32 = 256 * 804 * 32 * 4 (~26 MiB)
    sub_buf_b: metal.MetalBuf,      // [256, 1602, 64] F32 (~105 MiB)
    sub_flat_bf16: metal.MetalBuf,  // [max_sub_frames, 4096] BF16
    pos_emb_bf16: metal.MetalBuf,   // [max_rel_pos, 1024] BF16
    rel_k_bf16: metal.MetalBuf,     // [max_rel_pos, 1024] BF16
    valid_lens_gpu: metal.MetalBuf, // [4] u32
    enc_x: metal.MetalBuf,          // [max_sub_frames, 1024] BF16
    enc_alt: metal.MetalBuf,        // [max_sub_frames, 1024] BF16
    enc_norm: metal.MetalBuf,       // [max_sub_frames, 1024] BF16
    enc_tmp: metal.MetalBuf,        // [max_sub_frames, 1024] BF16
    enc_q: metal.MetalBuf,          // [max_sub_frames, 1024] BF16
    enc_k: metal.MetalBuf,          // [max_sub_frames, 1024] BF16
    enc_v: metal.MetalBuf,          // [max_sub_frames, 1024] BF16
    enc_glu: metal.MetalBuf,        // [max_sub_frames, 2048] BF16
    enc_ff: metal.MetalBuf,         // [max_sub_frames, 4096] BF16
    enc_proj_out: metal.MetalBuf,   // [max_sub_frames, 640] F32

    pub fn load(allocator: std.mem.Allocator, io: std.Io, ctx: metal.MetalCtx, model_dir: []const u8) !*ParakeetTdtModel {
        var path_buf: [4096]u8 = undefined;
        const tok_path = try std.fmt.bufPrint(&path_buf, "{s}/tokenizer.json", .{model_dir});
        var tok = try tok_mod.SpeechTokenizer.loadFromFile(allocator, io, tok_path);
        errdefer tok.deinit();

        const st_path = try std.fmt.bufPrint(&path_buf, "{s}/model.safetensors", .{model_dir});
        const region = try mmap_mod.MmapRegion.openReadOnly(st_path, .sequential);
        defer region.deinit();
        var view = try st_mod.SafetensorsView.parse(allocator, region.bytes);
        defer view.deinit(allocator);

        const self = try allocator.create(ParakeetTdtModel);
        errdefer allocator.destroy(self);
        self.allocator = allocator;
        self.tok = tok;

        // Symmetric Hann (`torch.hann_window(400, periodic=False)`) + Slaney 128-Mel (512-pt FFT)
        for (0..400) |i| {
            const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / 399.0;
            self.hann_sym_400[i] = @floatCast(0.5 - 0.5 * @cos(ang));
        }
        const fb = try mel_mod.FilterbankTables.init(allocator, n_mels);
        self.mel_512 = fb.dense_weights;
        allocator.free(fb.sparse_filters);
        allocator.free(fb.sparse_weights);
        errdefer allocator.free(self.mel_512);

        for (0..512) |i| {
            const exp_frac = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(d_model));
            self.inv_freq[i] = @floatCast(1.0 / std.math.pow(f64, 10000.0, exp_frac));
        }

        // Load Metal 4.0 kernels
        self.k_conv2d = try ctx.getKernel("speech_conv2d_f32");
        self.k_ctf_to_tcf = try ctx.getKernel("speech_ctf_to_tcf_bf16");
        self.k_ln = try ctx.getKernel("speech_layernorm_bf16");
        self.k_act = try ctx.getKernel("speech_activation_inplace_bf16");
        self.k_add_scaled = try ctx.getKernel("speech_add_scaled_bf16");
        self.k_relpos_mha = try ctx.getKernel("speech_parakeet_relpos_mha_bf16");
        self.k_conv_mod = try ctx.getKernel("speech_parakeet_conv_glu_dw_bn_silu_bf16");
        self.k_gemm_bf16 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_nax);
        self.k_gemm_bf16_f32 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_nax);

        // Subsampling weights
        self.sub0_w = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.0.weight");
        self.sub0_b = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.0.bias");
        self.sub2_w = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.2.weight");
        self.sub2_b = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.2.bias");
        self.sub3_w = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.3.weight");
        self.sub3_b = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.3.bias");
        self.sub5_w = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.5.weight");
        self.sub5_b = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.5.bias");
        self.sub6_w = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.6.weight");
        self.sub6_b = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.layers.6.bias");
        self.sub_lin_w = try whisper_mod.uploadTensorBf16(ctx, &view, "encoder.subsampling.linear.weight");
        self.sub_lin_b = try whisper_mod.uploadTensorF32(ctx, &view, "encoder.subsampling.linear.bias");

        // 24 FastConformer layers
        var nbuf: [160]u8 = undefined;
        for (0..num_layers) |l| {
            const bn = try uploadFoldedBatchNorm(allocator, ctx, &view, &nbuf, l, 1e-5);
            self.layers[l] = .{
                .norm_ff1_w = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_feed_forward1.weight", .{l}),
                .norm_ff1_b = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_feed_forward1.bias", .{l}),
                .ff1_w1 = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.feed_forward1.linear1.weight", .{l}),
                .ff1_w2 = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.feed_forward1.linear2.weight", .{l}),

                .norm_attn_w = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_self_att.weight", .{l}),
                .norm_attn_b = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_self_att.bias", .{l}),
                .q_w = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.self_attn.q_proj.weight", .{l}),
                .k_w = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.self_attn.k_proj.weight", .{l}),
                .v_w = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.self_attn.v_proj.weight", .{l}),
                .rel_k_w = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.self_attn.relative_k_proj.weight", .{l}),
                .o_w = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.self_attn.o_proj.weight", .{l}),
                .bias_u = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.self_attn.bias_u", .{l}),
                .bias_v = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.self_attn.bias_v", .{l}),

                .norm_conv_w = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_conv.weight", .{l}),
                .norm_conv_b = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_conv.bias", .{l}),
                .pw1_w = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.conv.pointwise_conv1.weight", .{l}),
                .dw_w = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.conv.depthwise_conv.weight", .{l}),
                .bn_gamma = bn.gamma,
                .bn_beta = bn.beta,
                .pw2_w = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.conv.pointwise_conv2.weight", .{l}),

                .norm_ff2_w = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_feed_forward2.weight", .{l}),
                .norm_ff2_b = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_feed_forward2.bias", .{l}),
                .ff2_w1 = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.feed_forward2.linear1.weight", .{l}),
                .ff2_w2 = try whisper_mod.uploadFmtBf16(ctx, &view, &nbuf, "encoder.layers.{d}.feed_forward2.linear2.weight", .{l}),

                .norm_out_w = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_out.weight", .{l}),
                .norm_out_b = try whisper_mod.uploadFmtF32(ctx, &view, &nbuf, "encoder.layers.{d}.norm_out.bias", .{l}),
            };
        }

        self.enc_proj_w = try whisper_mod.uploadTensorBf16(ctx, &view, "encoder_projector.weight");
        self.enc_proj_b = try whisper_mod.uploadTensorF32(ctx, &view, "encoder_projector.bias");

        // Host LSTM Predictor + TDT Joint weights
        self.dec_embed = try whisper_mod.readHostTensorF32(allocator, &view, "decoder.embedding.weight");
        errdefer allocator.free(self.dec_embed);
        self.lstm_w_ih0 = try whisper_mod.readHostTensorF32(allocator, &view, "decoder.lstm.weight_ih_l0");
        errdefer allocator.free(self.lstm_w_ih0);
        self.lstm_w_hh0 = try whisper_mod.readHostTensorF32(allocator, &view, "decoder.lstm.weight_hh_l0");
        errdefer allocator.free(self.lstm_w_hh0);
        self.lstm_b0 = try readSummedBiasF32(allocator, &view, "decoder.lstm.bias_ih_l0", "decoder.lstm.bias_hh_l0");
        errdefer allocator.free(self.lstm_b0);

        self.lstm_w_ih1 = try whisper_mod.readHostTensorF32(allocator, &view, "decoder.lstm.weight_ih_l1");
        errdefer allocator.free(self.lstm_w_ih1);
        self.lstm_w_hh1 = try whisper_mod.readHostTensorF32(allocator, &view, "decoder.lstm.weight_hh_l1");
        errdefer allocator.free(self.lstm_w_hh1);
        self.lstm_b1 = try readSummedBiasF32(allocator, &view, "decoder.lstm.bias_ih_l1", "decoder.lstm.bias_hh_l1");
        errdefer allocator.free(self.lstm_b1);

        self.dec_proj_w = try whisper_mod.readHostTensorF32(allocator, &view, "decoder.decoder_projector.weight");
        errdefer allocator.free(self.dec_proj_w);
        self.dec_proj_b = try whisper_mod.readHostTensorF32(allocator, &view, "decoder.decoder_projector.bias");
        errdefer allocator.free(self.dec_proj_b);
        self.joint_w = try whisper_mod.readHostTensorF32(allocator, &view, "joint.head.weight");
        errdefer allocator.free(self.joint_w);
        self.joint_b = try whisper_mod.readHostTensorF32(allocator, &view, "joint.head.bias");
        errdefer allocator.free(self.joint_b);

        // Scratchpad allocations
        const max_t1: usize = (max_mel_frames - 1) / 2 + 1; // 1600
        const max_t2: usize = (max_t1 - 1) / 2 + 1;         // 800
        const sub_a_elems: usize = @max(@as(usize, max_mel_frames) * n_mels, @as(usize, sub_channels) * max_t2 * 32);
        const sub_b_elems: usize = @as(usize, sub_channels) * max_t1 * 64;
        self.sub_buf_a = try ctx.allocShared(sub_a_elems * 4);
        self.sub_buf_b = try ctx.allocShared(sub_b_elems * 4);
        self.sub_flat_bf16 = try ctx.allocShared(@as(usize, max_sub_frames) * sub_flat_dim * 2);
        self.pos_emb_bf16 = try ctx.allocShared(@as(usize, max_rel_pos) * d_model * 2);
        self.rel_k_bf16 = try ctx.allocShared(@as(usize, max_rel_pos) * d_model * 2);
        self.valid_lens_gpu = try ctx.allocShared(16);
        self.enc_x = try ctx.allocShared(@as(usize, max_sub_frames) * d_model * 2);
        self.enc_alt = try ctx.allocShared(@as(usize, max_sub_frames) * d_model * 2);
        self.enc_norm = try ctx.allocShared(@as(usize, max_sub_frames) * d_model * 2);
        self.enc_tmp = try ctx.allocShared(@as(usize, max_sub_frames) * d_model * 2);
        self.enc_q = try ctx.allocShared(@as(usize, max_sub_frames) * d_model * 2);
        self.enc_k = try ctx.allocShared(@as(usize, max_sub_frames) * d_model * 2);
        self.enc_v = try ctx.allocShared(@as(usize, max_sub_frames) * d_model * 2);
        self.enc_glu = try ctx.allocShared(@as(usize, max_sub_frames) * 2 * d_model * 2);
        self.enc_ff = try ctx.allocShared(@as(usize, max_sub_frames) * ffn_dim * 2);
        self.enc_proj_out = try ctx.allocShared(@as(usize, max_sub_frames) * dec_dim * 4);

        return self;
    }

    pub fn deinit(self: *ParakeetTdtModel) void {
        const alloc = self.allocator;
        self.tok.deinit();
        alloc.free(self.mel_512);

        self.sub0_w.deinit();
        self.sub0_b.deinit();
        self.sub2_w.deinit();
        self.sub2_b.deinit();
        self.sub3_w.deinit();
        self.sub3_b.deinit();
        self.sub5_w.deinit();
        self.sub5_b.deinit();
        self.sub6_w.deinit();
        self.sub6_b.deinit();
        self.sub_lin_w.deinit();
        self.sub_lin_b.deinit();
        for (&self.layers) |*l| l.deinit();
        self.enc_proj_w.deinit();
        self.enc_proj_b.deinit();

        alloc.free(self.dec_embed);
        alloc.free(self.lstm_w_ih0);
        alloc.free(self.lstm_w_hh0);
        alloc.free(self.lstm_b0);
        alloc.free(self.lstm_w_ih1);
        alloc.free(self.lstm_w_hh1);
        alloc.free(self.lstm_b1);
        alloc.free(self.dec_proj_w);
        alloc.free(self.dec_proj_b);
        alloc.free(self.joint_w);
        alloc.free(self.joint_b);

        self.sub_buf_a.deinit();
        self.sub_buf_b.deinit();
        self.sub_flat_bf16.deinit();
        self.pos_emb_bf16.deinit();
        self.rel_k_bf16.deinit();
        self.valid_lens_gpu.deinit();
        self.enc_x.deinit();
        self.enc_alt.deinit();
        self.enc_norm.deinit();
        self.enc_tmp.deinit();
        self.enc_q.deinit();
        self.enc_k.deinit();
        self.enc_v.deinit();
        self.enc_glu.deinit();
        self.enc_ff.deinit();
        self.enc_proj_out.deinit();

        alloc.destroy(self);
    }

    /// Transcribes a <= 30.0 s 16 kHz PCM window starting at `window_start_s` into timed UTF-8 words.
    pub fn transcribeWindow(
        self: *ParakeetTdtModel,
        ctx: metal.MetalCtx,
        pcm_window: []const f32,
        window_start_s: f64,
        out_words: *std.ArrayList(diarize.WordTiming),
    ) !f64 {
        const max_samples: usize = @as(usize, max_mel_frames) * hop_length;
        const pcm = pcm_window[0..@min(pcm_window.len, max_samples)];
        const t0_usize = pcm.len / hop_length;
        if (t0_usize < 2) return 0.0;

        const t0: u32 = @intCast(t0_usize);
        try self.extractParakeetMelF32(pcm, t0, self.sub_buf_a.asSlice(f32)[0 .. t0_usize * n_mels]);

        const t1: u32 = (t0 - 1) / 2 + 1;
        const t2: u32 = (t1 - 1) / 2 + 1;
        const t3: u32 = (t2 - 1) / 2 + 1;
        const rel_len: u32 = 2 * t3 - 1;

        // Populate relative sinusoidal positional embeddings [2 * T3 - 1, 1024] in UMA
        self.fillRelPosEmbeddingsBf16(t3, self.pos_emb_bf16.asSlice(u16)[0 .. @as(usize, rel_len) * d_model]);
        self.valid_lens_gpu.asSlice(u32)[0] = t3;

        // Encode entire 2D Subsampling + 24-Layer FastConformer + Encoder Projector inside ONE Command Buffer!
        try ctx.begin(false);
        errdefer ctx.discard();

        // Subsampling Conv2d chain: [1, T0, 128] -> [256, T3, 16] -> [T3, 4096] BF16 -> [T3, 1024] BF16
        self.dispatchConv2d(ctx, &self.sub_buf_a, &self.sub0_w, &self.sub0_b, &self.sub_buf_b, .{
            .in_c = 1, .out_c = sub_channels, .in_h = t0, .in_w = 128, .out_h = t1, .out_w = 64,
            .kh = 3, .kw = 3, .stride = 2, .padding = 1, .groups = 1, .relu = 1,
        });
        self.dispatchConv2d(ctx, &self.sub_buf_b, &self.sub2_w, &self.sub2_b, &self.sub_buf_a, .{
            .in_c = sub_channels, .out_c = sub_channels, .in_h = t1, .in_w = 64, .out_h = t2, .out_w = 32,
            .kh = 3, .kw = 3, .stride = 2, .padding = 1, .groups = sub_channels, .relu = 0,
        });
        self.dispatchConv2d(ctx, &self.sub_buf_a, &self.sub3_w, &self.sub3_b, &self.sub_buf_b, .{
            .in_c = sub_channels, .out_c = sub_channels, .in_h = t2, .in_w = 32, .out_h = t2, .out_w = 32,
            .kh = 1, .kw = 1, .stride = 1, .padding = 0, .groups = 1, .relu = 1,
        });
        self.dispatchConv2d(ctx, &self.sub_buf_b, &self.sub5_w, &self.sub5_b, &self.sub_buf_a, .{
            .in_c = sub_channels, .out_c = sub_channels, .in_h = t2, .in_w = 32, .out_h = t3, .out_w = 16,
            .kh = 3, .kw = 3, .stride = 2, .padding = 1, .groups = sub_channels, .relu = 0,
        });
        self.dispatchConv2d(ctx, &self.sub_buf_a, &self.sub6_w, &self.sub6_b, &self.sub_buf_b, .{
            .in_c = sub_channels, .out_c = sub_channels, .in_h = t3, .in_w = 16, .out_h = t3, .out_w = 16,
            .kh = 1, .kw = 1, .stride = 1, .padding = 0, .groups = 1, .relu = 1,
        });

        const tf_p: speech_abi.SpeechConv2dParams = .{
            .in_c = sub_channels, .out_c = sub_channels, .in_h = t3, .in_w = 16, .out_h = t3, .out_w = 16,
            .kh = 1, .kw = 1, .stride = 1, .padding = 0, .groups = 1, .relu = 0,
        };
        ctx.setBuf(&self.sub_buf_b, 0, 0);
        ctx.setBuf(&self.sub_flat_bf16, 0, 1);
        ctx.setParams(speech_abi.SpeechConv2dParams, &tf_p, 2);
        ctx.dispatchThreadgroups(self.k_ctf_to_tcf, .{ sub_flat_dim / 64, (t3 + 1) / 2, 1 }, .{ 64, 2, 1 });

        const sub_flat_sl = try metal.BufferSlice.whole(&self.sub_flat_bf16).subslice(0, @as(usize, t3) * sub_flat_dim * 2);
        const x_bytes = @as(usize, t3) * d_model * 2;
        var cur_x: *const metal.MetalBuf = &self.enc_x;
        var alt_x: *const metal.MetalBuf = &self.enc_alt;

        try gemm.dispatch(
            ctx,
            self.k_gemm_bf16,
            .{ .M = t3, .N = d_model, .K = sub_flat_dim, .flags = gemm.flag_bias_f32 },
            sub_flat_sl,
            metal.BufferSlice.whole(&self.sub_lin_w),
            try metal.BufferSlice.whole(cur_x).subslice(0, x_bytes),
            metal.BufferSlice.whole(&self.sub_lin_b),
        );

        const norm_sl = try metal.BufferSlice.whole(&self.enc_norm).subslice(0, x_bytes);
        const tmp_sl = try metal.BufferSlice.whole(&self.enc_tmp).subslice(0, x_bytes);
        const q_sl = try metal.BufferSlice.whole(&self.enc_q).subslice(0, x_bytes);
        const k_sl = try metal.BufferSlice.whole(&self.enc_k).subslice(0, x_bytes);
        const v_sl = try metal.BufferSlice.whole(&self.enc_v).subslice(0, x_bytes);
        const glu_sl = try metal.BufferSlice.whole(&self.enc_glu).subslice(0, @as(usize, t3) * 2 * d_model * 2);
        const ff_sl = try metal.BufferSlice.whole(&self.enc_ff).subslice(0, @as(usize, t3) * ffn_dim * 2);
        const pos_sl = try metal.BufferSlice.whole(&self.pos_emb_bf16).subslice(0, @as(usize, rel_len) * d_model * 2);
        const rel_k_sl = try metal.BufferSlice.whole(&self.rel_k_bf16).subslice(0, @as(usize, rel_len) * d_model * 2);

        const lnp: speech_abi.SpeechLayerNormParams = .{ .rows = t3, .dim = d_model, .eps = 1e-5, ._pad0 = 0 };
        const ln_grid: metal.Grid = .{ (t3 + 3) / 4, 1, 1 };
        const silu_ff_p: speech_abi.SpeechElemwiseParams = .{ .count = t3 * ffn_dim, .alpha = 1.0, .mode = 1, ._pad0 = 0 };
        const half_res_p: speech_abi.SpeechElemwiseParams = .{ .count = t3 * d_model, .alpha = 0.5, .mode = 0, ._pad0 = 0 };
        const rel_mha_p: speech_abi.SpeechRelPosMhaParams = .{
            .batch = 1,
            .seq_len = t3,
            .num_heads = n_heads,
            .head_dim = head_dim,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
            ._pad0 = 0,
            ._pad1 = 0,
            ._pad2 = 0,
        };
        const conv_p: speech_abi.SpeechParakeetConvParams = .{
            .batch = 1,
            .seq_len = t3,
            .channels = d_model,
            .kernel_size = conv_kernel,
        };

        for (&self.layers) |*layer| {
            const cur_x_sl = try metal.BufferSlice.whole(cur_x).subslice(0, x_bytes);
            const alt_x_sl = try metal.BufferSlice.whole(alt_x).subslice(0, x_bytes);

            // 1. FeedForward 1 (0.5x Macaron step)
            ctx.setBuf(cur_x, 0, 0);
            ctx.setBuf(&layer.norm_ff1_w, 0, 1);
            ctx.setBuf(&layer.norm_ff1_b, 0, 2);
            ctx.setBuf(&self.enc_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(self.k_ln, ln_grid, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = ffn_dim, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&layer.ff1_w1), ff_sl, null);
            ctx.setBuf(&self.enc_ff, 0, 0);
            ctx.setParams(speech_abi.SpeechElemwiseParams, &silu_ff_p, 1);
            ctx.dispatchThreadgroups(self.k_act, .{ (t3 * ffn_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = d_model, .K = ffn_dim, .flags = 0 }, ff_sl, metal.BufferSlice.whole(&layer.ff1_w2), tmp_sl, null);
            ctx.setBuf(&self.enc_tmp, 0, 0);
            ctx.setBuf(cur_x, 0, 1);
            ctx.setParams(speech_abi.SpeechElemwiseParams, &half_res_p, 2);
            ctx.dispatchThreadgroups(self.k_add_scaled, .{ (t3 * d_model + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            // 2. Transformer-XL Relative Positional Multi-Head Self-Attention
            ctx.setBuf(cur_x, 0, 0);
            ctx.setBuf(&layer.norm_attn_w, 0, 1);
            ctx.setBuf(&layer.norm_attn_b, 0, 2);
            ctx.setBuf(&self.enc_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(self.k_ln, ln_grid, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = d_model, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&layer.q_w), q_sl, null);
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = d_model, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&layer.k_w), k_sl, null);
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = d_model, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&layer.v_w), v_sl, null);
            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = rel_len, .N = d_model, .K = d_model, .flags = 0 }, pos_sl, metal.BufferSlice.whole(&layer.rel_k_w), rel_k_sl, null);

            ctx.setBuf(&self.enc_q, 0, 0);
            ctx.setBuf(&self.enc_k, 0, 1);
            ctx.setBuf(&self.enc_v, 0, 2);
            ctx.setBuf(&self.rel_k_bf16, 0, 3);
            ctx.setBuf(&layer.bias_u, 0, 4);
            ctx.setBuf(&layer.bias_v, 0, 5);
            ctx.setBuf(&self.valid_lens_gpu, 0, 6);
            ctx.setBuf(&self.enc_tmp, 0, 7);
            ctx.setParams(speech_abi.SpeechRelPosMhaParams, &rel_mha_p, 8);
            ctx.dispatchThreadgroups(self.k_relpos_mha, .{ (t3 + 3) / 4, n_heads, 1 }, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = d_model, .K = d_model, .flags = gemm.flag_residual }, tmp_sl, metal.BufferSlice.whole(&layer.o_w), cur_x_sl, null);

            // 3. Conformer Convolution Module (GLU -> DWConv k=9 -> Folded BN -> SiLU -> PWConv)
            ctx.setBuf(cur_x, 0, 0);
            ctx.setBuf(&layer.norm_conv_w, 0, 1);
            ctx.setBuf(&layer.norm_conv_b, 0, 2);
            ctx.setBuf(&self.enc_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(self.k_ln, ln_grid, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = 2 * d_model, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&layer.pw1_w), glu_sl, null);

            ctx.setBuf(&self.enc_glu, 0, 0);
            ctx.setBuf(&layer.dw_w, 0, 1);
            ctx.setBuf(&layer.bn_gamma, 0, 2);
            ctx.setBuf(&layer.bn_beta, 0, 3);
            ctx.setBuf(&self.valid_lens_gpu, 0, 4);
            ctx.setBuf(&self.enc_tmp, 0, 5);
            ctx.setParams(speech_abi.SpeechParakeetConvParams, &conv_p, 6);
            ctx.dispatchThreadgroups(self.k_conv_mod, .{ d_model / 32, (t3 + 3) / 4, 1 }, .{ 32, 4, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = d_model, .K = d_model, .flags = gemm.flag_residual }, tmp_sl, metal.BufferSlice.whole(&layer.pw2_w), cur_x_sl, null);

            // 4. FeedForward 2 (0.5x Macaron step)
            ctx.setBuf(cur_x, 0, 0);
            ctx.setBuf(&layer.norm_ff2_w, 0, 1);
            ctx.setBuf(&layer.norm_ff2_b, 0, 2);
            ctx.setBuf(&self.enc_norm, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(self.k_ln, ln_grid, .{ 128, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = ffn_dim, .K = d_model, .flags = 0 }, norm_sl, metal.BufferSlice.whole(&layer.ff2_w1), ff_sl, null);
            ctx.setBuf(&self.enc_ff, 0, 0);
            ctx.setParams(speech_abi.SpeechElemwiseParams, &silu_ff_p, 1);
            ctx.dispatchThreadgroups(self.k_act, .{ (t3 * ffn_dim + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            try gemm.dispatch(ctx, self.k_gemm_bf16, .{ .M = t3, .N = d_model, .K = ffn_dim, .flags = 0 }, ff_sl, metal.BufferSlice.whole(&layer.ff2_w2), tmp_sl, null);
            ctx.setBuf(&self.enc_tmp, 0, 0);
            ctx.setBuf(cur_x, 0, 1);
            ctx.setParams(speech_abi.SpeechElemwiseParams, &half_res_p, 2);
            ctx.dispatchThreadgroups(self.k_add_scaled, .{ (t3 * d_model + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

            // 5. Final Block LayerNorm (`norm_out`: cur_x -> alt_x, then swap!)
            _ = alt_x_sl;
            ctx.setBuf(cur_x, 0, 0);
            ctx.setBuf(&layer.norm_out_w, 0, 1);
            ctx.setBuf(&layer.norm_out_b, 0, 2);
            ctx.setBuf(alt_x, 0, 3);
            ctx.setParams(speech_abi.SpeechLayerNormParams, &lnp, 4);
            ctx.dispatchThreadgroups(self.k_ln, ln_grid, .{ 128, 1, 1 });

            const sw = cur_x;
            cur_x = alt_x;
            alt_x = sw;
        }

        // Encoder Projector (`[T3, 1024]` BF16 -> `[T3, 640]` FP32)
        const final_x_sl = try metal.BufferSlice.whole(cur_x).subslice(0, x_bytes);
        const proj_out_sl = try metal.BufferSlice.whole(&self.enc_proj_out).subslice(0, @as(usize, t3) * dec_dim * 4);
        try gemm.dispatch(
            ctx,
            self.k_gemm_bf16_f32,
            .{ .M = t3, .N = @intCast(dec_dim), .K = d_model, .flags = gemm.flag_bias_f32 },
            final_x_sl,
            metal.BufferSlice.whole(&self.enc_proj_w),
            proj_out_sl,
            metal.BufferSlice.whole(&self.enc_proj_b),
        );

        const gpu_ms = try ctx.commitWait();

        // TDT Duration-Skipping Greedy Decoding + Metaspace Subword-to-Word Coalescing
        const enc_proj = self.enc_proj_out.asSlice(f32)[0 .. @as(usize, t3) * dec_dim];
        try self.decodeTdtWindow(enc_proj, t3, window_start_s, out_words);
        return gpu_ms;
    }

    fn dispatchConv2d(
        self: *const ParakeetTdtModel,
        ctx: metal.MetalCtx,
        x: *const metal.MetalBuf,
        w: *const metal.MetalBuf,
        b: *const metal.MetalBuf,
        y: *const metal.MetalBuf,
        p: speech_abi.SpeechConv2dParams,
    ) void {
        ctx.setBuf(x, 0, 0);
        ctx.setBuf(w, 0, 1);
        ctx.setBuf(b, 0, 2);
        ctx.setBuf(y, 0, 3);
        ctx.setParams(speech_abi.SpeechConv2dParams, &p, 4);
        ctx.dispatchThreadgroups(
            self.k_conv2d,
            .{ (p.out_w + 15) / 16, (p.out_h + 3) / 4, p.out_c },
            .{ 16, 4, 1 },
        );
    }

    fn fillRelPosEmbeddingsBf16(self: *const ParakeetTdtModel, seq_len: u32, dst: []u16) void {
        const rel_len = 2 * seq_len - 1;
        for (0..rel_len) |p| {
            const pos_id: f32 = @as(f32, @floatFromInt(seq_len - 1)) - @as(f32, @floatFromInt(p));
            const row = dst[p * d_model .. (p + 1) * d_model];
            for (0..512) |i| {
                const ang = pos_id * self.inv_freq[i];
                row[2 * i] = gemm.f32ToBf16(@sin(ang));
                row[2 * i + 1] = gemm.f32ToBf16(@cos(ang));
            }
        }
    }

    fn decodeTdtWindow(
        self: *const ParakeetTdtModel,
        enc_proj: []const f32,
        t3: u32,
        window_start_s: f64,
        out_words: *std.ArrayList(diarize.WordTiming),
    ) !void {
        var h0: [dec_dim]f32 = @splat(0.0);
        var c0: [dec_dim]f32 = @splat(0.0);
        var h1: [dec_dim]f32 = @splat(0.0);
        var c1: [dec_dim]f32 = @splat(0.0);
        var dec_proj: [dec_dim]f32 = undefined;

        // Initialize predictor cache by stepping `decoder_start_token_id = blank_id (8192)` once from zero state.
        self.stepPredictor(blank_id, &h0, &c0, &h1, &c1, &dec_proj);

        var timed: std.ArrayList(tok_mod.TimedToken) = .empty;
        defer timed.deinit(self.allocator);

        var joint_act: [dec_dim]f32 = undefined;
        var logits: [joint_dim]f32 = undefined;
        var t: u32 = 0;
        var symbols_at_frame: u32 = 0;
        const frame_s: f64 = 0.080; // 8x subsampling * 10 ms

        while (t < t3) {
            const enc_t = enc_proj[@as(usize, t) * dec_dim .. (@as(usize, t) + 1) * dec_dim];
            for (0..dec_dim) |i| {
                joint_act[i] = @max(enc_t[i] + dec_proj[i], 0.0); // ReLU joint activation
            }

            // Apple AMX (`cblas_sgemm`) over `joint.head` [8198, 640]: [0..8193] tokens, [8193..8198] TDT durations
            kiln_speech_sgemm_nn(@intCast(joint_dim), 1, @intCast(dec_dim), self.joint_w.ptr, &joint_act, &logits);

            var best_tok: u32 = blank_id;
            var best_tok_v: f32 = -std.math.inf(f32);
            for (0..vocab_size) |r| {
                const v = logits[r] + self.joint_b[r];
                if (v > best_tok_v) {
                    best_tok_v = v;
                    best_tok = @intCast(r);
                }
            }

            var best_dur: u32 = 1;
            var best_dur_v: f32 = -std.math.inf(f32);
            for (0..num_durations) |d_idx| {
                const r = vocab_size + d_idx;
                const v = logits[r] + self.joint_b[r];
                if (v > best_dur_v) {
                    best_dur_v = v;
                    best_dur = @intCast(d_idx);
                }
            }

            if (best_tok == blank_id) {
                const step = if (best_dur == 0) @as(u32, 1) else best_dur;
                t += step;
                symbols_at_frame = 0;
            } else {
                const span_frames = @max(@as(u32, 1), best_dur);
                try timed.append(self.allocator, .{
                    .id = best_tok,
                    .start_s = window_start_s + @as(f64, @floatFromInt(t)) * frame_s,
                    .end_s = window_start_s + @as(f64, @floatFromInt(@min(t3, t + span_frames))) * frame_s,
                });

                self.stepPredictor(best_tok, &h0, &c0, &h1, &c1, &dec_proj);

                if (best_dur > 0) {
                    t += best_dur;
                    symbols_at_frame = 0;
                } else {
                    symbols_at_frame += 1;
                    if (symbols_at_frame >= 10) {
                        t += 1;
                        symbols_at_frame = 0;
                    }
                }
            }
        }

        try self.tok.decodeTimedWords(self.allocator, timed.items, out_words);
    }

    fn stepPredictor(
        self: *const ParakeetTdtModel,
        tok_id: u32,
        h0: *[dec_dim]f32,
        c0: *[dec_dim]f32,
        h1: *[dec_dim]f32,
        c1: *[dec_dim]f32,
        dec_proj_out: *[dec_dim]f32,
    ) void {
        const safe_id = @min(@as(usize, tok_id), vocab_size - 1);
        const emb = self.dec_embed[safe_id * dec_dim .. (safe_id + 1) * dec_dim];

        lstmCell640(emb, h0, c0, self.lstm_w_ih0, self.lstm_w_hh0, self.lstm_b0);
        lstmCell640(h0, h1, c1, self.lstm_w_ih1, self.lstm_w_hh1, self.lstm_b1);

        kiln_speech_sgemm_nn(@intCast(dec_dim), 1, @intCast(dec_dim), self.dec_proj_w.ptr, h1, dec_proj_out);
        for (0..dec_dim) |r| {
            dec_proj_out[r] += self.dec_proj_b[r];
        }
    }

    /// Exact `ParakeetFeatureExtractor`: 0.97 preemphasis, zero-pad 256, centered 400-sample symmetric Hann
    /// in 512-pt Radix-2 FFT, Slaney 128-Mel, `ln(mel + 2^-24)`, Bessel `(x - mean) / (std + 1e-5)` over `0..T0`.
    fn extractParakeetMelF32(self: *const ParakeetTdtModel, pcm: []const f32, t0: u32, dst: []f32) !void {
        const n_samples = pcm.len;
        const pad: usize = n_fft / 2; // 256
        var padded = try self.allocator.alloc(f32, n_samples + 2 * pad);
        defer self.allocator.free(padded);
        @memset(padded, 0.0);

        padded[pad] = pcm[0];
        for (1..n_samples) |i| {
            padded[pad + i] = pcm[i] - 0.97 * pcm[i - 1];
        }

        const t0_usize: usize = t0;
        const win_start: usize = (n_fft - win_length) / 2; // 56
        var fre: [512]f32 = undefined;
        var fim: [512]f32 = undefined;
        var pwr: [n_freq]f32 = undefined;

        for (0..t0_usize) |t| {
            @memset(&fre, 0.0);
            @memset(&fim, 0.0);
            const off = t * hop_length;
            for (0..win_length) |i| {
                fre[win_start + i] = padded[off + win_start + i] * self.hann_sym_400[i];
            }
            fft512InPlace(&fre, &fim);

            for (0..n_freq) |k| {
                pwr[k] = fre[k] * fre[k] + fim[k] * fim[k];
            }
            const out_row = dst[t * n_mels .. (t + 1) * n_mels];
            for (0..n_mels) |m| {
                const w_row = self.mel_512[m * n_freq .. (m + 1) * n_freq];
                var acc: f32 = 0.0;
                for (0..n_freq) |k| acc = @mulAdd(f32, pwr[k], w_row[k], acc);
                out_row[m] = @log(acc + 5.960464477539063e-8); // 2^-24
            }
        }

        // Per-feature zero-mean Bessel unit-std normalization over valid frames `0..T0`
        const inv_n = 1.0 / @as(f64, @floatFromInt(t0_usize));
        const inv_nm1 = 1.0 / @as(f64, @floatFromInt(@max(t0_usize - 1, 1)));
        for (0..n_mels) |m| {
            var sum: f64 = 0.0;
            for (0..t0_usize) |t| sum += dst[t * n_mels + m];
            const mean = sum * inv_n;

            var var_acc: f64 = 0.0;
            for (0..t0_usize) |t| {
                const d = @as(f64, dst[t * n_mels + m]) - mean;
                var_acc += d * d;
            }
            const std_v = @sqrt(@max(var_acc * inv_nm1, 0.0));
            const inv_std: f32 = @floatCast(1.0 / (std_v + 1e-5));
            const mean_f: f32 = @floatCast(mean);
            for (0..t0_usize) |t| {
                dst[t * n_mels + m] = (dst[t * n_mels + m] - mean_f) * inv_std;
            }
        }
    }
};

fn lstmCell640(
    x: []const f32,
    h: *[dec_dim]f32,
    c: *[dec_dim]f32,
    w_ih: []const f32,
    w_hh: []const f32,
    bias: []const f32,
) void {
    var gates_ih: [lstm_gates]f32 = undefined;
    var gates_hh: [lstm_gates]f32 = undefined;
    kiln_speech_sgemm_nn(@intCast(lstm_gates), 1, @intCast(dec_dim), w_ih.ptr, x.ptr, &gates_ih);
    kiln_speech_sgemm_nn(@intCast(lstm_gates), 1, @intCast(dec_dim), w_hh.ptr, h, &gates_hh);

    for (0..dec_dim) |idx| {
        const g_i = gates_ih[idx] + gates_hh[idx] + bias[idx];
        const g_f = gates_ih[dec_dim + idx] + gates_hh[dec_dim + idx] + bias[dec_dim + idx];
        const g_g = gates_ih[2 * dec_dim + idx] + gates_hh[2 * dec_dim + idx] + bias[2 * dec_dim + idx];
        const g_o = gates_ih[3 * dec_dim + idx] + gates_hh[3 * dec_dim + idx] + bias[3 * dec_dim + idx];

        const ig = 1.0 / (1.0 + @exp(-g_i));
        const fg = 1.0 / (1.0 + @exp(-g_f));
        const gg = std.math.tanh(g_g);
        const og = 1.0 / (1.0 + @exp(-g_o));
        const cn = fg * c[idx] + ig * gg;
        c[idx] = cn;
        h[idx] = og * std.math.tanh(cn);
    }
}

pub fn fft512InPlace(re: *[512]f32, im: *[512]f32) void {
    var j: usize = 0;
    for (1..512) |i| {
        var bit: usize = 256;
        while ((j & bit) != 0) : (bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std.mem.swap(f32, &re[i], &re[j]);
            std.mem.swap(f32, &im[i], &im[j]);
        }
    }
    var len: usize = 2;
    while (len <= 512) : (len <<= 1) {
        const half = len >> 1;
        const ang = -2.0 * std.math.pi / @as(f64, @floatFromInt(len));
        const wre: f32 = @floatCast(@cos(ang));
        const wim: f32 = @floatCast(@sin(ang));
        var i: usize = 0;
        while (i < 512) : (i += len) {
            var cr: f32 = 1.0;
            var ci: f32 = 0.0;
            for (0..half) |k| {
                const u = i + k;
                const v = u + half;
                const tr = re[v] * cr - im[v] * ci;
                const ti = re[v] * ci + im[v] * cr;
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
                const nr = cr * wre - ci * wim;
                ci = cr * wim + ci * wre;
                cr = nr;
            }
        }
    }
}

fn readSummedBiasF32(
    allocator: std.mem.Allocator,
    view: *const st_mod.SafetensorsView,
    name_a: []const u8,
    name_b: []const u8,
) ![]f32 {
    const a = try whisper_mod.readHostTensorF32(allocator, view, name_a);
    errdefer allocator.free(a);
    const b = try whisper_mod.readHostTensorF32(allocator, view, name_b);
    defer allocator.free(b);
    for (a, b) |*av, bv| av.* += bv;
    return a;
}

const FoldedBnPair = struct {
    gamma: metal.MetalBuf,
    beta: metal.MetalBuf,
};

fn uploadFoldedBatchNorm(
    allocator: std.mem.Allocator,
    ctx: metal.MetalCtx,
    view: *const st_mod.SafetensorsView,
    nbuf: *[160]u8,
    layer_idx: usize,
    eps: f32,
) !FoldedBnPair {
    const w = try whisper_mod.readHostTensorF32(allocator, view, try std.fmt.bufPrint(nbuf, "encoder.layers.{d}.conv.norm.weight", .{layer_idx}));
    defer allocator.free(w);
    const b = try whisper_mod.readHostTensorF32(allocator, view, try std.fmt.bufPrint(nbuf, "encoder.layers.{d}.conv.norm.bias", .{layer_idx}));
    defer allocator.free(b);
    const m = try whisper_mod.readHostTensorF32(allocator, view, try std.fmt.bufPrint(nbuf, "encoder.layers.{d}.conv.norm.running_mean", .{layer_idx}));
    defer allocator.free(m);
    const v = try whisper_mod.readHostTensorF32(allocator, view, try std.fmt.bufPrint(nbuf, "encoder.layers.{d}.conv.norm.running_var", .{layer_idx}));
    defer allocator.free(v);

    var g_buf = try ctx.allocShared(w.len * 4);
    errdefer g_buf.deinit();
    var b_buf = try ctx.allocShared(w.len * 4);
    errdefer b_buf.deinit();

    const gs = g_buf.asSlice(f32)[0..w.len];
    const bs = b_buf.asSlice(f32)[0..w.len];
    for (0..w.len) |i| {
        const g = w[i] / @sqrt(v[i] + eps);
        gs[i] = g;
        bs[i] = b[i] - m[i] * g;
    }
    return .{ .gamma = g_buf, .beta = b_buf };
}
