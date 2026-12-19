//! Full-precision BF16 Metal 4.0 NAX DFlash-2 Speculative Drafter for Muse Glimmer 1.5 30B
//! (`meta-models/Muse-Glimmer-1.5-30B-assistant`: 5 layers, H=6656, I=19968, 32Q/8KV, d=128,
//! block_size=16 -> 15 parallel proposals, CandidateSelector rank=256 top_k=16).
const std = @import("std");
const Allocator = std.mem.Allocator;

const metal = @import("../../../core/metal/metal.zig");
const gemm = @import("../../../core/metal/gemm.zig");
const abi = @import("glimmer_abi");
const specs = @import("specs.zig");
const weights_mod = @import("weights.zig");

const Arch = specs.Arch;
const DFlash2Arch = specs.DFlash2Arch;

pub const DFlash2Kernels = struct {
    gemm_nax: gemm.Kernel,
    gemm_m16: metal.KernelId,
    gemv_bf16: metal.KernelId,
    embed: metal.KernelId,
    rmsnorm: metal.KernelId,
    swiglu: metal.KernelId,
    ctx_kv_write: metal.KernelId,
    conv_prepare: metal.KernelId,
    conv_finish_add_rms: metal.KernelId,
    qk_rope: metal.KernelId,
    attn_splitk: metal.KernelId,
    attn_combine: metal.KernelId,
    topk16_s1: metal.KernelId,
    topk16_s2: metal.KernelId,
    selector_walk: metal.KernelId,

    pub fn load(ctx: metal.MetalCtx) !DFlash2Kernels {
        const k = DFlash2Kernels{
            .gemm_nax = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_nax),
            .gemm_m16 = try ctx.getKernel("glimmer_gemm_bf16_m16_nax"),
            .gemv_bf16 = try ctx.getKernel("glimmer_gemv_bf16"),
            .embed = try ctx.getKernel("glimmer_embed_bf16"),
            .rmsnorm = try ctx.getKernel("glimmer_rmsnorm_bf16"),
            .swiglu = try ctx.getKernel("glimmer_swiglu_bf16"),
            .ctx_kv_write = try ctx.getKernel("glimmer_dflash_ctx_kv_write"),
            .conv_prepare = try ctx.getKernel("glimmer_dflash_conv_prepare"),
            .conv_finish_add_rms = try ctx.getKernel("glimmer_dflash_conv_finish_add_rms"),
            .qk_rope = try ctx.getKernel("glimmer_dflash_qk_rope"),
            .attn_splitk = try ctx.getKernel("glimmer_dflash_attn_splitk"),
            .attn_combine = try ctx.getKernel("glimmer_dflash_attn_combine"),
            .topk16_s1 = try ctx.getKernel("glimmer_topk16_s1_bf16"),
            .topk16_s2 = try ctx.getKernel("glimmer_topk16_s2"),
            .selector_walk = try ctx.getKernel("glimmer_dflash_selector_walk"),
        };
        try (try ctx.pipelineInfo(k.gemm_m16)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k.gemv_bf16)).checkGate(128, 0);
        try (try ctx.pipelineInfo(k.conv_prepare)).checkGate(256, 0);
        try (try ctx.pipelineInfo(k.conv_finish_add_rms)).checkGate(256, 1024);
        try (try ctx.pipelineInfo(k.attn_splitk)).checkGate(128, 0);
        try (try ctx.pipelineInfo(k.topk16_s1)).checkGate(256, 1024);
        try (try ctx.pipelineInfo(k.topk16_s2)).checkGate(256, 1024);
        return k;
    }
};

pub const DFlash2Engine = struct {
    ctx: metal.MetalCtx,
    k: DFlash2Kernels,
    weights: weights_mod.DFlash2Weights,
    max_ctx_rows: u32,

    // Sliding-window context KV ring: [5, 2048, 8, 128] BF16 (~20 MiB each -> 40 MiB total!)
    k_ring: metal.MetalBuf,
    v_ring: metal.MetalBuf,

    // Context materialization scratch (up to min(max_ctx_rows, 2048) rows)
    ctx_fc_buf: metal.MetalBuf, // [max_ctx_rows, 6656] BF16
    ctx_norm_buf: metal.MetalBuf, // [max_ctx_rows, 6656] BF16
    ctx_k_buf: metal.MetalBuf, // [max_ctx_rows, 1024] BF16
    ctx_v_buf: metal.MetalBuf, // [max_ctx_rows, 1024] BF16

    // Draft block forward scratch (B = 16 rows)
    tok_ids_buf: metal.MetalBuf, // [16] u32
    pos_buf: metal.MetalBuf, // [16] u32
    res_buf: metal.MetalBuf, // [16, 6656] BF16
    h_buf: metal.MetalBuf, // [16, 6656] BF16
    h_conv_buf: metal.MetalBuf, // [16, 6656] BF16
    conv_proj_buf: metal.MetalBuf, // [16, 1664] BF16
    conv_d1_buf: metal.MetalBuf, // [16, 2, 416] BF16
    q_buf: metal.MetalBuf, // [16, 4096] BF16
    k_blk_buf: metal.MetalBuf, // [16, 1024] BF16
    v_blk_buf: metal.MetalBuf, // [16, 1024] BF16
    attn_out_buf: metal.MetalBuf, // [16, 4096] BF16
    o_out_buf: metal.MetalBuf, // [16, 6656] BF16
    split_o_buf: metal.MetalBuf, // [16, 32, 16, 128] F32 (4 MiB)
    split_ml_buf: metal.MetalBuf, // [16, 32, 16] float2 (64 KiB)
    mlp_g_buf: metal.MetalBuf, // [16, 19968] BF16
    mlp_u_buf: metal.MetalBuf, // [16, 19968] BF16
    mlp_act_buf: metal.MetalBuf, // [16, 19968] BF16
    mlp_out_buf: metal.MetalBuf, // [16, 6656] BF16

    // CandidateSelector scratch (P = 15 proposal rows)
    logits_buf: metal.MetalBuf, // [15, 202048] BF16 (~5.8 MiB)
    topk_pv_buf: metal.MetalBuf, // [15, 256, 16] F32
    topk_pi_buf: metal.MetalBuf, // [15, 256, 16] u32
    cand_ids_buf: metal.MetalBuf, // [15, 16] u32
    cand_vals_buf: metal.MetalBuf, // [15, 16] F32
    h_proj_buf: metal.MetalBuf, // [15, 256] BF16
    draft_tokens_buf: metal.MetalBuf, // [15] u32

    pub fn init(allocator: Allocator, ctx: metal.MetalCtx, draft_dir: []const u8, max_ctx_rows: u32) !DFlash2Engine {
        const k = try DFlash2Kernels.load(ctx);
        var w = try weights_mod.DFlash2Weights.load(allocator, ctx, draft_dir);
        errdefer w.deinit();

        const mcr: usize = @min(max_ctx_rows, DFlash2Arch.window_size);
        const B: usize = DFlash2Arch.block_size;
        const P: usize = DFlash2Arch.num_proposals;
        const H: usize = DFlash2Arch.hidden_size;
        const I: usize = DFlash2Arch.inter_size;
        const Q: usize = DFlash2Arch.q_dim;
        const KV: usize = DFlash2Arch.kv_dim;
        const ring_bytes: usize = @as(usize, DFlash2Arch.num_layers) * @as(usize, DFlash2Arch.window_size) * KV * 2;

        var k_ring = try allocZero(ctx, ring_bytes);
        errdefer k_ring.deinit();
        var v_ring = try allocZero(ctx, ring_bytes);
        errdefer v_ring.deinit();

        var ctx_fc_buf = try ctx.allocShared(mcr * H * 2);
        errdefer ctx_fc_buf.deinit();
        var ctx_norm_buf = try ctx.allocShared(mcr * H * 2);
        errdefer ctx_norm_buf.deinit();
        var ctx_k_buf = try ctx.allocShared(mcr * KV * 2);
        errdefer ctx_k_buf.deinit();
        var ctx_v_buf = try ctx.allocShared(mcr * KV * 2);
        errdefer ctx_v_buf.deinit();

        var tok_ids_buf = try ctx.allocShared(B * 4);
        errdefer tok_ids_buf.deinit();
        var pos_buf = try ctx.allocShared(B * 4);
        errdefer pos_buf.deinit();
        var res_buf = try ctx.allocShared(B * H * 2);
        errdefer res_buf.deinit();
        var h_buf = try ctx.allocShared(B * H * 2);
        errdefer h_buf.deinit();
        var h_conv_buf = try ctx.allocShared(B * H * 2);
        errdefer h_conv_buf.deinit();
        var conv_proj_buf = try ctx.allocShared(B * DFlash2Arch.conv_proj_out * 2);
        errdefer conv_proj_buf.deinit();
        var conv_d1_buf = try ctx.allocShared(B * DFlash2Arch.conv_kernel_size * DFlash2Arch.conv_num_groups * 2);
        errdefer conv_d1_buf.deinit();
        var q_buf = try ctx.allocShared(B * Q * 2);
        errdefer q_buf.deinit();
        var k_blk_buf = try ctx.allocShared(B * KV * 2);
        errdefer k_blk_buf.deinit();
        var v_blk_buf = try ctx.allocShared(B * KV * 2);
        errdefer v_blk_buf.deinit();
        var attn_out_buf = try ctx.allocShared(B * Q * 2);
        errdefer attn_out_buf.deinit();
        var o_out_buf = try ctx.allocShared(B * H * 2);
        errdefer o_out_buf.deinit();
        var split_o_buf = try ctx.allocShared(B * DFlash2Arch.num_heads * 16 * DFlash2Arch.head_dim * 4);
        errdefer split_o_buf.deinit();
        var split_ml_buf = try ctx.allocShared(B * DFlash2Arch.num_heads * 16 * 8);
        errdefer split_ml_buf.deinit();
        var mlp_g_buf = try ctx.allocShared(B * I * 2);
        errdefer mlp_g_buf.deinit();
        var mlp_u_buf = try ctx.allocShared(B * I * 2);
        errdefer mlp_u_buf.deinit();
        var mlp_act_buf = try ctx.allocShared(B * I * 2);
        errdefer mlp_act_buf.deinit();
        var mlp_out_buf = try ctx.allocShared(B * H * 2);
        errdefer mlp_out_buf.deinit();

        var logits_buf = try ctx.allocShared(P * Arch.vocab_size * 2);
        errdefer logits_buf.deinit();
        var topk_pv_buf = try ctx.allocShared(P * 256 * DFlash2Arch.selector_top_k * 4);
        errdefer topk_pv_buf.deinit();
        var topk_pi_buf = try ctx.allocShared(P * 256 * DFlash2Arch.selector_top_k * 4);
        errdefer topk_pi_buf.deinit();
        var cand_ids_buf = try ctx.allocShared(P * DFlash2Arch.selector_top_k * 4);
        errdefer cand_ids_buf.deinit();
        var cand_vals_buf = try ctx.allocShared(P * DFlash2Arch.selector_top_k * 4);
        errdefer cand_vals_buf.deinit();
        var h_proj_buf = try ctx.allocShared(P * DFlash2Arch.selector_rank * 2);
        errdefer h_proj_buf.deinit();
        var draft_tokens_buf = try ctx.allocShared(P * 4);
        errdefer draft_tokens_buf.deinit();

        return .{
            .ctx = ctx,
            .k = k,
            .weights = w,
            .max_ctx_rows = @intCast(mcr),
            .k_ring = k_ring,
            .v_ring = v_ring,
            .ctx_fc_buf = ctx_fc_buf,
            .ctx_norm_buf = ctx_norm_buf,
            .ctx_k_buf = ctx_k_buf,
            .ctx_v_buf = ctx_v_buf,
            .tok_ids_buf = tok_ids_buf,
            .pos_buf = pos_buf,
            .res_buf = res_buf,
            .h_buf = h_buf,
            .h_conv_buf = h_conv_buf,
            .conv_proj_buf = conv_proj_buf,
            .conv_d1_buf = conv_d1_buf,
            .q_buf = q_buf,
            .k_blk_buf = k_blk_buf,
            .v_blk_buf = v_blk_buf,
            .attn_out_buf = attn_out_buf,
            .o_out_buf = o_out_buf,
            .split_o_buf = split_o_buf,
            .split_ml_buf = split_ml_buf,
            .mlp_g_buf = mlp_g_buf,
            .mlp_u_buf = mlp_u_buf,
            .mlp_act_buf = mlp_act_buf,
            .mlp_out_buf = mlp_out_buf,
            .logits_buf = logits_buf,
            .topk_pv_buf = topk_pv_buf,
            .topk_pi_buf = topk_pi_buf,
            .cand_ids_buf = cand_ids_buf,
            .cand_vals_buf = cand_vals_buf,
            .h_proj_buf = h_proj_buf,
            .draft_tokens_buf = draft_tokens_buf,
        };
    }

    pub fn deinit(self: *DFlash2Engine) void {
        self.draft_tokens_buf.deinit();
        self.h_proj_buf.deinit();
        self.cand_vals_buf.deinit();
        self.cand_ids_buf.deinit();
        self.topk_pi_buf.deinit();
        self.topk_pv_buf.deinit();
        self.logits_buf.deinit();
        self.mlp_out_buf.deinit();
        self.mlp_act_buf.deinit();
        self.mlp_u_buf.deinit();
        self.mlp_g_buf.deinit();
        self.split_ml_buf.deinit();
        self.split_o_buf.deinit();
        self.o_out_buf.deinit();
        self.attn_out_buf.deinit();
        self.v_blk_buf.deinit();
        self.k_blk_buf.deinit();
        self.q_buf.deinit();
        self.conv_d1_buf.deinit();
        self.conv_proj_buf.deinit();
        self.h_conv_buf.deinit();
        self.h_buf.deinit();
        self.res_buf.deinit();
        self.pos_buf.deinit();
        self.tok_ids_buf.deinit();
        self.ctx_v_buf.deinit();
        self.ctx_k_buf.deinit();
        self.ctx_norm_buf.deinit();
        self.ctx_fc_buf.deinit();
        self.v_ring.deinit();
        self.k_ring.deinit();
        self.weights.deinit();
        self.* = undefined;
    }

    fn allocZero(ctx: metal.MetalCtx, len: usize) !metal.MetalBuf {
        const b = try ctx.allocShared(len);
        @memset(b.bytes(), 0);
        return b;
    }

    pub fn clearRing(self: *const DFlash2Engine) void {
        @memset(self.k_ring.bytes(), 0);
        @memset(self.v_ring.bytes(), 0);
    }

    fn encodeMatmul(
        self: *const DFlash2Engine,
        x_slice: metal.BufferSlice,
        w_slice: metal.BufferSlice,
        y_slice: metal.BufferSlice,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        if (M > 16) {
            gemm.dispatch(self.ctx, self.k.gemm_nax, .{ .M = M, .N = N, .K = K, .flags = 0 }, x_slice, w_slice, y_slice, null) catch unreachable;
        } else if (M >= 5 and (K % 256 == 0)) {
            const p = abi.GlimmerGemmParams{ .M = M, .N = N, .K = K, .flags = 0 };
            x_slice.setOn(self.ctx, 0);
            w_slice.setOn(self.ctx, 1);
            y_slice.setOn(self.ctx, 2);
            self.ctx.setParams(abi.GlimmerGemmParams, &p, 3);
            self.ctx.dispatchThreadgroups(self.k.gemm_m16, .{ (N + 15) / 16, 1, 1 }, .{ 128, 1, 1 });
        } else if (M <= 4) {
            const p = abi.GlimmerGemmParams{ .M = M, .N = N, .K = K, .flags = 0 };
            x_slice.setOn(self.ctx, 0);
            w_slice.setOn(self.ctx, 1);
            y_slice.setOn(self.ctx, 2);
            self.ctx.setParams(abi.GlimmerGemmParams, &p, 3);
            self.ctx.dispatchThreadgroups(self.k.gemv_bf16, .{ (N + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
        } else {
            gemm.dispatch(self.ctx, self.k.gemm_nax, .{ .M = M, .N = N, .K = K, .flags = 0 }, x_slice, w_slice, y_slice, null) catch unreachable;
        }
    }

    /// Project a slice of captured target taps `[start_row .. start_row + row_count]`
    /// (clamped to the tail `window_size = 2048` rows to prevent ring WAW races per Trap #15!)
    /// into all 5 draft layers' sliding-window K/V ring buffers.
    pub fn encodeContextKvAppendSlice(
        self: *const DFlash2Engine,
        taps_buf: *const metal.MetalBuf,
        positions_buf: *const metal.MetalBuf,
        start_row: u32,
        row_count: u32,
    ) void {
        if (row_count == 0) return;
        const win: u32 = DFlash2Arch.window_size;
        const extra_skip: u32 = if (row_count > win) row_count - win else 0;
        var cur_row: u32 = start_row + extra_skip;
        var rem: u32 = row_count - extra_skip;

        const H: u32 = DFlash2Arch.hidden_size;
        const KV: u32 = DFlash2Arch.kv_dim;
        const tap_row_bytes: usize = @as(usize, DFlash2Arch.num_taps) * @as(usize, H) * 2;
        const layer_ring_bytes: usize = @as(usize, DFlash2Arch.window_size) * @as(usize, KV) * 2;

        while (rem > 0) {
            const n: u32 = @min(rem, self.max_ctx_rows);
            const taps_slice = metal.BufferSlice.whole(taps_buf).subslice(@as(usize, cur_row) * tap_row_bytes, @as(usize, n) * tap_row_bytes) catch unreachable;
            const pos_off: usize = @as(usize, cur_row) * @sizeOf(u32);

            const fc_slice = metal.BufferSlice.whole(&self.ctx_fc_buf).subslice(0, @as(usize, n) * H * 2) catch unreachable;
            const norm_slice = metal.BufferSlice.whole(&self.ctx_norm_buf).subslice(0, @as(usize, n) * H * 2) catch unreachable;
            const k_slice = metal.BufferSlice.whole(&self.ctx_k_buf).subslice(0, @as(usize, n) * KV * 2) catch unreachable;
            const v_slice = metal.BufferSlice.whole(&self.ctx_v_buf).subslice(0, @as(usize, n) * KV * 2) catch unreachable;

            // 1. fc [6656, 33280] -> hidden_norm (plain RMSNorm, eps=1e-5)
            self.encodeMatmul(taps_slice, self.weights.fc, fc_slice, n, H, DFlash2Arch.num_taps * H);
            const p_rms = abi.GlimmerRmsNormParams{ .rows = n, .dim = H, .centered = 0, .eps = DFlash2Arch.rms_norm_eps };
            fc_slice.setOn(self.ctx, 0);
            self.weights.hidden_norm.setOn(self.ctx, 1);
            norm_slice.setOn(self.ctx, 2);
            self.ctx.setParams(abi.GlimmerRmsNormParams, &p_rms, 3);
            self.ctx.dispatchThreadgroups(self.k.rmsnorm, .{ n, 1, 1 }, .{ 256, 1, 1 });

            // 2. Per-layer K/V proj + k_norm + RoPE -> ring buffer
            const p_attn = abi.GlimmerDflashAttnParams{
                .n_tokens = n,
                .block_size = DFlash2Arch.block_size,
                .n_heads = DFlash2Arch.num_heads,
                .n_kv_heads = DFlash2Arch.num_kv_heads,
                .head_dim = DFlash2Arch.head_dim,
                .window_size = DFlash2Arch.window_size,
                .ctx_len = 0,
                .num_splits = 1,
                .rope_theta = DFlash2Arch.rope_theta,
                .eps = DFlash2Arch.rms_norm_eps,
                .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFlash2Arch.head_dim))),
            };
            for (0..DFlash2Arch.num_layers) |l| {
                const lw = self.weights.layers[l];
                self.encodeMatmul(norm_slice, lw.k_proj, k_slice, n, KV, H);
                self.encodeMatmul(norm_slice, lw.v_proj, v_slice, n, KV, H);

                const ring_off = l * layer_ring_bytes;
                k_slice.setOn(self.ctx, 0);
                v_slice.setOn(self.ctx, 1);
                lw.k_norm.setOn(self.ctx, 2);
                self.ctx.setBuf(&self.k_ring, ring_off, 3);
                self.ctx.setBuf(&self.v_ring, ring_off, 4);
                self.ctx.setBuf(positions_buf, pos_off, 5);
                self.ctx.setParams(abi.GlimmerDflashAttnParams, &p_attn, 6);
                self.ctx.dispatchThreadgroups(self.k.ctx_kv_write, .{ DFlash2Arch.num_kv_heads, n, 1 }, .{ 32, 1, 1 });
            }

            cur_row += n;
            rem -= n;
        }
    }

    /// Run a complete 16-token DFlash-2 parallel block draft (`[anchor, MASK*15]` at `ctx_len..ctx_len+15`)
    /// + target `lm_head` Top-16 + `CandidateSelector` greedy walk -> writes 15 draft tokens into `draft_tokens_buf`.
    pub fn encodeDraftBlock(
        self: *const DFlash2Engine,
        target_weights: *const weights_mod.TargetWeights,
        anchor_token: u32,
        ctx_len: u32,
    ) void {
        const B: u32 = DFlash2Arch.block_size; // 16
        const P: u32 = DFlash2Arch.num_proposals; // 15
        const H: u32 = DFlash2Arch.hidden_size; // 6656
        const I: u32 = DFlash2Arch.inter_size; // 19968
        const Q: u32 = DFlash2Arch.q_dim; // 4096
        const KV: u32 = DFlash2Arch.kv_dim; // 1024

        const tok_p = self.tok_ids_buf.asSlice(u32);
        const pos_p = self.pos_buf.asSlice(u32);
        tok_p[0] = anchor_token;
        pos_p[0] = ctx_len;
        for (1..B) |i| {
            tok_p[i] = DFlash2Arch.mask_token_id;
            pos_p[i] = ctx_len + @as(u32, @intCast(i));
        }

        // 0. Raw (UN-NORMED!) target embed_tokens lookup -> `res_buf [16, 6656]`
        // (HF modeling_muse_glimmer.py: DFlash embeds without the weightless embed_norm!)
        const p_emb = abi.GlimmerEmbedParams{
            .n_tokens = B,
            .hidden_size = H,
            .apply_norm = 0,
            .eps = DFlash2Arch.rms_norm_eps,
        };
        self.ctx.setBuf(&self.tok_ids_buf, 0, 0);
        target_weights.embed_tokens.setOn(self.ctx, 1);
        self.ctx.setBuf(&self.res_buf, 0, 2);
        self.ctx.setParams(abi.GlimmerEmbedParams, &p_emb, 3);
        self.ctx.dispatchThreadgroups(self.k.embed, .{ B, 1, 1 }, .{ 256, 1, 1 });

        // Layer 0 input_layernorm (plain RMSNorm) -> `h_buf`
        const p_rms = abi.GlimmerRmsNormParams{ .rows = B, .dim = H, .centered = 0, .eps = DFlash2Arch.rms_norm_eps };
        self.ctx.setBuf(&self.res_buf, 0, 0);
        self.weights.layers[0].input_ln.setOn(self.ctx, 1);
        self.ctx.setBuf(&self.h_buf, 0, 2);
        self.ctx.setParams(abi.GlimmerRmsNormParams, &p_rms, 3);
        self.ctx.dispatchThreadgroups(self.k.rmsnorm, .{ B, 1, 1 }, .{ 256, 1, 1 });

        const p_conv = abi.GlimmerDflashConvParams{
            .rows = B,
            .hidden_size = H,
            .block_size = B,
            .num_groups = DFlash2Arch.conv_num_groups,
            .group_size = DFlash2Arch.conv_group_size,
            .eps = DFlash2Arch.rms_norm_eps,
        };
        const num_splits: u32 = if (ctx_len <= 128) 4 else if (ctx_len <= 512) 8 else 16;
        const p_attn = abi.GlimmerDflashAttnParams{
            .n_tokens = B,
            .block_size = B,
            .n_heads = DFlash2Arch.num_heads,
            .n_kv_heads = DFlash2Arch.num_kv_heads,
            .head_dim = DFlash2Arch.head_dim,
            .window_size = DFlash2Arch.window_size,
            .ctx_len = ctx_len,
            .num_splits = num_splits,
            .rope_theta = DFlash2Arch.rope_theta,
            .eps = DFlash2Arch.rms_norm_eps,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(DFlash2Arch.head_dim))),
        };
        const layer_ring_bytes: usize = @as(usize, DFlash2Arch.window_size) * @as(usize, KV) * 2;

        const h_s = metal.BufferSlice.whole(&self.h_buf);
        const hc_s = metal.BufferSlice.whole(&self.h_conv_buf);
        const cp_s = metal.BufferSlice.whole(&self.conv_proj_buf);
        const q_s = metal.BufferSlice.whole(&self.q_buf);
        const kb_s = metal.BufferSlice.whole(&self.k_blk_buf);
        const vb_s = metal.BufferSlice.whole(&self.v_blk_buf);
        const ao_s = metal.BufferSlice.whole(&self.attn_out_buf);
        const oo_s = metal.BufferSlice.whole(&self.o_out_buf);
        const mg_s = metal.BufferSlice.whole(&self.mlp_g_buf);
        const mu_s = metal.BufferSlice.whole(&self.mlp_u_buf);
        const ma_s = metal.BufferSlice.whole(&self.mlp_act_buf);
        const mo_s = metal.BufferSlice.whole(&self.mlp_out_buf);

        for (0..DFlash2Arch.num_layers) |l| {
            const lw = self.weights.layers[l];

            // 1a. attention_conv.prepare
            self.encodeMatmul(h_s, lw.attn_conv_proj, cp_s, B, DFlash2Arch.conv_proj_out, H);
            self.ctx.setBuf(&self.conv_proj_buf, 0, 0);
            self.ctx.setBuf(&self.h_buf, 0, 1);
            lw.attn_conv_base0.setOn(self.ctx, 2);
            self.ctx.setBuf(&self.h_conv_buf, 0, 3);
            self.ctx.setBuf(&self.conv_d1_buf, 0, 4);
            self.ctx.setParams(abi.GlimmerDflashConvParams, &p_conv, 5);
            self.ctx.dispatchThreadgroups(self.k.conv_prepare, .{ B, 1, 1 }, .{ 256, 1, 1 });

            // 1b. self_attn (Q/K/V -> qk_norm + NeoX RoPE -> 4:1 GQA Split-K -> o_proj)
            self.encodeMatmul(hc_s, lw.q_proj, q_s, B, Q, H);
            self.encodeMatmul(hc_s, lw.k_proj, kb_s, B, KV, H);
            self.encodeMatmul(hc_s, lw.v_proj, vb_s, B, KV, H);

            self.ctx.setBuf(&self.q_buf, 0, 0);
            self.ctx.setBuf(&self.k_blk_buf, 0, 1);
            lw.q_norm.setOn(self.ctx, 2);
            lw.k_norm.setOn(self.ctx, 3);
            self.ctx.setBuf(&self.pos_buf, 0, 4);
            self.ctx.setParams(abi.GlimmerDflashAttnParams, &p_attn, 5);
            self.ctx.dispatchThreadgroups(self.k.qk_rope, .{ DFlash2Arch.num_heads + DFlash2Arch.num_kv_heads, B, 1 }, .{ 32, 1, 1 });

            const ring_off = l * layer_ring_bytes;
            self.ctx.setBuf(&self.q_buf, 0, 0);
            self.ctx.setBuf(&self.k_blk_buf, 0, 1);
            self.ctx.setBuf(&self.v_blk_buf, 0, 2);
            self.ctx.setBuf(&self.k_ring, ring_off, 3);
            self.ctx.setBuf(&self.v_ring, ring_off, 4);
            self.ctx.setBuf(&self.split_o_buf, 0, 5);
            self.ctx.setBuf(&self.split_ml_buf, 0, 6);
            self.ctx.setParams(abi.GlimmerDflashAttnParams, &p_attn, 7);
            self.ctx.dispatchThreadgroups(self.k.attn_splitk, .{ DFlash2Arch.num_kv_heads, num_splits, B }, .{ 128, 1, 1 });

            self.ctx.setBuf(&self.split_o_buf, 0, 0);
            self.ctx.setBuf(&self.split_ml_buf, 0, 1);
            self.ctx.setBuf(&self.attn_out_buf, 0, 2);
            self.ctx.setParams(abi.GlimmerDflashAttnParams, &p_attn, 3);
            self.ctx.dispatchThreadgroups(self.k.attn_combine, .{ DFlash2Arch.num_heads, 2, B }, .{ 32, 1, 1 });

            self.encodeMatmul(ao_s, lw.o_proj, oo_s, B, H, Q);

            // 1c. attention_conv.finish + residual add + post_attention_layernorm -> `h_buf`
            self.ctx.setBuf(&self.o_out_buf, 0, 0);
            self.ctx.setBuf(&self.conv_d1_buf, 0, 1);
            lw.attn_conv_base1.setOn(self.ctx, 2);
            self.ctx.setBuf(&self.res_buf, 0, 3);
            lw.post_attn_ln.setOn(self.ctx, 4);
            self.ctx.setBuf(&self.h_buf, 0, 5);
            self.ctx.setParams(abi.GlimmerDflashConvParams, &p_conv, 6);
            self.ctx.dispatchThreadgroups(self.k.conv_finish_add_rms, .{ B, 1, 1 }, .{ 256, 1, 1 });

            // 2a. mlp_conv.prepare
            self.encodeMatmul(h_s, lw.mlp_conv_proj, cp_s, B, DFlash2Arch.conv_proj_out, H);
            self.ctx.setBuf(&self.conv_proj_buf, 0, 0);
            self.ctx.setBuf(&self.h_buf, 0, 1);
            lw.mlp_conv_base0.setOn(self.ctx, 2);
            self.ctx.setBuf(&self.h_conv_buf, 0, 3);
            self.ctx.setBuf(&self.conv_d1_buf, 0, 4);
            self.ctx.setParams(abi.GlimmerDflashConvParams, &p_conv, 5);
            self.ctx.dispatchThreadgroups(self.k.conv_prepare, .{ B, 1, 1 }, .{ 256, 1, 1 });

            // 2b. SwiGLU MLP (6656 -> 19968 -> 6656)
            self.encodeMatmul(hc_s, lw.gate_proj, mg_s, B, I, H);
            self.encodeMatmul(hc_s, lw.up_proj, mu_s, B, I, H);
            const sw_p = abi.GlimmerElemParams{ .n_elems = B * I };
            self.ctx.setBuf(&self.mlp_g_buf, 0, 0);
            self.ctx.setBuf(&self.mlp_u_buf, 0, 1);
            self.ctx.setBuf(&self.mlp_act_buf, 0, 2);
            self.ctx.setParams(abi.GlimmerElemParams, &sw_p, 3);
            self.ctx.dispatchThreadgroups(self.k.swiglu, .{ (B * I + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            self.encodeMatmul(ma_s, lw.down_proj, mo_s, B, H, I);

            // 2c. mlp_conv.finish + residual add + next norm (next layer's input_ln or final_norm)
            const next_ln = if (l + 1 < DFlash2Arch.num_layers) self.weights.layers[l + 1].input_ln else self.weights.final_norm;
            self.ctx.setBuf(&self.mlp_out_buf, 0, 0);
            self.ctx.setBuf(&self.conv_d1_buf, 0, 1);
            lw.mlp_conv_base1.setOn(self.ctx, 2);
            self.ctx.setBuf(&self.res_buf, 0, 3);
            next_ln.setOn(self.ctx, 4);
            self.ctx.setBuf(&self.h_buf, 0, 5);
            self.ctx.setParams(abi.GlimmerDflashConvParams, &p_conv, 6);
            self.ctx.dispatchThreadgroups(self.k.conv_finish_add_rms, .{ B, 1, 1 }, .{ 256, 1, 1 });
        }

        // 3. Target `lm_head` on proposal rows `1..15` (`P = 15` rows) via single-pass M<=16 NAX kernel!
        const prop_slice = h_s.subslice(@as(usize, H) * 2, @as(usize, P) * H * 2) catch unreachable;
        const logits_slice = metal.BufferSlice.whole(&self.logits_buf);
        self.encodeMatmul(prop_slice, target_weights.lm_head, logits_slice, P, Arch.vocab_size, H);

        // 4. Exact Top-16 over 202,048 vocab per proposal slot (`15` rows)
        const p_tk = abi.GlimmerTopkParams{
            .rows = P,
            .vocab_size = Arch.vocab_size,
            .num_chunks = 256,
            .top_k = DFlash2Arch.selector_top_k,
            .output_multiplier = self.weights.output_multiplier,
            .final_logit_softcap = self.weights.final_logit_softcap,
        };
        self.ctx.setBuf(&self.logits_buf, 0, 0);
        self.ctx.setBuf(&self.topk_pv_buf, 0, 1);
        self.ctx.setBuf(&self.topk_pi_buf, 0, 2);
        self.ctx.setParams(abi.GlimmerTopkParams, &p_tk, 3);
        self.ctx.dispatchThreadgroups(self.k.topk16_s1, .{ 256, P, 1 }, .{ 256, 1, 1 });

        self.ctx.setBuf(&self.topk_pv_buf, 0, 0);
        self.ctx.setBuf(&self.topk_pi_buf, 0, 1);
        self.ctx.setBuf(&self.cand_ids_buf, 0, 2);
        self.ctx.setBuf(&self.cand_vals_buf, 0, 3);
        self.ctx.setParams(abi.GlimmerTopkParams, &p_tk, 4);
        self.ctx.dispatchThreadgroups(self.k.topk16_s2, .{ P, 1, 1 }, .{ 256, 1, 1 });

        // 5. CandidateSelector: `h_proj = h[1..15] @ hidden_projection.T` + greedy path walk!
        const h_proj_slice = metal.BufferSlice.whole(&self.h_proj_buf);
        self.encodeMatmul(prop_slice, self.weights.sel_hidden_proj, h_proj_slice, P, DFlash2Arch.selector_rank, H);

        const p_walk = abi.GlimmerDflashWalkParams{
            .n_slots = P,
            .top_k = DFlash2Arch.selector_top_k,
            .rank = DFlash2Arch.selector_rank,
            .anchor_token = anchor_token,
        };
        self.ctx.setBuf(&self.cand_ids_buf, 0, 0);
        self.ctx.setBuf(&self.cand_vals_buf, 0, 1);
        self.ctx.setBuf(&self.h_proj_buf, 0, 2);
        self.weights.sel_pred_cb.setOn(self.ctx, 3);
        self.weights.sel_succ_cb.setOn(self.ctx, 4);
        self.ctx.setBuf(&self.draft_tokens_buf, 0, 5);
        self.ctx.setParams(abi.GlimmerDflashWalkParams, &p_walk, 6);
        self.ctx.dispatchThreadgroups(self.k.selector_walk, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    }

    pub fn readDraftTokens(self: *const DFlash2Engine, out: *[DFlash2Arch.num_proposals]u32) void {
        const src = self.draft_tokens_buf.asSlice(u32);
        @memcpy(out, src[0..DFlash2Arch.num_proposals]);
    }
};
