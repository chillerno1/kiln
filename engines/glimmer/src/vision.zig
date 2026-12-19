//! Lazy-loaded Native Metal 4.0 (NAX) ViT-G/14 Perception Encoder for Muse Glimmer 1.5 30B.
//! Zero weight duplication: resolves `model.vision_tower.*`, `model.vision_adapter.*`, and
//! `model.vision_projection.*` directly from `TargetWeights`'s zero-copy `ShardRegistry`.
const std = @import("std");
const Allocator = std.mem.Allocator;

const metal = @import("../../../core/metal/metal.zig");
const gemm = @import("../../../core/metal/gemm.zig");
const abi = @import("glimmer_abi");
const specs = @import("specs.zig");
const weights_mod = @import("weights.zig");
const vp = @import("vision_preproc.zig");

const Arch = specs.Arch;
const VisionArch = specs.VisionArch;

const VisionKernels = struct {
    gemm_bf16: gemm.Kernel,
    patch_finish: metal.KernelId,
    add_ln: metal.KernelId,
    rope_qk: metal.KernelId,
    attn_nax: metal.KernelId,
    permute: metal.KernelId,
    pixel_shuffle: metal.KernelId,
    gelu: metal.KernelId,
    rms_norm: metal.KernelId,

    fn load(ctx: metal.MetalCtx) !VisionKernels {
        const k = VisionKernels{
            .gemm_bf16 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_nax),
            .patch_finish = try ctx.getKernel("glimmer_vis_patch_finish"),
            .add_ln = try ctx.getKernel("glimmer_vis_add_layernorm"),
            .rope_qk = try ctx.getKernel("glimmer_vis_rope_qk"),
            .attn_nax = try ctx.getKernel("glimmer_vis_attn_nax"),
            .permute = try ctx.getKernel("glimmer_vis_permute"),
            .pixel_shuffle = try ctx.getKernel("glimmer_vis_pixel_shuffle"),
            .gelu = try ctx.getKernel("glimmer_vis_gelu"),
            .rms_norm = try ctx.getKernel("glimmer_vis_rms_norm"),
        };
        try (try ctx.pipelineInfo(k.patch_finish)).checkGate(256, 0);
        try (try ctx.pipelineInfo(k.add_ln)).checkGate(256, 1024);
        try (try ctx.pipelineInfo(k.rope_qk)).checkGate(96, 0);
        try (try ctx.pipelineInfo(k.attn_nax)).checkGate(64, 32768);
        try (try ctx.pipelineInfo(k.gelu)).checkGate(256, 0);
        try (try ctx.pipelineInfo(k.rms_norm)).checkGate(256, 1024);
        return k;
    }
};

pub const VisionTower = struct {
    ctx: metal.MetalCtx,
    registry: *const weights_mod.ShardRegistry,
    use_ij_pos_encoding: bool,
    k: ?VisionKernels = null,
    weights: ?weights_mod.VisionWeights = null,

    pub fn initLazy(ctx: metal.MetalCtx, registry: *const weights_mod.ShardRegistry, use_ij_pos_encoding: bool) VisionTower {
        return .{
            .ctx = ctx,
            .registry = registry,
            .use_ij_pos_encoding = use_ij_pos_encoding,
        };
    }

    pub fn ensureLoaded(self: *VisionTower) !void {
        if (self.weights != null) return;
        self.k = try VisionKernels.load(self.ctx);
        self.weights = try weights_mod.VisionWeights.resolve(self.registry);
    }

    /// Encode one `PreparedImage` into `[n_tokens, 6656]` BF16 embeddings stored inside `dst_buf` at `dst_row_offset`.
    /// Returns GPU encoding time in milliseconds.
    pub fn encodeImage(
        self: *VisionTower,
        img: *const vp.PreparedImage,
        dst_buf: *const metal.MetalBuf,
        dst_row_offset: usize,
    ) !f64 {
        try self.ensureLoaded();
        const k = self.k.?;
        const w = &self.weights.?;

        const N: u32 = img.grid.nPatches();
        const M_tok: u32 = img.grid.nTokens();
        const H: u32 = VisionArch.hidden_size; // 1536
        const I: u32 = VisionArch.intermediate_size; // 8960
        const OUT_H: u32 = VisionArch.out_hidden_size; // 6144
        const PROJ_H: u32 = VisionArch.projector_hidden_size; // 4096
        const TEXT_H: u32 = Arch.hidden_size; // 6656

        // Allocate per-encode transient scratch buffers (freed immediately on return so idle VRAM = 0!).
        const patch_in_buf = try self.ctx.allocShared(@as(usize, N) * VisionArch.patch_dim * 2);
        defer patch_in_buf.deinit();
        @memcpy(patch_in_buf.asSlice(u16)[0..img.patches_bf16.len], img.patches_bf16);

        const pos_idx_buf = try self.ctx.allocShared(@as(usize, N) * 16);
        defer pos_idx_buf.deinit();
        @memcpy(pos_idx_buf.asSlice([4]u32)[0..N], img.pos_idx);

        const pos_w_buf = try self.ctx.allocShared(@as(usize, N) * 16);
        defer pos_w_buf.deinit();
        @memcpy(pos_w_buf.asSlice([4]f32)[0..N], img.pos_w);

        const win_idx_buf = try self.ctx.allocShared(@as(usize, N) * 4);
        defer win_idx_buf.deinit();
        @memcpy(win_idx_buf.asSlice(u32)[0..N], img.window_index);

        const seg_win_buf = try self.ctx.allocShared(@as(usize, N) * 8);
        defer seg_win_buf.deinit();
        @memcpy(seg_win_buf.asSlice([2]u32)[0..N], img.row_seg_window);

        const seg_full_buf = try self.ctx.allocShared(@as(usize, N) * 8);
        defer seg_full_buf.deinit();
        @memcpy(seg_full_buf.asSlice([2]u32)[0..N], img.row_seg_full);

        const rope_pos_buf = try self.ctx.allocShared(@as(usize, N) * 8);
        defer rope_pos_buf.deinit();
        @memcpy(rope_pos_buf.asSlice([2]f32)[0..N], img.rope_pos_ids);

        const shuf_idx_buf = try self.ctx.allocShared(@as(usize, N) * 4);
        defer shuf_idx_buf.deinit();
        @memcpy(shuf_idx_buf.asSlice(u32)[0..N], img.shuffle_index);

        const x_buf = try self.ctx.allocShared(@as(usize, N) * H * 2);
        defer x_buf.deinit();
        const y_buf = try self.ctx.allocShared(@as(usize, N) * H * 2);
        defer y_buf.deinit();
        const t_buf = try self.ctx.allocShared(@as(usize, N) * H * 2);
        defer t_buf.deinit();
        const q_buf = try self.ctx.allocShared(@as(usize, N) * H * 2);
        defer q_buf.deinit();
        const k_buf = try self.ctx.allocShared(@as(usize, N) * H * 2);
        defer k_buf.deinit();
        const v_buf = try self.ctx.allocShared(@as(usize, N) * H * 2);
        defer v_buf.deinit();
        const mlp_buf = try self.ctx.allocShared(@as(usize, N) * I * 2);
        defer mlp_buf.deinit();

        const shuf_buf = try self.ctx.allocShared(@as(usize, M_tok) * OUT_H * 2);
        defer shuf_buf.deinit();
        const ad1_buf = try self.ctx.allocShared(@as(usize, M_tok) * PROJ_H * 2);
        defer ad1_buf.deinit();
        const ad2_buf = try self.ctx.allocShared(@as(usize, M_tok) * PROJ_H * 2);
        defer ad2_buf.deinit();

        const p_in_s = metal.BufferSlice.whole(&patch_in_buf);
        const x_s = metal.BufferSlice.whole(&x_buf);
        const y_s = metal.BufferSlice.whole(&y_buf);
        const t_s = metal.BufferSlice.whole(&t_buf);
        const q_s = metal.BufferSlice.whole(&q_buf);
        const k_s = metal.BufferSlice.whole(&k_buf);
        const v_s = metal.BufferSlice.whole(&v_buf);
        const mlp_s = metal.BufferSlice.whole(&mlp_buf);
        const shuf_s = metal.BufferSlice.whole(&shuf_buf);
        const ad1_s = metal.BufferSlice.whole(&ad1_buf);
        const ad2_s = metal.BufferSlice.whole(&ad2_buf);
        const out_s = try metal.BufferSlice.whole(dst_buf).subslice(dst_row_offset * TEXT_H * 2, @as(usize, M_tok) * TEXT_H * 2);

        try self.ctx.begin(false);
        errdefer self.ctx.discard();

        // 1. Patch embedding GEMM [N, 1176] -> [N, 1536] + bilinear position embedding
        try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = N, .N = H, .K = VisionArch.patch_dim, .flags = 0 }, p_in_s, w.patch_embedding, t_s, null);
        const p_patch = abi.GlimmerVisPatchParams{ .n_patches = N, .hidden = H };
        t_s.setOn(self.ctx, 0);
        w.pos_embed_table.setOn(self.ctx, 1);
        self.ctx.setBuf(&pos_idx_buf, 0, 2);
        self.ctx.setBuf(&pos_w_buf, 0, 3);
        y_s.setOn(self.ctx, 4);
        self.ctx.setParams(abi.GlimmerVisPatchParams, &p_patch, 5);
        self.ctx.dispatchThreadgroups(k.patch_finish, .{ N, 1, 1 }, .{ 256, 1, 1 });

        // 2. ln_pre(y) -> t, then window-gather t -> x (residual stream in window order!)
        const p_ln_no_res = abi.GlimmerVisLnParams{ .rows = N, .dim = H, .add_residual = 0, .eps = VisionArch.layer_norm_eps };
        const p_ln_res = abi.GlimmerVisLnParams{ .rows = N, .dim = H, .add_residual = 1, .eps = VisionArch.layer_norm_eps };
        y_s.setOn(self.ctx, 0);
        y_s.setOn(self.ctx, 1);
        w.ln_pre_w.setOn(self.ctx, 2);
        w.ln_pre_b.setOn(self.ctx, 3);
        t_s.setOn(self.ctx, 4);
        self.ctx.setParams(abi.GlimmerVisLnParams, &p_ln_no_res, 5);
        self.ctx.dispatchThreadgroups(k.add_ln, .{ N, 1, 1 }, .{ 256, 1, 1 });

        const p_gather = abi.GlimmerVisPermuteParams{ .n_rows = N, .dim = H, .direction = 0 };
        t_s.setOn(self.ctx, 0);
        self.ctx.setBuf(&win_idx_buf, 0, 1);
        x_s.setOn(self.ctx, 2);
        self.ctx.setParams(abi.GlimmerVisPermuteParams, &p_gather, 3);
        self.ctx.dispatchThreadgroups(k.permute, .{ N, 1, 1 }, .{ 256, 1, 1 });

        // 3. 50 ViT-G/14 Transformer Layers
        const p_rope = abi.GlimmerVisRopeParams{
            .n_patches = N,
            .n_heads = VisionArch.num_heads,
            .head_dim = VisionArch.head_dim,
            .theta = VisionArch.rope_theta,
        };
        const p_attn = abi.GlimmerVisAttnParams{
            .n_tokens = N,
            .n_heads = VisionArch.num_heads,
            .head_dim = VisionArch.head_dim,
            .n_segments = 0,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(VisionArch.head_dim))),
        };
        const p_gelu_mlp = abi.GlimmerElemParams{ .n_elems = N * I };

        // Layer 0 norm1(x) -> y
        x_s.setOn(self.ctx, 0);
        x_s.setOn(self.ctx, 1);
        w.layers[0].norm1_w.setOn(self.ctx, 2);
        w.layers[0].norm1_b.setOn(self.ctx, 3);
        y_s.setOn(self.ctx, 4);
        self.ctx.setParams(abi.GlimmerVisLnParams, &p_ln_no_res, 5);
        self.ctx.dispatchThreadgroups(k.add_ln, .{ N, 1, 1 }, .{ 256, 1, 1 });

        for (0..VisionArch.num_layers) |l| {
            const lw = w.layers[l];

            // Q, K, V projections with bias
            try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = N, .N = H, .K = H, .flags = gemm.flag_bias }, y_s, lw.q_proj_w, q_s, lw.q_proj_b);
            try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = N, .N = H, .K = H, .flags = gemm.flag_bias }, y_s, lw.k_proj_w, k_s, lw.k_proj_b);
            try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = N, .N = H, .K = H, .flags = gemm.flag_bias }, y_s, lw.v_proj_w, v_s, lw.v_proj_b);

            // 2D axial RoPE on Q and K
            q_s.setOn(self.ctx, 0);
            k_s.setOn(self.ctx, 1);
            self.ctx.setBuf(&rope_pos_buf, 0, 2);
            self.ctx.setParams(abi.GlimmerVisRopeParams, &p_rope, 3);
            self.ctx.dispatchThreadgroups(k.rope_qk, .{ N, VisionArch.num_heads, 1 }, .{ VisionArch.head_dim, 1, 1 });

            // Segmented bidirectional NAX attention (`window_attention` or `full_attention`)
            const seg_buf = if (VisionArch.isFullAttentionLayer(l)) &seg_full_buf else &seg_win_buf;
            q_s.setOn(self.ctx, 0);
            k_s.setOn(self.ctx, 1);
            v_s.setOn(self.ctx, 2);
            self.ctx.setBuf(seg_buf, 0, 3);
            y_s.setOn(self.ctx, 4);
            self.ctx.setParams(abi.GlimmerVisAttnParams, &p_attn, 5);
            self.ctx.dispatchThreadgroups(k.attn_nax, .{ (N + 31) / 32, VisionArch.num_heads, 1 }, .{ 64, 1, 1 });

            // Output projection with bias -> t
            try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = N, .N = H, .K = H, .flags = gemm.flag_bias }, y_s, lw.proj_w, t_s, lw.proj_b);

            // Residual add (x += t) + norm2 -> y
            x_s.setOn(self.ctx, 0);
            t_s.setOn(self.ctx, 1);
            lw.norm2_w.setOn(self.ctx, 2);
            lw.norm2_b.setOn(self.ctx, 3);
            y_s.setOn(self.ctx, 4);
            self.ctx.setParams(abi.GlimmerVisLnParams, &p_ln_res, 5);
            self.ctx.dispatchThreadgroups(k.add_ln, .{ N, 1, 1 }, .{ 256, 1, 1 });

            // MLP: fc1 -> GELU(exact) -> fc2 -> t
            try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = N, .N = I, .K = H, .flags = gemm.flag_bias }, y_s, lw.fc1_w, mlp_s, lw.fc1_b);
            mlp_s.setOn(self.ctx, 0);
            self.ctx.setParams(abi.GlimmerElemParams, &p_gelu_mlp, 1);
            self.ctx.dispatchThreadgroups(k.gelu, .{ (N * I + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = N, .N = H, .K = I, .flags = gemm.flag_bias }, mlp_s, lw.fc2_w, t_s, lw.fc2_b);

            // Residual add (x += t) + next layer norm1 (or ln_post on final layer!)
            const next_w = if (l + 1 < VisionArch.num_layers) w.layers[l + 1].norm1_w else w.ln_post_w;
            const next_b = if (l + 1 < VisionArch.num_layers) w.layers[l + 1].norm1_b else w.ln_post_b;
            x_s.setOn(self.ctx, 0);
            t_s.setOn(self.ctx, 1);
            next_w.setOn(self.ctx, 2);
            next_b.setOn(self.ctx, 3);
            y_s.setOn(self.ctx, 4);
            self.ctx.setParams(abi.GlimmerVisLnParams, &p_ln_res, 5);
            self.ctx.dispatchThreadgroups(k.add_ln, .{ N, 1, 1 }, .{ 256, 1, 1 });
        }

        // 4. Reverse window scatter (y -> t), then 2x2 pixel_shuffle (t -> shuf_buf [M_tok, 6144])
        // Note: `ln_post` was applied per-token so it commutes with `reverse_indices` scatter!
        const p_scatter = abi.GlimmerVisPermuteParams{ .n_rows = N, .dim = H, .direction = 1 };
        y_s.setOn(self.ctx, 0);
        self.ctx.setBuf(&win_idx_buf, 0, 1);
        t_s.setOn(self.ctx, 2);
        self.ctx.setParams(abi.GlimmerVisPermuteParams, &p_scatter, 3);
        self.ctx.dispatchThreadgroups(k.permute, .{ N, 1, 1 }, .{ 256, 1, 1 });

        const p_shuf = abi.GlimmerVisShuffleParams{ .n_merged = M_tok, .dim = H };
        t_s.setOn(self.ctx, 0);
        self.ctx.setBuf(&shuf_idx_buf, 0, 1);
        shuf_s.setOn(self.ctx, 2);
        self.ctx.setParams(abi.GlimmerVisShuffleParams, &p_shuf, 3);
        self.ctx.dispatchThreadgroups(k.pixel_shuffle, .{ M_tok, 1, 1 }, .{ 256, 1, 1 });

        // 5. vision_adapter: GELU(fc2(GELU(fc1(x)))) -> vision_projection -> weightless perception_emb_norm
        const p_gelu_ad = abi.GlimmerElemParams{ .n_elems = M_tok * PROJ_H };
        try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = M_tok, .N = PROJ_H, .K = OUT_H, .flags = 0 }, shuf_s, w.adapter_fc1, ad1_s, null);
        ad1_s.setOn(self.ctx, 0);
        self.ctx.setParams(abi.GlimmerElemParams, &p_gelu_ad, 1);
        self.ctx.dispatchThreadgroups(k.gelu, .{ (M_tok * PROJ_H + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = M_tok, .N = PROJ_H, .K = PROJ_H, .flags = 0 }, ad1_s, w.adapter_fc2, ad2_s, null);
        ad2_s.setOn(self.ctx, 0);
        self.ctx.setParams(abi.GlimmerElemParams, &p_gelu_ad, 1);
        self.ctx.dispatchThreadgroups(k.gelu, .{ (M_tok * PROJ_H + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try gemm.dispatch(self.ctx, k.gemm_bf16, .{ .M = M_tok, .N = TEXT_H, .K = PROJ_H, .flags = 0 }, ad2_s, w.projection, out_s, null);

        const p_pnorm = abi.GlimmerRmsNormParams{ .rows = M_tok, .dim = TEXT_H, .centered = 0, .eps = Arch.rms_norm_eps };
        out_s.setOn(self.ctx, 0);
        self.ctx.setParams(abi.GlimmerRmsNormParams, &p_pnorm, 1);
        self.ctx.dispatchThreadgroups(k.rms_norm, .{ M_tok, 1, 1 }, .{ 256, 1, 1 });

        return try self.ctx.commitWait();
    }
};
