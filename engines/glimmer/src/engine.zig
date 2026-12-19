//! Native Metal 4.0 (NAX) Full-Precision BF16 Inference Engine for Meta Muse Glimmer 1.5 30B.
//!
//! Features:
//!   - 100% unmodified BF16 zero-copy `mmap` + `wrapNoCopy` safetensors weights (no quantization)
//!   - 52-layer 3:1 hybrid sliding-window (`window=2048`, `ring_cap=2080`, RoPE `theta=500000`)
//!     + global NoPE causal attention (`32Q / 2KV`, `head_dim=128`, QK-norm `* 3.87`, sigmoid output gate)
//!   - Full BF16 KV cache by default (optional Q8 KV)
//!   - Metal 4.0 NAX FlashAttention-2 prefill + zero-barrier 4-SG K-split NAX M<=16 verification GEMM
//!   - Lossless full-BF16 DFlash-2 speculative decoding (`block_size=16`, 15 proposals/step)
//!   - Lazy-loaded native Metal 4.0 ViT-G/14 perception encoder (`--vision-model auto`)
//!   - Multi-entry `PrefixStateCache` with image-hash-keyed prefixes and mid-prefill cancellation
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;

const metal = @import("../../../core/metal/metal.zig");
const gemm = @import("../../../core/metal/gemm.zig");
const mmap = @import("../../../core/weights/mmap.zig");
const abi = @import("glimmer_abi");
const specs = @import("specs.zig");
const weights_mod = @import("weights.zig");
const sampler_mod = @import("sampler.zig");
const dflash2_mod = @import("dflash2.zig");
const vision_mod = @import("vision.zig");
const vp = @import("vision_preproc.zig");
const prefix_mod = @import("prefix_cache.zig");

const Arch = specs.Arch;
const DFlash2Arch = specs.DFlash2Arch;

pub const EngineConfig = struct {
    max_ctx: u32 = 131_072,
    prefill_chunk: u32 = 1024,
    kv_mode: specs.KvCacheMode = .bf16,
    spec_mode: specs.SpecMode = .dflash2,
    draft_model_dir: ?[]const u8 = null,
    enable_vision: bool = true,
    prefix_cache_entries: usize = 8,
};

pub const ImagePlacement = specs.ImagePlacement;

pub const GenerateCallbacks = struct {
    ctx: *anyopaque,
    on_token_fn: *const fn (ctx: *anyopaque, token_id: u32) anyerror!bool,
    is_cancelled_fn: ?*const fn (ctx: *anyopaque) bool = null,
    heartbeat_fn: ?*const fn (ctx: *anyopaque) anyerror!void = null,

    pub fn emit(self: GenerateCallbacks, token_id: u32) !bool {
        return self.on_token_fn(self.ctx, token_id);
    }

    pub fn isCancelled(self: GenerateCallbacks) bool {
        if (self.is_cancelled_fn) |f| return f(self.ctx);
        return false;
    }

    pub fn heartbeat(self: GenerateCallbacks) !void {
        if (self.heartbeat_fn) |f| return f(self.ctx);
    }
};

pub const GenerateStats = struct {
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    prefill_ms: f64 = 0.0,
    decode_ms: f64 = 0.0,
    ttft_ms: f64 = 0.0,
    vision_encode_ms: f64 = 0.0,
    images: u32 = 0,
    image_tokens: u32 = 0,
    draft_steps: u32 = 0,
    draft_proposed: u32 = 0,
    draft_accepted: u32 = 0,
    stopped_by_eos: bool = true,
    cancelled: bool = false,

    pub fn prefillTps(self: GenerateStats) f64 {
        const eval_toks = self.prompt_tokens -| self.cached_tokens;
        if (eval_toks == 0 or self.prefill_ms <= 0.0) return 0.0;
        return @as(f64, @floatFromInt(eval_toks)) / (self.prefill_ms / 1000.0);
    }

    pub fn decodeTps(self: GenerateStats) f64 {
        if (self.completion_tokens <= 1 or self.decode_ms <= 0.0) return 0.0;
        return @as(f64, @floatFromInt(self.completion_tokens - 1)) / (self.decode_ms / 1000.0);
    }

    pub fn acceptRate(self: GenerateStats) f64 {
        if (self.draft_proposed == 0) return 0.0;
        return @as(f64, @floatFromInt(self.draft_accepted)) / @as(f64, @floatFromInt(self.draft_proposed));
    }

    pub fn meanTokensPerStep(self: GenerateStats) f64 {
        if (self.draft_steps == 0) return 1.0;
        return @as(f64, @floatFromInt(self.draft_accepted + self.draft_steps)) / @as(f64, @floatFromInt(self.draft_steps));
    }
};

const TargetKernels = struct {
    gemm_bf16: gemm.Kernel,
    gemm_bf16_f32: gemm.Kernel,
    gemm_m16: metal.KernelId,
    gemm_f32_m16: metal.KernelId,
    gemv_bf16: metal.KernelId,
    gemv_bf16_f32: metal.KernelId,
    embed: metal.KernelId,
    rmsnorm: metal.KernelId,
    post_norm_res: metal.KernelId,
    qk_rope_kv: metal.KernelId,
    attn_dec_splitk: metal.KernelId,
    attn_combine_gated: metal.KernelId,
    attn_prefill_nax: metal.KernelId,
    attn_prefill_q8: metal.KernelId,
    swiglu: metal.KernelId,
    softcap_f32: metal.KernelId,
    argmax_s1: metal.KernelId,
    argmax_s2: metal.KernelId,
    vis_embed_inject: metal.KernelId,

    fn load(ctx: metal.MetalCtx) !TargetKernels {
        const k = TargetKernels{
            .gemm_bf16 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_nax),
            .gemm_bf16_f32 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_nax),
            .gemm_m16 = try ctx.getKernel("glimmer_gemm_bf16_m16_nax"),
            .gemm_f32_m16 = try ctx.getKernel("glimmer_gemm_bf16_f32_m16_nax"),
            .gemv_bf16 = try ctx.getKernel("glimmer_gemv_bf16"),
            .gemv_bf16_f32 = try ctx.getKernel("glimmer_gemv_bf16_f32"),
            .embed = try ctx.getKernel("glimmer_embed_bf16"),
            .rmsnorm = try ctx.getKernel("glimmer_rmsnorm_bf16"),
            .post_norm_res = try ctx.getKernel("glimmer_post_norm_res_bf16"),
            .qk_rope_kv = try ctx.getKernel("glimmer_qk_norm_rope_kv_write"),
            .attn_dec_splitk = try ctx.getKernel("glimmer_attn_decode_splitk"),
            .attn_combine_gated = try ctx.getKernel("glimmer_attn_combine_gated"),
            .attn_prefill_nax = try ctx.getKernel("glimmer_attn_prefill_nax_gated"),
            .attn_prefill_q8 = try ctx.getKernel("glimmer_attn_prefill_q8_gated"),
            .swiglu = try ctx.getKernel("glimmer_swiglu_bf16"),
            .softcap_f32 = try ctx.getKernel("glimmer_softcap_f32"),
            .argmax_s1 = try ctx.getKernel("glimmer_argmax_s1_f32"),
            .argmax_s2 = try ctx.getKernel("glimmer_argmax_s2_f32"),
            .vis_embed_inject = try ctx.getKernel("glimmer_vis_embed_inject"),
        };
        try (try ctx.pipelineInfo(k.gemm_m16)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k.gemm_f32_m16)).checkGate(128, 32768);
        try (try ctx.pipelineInfo(k.gemv_bf16)).checkGate(128, 0);
        try (try ctx.pipelineInfo(k.gemv_bf16_f32)).checkGate(128, 0);
        try (try ctx.pipelineInfo(k.post_norm_res)).checkGate(256, 1024);
        try (try ctx.pipelineInfo(k.qk_rope_kv)).checkGate(32, 0);
        try (try ctx.pipelineInfo(k.attn_dec_splitk)).checkGate(128, 0);
        try (try ctx.pipelineInfo(k.attn_prefill_nax)).checkGate(64, 32768);
        try (try ctx.pipelineInfo(k.argmax_s1)).checkGate(256, 1024);
        return k;
    }
};

pub const Engine = struct {
    allocator: Allocator,
    ctx: metal.MetalCtx,
    k: TargetKernels,
    parsed_cfg: specs.ParsedConfig,
    cfg: EngineConfig,
    weights: weights_mod.TargetWeights,
    dflash: ?dflash2_mod.DFlash2Engine = null,
    vision: ?vision_mod.VisionTower = null,
    prefix_cache: prefix_mod.PrefixStateCache,

    mu: c.pthread_mutex_t = c.PTHREAD_MUTEX_INITIALIZER,

    // KV caches
    local_k: metal.MetalBuf, // [39, ring_cap(2080), 256] (bf16 or i8)
    local_v: metal.MetalBuf, // [39, ring_cap(2080), 256]
    local_ks: ?metal.MetalBuf, // [39, ring_cap(2080), 8] f32 (if q8)
    local_vs: ?metal.MetalBuf, // [39, ring_cap(2080), 8] f32 (if q8)
    global_k: metal.MetalBuf, // [13, max_ctx, 256]
    global_v: metal.MetalBuf, // [13, max_ctx, 256]
    global_ks: ?metal.MetalBuf, // [13, max_ctx, 8] f32 (if q8)
    global_vs: ?metal.MetalBuf, // [13, max_ctx, 8] f32 (if q8)

    // Preallocated scratch (sized for `prefill_chunk`)
    tok_ids_buf: metal.MetalBuf, // [prefill_chunk] u32
    pos_buf: metal.MetalBuf, // [prefill_chunk] u32
    vis_src_rows_buf: metal.MetalBuf, // [prefill_chunk] i32
    x_buf: metal.MetalBuf, // [prefill_chunk, 6656] BF16 (residual stream)
    h_buf: metal.MetalBuf, // [prefill_chunk, 6656] BF16 (normed input)
    q_buf: metal.MetalBuf, // [prefill_chunk, 4096] BF16
    k_buf: metal.MetalBuf, // [prefill_chunk, 256] BF16
    v_buf: metal.MetalBuf, // [prefill_chunk, 256] BF16
    gate_buf: metal.MetalBuf, // [prefill_chunk, 4096] BF16 (attn output gate)
    attn_out_buf: metal.MetalBuf, // [prefill_chunk, 4096] BF16
    branch_out_buf: metal.MetalBuf, // [prefill_chunk, 6656] BF16 (o_proj / down_proj)
    mlp_g_buf: metal.MetalBuf, // [prefill_chunk, 19968] BF16
    mlp_u_buf: metal.MetalBuf, // [prefill_chunk, 19968] BF16
    mlp_act_buf: metal.MetalBuf, // [prefill_chunk, 19968] BF16
    split_o_buf: metal.MetalBuf, // [16, 32, 32, 128] F32 (8 MiB, up to 32 splits for 1M ctx!)
    split_ml_buf: metal.MetalBuf, // [16, 32, 32] float2 (128 KiB)
    taps_buf: ?metal.MetalBuf, // [prefill_chunk, 5, 6656] BF16 (only allocated if dflash2 loaded)

    // Logit & argmax scratch (supports up to 16 rows simultaneously for DFlash-2 verify!)
    logits_f32_buf: metal.MetalBuf, // [16, 202048] F32 (~12.3 MiB)
    argmax_pv_buf: metal.MetalBuf, // [16, 256] F32
    argmax_pi_buf: metal.MetalBuf, // [16, 256] u32
    argmax_out_buf: metal.MetalBuf, // [16] u32

    pub fn init(
        allocator: Allocator,
        metallib_path: [:0]const u8,
        model_dir: []const u8,
        cfg_in: EngineConfig,
    ) !Engine {
        const ctx = try metal.MetalCtx.init(metallib_path);
        errdefer ctx.deinit();

        const k = try TargetKernels.load(ctx);

        // Parse and validate `config.json`
        const cfg_path = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
        defer allocator.free(cfg_path);
        const cfg_reg = try mmap.MmapRegion.openReadOnly(cfg_path, .sequential);
        defer cfg_reg.deinit();
        const parsed_cfg = try specs.parseConfigJson(allocator, cfg_reg.bytes);

        var cfg = cfg_in;
        cfg.prefill_chunk = @max(@min(cfg.prefill_chunk, 4096), DFlash2Arch.block_size);
        cfg.max_ctx = @min(cfg.max_ctx, parsed_cfg.max_position_embeddings);

        var weights = try weights_mod.TargetWeights.load(allocator, ctx, model_dir);
        errdefer weights.deinit();

        // Optional DFlash-2 assistant auto-discovery (`<model_dir>-assistant` or explicit `draft_model_dir`)
        var dflash: ?dflash2_mod.DFlash2Engine = null;
        errdefer if (dflash) |*df| df.deinit();
        if (cfg.spec_mode == .dflash2) {
            if (cfg.draft_model_dir) |d_dir| {
                dflash = try dflash2_mod.DFlash2Engine.init(allocator, ctx, d_dir, cfg.prefill_chunk);
            } else {
                const trimmed = std.mem.trimEnd(u8, model_dir, "/");
                const auto_dir = try std.fmt.allocPrint(allocator, "{s}-assistant", .{trimmed});
                defer allocator.free(auto_dir);
                const probe_st = try std.fs.path.join(allocator, &.{ auto_dir, "model.safetensors" });
                defer allocator.free(probe_st);
                if (fileExists(probe_st)) {
                    dflash = try dflash2_mod.DFlash2Engine.init(allocator, ctx, auto_dir, cfg.prefill_chunk);
                }
            }
        }

        const vision: ?vision_mod.VisionTower = if (cfg.enable_vision and weights.has_vision)
            vision_mod.VisionTower.initLazy(ctx, weights.registry, parsed_cfg.use_ij_pos_encoding)
        else
            null;

        const elem_bytes: usize = if (cfg.kv_mode == .bf16) 2 else 1;
        const local_kv_bytes: usize = @as(usize, Arch.num_local_layers) * @as(usize, Arch.ring_cap) * @as(usize, Arch.kv_dim) * elem_bytes;
        const global_kv_bytes: usize = @as(usize, Arch.num_global_layers) * @as(usize, cfg.max_ctx) * @as(usize, Arch.kv_dim) * elem_bytes;
        const local_sc_bytes: usize = @as(usize, Arch.num_local_layers) * @as(usize, Arch.ring_cap) * @as(usize, Arch.num_kv_heads) * 4 * @sizeOf(f32);
        const global_sc_bytes: usize = @as(usize, Arch.num_global_layers) * @as(usize, cfg.max_ctx) * @as(usize, Arch.num_kv_heads) * 4 * @sizeOf(f32);

        var local_k = try allocZero(ctx, local_kv_bytes);
        errdefer local_k.deinit();
        var local_v = try allocZero(ctx, local_kv_bytes);
        errdefer local_v.deinit();
        const local_ks: ?metal.MetalBuf = if (cfg.kv_mode == .q8) try allocZero(ctx, local_sc_bytes) else null;
        errdefer if (local_ks) |b| b.deinit();
        const local_vs: ?metal.MetalBuf = if (cfg.kv_mode == .q8) try allocZero(ctx, local_sc_bytes) else null;
        errdefer if (local_vs) |b| b.deinit();

        const global_k = try allocZero(ctx, global_kv_bytes);
        errdefer global_k.deinit();
        const global_v = try allocZero(ctx, global_kv_bytes);
        errdefer global_v.deinit();
        const global_ks: ?metal.MetalBuf = if (cfg.kv_mode == .q8) try allocZero(ctx, global_sc_bytes) else null;
        errdefer if (global_ks) |b| b.deinit();
        const global_vs: ?metal.MetalBuf = if (cfg.kv_mode == .q8) try allocZero(ctx, global_sc_bytes) else null;
        errdefer if (global_vs) |b| b.deinit();

        const C: usize = cfg.prefill_chunk;
        const H: usize = Arch.hidden_size;
        const I: usize = Arch.intermediate_size;
        const Q: usize = Arch.q_dim;
        const KV: usize = Arch.kv_dim;

        var tok_ids_buf = try ctx.allocShared(C * 4);
        errdefer tok_ids_buf.deinit();
        var pos_buf = try ctx.allocShared(C * 4);
        errdefer pos_buf.deinit();
        var vis_src_rows_buf = try ctx.allocShared(C * 4);
        errdefer vis_src_rows_buf.deinit();
        var x_buf = try ctx.allocShared(C * H * 2);
        errdefer x_buf.deinit();
        var h_buf = try ctx.allocShared(C * H * 2);
        errdefer h_buf.deinit();
        var q_buf = try ctx.allocShared(C * Q * 2);
        errdefer q_buf.deinit();
        var k_buf = try ctx.allocShared(C * KV * 2);
        errdefer k_buf.deinit();
        var v_buf = try ctx.allocShared(C * KV * 2);
        errdefer v_buf.deinit();
        var gate_buf = try ctx.allocShared(C * Q * 2);
        errdefer gate_buf.deinit();
        var attn_out_buf = try ctx.allocShared(C * Q * 2);
        errdefer attn_out_buf.deinit();
        var branch_out_buf = try ctx.allocShared(C * H * 2);
        errdefer branch_out_buf.deinit();
        var mlp_g_buf = try ctx.allocShared(C * I * 2);
        errdefer mlp_g_buf.deinit();
        var mlp_u_buf = try ctx.allocShared(C * I * 2);
        errdefer mlp_u_buf.deinit();
        var mlp_act_buf = try ctx.allocShared(C * I * 2);
        errdefer mlp_act_buf.deinit();
        var split_o_buf = try ctx.allocShared(DFlash2Arch.block_size * Arch.num_heads * 32 * Arch.head_dim * 4);
        errdefer split_o_buf.deinit();
        var split_ml_buf = try ctx.allocShared(DFlash2Arch.block_size * Arch.num_heads * 32 * 8);
        errdefer split_ml_buf.deinit();

        const taps_buf: ?metal.MetalBuf = if (dflash != null)
            try ctx.allocShared(C * DFlash2Arch.num_taps * H * 2)
        else
            null;
        errdefer if (taps_buf) |b| b.deinit();

        var logits_f32_buf = try ctx.allocShared(@as(usize, DFlash2Arch.block_size) * @as(usize, Arch.vocab_size) * 4);
        errdefer logits_f32_buf.deinit();
        var argmax_pv_buf = try ctx.allocShared(@as(usize, DFlash2Arch.block_size) * 256 * 4);
        errdefer argmax_pv_buf.deinit();
        var argmax_pi_buf = try ctx.allocShared(@as(usize, DFlash2Arch.block_size) * 256 * 4);
        errdefer argmax_pi_buf.deinit();
        var argmax_out_buf = try ctx.allocShared(@as(usize, DFlash2Arch.block_size) * 4);
        errdefer argmax_out_buf.deinit();

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .k = k,
            .parsed_cfg = parsed_cfg,
            .cfg = cfg,
            .weights = weights,
            .dflash = dflash,
            .vision = vision,
            .prefix_cache = prefix_mod.PrefixStateCache.init(allocator, cfg.prefix_cache_entries),
            .local_k = local_k,
            .local_v = local_v,
            .local_ks = local_ks,
            .local_vs = local_vs,
            .global_k = global_k,
            .global_v = global_v,
            .global_ks = global_ks,
            .global_vs = global_vs,
            .tok_ids_buf = tok_ids_buf,
            .pos_buf = pos_buf,
            .vis_src_rows_buf = vis_src_rows_buf,
            .x_buf = x_buf,
            .h_buf = h_buf,
            .q_buf = q_buf,
            .k_buf = k_buf,
            .v_buf = v_buf,
            .gate_buf = gate_buf,
            .attn_out_buf = attn_out_buf,
            .branch_out_buf = branch_out_buf,
            .mlp_g_buf = mlp_g_buf,
            .mlp_u_buf = mlp_u_buf,
            .mlp_act_buf = mlp_act_buf,
            .split_o_buf = split_o_buf,
            .split_ml_buf = split_ml_buf,
            .taps_buf = taps_buf,
            .logits_f32_buf = logits_f32_buf,
            .argmax_pv_buf = argmax_pv_buf,
            .argmax_pi_buf = argmax_pi_buf,
            .argmax_out_buf = argmax_out_buf,
        };
    }

    pub fn deinit(self: *Engine) void {
        self.prefix_cache.deinit();
        self.argmax_out_buf.deinit();
        self.argmax_pi_buf.deinit();
        self.argmax_pv_buf.deinit();
        self.logits_f32_buf.deinit();
        if (self.taps_buf) |b| b.deinit();
        self.split_ml_buf.deinit();
        self.split_o_buf.deinit();
        self.mlp_act_buf.deinit();
        self.mlp_u_buf.deinit();
        self.mlp_g_buf.deinit();
        self.branch_out_buf.deinit();
        self.attn_out_buf.deinit();
        self.gate_buf.deinit();
        self.v_buf.deinit();
        self.k_buf.deinit();
        self.q_buf.deinit();
        self.h_buf.deinit();
        self.x_buf.deinit();
        self.vis_src_rows_buf.deinit();
        self.pos_buf.deinit();
        self.tok_ids_buf.deinit();
        if (self.global_vs) |b| b.deinit();
        if (self.global_ks) |b| b.deinit();
        self.global_v.deinit();
        self.global_k.deinit();
        if (self.local_vs) |b| b.deinit();
        if (self.local_ks) |b| b.deinit();
        self.local_v.deinit();
        self.local_k.deinit();
        if (self.dflash) |*df| df.deinit();
        self.weights.deinit();
        self.ctx.deinit();
        self.* = undefined;
    }

    pub fn lock(self: *Engine) void {
        _ = c.pthread_mutex_lock(&self.mu);
    }

    pub fn unlock(self: *Engine) void {
        _ = c.pthread_mutex_unlock(&self.mu);
    }

    pub fn hasDFlash2(self: *const Engine) bool {
        return self.dflash != null;
    }

    pub fn hasVision(self: *const Engine) bool {
        return self.vision != null;
    }

    fn allocZero(ctx: metal.MetalCtx, len: usize) !metal.MetalBuf {
        const b = try ctx.allocShared(len);
        @memset(b.bytes(), 0);
        return b;
    }

    fn fileExists(path: []const u8) bool {
        if (path.len == 0 or path.len >= std.fs.max_path_bytes) return false;
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        @memcpy(buf[0..path.len], path);
        buf[path.len] = 0;
        var st: c.Stat = undefined;
        return c.stat(buf[0..path.len :0], &st) == 0;
    }

    fn encodeMatmulBf16(
        self: *const Engine,
        x_slice: metal.BufferSlice,
        w_slice: metal.BufferSlice,
        y_slice: metal.BufferSlice,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        if (M > 16) {
            gemm.dispatch(self.ctx, self.k.gemm_bf16, .{ .M = M, .N = N, .K = K, .flags = 0 }, x_slice, w_slice, y_slice, null) catch unreachable;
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
            gemm.dispatch(self.ctx, self.k.gemm_bf16, .{ .M = M, .N = N, .K = K, .flags = 0 }, x_slice, w_slice, y_slice, null) catch unreachable;
        }
    }

    fn encodeMatmulF32(
        self: *const Engine,
        x_slice: metal.BufferSlice,
        w_slice: metal.BufferSlice,
        y_slice: metal.BufferSlice,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        if (M > 16) {
            gemm.dispatch(self.ctx, self.k.gemm_bf16_f32, .{ .M = M, .N = N, .K = K, .flags = 0 }, x_slice, w_slice, y_slice, null) catch unreachable;
        } else if (M >= 5 and (K % 256 == 0)) {
            const p = abi.GlimmerGemmParams{ .M = M, .N = N, .K = K, .flags = 0 };
            x_slice.setOn(self.ctx, 0);
            w_slice.setOn(self.ctx, 1);
            y_slice.setOn(self.ctx, 2);
            self.ctx.setParams(abi.GlimmerGemmParams, &p, 3);
            self.ctx.dispatchThreadgroups(self.k.gemm_f32_m16, .{ (N + 15) / 16, 1, 1 }, .{ 128, 1, 1 });
        } else if (M <= 4) {
            const p = abi.GlimmerGemmParams{ .M = M, .N = N, .K = K, .flags = 0 };
            x_slice.setOn(self.ctx, 0);
            w_slice.setOn(self.ctx, 1);
            y_slice.setOn(self.ctx, 2);
            self.ctx.setParams(abi.GlimmerGemmParams, &p, 3);
            self.ctx.dispatchThreadgroups(self.k.gemv_bf16_f32, .{ (N + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
        } else {
            gemm.dispatch(self.ctx, self.k.gemm_bf16_f32, .{ .M = M, .N = N, .K = K, .flags = 0 }, x_slice, w_slice, y_slice, null) catch unreachable;
        }
    }

    const ForwardMode = enum {
        prefill_no_logits,
        prefill_last_logit,
        decode_all_logits,
    };

    /// Encodes a complete 52-layer Muse Glimmer 1.5 forward pass for `tokens[0..M]` at `start_pos .. start_pos + M - 1`
    /// into the caller's active Metal command buffer.
    fn encodeTargetForward(
        self: *const Engine,
        tokens: []const u32,
        start_pos: u32,
        mode: ForwardMode,
        capture_taps: bool,
        vis_emb_buf: ?*const metal.MetalBuf,
        vis_src_rows: ?[]const i32,
    ) void {
        const M: u32 = @intCast(tokens.len);
        const H: u32 = Arch.hidden_size;
        const I: u32 = Arch.intermediate_size;
        const Q: u32 = Arch.q_dim;
        const KV: u32 = Arch.kv_dim;

        const tok_dst = self.tok_ids_buf.asSlice(u32);
        const pos_dst = self.pos_buf.asSlice(u32);
        for (tokens, 0..) |t, i| {
            tok_dst[i] = t;
            pos_dst[i] = start_pos + @as(u32, @intCast(i));
        }

        // 0. Embed tokens with weightless RMSNorm (`MuseGlimmerTextNormedEmbedding`) -> `x_buf`
        const p_emb = abi.GlimmerEmbedParams{
            .n_tokens = M,
            .hidden_size = H,
            .apply_norm = 1,
            .eps = self.parsed_cfg.rms_norm_eps,
        };
        self.ctx.setBuf(&self.tok_ids_buf, 0, 0);
        self.weights.embed_tokens.setOn(self.ctx, 1);
        self.ctx.setBuf(&self.x_buf, 0, 2);
        self.ctx.setParams(abi.GlimmerEmbedParams, &p_emb, 3);
        self.ctx.dispatchThreadgroups(self.k.embed, .{ M, 1, 1 }, .{ 256, 1, 1 });

        // Optional multimodal vision embedding scatter onto `<|patch|>` rows
        if (vis_emb_buf) |vbuf| {
            if (vis_src_rows) |rows| {
                @memcpy(self.vis_src_rows_buf.asSlice(i32)[0..M], rows[0..M]);
                const p_inj = abi.GlimmerVisInjectParams{ .n_tokens = M, .hidden_size = H };
                self.ctx.setBuf(&self.vis_src_rows_buf, 0, 0);
                self.ctx.setBuf(vbuf, 0, 1);
                self.ctx.setBuf(&self.x_buf, 0, 2);
                self.ctx.setParams(abi.GlimmerVisInjectParams, &p_inj, 3);
                self.ctx.dispatchThreadgroups(self.k.vis_embed_inject, .{ M, 1, 1 }, .{ 256, 1, 1 });
            }
        }

        // Layer 0 input_layernorm (centered 1+w, eps=1e-5) -> `h_buf`
        const p_ln0 = abi.GlimmerRmsNormParams{
            .rows = M,
            .dim = H,
            .centered = 1,
            .eps = self.parsed_cfg.rms_norm_eps,
        };
        self.ctx.setBuf(&self.x_buf, 0, 0);
        self.weights.layers[0].input_ln.setOn(self.ctx, 1);
        self.ctx.setBuf(&self.h_buf, 0, 2);
        self.ctx.setParams(abi.GlimmerRmsNormParams, &p_ln0, 3);
        self.ctx.dispatchThreadgroups(self.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 });

        const x_s = metal.BufferSlice.whole(&self.x_buf).subslice(0, @as(usize, M) * H * 2) catch unreachable;
        const h_s = metal.BufferSlice.whole(&self.h_buf).subslice(0, @as(usize, M) * H * 2) catch unreachable;
        const q_s = metal.BufferSlice.whole(&self.q_buf).subslice(0, @as(usize, M) * Q * 2) catch unreachable;
        const k_s = metal.BufferSlice.whole(&self.k_buf).subslice(0, @as(usize, M) * KV * 2) catch unreachable;
        const v_s = metal.BufferSlice.whole(&self.v_buf).subslice(0, @as(usize, M) * KV * 2) catch unreachable;
        const g_s = metal.BufferSlice.whole(&self.gate_buf).subslice(0, @as(usize, M) * Q * 2) catch unreachable;
        const ao_s = metal.BufferSlice.whole(&self.attn_out_buf).subslice(0, @as(usize, M) * Q * 2) catch unreachable;
        const bo_s = metal.BufferSlice.whole(&self.branch_out_buf).subslice(0, @as(usize, M) * H * 2) catch unreachable;
        const mg_s = metal.BufferSlice.whole(&self.mlp_g_buf).subslice(0, @as(usize, M) * I * 2) catch unreachable;
        const mu_s = metal.BufferSlice.whole(&self.mlp_u_buf).subslice(0, @as(usize, M) * I * 2) catch unreachable;
        const ma_s = metal.BufferSlice.whole(&self.mlp_act_buf).subslice(0, @as(usize, M) * I * 2) catch unreachable;

        const elem_bytes: usize = if (self.cfg.kv_mode == .bf16) 2 else 1;
        const local_layer_kv_stride: usize = @as(usize, Arch.ring_cap) * @as(usize, KV) * elem_bytes;
        const global_layer_kv_stride: usize = @as(usize, self.cfg.max_ctx) * @as(usize, KV) * elem_bytes;
        const local_layer_sc_stride: usize = @as(usize, Arch.ring_cap) * @as(usize, Arch.num_kv_heads) * 4 * @sizeOf(f32);
        const global_layer_sc_stride: usize = @as(usize, self.cfg.max_ctx) * @as(usize, Arch.num_kv_heads) * 4 * @sizeOf(f32);

        const max_pos = start_pos + M - 1;
        const kv_mode_u32: u32 = @backingInt(self.cfg.kv_mode);
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(Arch.head_dim)));
        const use_splitk = (M <= DFlash2Arch.block_size);
        const taps_ptr: *const metal.MetalBuf = if (self.taps_buf) |*tb| tb else &self.x_buf;

        // 1..52 Decoder Layers
        for (0..Arch.num_layers) |l| {
            const lw = self.weights.layers[l];
            const is_local = Arch.isLocalLayer(l);

            // 1a. Q, K, V, and Attention Output Gate projections from `h_buf`
            self.encodeMatmulBf16(h_s, lw.q_proj, q_s, M, Q, H);
            self.encodeMatmulBf16(h_s, lw.k_proj, k_s, M, KV, H);
            self.encodeMatmulBf16(h_s, lw.v_proj, v_s, M, KV, H);
            self.encodeMatmulBf16(h_s, lw.attn_gate_proj, g_s, M, Q, H);

            // 1b. QK-norm (* 3.87 on Q) + conditional NeoX RoPE (local) / NoPE (global) + KV write
            const kv_k_buf: *const metal.MetalBuf = if (is_local) &self.local_k else &self.global_k;
            const kv_v_buf: *const metal.MetalBuf = if (is_local) &self.local_v else &self.global_v;
            const kv_off: usize = if (is_local)
                Arch.localLayerSlot(l) * local_layer_kv_stride
            else
                Arch.globalLayerSlot(l) * global_layer_kv_stride;
            const sc_off: usize = if (is_local)
                Arch.localLayerSlot(l) * local_layer_sc_stride
            else
                Arch.globalLayerSlot(l) * global_layer_sc_stride;
            const ks_buf: *const metal.MetalBuf = if (is_local)
                (if (self.local_ks) |*b| b else &self.local_k)
            else
                (if (self.global_ks) |*b| b else &self.global_k);
            const vs_buf: *const metal.MetalBuf = if (is_local)
                (if (self.local_vs) |*b| b else &self.local_v)
            else
                (if (self.global_vs) |*b| b else &self.global_v);

            const p_qk = abi.GlimmerQkRopeKvParams{
                .n_tokens = M,
                .n_heads = Arch.num_heads,
                .n_kv_heads = Arch.num_kv_heads,
                .head_dim = Arch.head_dim,
                .is_local = if (is_local) 1 else 0,
                .ring_cap = Arch.ring_cap,
                .kv_mode = kv_mode_u32,
                .eps = self.parsed_cfg.rms_norm_eps,
                .qk_scale = self.parsed_cfg.qk_scale_factor,
                .rope_theta = self.parsed_cfg.rope_theta,
            };
            self.ctx.setBuf(&self.q_buf, 0, 0);
            self.ctx.setBuf(&self.k_buf, 0, 1);
            self.ctx.setBuf(&self.v_buf, 0, 2);
            self.ctx.setBuf(kv_k_buf, kv_off, 3);
            self.ctx.setBuf(kv_v_buf, kv_off, 4);
            self.ctx.setBuf(ks_buf, if (self.cfg.kv_mode == .q8) sc_off else 0, 5);
            self.ctx.setBuf(vs_buf, if (self.cfg.kv_mode == .q8) sc_off else 0, 6);
            self.ctx.setBuf(&self.pos_buf, 0, 7);
            self.ctx.setParams(abi.GlimmerQkRopeKvParams, &p_qk, 8);
            self.ctx.dispatchThreadgroups(self.k.qk_rope_kv, .{ Arch.num_heads + Arch.num_kv_heads, M, 1 }, .{ 32, 1, 1 });

            // 1c. Attention + Fused Sigmoid Output Gate -> `attn_out_buf`
            const eff_len: u32 = if (is_local) @min(max_pos + 1, Arch.sliding_window) else (max_pos + 1);
            const num_splits: u32 = if (eff_len <= 128) 4 else if (eff_len <= 1024) 8 else if (eff_len <= 8192) 16 else 32;
            const p_attn = abi.GlimmerAttnParams{
                .n_tokens = M,
                .n_heads = Arch.num_heads,
                .n_kv_heads = Arch.num_kv_heads,
                .head_dim = Arch.head_dim,
                .is_local = if (is_local) 1 else 0,
                .window_size = Arch.sliding_window,
                .ring_cap = Arch.ring_cap,
                .num_splits = num_splits,
                .kv_mode = kv_mode_u32,
                .scale = attn_scale,
            };

            if (use_splitk) {
                self.ctx.setBuf(&self.q_buf, 0, 0);
                self.ctx.setBuf(kv_k_buf, kv_off, 1);
                self.ctx.setBuf(kv_v_buf, kv_off, 2);
                self.ctx.setBuf(ks_buf, if (self.cfg.kv_mode == .q8) sc_off else 0, 3);
                self.ctx.setBuf(vs_buf, if (self.cfg.kv_mode == .q8) sc_off else 0, 4);
                self.ctx.setBuf(&self.pos_buf, 0, 5);
                self.ctx.setBuf(&self.split_o_buf, 0, 6);
                self.ctx.setBuf(&self.split_ml_buf, 0, 7);
                self.ctx.setParams(abi.GlimmerAttnParams, &p_attn, 8);
                self.ctx.dispatchThreadgroups(self.k.attn_dec_splitk, .{ Arch.num_heads / 4, num_splits, M }, .{ 128, 1, 1 });

                self.ctx.setBuf(&self.split_o_buf, 0, 0);
                self.ctx.setBuf(&self.split_ml_buf, 0, 1);
                self.ctx.setBuf(&self.gate_buf, 0, 2);
                self.ctx.setBuf(&self.attn_out_buf, 0, 3);
                self.ctx.setParams(abi.GlimmerAttnParams, &p_attn, 4);
                self.ctx.dispatchThreadgroups(self.k.attn_combine_gated, .{ Arch.num_heads, 2, M }, .{ 32, 1, 1 });
            } else if (self.cfg.kv_mode == .bf16) {
                self.ctx.setBuf(&self.q_buf, 0, 0);
                self.ctx.setBuf(kv_k_buf, kv_off, 1);
                self.ctx.setBuf(kv_v_buf, kv_off, 2);
                self.ctx.setBuf(&self.pos_buf, 0, 3);
                self.ctx.setBuf(&self.gate_buf, 0, 4);
                self.ctx.setBuf(&self.attn_out_buf, 0, 5);
                self.ctx.setParams(abi.GlimmerAttnParams, &p_attn, 6);
                self.ctx.dispatchThreadgroups(self.k.attn_prefill_nax, .{ (M + 31) / 32, Arch.num_heads, 1 }, .{ 64, 1, 1 });
            } else {
                self.ctx.setBuf(&self.q_buf, 0, 0);
                self.ctx.setBuf(kv_k_buf, kv_off, 1);
                self.ctx.setBuf(kv_v_buf, kv_off, 2);
                self.ctx.setBuf(ks_buf, sc_off, 3);
                self.ctx.setBuf(vs_buf, sc_off, 4);
                self.ctx.setBuf(&self.pos_buf, 0, 5);
                self.ctx.setBuf(&self.gate_buf, 0, 6);
                self.ctx.setBuf(&self.attn_out_buf, 0, 7);
                self.ctx.setParams(abi.GlimmerAttnParams, &p_attn, 8);
                self.ctx.dispatchThreadgroups(self.k.attn_prefill_q8, .{ (M + 3) / 4, Arch.num_heads, 1 }, .{ 128, 1, 1 });
            }

            // 1d. o_proj -> `branch_out_buf`
            self.encodeMatmulBf16(ao_s, lw.o_proj, bo_s, M, H, Q);

            // 1e. Fused post_attention_layernorm (eps=1e-8, 1+w) + residual add + pre_feedforward_layernorm (eps=1e-5, 1+w) -> `h_buf`
            const p_post_attn = abi.GlimmerPostNormResParams{
                .rows = M,
                .dim = H,
                .do_next_norm = 1,
                .capture_tap = 0,
                .tap_slot = 0,
                .num_taps = DFlash2Arch.num_taps,
                .post_eps = self.parsed_cfg.post_norm_eps,
                .next_eps = self.parsed_cfg.rms_norm_eps,
            };
            self.ctx.setBuf(&self.branch_out_buf, 0, 0);
            lw.post_attn_ln.setOn(self.ctx, 1);
            self.ctx.setBuf(&self.x_buf, 0, 2);
            lw.pre_ffn_ln.setOn(self.ctx, 3);
            self.ctx.setBuf(&self.h_buf, 0, 4);
            self.ctx.setBuf(taps_ptr, 0, 5);
            self.ctx.setParams(abi.GlimmerPostNormResParams, &p_post_attn, 6);
            self.ctx.dispatchThreadgroups(self.k.post_norm_res, .{ M, 1, 1 }, .{ 256, 1, 1 });

            // 2a. Dense SwiGLU MLP (6656 -> 19968 -> 6656)
            self.encodeMatmulBf16(h_s, lw.mlp_gate_proj, mg_s, M, I, H);
            self.encodeMatmulBf16(h_s, lw.mlp_up_proj, mu_s, M, I, H);
            const p_sw = abi.GlimmerElemParams{ .n_elems = M * I };
            self.ctx.setBuf(&self.mlp_g_buf, 0, 0);
            self.ctx.setBuf(&self.mlp_u_buf, 0, 1);
            self.ctx.setBuf(&self.mlp_act_buf, 0, 2);
            self.ctx.setParams(abi.GlimmerElemParams, &p_sw, 3);
            self.ctx.dispatchThreadgroups(self.k.swiglu, .{ (M * I + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
            self.encodeMatmulBf16(ma_s, lw.mlp_down_proj, bo_s, M, H, I);

            // 2b. Fused post_feedforward_layernorm (eps=1e-8, 1+w) + residual add + optional DFlash-2 tap capture + next layer input_ln
            const tap_slot_opt: ?u32 = if (capture_taps and self.taps_buf != null) DFlash2Arch.tapSlotForLayer(l) else null;
            const has_next = (l + 1 < Arch.num_layers);
            const p_post_ffn = abi.GlimmerPostNormResParams{
                .rows = M,
                .dim = H,
                .do_next_norm = if (has_next) 1 else 0,
                .capture_tap = if (tap_slot_opt != null) 1 else 0,
                .tap_slot = tap_slot_opt orelse 0,
                .num_taps = DFlash2Arch.num_taps,
                .post_eps = self.parsed_cfg.post_norm_eps,
                .next_eps = self.parsed_cfg.rms_norm_eps,
            };
            self.ctx.setBuf(&self.branch_out_buf, 0, 0);
            lw.post_ffn_ln.setOn(self.ctx, 1);
            self.ctx.setBuf(&self.x_buf, 0, 2);
            if (has_next) {
                self.weights.layers[l + 1].input_ln.setOn(self.ctx, 3);
            } else {
                self.weights.final_norm.setOn(self.ctx, 3);
            }
            self.ctx.setBuf(&self.h_buf, 0, 4);
            self.ctx.setBuf(taps_ptr, 0, 5);
            self.ctx.setParams(abi.GlimmerPostNormResParams, &p_post_ffn, 6);
            self.ctx.dispatchThreadgroups(self.k.post_norm_res, .{ M, 1, 1 }, .{ 256, 1, 1 });
        }

        if (mode == .prefill_no_logits) return;

        // 3. Final PLAIN RMSNorm (`model.language_model.norm`: NO `+1` offset!, eps=1e-5) + lm_head + softcap + argmax
        const logit_rows: u32 = if (mode == .prefill_last_logit) 1 else M;
        const src_row_off: usize = if (mode == .prefill_last_logit) (@as(usize, M - 1) * H * 2) else 0;

        const p_final_ln = abi.GlimmerRmsNormParams{
            .rows = logit_rows,
            .dim = H,
            .centered = 0, // IMPORTANT: final norm is plain `x * w`, NOT `x * (1 + w)`!
            .eps = self.parsed_cfg.rms_norm_eps,
        };
        self.ctx.setBuf(&self.x_buf, src_row_off, 0);
        self.weights.final_norm.setOn(self.ctx, 1);
        self.ctx.setBuf(&self.h_buf, 0, 2);
        self.ctx.setParams(abi.GlimmerRmsNormParams, &p_final_ln, 3);
        self.ctx.dispatchThreadgroups(self.k.rmsnorm, .{ logit_rows, 1, 1 }, .{ 256, 1, 1 });

        const h_logit_s = metal.BufferSlice.whole(&self.h_buf).subslice(0, @as(usize, logit_rows) * H * 2) catch unreachable;
        const l_out_s = metal.BufferSlice.whole(&self.logits_f32_buf).subslice(0, @as(usize, logit_rows) * Arch.vocab_size * 4) catch unreachable;
        self.encodeMatmulF32(h_logit_s, self.weights.lm_head, l_out_s, logit_rows, Arch.vocab_size, H);

        // Apply `output_multiplier` + `final_logit_softcapping` (`20.0 * tanh(x * mult / 20.0)`)
        const p_sc = abi.GlimmerSoftcapParams{
            .rows = logit_rows,
            .vocab_size = Arch.vocab_size,
            .output_multiplier = self.parsed_cfg.output_multiplier,
            .final_logit_softcap = self.parsed_cfg.final_logit_softcapping,
        };
        const total_l: u32 = logit_rows * Arch.vocab_size;
        self.ctx.setBuf(&self.logits_f32_buf, 0, 0);
        self.ctx.setParams(abi.GlimmerSoftcapParams, &p_sc, 1);
        self.ctx.dispatchThreadgroups(self.k.softcap_f32, .{ (total_l + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        // Deterministic GPU 2-stage Argmax for all `logit_rows`
        const p_am = abi.GlimmerTopkParams{
            .rows = logit_rows,
            .vocab_size = Arch.vocab_size,
            .num_chunks = 256,
            .top_k = 1,
            .output_multiplier = 1.0,
            .final_logit_softcap = 0.0,
        };
        self.ctx.setBuf(&self.logits_f32_buf, 0, 0);
        self.ctx.setBuf(&self.argmax_pv_buf, 0, 1);
        self.ctx.setBuf(&self.argmax_pi_buf, 0, 2);
        self.ctx.setParams(abi.GlimmerTopkParams, &p_am, 3);
        self.ctx.dispatchThreadgroups(self.k.argmax_s1, .{ 256, logit_rows, 1 }, .{ 256, 1, 1 });

        self.ctx.setBuf(&self.argmax_pv_buf, 0, 0);
        self.ctx.setBuf(&self.argmax_pi_buf, 0, 1);
        self.ctx.setBuf(&self.argmax_out_buf, 0, 2);
        self.ctx.setParams(abi.GlimmerTopkParams, &p_am, 3);
        self.ctx.dispatchThreadgroups(self.k.argmax_s2, .{ logit_rows, 1, 1 }, .{ 256, 1, 1 });

        _ = x_s;
    }

    /// Run a clean prefill over `tokens` from position 0 and return the final token's softcapped FP32 logits.
    /// Used by `kiln glimmer verify` for golden logit parity against PyTorch/HF reference!
    pub fn forwardFinalLogits(self: *Engine, tokens: []const u32, out_logits: []f32) !f64 {
        if (tokens.len == 0 or tokens.len > self.cfg.max_ctx) return error.InvalidPromptLength;
        if (out_logits.len < Arch.vocab_size) return error.BufferTooSmall;
        self.lock();
        defer self.unlock();

        var total_ms: f64 = 0.0;
        var pos: usize = 0;
        while (pos < tokens.len) {
            const chunk_len = @min(tokens.len - pos, @as(usize, self.cfg.prefill_chunk));
            const is_last = (pos + chunk_len == tokens.len);
            try self.ctx.begin(false);
            errdefer self.ctx.discard();
            self.encodeTargetForward(
                tokens[pos .. pos + chunk_len],
                @intCast(pos),
                if (is_last) .prefill_last_logit else .prefill_no_logits,
                false,
                null,
                null,
            );
            total_ms += try self.ctx.commitWait();
            pos += chunk_len;
        }
        const logits_src = self.logits_f32_buf.asSlice(f32)[0..Arch.vocab_size];
        @memcpy(out_logits[0..Arch.vocab_size], logits_src);
        return total_ms;
    }

    fn snapshotState(
        self: *const Engine,
        key_tokens: []const u32,
        seq_len: u32,
        next_token: ?u32,
        kind: prefix_mod.EntryKind,
    ) !prefix_mod.PrefixEntry {
        const alloc = self.allocator;
        const elem_bytes: usize = if (self.cfg.kv_mode == .bf16) 2 else 1;
        const row_bytes: usize = @as(usize, Arch.kv_dim) * elem_bytes;
        const sc_row_bytes: usize = @as(usize, Arch.num_kv_heads) * 4 * @sizeOf(f32);
        const global_layer_stride: usize = @as(usize, self.cfg.max_ctx) * row_bytes;
        const global_sc_stride: usize = @as(usize, self.cfg.max_ctx) * sc_row_bytes;
        const local_layer_stride: usize = @as(usize, Arch.ring_cap) * row_bytes;
        const local_sc_stride: usize = @as(usize, Arch.ring_cap) * sc_row_bytes;

        const tok_dup = try alloc.dupe(u32, key_tokens[0..seq_len]);
        errdefer alloc.free(tok_dup);

        // Global KV [13, seq_len, row_bytes]
        const g_per_layer = @as(usize, seq_len) * row_bytes;
        const global_k = try alloc.alloc(u8, Arch.num_global_layers * g_per_layer);
        errdefer alloc.free(global_k);
        const global_v = try alloc.alloc(u8, Arch.num_global_layers * g_per_layer);
        errdefer alloc.free(global_v);
        const gk_src = self.global_k.bytes();
        const gv_src = self.global_v.bytes();
        for (0..Arch.num_global_layers) |gl| {
            @memcpy(global_k[gl * g_per_layer ..][0..g_per_layer], gk_src[gl * global_layer_stride ..][0..g_per_layer]);
            @memcpy(global_v[gl * g_per_layer ..][0..g_per_layer], gv_src[gl * global_layer_stride ..][0..g_per_layer]);
        }

        var global_ks: ?[]u8 = null;
        errdefer if (global_ks) |b| alloc.free(b);
        var global_vs: ?[]u8 = null;
        errdefer if (global_vs) |b| alloc.free(b);
        if (self.cfg.kv_mode == .q8) {
            const g_sc_layer = @as(usize, seq_len) * sc_row_bytes;
            const gks = try alloc.alloc(u8, Arch.num_global_layers * g_sc_layer);
            errdefer alloc.free(gks);
            const gvs = try alloc.alloc(u8, Arch.num_global_layers * g_sc_layer);
            errdefer alloc.free(gvs);
            const ks_src = self.global_ks.?.bytes();
            const vs_src = self.global_vs.?.bytes();
            for (0..Arch.num_global_layers) |gl| {
                @memcpy(gks[gl * g_sc_layer ..][0..g_sc_layer], ks_src[gl * global_sc_stride ..][0..g_sc_layer]);
                @memcpy(gvs[gl * g_sc_layer ..][0..g_sc_layer], vs_src[gl * global_sc_stride ..][0..g_sc_layer]);
            }
            global_ks = gks;
            global_vs = gvs;
        }

        // Local sliding-window KV: most recent `min(seq_len, 2048)` entries
        const slide_len: u32 = @min(seq_len, prefix_mod.slide_keep);
        const slide_start: u32 = seq_len - slide_len;
        const l_per_layer = @as(usize, slide_len) * row_bytes;
        const local_k = try alloc.alloc(u8, Arch.num_local_layers * l_per_layer);
        errdefer alloc.free(local_k);
        const local_v = try alloc.alloc(u8, Arch.num_local_layers * l_per_layer);
        errdefer alloc.free(local_v);
        const lk_src = self.local_k.bytes();
        const lv_src = self.local_v.bytes();
        for (0..Arch.num_local_layers) |ll| {
            prefix_mod.copyRingToPacked(lk_src.ptr + ll * local_layer_stride, Arch.ring_cap, slide_start, slide_len, row_bytes, local_k[ll * l_per_layer ..][0..l_per_layer]);
            prefix_mod.copyRingToPacked(lv_src.ptr + ll * local_layer_stride, Arch.ring_cap, slide_start, slide_len, row_bytes, local_v[ll * l_per_layer ..][0..l_per_layer]);
        }

        var local_ks: ?[]u8 = null;
        errdefer if (local_ks) |b| alloc.free(b);
        var local_vs: ?[]u8 = null;
        errdefer if (local_vs) |b| alloc.free(b);
        if (self.cfg.kv_mode == .q8) {
            const l_sc_layer = @as(usize, slide_len) * sc_row_bytes;
            const lks = try alloc.alloc(u8, Arch.num_local_layers * l_sc_layer);
            errdefer alloc.free(lks);
            const lvs = try alloc.alloc(u8, Arch.num_local_layers * l_sc_layer);
            errdefer alloc.free(lvs);
            const ks_src = self.local_ks.?.bytes();
            const vs_src = self.local_vs.?.bytes();
            for (0..Arch.num_local_layers) |ll| {
                prefix_mod.copyRingToPacked(ks_src.ptr + ll * local_sc_stride, Arch.ring_cap, slide_start, slide_len, sc_row_bytes, lks[ll * l_sc_layer ..][0..l_sc_layer]);
                prefix_mod.copyRingToPacked(vs_src.ptr + ll * local_sc_stride, Arch.ring_cap, slide_start, slide_len, sc_row_bytes, lvs[ll * l_sc_layer ..][0..l_sc_layer]);
            }
            local_ks = lks;
            local_vs = lvs;
        }

        // Optional DFlash-2 rings
        var has_df = false;
        var df_start: u32 = 0;
        var df_len: u32 = 0;
        var df_k: ?[]u8 = null;
        errdefer if (df_k) |b| alloc.free(b);
        var df_v: ?[]u8 = null;
        errdefer if (df_v) |b| alloc.free(b);
        if (self.dflash) |*df| {
            has_df = true;
            df_len = @min(seq_len, DFlash2Arch.window_size);
            df_start = seq_len - df_len;
            const df_row_bytes: usize = @as(usize, DFlash2Arch.kv_dim) * 2;
            const df_layer_stride: usize = @as(usize, DFlash2Arch.window_size) * df_row_bytes;
            const df_per_layer: usize = @as(usize, df_len) * df_row_bytes;
            const dk = try alloc.alloc(u8, DFlash2Arch.num_layers * df_per_layer);
            errdefer alloc.free(dk);
            const dv = try alloc.alloc(u8, DFlash2Arch.num_layers * df_per_layer);
            errdefer alloc.free(dv);
            const dk_src = df.k_ring.bytes();
            const dv_src = df.v_ring.bytes();
            for (0..DFlash2Arch.num_layers) |dl| {
                prefix_mod.copyRingToPacked(dk_src.ptr + dl * df_layer_stride, DFlash2Arch.window_size, df_start, df_len, df_row_bytes, dk[dl * df_per_layer ..][0..df_per_layer]);
                prefix_mod.copyRingToPacked(dv_src.ptr + dl * df_layer_stride, DFlash2Arch.window_size, df_start, df_len, df_row_bytes, dv[dl * df_per_layer ..][0..df_per_layer]);
            }
            df_k = dk;
            df_v = dv;
        }

        return .{
            .tokens = tok_dup,
            .next_token = next_token,
            .kv_mode = self.cfg.kv_mode,
            .kind = kind,
            .last_used_tick = 0,
            .global_k = global_k,
            .global_v = global_v,
            .global_ks = global_ks,
            .global_vs = global_vs,
            .slide_start_pos = slide_start,
            .slide_len = slide_len,
            .local_k = local_k,
            .local_v = local_v,
            .local_ks = local_ks,
            .local_vs = local_vs,
            .has_dflash = has_df,
            .dflash_start_pos = df_start,
            .dflash_len = df_len,
            .dflash_k = df_k,
            .dflash_v = df_v,
        };
    }

    fn restoreState(self: *Engine, entry: *const prefix_mod.PrefixEntry) void {
        const seq_len: u32 = @intCast(entry.tokens.len);
        const elem_bytes: usize = if (self.cfg.kv_mode == .bf16) 2 else 1;
        const row_bytes: usize = @as(usize, Arch.kv_dim) * elem_bytes;
        const sc_row_bytes: usize = @as(usize, Arch.num_kv_heads) * 4 * @sizeOf(f32);
        const global_layer_stride: usize = @as(usize, self.cfg.max_ctx) * row_bytes;
        const global_sc_stride: usize = @as(usize, self.cfg.max_ctx) * sc_row_bytes;
        const local_layer_stride: usize = @as(usize, Arch.ring_cap) * row_bytes;
        const local_sc_stride: usize = @as(usize, Arch.ring_cap) * sc_row_bytes;

        const g_per_layer = @as(usize, seq_len) * row_bytes;
        const gk_dst = self.global_k.bytes();
        const gv_dst = self.global_v.bytes();
        for (0..Arch.num_global_layers) |gl| {
            @memcpy(gk_dst[gl * global_layer_stride ..][0..g_per_layer], entry.global_k[gl * g_per_layer ..][0..g_per_layer]);
            @memcpy(gv_dst[gl * global_layer_stride ..][0..g_per_layer], entry.global_v[gl * g_per_layer ..][0..g_per_layer]);
        }
        if (self.cfg.kv_mode == .q8) {
            const g_sc_layer = @as(usize, seq_len) * sc_row_bytes;
            const ks_dst = self.global_ks.?.bytes();
            const vs_dst = self.global_vs.?.bytes();
            for (0..Arch.num_global_layers) |gl| {
                @memcpy(ks_dst[gl * global_sc_stride ..][0..g_sc_layer], entry.global_ks.?[gl * g_sc_layer ..][0..g_sc_layer]);
                @memcpy(vs_dst[gl * global_sc_stride ..][0..g_sc_layer], entry.global_vs.?[gl * g_sc_layer ..][0..g_sc_layer]);
            }
        }

        const l_per_layer = @as(usize, entry.slide_len) * row_bytes;
        const lk_dst = self.local_k.bytes();
        const lv_dst = self.local_v.bytes();
        for (0..Arch.num_local_layers) |ll| {
            prefix_mod.copyPackedToRing(entry.local_k[ll * l_per_layer ..][0..l_per_layer], lk_dst.ptr + ll * local_layer_stride, Arch.ring_cap, entry.slide_start_pos, entry.slide_len, row_bytes);
            prefix_mod.copyPackedToRing(entry.local_v[ll * l_per_layer ..][0..l_per_layer], lv_dst.ptr + ll * local_layer_stride, Arch.ring_cap, entry.slide_start_pos, entry.slide_len, row_bytes);
        }
        if (self.cfg.kv_mode == .q8) {
            const l_sc_layer = @as(usize, entry.slide_len) * sc_row_bytes;
            const ks_dst = self.local_ks.?.bytes();
            const vs_dst = self.local_vs.?.bytes();
            for (0..Arch.num_local_layers) |ll| {
                prefix_mod.copyPackedToRing(entry.local_ks.?[ll * l_sc_layer ..][0..l_sc_layer], ks_dst.ptr + ll * local_sc_stride, Arch.ring_cap, entry.slide_start_pos, entry.slide_len, sc_row_bytes);
                prefix_mod.copyPackedToRing(entry.local_vs.?[ll * l_sc_layer ..][0..l_sc_layer], vs_dst.ptr + ll * local_sc_stride, Arch.ring_cap, entry.slide_start_pos, entry.slide_len, sc_row_bytes);
            }
        }

        if (self.dflash) |*df| {
            if (entry.has_dflash and entry.dflash_k != null and entry.dflash_v != null) {
                const df_row_bytes: usize = @as(usize, DFlash2Arch.kv_dim) * 2;
                const df_layer_stride: usize = @as(usize, DFlash2Arch.window_size) * df_row_bytes;
                const df_per_layer: usize = @as(usize, entry.dflash_len) * df_row_bytes;
                const dk_dst = df.k_ring.bytes();
                const dv_dst = df.v_ring.bytes();
                for (0..DFlash2Arch.num_layers) |dl| {
                    prefix_mod.copyPackedToRing(entry.dflash_k.?[dl * df_per_layer ..][0..df_per_layer], dk_dst.ptr + dl * df_layer_stride, DFlash2Arch.window_size, entry.dflash_start_pos, entry.dflash_len, df_row_bytes);
                    prefix_mod.copyPackedToRing(entry.dflash_v.?[dl * df_per_layer ..][0..df_per_layer], dv_dst.ptr + dl * df_layer_stride, DFlash2Arch.window_size, entry.dflash_start_pos, entry.dflash_len, df_row_bytes);
                }
            }
        }
    }

    /// Full autoregressive generation (prefix-cache lookup + chunked prefill + optional vision +
    /// plain BF16 decode OR lossless DFlash-2 16-token parallel speculative decode!).
    pub fn generate(
        self: *Engine,
        prompt_tokens: []const u32,
        cache_key_tokens: ?[]const u32,
        images: []const vp.PreparedImage,
        image_placements: []const ImagePlacement,
        max_new_tokens: u32,
        sampling: sampler_mod.SamplingParams,
        use_spec: bool,
        callbacks: GenerateCallbacks,
    ) !GenerateStats {
        if (prompt_tokens.len == 0) return error.EmptyPrompt;
        if (prompt_tokens.len >= self.cfg.max_ctx) return error.PromptTooLong;

        self.lock();
        defer self.unlock();

        var stats = GenerateStats{
            .prompt_tokens = @intCast(prompt_tokens.len),
            .images = @intCast(images.len),
        };
        const t_start = nowNs();

        const key_toks = cache_key_tokens orelse prompt_tokens;
        const spec_active = use_spec and (self.dflash != null);

        // 1. Prefix-cache lookup (exact match allowed when greedy + cached next_token; otherwise leave >= 1 token)
        var start_pos: usize = 0;
        var cached_exact_next: ?u32 = null;
        const allow_exact = sampler_mod.Sampler.isGreedy(sampling);
        if (self.prefix_cache.findBestMatchIndex(key_toks, self.cfg.kv_mode, spec_active, allow_exact)) |hit_idx| {
            const entry = self.prefix_cache.touchEntry(hit_idx);
            if (entry.tokens.len == key_toks.len and entry.next_token != null and allow_exact) {
                self.restoreState(entry);
                start_pos = entry.tokens.len;
                cached_exact_next = entry.next_token;
            } else if (entry.tokens.len < key_toks.len) {
                self.restoreState(entry);
                start_pos = entry.tokens.len;
            }
        }
        stats.cached_tokens = @intCast(start_pos);

        // 2. Encode any images that overlap the uncached suffix `[start_pos .. prompt_tokens.len)`
        var vis_emb_buf: ?metal.MetalBuf = null;
        defer if (vis_emb_buf) |b| b.deinit();
        var total_vis_rows: usize = 0;
        for (images) |*img| total_vis_rows += img.grid.nTokens();
        stats.image_tokens = @intCast(total_vis_rows);

        var needs_vision_encode = false;
        for (image_placements) |pl| {
            if (pl.token_start + pl.n_tokens > start_pos) {
                needs_vision_encode = true;
                break;
            }
        }
        if (needs_vision_encode and total_vis_rows > 0) {
            const vt = &(self.vision orelse return error.VisionNotAvailable);
            vis_emb_buf = try self.ctx.allocShared(total_vis_rows * Arch.hidden_size * 2);
            var row_cursor: usize = 0;
            for (images) |*img| {
                const ms = try vt.encodeImage(img, &vis_emb_buf.?, row_cursor);
                stats.vision_encode_ms += ms;
                row_cursor += img.grid.nTokens();
            }
        }

        // 3. Chunked prefill over `[start_pos .. prompt_tokens.len)`
        var sampler = sampler_mod.Sampler.init(sampling.seed);
        var recent_tokens: std.ArrayList(u32) = .empty;
        defer recent_tokens.deinit(self.allocator);

        var next_token: u32 = 0;
        if (cached_exact_next) |exact_tok| {
            next_token = exact_tok;
            stats.ttft_ms = elapsedMs(t_start);
        } else {
            const t_prefill = nowNs();
            var vis_rows_scratch = try self.allocator.alloc(i32, self.cfg.prefill_chunk);
            defer self.allocator.free(vis_rows_scratch);

            var pos: usize = start_pos;
            while (pos < prompt_tokens.len) {
                if (callbacks.isCancelled()) {
                    stats.cancelled = true;
                    return stats;
                }
                const chunk_len = @min(prompt_tokens.len - pos, @as(usize, self.cfg.prefill_chunk));
                const is_last = (pos + chunk_len == prompt_tokens.len);
                const remaining_after = prompt_tokens.len - (pos + chunk_len);
                // Trap #15: skip DFlash2 tap capture on chunks completely outside the tail 2048-token window!
                const capture_taps = spec_active and (remaining_after < DFlash2Arch.window_size);

                // Build per-row vision scatter indices for this chunk if any image overlaps it
                var chunk_has_vis = false;
                if (vis_emb_buf != null and image_placements.len > 0) {
                    @memset(vis_rows_scratch[0..chunk_len], -1);
                    for (image_placements) |pl| {
                        const pl_start: usize = pl.token_start;
                        const pl_end: usize = pl_start + pl.n_tokens;
                        const ov_start = @max(pos, pl_start);
                        const ov_end = @min(pos + chunk_len, pl_end);
                        if (ov_start < ov_end) {
                            chunk_has_vis = true;
                            for (ov_start..ov_end) |p_idx| {
                                vis_rows_scratch[p_idx - pos] = @intCast(pl.vis_row_start + (p_idx - pl_start));
                            }
                        }
                    }
                }

                try self.ctx.begin(false);
                errdefer self.ctx.discard();
                self.encodeTargetForward(
                    prompt_tokens[pos .. pos + chunk_len],
                    @intCast(pos),
                    if (is_last) .prefill_last_logit else .prefill_no_logits,
                    capture_taps,
                    if (chunk_has_vis) &vis_emb_buf.? else null,
                    if (chunk_has_vis) vis_rows_scratch[0..chunk_len] else null,
                );
                if (capture_taps) {
                    if (self.dflash) |*df| {
                        df.encodeContextKvAppendSlice(&self.taps_buf.?, &self.pos_buf, 0, @intCast(chunk_len));
                    }
                }
                _ = try self.ctx.commitWait();

                pos += chunk_len;
                if (!is_last) {
                    callbacks.heartbeat() catch {};
                }
            }

            stats.prefill_ms = elapsedMs(t_prefill);
            if (sampler_mod.Sampler.isGreedy(sampling)) {
                next_token = self.argmax_out_buf.asSlice(u32)[0];
            } else {
                const logits_row = self.logits_f32_buf.asSlice(f32)[0..Arch.vocab_size];
                next_token = sampler.sample(logits_row, sampling, recent_tokens.items);
            }
            stats.ttft_ms = elapsedMs(t_start);

            // Cache prompt_end snapshot for multi-turn reuse (greedy exact next token stored!)
            if (self.prefix_cache.max_entries > 0) {
                const greedy_next = self.argmax_out_buf.asSlice(u32)[0];
                if (self.snapshotState(key_toks, @intCast(prompt_tokens.len), greedy_next, .prompt_end)) |snap| {
                    self.prefix_cache.insert(snap) catch {};
                } else |_| {}
            }
        }

        // 4. Emit first token
        const eff_max: u32 = if (max_new_tokens == 0)
            (self.cfg.max_ctx -| @as(u32, @intCast(prompt_tokens.len)))
        else
            @min(max_new_tokens, self.cfg.max_ctx -| @as(u32, @intCast(prompt_tokens.len)));
        if (eff_max == 0) return stats;

        if (isStopToken(next_token)) {
            stats.stopped_by_eos = true;
            return stats;
        }
        try recent_tokens.append(self.allocator, next_token);
        stats.completion_tokens = 1;
        if (!try callbacks.emit(next_token)) {
            stats.stopped_by_eos = false;
            return stats;
        }
        if (stats.completion_tokens >= eff_max) {
            stats.stopped_by_eos = false;
            return stats;
        }

        // 5. Decode loop: lossless DFlash-2 (`block_size=16`) or plain BF16 (`M=1`)
        const t_decode = nowNs();
        var seq_len: u32 = @intCast(prompt_tokens.len);
        var pending_dflash_rows: u32 = 0;

        while (stats.completion_tokens < eff_max and seq_len + 1 < self.cfg.max_ctx) {
            if (callbacks.isCancelled()) {
                stats.cancelled = true;
                stats.stopped_by_eos = false;
                break;
            }

            if (spec_active and (seq_len + DFlash2Arch.block_size < self.cfg.max_ctx) and (eff_max - stats.completion_tokens >= 2)) {
                const df = &(self.dflash.?);

                // 5a. Draft CB: append previously committed target taps (if any) + draft 15 tokens in parallel!
                try self.ctx.begin(false);
                errdefer self.ctx.discard();
                if (pending_dflash_rows > 0) {
                    df.encodeContextKvAppendSlice(&self.taps_buf.?, &self.pos_buf, 0, pending_dflash_rows);
                    pending_dflash_rows = 0;
                }
                df.encodeDraftBlock(&self.weights, next_token, seq_len);
                _ = try self.ctx.commitWait();

                var draft_toks: [DFlash2Arch.num_proposals]u32 = undefined;
                df.readDraftTokens(&draft_toks);

                // 5b. Target Verify CB: 16 tokens `[next_token, draft[0..14]]` in ONE single weight pass!
                var block_toks: [DFlash2Arch.block_size]u32 = undefined;
                block_toks[0] = next_token;
                @memcpy(block_toks[1..DFlash2Arch.block_size], &draft_toks);

                try self.ctx.begin(false);
                errdefer self.ctx.discard();
                self.encodeTargetForward(&block_toks, seq_len, .decode_all_logits, true, null, null);
                _ = try self.ctx.commitWait();

                // 5c. Lossless sequential verification (exact greedy or exact Leviathan rejection sampling)
                const is_greedy = sampler_mod.Sampler.isGreedy(sampling);
                const argmax_ids = self.argmax_out_buf.asSlice(u32);
                const all_logits = self.logits_f32_buf.asSlice(f32);

                var accepted: u32 = 0;
                var final_tok: u32 = 0;
                var hit_stop = false;
                var keep_going = true;

                for (0..DFlash2Arch.num_proposals) |j| {
                    const verified_tok: u32 = if (is_greedy)
                        argmax_ids[j]
                    else blk: {
                        const row = all_logits[j * Arch.vocab_size .. (j + 1) * Arch.vocab_size];
                        const vr = sampler.verifyDraftToken(row, sampling, recent_tokens.items, draft_toks[j]);
                        if (!vr.accepted) {
                            final_tok = vr.token;
                            break;
                        }
                        break :blk vr.token;
                    };

                    if (verified_tok == draft_toks[j]) {
                        accepted += 1;
                        if (isStopToken(verified_tok)) {
                            hit_stop = true;
                            break;
                        }
                        try recent_tokens.append(self.allocator, verified_tok);
                        stats.completion_tokens += 1;
                        if (!try callbacks.emit(verified_tok)) {
                            keep_going = false;
                            break;
                        }
                        if (stats.completion_tokens >= eff_max) {
                            keep_going = false;
                            break;
                        }
                    } else {
                        final_tok = verified_tok;
                        break;
                    }
                }

                // If all 15 drafts accepted without stopping, sample the 16th bonus token from row 15!
                if (!hit_stop and keep_going and accepted == DFlash2Arch.num_proposals) {
                    final_tok = if (is_greedy)
                        argmax_ids[DFlash2Arch.num_proposals]
                    else
                        sampler.sample(
                            all_logits[DFlash2Arch.num_proposals * Arch.vocab_size .. (DFlash2Arch.num_proposals + 1) * Arch.vocab_size],
                            sampling,
                            recent_tokens.items,
                        );
                }

                stats.draft_steps += 1;
                stats.draft_proposed += DFlash2Arch.num_proposals;
                stats.draft_accepted += accepted;

                // Commit `accepted + 1` positions (zero KV rollback needed thanks to `ring_cap = 2080` slack!)
                const committed_rows: u32 = accepted + 1;
                seq_len += committed_rows;
                pending_dflash_rows = committed_rows;

                if (hit_stop) {
                    stats.stopped_by_eos = true;
                    break;
                }
                if (!keep_going) {
                    stats.stopped_by_eos = false;
                    break;
                }

                // Emit the bonus / corrected token `final_tok`
                if (isStopToken(final_tok)) {
                    stats.stopped_by_eos = true;
                    break;
                }
                try recent_tokens.append(self.allocator, final_tok);
                stats.completion_tokens += 1;
                next_token = final_tok;
                if (!try callbacks.emit(final_tok)) {
                    stats.stopped_by_eos = false;
                    break;
                }
                if (stats.completion_tokens >= eff_max) {
                    stats.stopped_by_eos = false;
                    break;
                }
            } else {
                // Plain BF16 single-token decode step (`M = 1`)
                const one = [1]u32{next_token};
                try self.ctx.begin(false);
                errdefer self.ctx.discard();
                self.encodeTargetForward(&one, seq_len, .decode_all_logits, false, null, null);
                _ = try self.ctx.commitWait();

                seq_len += 1;
                next_token = if (sampler_mod.Sampler.isGreedy(sampling))
                    self.argmax_out_buf.asSlice(u32)[0]
                else
                    sampler.sample(self.logits_f32_buf.asSlice(f32)[0..Arch.vocab_size], sampling, recent_tokens.items);

                if (isStopToken(next_token)) {
                    stats.stopped_by_eos = true;
                    break;
                }
                try recent_tokens.append(self.allocator, next_token);
                stats.completion_tokens += 1;
                if (!try callbacks.emit(next_token)) {
                    stats.stopped_by_eos = false;
                    break;
                }
            }
        }

        stats.decode_ms = elapsedMs(t_decode);
        return stats;
    }

    pub inline fn isStopToken(id: u32) bool {
        return id == Arch.eos_token_id or id == Arch.eot_token_id;
    }

    fn nowNs() i128 {
        var ts: c.timespec = undefined;
        _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
        return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
    }

    fn elapsedMs(start_ns: i128) f64 {
        return @as(f64, @floatFromInt(nowNs() - start_ns)) / 1_000_000.0;
    }
};
