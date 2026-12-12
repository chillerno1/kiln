//! Native Metal 4.0 5-Layer `Qwen3DSparkModel` Speculative Drafter for ACE-Music-V1-Flash.
//!
//! Architecture (verified 7/7 greedy match against official MLX DSpark):
//!   - Shares `embed_tokens` (BF16) and `lm_head` (Q8_0) directly with the Target Looped LM (0 duplicate bytes)
//!   - Reads 5 post-layer residual taps `[1, 6, 23, 26, 29]` (depth 2) -> `fc [2048, 10240]` -> unit-centered `hidden_norm`
//!   - Projects context features directly through 5 layers' `[k_proj (+ k_norm + RoPE-256), v_proj]` into draft KV cache
//!   - Drafts 8-slot bidirectional Qwen3 block `[anchor, mask * 7]`, scores `K` proposals (`K = 7` text, `K = 4` music),
//!     and chains `markov_w2 @ markov_w1[prev]` + exact windowed repetition-penalized Top-K/Top-P sampling on GPU
//!     inside the SAME `MTLCommandBuffer` as Target 32-visit verification (zero intermediate CPU-GPU roundtrips!).
const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("../metal.zig");
const st = @import("../safetensors.zig");
const abi = @import("kernel_abi");
const common = @import("common.zig");
const q8 = @import("q8.zig");

const Span = common.ArenaBuilder.Span;

pub const num_layers: usize = 5;
pub const d_model: u32 = 2048;
pub const ff_dim: u32 = 6144;
pub const n_heads: u32 = 8;
pub const n_kv_heads: u32 = 2;
pub const head_dim: u32 = 256;
pub const rotary_dim: u32 = 256;
pub const kv_dim: u32 = n_kv_heads * head_dim; // 512
pub const tap_concat_dim: u32 = abi.AM_ACE_NUM_TAPS * d_model; // 10240
pub const default_block_size: u32 = 8;

const DrafterLayerQ8 = struct {
    qkv_q8: q8.Q8Matrix, // [2048 + 512 + 512 = 3072, 2048]
    o_q8: q8.Q8Matrix, // [2048, 2048]
    gate_q8: q8.Q8Matrix, // [6144, 2048]
    up_q8: q8.Q8Matrix, // [6144, 2048]
    down_q8: q8.Q8Matrix, // [2048, 6144]
};

const DrafterLayerBf16 = struct {
    input_norm: Span, // [2048]
    post_norm: Span, // [2048]
    q_norm: Span, // [256]
    k_norm: Span, // [256]
};

const RopeParamsJson = struct {
    rope_theta: f32 = 10_000_000.0,
};

const TapsByDepthJson = struct {
    @"1": ?[]const u32 = null,
    @"2": ?[]const u32 = null,
    @"3": ?[]const u32 = null,
};

const DrafterConfigJson = struct {
    block_size: u32 = 8,
    mask_token_id: u32 = 248_077,
    markov_rank: u32 = 256,
    num_hidden_layers: u32 = 5,
    rms_norm_eps: f32 = 1e-6,
    vocab_size: u32 = 280_845,
    rope_parameters: RopeParamsJson = .{},
    target_layer_ids: ?[]const u32 = null,
    target_layer_ids_by_depth: ?TapsByDepthJson = null,
};

pub const SamplingParams = struct {
    head_first: u32,
    head_count: u32,
    is_music_stage: bool,
    stop_lo: u32,
    stop_hi: u32,
    music_first: u32,
    music_last: u32,
    limit: u32,
    hist_len: u32,
    window: u32,
    penalty: f32,
    temperature: f32,
    top_p: f32,
};

pub const Engine = struct {
    allocator: Allocator,
    block_size: u32,
    mask_token_id: u32,
    markov_rank: u32,
    vocab_size: u32,
    rms_eps: f32,
    rope_theta: f32,
    tap_visits: [abi.AM_ACE_NUM_TAPS]u32,

    max_ctx: u32,
    kv_stride: u32,
    max_append_rows: u32,
    pos: u32 = 0,

    // Packed Q8_0 linear + Markov W2 weights (~295 MiB; 2.90 GiB safetensors file is closed after packing!)
    q8_buf: metal.MetalBuf,
    fc_q8: q8.Q8Matrix,
    layers_q8: [num_layers]DrafterLayerQ8,
    markov_w2_q8: q8.Q8Matrix,

    // Unit-centered BF16 norms + Markov W1 table (~144 MiB)
    bf16_buf: metal.MetalBuf,
    hidden_norm: Span,
    final_norm: Span,
    layers_bf16: [num_layers]DrafterLayerBf16,
    markov_w1: Span,

    // KV cache (`[5][kv_stride, 512]` BF16) + scratch
    kv_buf: metal.MetalBuf,
    k_cache: [num_layers]Span,
    v_cache: [num_layers]Span,

    scratch_buf: metal.MetalBuf,
    ctx_f32: Span, // [max_append_rows, 2048] FP32
    ctx_h_bf16: Span, // [max_append_rows, 2048] BF16
    ctx_k_bf16: Span, // [max_append_rows, 512] BF16
    ctx_v_bf16: Span, // [max_append_rows, 512] BF16

    block_ids: Span, // [block_size] U32
    blk_x_f32: Span, // [block_size, 2048] FP32
    blk_norm_bf16: Span, // [block_size, 2048] BF16
    blk_q_proj: Span, // [block_size, 2048] BF16
    blk_k_proj: Span, // [block_size, 512] BF16
    blk_v_proj: Span, // [block_size, 512] BF16
    blk_q_rot: Span, // [block_size, 2048] BF16
    blk_attn_out: Span, // [block_size, 2048] BF16
    blk_ff_bf16: Span, // [block_size, 6144] BF16
    split_acc: Span, // [block_size, 8, AM_ACE_MAX_SPLITS, 256] FP32
    split_ml: Span, // [block_size, 8, AM_ACE_MAX_SPLITS, 2] FP32

    draft_logits: Span, // [block_size, vocab_size] FP32
    s1_vals: Span, // [1, AM_ACE_TOPK_GROUPS, AM_ACE_TOPK_MAX_K] FP32
    s1_ids: Span, // [1, AM_ACE_TOPK_GROUPS, AM_ACE_TOPK_MAX_K] U32
    u_rand: Span, // [block_size] FP32
    q_probs: Span, // [block_size, AM_ACE_TOPK_MAX_K] FP32
    q_ids: Span, // [block_size, AM_ACE_TOPK_MAX_K] U32
    q_kept: Span, // [block_size] U32
    nonfinite_flag: Span, // [1] U32

    pub fn tryLoad(
        allocator: Allocator,
        io: std.Io,
        ctx: metal.MetalCtx,
        model_root: []const u8,
        target_depth: u32,
        target_vocab_size: u32,
        max_ctx: u32,
        max_append_rows: u32,
    ) !?*Engine {
        const dr_dir = try std.fs.path.join(allocator, &.{ model_root, "drafter" });
        defer allocator.free(dr_dir);
        const cfg_path = try std.fs.path.join(allocator, &.{ dr_dir, "config.json" });
        defer allocator.free(cfg_path);
        const st_path = try std.fs.path.join(allocator, &.{ dr_dir, "model.safetensors" });
        defer allocator.free(st_path);

        if (std.Io.Dir.cwd().statFile(io, cfg_path, .{})) |s1| {
            if (s1.kind != .file or s1.size == 0) return null;
        } else |_| return null;
        if (std.Io.Dir.cwd().statFile(io, st_path, .{})) |s2| {
            if (s2.kind != .file or s2.size == 0) return null;
        } else |_| return null;

        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(128 << 10));
        defer allocator.free(cfg_bytes);
        const parsed = try std.json.parseFromSlice(DrafterConfigJson, allocator, cfg_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        const cfg = parsed.value;

        if (cfg.num_hidden_layers != num_layers) return null;
        if (cfg.vocab_size != target_vocab_size) return null;
        if (cfg.markov_rank != 256) return null;
        const block_size = @min(@max(cfg.block_size, 2), default_block_size);

        var tap_visits: [abi.AM_ACE_NUM_TAPS]u32 = .{ 1, 6, 23, 26, 29 };
        const tap_slice: ?[]const u32 = if (cfg.target_layer_ids_by_depth) |by_d| switch (target_depth) {
            1 => by_d.@"1",
            2 => by_d.@"2",
            3 => by_d.@"3",
            else => null,
        } else cfg.target_layer_ids;
        if (tap_slice) |ts| {
            if (ts.len != abi.AM_ACE_NUM_TAPS) return null;
            for (0..abi.AM_ACE_NUM_TAPS) |i| tap_visits[i] = ts[i];
        } else if (cfg.target_layer_ids) |ts| {
            if (ts.len != abi.AM_ACE_NUM_TAPS) return null;
            for (0..abi.AM_ACE_NUM_TAPS) |i| tap_visits[i] = ts[i];
        }

        var file = try st.File.open(allocator, st_path);
        defer file.deinit();

        const fc_t = try common.checkTensor(&file, "fc.weight", .BF16, &.{ d_model, tap_concat_dim });
        const hn_t = try common.checkTensor(&file, "hidden_norm.weight", .BF16, &.{d_model});
        const fn_t = try common.checkTensor(&file, "norm.weight", .BF16, &.{d_model});
        const mw1_t = try common.checkTensor(&file, "markov_head.markov_w1.weight", .BF16, &.{ cfg.vocab_size, cfg.markov_rank });
        const mw2_t = try common.checkTensor(&file, "markov_head.markov_w2.weight", .BF16, &.{ cfg.vocab_size, cfg.markov_rank });

        var qb: common.ArenaBuilder = .{};
        const fc_q8 = q8.Q8Matrix.reserve(&qb, d_model, tap_concat_dim);
        var layers_q8: [num_layers]DrafterLayerQ8 = undefined;
        for (0..num_layers) |l| {
            layers_q8[l] = .{
                .qkv_q8 = q8.Q8Matrix.reserve(&qb, d_model + 2 * kv_dim, d_model),
                .o_q8 = q8.Q8Matrix.reserve(&qb, d_model, d_model),
                .gate_q8 = q8.Q8Matrix.reserve(&qb, ff_dim, d_model),
                .up_q8 = q8.Q8Matrix.reserve(&qb, ff_dim, d_model),
                .down_q8 = q8.Q8Matrix.reserve(&qb, d_model, ff_dim),
            };
        }
        const markov_w2_q8 = q8.Q8Matrix.reserve(&qb, cfg.vocab_size, cfg.markov_rank);
        var q8_buf = try qb.allocUninitialized(ctx);
        errdefer q8_buf.deinit();

        var bb: common.ArenaBuilder = .{};
        const hidden_norm = bb.reserveTyped(u16, d_model);
        const final_norm = bb.reserveTyped(u16, d_model);
        var layers_bf16: [num_layers]DrafterLayerBf16 = undefined;
        for (0..num_layers) |l| {
            layers_bf16[l] = .{
                .input_norm = bb.reserveTyped(u16, d_model),
                .post_norm = bb.reserveTyped(u16, d_model),
                .q_norm = bb.reserveTyped(u16, head_dim),
                .k_norm = bb.reserveTyped(u16, head_dim),
            };
        }
        const markov_w1 = bb.reserveTyped(u16, @as(usize, cfg.vocab_size) * cfg.markov_rank);
        var bf16_buf = try bb.allocUninitialized(ctx);
        errdefer bf16_buf.deinit();

        q8.packTensor(&q8_buf, fc_q8, fc_t);
        q8.packTensor(&q8_buf, markov_w2_q8, mw2_t);
        common.copyTensor(&bf16_buf, hidden_norm, hn_t);
        common.copyTensor(&bf16_buf, final_norm, fn_t);
        common.copyTensor(&bf16_buf, markov_w1, mw1_t);

        var key_buf: [128]u8 = undefined;
        for (0..num_layers) |l| {
            const in_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.input_layernorm.weight", .{l}), .BF16, &.{d_model});
            const pn_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.post_attention_layernorm.weight", .{l}), .BF16, &.{d_model});
            const qn_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_norm.weight", .{l}), .BF16, &.{head_dim});
            const kn_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.k_norm.weight", .{l}), .BF16, &.{head_dim});
            const qp_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.q_proj.weight", .{l}), .BF16, &.{ d_model, d_model });
            const kp_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.k_proj.weight", .{l}), .BF16, &.{ kv_dim, d_model });
            const vp_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.v_proj.weight", .{l}), .BF16, &.{ kv_dim, d_model });
            const op_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.self_attn.o_proj.weight", .{l}), .BF16, &.{ d_model, d_model });
            const gp_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.gate_proj.weight", .{l}), .BF16, &.{ ff_dim, d_model });
            const up_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.up_proj.weight", .{l}), .BF16, &.{ ff_dim, d_model });
            const dp_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "layers.{d}.mlp.down_proj.weight", .{l}), .BF16, &.{ d_model, ff_dim });

            common.copyTensor(&bf16_buf, layers_bf16[l].input_norm, in_t);
            common.copyTensor(&bf16_buf, layers_bf16[l].post_norm, pn_t);
            common.copyTensor(&bf16_buf, layers_bf16[l].q_norm, qn_t);
            common.copyTensor(&bf16_buf, layers_bf16[l].k_norm, kn_t);

            q8.packConcatTensors(3, &q8_buf, layers_q8[l].qkv_q8, .{ qp_t, kp_t, vp_t }, .{ d_model, kv_dim, kv_dim });
            q8.packTensor(&q8_buf, layers_q8[l].o_q8, op_t);
            q8.packTensor(&q8_buf, layers_q8[l].gate_q8, gp_t);
            q8.packTensor(&q8_buf, layers_q8[l].up_q8, up_t);
            q8.packTensor(&q8_buf, layers_q8[l].down_q8, dp_t);
        }

        const kv_stride = max_ctx + block_size;
        var kb: common.ArenaBuilder = .{};
        var k_cache: [num_layers]Span = undefined;
        var v_cache: [num_layers]Span = undefined;
        for (0..num_layers) |l| {
            k_cache[l] = kb.reserveTyped(u16, @as(usize, kv_stride) * kv_dim);
            v_cache[l] = kb.reserveTyped(u16, @as(usize, kv_stride) * kv_dim);
        }
        var kv_buf = try kb.allocUninitialized(ctx);
        errdefer kv_buf.deinit();

        var sb: common.ArenaBuilder = .{};
        const ar: usize = max_append_rows;
        const bs: usize = block_size;
        const ctx_f32 = sb.reserveTyped(f32, ar * d_model);
        const ctx_h_bf16 = sb.reserveTyped(u16, ar * d_model);
        const ctx_k_bf16 = sb.reserveTyped(u16, ar * kv_dim);
        const ctx_v_bf16 = sb.reserveTyped(u16, ar * kv_dim);

        const block_ids = sb.reserveTyped(u32, bs);
        const blk_x_f32 = sb.reserveTyped(f32, bs * d_model);
        const blk_norm_bf16 = sb.reserveTyped(u16, bs * d_model);
        const blk_q_proj = sb.reserveTyped(u16, bs * d_model);
        const blk_k_proj = sb.reserveTyped(u16, bs * kv_dim);
        const blk_v_proj = sb.reserveTyped(u16, bs * kv_dim);
        const blk_q_rot = sb.reserveTyped(u16, bs * d_model);
        const blk_attn_out = sb.reserveTyped(u16, bs * d_model);
        const blk_ff_bf16 = sb.reserveTyped(u16, bs * ff_dim);
        const split_acc = sb.reserveTyped(f32, bs * n_heads * abi.AM_ACE_MAX_SPLITS * head_dim);
        const split_ml = sb.reserveTyped(f32, bs * n_heads * abi.AM_ACE_MAX_SPLITS * 2);

        const draft_logits = sb.reserveTyped(f32, bs * cfg.vocab_size);
        const s1_vals = sb.reserveTyped(f32, abi.AM_ACE_TOPK_GROUPS * abi.AM_ACE_TOPK_MAX_K);
        const s1_ids = sb.reserveTyped(u32, abi.AM_ACE_TOPK_GROUPS * abi.AM_ACE_TOPK_MAX_K);
        const u_rand = sb.reserveTyped(f32, bs);
        const q_probs = sb.reserveTyped(f32, bs * abi.AM_ACE_TOPK_MAX_K);
        const q_ids = sb.reserveTyped(u32, bs * abi.AM_ACE_TOPK_MAX_K);
        const q_kept = sb.reserveTyped(u32, bs);
        const nonfinite_flag = sb.reserveTyped(u32, 1);

        var scratch_buf = try sb.alloc(ctx);
        errdefer scratch_buf.deinit();

        const self = try allocator.create(Engine);
        self.* = .{
            .allocator = allocator,
            .block_size = block_size,
            .mask_token_id = cfg.mask_token_id,
            .markov_rank = cfg.markov_rank,
            .vocab_size = cfg.vocab_size,
            .rms_eps = cfg.rms_norm_eps,
            .rope_theta = cfg.rope_parameters.rope_theta,
            .tap_visits = tap_visits,
            .max_ctx = max_ctx,
            .kv_stride = kv_stride,
            .max_append_rows = max_append_rows,
            .q8_buf = q8_buf,
            .fc_q8 = fc_q8,
            .layers_q8 = layers_q8,
            .markov_w2_q8 = markov_w2_q8,
            .bf16_buf = bf16_buf,
            .hidden_norm = hidden_norm,
            .final_norm = final_norm,
            .layers_bf16 = layers_bf16,
            .markov_w1 = markov_w1,
            .kv_buf = kv_buf,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .scratch_buf = scratch_buf,
            .ctx_f32 = ctx_f32,
            .ctx_h_bf16 = ctx_h_bf16,
            .ctx_k_bf16 = ctx_k_bf16,
            .ctx_v_bf16 = ctx_v_bf16,
            .block_ids = block_ids,
            .blk_x_f32 = blk_x_f32,
            .blk_norm_bf16 = blk_norm_bf16,
            .blk_q_proj = blk_q_proj,
            .blk_k_proj = blk_k_proj,
            .blk_v_proj = blk_v_proj,
            .blk_q_rot = blk_q_rot,
            .blk_attn_out = blk_attn_out,
            .blk_ff_bf16 = blk_ff_bf16,
            .split_acc = split_acc,
            .split_ml = split_ml,
            .draft_logits = draft_logits,
            .s1_vals = s1_vals,
            .s1_ids = s1_ids,
            .u_rand = u_rand,
            .q_probs = q_probs,
            .q_ids = q_ids,
            .q_kept = q_kept,
            .nonfinite_flag = nonfinite_flag,
        };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const alloc = self.allocator;
        self.scratch_buf.deinit();
        self.kv_buf.deinit();
        self.bf16_buf.deinit();
        self.q8_buf.deinit();
        alloc.destroy(self);
    }

    pub fn reset(self: *Engine) void {
        self.pos = 0;
    }

    pub fn residentBytes(self: *const Engine) u64 {
        return self.q8_buf.len() + self.bf16_buf.len() + self.kv_buf.len() + self.scratch_buf.len();
    }

    fn dispatchUnitRmsNorm(
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        x_f32: metal.BufferSlice,
        w_bf16: metal.BufferSlice,
        y_bf16: metal.BufferSlice,
        n_tokens: u32,
        eps: f32,
    ) void {
        x_f32.setOn(ctx, 0);
        w_bf16.setOn(ctx, 1);
        y_bf16.setOn(ctx, 2);
        const np: abi.AMAceNormParams = .{
            .n_tokens = n_tokens,
            .d_model = d_model,
            .eps = eps,
            .unit_offset = 0, // Qwen3 unit-centered norm (`w`, NOT `1 + w`)!
        };
        ctx.setBytes(std.mem.asBytes(&np), 3);
        ctx.dispatchThreadgroups(kernels.rmsnorm_bf16, .{ n_tokens, 1, 1 }, .{ 256, 1, 1 });
    }

    /// Appends `rows` committed target tap vectors `[rows, 10240]` BF16 into all 5 draft layers' KV caches.
    pub fn encodeAppendTaps(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        taps_bf16: metal.BufferSlice,
        rows: u32,
        f16_temp: ?metal.BufferSlice,
    ) !void {
        if (rows == 0) return;
        if (rows > self.max_append_rows) return error.SequenceExceedsScratch;
        if (self.pos + rows > self.max_ctx) return error.ContextOverflow;

        const fc_s = self.fc_q8.slices(&self.q8_buf);
        kernels.linearQ8(
            ctx,
            rows,
            d_model,
            tap_concat_dim,
            taps_bf16,
            fc_s.quants,
            fc_s.scales,
            self.ctx_f32.slice(&self.scratch_buf),
            true,
            false,
            f16_temp,
        );
        dispatchUnitRmsNorm(
            ctx,
            kernels,
            self.ctx_f32.slice(&self.scratch_buf),
            self.hidden_norm.slice(&self.bf16_buf),
            self.ctx_h_bf16.slice(&self.scratch_buf),
            rows,
            self.rms_eps,
        );

        const pp: abi.AMAceAttnPrepParams = .{
            .n_tokens = rows,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .rotary_dim = rotary_dim,
            .pos_offset = self.pos,
            .kv_stride = self.kv_stride,
            .eps = self.rms_eps,
            .rope_theta = self.rope_theta,
        };

        for (0..num_layers) |l| {
            // Project `ctx_h_bf16` DIRECTLY (no `input_layernorm`!) through `[k_proj; v_proj]`.
            const kv_s = self.layers_q8[l].qkv_q8.rowSlices(&self.q8_buf, d_model, 2 * kv_dim);
            kernels.splitQ8Bf16(
                ctx,
                rows,
                2 * kv_dim,
                kv_dim,
                kv_dim,
                d_model,
                self.ctx_h_bf16.slice(&self.scratch_buf),
                kv_s.quants,
                kv_s.scales,
                self.ctx_k_bf16.slice(&self.scratch_buf),
                self.ctx_v_bf16.slice(&self.scratch_buf),
                self.ctx_v_bf16.slice(&self.scratch_buf),
            );

            self.ctx_k_bf16.slice(&self.scratch_buf).setOn(ctx, 0);
            self.ctx_v_bf16.slice(&self.scratch_buf).setOn(ctx, 1);
            self.layers_bf16[l].k_norm.slice(&self.bf16_buf).setOn(ctx, 2);
            self.k_cache[l].slice(&self.kv_buf).setOn(ctx, 3);
            self.v_cache[l].slice(&self.kv_buf).setOn(ctx, 4);
            ctx.setBytes(std.mem.asBytes(&pp), 5);
            ctx.dispatchThreadgroups(kernels.drafter_ctx_kv_bf16, .{ n_kv_heads, rows, 1 }, .{ 32, 1, 1 });
        }

        self.pos += rows;
    }

    /// Runs the 8-slot bidirectional Qwen3 block `[anchor, mask * 7]`, projects `draft_k` (`1..7`)
    /// output rows onto the stage-restricted Q8 `lm_head`, chains `draft_k` Q8 Markov steps +
    /// penalized GPU Top-K/Top-P draws, and writes `[anchor, draft_0, ..., draft_{K-1}]` directly
    /// into `target_ids_buf` (`target_scratch.ids`) so Target verification executes immediately
    /// in the SAME `MTLCommandBuffer`!
    pub fn encodeDraftAndSample(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        anchor: u32,
        draft_k: u32,
        u_draws: []const f32,
        target_embed_bf16: metal.BufferSlice,
        target_lm_head_q8: q8.Q8Matrix,
        target_lm_q8_buf: *metal.MetalBuf,
        target_ids_buf: metal.BufferSlice,
        hist_ids_buf: metal.BufferSlice,
        sp: SamplingParams,
    ) !void {
        const B = self.block_size;
        std.debug.assert(draft_k >= 1 and draft_k <= B);
        std.debug.assert(u_draws.len >= draft_k);
        if (self.pos + B > self.kv_stride) return error.ContextOverflow;

        // Upload `[anchor, mask, ..., mask]` and `u_draws` to shared buffers before GPU execution.
        const blk_ids = std.mem.bytesAsSlice(u32, self.scratch_buf.bytes()[self.block_ids.offset..][0 .. B * @sizeOf(u32)]);
        blk_ids[0] = anchor;
        for (1..B) |i| blk_ids[i] = self.mask_token_id;

        const u_dst = std.mem.bytesAsSlice(f32, self.scratch_buf.bytes()[self.u_rand.offset..][0 .. draft_k * @sizeOf(f32)]);
        @memcpy(u_dst, u_draws[0..draft_k]);

        const nf = std.mem.bytesAsSlice(u32, self.scratch_buf.bytes()[self.nonfinite_flag.offset..][0..@sizeOf(u32)]);
        nf[0] = 0;

        // 1. Embed block `[B, 2048]` -> `blk_x_f32` (NO `hidden_norm` on block embeddings!)
        self.block_ids.slice(&self.scratch_buf).setOn(ctx, 0);
        target_embed_bf16.setOn(ctx, 1);
        self.blk_x_f32.slice(&self.scratch_buf).setOn(ctx, 2);
        const ep: abi.AMAceEmbedParams = .{
            .n_tokens = B,
            .d_model = d_model,
            .vocab_size = self.vocab_size,
            .pad0 = 0,
        };
        ctx.setBytes(std.mem.asBytes(&ep), 3);
        ctx.dispatchThreadgroups(kernels.embed_bf16_f32, .{ B, 1, 1 }, .{ 256, 1, 1 });

        const pp: abi.AMAceAttnPrepParams = .{
            .n_tokens = B,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .rotary_dim = rotary_dim,
            .pos_offset = self.pos,
            .kv_stride = self.kv_stride,
            .eps = self.rms_eps,
            .rope_theta = self.rope_theta,
        };
        const kv_len = self.pos + B;

        // 2. 5 Bidirectional Qwen3 Attention + SwiGLU MLP Layers (`B = 8` rows)
        for (0..num_layers) |l| {
            const ql = self.layers_q8[l];
            const bl = self.layers_bf16[l];

            dispatchUnitRmsNorm(ctx, kernels, self.blk_x_f32.slice(&self.scratch_buf), bl.input_norm.slice(&self.bf16_buf), self.blk_norm_bf16.slice(&self.scratch_buf), B, self.rms_eps);

            const qkv_s = ql.qkv_q8.slices(&self.q8_buf);
            kernels.splitQ8Bf16(
                ctx,
                B,
                d_model + 2 * kv_dim,
                d_model,
                kv_dim,
                d_model,
                self.blk_norm_bf16.slice(&self.scratch_buf),
                qkv_s.quants,
                qkv_s.scales,
                self.blk_q_proj.slice(&self.scratch_buf),
                self.blk_k_proj.slice(&self.scratch_buf),
                self.blk_v_proj.slice(&self.scratch_buf),
            );

            self.blk_q_proj.slice(&self.scratch_buf).setOn(ctx, 0);
            self.blk_k_proj.slice(&self.scratch_buf).setOn(ctx, 1);
            self.blk_v_proj.slice(&self.scratch_buf).setOn(ctx, 2);
            bl.q_norm.slice(&self.bf16_buf).setOn(ctx, 3);
            bl.k_norm.slice(&self.bf16_buf).setOn(ctx, 4);
            self.blk_q_rot.slice(&self.scratch_buf).setOn(ctx, 5);
            self.k_cache[l].slice(&self.kv_buf).setOn(ctx, 6);
            self.v_cache[l].slice(&self.kv_buf).setOn(ctx, 7);
            ctx.setBytes(std.mem.asBytes(&pp), 8);
            ctx.dispatchThreadgroups(kernels.drafter_qknorm_rope_bf16, .{ n_heads + n_kv_heads, B, 1 }, .{ 32, 1, 1 });

            kernels.sdpaGqa(
                ctx,
                self.blk_q_rot.slice(&self.scratch_buf),
                self.k_cache[l].slice(&self.kv_buf),
                self.v_cache[l].slice(&self.kv_buf),
                self.blk_q_rot.slice(&self.scratch_buf), // unused when `has_gate = false`
                self.blk_attn_out.slice(&self.scratch_buf),
                self.split_acc.slice(&self.scratch_buf),
                self.split_ml.slice(&self.scratch_buf),
                B,
                kv_len,
                self.pos,
                n_heads,
                n_kv_heads,
                head_dim,
                false, // bidirectional!
                false, // ungated!
            );

            const o_s = ql.o_q8.slices(&self.q8_buf);
            kernels.linearQ8(
                ctx,
                B,
                d_model,
                d_model,
                self.blk_attn_out.slice(&self.scratch_buf),
                o_s.quants,
                o_s.scales,
                self.blk_x_f32.slice(&self.scratch_buf),
                true,
                true,
                null,
            );

            dispatchUnitRmsNorm(ctx, kernels, self.blk_x_f32.slice(&self.scratch_buf), bl.post_norm.slice(&self.bf16_buf), self.blk_norm_bf16.slice(&self.scratch_buf), B, self.rms_eps);

            const gs = ql.gate_q8.slices(&self.q8_buf);
            const us = ql.up_q8.slices(&self.q8_buf);
            kernels.gateUpSwigluQ8(
                ctx,
                B,
                ff_dim,
                d_model,
                self.blk_norm_bf16.slice(&self.scratch_buf),
                gs.quants,
                gs.scales,
                us.quants,
                us.scales,
                self.blk_ff_bf16.slice(&self.scratch_buf),
            );

            const ds = ql.down_q8.slices(&self.q8_buf);
            kernels.linearQ8(
                ctx,
                B,
                d_model,
                ff_dim,
                self.blk_ff_bf16.slice(&self.scratch_buf),
                ds.quants,
                ds.scales,
                self.blk_x_f32.slice(&self.scratch_buf),
                true,
                true,
                null,
            );
        }

        // 3. Final unit-centered RMSNorm on first `draft_k` rows -> `blk_norm_bf16 [draft_k, 2048]`
        dispatchUnitRmsNorm(
            ctx,
            kernels,
            self.blk_x_f32.slice(&self.scratch_buf),
            self.final_norm.slice(&self.bf16_buf),
            self.blk_norm_bf16.slice(&self.scratch_buf),
            draft_k,
            self.rms_eps,
        );

        // 4. Stage-restricted Q8 `lm_head` projection `[draft_k, head_count]` -> `draft_logits`
        const head_s = target_lm_head_q8.rowSlices(target_lm_q8_buf, sp.head_first, sp.head_count);
        kernels.linearQ8(
            ctx,
            draft_k,
            sp.head_count,
            d_model,
            self.blk_norm_bf16.slice(&self.scratch_buf),
            head_s.quants,
            head_s.scales,
            self.draft_logits.slice(&self.scratch_buf),
            true,
            false,
            null,
        );

        // 5. Chained Markov bias + 2-Stage Penalized Top-K/Top-P Sampling (`s = 0 .. draft_k - 1`)
        const mw2_s = self.markov_w2_q8.slices(&self.q8_buf);
        const inv_temp: f32 = if (sp.temperature > 0.0) (1.0 / sp.temperature) else 0.0;

        for (0..draft_k) |s_usize| {
            const s: u32 = @intCast(s_usize);
            const row_logits_slice: metal.BufferSlice = .{
                .buf = &self.scratch_buf,
                .offset = self.draft_logits.offset + @as(usize, s) * sp.head_count * @sizeOf(f32),
                .byte_len = @as(usize, sp.head_count) * @sizeOf(f32),
            };

            target_ids_buf.setOn(ctx, 0);
            self.markov_w1.slice(&self.bf16_buf).setOn(ctx, 1);
            mw2_s.quants.setOn(ctx, 2);
            mw2_s.scales.setOn(ctx, 3);
            row_logits_slice.setOn(ctx, 4);
            const mp: abi.AMAceMarkovParams = .{
                .slot_idx = s,
                .vocab_offset = sp.head_first,
                .vocab_count = sp.head_count,
                .rank = self.markov_rank,
            };
            ctx.setBytes(std.mem.asBytes(&mp), 5);
            ctx.dispatchThreadgroups(kernels.dspark_markov_q8_add, .{ (sp.head_count + 3) / 4, 1, 1 }, .{ 128, 1, 1 });

            const tp: abi.AMAceTopkParams = .{
                .n_rows = 1,
                .row_offset = s,
                .vocab_stride = sp.head_count,
                .vocab_first = sp.head_first,
                .vocab_count = sp.head_count,
                .is_music_stage = @intFromBool(sp.is_music_stage),
                .stop_lo = sp.stop_lo,
                .stop_hi = sp.stop_hi,
                .music_first = sp.music_first,
                .music_last = sp.music_last,
                .limit = sp.limit,
                .hist_len = sp.hist_len,
                .window = sp.window,
                .do_sample = 1,
                .penalty = sp.penalty,
                .inv_temp = inv_temp,
                .top_p = sp.top_p,
                .pad0 = 0,
            };

            self.draft_logits.slice(&self.scratch_buf).setOn(ctx, 0);
            hist_ids_buf.setOn(ctx, 1);
            target_ids_buf.setOn(ctx, 2);
            self.s1_vals.slice(&self.scratch_buf).setOn(ctx, 3);
            self.s1_ids.slice(&self.scratch_buf).setOn(ctx, 4);
            self.nonfinite_flag.slice(&self.scratch_buf).setOn(ctx, 5);
            ctx.setBytes(std.mem.asBytes(&tp), 6);
            ctx.dispatchThreadgroups(kernels.topk_stage1, .{ abi.AM_ACE_TOPK_GROUPS, 1, 1 }, .{ 256, 1, 1 });

            self.s1_vals.slice(&self.scratch_buf).setOn(ctx, 0);
            self.s1_ids.slice(&self.scratch_buf).setOn(ctx, 1);
            self.u_rand.slice(&self.scratch_buf).setOn(ctx, 2);
            self.q_probs.slice(&self.scratch_buf).setOn(ctx, 3);
            self.q_ids.slice(&self.scratch_buf).setOn(ctx, 4);
            self.q_kept.slice(&self.scratch_buf).setOn(ctx, 5);
            target_ids_buf.setOn(ctx, 6);
            ctx.setBytes(std.mem.asBytes(&tp), 7);
            ctx.dispatchThreadgroups(kernels.topk_stage2, .{ 1, 1, 1 }, .{ 256, 1, 1 });
        }
    }

    pub fn draftProbOf(self: *const Engine, slot: usize, token_id: u32) f64 {
        const kept_all = std.mem.bytesAsSlice(u32, self.scratch_buf.bytes()[self.q_kept.offset..][0 .. self.block_size * @sizeOf(u32)]);
        const kept: usize = kept_all[slot];
        const base = slot * abi.AM_ACE_TOPK_MAX_K;
        const ids_all = std.mem.bytesAsSlice(u32, self.scratch_buf.bytes()[self.q_ids.offset..][0 .. @as(usize, self.block_size) * abi.AM_ACE_TOPK_MAX_K * @sizeOf(u32)]);
        const probs_all = std.mem.bytesAsSlice(f32, self.scratch_buf.bytes()[self.q_probs.offset..][0 .. @as(usize, self.block_size) * abi.AM_ACE_TOPK_MAX_K * @sizeOf(f32)]);
        for (0..kept) |i| {
            if (ids_all[base + i] == token_id) {
                return @as(f64, probs_all[base + i]);
            }
        }
        return 0.0;
    }

    pub fn hasNonFiniteLogit(self: *const Engine) bool {
        const nf = std.mem.bytesAsSlice(u32, self.scratch_buf.bytes()[self.nonfinite_flag.offset..][0..@sizeOf(u32)]);
        return nf[0] != 0;
    }
};
