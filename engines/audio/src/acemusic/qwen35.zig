//! Unified Metal 4.0 (NAX) Qwen3.5 Hybrid GDN + Full-Attention Tower Engine.
//! Powers all four transformer towers of ACE-Music-V1-Flash:
//!   1. Looped Language Model (`lm/`, 24 physical layers -> 32 logical visits `[8, 8, 8]` + `orthoinj`)
//!   2. DiT Prompt Encoder (`dit/`, 24 layers, `d_model = 1024`, causal)
//!   3. DiT Lyrics Encoder (`dit/`, 24 layers, `d_model = 1024`, causal)
//!   4. DiT Backbone (`dit/`, 24 layers, `d_model = 2048`, bidirectional + odd-reverse GDN + 6-layer Refiner)
const std = @import("std");
const metal = @import("../metal.zig");
const gemm = @import("../gemm.zig");
const st = @import("../safetensors.zig");
const abi = @import("kernel_abi");
const common = @import("common.zig");
const q8 = @import("q8.zig");

const Span = common.ArenaBuilder.Span;

pub const TowerConfig = struct {
    d_model: u32,
    ff_dim: u32,
    num_layers: u32 = 24,
    n_heads: u32 = 8,
    n_kv_heads: u32 = 2,
    head_dim: u32 = 256,
    rotary_dim: u32 = 64,
    n_k: u32 = 16,
    n_v: u32 = 16,
    dk: u32 = 128,
    dv: u32 = 128,
    vocab_size: u32 = 0,
    rms_eps: f32 = 1e-6,
    rope_theta: f32 = 10_000_000.0,
    bidirectional: bool = false,
    has_refiner: bool = false,

    pub const lm_2b: TowerConfig = .{
        .d_model = 2048,
        .ff_dim = 6144,
        .vocab_size = 280_845,
        .bidirectional = false,
        .has_refiner = false,
    };

    pub const text_0_8b: TowerConfig = .{
        .d_model = 1024,
        .ff_dim = 3584,
        .vocab_size = 248_320,
        .bidirectional = false,
        .has_refiner = false,
    };

    pub const dit_2b: TowerConfig = .{
        .d_model = 2048,
        .ff_dim = 6144,
        .vocab_size = 0,
        .bidirectional = true,
        .has_refiner = true,
    };

    pub fn isFullAttn(_: TowerConfig, physical_layer: usize) bool {
        return (physical_layer % 4) == 3;
    }

    pub fn attnDim(self: TowerConfig) u32 {
        return self.n_heads * self.head_dim; // 2048
    }

    pub fn qProjDim(self: TowerConfig) u32 {
        return self.n_heads * 2 * self.head_dim; // 4096
    }

    pub fn kvDim(self: TowerConfig) u32 {
        return self.n_kv_heads * self.head_dim; // 512
    }

    pub fn gdnKeyDim(self: TowerConfig) u32 {
        return self.n_k * self.dk; // 2048
    }

    pub fn gdnValDim(self: TowerConfig) u32 {
        return self.n_v * self.dv; // 2048
    }

    pub fn gdnQkvDim(self: TowerConfig) u32 {
        return 2 * self.gdnKeyDim() + self.gdnValDim(); // 6144
    }
};

pub const GdnWeights = struct {
    in_proj_qkv: Span,
    in_proj_z: Span,
    in_proj_a: Span,
    in_proj_b: Span,
    conv1d: Span,
    A_log: Span,
    dt_bias: Span,
    norm: Span,
    out_proj: Span,
};

pub const FullAttnWeights = struct {
    q_proj: Span,
    k_proj: Span,
    v_proj: Span,
    o_proj: Span,
    q_norm: Span,
    k_norm: Span,
};

pub const RefinerWeights = struct {
    key: Span, // [16, 2048] BF16
    value: Span, // [16, 2048] BF16
    scale: Span, // scalar F32
};

pub const LayerWeights = struct {
    is_full_attn: bool,
    input_norm: Span,
    post_norm: Span,
    gate_proj: Span,
    up_proj: Span,
    down_proj: Span,
    mixer: union {
        gdn: GdnWeights,
        attn: FullAttnWeights,
    },
    refiner: ?RefinerWeights = null,
};

pub const LoopWeights = struct {
    pub const context_rows: u32 = 24_576;
    pub const loop_start: usize = 8;
    pub const loop_len: usize = 8;

    projection: Span, // [2048, 2048] BF16
    scale: Span, // [2048] BF16
    decay: Span, // [2048] BF16
    initial_state: Span, // [24576, 2048] BF16
    depth: u32 = 2,
    ortho_eps: f32 = 1e-6,
};

pub const TowerPlan = struct {
    cfg: TowerConfig,
    embed_tokens: ?Span = null,
    final_norm: Span,
    layers: [24]LayerWeights,
    loop: ?LoopWeights = null,

    pub fn fromFile(
        file: *const st.File,
        cfg: TowerConfig,
        layer_prefix: []const u8,
        final_norm_name: []const u8,
        embed_name: ?[]const u8,
    ) !TowerPlan {
        var plan: TowerPlan = undefined;
        plan.cfg = cfg;
        plan.loop = null;

        if (embed_name) |ename| {
            const t = try common.checkTensor(file, ename, .BF16, &.{ cfg.vocab_size, cfg.d_model });
            plan.embed_tokens = common.weightSpan(file, t);
        } else {
            plan.embed_tokens = null;
        }

        const fn_t = try common.checkTensor(file, final_norm_name, .BF16, &.{cfg.d_model});
        plan.final_norm = common.weightSpan(file, fn_t);

        var key_buf: [192]u8 = undefined;
        for (0..cfg.num_layers) |i| {
            const is_full = cfg.isFullAttn(i);
            var lw: LayerWeights = undefined;
            lw.is_full_attn = is_full;
            lw.refiner = null;

            const in_t = try common.checkTensor(
                file,
                try std.fmt.bufPrint(&key_buf, "{s}{d}.input_layernorm.weight", .{ layer_prefix, i }),
                .BF16,
                &.{cfg.d_model},
            );
            lw.input_norm = common.weightSpan(file, in_t);

            const pn_t = try common.checkTensor(
                file,
                try std.fmt.bufPrint(&key_buf, "{s}{d}.post_attention_layernorm.weight", .{ layer_prefix, i }),
                .BF16,
                &.{cfg.d_model},
            );
            lw.post_norm = common.weightSpan(file, pn_t);

            const gp_t = try common.checkTensor(
                file,
                try std.fmt.bufPrint(&key_buf, "{s}{d}.mlp.gate_proj.weight", .{ layer_prefix, i }),
                .BF16,
                &.{ cfg.ff_dim, cfg.d_model },
            );
            lw.gate_proj = common.weightSpan(file, gp_t);

            const up_t = try common.checkTensor(
                file,
                try std.fmt.bufPrint(&key_buf, "{s}{d}.mlp.up_proj.weight", .{ layer_prefix, i }),
                .BF16,
                &.{ cfg.ff_dim, cfg.d_model },
            );
            lw.up_proj = common.weightSpan(file, up_t);

            const dp_t = try common.checkTensor(
                file,
                try std.fmt.bufPrint(&key_buf, "{s}{d}.mlp.down_proj.weight", .{ layer_prefix, i }),
                .BF16,
                &.{ cfg.d_model, cfg.ff_dim },
            );
            lw.down_proj = common.weightSpan(file, dp_t);

            if (is_full) {
                const q_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.self_attn.q_proj.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.qProjDim(), cfg.d_model },
                );
                const k_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.self_attn.k_proj.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.kvDim(), cfg.d_model },
                );
                const v_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.self_attn.v_proj.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.kvDim(), cfg.d_model },
                );
                const o_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.self_attn.o_proj.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.d_model, cfg.attnDim() },
                );
                const qn_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.self_attn.q_norm.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{cfg.head_dim},
                );
                const kn_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.self_attn.k_norm.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{cfg.head_dim},
                );
                lw.mixer = .{ .attn = .{
                    .q_proj = common.weightSpan(file, q_t),
                    .k_proj = common.weightSpan(file, k_t),
                    .v_proj = common.weightSpan(file, v_t),
                    .o_proj = common.weightSpan(file, o_t),
                    .q_norm = common.weightSpan(file, qn_t),
                    .k_norm = common.weightSpan(file, kn_t),
                } };
            } else {
                const qkv_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.in_proj_qkv.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.gdnQkvDim(), cfg.d_model },
                );
                const z_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.in_proj_z.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.gdnValDim(), cfg.d_model },
                );
                const a_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.in_proj_a.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.n_v, cfg.d_model },
                );
                const b_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.in_proj_b.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.n_v, cfg.d_model },
                );
                const c_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.conv1d.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.gdnQkvDim(), 1, 4 },
                );
                const al_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.A_log", .{ layer_prefix, i }),
                    .BF16,
                    &.{cfg.n_v},
                );
                const dt_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.dt_bias", .{ layer_prefix, i }),
                    .BF16,
                    &.{cfg.n_v},
                );
                const nm_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.norm.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{cfg.dv},
                );
                const op_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.linear_attn.out_proj.weight", .{ layer_prefix, i }),
                    .BF16,
                    &.{ cfg.d_model, cfg.gdnValDim() },
                );
                lw.mixer = .{ .gdn = .{
                    .in_proj_qkv = common.weightSpan(file, qkv_t),
                    .in_proj_z = common.weightSpan(file, z_t),
                    .in_proj_a = common.weightSpan(file, a_t),
                    .in_proj_b = common.weightSpan(file, b_t),
                    .conv1d = common.weightSpan(file, c_t),
                    .A_log = common.weightSpan(file, al_t),
                    .dt_bias = common.weightSpan(file, dt_t),
                    .norm = common.weightSpan(file, nm_t),
                    .out_proj = common.weightSpan(file, op_t),
                } };
            }

            if (cfg.has_refiner and i >= 18 and i < 24) {
                const rk_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.refiner_key", .{ layer_prefix, i }),
                    .BF16,
                    &.{ 16, 2048 },
                );
                const rv_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.refiner_value", .{ layer_prefix, i }),
                    .BF16,
                    &.{ 16, 2048 },
                );
                const rs_t = try common.checkTensor(
                    file,
                    try std.fmt.bufPrint(&key_buf, "{s}{d}.refiner_scale", .{ layer_prefix, i }),
                    .F32,
                    &.{},
                );
                lw.refiner = .{
                    .key = common.weightSpan(file, rk_t),
                    .value = common.weightSpan(file, rv_t),
                    .scale = common.weightSpan(file, rs_t),
                };
            }

            plan.layers[i] = lw;
        }

        return plan;
    }

    pub fn reserveLoop(self: *TowerPlan, builder: *common.ArenaBuilder, depth: u32, ortho_eps: f32) void {
        const d = self.cfg.d_model;
        self.loop = .{
            .projection = builder.reserveTyped(u16, @as(usize, d) * d),
            .scale = builder.reserveTyped(u16, d),
            .decay = builder.reserveTyped(u16, d),
            .initial_state = builder.reserveTyped(u16, @as(usize, LoopWeights.context_rows) * d),
            .depth = depth,
            .ortho_eps = ortho_eps,
        };
    }

    pub fn copyLoopWeights(
        self: *const TowerPlan,
        dst: *metal.MetalBuf,
        loop_file: *const st.File,
        initial_file: ?*const st.File,
    ) !void {
        const lw = self.loop orelse return;
        const d = self.cfg.d_model;
        const proj_t = try common.checkTensor(loop_file, "projection.weight", .BF16, &.{ d, d });
        const dt_t = try common.checkTensor(loop_file, "dt_bias", .BF16, &.{d});
        const la_t = try common.checkTensor(loop_file, "log_a", .BF16, &.{d});

        common.copyTensor(dst, lw.projection, proj_t);

        const scale_dst = std.mem.bytesAsSlice(u16, dst.bytes()[lw.scale.offset..][0..lw.scale.byte_len]);
        const decay_dst = std.mem.bytesAsSlice(u16, dst.bytes()[lw.decay.offset..][0..lw.decay.byte_len]);
        for (0..d) |i| {
            const dt = dt_t.value(i);
            const la = la_t.value(i);
            const step: f32 = if (dt > 20.0) dt else @log(1.0 + @exp(dt));
            scale_dst[i] = gemm.bf16Bits(step);
            decay_dst[i] = gemm.bf16Bits(@exp(-step * @exp(la)));
        }

        const init_dst = std.mem.bytesAsSlice(u16, dst.bytes()[lw.initial_state.offset..][0..lw.initial_state.byte_len]);
        if (initial_file) |ifile| {
            const it = try common.checkTensor(ifile, "initial_state", .BF16, &.{ LoopWeights.context_rows, d });
            common.copyTensor(dst, lw.initial_state, it);
        } else {
            const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
            common.mlxSeededNormalScaledBf16(init_dst, 42, inv_sqrt_d);
        }
    }
};

pub const Q8LayerWeights = struct {
    is_full_attn: bool,
    gate_q8: q8.Q8Matrix,
    up_q8: q8.Q8Matrix,
    down_q8: q8.Q8Matrix,
    mixer: union {
        attn: struct {
            qkv_q8: q8.Q8Matrix, // [qProjDim + 2 * kvDim, d_model]
            o_q8: q8.Q8Matrix, // [d_model, attnDim]
        },
        gdn: struct {
            qkv_z_q8: q8.Q8Matrix, // [gdnQkvDim + gdnValDim, d_model]
            out_q8: q8.Q8Matrix, // [d_model, gdnValDim]
        },
    },
};

pub const Q8TowerWeights = struct {
    buf: metal.MetalBuf,
    layers: [24]Q8LayerWeights,
    loop_proj_q8: ?q8.Q8Matrix = null,
    lm_head_q8: ?q8.Q8Matrix = null,
    f16_temp: Span,

    pub fn packFromPlan(
        ctx: metal.MetalCtx,
        plan: *const TowerPlan,
        weights_buf: *metal.MetalBuf,
        loop_buf: ?*metal.MetalBuf,
        max_prefill_rows: u32,
    ) !Q8TowerWeights {
        const cfg = plan.cfg;
        var b: common.ArenaBuilder = .{};
        var out: Q8TowerWeights = undefined;
        out.loop_proj_q8 = null;
        out.lm_head_q8 = null;

        for (0..cfg.num_layers) |i| {
            const lw = plan.layers[i];
            var ql: Q8LayerWeights = undefined;
            ql.is_full_attn = lw.is_full_attn;
            ql.gate_q8 = q8.Q8Matrix.reserve(&b, cfg.ff_dim, cfg.d_model);
            ql.up_q8 = q8.Q8Matrix.reserve(&b, cfg.ff_dim, cfg.d_model);
            ql.down_q8 = q8.Q8Matrix.reserve(&b, cfg.d_model, cfg.ff_dim);
            if (lw.is_full_attn) {
                ql.mixer = .{ .attn = .{
                    .qkv_q8 = q8.Q8Matrix.reserve(&b, cfg.qProjDim() + 2 * cfg.kvDim(), cfg.d_model),
                    .o_q8 = q8.Q8Matrix.reserve(&b, cfg.d_model, cfg.attnDim()),
                } };
            } else {
                ql.mixer = .{ .gdn = .{
                    .qkv_z_q8 = q8.Q8Matrix.reserve(&b, cfg.gdnQkvDim() + cfg.gdnValDim(), cfg.d_model),
                    .out_q8 = q8.Q8Matrix.reserve(&b, cfg.d_model, cfg.gdnValDim()),
                } };
            }
            out.layers[i] = ql;
        }

        if (plan.loop != null) {
            out.loop_proj_q8 = q8.Q8Matrix.reserve(&b, cfg.d_model, cfg.d_model);
        }
        if (plan.embed_tokens != null and cfg.vocab_size > 0) {
            out.lm_head_q8 = q8.Q8Matrix.reserve(&b, cfg.vocab_size, cfg.d_model);
        }

        // Shared FP16 decompression workspace for 76 TFLOP/s NAX prefill (`M >= 32`):
        // sized for max(down_proj [2048, 6144], drafter.fc [2048, 10240]).
        const max_temp_f16 = (@as(usize, 2048) + max_prefill_rows) * 10240;
        out.f16_temp = b.reserveTyped(f16, max_temp_f16);

        out.buf = try b.allocUninitialized(ctx);
        errdefer out.buf.deinit();

        for (0..cfg.num_layers) |i| {
            const lw = plan.layers[i];
            const ql = out.layers[i];
            q8.packSpan(&out.buf, ql.gate_q8, weights_buf, lw.gate_proj);
            q8.packSpan(&out.buf, ql.up_q8, weights_buf, lw.up_proj);
            q8.packSpan(&out.buf, ql.down_q8, weights_buf, lw.down_proj);
            if (lw.is_full_attn) {
                const a = lw.mixer.attn;
                q8.packConcatSpans(
                    3,
                    &out.buf,
                    ql.mixer.attn.qkv_q8,
                    weights_buf,
                    .{ a.q_proj, a.k_proj, a.v_proj },
                    .{ cfg.qProjDim(), cfg.kvDim(), cfg.kvDim() },
                );
                q8.packSpan(&out.buf, ql.mixer.attn.o_q8, weights_buf, a.o_proj);
            } else {
                const g = lw.mixer.gdn;
                q8.packConcatSpans(
                    2,
                    &out.buf,
                    ql.mixer.gdn.qkv_z_q8,
                    weights_buf,
                    .{ g.in_proj_qkv, g.in_proj_z },
                    .{ cfg.gdnQkvDim(), cfg.gdnValDim() },
                );
                q8.packSpan(&out.buf, ql.mixer.gdn.out_q8, weights_buf, g.out_proj);
            }
        }

        if (plan.loop) |lp| {
            if (loop_buf) |lb| {
                q8.packSpan(&out.buf, out.loop_proj_q8.?, lb, lp.projection);
            }
        }
        if (plan.embed_tokens) |emb| {
            if (out.lm_head_q8) |hm| {
                q8.packSpan(&out.buf, hm, weights_buf, emb);
            }
        }

        return out;
    }

    pub fn deinit(self: *Q8TowerWeights) void {
        self.buf.deinit();
        self.* = undefined;
    }
};

/// Persistent KV & GDN state across logical layer visits for incremental LM generation.
pub const VisitCache = struct {
    pub const max_visits = 40; // supports depth 1 (24), 2 (32), 3 (40)
    pub const max_gdn_visits = 32;

    max_ctx: u32,
    num_visits: usize,
    num_gdn_visits: u32 = 0,
    pos: u32 = 0,
    buf: metal.MetalBuf,
    is_full_attn: [max_visits]bool = @splat(false),
    gdn_index_of_visit: [max_visits]u32 = @splat(0),
    gdn_byte_offs: [max_gdn_visits][2]u32 = @splat(.{ 0, 0 }),
    conv_state: [max_visits]Span = undefined, // [3, 6144] BF16 for GDN visits
    rec_state: [max_visits]Span = undefined, // [16, 128, 128] FP32 for GDN visits
    k_cache: [max_visits]Span = undefined, // [max_ctx, 512] BF16 for FullAttn visits
    v_cache: [max_visits]Span = undefined, // [max_ctx, 512] BF16 for FullAttn visits

    pub fn init(ctx: metal.MetalCtx, cfg: TowerConfig, depth: u32, max_ctx: u32) !VisitCache {
        var builder: common.ArenaBuilder = .{};
        var out: VisitCache = .{
            .max_ctx = max_ctx,
            .num_visits = 0,
            .buf = undefined,
        };

        var visit: usize = 0;
        // Prelude 0..7
        for (0..8) |p| {
            out.reserveOne(&builder, cfg, p, visit);
            visit += 1;
        }
        // Recurrent core 8..15 x depth
        for (0..depth) |_| {
            for (8..16) |p| {
                out.reserveOne(&builder, cfg, p, visit);
                visit += 1;
            }
        }
        // Coda 16..23
        for (16..24) |p| {
            out.reserveOne(&builder, cfg, p, visit);
            visit += 1;
        }
        out.num_visits = visit;
        out.buf = try builder.alloc(ctx);
        return out;
    }

    fn reserveOne(self: *VisitCache, builder: *common.ArenaBuilder, cfg: TowerConfig, physical: usize, visit: usize) void {
        const full = cfg.isFullAttn(physical);
        self.is_full_attn[visit] = full;
        if (full) {
            self.k_cache[visit] = builder.reserveTyped(u16, @as(usize, self.max_ctx) * cfg.kvDim());
            self.v_cache[visit] = builder.reserveTyped(u16, @as(usize, self.max_ctx) * cfg.kvDim());
        } else {
            self.conv_state[visit] = builder.reserveTyped(u16, 3 * @as(usize, cfg.gdnQkvDim()));
            self.rec_state[visit] = builder.reserveTyped(f32, @as(usize, cfg.n_v) * cfg.dv * cfg.dk);
            const gdn_idx = self.num_gdn_visits;
            self.gdn_index_of_visit[visit] = gdn_idx;
            self.gdn_byte_offs[gdn_idx] = .{
                @intCast(self.conv_state[visit].offset),
                @intCast(self.rec_state[visit].offset),
            };
            self.num_gdn_visits += 1;
        }
    }

    pub fn reset(self: *VisitCache) void {
        self.pos = 0;
        for (0..self.num_visits) |v| {
            if (!self.is_full_attn[v]) {
                @memset(self.buf.bytes()[self.conv_state[v].offset..][0..self.conv_state[v].byte_len], 0);
                @memset(self.buf.bytes()[self.rec_state[v].offset..][0..self.rec_state[v].byte_len], 0);
            }
        }
    }

    pub fn deinit(self: *VisitCache) void {
        self.buf.deinit();
        self.* = undefined;
    }
};

/// Reusable per-forward GPU workspace sized for up to `max_rows` tokens.
pub const TowerScratch = struct {
    max_rows: u32,
    max_d_model: u32,
    max_ff_dim: u32,
    buf: metal.MetalBuf,
    ids: Span,
    x_f32: Span,
    norm_bf16: Span,
    loop_proj: Span,
    loop_write: Span,
    qkv_bf16: Span, // [max_rows, 6144] BF16 (shared by GDN qkv & FullAttn q_proj)
    conv_bf16: Span, // [max_rows, 6144] BF16 (GDN conv_out & FullAttn q_out)
    z_or_gate: Span, // [max_rows, 2048] BF16 (GDN z & FullAttn gate)
    k_proj: Span, // [max_rows, 512] BF16
    v_proj: Span, // [max_rows, 512] BF16
    k_stateless: Span, // [max_rows, 512] BF16 (for DiT / TextTower)
    v_stateless: Span, // [max_rows, 512] BF16 (for DiT / TextTower)
    gdn_a: Span, // [max_rows, 16] FP32
    gdn_b: Span, // [max_rows, 16] FP32
    mix_out: Span, // [max_rows, 2048] BF16
    update_bf16: Span, // [max_rows, 2048] BF16 (for Refiner layers)
    gate_bf16: Span, // [max_rows, max_ff_dim] BF16
    up_bf16: Span, // [max_rows, max_ff_dim] BF16
    ff_bf16: Span, // [max_rows, max_ff_dim] BF16
    split_acc: Span, // [8, 8, AM_ACE_MAX_SPLITS, 256] FP32 (for Split-KV GQA-4 when n <= 8)
    split_ml: Span, // [8, 8, AM_ACE_MAX_SPLITS, 2] FP32

    pub fn init(ctx: metal.MetalCtx, max_rows: u32, max_d_model: u32, max_ff_dim: u32) !TowerScratch {
        var b: common.ArenaBuilder = .{};
        const r: usize = max_rows;
        var s: TowerScratch = undefined;
        s.max_rows = max_rows;
        s.max_d_model = max_d_model;
        s.max_ff_dim = max_ff_dim;
        s.ids = b.reserveTyped(u32, r);
        s.x_f32 = b.reserveTyped(f32, r * max_d_model);
        s.norm_bf16 = b.reserveTyped(u16, r * max_d_model);
        s.loop_proj = b.reserveTyped(u16, r * max_d_model);
        s.loop_write = b.reserveTyped(u16, r * max_d_model);
        s.qkv_bf16 = b.reserveTyped(u16, r * 6144);
        s.conv_bf16 = b.reserveTyped(u16, r * 6144);
        s.z_or_gate = b.reserveTyped(u16, r * 2048);
        s.k_proj = b.reserveTyped(u16, r * 512);
        s.v_proj = b.reserveTyped(u16, r * 512);
        s.k_stateless = b.reserveTyped(u16, r * 512);
        s.v_stateless = b.reserveTyped(u16, r * 512);
        s.gdn_a = b.reserveTyped(f32, r * 16);
        s.gdn_b = b.reserveTyped(f32, r * 16);
        s.mix_out = b.reserveTyped(u16, r * 2048);
        s.update_bf16 = b.reserveTyped(u16, r * 2048);
        s.gate_bf16 = b.reserveTyped(u16, r * max_ff_dim);
        s.up_bf16 = b.reserveTyped(u16, r * max_ff_dim);
        s.ff_bf16 = b.reserveTyped(u16, r * max_ff_dim);
        s.split_acc = b.reserveTyped(f32, 8 * 8 * abi.AM_ACE_MAX_SPLITS * 256);
        s.split_ml = b.reserveTyped(f32, 8 * 8 * abi.AM_ACE_MAX_SPLITS * 2);
        s.buf = try b.alloc(ctx);
        return s;
    }

    pub fn deinit(self: *TowerScratch) void {
        self.buf.deinit();
        self.* = undefined;
    }
};

pub const ForwardArgs = struct {
    n_tokens: u32,
    valid_len: ?u32 = null, // for DiT padded streaming windows; defaults to n_tokens
    audio_start: u32 = 0, // for DiT refiner
    embed_ids: bool = true, // if true, gathers `scratch.ids[0..n_tokens]` into `scratch.x_f32`; else uses pre-filled `scratch.x_f32`
    cache: ?*VisitCache = null,
    loop_buf: ?*metal.MetalBuf = null,
    q8_weights: ?*Q8TowerWeights = null,
    tap_visits: ?[abi.AM_ACE_NUM_TAPS]u32 = null,
    taps_out: ?metal.BufferSlice = null,
    verify_mode: bool = false,
    rec_hist: ?metal.BufferSlice = null,
    qkv_hist: ?metal.BufferSlice = null,
};

fn maybeCaptureTap(
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    scratch: *TowerScratch,
    n_tokens: u32,
    d_model: u32,
    visit_idx: usize,
    args: ForwardArgs,
) void {
    const taps = args.tap_visits orelse return;
    const dst = args.taps_out orelse return;
    for (taps, 0..) |tv, slot| {
        if (tv == visit_idx) {
            scratch.x_f32.slice(&scratch.buf).setOn(ctx, 0);
            dst.setOn(ctx, 1);
            const tp: abi.AMAceTapCopyParams = .{
                .n_tokens = n_tokens,
                .d_model = d_model,
                .tap_slot = @intCast(slot),
                .num_taps = abi.AM_ACE_NUM_TAPS,
            };
            ctx.setBytes(std.mem.asBytes(&tp), 2);
            const total = n_tokens * d_model;
            ctx.dispatchThreadgroups(kernels.tap_copy_bf16, .{ (total + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        }
    }
}

/// Encodes an entire tower forward pass into the caller's active `MetalCtx` command buffer.
/// Final normalized BF16 output `[n_tokens, cfg.d_model]` is written to `scratch.norm_bf16`.
pub fn encodeForward(
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    weights_buf: *metal.MetalBuf,
    plan: *const TowerPlan,
    scratch: *TowerScratch,
    args: ForwardArgs,
) !void {
    const cfg = plan.cfg;
    const n = args.n_tokens;
    if (n == 0) return;
    if (n > scratch.max_rows) return error.SequenceExceedsScratch;

    const valid_len = args.valid_len orelse n;
    const pos_offset: u32 = if (args.cache) |c| blk: {
        if (c.pos + n > c.max_ctx) return error.ContextOverflow;
        break :blk c.pos;
    } else 0;

    if (args.embed_ids) {
        const emb = (plan.embed_tokens orelse return error.MissingEmbedding).slice(weights_buf);
        scratch.ids.slice(&scratch.buf).setOn(ctx, 0);
        emb.setOn(ctx, 1);
        scratch.x_f32.slice(&scratch.buf).setOn(ctx, 2);
        const ep: abi.AMAceEmbedParams = .{
            .n_tokens = n,
            .d_model = cfg.d_model,
            .vocab_size = cfg.vocab_size,
            .pad0 = 0,
        };
        ctx.setBytes(std.mem.asBytes(&ep), 3);
        ctx.dispatchThreadgroups(kernels.embed_bf16_f32, .{ n, 1, 1 }, .{ 256, 1, 1 });
    }

    if (plan.loop) |lw| {
        const loop_buf = args.loop_buf orelse return error.MissingLoopWeights;
        const cache = args.cache orelse return error.LoopedTowerRequiresVisitCache;
        var visit: usize = 0;
        for (0..8) |p| {
            try encodeLayer(ctx, kernels, weights_buf, plan, p, scratch, n, valid_len, args.audio_start, pos_offset, cache, visit, args);
            maybeCaptureTap(ctx, kernels, scratch, n, cfg.d_model, visit, args);
            visit += 1;
        }
        for (0..lw.depth) |pass| {
            if (pass == 0) {
                // Cast FP32 prelude output to BF16 and project `prelude @ projection.T`.
                scratch.x_f32.slice(&scratch.buf).setOn(ctx, 0);
                scratch.norm_bf16.slice(&scratch.buf).setOn(ctx, 1);
                const cp: abi.AMAceElemParams = .{ .count = n * cfg.d_model };
                ctx.setBytes(std.mem.asBytes(&cp), 2);
                ctx.dispatchThreadgroups(kernels.f32_to_bf16, .{ (cp.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

                if (args.q8_weights) |qw| {
                    if (qw.loop_proj_q8) |lp_q8| {
                        const s = lp_q8.slices(&qw.buf);
                        kernels.linearQ8(
                            ctx,
                            n,
                            cfg.d_model,
                            cfg.d_model,
                            scratch.norm_bf16.slice(&scratch.buf),
                            s.quants,
                            s.scales,
                            scratch.loop_proj.slice(&scratch.buf),
                            false,
                            false,
                            qw.f16_temp.slice(&qw.buf),
                        );
                    } else {
                        try kernels.linearBf16(ctx, n, cfg.d_model, cfg.d_model, scratch.norm_bf16.slice(&scratch.buf), lw.projection.slice(loop_buf), scratch.loop_proj.slice(&scratch.buf), null, false, false);
                    }
                } else {
                    try kernels.linearBf16(
                        ctx,
                        n,
                        cfg.d_model,
                        cfg.d_model,
                        scratch.norm_bf16.slice(&scratch.buf),
                        lw.projection.slice(loop_buf),
                        scratch.loop_proj.slice(&scratch.buf),
                        null,
                        false,
                        false,
                    );
                }
            }

            scratch.x_f32.slice(&scratch.buf).setOn(ctx, 0);
            scratch.loop_proj.slice(&scratch.buf).setOn(ctx, 1);
            scratch.loop_write.slice(&scratch.buf).setOn(ctx, 2);
            lw.scale.slice(loop_buf).setOn(ctx, 3);
            lw.decay.slice(loop_buf).setOn(ctx, 4);
            lw.initial_state.slice(loop_buf).setOn(ctx, 5);
            const lp: abi.AMAceLoopParams = .{
                .n_tokens = n,
                .d_model = cfg.d_model,
                .pos_offset = pos_offset,
                .is_first_visit = if (pass == 0) 1 else 0,
                .initial_rows = LoopWeights.context_rows,
                .ortho_eps = lw.ortho_eps,
            };
            ctx.setBytes(std.mem.asBytes(&lp), 6);
            ctx.dispatchThreadgroups(kernels.loop_boundary_f32, .{ n, 1, 1 }, .{ 256, 1, 1 });

            for (8..16) |p| {
                try encodeLayer(ctx, kernels, weights_buf, plan, p, scratch, n, valid_len, args.audio_start, pos_offset, cache, visit, args);
                maybeCaptureTap(ctx, kernels, scratch, n, cfg.d_model, visit, args);
                visit += 1;
            }
        }
        for (16..24) |p| {
            try encodeLayer(ctx, kernels, weights_buf, plan, p, scratch, n, valid_len, args.audio_start, pos_offset, cache, visit, args);
            maybeCaptureTap(ctx, kernels, scratch, n, cfg.d_model, visit, args);
            visit += 1;
        }
    } else {
        for (0..cfg.num_layers) |p| {
            try encodeLayer(ctx, kernels, weights_buf, plan, p, scratch, n, valid_len, args.audio_start, pos_offset, args.cache, p, args);
            maybeCaptureTap(ctx, kernels, scratch, n, cfg.d_model, p, args);
        }
    }

    // Final zero-centered RMSNorm -> `scratch.norm_bf16`
    dispatchRmsNorm(ctx, kernels, scratch.x_f32.slice(&scratch.buf), plan.final_norm.slice(weights_buf), scratch.norm_bf16.slice(&scratch.buf), n, cfg.d_model, cfg.rms_eps);

    if (!args.verify_mode) {
        if (args.cache) |c| {
            c.pos += n;
        }
    }
}

fn dispatchRmsNorm(
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    x_f32: metal.BufferSlice,
    w_bf16: metal.BufferSlice,
    y_bf16: metal.BufferSlice,
    n_tokens: u32,
    d_model: u32,
    eps: f32,
) void {
    x_f32.setOn(ctx, 0);
    w_bf16.setOn(ctx, 1);
    y_bf16.setOn(ctx, 2);
    const np: abi.AMAceNormParams = .{
        .n_tokens = n_tokens,
        .d_model = d_model,
        .eps = eps,
        .unit_offset = 1,
    };
    ctx.setBytes(std.mem.asBytes(&np), 3);
    ctx.dispatchThreadgroups(kernels.rmsnorm_bf16, .{ n_tokens, 1, 1 }, .{ 256, 1, 1 });
}

/// For adjacent checkpoint matrices, the combined single-token
/// output has the layout consumed by the next kernels. Keep separate
/// GEMMs for multiple rows, which would otherwise require deinterleaving.
fn projectSiblings(
    comptime count: usize,
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    weights_buf: *metal.MetalBuf,
    scratch: *TowerScratch,
    rows: u32,
    width: u32,
    weights: [count]Span,
    outputs: [count]Span,
    comptime fp32: bool,
) ![count]Span {
    const elem_size = if (fp32) @sizeOf(f32) else @sizeOf(u16);
    const row_bytes = width * @sizeOf(u16);
    const input = scratch.norm_bf16.slice(&scratch.buf);
    var contiguous = true;
    var combined = weights[0];
    var result: [count]Span = undefined;
    var offset = outputs[0].offset;
    inline for (weights, 0..) |w, i| {
        if (i != 0) {
            contiguous = contiguous and combined.offset + combined.byte_len == w.offset;
            combined.byte_len += w.byte_len;
        }
        const bytes = w.byte_len / row_bytes * elem_size;
        result[i] = .{ .offset = offset, .byte_len = bytes };
        offset += bytes;
    }
    if (rows == 1 and contiguous and offset - outputs[0].offset <= outputs[0].byte_len) {
        const total: u32 = @intCast(combined.byte_len / row_bytes);
        try kernels.linearBf16(ctx, 1, total, width, input, combined.slice(weights_buf), outputs[0].slice(&scratch.buf), null, fp32, false);
        return result;
    }
    inline for (weights, outputs) |w, out| {
        const cols: u32 = @intCast(w.byte_len / row_bytes);
        try kernels.linearBf16(ctx, rows, cols, width, input, w.slice(weights_buf), out.slice(&scratch.buf), null, fp32, false);
    }
    return outputs;
}

fn encodeLayer(
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    weights_buf: *metal.MetalBuf,
    plan: *const TowerPlan,
    physical_idx: usize,
    scratch: *TowerScratch,
    n: u32,
    valid_len: u32,
    audio_start: u32,
    pos_offset: u32,
    cache_opt: ?*VisitCache,
    visit_idx: usize,
    args: ForwardArgs,
) !void {
    const cfg = plan.cfg;
    const lw = plan.layers[physical_idx];
    const q8_opt = args.q8_weights;

    // 1. Pre-attention zero-centered RMSNorm -> `scratch.norm_bf16`
    dispatchRmsNorm(ctx, kernels, scratch.x_f32.slice(&scratch.buf), lw.input_norm.slice(weights_buf), scratch.norm_bf16.slice(&scratch.buf), n, cfg.d_model, cfg.rms_eps);

    const has_refiner = lw.refiner != null and valid_len > audio_start;

    if (lw.is_full_attn) {
        const a = lw.mixer.attn;
        var q_slice = scratch.qkv_bf16.slice(&scratch.buf);
        const k_slice = scratch.k_proj.slice(&scratch.buf);
        var v_slice = scratch.v_proj.slice(&scratch.buf);

        if (q8_opt) |qw| {
            const qa = qw.layers[physical_idx].mixer.attn;
            const qkv_s = qa.qkv_q8.slices(&qw.buf);
            kernels.splitQ8Bf16(
                ctx,
                n,
                cfg.qProjDim() + 2 * cfg.kvDim(),
                cfg.qProjDim(),
                cfg.kvDim(),
                cfg.d_model,
                scratch.norm_bf16.slice(&scratch.buf),
                qkv_s.quants,
                qkv_s.scales,
                q_slice,
                k_slice,
                v_slice,
            );
        } else if (n > 4 and cfg.d_model == 2048 and cfg.qProjDim() == 4096 and cfg.kvDim() == 512) {
            scratch.norm_bf16.slice(&scratch.buf).setOn(ctx, 0);
            a.q_proj.slice(weights_buf).setOn(ctx, 1);
            a.k_proj.slice(weights_buf).setOn(ctx, 2);
            a.v_proj.slice(weights_buf).setOn(ctx, 3);
            q_slice.setOn(ctx, 4);
            k_slice.setOn(ctx, 5);
            v_slice.setOn(ctx, 6);
            var rows_val = n;
            ctx.setBytes(std.mem.asBytes(&rows_val), 7);
            ctx.dispatchThreadgroups(kernels.bf16_qkv_nax_2048, .{ (4096 + 512 + 512) / 64, (n + 63) / 64, 1 }, .{ 128, 1, 1 });
        } else {
            const qv = try projectSiblings(2, ctx, kernels, weights_buf, scratch, n, cfg.d_model, .{ a.q_proj, a.v_proj }, .{ scratch.qkv_bf16, scratch.v_proj }, false);
            try kernels.linearBf16(ctx, n, cfg.kvDim(), cfg.d_model, scratch.norm_bf16.slice(&scratch.buf), a.k_proj.slice(weights_buf), k_slice, null, false, false);
            q_slice = qv[0].slice(&scratch.buf);
            v_slice = qv[1].slice(&scratch.buf);
        }

        const k_dst = if (cache_opt) |c| c.k_cache[visit_idx].slice(&c.buf) else scratch.k_stateless.slice(&scratch.buf);
        const v_dst = if (cache_opt) |c| c.v_cache[visit_idx].slice(&c.buf) else scratch.v_stateless.slice(&scratch.buf);
        const kv_stride: u32 = if (cache_opt) |c| c.max_ctx else n;

        q_slice.setOn(ctx, 0);
        k_slice.setOn(ctx, 1);
        v_slice.setOn(ctx, 2);
        a.q_norm.slice(weights_buf).setOn(ctx, 3);
        a.k_norm.slice(weights_buf).setOn(ctx, 4);
        scratch.conv_bf16.slice(&scratch.buf).setOn(ctx, 5); // holds rotated `q_out [n, 2048]`
        scratch.z_or_gate.slice(&scratch.buf).setOn(ctx, 6); // holds `gate [n, 2048]`
        k_dst.setOn(ctx, 7);
        v_dst.setOn(ctx, 8);
        const pp: abi.AMAceAttnPrepParams = .{
            .n_tokens = n,
            .n_heads = cfg.n_heads,
            .n_kv_heads = cfg.n_kv_heads,
            .head_dim = cfg.head_dim,
            .rotary_dim = cfg.rotary_dim,
            .pos_offset = pos_offset,
            .kv_stride = kv_stride,
            .eps = cfg.rms_eps,
            .rope_theta = cfg.rope_theta,
        };
        ctx.setBytes(std.mem.asBytes(&pp), 9);
        ctx.dispatchThreadgroups(kernels.qknorm_rope_bf16, .{ cfg.n_heads + cfg.n_kv_heads, n, 1 }, .{ 32, 1, 1 });

        const kv_len: u32 = if (cfg.bidirectional) valid_len else (pos_offset + n);
        kernels.sdpaGqa(
            ctx,
            scratch.conv_bf16.slice(&scratch.buf),
            k_dst,
            v_dst,
            scratch.z_or_gate.slice(&scratch.buf),
            scratch.mix_out.slice(&scratch.buf),
            scratch.split_acc.slice(&scratch.buf),
            scratch.split_ml.slice(&scratch.buf),
            n,
            kv_len,
            pos_offset,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            !cfg.bidirectional,
            true,
        );

        if (has_refiner) {
            try kernels.linearBf16(ctx, n, cfg.d_model, cfg.attnDim(), scratch.mix_out.slice(&scratch.buf), a.o_proj.slice(weights_buf), scratch.update_bf16.slice(&scratch.buf), null, false, false);
            dispatchRefiner(ctx, kernels, weights_buf, lw.refiner.?, scratch.update_bf16.slice(&scratch.buf), scratch.conv_bf16.slice(&scratch.buf), cfg.attnDim(), audio_start, valid_len, cfg.n_heads, cfg.head_dim);
            dispatchAddBf16ToF32(ctx, kernels, scratch.update_bf16.slice(&scratch.buf), scratch.x_f32.slice(&scratch.buf), n * cfg.d_model);
        } else if (q8_opt) |qw| {
            const o_s = qw.layers[physical_idx].mixer.attn.o_q8.slices(&qw.buf);
            kernels.linearQ8(
                ctx,
                n,
                cfg.d_model,
                cfg.attnDim(),
                scratch.mix_out.slice(&scratch.buf),
                o_s.quants,
                o_s.scales,
                scratch.x_f32.slice(&scratch.buf),
                true,
                true,
                qw.f16_temp.slice(&qw.buf),
            );
        } else {
            try kernels.linearBf16(ctx, n, cfg.d_model, cfg.attnDim(), scratch.mix_out.slice(&scratch.buf), a.o_proj.slice(weights_buf), scratch.x_f32.slice(&scratch.buf), null, true, true);
        }
    } else {
        const g = lw.mixer.gdn;
        const reverse = cfg.bidirectional and ((physical_idx % 2) == 1);
        const has_state: u32 = if (cache_opt != null) 1 else 0;
        const gdn_visit_idx: u32 = if (cache_opt) |c| c.gdn_index_of_visit[visit_idx] else 0;

        // In speculative `verify_mode`, write `qkv` directly into `qkv_hist[gdn_visit_idx]` (`[8, 6144]` BF16)
        // so committing `1 + accepted` tokens updates `conv_state` with zero extra buffer copies!
        var qkv_slice: metal.BufferSlice = if (args.verify_mode and args.qkv_hist != null) blk: {
            const qh = args.qkv_hist.?;
            const slot_bytes = @as(usize, abi.AM_ACE_MAX_VERIFY) * cfg.gdnQkvDim() * @sizeOf(u16);
            break :blk .{
                .buf = qh.buf,
                .offset = qh.offset + @as(usize, gdn_visit_idx) * slot_bytes,
                .byte_len = @as(usize, n) * cfg.gdnQkvDim() * @sizeOf(u16),
            };
        } else scratch.qkv_bf16.slice(&scratch.buf);
        var z_slice: metal.BufferSlice = scratch.z_or_gate.slice(&scratch.buf);
        var a_slice: metal.BufferSlice = scratch.gdn_a.slice(&scratch.buf);
        var b_slice: metal.BufferSlice = scratch.gdn_b.slice(&scratch.buf);

        if (q8_opt) |qw| {
            const qg = qw.layers[physical_idx].mixer.gdn;
            const qz_s = qg.qkv_z_q8.slices(&qw.buf);
            kernels.splitQ8Bf16(
                ctx,
                n,
                cfg.gdnQkvDim() + cfg.gdnValDim(),
                cfg.gdnQkvDim(),
                cfg.gdnValDim(),
                cfg.d_model,
                scratch.norm_bf16.slice(&scratch.buf),
                qz_s.quants,
                qz_s.scales,
                qkv_slice,
                z_slice,
                z_slice,
            );
            scratch.norm_bf16.slice(&scratch.buf).setOn(ctx, 0);
            g.in_proj_a.slice(weights_buf).setOn(ctx, 1);
            g.in_proj_b.slice(weights_buf).setOn(ctx, 2);
            a_slice.setOn(ctx, 3);
            b_slice.setOn(ctx, 4);
            var rows_val = n;
            ctx.setBytes(std.mem.asBytes(&rows_val), 5);
            ctx.dispatchThreadgroups(kernels.bf16_ab_f32, .{ 8, (n + 7) / 8, 1 }, .{ 128, 1, 1 });
        } else if (n > 4 and cfg.d_model == 2048 and cfg.gdnQkvDim() == 6144 and cfg.gdnValDim() == 2048 and cfg.n_v == 16) {
            scratch.norm_bf16.slice(&scratch.buf).setOn(ctx, 0);
            g.in_proj_qkv.slice(weights_buf).setOn(ctx, 1);
            g.in_proj_z.slice(weights_buf).setOn(ctx, 2);
            qkv_slice.setOn(ctx, 3);
            z_slice.setOn(ctx, 4);
            var rows_val = n;
            ctx.setBytes(std.mem.asBytes(&rows_val), 5);
            ctx.dispatchThreadgroups(kernels.bf16_qkv_z_nax_2048, .{ (6144 + 2048) / 64, (n + 63) / 64, 1 }, .{ 128, 1, 1 });

            scratch.norm_bf16.slice(&scratch.buf).setOn(ctx, 0);
            g.in_proj_a.slice(weights_buf).setOn(ctx, 1);
            g.in_proj_b.slice(weights_buf).setOn(ctx, 2);
            a_slice.setOn(ctx, 3);
            b_slice.setOn(ctx, 4);
            ctx.setBytes(std.mem.asBytes(&rows_val), 5);
            ctx.dispatchThreadgroups(kernels.bf16_ab_f32, .{ 8, (n + 7) / 8, 1 }, .{ 128, 1, 1 });
        } else {
            const qkv_z = try projectSiblings(2, ctx, kernels, weights_buf, scratch, n, cfg.d_model, .{ g.in_proj_qkv, g.in_proj_z }, .{ scratch.qkv_bf16, scratch.z_or_gate }, false);
            const ab = try projectSiblings(2, ctx, kernels, weights_buf, scratch, n, cfg.d_model, .{ g.in_proj_a, g.in_proj_b }, .{ scratch.gdn_a, scratch.gdn_b }, true);
            qkv_slice = qkv_z[0].slice(&scratch.buf);
            z_slice = qkv_z[1].slice(&scratch.buf);
            a_slice = ab[0].slice(&scratch.buf);
            b_slice = ab[1].slice(&scratch.buf);
        }

        const conv_st = if (cache_opt) |c| c.conv_state[visit_idx].slice(&c.buf) else qkv_slice;
        const rec_st = if (cache_opt) |c| c.rec_state[visit_idx].slice(&c.buf) else scratch.x_f32.slice(&scratch.buf);

        qkv_slice.setOn(ctx, 0);
        g.conv1d.slice(weights_buf).setOn(ctx, 1);
        conv_st.setOn(ctx, 2);
        scratch.conv_bf16.slice(&scratch.buf).setOn(ctx, 3);
        const cp: abi.AMAceGdnConvParams = .{
            .n_tokens = n,
            .channels = cfg.gdnQkvDim(),
            .has_state = has_state,
            .reverse = if (reverse) 1 else 0,
            .valid_len = valid_len,
            .pad0 = 0,
        };
        ctx.setBytes(std.mem.asBytes(&cp), 4);
        ctx.dispatchThreadgroups(kernels.gdn_conv1d_silu_bf16, .{ (cfg.gdnQkvDim() + 255) / 256, n, 1 }, .{ 256, 1, 1 });

        if (cache_opt != null and !args.verify_mode) {
            qkv_slice.setOn(ctx, 0);
            conv_st.setOn(ctx, 1);
            ctx.setBytes(std.mem.asBytes(&cp), 2);
            ctx.dispatchThreadgroups(kernels.gdn_conv_state_update, .{ (cfg.gdnQkvDim() + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        }

        if (args.verify_mode and cache_opt != null and args.rec_hist != null) {
            const c = cache_opt.?;
            scratch.conv_bf16.slice(&scratch.buf).setOn(ctx, 0);
            a_slice.setOn(ctx, 1);
            b_slice.setOn(ctx, 2);
            g.A_log.slice(weights_buf).setOn(ctx, 3);
            g.dt_bias.slice(weights_buf).setOn(ctx, 4);
            rec_st.setOn(ctx, 5);
            args.rec_hist.?.setOn(ctx, 6);
            scratch.mix_out.slice(&scratch.buf).setOn(ctx, 7);
            const vp: abi.AMAceGdnVerifyParams = .{
                .n_tokens = n,
                .n_k = cfg.n_k,
                .n_v = cfg.n_v,
                .dk = cfg.dk,
                .dv = cfg.dv,
                .gdn_visit_idx = gdn_visit_idx,
                .num_gdn_visits = c.num_gdn_visits,
                .eps = cfg.rms_eps,
                .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.dk))),
                .pad0 = 0,
            };
            ctx.setBytes(std.mem.asBytes(&vp), 8);
            ctx.dispatchThreadgroups(kernels.gdn_scan_verify_bf16, .{ cfg.n_v, (cfg.dv + abi.AM_ACE_GDN_ROWS - 1) / abi.AM_ACE_GDN_ROWS, 1 }, .{ 128, 1, 1 });
        } else {
            scratch.conv_bf16.slice(&scratch.buf).setOn(ctx, 0);
            a_slice.setOn(ctx, 1);
            b_slice.setOn(ctx, 2);
            g.A_log.slice(weights_buf).setOn(ctx, 3);
            g.dt_bias.slice(weights_buf).setOn(ctx, 4);
            rec_st.setOn(ctx, 5);
            scratch.mix_out.slice(&scratch.buf).setOn(ctx, 6);
            const sp: abi.AMAceGdnScanParams = .{
                .n_tokens = n,
                .n_k = cfg.n_k,
                .n_v = cfg.n_v,
                .dk = cfg.dk,
                .dv = cfg.dv,
                .has_state = has_state,
                .reverse = if (reverse) 1 else 0,
                .valid_len = valid_len,
                .eps = cfg.rms_eps,
                .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.dk))),
            };
            ctx.setBytes(std.mem.asBytes(&sp), 7);
            ctx.dispatchThreadgroups(kernels.gdn_scan_bf16, .{ cfg.n_v, (cfg.dv + abi.AM_ACE_GDN_ROWS - 1) / abi.AM_ACE_GDN_ROWS, 1 }, .{ 128, 1, 1 });
        }

        scratch.mix_out.slice(&scratch.buf).setOn(ctx, 0);
        z_slice.setOn(ctx, 1);
        g.norm.slice(weights_buf).setOn(ctx, 2);
        scratch.mix_out.slice(&scratch.buf).setOn(ctx, 3);
        const gp: abi.AMAceGdnGateParams = .{
            .n_tokens = n,
            .n_v = cfg.n_v,
            .dv = cfg.dv,
            .eps = cfg.rms_eps,
        };
        ctx.setBytes(std.mem.asBytes(&gp), 4);
        ctx.dispatchThreadgroups(kernels.gdn_rmsnorm_gated_bf16, .{ cfg.n_v, n, 1 }, .{ 32, 1, 1 });

        if (has_refiner) {
            try kernels.linearBf16(ctx, n, cfg.d_model, cfg.gdnValDim(), scratch.mix_out.slice(&scratch.buf), g.out_proj.slice(weights_buf), scratch.update_bf16.slice(&scratch.buf), null, false, false);
            dispatchRefiner(ctx, kernels, weights_buf, lw.refiner.?, scratch.update_bf16.slice(&scratch.buf), scratch.conv_bf16.slice(&scratch.buf), cfg.gdnQkvDim(), audio_start, valid_len, cfg.n_k, cfg.dk);
            dispatchAddBf16ToF32(ctx, kernels, scratch.update_bf16.slice(&scratch.buf), scratch.x_f32.slice(&scratch.buf), n * cfg.d_model);
        } else if (q8_opt) |qw| {
            const out_s = qw.layers[physical_idx].mixer.gdn.out_q8.slices(&qw.buf);
            kernels.linearQ8(
                ctx,
                n,
                cfg.d_model,
                cfg.gdnValDim(),
                scratch.mix_out.slice(&scratch.buf),
                out_s.quants,
                out_s.scales,
                scratch.x_f32.slice(&scratch.buf),
                true,
                true,
                qw.f16_temp.slice(&qw.buf),
            );
        } else {
            try kernels.linearBf16(ctx, n, cfg.d_model, cfg.gdnValDim(), scratch.mix_out.slice(&scratch.buf), g.out_proj.slice(weights_buf), scratch.x_f32.slice(&scratch.buf), null, true, true);
        }
    }

    // 2. Post-attention RMSNorm + SwiGLU MLP + residual into `scratch.x_f32`
    dispatchRmsNorm(ctx, kernels, scratch.x_f32.slice(&scratch.buf), lw.post_norm.slice(weights_buf), scratch.norm_bf16.slice(&scratch.buf), n, cfg.d_model, cfg.rms_eps);

    if (q8_opt) |qw| {
        const ql = qw.layers[physical_idx];
        const gs = ql.gate_q8.slices(&qw.buf);
        const us = ql.up_q8.slices(&qw.buf);
        const ds = ql.down_q8.slices(&qw.buf);
        if (n >= 32) {
            kernels.linearQ8(ctx, n, cfg.ff_dim, cfg.d_model, scratch.norm_bf16.slice(&scratch.buf), gs.quants, gs.scales, scratch.gate_bf16.slice(&scratch.buf), false, false, qw.f16_temp.slice(&qw.buf));
            kernels.linearQ8(ctx, n, cfg.ff_dim, cfg.d_model, scratch.norm_bf16.slice(&scratch.buf), us.quants, us.scales, scratch.up_bf16.slice(&scratch.buf), false, false, qw.f16_temp.slice(&qw.buf));
            scratch.gate_bf16.slice(&scratch.buf).setOn(ctx, 0);
            scratch.up_bf16.slice(&scratch.buf).setOn(ctx, 1);
            scratch.ff_bf16.slice(&scratch.buf).setOn(ctx, 2);
            const ep: abi.AMAceElemParams = .{ .count = n * cfg.ff_dim };
            ctx.setBytes(std.mem.asBytes(&ep), 3);
            ctx.dispatchThreadgroups(kernels.swiglu_bf16, .{ (ep.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        } else {
            kernels.gateUpSwigluQ8(
                ctx,
                n,
                cfg.ff_dim,
                cfg.d_model,
                scratch.norm_bf16.slice(&scratch.buf),
                gs.quants,
                gs.scales,
                us.quants,
                us.scales,
                scratch.ff_bf16.slice(&scratch.buf),
            );
        }
        kernels.linearQ8(
            ctx,
            n,
            cfg.d_model,
            cfg.ff_dim,
            scratch.ff_bf16.slice(&scratch.buf),
            ds.quants,
            ds.scales,
            scratch.x_f32.slice(&scratch.buf),
            true,
            true,
            qw.f16_temp.slice(&qw.buf),
        );
    } else if (n > 4 and cfg.d_model == 2048 and cfg.ff_dim == 6144) {
        scratch.norm_bf16.slice(&scratch.buf).setOn(ctx, 0);
        lw.gate_proj.slice(weights_buf).setOn(ctx, 1);
        lw.up_proj.slice(weights_buf).setOn(ctx, 2);
        scratch.ff_bf16.slice(&scratch.buf).setOn(ctx, 3);
        var rows_val = n;
        ctx.setBytes(std.mem.asBytes(&rows_val), 4);
        ctx.dispatchThreadgroups(kernels.gemm_bf16_swiglu_2048, .{ 6144 / 64, (n + 63) / 64, 1 }, .{ 128, 1, 1 });
        try kernels.linearBf16(ctx, n, cfg.d_model, cfg.ff_dim, scratch.ff_bf16.slice(&scratch.buf), lw.down_proj.slice(weights_buf), scratch.x_f32.slice(&scratch.buf), null, true, true);
    } else if (n > 4 and cfg.d_model == 1024 and cfg.ff_dim == 3584) {
        scratch.norm_bf16.slice(&scratch.buf).setOn(ctx, 0);
        lw.gate_proj.slice(weights_buf).setOn(ctx, 1);
        lw.up_proj.slice(weights_buf).setOn(ctx, 2);
        scratch.ff_bf16.slice(&scratch.buf).setOn(ctx, 3);
        var rows_val = n;
        ctx.setBytes(std.mem.asBytes(&rows_val), 4);
        ctx.dispatchThreadgroups(kernels.gemm_bf16_swiglu_1024, .{ 3584 / 64, (n + 63) / 64, 1 }, .{ 128, 1, 1 });
        try kernels.linearBf16(ctx, n, cfg.d_model, cfg.ff_dim, scratch.ff_bf16.slice(&scratch.buf), lw.down_proj.slice(weights_buf), scratch.x_f32.slice(&scratch.buf), null, true, true);
    } else {
        const gate_up = try projectSiblings(2, ctx, kernels, weights_buf, scratch, n, cfg.d_model, .{ lw.gate_proj, lw.up_proj }, .{ scratch.gate_bf16, scratch.up_bf16 }, false);

        gate_up[0].slice(&scratch.buf).setOn(ctx, 0);
        gate_up[1].slice(&scratch.buf).setOn(ctx, 1);
        scratch.ff_bf16.slice(&scratch.buf).setOn(ctx, 2);
        const ep: abi.AMAceElemParams = .{ .count = n * cfg.ff_dim };
        ctx.setBytes(std.mem.asBytes(&ep), 3);
        ctx.dispatchThreadgroups(kernels.swiglu_bf16, .{ (ep.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try kernels.linearBf16(ctx, n, cfg.d_model, cfg.ff_dim, scratch.ff_bf16.slice(&scratch.buf), lw.down_proj.slice(weights_buf), scratch.x_f32.slice(&scratch.buf), null, true, true);
    }
}

fn dispatchRefiner(
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    weights_buf: *metal.MetalBuf,
    ref: RefinerWeights,
    update_bf16: metal.BufferSlice,
    query_bf16: metal.BufferSlice,
    query_stride: u32,
    audio_start: u32,
    valid_len: u32,
    n_heads: u32,
    head_dim: u32,
) void {
    update_bf16.setOn(ctx, 0);
    query_bf16.setOn(ctx, 1);
    ref.key.slice(weights_buf).setOn(ctx, 2);
    ref.value.slice(weights_buf).setOn(ctx, 3);
    ref.scale.slice(weights_buf).setOn(ctx, 4);
    var stride = query_stride;
    ctx.setBytes(std.mem.asBytes(&stride), 5);
    const rp: abi.AMAceRefinerParams = .{
        .audio_start = audio_start,
        .valid_len = valid_len,
        .n_heads = n_heads,
        .head_dim = head_dim,
        .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim))),
    };
    ctx.setBytes(std.mem.asBytes(&rp), 6);
    ctx.dispatchThreadgroups(kernels.dit_refiner_bf16, .{ n_heads, valid_len - audio_start, 1 }, .{ 32, 1, 1 });
}

fn dispatchAddBf16ToF32(
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    src_bf16: metal.BufferSlice,
    dst_f32: metal.BufferSlice,
    count: u32,
) void {
    src_bf16.setOn(ctx, 0);
    dst_f32.setOn(ctx, 1);
    const ep: abi.AMAceElemParams = .{ .count = count };
    ctx.setBytes(std.mem.asBytes(&ep), 2);
    ctx.dispatchThreadgroups(kernels.add_bf16_to_f32, .{ (count + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}
