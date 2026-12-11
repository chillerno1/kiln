//! Clef `JointSchemaHead` (`joint_head.safetensors`) Loader & Exact FP32/AMX Evaluator.
//! Implements:
//!   - `2 × EvidenceRoutingLayer` (option query cross-attention into full sequence `memory` + GELU FFN)
//!   - Attention-weighted option summary pooling + `type_embedding` (`noul=0, choice=1, score=2`)
//!   - `4 × TransformerDecoderLayer(norm_first=True, activation="gelu")` (joint field self-attn + `memory` cross-attn)
//!   - Lexical `lm_head` anchor prior + cosine similarity + 4-way feature `residual_scorer`
const std = @import("std");
const Allocator = std.mem.Allocator;
const safetensors = @import("../../../core/weights/safetensors.zig");
const mmap = @import("../../../core/weights/mmap.zig");
const schema = @import("schema.zig");

const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

extern "c" fn cblas_sgemm(
    order: c_int,
    transA: c_int,
    transB: c_int,
    M: c_int,
    N: c_int,
    K: c_int,
    alpha: f32,
    A: [*]const f32,
    lda: c_int,
    B: [*]const f32,
    ldb: c_int,
    beta: f32,
    C: [*]f32,
    ldc: c_int,
) void;

extern "c" fn erff(x: f32) f32;

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(val: f32) u16 {
    const u: u32 = @bitCast(val);
    if ((u & 0x7F80_0000) == 0x7F80_0000 and (u & 0x007F_FFFF) != 0) {
        return @truncate((u >> 16) | 0x0040);
    }
    const lsb = (u >> 16) & 1;
    return @truncate((u +% (0x7FFF + lsb)) >> 16);
}

inline fn geluExact(x: f32) f32 {
    return 0.5 * x * (1.0 + erff(x * 0.7071067811865475));
}

pub const HeadConfig = struct {
    hidden_size: u32 = 4096,
    width: u32 = 1024,
    routing_layers: u32 = 2,
    layers: u32 = 4,
    heads: u32 = 16,
    feedforward: u32 = 4096,
};

pub const LayerNormWeights = struct {
    weight: []f32,
    bias: []f32,

    fn deinit(self: *LayerNormWeights, allocator: Allocator) void {
        allocator.free(self.weight);
        allocator.free(self.bias);
    }
};

pub const MhaWeights = struct {
    in_proj_w: []f32, // [3 * width, width]
    in_proj_b: []f32, // [3 * width]
    out_proj_w: []f32, // [width, width]
    out_proj_b: []f32, // [width]

    fn deinit(self: *MhaWeights, allocator: Allocator) void {
        allocator.free(self.in_proj_w);
        allocator.free(self.in_proj_b);
        allocator.free(self.out_proj_w);
        allocator.free(self.out_proj_b);
    }
};

pub const EvidenceLayerWeights = struct {
    query_norm: LayerNormWeights,
    memory_norm: LayerNormWeights,
    attn: MhaWeights,
    ff_norm: LayerNormWeights,
    ff0_w: []f32, // [feedforward, width]
    ff0_b: []f32, // [feedforward]
    ff3_w: []f32, // [width, feedforward]
    ff3_b: []f32, // [width]

    fn deinit(self: *EvidenceLayerWeights, allocator: Allocator) void {
        self.query_norm.deinit(allocator);
        self.memory_norm.deinit(allocator);
        self.attn.deinit(allocator);
        self.ff_norm.deinit(allocator);
        allocator.free(self.ff0_w);
        allocator.free(self.ff0_b);
        allocator.free(self.ff3_w);
        allocator.free(self.ff3_b);
    }
};

pub const DecoderLayerWeights = struct {
    norm1: LayerNormWeights,
    self_attn: MhaWeights,
    norm2: LayerNormWeights,
    cross_attn: MhaWeights,
    norm3: LayerNormWeights,
    linear1_w: []f32, // [feedforward, width]
    linear1_b: []f32, // [feedforward]
    linear2_w: []f32, // [width, feedforward]
    linear2_b: []f32, // [width]

    fn deinit(self: *DecoderLayerWeights, allocator: Allocator) void {
        self.norm1.deinit(allocator);
        self.self_attn.deinit(allocator);
        self.norm2.deinit(allocator);
        self.cross_attn.deinit(allocator);
        self.norm3.deinit(allocator);
        allocator.free(self.linear1_w);
        allocator.free(self.linear1_b);
        allocator.free(self.linear2_w);
        allocator.free(self.linear2_b);
    }
};

pub const JointHead = struct {
    allocator: Allocator,
    cfg: HeadConfig,

    /// Raw BF16 byte offsets inside `joint_head.safetensors` so the Metal 4.0 GPU engine
    /// can zero-copy bind `hidden_norm` and `memory_projection` directly in the backbone pass.
    hidden_norm_w_off: usize = 0,
    hidden_norm_b_off: usize = 0,
    memory_proj_w_off: usize = 0,

    // FP32 host/AMX copies
    hidden_norm: LayerNormWeights,
    memory_proj_w: []f32, // [width, hidden_size] (also kept in FP32 for CPU reference / tests)
    question_proj_w: []f32, // [width, hidden_size]
    opt_question_proj_w: []f32, // [width, hidden_size]
    global_proj_w: []f32, // [width, hidden_size]
    opt_context_proj_w: []f32, // [width, hidden_size]
    opt_lexical_proj_w: []f32, // [width, hidden_size]
    type_embedding_w: []f32, // [3, width]

    evidence_layers: []EvidenceLayerWeights,
    option_summary_norm: LayerNormWeights,
    decoder_layers: []DecoderLayerWeights,
    field_norm: LayerNormWeights,
    option_norm: LayerNormWeights,

    res0_w: []f32, // [width, 4 * width]
    res0_b: []f32, // [width]
    res3_w: []f32, // [1, width]
    res3_b: f32,

    prior_logit_scale: f32,
    joint_logit_scale: f32,
    residual_gate: f32,

    pub fn loadFromModelDir(allocator: Allocator, model_dir: []const u8) !struct { head: JointHead, region: mmap.MmapRegion } {
        const cfg_path = try std.fs.path.join(allocator, &.{ model_dir, "joint_head_config.json" });
        defer allocator.free(cfg_path);
        const cfg_region = try mmap.MmapRegion.openReadOnly(cfg_path, .sequential);
        defer cfg_region.deinit();

        const parsed_cfg = try std.json.parseFromSlice(HeadConfig, allocator, cfg_region.bytes, .{
            .ignore_unknown_fields = true,
        });
        defer parsed_cfg.deinit();

        const st_path = try std.fs.path.join(allocator, &.{ model_dir, "joint_head.safetensors" });
        defer allocator.free(st_path);
        const st_region = try mmap.MmapRegion.openReadOnly(st_path, .willneed);
        errdefer st_region.deinit();

        const head = try initFromSafetensorsBytes(allocator, parsed_cfg.value, st_region.bytes);
        return .{ .head = head, .region = st_region };
    }

    pub fn initFromSafetensorsBytes(allocator: Allocator, cfg: HeadConfig, st_bytes: []const u8) !JointHead {
        if (cfg.width == 0 or cfg.heads == 0 or (cfg.width % cfg.heads) != 0) return error.InvalidHeadConfig;
        var st = try safetensors.SafetensorsView.parse(allocator, st_bytes);
        defer st.deinit(allocator);

        const H: usize = cfg.hidden_size;
        const W: usize = cfg.width;
        const FF: usize = cfg.feedforward;

        const base_addr = @intFromPtr(st_bytes.ptr);
        const hn_w_tv = st.get("hidden_norm.weight") orelse return error.MissingHeadTensor;
        const hn_b_tv = st.get("hidden_norm.bias") orelse return error.MissingHeadTensor;
        const mp_w_tv = st.get("memory_projection.weight") orelse return error.MissingHeadTensor;

        var hidden_norm = try loadLayerNorm(allocator, &st, "hidden_norm", H);
        errdefer hidden_norm.deinit(allocator);

        const memory_proj_w = try unpackTensorF32(allocator, &st, "memory_projection.weight", &.{ W, H });
        errdefer allocator.free(memory_proj_w);
        const question_proj_w = try unpackTensorF32(allocator, &st, "question_projection.weight", &.{ W, H });
        errdefer allocator.free(question_proj_w);
        const opt_question_proj_w = try unpackTensorF32(allocator, &st, "option_question_projection.weight", &.{ W, H });
        errdefer allocator.free(opt_question_proj_w);
        const global_proj_w = try unpackTensorF32(allocator, &st, "global_projection.weight", &.{ W, H });
        errdefer allocator.free(global_proj_w);
        const opt_context_proj_w = try unpackTensorF32(allocator, &st, "option_context_projection.weight", &.{ W, H });
        errdefer allocator.free(opt_context_proj_w);
        const opt_lexical_proj_w = try unpackTensorF32(allocator, &st, "option_lexical_projection.weight", &.{ W, H });
        errdefer allocator.free(opt_lexical_proj_w);
        const type_embedding_w = try unpackTensorF32(allocator, &st, "type_embedding.weight", &.{ 3, W });
        errdefer allocator.free(type_embedding_w);

        var ev_layers = try allocator.alloc(EvidenceLayerWeights, cfg.routing_layers);
        var built_ev: usize = 0;
        errdefer {
            for (ev_layers[0..built_ev]) |*el| el.deinit(allocator);
            allocator.free(ev_layers);
        }
        var name_buf: [128]u8 = undefined;
        for (0..cfg.routing_layers) |li| {
            const pfx = std.fmt.bufPrint(&name_buf, "evidence_layers.{d}", .{li}) catch unreachable;
            ev_layers[li] = try loadEvidenceLayer(allocator, &st, pfx, W, FF);
            built_ev += 1;
        }

        var option_summary_norm = try loadLayerNorm(allocator, &st, "option_summary_norm", W);
        errdefer option_summary_norm.deinit(allocator);

        var dec_layers = try allocator.alloc(DecoderLayerWeights, cfg.layers);
        var built_dec: usize = 0;
        errdefer {
            for (dec_layers[0..built_dec]) |*dl| dl.deinit(allocator);
            allocator.free(dec_layers);
        }
        for (0..cfg.layers) |li| {
            const pfx = std.fmt.bufPrint(&name_buf, "layers.{d}", .{li}) catch unreachable;
            dec_layers[li] = try loadDecoderLayer(allocator, &st, pfx, W, FF);
            built_dec += 1;
        }

        var field_norm = try loadLayerNorm(allocator, &st, "field_norm", W);
        errdefer field_norm.deinit(allocator);
        var option_norm = try loadLayerNorm(allocator, &st, "option_norm", W);
        errdefer option_norm.deinit(allocator);

        const res0_w = try unpackTensorF32(allocator, &st, "residual_scorer.0.weight", &.{ W, 4 * W });
        errdefer allocator.free(res0_w);
        const res0_b = try unpackTensorF32(allocator, &st, "residual_scorer.0.bias", &.{W});
        errdefer allocator.free(res0_b);
        const res3_w = try unpackTensorF32(allocator, &st, "residual_scorer.3.weight", &.{ 1, W });
        errdefer allocator.free(res3_w);
        const res3_b_arr = try unpackTensorF32(allocator, &st, "residual_scorer.3.bias", &.{1});
        defer allocator.free(res3_b_arr);

        const prior_logit_scale = try unpackScalarF32(&st, "prior_logit_scale");
        const joint_logit_scale = try unpackScalarF32(&st, "joint_logit_scale");
        const residual_gate = try unpackScalarF32(&st, "residual_gate");

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .hidden_norm_w_off = @intFromPtr(hn_w_tv.data.ptr) - base_addr,
            .hidden_norm_b_off = @intFromPtr(hn_b_tv.data.ptr) - base_addr,
            .memory_proj_w_off = @intFromPtr(mp_w_tv.data.ptr) - base_addr,
            .hidden_norm = hidden_norm,
            .memory_proj_w = memory_proj_w,
            .question_proj_w = question_proj_w,
            .opt_question_proj_w = opt_question_proj_w,
            .global_proj_w = global_proj_w,
            .opt_context_proj_w = opt_context_proj_w,
            .opt_lexical_proj_w = opt_lexical_proj_w,
            .type_embedding_w = type_embedding_w,
            .evidence_layers = ev_layers,
            .option_summary_norm = option_summary_norm,
            .decoder_layers = dec_layers,
            .field_norm = field_norm,
            .option_norm = option_norm,
            .res0_w = res0_w,
            .res0_b = res0_b,
            .res3_w = res3_w,
            .res3_b = res3_b_arr[0],
            .prior_logit_scale = prior_logit_scale,
            .joint_logit_scale = joint_logit_scale,
            .residual_gate = residual_gate,
        };
    }

    pub fn deinit(self: *JointHead) void {
        const a = self.allocator;
        self.hidden_norm.deinit(a);
        a.free(self.memory_proj_w);
        a.free(self.question_proj_w);
        a.free(self.opt_question_proj_w);
        a.free(self.global_proj_w);
        a.free(self.opt_context_proj_w);
        a.free(self.opt_lexical_proj_w);
        a.free(self.type_embedding_w);
        for (self.evidence_layers) |*el| el.deinit(a);
        a.free(self.evidence_layers);
        self.option_summary_norm.deinit(a);
        for (self.decoder_layers) |*dl| dl.deinit(a);
        a.free(self.decoder_layers);
        self.field_norm.deinit(a);
        self.option_norm.deinit(a);
        a.free(self.res0_w);
        a.free(self.res0_b);
        a.free(self.res3_w);
        self.* = undefined;
    }

    /// CPU/AMX helper that computes `hidden_norm` + `memory_projection` when testing `JointHead` standalone.
    pub fn evaluateFromRawHidden(
        self: *const JointHead,
        arena: Allocator,
        last_hidden_f32: []const f32,
        lm_head_bf16: []const u16,
        rec: *const schema.EncodedRecord,
    ) ![][]f32 {
        const T = rec.input_ids.len;
        const H: usize = self.cfg.hidden_size;
        const W: usize = self.cfg.width;
        std.debug.assert(last_hidden_f32.len == T * H);

        const seq_hidden = try arena.alloc(f32, T * H);
        applyLayerNormRows(last_hidden_f32, seq_hidden, T, H, self.hidden_norm, 1e-5);

        const memory = try arena.alloc(f32, T * W);
        linearNoBias(seq_hidden, self.memory_proj_w, memory, T, W, H, 0.0);

        return self.evaluateFromProjected(arena, seq_hidden, memory, lm_head_bf16, rec);
    }

    /// Evaluates `JointSchemaHead` from GPU-computed `sequence_hidden [T, hidden_size]` (post-`hidden_norm`)
    /// and `memory [T, width]` (post-`memory_projection`), returning one `[]f32` logit slice per question.
    pub fn evaluateFromProjected(
        self: *const JointHead,
        arena: Allocator,
        sequence_hidden: []const f32,
        memory: []const f32,
        lm_head_bf16: []const u16,
        rec: *const schema.EncodedRecord,
    ) ![][]f32 {
        const T = rec.input_ids.len;
        const Q = rec.questions.len;
        const H: usize = self.cfg.hidden_size;
        const W: usize = self.cfg.width;
        const FF: usize = self.cfg.feedforward;
        const n_heads: usize = self.cfg.heads;

        if (T == 0 or Q == 0) return error.EmptyEncodedRecord;
        std.debug.assert(sequence_hidden.len >= T * H);
        std.debug.assert(memory.len >= T * W);

        var total_options: usize = 0;
        for (rec.questions) |eq| total_options += eq.option_spans.len;
        if (total_options == 0) return error.EmptyOptions;

        const global_vector = sequence_hidden[(T - 1) * H .. T * H];

        // 1. Mean-pool `question_vectors [Q, H]`, `option_contexts [O_total, H]`, `lexical_options [O_total, H]`
        const question_vectors = try arena.alloc(f32, Q * H);
        const option_contexts = try arena.alloc(f32, total_options * H);
        const lexical_options = try arena.alloc(f32, total_options * H);

        var opt_cursor: usize = 0;
        for (rec.questions, 0..) |eq, qi| {
            meanSpanHidden(sequence_hidden, H, eq.question_span, question_vectors[qi * H .. (qi + 1) * H]);
            for (eq.option_spans) |osp| {
                meanSpanHidden(sequence_hidden, H, osp, option_contexts[opt_cursor * H .. (opt_cursor + 1) * H]);
                meanSpanLexicalBf16(
                    lm_head_bf16,
                    H,
                    rec.input_ids[osp.start..osp.end],
                    lexical_options[opt_cursor * H .. (opt_cursor + 1) * H],
                );
                opt_cursor += 1;
            }
        }

        // 2. Build `routed_options [O_total, W]`
        const routed_options = try arena.alloc(f32, total_options * W);
        linearNoBias(option_contexts, self.opt_context_proj_w, routed_options, total_options, W, H, 0.0);
        linearNoBias(lexical_options, self.opt_lexical_proj_w, routed_options, total_options, W, H, 1.0);

        const q_opt_proj = try arena.alloc(f32, Q * W);
        linearNoBias(question_vectors, self.opt_question_proj_w, q_opt_proj, Q, W, H, 0.0);
        opt_cursor = 0;
        for (rec.questions, 0..) |eq, qi| {
            const qrow = q_opt_proj[qi * W .. (qi + 1) * W];
            for (0..eq.option_spans.len) |_| {
                const dst = routed_options[opt_cursor * W .. (opt_cursor + 1) * W];
                for (dst, qrow) |*d, qv| d.* += qv;
                opt_cursor += 1;
            }
        }

        // Scratch buffers for EvidenceRoutingLayers & TransformerDecoderLayers
        const max_rows = @max(total_options, Q);
        const norm_q_buf = try arena.alloc(f32, max_rows * W);
        const norm_m_buf = try arena.alloc(f32, T * W);
        const q_proj_buf = try arena.alloc(f32, max_rows * W);
        const kv_proj_buf = try arena.alloc(f32, @max(T, Q) * 2 * W);
        const scores_buf = try arena.alloc(f32, max_rows * @max(T, Q));
        const attn_cat_buf = try arena.alloc(f32, max_rows * W);
        const attn_out_buf = try arena.alloc(f32, max_rows * W);
        const ff_hid_buf = try arena.alloc(f32, max_rows * FF);

        // 3. `2 × EvidenceRoutingLayer`
        for (self.evidence_layers) |ev| {
            const nq = norm_q_buf[0 .. total_options * W];
            const nm = norm_m_buf[0 .. T * W];
            applyLayerNormRows(routed_options, nq, total_options, W, ev.query_norm, 1e-5);
            applyLayerNormRows(memory[0 .. T * W], nm, T, W, ev.memory_norm, 1e-5);

            multiheadAttention(
                nq,
                nm,
                total_options,
                T,
                W,
                n_heads,
                ev.attn,
                q_proj_buf[0 .. total_options * W],
                kv_proj_buf[0 .. T * 2 * W],
                scores_buf[0 .. total_options * T],
                attn_cat_buf[0 .. total_options * W],
                attn_out_buf[0 .. total_options * W],
            );
            for (routed_options, attn_out_buf[0 .. total_options * W]) |*d, a| d.* += a;

            applyLayerNormRows(routed_options, nq, total_options, W, ev.ff_norm, 1e-5);
            const ff_h = ff_hid_buf[0 .. total_options * FF];
            linearBiasGelu(nq, ev.ff0_w, ev.ff0_b, ff_h, total_options, FF, W);
            linearBiasAddResidual(ff_h, ev.ff3_w, ev.ff3_b, routed_options, total_options, W, FF);
        }

        // 4. Attention-weighted `option_summaries` & initial `fields [Q, W]`
        const base_fields = try arena.alloc(f32, Q * W);
        linearNoBias(question_vectors, self.question_proj_w, base_fields, Q, W, H, 0.0);

        const option_summaries = try arena.alloc(f32, Q * W);
        const inv_sqrt_w: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(W)));
        opt_cursor = 0;
        for (rec.questions, 0..) |eq, qi| {
            const n_opt = eq.option_spans.len;
            const field = base_fields[qi * W .. (qi + 1) * W];
            const opts = routed_options[opt_cursor * W .. (opt_cursor + n_opt) * W];
            const r_scores = scores_buf[0..n_opt];

            var max_s: f32 = -std.math.inf(f32);
            for (0..n_opt) |oi| {
                const s = dotF32(opts[oi * W .. (oi + 1) * W], field) * inv_sqrt_w;
                r_scores[oi] = s;
                if (s > max_s) max_s = s;
            }
            var sum_w: f32 = 0.0;
            for (r_scores) |*s| {
                s.* = @exp(s.* - max_s);
                sum_w += s.*;
            }
            const inv_sum = if (sum_w > 0.0) (1.0 / sum_w) else 0.0;

            const summary = option_summaries[qi * W .. (qi + 1) * W];
            @memset(summary, 0.0);
            for (0..n_opt) |oi| {
                const rw = r_scores[oi] * inv_sum;
                const orow = opts[oi * W .. (oi + 1) * W];
                for (summary, orow) |*dst, ov| dst.* = @mulAdd(f32, rw, ov, dst.*);
            }
            opt_cursor += n_opt;
        }

        const norm_summaries = try arena.alloc(f32, Q * W);
        applyLayerNormRows(option_summaries, norm_summaries, Q, W, self.option_summary_norm, 1e-5);

        const global_proj = try arena.alloc(f32, W);
        linearNoBias(global_vector, self.global_proj_w, global_proj, 1, W, H, 0.0);

        const fields = try arena.alloc(f32, Q * W);
        for (rec.questions, 0..) |eq, qi| {
            const t_idx: usize = @intFromEnum(eq.question_type);
            const t_emb = self.type_embedding_w[t_idx * W .. (t_idx + 1) * W];
            const dst = fields[qi * W .. (qi + 1) * W];
            const bf = base_fields[qi * W .. (qi + 1) * W];
            const ns = norm_summaries[qi * W .. (qi + 1) * W];
            for (0..W) |d| {
                dst[d] = bf[d] + ns[d] + global_proj[d] + t_emb[d];
            }
        }

        // 5. `4 × TransformerDecoderLayer(norm_first=True, activation="gelu")`
        for (self.decoder_layers) |dec| {
            const nq = norm_q_buf[0 .. Q * W];

            // Self-attention over `fields [Q, W]`
            applyLayerNormRows(fields, nq, Q, W, dec.norm1, 1e-5);
            multiheadAttention(
                nq,
                nq,
                Q,
                Q,
                W,
                n_heads,
                dec.self_attn,
                q_proj_buf[0 .. Q * W],
                kv_proj_buf[0 .. Q * 2 * W],
                scores_buf[0 .. Q * Q],
                attn_cat_buf[0 .. Q * W],
                attn_out_buf[0 .. Q * W],
            );
            for (fields, attn_out_buf[0 .. Q * W]) |*d, a| d.* += a;

            // Cross-attention into `memory [T, W]` (note: `TransformerDecoderLayer` does NOT re-norm `memory`)
            applyLayerNormRows(fields, nq, Q, W, dec.norm2, 1e-5);
            multiheadAttention(
                nq,
                memory[0 .. T * W],
                Q,
                T,
                W,
                n_heads,
                dec.cross_attn,
                q_proj_buf[0 .. Q * W],
                kv_proj_buf[0 .. T * 2 * W],
                scores_buf[0 .. Q * T],
                attn_cat_buf[0 .. Q * W],
                attn_out_buf[0 .. Q * W],
            );
            for (fields, attn_out_buf[0 .. Q * W]) |*d, a| d.* += a;

            // Feedforward
            applyLayerNormRows(fields, nq, Q, W, dec.norm3, 1e-5);
            const ff_h = ff_hid_buf[0 .. Q * FF];
            linearBiasGelu(nq, dec.linear1_w, dec.linear1_b, ff_h, Q, FF, W);
            linearBiasAddResidual(ff_h, dec.linear2_w, dec.linear2_b, fields, Q, W, FF);
        }
        applyLayerNormRows(fields, fields, Q, W, self.field_norm, 1e-5);

        // 6. Final option normalization, 4-way feature residual scorer, & lexical prior combination
        const normed_opts = try arena.alloc(f32, total_options * W);
        applyLayerNormRows(routed_options, normed_opts, total_options, W, self.option_norm, 1e-5);

        const features = try arena.alloc(f32, total_options * 4 * W);
        opt_cursor = 0;
        for (rec.questions, 0..) |eq, qi| {
            const f = fields[qi * W .. (qi + 1) * W];
            for (0..eq.option_spans.len) |_| {
                const o = normed_opts[opt_cursor * W .. (opt_cursor + 1) * W];
                const feat = features[opt_cursor * 4 * W .. (opt_cursor + 1) * 4 * W];
                @memcpy(feat[0..W], f);
                @memcpy(feat[W .. 2 * W], o);
                for (0..W) |d| {
                    feat[2 * W + d] = f[d] * o[d];
                    feat[3 * W + d] = @abs(f[d] - o[d]);
                }
                opt_cursor += 1;
            }
        }

        const res_hid = try arena.alloc(f32, total_options * W);
        linearBiasGelu(features, self.res0_w, self.res0_b, res_hid, total_options, W, 4 * W);

        const ln_100: f32 = @log(@as(f32, 100.0));
        const prior_scale: f32 = @exp(@min(self.prior_logit_scale, ln_100));
        const joint_scale: f32 = @exp(@min(self.joint_logit_scale, ln_100));
        const gate_sig: f32 = 1.0 / (1.0 + @exp(-self.residual_gate));

        const anchor_buf = try arena.alloc(f32, H);
        const lex_buf = try arena.alloc(f32, H);

        const out_logits = try arena.alloc([]f32, Q);
        opt_cursor = 0;
        for (rec.questions, 0..) |eq, qi| {
            const n_opt = eq.option_spans.len;
            const q_logits = try arena.alloc(f32, n_opt);
            out_logits[qi] = q_logits;

            const qvec = question_vectors[qi * H .. (qi + 1) * H];
            for (0..H) |d| anchor_buf[d] = qvec[d] + global_vector[d];
            l2NormalizeInPlace(anchor_buf, 1e-12);

            const f = fields[qi * W .. (qi + 1) * W];
            const f_norm = l2Norm(f);

            for (0..n_opt) |oi| {
                const flat = opt_cursor + oi;
                @memcpy(lex_buf, lexical_options[flat * H .. (flat + 1) * H]);
                l2NormalizeInPlace(lex_buf, 1e-12);
                const prior = prior_scale * dotF32(lex_buf, anchor_buf);

                const o = normed_opts[flat * W .. (flat + 1) * W];
                const denom = @max(f_norm * l2Norm(o), 1e-8);
                const cosine = dotF32(f, o) / denom;

                const residual = dotF32(res_hid[flat * W .. (flat + 1) * W], self.res3_w) + self.res3_b;
                const joint = joint_scale * cosine + residual;
                q_logits[oi] = prior + gate_sig * joint;
            }
            opt_cursor += n_opt;
        }

        return out_logits;
    }
};

fn dotF32(a: []const f32, b: []const f32) f32 {
    std.debug.assert(a.len == b.len);
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var i: usize = 0;
    while (i + 4 <= a.len) : (i += 4) {
        acc0 = @mulAdd(f32, a[i], b[i], acc0);
        acc1 = @mulAdd(f32, a[i + 1], b[i + 1], acc1);
        acc2 = @mulAdd(f32, a[i + 2], b[i + 2], acc2);
        acc3 = @mulAdd(f32, a[i + 3], b[i + 3], acc3);
    }
    var sum = (acc0 + acc1) + (acc2 + acc3);
    while (i < a.len) : (i += 1) {
        sum = @mulAdd(f32, a[i], b[i], sum);
    }
    return sum;
}

fn l2Norm(v: []const f32) f32 {
    return @sqrt(dotF32(v, v));
}

fn l2NormalizeInPlace(v: []f32, eps: f32) void {
    const inv = 1.0 / @max(l2Norm(v), eps);
    for (v) |*x| x.* *= inv;
}

fn meanSpanHidden(seq_hidden: []const f32, H: usize, span: schema.TokenSpan, out: []f32) void {
    @memset(out, 0.0);
    const count = span.end - span.start;
    if (count == 0) return;
    var t: usize = span.start;
    while (t < span.end) : (t += 1) {
        const row = seq_hidden[t * H .. (t + 1) * H];
        for (out, row) |*d, v| d.* += v;
    }
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(count));
    for (out) |*d| d.* *= inv;
}

fn meanSpanLexicalBf16(lm_head_bf16: []const u16, H: usize, tok_ids: []const u32, out: []f32) void {
    @memset(out, 0.0);
    if (tok_ids.len == 0) return;
    const vocab_rows = lm_head_bf16.len / H;
    for (tok_ids) |tid| {
        if (tid >= vocab_rows) continue;
        const row = lm_head_bf16[@as(usize, tid) * H .. (@as(usize, tid) + 1) * H];
        for (out, row) |*d, bits| d.* += bf16ToF32(bits);
    }
    const inv: f32 = 1.0 / @as(f32, @floatFromInt(tok_ids.len));
    for (out) |*d| d.* *= inv;
}

fn applyLayerNormRows(
    x_in: []const f32,
    y_out: []f32,
    rows: usize,
    dim: usize,
    ln: LayerNormWeights,
    eps: f32,
) void {
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(dim));
    for (0..rows) |r| {
        const xr = x_in[r * dim .. (r + 1) * dim];
        const yr = y_out[r * dim .. (r + 1) * dim];
        var sum: f32 = 0.0;
        for (xr) |v| sum += v;
        const mean = sum * inv_d;
        var var_sq: f32 = 0.0;
        for (xr) |v| {
            const diff = v - mean;
            var_sq = @mulAdd(f32, diff, diff, var_sq);
        }
        const inv_std = 1.0 / @sqrt(var_sq * inv_d + eps);
        for (0..dim) |d| {
            yr[d] = (xr[d] - mean) * inv_std * ln.weight[d] + ln.bias[d];
        }
    }
}

fn linearNoBias(
    a: []const f32,
    w: []const f32,
    c_out: []f32,
    M: usize,
    N: usize,
    K: usize,
    beta: f32,
) void {
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        @intCast(M),
        @intCast(N),
        @intCast(K),
        1.0,
        a.ptr,
        @intCast(K),
        w.ptr,
        @intCast(K),
        beta,
        c_out.ptr,
        @intCast(N),
    );
}

fn linearBiasGelu(
    a: []const f32,
    w: []const f32,
    b: []const f32,
    c_out: []f32,
    M: usize,
    N: usize,
    K: usize,
) void {
    linearNoBias(a, w, c_out, M, N, K, 0.0);
    for (0..M) |r| {
        const row = c_out[r * N .. (r + 1) * N];
        for (row, b) |*v, bv| v.* = geluExact(v.* + bv);
    }
}

fn linearBiasAddResidual(
    a: []const f32,
    w: []const f32,
    b: []const f32,
    c_res: []f32,
    M: usize,
    N: usize,
    K: usize,
) void {
    linearNoBias(a, w, c_res, M, N, K, 1.0);
    for (0..M) |r| {
        const row = c_res[r * N .. (r + 1) * N];
        for (row, b) |*v, bv| v.* += bv;
    }
}

fn multiheadAttention(
    q_in: []const f32, // [Q_len, W]
    kv_in: []const f32, // [KV_len, W]
    q_len: usize,
    kv_len: usize,
    width: usize,
    n_heads: usize,
    mha: MhaWeights,
    q_proj: []f32, // [Q_len, W]
    kv_proj: []f32, // [KV_len, 2 * W]
    scores: []f32, // [Q_len, KV_len]
    attn_cat: []f32, // [Q_len, W]
    attn_out: []f32, // [Q_len, W]
) void {
    const hd = width / n_heads;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // Project Q [q_len, W] and KV [kv_len, 2*W]
    linearNoBias(q_in, mha.in_proj_w[0 .. width * width], q_proj, q_len, width, width, 0.0);
    for (0..q_len) |r| {
        const row = q_proj[r * width .. (r + 1) * width];
        for (row, mha.in_proj_b[0..width]) |*v, bv| v.* += bv;
    }

    linearNoBias(kv_in, mha.in_proj_w[width * width .. 3 * width * width], kv_proj, kv_len, 2 * width, width, 0.0);
    const kv_b = mha.in_proj_b[width .. 3 * width];
    for (0..kv_len) |r| {
        const row = kv_proj[r * 2 * width .. (r + 1) * 2 * width];
        for (row, kv_b) |*v, bv| v.* += bv;
    }

    // Strided per-head `cblas_sgemm` (zero transpose copies!)
    for (0..n_heads) |h| {
        const q_h = q_proj.ptr + h * hd;
        const k_h = kv_proj.ptr + h * hd;
        const v_h = kv_proj.ptr + width + h * hd;
        const o_h = attn_cat.ptr + h * hd;

        // scores [q_len, kv_len] = scale * Q_h @ K_h^T
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            @intCast(q_len),
            @intCast(kv_len),
            @intCast(hd),
            scale,
            q_h,
            @intCast(width),
            k_h,
            @intCast(2 * width),
            0.0,
            scores.ptr,
            @intCast(kv_len),
        );

        // Row-wise softmax over `kv_len`
        for (0..q_len) |r| {
            const srow = scores[r * kv_len .. (r + 1) * kv_len];
            var max_s = srow[0];
            for (srow[1..]) |sv| {
                if (sv > max_s) max_s = sv;
            }
            var sum_e: f32 = 0.0;
            for (srow) |*sv| {
                sv.* = @exp(sv.* - max_s);
                sum_e += sv.*;
            }
            const inv = if (sum_e > 0.0) (1.0 / sum_e) else 0.0;
            for (srow) |*sv| sv.* *= inv;
        }

        // Out_h [q_len, hd] = scores [q_len, kv_len] @ V_h [kv_len, hd]
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasNoTrans,
            @intCast(q_len),
            @intCast(hd),
            @intCast(kv_len),
            1.0,
            scores.ptr,
            @intCast(kv_len),
            v_h,
            @intCast(2 * width),
            0.0,
            o_h,
            @intCast(width),
        );
    }

    // Final `out_proj`
    linearNoBias(attn_cat, mha.out_proj_w, attn_out, q_len, width, width, 0.0);
    for (0..q_len) |r| {
        const row = attn_out[r * width .. (r + 1) * width];
        for (row, mha.out_proj_b) |*v, bv| v.* += bv;
    }
}

fn unpackScalarF32(st: *const safetensors.SafetensorsView, name: []const u8) !f32 {
    const tv = st.get(name) orelse return error.MissingHeadTensor;
    if (tv.numel() != 1) return error.HeadTensorShapeMismatch;
    return switch (tv.dtype) {
        .BF16 => bf16ToF32(std.mem.readInt(u16, tv.data[0..2], .little)),
        .F32 => @bitCast(std.mem.readInt(u32, tv.data[0..4], .little)),
        else => error.UnsupportedHeadDType,
    };
}

fn unpackTensorF32(
    allocator: Allocator,
    st: *const safetensors.SafetensorsView,
    name: []const u8,
    expected_shape: []const usize,
) ![]f32 {
    const tv = st.get(name) orelse return error.MissingHeadTensor;
    if (tv.ndim != expected_shape.len) return error.HeadTensorShapeMismatch;
    for (expected_shape, 0..) |dim, idx| {
        if (tv.shape[idx] != dim) return error.HeadTensorShapeMismatch;
    }
    const n = tv.numel();
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (tv.dtype) {
        .BF16 => {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                const bits = std.mem.readInt(u16, tv.data[i * 2 ..][0..2], .little);
                out[i] = bf16ToF32(bits);
            }
        },
        .F32 => {
            var i: usize = 0;
            while (i < n) : (i += 1) {
                out[i] = @bitCast(std.mem.readInt(u32, tv.data[i * 4 ..][0..4], .little));
            }
        },
        else => return error.UnsupportedHeadDType,
    }
    return out;
}

fn loadLayerNorm(
    allocator: Allocator,
    st: *const safetensors.SafetensorsView,
    prefix: []const u8,
    dim: usize,
) !LayerNormWeights {
    var buf: [160]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
    const w = try unpackTensorF32(allocator, st, w_name, &.{dim});
    errdefer allocator.free(w);
    const b_name = try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix});
    const b = try unpackTensorF32(allocator, st, b_name, &.{dim});
    return .{ .weight = w, .bias = b };
}

fn loadMha(
    allocator: Allocator,
    st: *const safetensors.SafetensorsView,
    prefix: []const u8,
    width: usize,
) !MhaWeights {
    var buf: [160]u8 = undefined;
    const iw_name = try std.fmt.bufPrint(&buf, "{s}.in_proj_weight", .{prefix});
    const iw = try unpackTensorF32(allocator, st, iw_name, &.{ 3 * width, width });
    errdefer allocator.free(iw);
    const ib_name = try std.fmt.bufPrint(&buf, "{s}.in_proj_bias", .{prefix});
    const ib = try unpackTensorF32(allocator, st, ib_name, &.{3 * width});
    errdefer allocator.free(ib);
    const ow_name = try std.fmt.bufPrint(&buf, "{s}.out_proj.weight", .{prefix});
    const ow = try unpackTensorF32(allocator, st, ow_name, &.{ width, width });
    errdefer allocator.free(ow);
    const ob_name = try std.fmt.bufPrint(&buf, "{s}.out_proj.bias", .{prefix});
    const ob = try unpackTensorF32(allocator, st, ob_name, &.{width});
    return .{ .in_proj_w = iw, .in_proj_b = ib, .out_proj_w = ow, .out_proj_b = ob };
}

fn loadEvidenceLayer(
    allocator: Allocator,
    st: *const safetensors.SafetensorsView,
    prefix: []const u8,
    width: usize,
    ff: usize,
) !EvidenceLayerWeights {
    var buf: [160]u8 = undefined;
    var qn = try loadLayerNorm(allocator, st, try std.fmt.bufPrint(&buf, "{s}.query_norm", .{prefix}), width);
    errdefer qn.deinit(allocator);
    var mn = try loadLayerNorm(allocator, st, try std.fmt.bufPrint(&buf, "{s}.memory_norm", .{prefix}), width);
    errdefer mn.deinit(allocator);
    var attn = try loadMha(allocator, st, try std.fmt.bufPrint(&buf, "{s}.attention", .{prefix}), width);
    errdefer attn.deinit(allocator);
    var ffn = try loadLayerNorm(allocator, st, try std.fmt.bufPrint(&buf, "{s}.feedforward_norm", .{prefix}), width);
    errdefer ffn.deinit(allocator);
    const ff0_w = try unpackTensorF32(allocator, st, try std.fmt.bufPrint(&buf, "{s}.feedforward.0.weight", .{prefix}), &.{ ff, width });
    errdefer allocator.free(ff0_w);
    const ff0_b = try unpackTensorF32(allocator, st, try std.fmt.bufPrint(&buf, "{s}.feedforward.0.bias", .{prefix}), &.{ff});
    errdefer allocator.free(ff0_b);
    const ff3_w = try unpackTensorF32(allocator, st, try std.fmt.bufPrint(&buf, "{s}.feedforward.3.weight", .{prefix}), &.{ width, ff });
    errdefer allocator.free(ff3_w);
    const ff3_b = try unpackTensorF32(allocator, st, try std.fmt.bufPrint(&buf, "{s}.feedforward.3.bias", .{prefix}), &.{width});
    return .{
        .query_norm = qn,
        .memory_norm = mn,
        .attn = attn,
        .ff_norm = ffn,
        .ff0_w = ff0_w,
        .ff0_b = ff0_b,
        .ff3_w = ff3_w,
        .ff3_b = ff3_b,
    };
}

fn loadDecoderLayer(
    allocator: Allocator,
    st: *const safetensors.SafetensorsView,
    prefix: []const u8,
    width: usize,
    ff: usize,
) !DecoderLayerWeights {
    var buf: [160]u8 = undefined;
    var n1 = try loadLayerNorm(allocator, st, try std.fmt.bufPrint(&buf, "{s}.norm1", .{prefix}), width);
    errdefer n1.deinit(allocator);
    var sa = try loadMha(allocator, st, try std.fmt.bufPrint(&buf, "{s}.self_attn", .{prefix}), width);
    errdefer sa.deinit(allocator);
    var n2 = try loadLayerNorm(allocator, st, try std.fmt.bufPrint(&buf, "{s}.norm2", .{prefix}), width);
    errdefer n2.deinit(allocator);
    var ca = try loadMha(allocator, st, try std.fmt.bufPrint(&buf, "{s}.multihead_attn", .{prefix}), width);
    errdefer ca.deinit(allocator);
    var n3 = try loadLayerNorm(allocator, st, try std.fmt.bufPrint(&buf, "{s}.norm3", .{prefix}), width);
    errdefer n3.deinit(allocator);
    const l1_w = try unpackTensorF32(allocator, st, try std.fmt.bufPrint(&buf, "{s}.linear1.weight", .{prefix}), &.{ ff, width });
    errdefer allocator.free(l1_w);
    const l1_b = try unpackTensorF32(allocator, st, try std.fmt.bufPrint(&buf, "{s}.linear1.bias", .{prefix}), &.{ff});
    errdefer allocator.free(l1_b);
    const l2_w = try unpackTensorF32(allocator, st, try std.fmt.bufPrint(&buf, "{s}.linear2.weight", .{prefix}), &.{ width, ff });
    errdefer allocator.free(l2_w);
    const l2_b = try unpackTensorF32(allocator, st, try std.fmt.bufPrint(&buf, "{s}.linear2.bias", .{prefix}), &.{width});
    return .{
        .norm1 = n1,
        .self_attn = sa,
        .norm2 = n2,
        .cross_attn = ca,
        .norm3 = n3,
        .linear1_w = l1_w,
        .linear1_b = l1_b,
        .linear2_w = l2_w,
        .linear2_b = l2_b,
    };
}
