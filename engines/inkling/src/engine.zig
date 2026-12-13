const std = @import("std");
const specs = @import("specs.zig");
const weights_mod = @import("weights.zig");
const dspark_mod = @import("dspark.zig");
const tok_mod = @import("tokenizer.zig");
const srv_mod = @import("server.zig");
const st_mod = @import("safetensors.zig");
pub const prefix_cache_mod = @import("prefix_cache.zig");
pub const PrefixStateCache = prefix_cache_mod.PrefixStateCache;

pub const Arch = specs.Arch;
pub const QuantMode = specs.QuantMode;
pub const KvCacheMode = specs.KvCacheMode;
pub const BufRef = specs.BufRef;
pub const QuantLinearRef = specs.QuantLinearRef;
pub const ExpertProjRef = specs.ExpertProjRef;
pub const ModelWeights = weights_mod.ModelWeights;
pub const LayerWeights = weights_mod.LayerWeights;
pub const DSparkWeights = weights_mod.DSparkWeights;
pub const DepthController = dspark_mod.DepthController;
pub const Tokenizer = tok_mod.Tokenizer;
pub const SpecialTokens = tok_mod.SpecialTokens;
pub const c = weights_mod.c;

extern "c" fn _NSGetExecutablePath(buf: [*]u8, bufsize: *u32) c_int;

// ============================================================================
// Exact C-ABI Kernel Parameter Structs (`src/kernel_abi.h` + `shaders/inkmax.metal`)
// ============================================================================

pub const InkEmbedParams = extern struct {
    L: u32,
    hidden: u32 = Arch.hidden_size,
    eps: f32 = Arch.rms_eps,
    _pad: u32 = 0,
};

pub const InkGemmParams = extern struct {
    rows: u32,
    out_dim: u32,
    in_dim: u32,
    mode: u32,
};

pub const InkAttnResParams = extern struct {
    rows: u32,
    hidden: u32 = Arch.hidden_size,
    n_blocks: u32,
    n_queries: u32,
    scale: f32 = Arch.attn_res_scale,
    block_stride: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const InkLoopGateParams = extern struct {
    rows: u32,
    hidden: u32 = Arch.hidden_size,
    rank: u32 = Arch.loop_gate_rank,
    count: u32,
    msg_offset: u32,
    ctrl_offset: u32,
    eps: f32 = Arch.rms_eps,
    _pad0: u32 = 0, // 1 = x_in is shared [L, 1, 2304], 0 = [L, count, 2304]
};

pub const InkRmsNormParams = extern struct {
    rows: u32,
    dim: u32 = Arch.hidden_size,
    eps: f32 = Arch.rms_eps,
    input_is_f32: u32,
    in_stride: u32 = 0,
    in_offset: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const InkConvParams = extern struct {
    rows: u32,
    channels: u32,
    scale: f32,
    has_residual: u32,
    out_is_f32: u32,
    save_window: u32,
    n_heads: u32 = Arch.n_kv_heads,
    in_stride: u32 = 0,
    in_offset: u32 = 0,
    dyn_offset: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const InkDualKvConvParams = extern struct {
    rows: u32,
    is_dynamic: u32,
    save_window: u32,
    in_stride: u32,
    k_in_offset: u32,
    v_in_offset: u32,
    scale: f32,
    _pad: u32 = 0,
};

pub const InkFusedQkvGemmParams = extern struct {
    rows: u32,
    variant: u32, // 1 = looped sliding, 0 = full attention
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const InkBatchedRollbackParams = extern struct {
    keep_offset: u32,
    window_rows: u32 = StateArena.max_verify_rows + 3,
    kv_channels: u32 = Arch.dkv,
    hidden_channels: u32 = Arch.hidden_size,
};

pub const InkQkvPrepParams = extern struct {
    rows: u32,
    pos_offset: u32,
    is_sliding: u32,
    qk_clip: f32 = Arch.qk_l2_clip,
    r_clip: f32 = Arch.rel_l2_clip,
    log_floor: f32 = Arch.log_scaling_n_floor,
    log_alpha: f32 = Arch.log_scaling_alpha,
    q_in_stride: u32,
    r_in_offset: u32,
    kv_cap: u32,
    kv_write_pos: u32,
    kv_mode: u32,
};

pub const InkAttnParams = extern struct {
    rows: u32,
    total_seq: u32,
    kv_cap: u32,
    is_sliding: u32,
    scale: f32 = Arch.attn_scale,
    gate_stride: u32,
    gate_offset: u32,
    sink_offset: u32,
    kv_mode: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const InkMoeParams = extern struct {
    rows: u32,
    hidden: u32 = Arch.hidden_size,
    inter: u32 = Arch.intermediate_size,
    n_experts: u32 = Arch.n_experts,
    top_k: u32 = Arch.top_k,
    mode: u32,
    route_scale: f32 = Arch.route_scale,
    gate_cap: f32 = Arch.mlp_gate_softcap,
    up_cap: f32 = Arch.mlp_up_softcap,
    _pad0: u32 = 1, // CRITICAL: weights.zig pre-divides global_scale by 2688.0!
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const InkLogitParams = extern struct {
    rows: u32,
    vocab_size: u32 = Arch.vocab_size,
    unpadded_vocab: u32 = Arch.unpadded_vocab_size,
    softcap: f32 = Arch.final_logit_softcap,
};

pub const InkTapStoreParams = extern struct {
    rows: u32,
    hidden: u32 = Arch.hidden_size,
    tap_idx: u32,
    n_taps: u32 = 4,
};

pub const InkConcat2dParams = extern struct {
    rows: u32,
    cols_a: u32,
    cols_b: u32,
    _pad: u32 = 0,
};

pub const InkDsparkMixParams = extern struct {
    rows: u32,
    hidden: u32 = Arch.hidden_size,
    eps: f32 = Arch.rms_eps,
    n_taps: u32 = 4,
};

pub const InkRopeParams = extern struct {
    rows: u32,
    n_heads: u32,
    pos_offset: u32,
    eps: f32 = Arch.rms_eps,
    theta: f32 = Arch.dspark_rope_theta,
    apply_norm: u32,
    out_cap: u32 = 0,
    ring_write_pos: u32 = 0,
};

pub const InkSwigluParams = extern struct {
    rows: u32,
    dim: u32,
    gate_stride: u32 = 0,
    up_offset: u32 = 0,
};

pub const InkDsparkEmbedParams = extern struct {
    block_size: u32 = Arch.dspark_block_size,
    hidden: u32 = Arch.hidden_size,
    eps: f32 = Arch.rms_eps,
    _pad: u32 = 0,
};

pub const InkDsparkKvCopyParams = extern struct {
    rows: u32,
    row_elems: u32 = Arch.dkv,
    ring_cap: u32,
    ring_write_pos: u32,
};

pub const InkDsparkAttnParams = extern struct {
    block_rows: u32 = Arch.dspark_block_size,
    ctx_total: u32,
    ctx_window: u32 = Arch.dspark_window - 1, // 1023
    ctx_cap: u32,
    scale: f32 = Arch.attn_scale,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const InkMarkovParams = extern struct {
    step: u32,
    hidden: u32 = Arch.hidden_size,
    rank: u32 = Arch.dspark_markov_rank,
    draft_vocab: u32,
    full_vocab: u32 = Arch.vocab_size,
    unpadded_vocab: u32 = Arch.unpadded_vocab_size,
    rnn_mode: u32,
    fold_mode: u32,
    use_vocab_map: u32,
    base_is_pruned: u32,
    softcap: f32 = Arch.final_logit_softcap,
    num_score_tgs: u32,
};

// ============================================================================
// Engine Configuration & Pipeline Handles
// ============================================================================

pub const EngineConfig = struct {
    max_context: u32 = 32768,
    kv_mode: KvCacheMode = .bf16,
    load_dspark: bool = true,
    use_mmap_cache: bool = true,
    num_load_threads: usize = 16,
    /// Draft depth: null = adaptive DepthController, 0 = plain L=1 decode, 1..7 = fixed DSpark depth.
    fixed_draft_depth: ?u32 = null,
    max_draft_depth: u32 = Arch.dspark_max_drafts,
    /// If true, uses fast Q4 draft_lm_head (~0.33ms); if false, uses Q8 target lm_head (~0.9ms).
    use_fast_q4_draft_head: bool = true,
    /// Minimum batch rows to engage matrix-unit Flash Banded Prefill (BF16/Q8/Q4 KV).
    flash_prefill_min_rows: u32 = 32,
    metallib_path: ?[]const u8 = null,
};

pub const Kernels = struct {
    embed_lookup_norm: c_int,
    unit_rms: c_int,
    rms_norm_bf16: c_int,
    attn_res_mix: c_int,
    loop_gate: c_int,
    qmm: c_int,
    window_pack: c_int,
    short_conv: c_int,
    short_conv_f32: c_int,
    dynamic_conv: c_int,
    conv_rollback_batched: c_int,
    qkv_prep: c_int,
    banded_attention: c_int,
    relattn_nax_bf16: c_int,
    kv_unpack_bf16: c_int,
    relattn_nax_qkv: c_int,
    relslots_splitk: c_int,
    relslots_combine: c_int,
    moe_route: c_int,
    moe_route_logits: c_int,
    moe_route_select: c_int,
    moe_w13_act: c_int,
    moe_decode_map: c_int,
    moe_w2_slot_affine: c_int,
    moe_decode_sum_conv: c_int,
    moe_w2_slot: c_int,
    logit_softcap: c_int,
    argmax_rows: c_int,
    logit_argmax_final: c_int,
    logit_softcap_argmax: c_int,
    copy_u32: c_int,
    store_tap: c_int,
    concat_2d_bf16: c_int,

    // Fused 64-core super-kernels & Tensor-Unit prefill kernels
    pre_attn_unlooped: c_int,
    pre_attn_looped: c_int,
    loop_gate_norm_bf16: c_int,
    loop_gate_prep: c_int,
    loop_gate_down_64core: c_int,
    loop_gate_up_64core: c_int,
    rms_norm_gated_bf16: c_int,
    mlp_prep_fused: c_int,
    qmm_qkv_fused: c_int,
    q8_xsum: c_int,
    qmm_qkv_nax: c_int,
    kv_conv_fused: c_int,
    short_conv_strip: c_int,
    dual_kv_conv_strip: c_int,
    moe_route_logits_nax: c_int,
    moe_build_buckets: c_int,
    moe_build_tiles: c_int,
    moe_w13_prefill: c_int,
    moe_w2_prefill: c_int,
    moe_sum_slots: c_int,
    moe_sum_conv_strip: c_int,

    // DSpark kernels
    dspark_mix_rmsnorm: c_int,
    dspark_mlp_fused: c_int,
    rope_qk: c_int,
    rope_inplace: c_int,
    swiglu_bf16: c_int,
    residual_add_bf16: c_int,
    dspark_embed_block: c_int,
    dspark_kv_append: c_int,
    dspark_attention: c_int,
    dspark_markov_rnn: c_int,
    dspark_markov_gate: c_int,
    dspark_markov_score_tile: c_int,
    dspark_markov_select: c_int,
    dspark_markov_7steps: c_int,

    pub fn loadAll(ctx: *c.InkMetalCtx) !Kernels {
        const get = struct {
            fn f(mctx: *c.InkMetalCtx, name: [*:0]const u8) !c_int {
                const id = c.ink_metal_get_kernel(mctx, name);
                if (id < 0) return error.MetalKernelNotFound;
                return id;
            }
        }.f;

        return .{
            .embed_lookup_norm = try get(ctx, "ink_embed_lookup_norm"),
            .unit_rms = try get(ctx, "ink_unit_rms"),
            .rms_norm_bf16 = try get(ctx, "ink_rms_norm_bf16"),
            .attn_res_mix = try get(ctx, "ink_attn_res_mix"),
            .loop_gate = try get(ctx, "ink_loop_gate"),
            .qmm = try get(ctx, "ink_qmm"),
            .window_pack = try get(ctx, "ink_window_pack"),
            .short_conv = try get(ctx, "ink_short_conv"),
            .short_conv_f32 = try get(ctx, "ink_short_conv_f32"),
            .dynamic_conv = try get(ctx, "ink_dynamic_conv"),
            .conv_rollback_batched = try get(ctx, "ink_conv_rollback_batched"),
            .qkv_prep = try get(ctx, "ink_qkv_prep"),
            .banded_attention = try get(ctx, "ink_banded_attention"),
            .relattn_nax_bf16 = try get(ctx, "ink_relattn_nax_bf16"),
            .kv_unpack_bf16 = try get(ctx, "ink_kv_unpack_bf16"),
            .relattn_nax_qkv = try get(ctx, "ink_relattn_nax_qkv"),
            .relslots_splitk = try get(ctx, "ink_relslots_splitk"),
            .relslots_combine = try get(ctx, "ink_relslots_combine"),
            .moe_route = try get(ctx, "ink_moe_route"),
            .moe_route_logits = try get(ctx, "ink_moe_route_logits"),
            .moe_route_select = try get(ctx, "ink_moe_route_select"),
            .moe_w13_act = try get(ctx, "ink_moe_w13_act"),
            .moe_decode_map = try get(ctx, "ink_moe_decode_map"),
            .moe_w2_slot_affine = try get(ctx, "ink_moe_w2_slot_affine"),
            .moe_decode_sum_conv = try get(ctx, "ink_moe_decode_sum_conv"),
            .moe_w2_slot = try get(ctx, "ink_moe_w2_slot"),
            .logit_softcap = try get(ctx, "ink_logit_softcap"),
            .argmax_rows = try get(ctx, "ink_argmax_rows"),
            .logit_argmax_final = try get(ctx, "ink_logit_argmax_final"),
            .logit_softcap_argmax = try get(ctx, "ink_logit_softcap_argmax"),
            .copy_u32 = try get(ctx, "ink_copy_u32"),
            .store_tap = try get(ctx, "ink_store_tap"),
            .concat_2d_bf16 = try get(ctx, "ink_concat_2d_bf16"),
            .pre_attn_unlooped = try get(ctx, "ink_pre_attn_unlooped"),
            .pre_attn_looped = try get(ctx, "ink_pre_attn_looped"),
            .loop_gate_norm_bf16 = try get(ctx, "ink_loop_gate_norm_bf16"),
            .loop_gate_prep = try get(ctx, "ink_loop_gate_prep"),
            .loop_gate_down_64core = try get(ctx, "ink_loop_gate_down_64core"),
            .loop_gate_up_64core = try get(ctx, "ink_loop_gate_up_64core"),
            .rms_norm_gated_bf16 = try get(ctx, "ink_rms_norm_gated_bf16"),
            .mlp_prep_fused = try get(ctx, "ink_mlp_prep_fused"),
            .qmm_qkv_fused = try get(ctx, "ink_qmm_qkv_fused"),
            .q8_xsum = try get(ctx, "ink_q8_xsum"),
            .qmm_qkv_nax = try get(ctx, "ink_qmm_qkv_nax"),
            .kv_conv_fused = try get(ctx, "ink_kv_conv_fused"),
            .short_conv_strip = try get(ctx, "ink_short_conv_strip"),
            .dual_kv_conv_strip = try get(ctx, "ink_dual_kv_conv_strip"),
            .moe_route_logits_nax = try get(ctx, "ink_moe_route_logits_nax"),
            .moe_build_buckets = try get(ctx, "ink_moe_build_buckets"),
            .moe_build_tiles = try get(ctx, "ink_moe_build_tiles"),
            .moe_w13_prefill = try get(ctx, "ink_moe_w13_prefill"),
            .moe_w2_prefill = try get(ctx, "ink_moe_w2_prefill"),
            .moe_sum_slots = try get(ctx, "ink_moe_sum_slots"),
            .moe_sum_conv_strip = try get(ctx, "ink_moe_sum_conv_strip"),
            .dspark_mix_rmsnorm = try get(ctx, "ink_dspark_mix_rmsnorm"),
            .dspark_mlp_fused = try get(ctx, "ink_dspark_mlp_fused"),
            .rope_qk = try get(ctx, "ink_rope_qk"),
            .rope_inplace = try get(ctx, "ink_rope_inplace"),
            .swiglu_bf16 = try get(ctx, "ink_swiglu_bf16"),
            .residual_add_bf16 = try get(ctx, "ink_residual_add_bf16"),
            .dspark_embed_block = try get(ctx, "ink_dspark_embed_block"),
            .dspark_kv_append = try get(ctx, "ink_dspark_kv_append"),
            .dspark_attention = try get(ctx, "ink_dspark_attention"),
            .dspark_markov_rnn = try get(ctx, "ink_dspark_markov_rnn"),
            .dspark_markov_gate = try get(ctx, "ink_dspark_markov_gate"),
            .dspark_markov_score_tile = try get(ctx, "ink_dspark_markov_score_tile"),
            .dspark_markov_select = try get(ctx, "ink_dspark_markov_select"),
            .dspark_markov_7steps = try get(ctx, "ink_dspark_markov_7steps"),
        };
    }
};

// ============================================================================
// Zero-Allocation Unified Memory State & Scratch Arena
// ============================================================================

pub const StateArena = struct {
    pub const max_batch: usize = 2048;
    const logit_tiles: u32 = 256;
    pub const max_logits_rows: usize = 16;
    pub const max_verify_rows: usize = 16;
    pub const max_splitk_rows: usize = 32;
    pub const slide_cap: u32 = 4096;
    pub const dspark_ctx_cap: u32 = 1040;
    pub const num_sliding_visits: usize = 40;
    pub const num_full_visits: usize = 8;

    metal_buf: *c.InkMetalBuf,
    base_ptr: [*]u8,
    total_bytes: usize,
    kv_bytes: usize,
    full_cap: u32,
    kv_mode: KvCacheMode,

    // KV caches
    slide_k: [num_sliding_visits]BufRef,
    slide_v: [num_sliding_visits]BufRef,
    slide_scales: [num_sliding_visits]BufRef,
    full_k: [num_full_visits]BufRef,
    full_v: [num_full_visits]BufRef,
    full_scales: [num_full_visits]BufRef,

    // Conv states (2-bank double-buffered for race-free multi-die strip prefill) & rollback windows
    conv_states_all: BufRef,
    conv_states: [2][Arch.num_visits][4]BufRef,
    verify_windows: [Arch.num_visits][4]BufRef,

    staged_k: BufRef,
    staged_v: BufRef,

    // Backbone scratch
    token_ids: BufRef,
    h_buf: BufRef,
    prelude_h: BufRef,
    blocks_buf: BufRef, // [6, max_batch, 2304] f32
    bank_block: BufRef, // [1, max_batch, 2304] f32
    bank_partial_n: BufRef, // [max_batch, 2304] f32
    partial_n: BufRef, // [max_batch, 2304] f32
    mix_f32: BufRef, // [max_batch, 3, 2304] f32
    messages_f32: BufRef, // [max_batch, 4, 2304] f32
    loop_ux_bf16: BufRef, // [3, max_batch, 2304] bf16
    loop_um_bf16: BufRef, // [3, max_batch, 2304] bf16
    loop_part_f32: BufRef, // [3 * 16, 16, 64] f32
    loop_low_bf16: BufRef, // [3, max_batch, 64] bf16
    loop_gated_f32: BufRef, // [3, max_batch, 2304] f32
    q8_sums: BufRef,
    xq_bf16: BufRef,
    xk_bf16: BufRef,
    xv_bf16: BufRef,
    in_proj_buf: BufRef, // [max_batch, 8600] bf16
    k_proj_buf: BufRef, // [max_batch, 1056] bf16
    v_proj_buf: BufRef, // [max_batch, 1056] bf16
    k_conv_out: BufRef, // [max_batch, 1024] bf16
    v_conv_out: BufRef, // [max_batch, 1024] f32
    q_prep: BufRef, // [max_batch, 3072] bf16
    r_prep: BufRef, // [max_batch, 384] bf16
    attn_out: BufRef, // [max_batch, 3072] bf16
    attn_part_o: BufRef, // [max_splitk_rows, 24, 32, 128] f32
    attn_part_ml: BufRef, // [max_splitk_rows, 24, 32, 2] f32
    o_out: BufRef, // [max_batch, 2304] bf16
    residual_f32: BufRef, // [max_batch, 2304] f32
    router_logits: BufRef, // [max_batch, 128] f32
    topk_idx: BufRef, // [max_batch, 8] u32
    topk_weights: BufRef, // [max_batch, 8] f32
    moe_tile_count: BufRef, // [4] u32
    moe_tiles: BufRef, // [1024, 4] u32 (uint4 descriptors)
    moe_rmap: BufRef, // [max_batch * 8] u32
    moe_act: BufRef, // [max_batch, 8, 1152] bf16
    moe_slot_out: BufRef, // [max_batch, 8, 2304] bf16
    mlp_out_f32: BufRef, // [max_batch, 2304] f32
    logit_partials: BufRef, // [max_logits_rows, logit_tiles] (value, token)
    logits_raw_bf16: BufRef, // [max_logits_rows, 201024] bf16 (also used for DSpark base_logits!)
    logits_f32: BufRef, // [max_logits_rows, 201024] f32
    out_tokens: BufRef, // [max_logits_rows] u32
    debug_captures: BufRef, // [8, 2304] bf16

    // DSpark context rings & scratch
    dspark_captures: BufRef, // [max_batch, 4, 2304] bf16
    dspark_k_ring: [Arch.dspark_layers]BufRef,
    dspark_v_ring: [Arch.dspark_layers]BufRef,
    dspark_alphas: [Arch.dspark_layers + 1]BufRef,
    dspark_ctx_mixed: BufRef, // [max_batch, 2304] bf16
    dspark_ctx_k: BufRef, // [max_batch, 1024] bf16
    dspark_ctx_v: BufRef, // [max_batch, 1024] bf16
    dspark_anchor: BufRef, // [4] u32
    dspark_h: BufRef, // [8, 2304] bf16
    dspark_norm: BufRef, // [8, 2304] bf16
    dspark_q: BufRef, // [8, 3072] bf16
    dspark_k: BufRef, // [8, 1024] bf16
    dspark_v: BufRef, // [8, 1024] bf16
    dspark_attn_out: BufRef, // [8, 3072] bf16
    dspark_o_out: BufRef, // [8, 2304] bf16
    dspark_gate: BufRef, // [8, 9216] bf16
    dspark_up: BufRef, // [8, 9216] bf16
    dspark_swiglu: BufRef, // [8, 9216] bf16
    dspark_down: BufRef, // [8, 2304] bf16
    dspark_rows_f: BufRef, // [2304] bf16
    dspark_rnn_state: BufRef, // [256] bf16
    dspark_rnn_latent: BufRef, // [256] bf16
    dspark_rnn_proj: BufRef, // [768] f32
    dspark_tg_best_val: BufRef, // [512] f32
    dspark_tg_best_tok: BufRef, // [512] u32
    dspark_draft_tokens: BufRef, // [16] u32

    fn bump(cursor: *usize, len: usize) BufRef {
        const aligned = std.mem.alignForward(usize, cursor.*, 256);
        cursor.* = aligned + len;
        return .{ .offset = aligned, .len = len };
    }

    pub fn kvBytesPerTokenPerTensor(mode: KvCacheMode) usize {
        return switch (mode) {
            .bf16 => Arch.dkv * 2,
            .q8 => Arch.dkv * 1,
            .q4 => Arch.dkv / 2,
        };
    }

    pub fn kvScaleBytesPerTokenPerVisit(mode: KvCacheMode) usize {
        return switch (mode) {
            .bf16 => 0,
            .q8 => 16 * 2,
            .q4 => 64 * 2,
        };
    }

    fn layoutConvBuffers(arena: *StateArena, cursor: *usize) void {
        const conv_start = std.mem.alignForward(usize, cursor.*, 256);
        cursor.* = conv_start;
        for (0..2) |bank| {
            for (0..Arch.num_visits) |v| {
                arena.conv_states[bank][v][0] = bump(cursor, 3 * Arch.dkv * @sizeOf(f32));
                arena.conv_states[bank][v][1] = bump(cursor, 3 * Arch.dkv * @sizeOf(f32));
                arena.conv_states[bank][v][2] = bump(cursor, 3 * Arch.hidden_size * @sizeOf(f32));
                arena.conv_states[bank][v][3] = bump(cursor, 3 * Arch.hidden_size * @sizeOf(f32));
            }
        }
        arena.conv_states_all = .{ .offset = conv_start, .len = cursor.* - conv_start };

        for (0..Arch.num_visits) |v| {
            arena.verify_windows[v][0] = bump(cursor, (max_verify_rows + 3) * Arch.dkv * @sizeOf(f32));
            arena.verify_windows[v][1] = bump(cursor, (max_verify_rows + 3) * Arch.dkv * @sizeOf(f32));
            arena.verify_windows[v][2] = bump(cursor, (max_verify_rows + 3) * Arch.hidden_size * @sizeOf(f32));
            arena.verify_windows[v][3] = bump(cursor, (max_verify_rows + 3) * Arch.hidden_size * @sizeOf(f32));
        }
    }

    pub fn init(ctx: *c.InkMetalCtx, max_context: u32, kv_mode: KvCacheMode, dw_opt: ?*const DSparkWeights) !StateArena {
        var arena: StateArena = undefined;
        arena.full_cap = @max(max_context, 64);
        arena.kv_mode = kv_mode;

        var cursor: usize = 0;
        const kv_elem_bytes = kvBytesPerTokenPerTensor(kv_mode);
        const kv_sc_bytes = kvScaleBytesPerTokenPerVisit(kv_mode);

        for (0..num_sliding_visits) |i| {
            arena.slide_k[i] = bump(&cursor, @as(usize, slide_cap) * kv_elem_bytes);
            arena.slide_v[i] = bump(&cursor, @as(usize, slide_cap) * kv_elem_bytes);
            arena.slide_scales[i] = if (kv_sc_bytes > 0)
                bump(&cursor, @as(usize, slide_cap) * kv_sc_bytes)
            else
                .{ .offset = 0, .len = 0 };
        }

        for (0..num_full_visits) |i| {
            arena.full_k[i] = bump(&cursor, @as(usize, arena.full_cap) * kv_elem_bytes);
            arena.full_v[i] = bump(&cursor, @as(usize, arena.full_cap) * kv_elem_bytes);
            arena.full_scales[i] = if (kv_sc_bytes > 0)
                bump(&cursor, @as(usize, arena.full_cap) * kv_sc_bytes)
            else
                .{ .offset = 0, .len = 0 };
        }
        arena.kv_bytes = cursor;
        const staging_bytes: usize = if (kv_mode == .bf16) 0 else slide_cap * Arch.dkv * 2;
        arena.staged_k = bump(&cursor, staging_bytes);
        arena.staged_v = bump(&cursor, staging_bytes);

        arena.layoutConvBuffers(&cursor);

        const H = Arch.hidden_size;
        arena.token_ids = bump(&cursor, max_batch * @sizeOf(i32));
        arena.h_buf = bump(&cursor, max_batch * H * 2);
        arena.prelude_h = bump(&cursor, max_batch * H * 2);
        arena.blocks_buf = bump(&cursor, 6 * max_batch * H * @sizeOf(f32));
        arena.bank_block = bump(&cursor, max_batch * H * @sizeOf(f32));
        arena.bank_partial_n = bump(&cursor, max_batch * H * @sizeOf(f32));
        arena.partial_n = bump(&cursor, max_batch * H * @sizeOf(f32));
        arena.mix_f32 = bump(&cursor, max_batch * 3 * H * @sizeOf(f32));
        arena.messages_f32 = bump(&cursor, max_batch * 4 * H * @sizeOf(f32));
        arena.loop_ux_bf16 = bump(&cursor, 3 * max_batch * H * 2);
        arena.loop_um_bf16 = bump(&cursor, 3 * max_batch * H * 2);
        arena.loop_part_f32 = bump(&cursor, 3 * 16 * 16 * 64 * @sizeOf(f32));
        arena.loop_low_bf16 = bump(&cursor, 3 * max_batch * 64 * 2);
        arena.loop_gated_f32 = bump(&cursor, 3 * max_batch * H * @sizeOf(f32));
        arena.q8_sums = bump(&cursor, 3 * max_batch * (H / 64) * @sizeOf(f32));
        arena.xq_bf16 = bump(&cursor, max_batch * H * 2);
        arena.xk_bf16 = bump(&cursor, max_batch * H * 2);
        arena.xv_bf16 = bump(&cursor, max_batch * H * 2);
        arena.in_proj_buf = bump(&cursor, max_batch * Arch.sliding_in_proj_out * 2);
        arena.k_proj_buf = bump(&cursor, max_batch * Arch.full_kv_proj_out * 2);
        arena.v_proj_buf = bump(&cursor, max_batch * Arch.full_kv_proj_out * 2);
        arena.k_conv_out = bump(&cursor, max_batch * Arch.dkv * 2);
        arena.v_conv_out = bump(&cursor, max_batch * Arch.dkv * @sizeOf(f32));
        arena.q_prep = bump(&cursor, max_batch * Arch.dq * 2);
        arena.r_prep = bump(&cursor, max_batch * Arch.dr * 2);
        arena.attn_out = bump(&cursor, max_batch * Arch.dq * 2);
        arena.attn_part_o = bump(&cursor, max_splitk_rows * Arch.n_heads * 32 * Arch.head_dim * @sizeOf(f32));
        arena.attn_part_ml = bump(&cursor, max_splitk_rows * Arch.n_heads * 32 * 2 * @sizeOf(f32));
        arena.o_out = bump(&cursor, max_batch * H * 2);
        arena.residual_f32 = bump(&cursor, max_batch * H * @sizeOf(f32));
        arena.router_logits = bump(&cursor, max_batch * Arch.n_experts * @sizeOf(f32));
        arena.topk_idx = bump(&cursor, max_batch * Arch.top_k * @sizeOf(u32));
        arena.topk_weights = bump(&cursor, max_batch * Arch.top_k * @sizeOf(f32));
        arena.moe_tile_count = bump(&cursor, 4 * @sizeOf(u32));
        arena.moe_tiles = bump(&cursor, 1024 * 4 * @sizeOf(u32));
        arena.moe_rmap = bump(&cursor, max_batch * Arch.top_k * @sizeOf(u32));
        arena.moe_act = bump(&cursor, max_batch * Arch.top_k * Arch.intermediate_size * 2);
        arena.moe_slot_out = bump(&cursor, max_batch * Arch.top_k * H * 2);
        arena.mlp_out_f32 = bump(&cursor, max_verify_rows * H * @sizeOf(f32));
        arena.logit_partials = bump(&cursor, max_logits_rows * logit_tiles * 2 * @sizeOf(u32));
        arena.logits_raw_bf16 = bump(&cursor, max_logits_rows * Arch.vocab_size * 2);
        arena.logits_f32 = bump(&cursor, max_logits_rows * Arch.vocab_size * @sizeOf(f32));
        arena.out_tokens = bump(&cursor, max_logits_rows * @sizeOf(u32));
        arena.debug_captures = bump(&cursor, 8 * H * 2);

        // DSpark buffers
        arena.dspark_captures = bump(&cursor, max_batch * 4 * H * 2);
        for (0..Arch.dspark_layers) |l| {
            arena.dspark_k_ring[l] = bump(&cursor, @as(usize, dspark_ctx_cap) * Arch.dkv * 2);
            arena.dspark_v_ring[l] = bump(&cursor, @as(usize, dspark_ctx_cap) * Arch.dkv * 2);
        }
        for (0..Arch.dspark_layers + 1) |i| {
            arena.dspark_alphas[i] = bump(&cursor, 4 * @sizeOf(f32));
        }
        arena.dspark_ctx_mixed = bump(&cursor, max_batch * H * 2);
        arena.dspark_ctx_k = bump(&cursor, max_batch * Arch.dkv * 2);
        arena.dspark_ctx_v = bump(&cursor, max_batch * Arch.dkv * 2);
        arena.dspark_anchor = bump(&cursor, 4 * @sizeOf(u32));
        arena.dspark_h = bump(&cursor, Arch.dspark_block_size * H * 2);
        arena.dspark_norm = bump(&cursor, Arch.dspark_block_size * H * 2);
        arena.dspark_q = bump(&cursor, Arch.dspark_block_size * Arch.dq * 2);
        arena.dspark_k = bump(&cursor, Arch.dspark_block_size * Arch.dkv * 2);
        arena.dspark_v = bump(&cursor, Arch.dspark_block_size * Arch.dkv * 2);
        arena.dspark_attn_out = bump(&cursor, Arch.dspark_block_size * Arch.dq * 2);
        arena.dspark_o_out = bump(&cursor, Arch.dspark_block_size * H * 2);
        arena.dspark_gate = bump(&cursor, Arch.dspark_block_size * Arch.dspark_inter * 2);
        arena.dspark_up = bump(&cursor, Arch.dspark_block_size * Arch.dspark_inter * 2);
        arena.dspark_swiglu = bump(&cursor, Arch.dspark_block_size * Arch.dspark_inter * 2);
        arena.dspark_down = bump(&cursor, Arch.dspark_block_size * H * 2);
        arena.dspark_rows_f = bump(&cursor, H * 2);
        arena.dspark_rnn_state = bump(&cursor, Arch.dspark_markov_rank * 2);
        arena.dspark_rnn_latent = bump(&cursor, Arch.dspark_markov_rank * 2);
        arena.dspark_rnn_proj = bump(&cursor, 3 * Arch.dspark_markov_rank * @sizeOf(f32));
        arena.dspark_tg_best_val = bump(&cursor, 512 * @sizeOf(f32));
        arena.dspark_tg_best_tok = bump(&cursor, 512 * @sizeOf(u32));
        arena.dspark_draft_tokens = bump(&cursor, 16 * @sizeOf(u32));

        arena.total_bytes = std.mem.alignForward(usize, cursor, weights_mod.page_align);
        arena.metal_buf = c.ink_metal_alloc_shared(ctx, arena.total_bytes) orelse
            return error.MetalStateAllocFailed;
        errdefer c.ink_metal_buf_free(arena.metal_buf);

        const raw_ptr = c.ink_metal_buf_ptr(arena.metal_buf) orelse
            return error.MetalStateAllocFailed;
        arena.base_ptr = @ptrCast(raw_ptr);

        @memset(arena.base_ptr[arena.conv_states_all.offset .. arena.conv_states_all.offset + arena.conv_states_all.len], 0);
        if (dw_opt) |dw| {
            for (0..Arch.dspark_layers) |l| {
                const dst = arena.sliceMut(f32, arena.dspark_alphas[l]);
                for (0..4) |k| dst[k] = roundBf16(dw.layers[l].alpha[k]);
            }
            const mdst = arena.sliceMut(f32, arena.dspark_alphas[Arch.dspark_layers]);
            for (0..4) |k| mdst[k] = roundBf16(dw.markov_alpha[k]);
        }
        return arena;
    }

    pub fn deinit(self: *StateArena) void {
        c.ink_metal_buf_free(self.metal_buf);
        self.* = undefined;
    }

    pub fn slice(self: *const StateArena, comptime T: type, ref: BufRef) []const T {
        const bytes: []align(@alignOf(T)) const u8 = @alignCast(self.base_ptr[ref.offset .. ref.offset + ref.len]);
        return std.mem.bytesAsSlice(T, bytes);
    }

    pub fn sliceMut(self: *StateArena, comptime T: type, ref: BufRef) []T {
        const bytes: []align(@alignOf(T)) u8 = @alignCast(self.base_ptr[ref.offset .. ref.offset + ref.len]);
        return std.mem.bytesAsSlice(T, bytes);
    }
};

fn roundBf16(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0) return x;
    const lsb = (bits >> 16) & 1;
    const rounded = bits +% (0x7FFF + lsb);
    const out_bits: u32 = rounded & 0xFFFF0000;
    return @bitCast(out_bits);
}

pub fn bf16BitsToF32(u: u16) f32 {
    return @bitCast(@as(u32, u) << 16);
}

pub fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.UPTIME_RAW, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub fn resolveMetallibPath(explicit: ?[]const u8, out_buf: *[4096]u8) ![:0]const u8 {
    if (explicit) |p| {
        return st_mod.toPosixPathBuf(p, out_buf);
    }

    var exe_buf: [4096]u8 = undefined;
    var sz: u32 = exe_buf.len;
    if (_NSGetExecutablePath(&exe_buf, &sz) == 0) {
        const exe_z: [*:0]const u8 = @ptrCast(&exe_buf);
        const exe_slice = std.mem.span(exe_z);
        if (std.mem.lastIndexOfScalar(u8, exe_slice, '/')) |slash| {
            const dir = exe_slice[0..slash];
            const cand = try std.fmt.bufPrint(out_buf[0 .. out_buf.len - 1], "{s}/kiln_inkling.metallib", .{dir});
            out_buf[cand.len] = 0;
            const cand_z = out_buf[0..cand.len :0];
            if (st_mod.fileExists(cand_z)) return cand_z;
        }
    }

    const fallbacks = [_][]const u8{
        "zig-out/bin/kiln_inkling.metallib",
        "./kiln_inkling.metallib",
    };
    for (fallbacks) |fb| {
        const z = try st_mod.toPosixPathBuf(fb, out_buf);
        if (st_mod.fileExists(z)) return z;
    }
    return error.MetallibNotFound;
}

// ============================================================================
// Stage Timing Telemetry (for `inkmax profile`)
// ============================================================================

pub const StageProfile = struct {
    attn_qmm_ms: f64 = 0,
    convs_and_prep_ms: f64 = 0,
    banded_attn_ms: f64 = 0,
    moe_route_ms: f64 = 0,
    moe_w13_ms: f64 = 0,
    moe_w2_ms: f64 = 0,
    lm_head_ms: f64 = 0,
    single_cb_total_ms: f64 = 0,
    dspark_draft_ms: f64 = 0,
};

pub const ForwardOptions = struct {
    capture_dspark: bool = false,
    need_logits: bool = true,
    all_rows_logits: bool = false,
    compute_f32_logits: bool = false,
    capture_debug_visits: bool = false,
    save_verify_windows: bool = false,
};

pub const GenerateOptions = struct {
    max_new_tokens: u32 = 256,
    stop_on_eos: bool = true,
    draft_depth_override: ??u32 = null,
    use_pruned_vocab_override: ?bool = null, // true = fast Q4 draft_lm_head, false = Q8 target lm_head
    prefix_cache: ?*PrefixStateCache = null,
    system_checkpoint_len: ?usize = null,
    save_prefix_cache: bool = true,
};

pub const GenerateResult = struct {
    prompt_tokens: u32,
    cached_tokens: u32 = 0,
    generated_tokens: u32,
    prefill_ms: f64,
    decode_ms: f64,
    ttft_ms: f64,
    prefill_tps: f64,
    decode_tps: f64,
    cycles: u64,
    total_drafted: u64,
    total_accepted: u64,
    accept_rate: f64,
    stopped_by_eos: bool,
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    config: EngineConfig,
    ctx: *c.InkMetalCtx,
    kernels: Kernels,
    weights: ModelWeights,
    arena: StateArena,
    schedule: [Arch.num_visits]Arch.Visit,

    seq_len: u32 = 0,
    conv_bank: u1 = 0,
    // Zero means clean. A backbone flushes this offset before it can flip banks or reuse windows.
    pending_keep_offset: u32 = 0,
    dspark_ctx_total: u32 = 0,
    pending_dspark_offset: usize = 0,
    pending_dspark_rows: u32 = 0,
    pending_dspark_pos: u32 = 0,

    pub fn init(allocator: std.mem.Allocator, model_dir: []const u8, config: EngineConfig) !Engine {
        var mlib_buf: [4096]u8 = undefined;
        const mlib_z = try resolveMetallibPath(config.metallib_path, &mlib_buf);
        const ctx = c.ink_metal_init(mlib_z.ptr) orelse return error.MetalInitFailed;
        errdefer c.ink_metal_free(ctx);

        const kernels = try Kernels.loadAll(ctx);

        var weights = try ModelWeights.load(allocator, ctx, model_dir, .{
            .load_dspark = config.load_dspark,
            .use_mmap_cache = config.use_mmap_cache,
            .num_threads = config.num_load_threads,
        });
        errdefer weights.deinit();

        const dw_ptr: ?*const DSparkWeights = if (weights.dspark) |*dw| dw else null;
        var arena = try StateArena.init(ctx, config.max_context, config.kv_mode, dw_ptr);
        errdefer arena.deinit();

        return .{
            .allocator = allocator,
            .config = config,
            .ctx = ctx,
            .kernels = kernels,
            .weights = weights,
            .arena = arena,
            .schedule = Arch.buildSchedule(),
        };
    }

    pub fn deinit(self: *Engine) void {
        self.arena.deinit();
        self.weights.deinit();
        c.ink_metal_free(self.ctx);
        self.* = undefined;
    }

    pub fn deviceName(self: *const Engine) []const u8 {
        return std.mem.span(c.ink_metal_device_name(self.ctx));
    }

    pub fn resetState(self: *Engine) void {
        self.seq_len = 0;
        self.conv_bank = 0;
        self.pending_keep_offset = 0;
        self.dspark_ctx_total = 0;
        self.pending_dspark_offset = 0;
        self.pending_dspark_rows = 0;
        self.pending_dspark_pos = 0;
        @memset(
            self.arena.base_ptr[self.arena.conv_states_all.offset .. self.arena.conv_states_all.offset + self.arena.conv_states_all.len],
            0,
        );
    }

    // ------------------------------------------------------------------------
    // Low-level Metal Dispatch Helpers
    // ------------------------------------------------------------------------

    inline fn setWBuf(self: *const Engine, ref: BufRef, index: u32) void {
        if (ref.len == 0) {
            c.ink_metal_set_buf(self.ctx, null, 0, index);
        } else {
            c.ink_metal_set_buf(self.ctx, self.weights.metal_buf, ref.offset, index);
        }
    }

    inline fn setABuf(self: *const Engine, ref: BufRef, index: u32) void {
        if (ref.len == 0) {
            c.ink_metal_set_buf(self.ctx, null, 0, index);
        } else {
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, ref.offset, index);
        }
    }

    inline fn setBytes(self: *const Engine, comptime T: type, val: *const T, index: u32) void {
        c.ink_metal_set_bytes(self.ctx, val, @sizeOf(T), index);
    }

    fn dispatchCopyU32(self: *const Engine, src_off: usize, dst_off: usize, count: u32) void {
        if (count == 0) return;
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, src_off, 0);
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, dst_off, 1);
        self.setBytes(u32, &count, 2);
        const tgs = @min(@as(u32, 256), (count + 255) / 256);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.copy_u32, tgs, 1, 1, 256, 1, 1);
    }

    fn dispatchUnitRms(self: *const Engine, x_off: usize, out_off: usize, rows: u32, input_is_f32: bool) void {
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, x_off, 0);
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, out_off, 1);
        const p = InkRmsNormParams{
            .rows = rows,
            .dim = Arch.hidden_size,
            .input_is_f32 = if (input_is_f32) 1 else 0,
        };
        self.setBytes(InkRmsNormParams, &p, 2);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.unit_rms, rows, 1, 1, 256, 1, 1);
    }

    fn dispatchRmsNormBf16(
        self: *const Engine,
        x_off: usize,
        norm_w: BufRef,
        out_off: usize,
        rows: u32,
        input_is_f32: bool,
        in_stride: u32,
        in_offset: u32,
    ) void {
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, x_off, 0);
        self.setWBuf(norm_w, 1);
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, out_off, 2);
        const p = InkRmsNormParams{
            .rows = rows,
            .dim = Arch.hidden_size,
            .input_is_f32 = if (input_is_f32) 1 else 0,
            .in_stride = in_stride,
            .in_offset = in_offset,
        };
        self.setBytes(InkRmsNormParams, &p, 3);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.rms_norm_bf16, rows, 1, 1, 256, 1, 1);
    }

    fn dispatchQ8Sums(self: *const Engine, x: usize, rows: u32, k: u32, slices: u32) void {
        const groups = k / 64;
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, x, 0);
        self.setABuf(self.arena.xk_bf16, 1);
        self.setABuf(self.arena.xv_bf16, 2);
        self.setABuf(self.arena.q8_sums, 3);
        self.setBytes(u32, &groups, 4);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.q8_xsum, (groups + 63) / 64, rows, slices, 128, 1, 1);
    }

    fn dispatchLogitArgmax(self: *const Engine, params: *const InkLogitParams) void {
        const tiles = StateArena.logit_tiles;
        self.setABuf(self.arena.logits_raw_bf16, 0);
        self.setABuf(self.arena.logit_partials, 1);
        self.setBytes(InkLogitParams, params, 2);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.logit_softcap_argmax, tiles, params.rows, 1, 32, 1, 1);
        self.setABuf(self.arena.logit_partials, 0);
        self.setABuf(self.arena.out_tokens, 1);
        self.setBytes(u32, &tiles, 2);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.logit_argmax_final, params.rows, 1, 1, 32, 1, 1);
    }

    fn dispatchQmm(
        self: *const Engine,
        x_off: usize,
        ql: QuantLinearRef,
        y_off: usize,
        rows: u32,
    ) void {
        if (rows > 8 and ql.mode == .affine_q8_gs64) {
            self.dispatchQ8Sums(x_off, rows, ql.in_dim, 1);
            self.setABuf(self.arena.q8_sums, 6);
        }
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, x_off, 0);
        self.setWBuf(ql.weight, 1);
        self.setWBuf(ql.scales, 2);
        self.setWBuf(ql.biases, 3);
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, y_off, 4);
        const p = InkGemmParams{
            .rows = rows,
            .out_dim = ql.out_dim,
            .in_dim = ql.in_dim,
            .mode = @backingInt(ql.mode),
        };
        self.setBytes(InkGemmParams, &p, 5);
        if (rows <= 8) {
            const cols_per_tg: u32 = if (ql.mode == .affine_q4_gs64) 32 else 16;
            const gx = (ql.out_dim + cols_per_tg - 1) / cols_per_tg;
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qmm, gx, 1, 1, 128, 1, 1);
        } else {
            const gx = (ql.out_dim + 63) / 64;
            const bm: u32 = if (rows >= 64) 64 else 32;
            const gy = (rows + bm - 1) / bm;
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qmm, gx, gy, 1, 128, 1, 1);
        }
    }

    fn dispatchDecodeW13(self: *const Engine, lw: *const LayerWeights, mp: *const InkMoeParams) void {
        // Reuse the prefill tile storage for up to 64 compact expert entries.
        if (mp.rows > 1) {
            self.setABuf(self.arena.topk_idx, 0);
            self.setABuf(self.arena.moe_tiles, 1);
            self.setBytes(InkMoeParams, mp, 2);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_decode_map, 1, 1, 1, 64, 1, 1);
        }
        self.setABuf(self.arena.xq_bf16, 0);
        self.setABuf(self.arena.topk_idx, 1);
        self.setWBuf(lw.w13.weight, 2);
        self.setWBuf(lw.w13.scales, 3);
        self.setWBuf(lw.w13.biases, 4);
        self.setWBuf(lw.w13.global_scale, 5);
        self.setABuf(self.arena.moe_act, 6);
        self.setBytes(InkMoeParams, mp, 7);
        self.setABuf(self.arena.moe_tiles, 8);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_w13_act, 72, 8, 1, 128, 1, 1);
    }

    fn dispatchDecodeW2(self: *const Engine, lw: *const LayerWeights, mp: *const InkMoeParams, visit: usize, save_window: bool) void {
        self.setABuf(self.arena.moe_act, 0);
        self.setABuf(self.arena.topk_idx, 1);
        self.setABuf(self.arena.moe_tiles, 2);
        self.setWBuf(lw.w2.weight, 3);
        self.setWBuf(lw.w2.scales, 4);
        self.setWBuf(lw.w2.biases, 5);
        self.setABuf(self.arena.moe_slot_out, 6);
        self.setBytes(InkMoeParams, mp, 7);
        if (lw.w2.mode == .nvfp4_gs16) {
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_w2_slot, 72, 8, 1, 128, 1, 1);
        } else {
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_w2_slot_affine, 72, mp.rows * 8, 1, 128, 1, 1);
        }

        self.setABuf(self.arena.moe_slot_out, 0);
        self.setABuf(self.arena.topk_idx, 1);
        self.setABuf(self.arena.topk_weights, 2);
        self.setWBuf(lw.w2.global_scale, 3);
        self.setWBuf(lw.mlp_conv, 4);
        self.setABuf(self.arena.conv_states[self.conv_bank][visit][3], 5);
        self.setABuf(self.arena.residual_f32, 6);
        self.setABuf(self.arena.h_buf, 7);
        if (save_window) {
            self.setABuf(self.arena.verify_windows[visit][3], 8);
        } else {
            c.ink_metal_set_buf(self.ctx, null, 0, 8);
        }
        self.setBytes(InkMoeParams, mp, 9);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_decode_sum_conv, 72, 1, 1, 32 * mp.rows, 1, 1);
    }

    fn dispatchQmmQkvNax(self: *const Engine, lw: *const LayerWeights, rows: u32, variant: u32) void {
        self.dispatchQ8Sums(self.arena.xq_bf16.offset, rows, Arch.hidden_size, 3);
        self.setABuf(self.arena.q8_sums, 16);
        self.setABuf(self.arena.xq_bf16, 0);
        self.setABuf(self.arena.xk_bf16, 1);
        self.setABuf(self.arena.xv_bf16, 2);
        if (variant == 1) {
            self.setWBuf(lw.in_proj.weight, 3);
            self.setWBuf(lw.in_proj.scales, 4);
            self.setWBuf(lw.in_proj.biases, 5);
            c.ink_metal_set_buf(self.ctx, null, 0, 6);
            c.ink_metal_set_buf(self.ctx, null, 0, 7);
            c.ink_metal_set_buf(self.ctx, null, 0, 8);
            c.ink_metal_set_buf(self.ctx, null, 0, 9);
            c.ink_metal_set_buf(self.ctx, null, 0, 10);
            c.ink_metal_set_buf(self.ctx, null, 0, 11);
        } else {
            self.setWBuf(lw.q_proj.weight, 3);
            self.setWBuf(lw.q_proj.scales, 4);
            self.setWBuf(lw.q_proj.biases, 5);
            self.setWBuf(lw.k_proj.weight, 6);
            self.setWBuf(lw.k_proj.scales, 7);
            self.setWBuf(lw.k_proj.biases, 8);
            self.setWBuf(lw.v_proj.weight, 9);
            self.setWBuf(lw.v_proj.scales, 10);
            self.setWBuf(lw.v_proj.biases, 11);
        }
        self.setABuf(self.arena.in_proj_buf, 12);
        self.setABuf(self.arena.k_proj_buf, 13);
        self.setABuf(self.arena.v_proj_buf, 14);
        const fqp = InkFusedQkvGemmParams{ .rows = rows, .variant = variant };
        self.setBytes(InkFusedQkvGemmParams, &fqp, 15);
        const gx: u32 = if (variant == 1) 135 else 137;
        const bm: u32 = if (rows >= 64) 64 else 32;
        const gy = (rows + bm - 1) / bm;
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qmm_qkv_nax, gx, gy, 1, 128, 1, 1);
    }

    fn dispatchDualKvConv(
        self: *const Engine,
        k_in_off: usize,
        v_in_off: usize,
        k_w: BufRef,
        v_w: BufRef,
        visit_idx: usize,
        is_dynamic: bool,
        save_window: bool,
        rows: u32,
        in_stride: u32,
        k_in_offset: u32,
        v_in_offset: u32,
    ) void {
        const cur_bank: usize = self.conv_bank;
        const nxt_bank: usize = self.conv_bank ^ 1;
        if (rows <= 16) {
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, k_in_off, 0);
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, v_in_off, 1);
            self.setWBuf(k_w, 2);
            self.setWBuf(v_w, 3);
            self.setABuf(self.arena.conv_states[cur_bank][visit_idx][0], 4);
            self.setABuf(self.arena.conv_states[cur_bank][visit_idx][1], 5);
            self.setABuf(self.arena.k_conv_out, 6);
            self.setABuf(self.arena.v_conv_out, 7);
            const save: u32 = if (save_window and rows <= StateArena.max_verify_rows) 1 else 0;
            if (save != 0) {
                self.setABuf(self.arena.verify_windows[visit_idx][0], 8);
                self.setABuf(self.arena.verify_windows[visit_idx][1], 9);
            } else {
                c.ink_metal_set_buf(self.ctx, null, 0, 8);
                c.ink_metal_set_buf(self.ctx, null, 0, 9);
            }
            const dp = InkDualKvConvParams{
                .rows = rows,
                .is_dynamic = if (is_dynamic) 1 else 0,
                .save_window = save,
                .in_stride = in_stride,
                .k_in_offset = k_in_offset,
                .v_in_offset = v_in_offset,
                .scale = if (is_dynamic) Arch.dconv_scale else Arch.sconv_scale,
            };
            self.setBytes(InkDualKvConvParams, &dp, 10);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.kv_conv_fused, 8, 1, 1, 256, 1, 1);
        } else {
            const strip: u32 = if (rows <= 512) 32 else 64;
            const num_strips: u32 = (rows + strip - 1) / strip;
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, k_in_off, 0);
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, v_in_off, 1);
            self.setWBuf(k_w, 2);
            self.setWBuf(v_w, 3);
            self.setABuf(self.arena.conv_states[cur_bank][visit_idx][0], 4);
            self.setABuf(self.arena.conv_states[cur_bank][visit_idx][1], 5);
            self.setABuf(self.arena.conv_states[nxt_bank][visit_idx][0], 6);
            self.setABuf(self.arena.conv_states[nxt_bank][visit_idx][1], 7);
            self.setABuf(self.arena.k_conv_out, 8);
            self.setABuf(self.arena.v_conv_out, 9);
            const dp = InkDualKvConvParams{
                .rows = rows,
                .is_dynamic = if (is_dynamic) 1 else 0,
                .save_window = 0,
                .in_stride = in_stride,
                .k_in_offset = k_in_offset,
                .v_in_offset = v_in_offset,
                .scale = if (is_dynamic) Arch.dconv_scale else Arch.sconv_scale,
            };
            self.setBytes(InkDualKvConvParams, &dp, 10);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dual_kv_conv_strip, 4, num_strips, 2, 64, 1, 1);
        }
    }

    fn dispatchShortConv(
        self: *const Engine,
        x_off: usize,
        x_is_f32: bool,
        conv_w: BufRef,
        state_in_ref: BufRef,
        state_out_ref: BufRef,
        res_off: ?usize,
        res_is_f32: bool,
        out_off: usize,
        out_is_f32: bool,
        verify_win_ref: BufRef,
        save_window: bool,
        rows: u32,
        channels: u32,
        in_stride: u32,
        in_offset: u32,
    ) void {
        const cx_tgs = (channels + 255) / 256;
        const p = InkConvParams{
            .rows = rows,
            .channels = channels,
            .scale = Arch.sconv_scale,
            .has_residual = if (res_off != null) 1 else 0,
            .out_is_f32 = if (out_is_f32) 1 else 0,
            .save_window = if (save_window and rows <= StateArena.max_verify_rows) 1 else 0,
            .in_stride = in_stride,
            .in_offset = in_offset,
            ._pad0 = if (res_is_f32) 1 else 0,
            ._pad1 = if (x_is_f32) 1 else 0,
        };

        if (rows <= 16) {
            const kernel_id = if (x_is_f32) self.kernels.short_conv_f32 else self.kernels.short_conv;
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, x_off, 0);
            self.setWBuf(conv_w, 1);
            self.setABuf(state_in_ref, 2);
            if (res_off) |ro| {
                c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, ro, 3);
            } else {
                c.ink_metal_set_buf(self.ctx, null, 0, 3);
            }
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, out_off, 4);
            if (p.save_window != 0) {
                self.setABuf(verify_win_ref, 5);
            } else {
                c.ink_metal_set_buf(self.ctx, null, 0, 5);
            }
            self.setBytes(InkConvParams, &p, 6);
            c.ink_metal_dispatch_threadgroups(self.ctx, kernel_id, cx_tgs, 1, 1, 256, 1, 1);
        } else {
            std.debug.assert(!x_is_f32);
            const strip: u32 = if (rows <= 512) 32 else 64;
            const num_strips: u32 = (rows + strip - 1) / strip;
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, x_off, 0);
            self.setWBuf(conv_w, 1);
            self.setABuf(state_in_ref, 2);
            self.setABuf(state_out_ref, 3);
            if (res_off) |ro| {
                c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, ro, 4);
            } else {
                c.ink_metal_set_buf(self.ctx, null, 0, 4);
            }
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, out_off, 5);
            self.setBytes(InkConvParams, &p, 6);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.short_conv_strip, cx_tgs, num_strips, 1, 64, 1, 1);
        }
    }

    fn dispatchStoreTap(self: *const Engine, src_off: usize, dst_off: usize, rows: u32, tap_idx: u32, n_taps: u32) void {
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, src_off, 0);
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, dst_off, 1);
        const p = InkTapStoreParams{
            .rows = rows,
            .hidden = Arch.hidden_size,
            .tap_idx = tap_idx,
            .n_taps = n_taps,
        };
        self.setBytes(InkTapStoreParams, &p, 2);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.store_tap, 9, rows, 1, 256, 1, 1);
    }

    fn dispatchLoopGate64Core(
        self: *const Engine,
        lw: *const LayerWeights,
        rows: u32,
        count: u32,
        msg_offset: u32,
        ctrl_offset: u32,
        in_shared: bool,
        skip_prep: bool,
        norm_0: BufRef,
        norm_1: BufRef,
        norm_2: BufRef,
        out_0: BufRef,
        out_1: BufRef,
        out_2: BufRef,
    ) void {
        const lgp = InkLoopGateParams{
            .rows = rows,
            .count = count,
            .msg_offset = msg_offset,
            .ctrl_offset = ctrl_offset,
            ._pad0 = if (in_shared) 1 else 0,
        };

        // 1. Optional Prep (skipped when fused into pre_attn_looped or mlp_prep_fused!)
        if (!skip_prep) {
            self.setABuf(self.arena.mix_f32, 0);
            self.setABuf(self.arena.messages_f32, 1);
            self.setABuf(self.arena.loop_ux_bf16, 2);
            self.setABuf(self.arena.loop_um_bf16, 3);
            self.setBytes(InkLoopGateParams, &lgp, 4);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.loop_gate_prep, rows, count, 1, 256, 1, 1);
        }

        // 2. 64-Core Coalesced Down Projection (rows <= 8) OR Tensor-Unit GEMM (rows > 8)
        self.setABuf(self.arena.loop_ux_bf16, 0);
        self.setABuf(self.arena.loop_um_bf16, 1);
        self.setWBuf(lw.loop_down, 2);
        self.setABuf(self.arena.loop_part_f32, 3);
        self.setABuf(self.arena.loop_low_bf16, 4);
        self.setBytes(InkLoopGateParams, &lgp, 5);
        if (rows <= 8) {
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.loop_gate_down_64core, 16, rows * count, 1, 256, 1, 1);
        } else {
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.loop_gate_down_64core, 2, (rows + 15) / 16, count, 32, 1, 1);
        }

        // 3. 64-Core Coalesced Up (Gain+Forget) + Gated Mix (rows <= 8) OR Metal 4 NAX (rows > 8)
        self.setABuf(self.arena.mix_f32, 0);
        self.setABuf(self.arena.messages_f32, 1);
        self.setABuf(self.arena.loop_part_f32, 2);
        self.setABuf(self.arena.loop_low_bf16, 3);
        self.setWBuf(lw.loop_gain_forget, 4);
        self.setABuf(self.arena.loop_gated_f32, 5);
        self.setBytes(InkLoopGateParams, &lgp, 6);
        if (rows <= 8) {
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.loop_gate_up_64core, 36, rows * count, 1, 256, 1, 1);
        } else {
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.loop_gate_up_64core, 72, (rows + 31) / 32, count, 64, 1, 1);
        }

        // 4. SLC-Hot RMSNorm -> out_0, out_1, out_2 BF16
        self.setABuf(self.arena.loop_gated_f32, 0);
        self.setWBuf(norm_0, 1);
        self.setWBuf(norm_1, 2);
        self.setWBuf(norm_2, 3);
        self.setABuf(out_0, 4);
        self.setABuf(out_1, 5);
        self.setABuf(out_2, 6);
        self.setBytes(InkLoopGateParams, &lgp, 7);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.rms_norm_gated_bf16, rows, count, 1, 256, 1, 1);
    }

    fn dispatchBandedAttention(
        self: *Engine,
        rel_proj: BufRef,
        gate_src_off: usize,
        k_cache_ref: BufRef,
        v_cache_ref: BufRef,
        kv_sc_ref: BufRef,
        rows: u32,
        total_seq: u32,
        kv_cap: u32,
        is_sliding: bool,
        gate_stride: u32,
        gate_offset: u32,
        sink_offset: u32,
    ) void {
        self.setABuf(self.arena.q_prep, 0);
        self.setABuf(self.arena.r_prep, 1);
        self.setWBuf(rel_proj, 2);
        c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, gate_src_off, 3);
        self.setABuf(k_cache_ref, 4);
        self.setABuf(v_cache_ref, 5);
        self.setABuf(kv_sc_ref, 6);
        self.setABuf(self.arena.attn_out, 7);

        var atp = InkAttnParams{
            .rows = rows,
            .total_seq = total_seq,
            .kv_cap = kv_cap,
            .is_sliding = if (is_sliding) 1 else 0,
            .gate_stride = gate_stride,
            .gate_offset = gate_offset,
            .sink_offset = sink_offset,
            .kv_mode = @backingInt(self.arena.kv_mode),
        };

        if (rows >= self.config.flash_prefill_min_rows) {
            self.setBytes(InkAttnParams, &atp, 8);
            const stage = self.arena.kv_mode != .bf16 and (is_sliding or total_seq <= StateArena.slide_cap);
            if (stage) {
                // Each SIMD group unpacks one head, preserving the physical ring layout.
                self.setABuf(self.arena.staged_k, 9);
                self.setABuf(self.arena.staged_v, 10);
                // Direct attention reads aligned 32-key tiles. Include the oldest
                // partially visible tile and zero the masked end of the last tile.
                const first_key = if (is_sliding) (total_seq - rows -| 1023) & ~@as(u32, 31) else 0;
                const slots = if (is_sliding) std.mem.alignForward(u32, total_seq - first_key, 32) else total_seq;
                self.setBytes(u32, &first_key, 11);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.kv_unpack_bf16, slots, 1, 1, 256, 1, 1);
                self.setABuf(self.arena.staged_k, 4);
                self.setABuf(self.arena.staged_v, 5);
            }
            const attn_k = if (stage or self.arena.kv_mode == .bf16) self.kernels.relattn_nax_bf16 else self.kernels.relattn_nax_qkv;
            c.ink_metal_dispatch_threadgroups(self.ctx, attn_k, (rows + 63) / 64, 24, 1, 128, 1, 1);
        } else if (rows <= StateArena.max_splitk_rows) {
            const max_n_keys: u32 = if (is_sliding) @min(@as(u32, 1024), total_seq) else total_seq;
            const grid_splits: u32 = @min(@as(u32, 32), (max_n_keys + 63) >> 6);
            atp._pad0 = if (grid_splits == 1) 1 else 0;
            self.setABuf(self.arena.attn_part_o, 8);
            self.setABuf(self.arena.attn_part_ml, 9);
            self.setBytes(InkAttnParams, &atp, 10);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.relslots_splitk, grid_splits, 8, rows, 128, 1, 1);
            if (grid_splits > 1) {
                self.setABuf(self.arena.attn_part_o, 0);
                self.setABuf(self.arena.attn_part_ml, 1);
                c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, gate_src_off, 2);
                self.setABuf(self.arena.attn_out, 3);
                self.setBytes(InkAttnParams, &atp, 4);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.relslots_combine, 24, rows, 1, 32, 1, 1);
            }
        } else {
            self.setBytes(InkAttnParams, &atp, 8);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.banded_attention, 24, rows, 1, 512, 1, 1);
        }
    }

    // ------------------------------------------------------------------------
    // Encode Full 48-Visit Backbone Forward Pass Into Active Encoder
    // ------------------------------------------------------------------------

    pub fn encodeBackboneForward(self: *Engine, rows: u32, opts: ForwardOptions) !void {
        if (rows == 0 or rows > StateArena.max_batch) return error.InvalidBatchSize;
        if (self.seq_len + rows > self.arena.full_cap) return error.ContextOverflow;

        if (opts.need_logits and opts.all_rows_logits and rows > StateArena.max_logits_rows)
            return error.TooManyLogitRows;

        self.encodePendingRollback();
        if (opts.capture_dspark) self.encodePendingCapture();

        const pos_before = self.seq_len;
        const H: u32 = Arch.hidden_size;
        const block_stride_elems: u32 = @intCast(StateArena.max_batch * Arch.hidden_size);
        const block_stride_bytes: usize = @as(usize, block_stride_elems) * @sizeOf(f32);
        const h_bf16_u32_count: u32 = (rows * H) / 2;
        const block_f32_u32_count: u32 = rows * H;

        // 1. Token Embedding + Embed RMSNorm -> h_buf [rows, 2304] BF16
        self.setABuf(self.arena.token_ids, 0);
        self.setWBuf(self.weights.embed_w, 1);
        self.setWBuf(self.weights.embed_scales, 2);
        self.setWBuf(self.weights.embed_biases, 3);
        self.setWBuf(self.weights.embed_norm, 4);
        self.setABuf(self.arena.h_buf, 5);
        const ep = InkEmbedParams{ .L = rows };
        self.setBytes(InkEmbedParams, &ep, 6);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.embed_lookup_norm, rows, 1, 1, 256, 1, 1);

        var n_blocks: u32 = 0;
        const last_row_h_off = self.arena.h_buf.offset + @as(usize, rows - 1) * Arch.hidden_size * 2;

        // 2. All 48 Looped Layer Visits
        for (self.schedule, 0..) |vis, visit_idx| {
            const l_idx: usize = vis.layer_idx;
            const lw = &self.weights.layers[l_idx];
            const is_boundary = Arch.isBoundary(l_idx);

            if (l_idx == Arch.core_start) {
                if (vis.loop_pass == 0) {
                    self.dispatchCopyU32(self.arena.h_buf.offset, self.arena.prelude_h.offset, h_bf16_u32_count);
                } else {
                    self.dispatchCopyU32(
                        self.arena.blocks_buf.offset + 2 * block_stride_bytes,
                        self.arena.bank_block.offset,
                        block_f32_u32_count,
                    );
                    self.dispatchUnitRms(self.arena.h_buf.offset, self.arena.bank_partial_n.offset, rows, false);
                    self.dispatchCopyU32(self.arena.prelude_h.offset, self.arena.h_buf.offset, h_bf16_u32_count);
                    n_blocks = 1;
                }
            }

            if (opts.capture_dspark) {
                if (visit_idx == 5) {
                    self.dispatchStoreTap(self.arena.h_buf.offset, self.arena.dspark_captures.offset, rows, 0, 4);
                } else if (visit_idx == 23) {
                    self.dispatchStoreTap(self.arena.h_buf.offset, self.arena.dspark_captures.offset, rows, 1, 4);
                } else if (visit_idx == 41) {
                    self.dispatchStoreTap(self.arena.h_buf.offset, self.arena.dspark_captures.offset, rows, 2, 4);
                }
            }

            if (opts.capture_debug_visits) {
                const dbg_slot: ?u32 = switch (visit_idx) {
                    0 => 0,
                    5 => 1,
                    6 => 2,
                    18 => 3,
                    23 => 4,
                    41 => 5,
                    else => null,
                };
                if (dbg_slot) |ds| {
                    self.dispatchStoreTap(last_row_h_off, self.arena.debug_captures.offset, 1, ds, 7);
                }
            }

            // _pre: Fused Unlooped (1 dispatch!) vs Looped (loop_message + unit_rms + attn_res + loop_gate_norm_bf16)
            if (vis.loop_pass == 0) {
                self.setABuf(self.arena.h_buf, 0);
                self.setABuf(self.arena.blocks_buf, 1);
                self.setWBuf(lw.attn_input_query, 2);
                if (vis.is_sliding) {
                    self.setWBuf(lw.attn_norm, 3);
                    c.ink_metal_set_buf(self.ctx, null, 0, 4);
                    c.ink_metal_set_buf(self.ctx, null, 0, 5);
                    self.setABuf(self.arena.xq_bf16, 6);
                    c.ink_metal_set_buf(self.ctx, null, 0, 7);
                    c.ink_metal_set_buf(self.ctx, null, 0, 8);
                } else {
                    self.setWBuf(lw.q_input_norm, 3);
                    self.setWBuf(lw.k_input_norm, 4);
                    self.setWBuf(lw.v_input_norm, 5);
                    self.setABuf(self.arena.xq_bf16, 6);
                    self.setABuf(self.arena.xk_bf16, 7);
                    self.setABuf(self.arena.xv_bf16, 8);
                }
                const pre_p = InkAttnResParams{
                    .rows = rows,
                    .n_blocks = n_blocks,
                    .n_queries = if (vis.is_sliding) 1 else 3,
                    .block_stride = block_stride_elems,
                    ._pad0 = if (is_boundary) 1 else 0,
                    ._pad1 = if (l_idx == 0) 1 else 0,
                };
                self.setBytes(InkAttnResParams, &pre_p, 9);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.pre_attn_unlooped, rows, 1, 1, 256, 1, 1);
            } else {
                // Super-fused looped pre-attention (replaces 4 serial dispatches with 1!):
                self.setABuf(self.arena.h_buf, 0);
                self.setABuf(self.arena.blocks_buf, 1);
                self.setABuf(self.arena.bank_block, 2);
                self.setABuf(self.arena.bank_partial_n, 3);
                self.setWBuf(lw.loop_message_query, 4);
                self.setWBuf(lw.attn_input_query, 5);
                self.setABuf(self.arena.messages_f32, 6);
                self.setABuf(self.arena.mix_f32, 7);
                self.setABuf(self.arena.loop_ux_bf16, 8);
                self.setABuf(self.arena.loop_um_bf16, 9);
                const ap = InkAttnResParams{
                    .rows = rows,
                    .n_blocks = n_blocks,
                    .n_queries = if (vis.is_sliding) 1 else 3,
                    .block_stride = block_stride_elems,
                    ._pad0 = if (is_boundary) 1 else 0,
                };
                self.setBytes(InkAttnResParams, &ap, 10);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.pre_attn_looped, rows, 1, 1, 256, 1, 1);

                // 64-Core Coalesced Loop Gate (prep already done in registers!) + 3x RMSNorm -> xq, xk, xv!
                self.dispatchLoopGate64Core(
                    lw,
                    rows,
                    3,
                    0,
                    0,
                    vis.is_sliding,
                    true,
                    if (vis.is_sliding) lw.attn_norm else lw.q_input_norm,
                    if (vis.is_sliding) lw.attn_norm else lw.k_input_norm,
                    if (vis.is_sliding) lw.attn_norm else lw.v_input_norm,
                    self.arena.xq_bf16,
                    self.arena.xk_bf16,
                    self.arena.xv_bf16,
                );
            }

            // Attention QKV Projections + Dual K+V Causal Convs
            var q_src_off: usize = self.arena.in_proj_buf.offset;
            var q_in_stride: u32 = Arch.sliding_in_proj_out;
            var r_in_offset: u32 = 5120;
            var gate_src_off: usize = self.arena.in_proj_buf.offset;
            var gate_stride: u32 = Arch.sliding_in_proj_out;
            var gate_offset: u32 = 5504;
            var sink_offset: u32 = 8576;

            if (vis.is_sliding) {
                if (vis.loop_pass == 0) {
                    self.dispatchQmm(self.arena.xq_bf16.offset, lw.in_proj, self.arena.in_proj_buf.offset, rows);
                    self.dispatchDualKvConv(
                        self.arena.in_proj_buf.offset,
                        self.arena.in_proj_buf.offset,
                        lw.k_conv,
                        lw.v_conv,
                        visit_idx,
                        false,
                        opts.save_verify_windows,
                        rows,
                        Arch.sliding_in_proj_out,
                        3072,
                        4096,
                    );
                } else {
                    if (rows <= 8) {
                        // Single fused QKV Q8 multi-row launch!
                        self.setABuf(self.arena.xq_bf16, 0);
                        self.setABuf(self.arena.xk_bf16, 1);
                        self.setABuf(self.arena.xv_bf16, 2);
                        self.setWBuf(lw.in_proj.weight, 3);
                        self.setWBuf(lw.in_proj.scales, 4);
                        self.setWBuf(lw.in_proj.biases, 5);
                        c.ink_metal_set_buf(self.ctx, null, 0, 6);
                        c.ink_metal_set_buf(self.ctx, null, 0, 7);
                        c.ink_metal_set_buf(self.ctx, null, 0, 8);
                        c.ink_metal_set_buf(self.ctx, null, 0, 9);
                        c.ink_metal_set_buf(self.ctx, null, 0, 10);
                        c.ink_metal_set_buf(self.ctx, null, 0, 11);
                        self.setABuf(self.arena.in_proj_buf, 12);
                        self.setABuf(self.arena.k_proj_buf, 13);
                        self.setABuf(self.arena.v_proj_buf, 14);
                        const fqp = InkFusedQkvGemmParams{ .rows = rows, .variant = 1 };
                        self.setBytes(InkFusedQkvGemmParams, &fqp, 15);
                        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qmm_qkv_fused, 538, 1, 1, 128, 1, 1);
                    } else {
                        self.dispatchQmmQkvNax(lw, rows, 1);
                    }

                    self.dispatchDualKvConv(
                        self.arena.k_proj_buf.offset,
                        self.arena.v_proj_buf.offset,
                        lw.k_conv,
                        lw.v_conv,
                        visit_idx,
                        false,
                        opts.save_verify_windows,
                        rows,
                        Arch.dkv,
                        0,
                        0,
                    );

                    q_src_off = self.arena.in_proj_buf.offset;
                    q_in_stride = Arch.full_q_proj_out;
                    r_in_offset = 3072;
                    gate_src_off = self.arena.in_proj_buf.offset;
                    gate_stride = Arch.full_q_proj_out;
                    gate_offset = 3456;
                    sink_offset = 6528;
                }
            } else {
                // Full attention layer
                if (rows <= 8) {
                    self.setABuf(self.arena.xq_bf16, 0);
                    self.setABuf(self.arena.xk_bf16, 1);
                    self.setABuf(self.arena.xv_bf16, 2);
                    self.setWBuf(lw.q_proj.weight, 3);
                    self.setWBuf(lw.q_proj.scales, 4);
                    self.setWBuf(lw.q_proj.biases, 5);
                    self.setWBuf(lw.k_proj.weight, 6);
                    self.setWBuf(lw.k_proj.scales, 7);
                    self.setWBuf(lw.k_proj.biases, 8);
                    self.setWBuf(lw.v_proj.weight, 9);
                    self.setWBuf(lw.v_proj.scales, 10);
                    self.setWBuf(lw.v_proj.biases, 11);
                    self.setABuf(self.arena.in_proj_buf, 12);
                    self.setABuf(self.arena.k_proj_buf, 13);
                    self.setABuf(self.arena.v_proj_buf, 14);
                    const fqp = InkFusedQkvGemmParams{ .rows = rows, .variant = 0 };
                    self.setBytes(InkFusedQkvGemmParams, &fqp, 15);
                    c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qmm_qkv_fused, 542, 1, 1, 128, 1, 1);
                } else {
                    self.dispatchQmmQkvNax(lw, rows, 0);
                }

                self.dispatchDualKvConv(
                    self.arena.k_proj_buf.offset,
                    self.arena.v_proj_buf.offset,
                    lw.k_static,
                    lw.v_static,
                    visit_idx,
                    true,
                    opts.save_verify_windows,
                    rows,
                    Arch.full_kv_proj_out,
                    0,
                    0,
                );

                q_src_off = self.arena.in_proj_buf.offset;
                q_in_stride = Arch.full_q_proj_out;
                r_in_offset = 3072;
                gate_src_off = self.arena.in_proj_buf.offset;
                gate_stride = Arch.full_q_proj_out;
                gate_offset = 3456;
                sink_offset = 6528;
            }

            // QKV Prep
            const k_cache_ref = if (vis.is_sliding) self.arena.slide_k[vis.sliding_cache_idx] else self.arena.full_k[vis.full_cache_idx];
            const v_cache_ref = if (vis.is_sliding) self.arena.slide_v[vis.sliding_cache_idx] else self.arena.full_v[vis.full_cache_idx];
            const kv_sc_ref = if (vis.is_sliding) self.arena.slide_scales[vis.sliding_cache_idx] else self.arena.full_scales[vis.full_cache_idx];
            const kv_cap: u32 = if (vis.is_sliding) StateArena.slide_cap else self.arena.full_cap;
            const kv_write_pos: u32 = if (vis.is_sliding) (pos_before % StateArena.slide_cap) else pos_before;

            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, q_src_off, 0);
            self.setABuf(self.arena.k_conv_out, 1);
            self.setABuf(self.arena.v_conv_out, 2);
            self.setWBuf(lw.q_scale, 3);
            self.setWBuf(lw.r_scale, 4);
            self.setABuf(self.arena.q_prep, 5);
            self.setABuf(self.arena.r_prep, 6);
            self.setABuf(k_cache_ref, 7);
            self.setABuf(v_cache_ref, 8);
            self.setABuf(kv_sc_ref, 9);
            const qkp = InkQkvPrepParams{
                .rows = rows,
                .pos_offset = pos_before,
                .is_sliding = if (vis.is_sliding) 1 else 0,
                .q_in_stride = q_in_stride,
                .r_in_offset = r_in_offset,
                .kv_cap = kv_cap,
                .kv_write_pos = kv_write_pos,
                .kv_mode = @backingInt(self.arena.kv_mode),
            };
            self.setBytes(InkQkvPrepParams, &qkp, 10);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qkv_prep, 3, rows, 1, 256, 1, 1);

            // Banded Sink Attention + Sigmoid Gate
            self.dispatchBandedAttention(
                lw.rel_proj,
                gate_src_off,
                k_cache_ref,
                v_cache_ref,
                kv_sc_ref,
                rows,
                pos_before + rows,
                kv_cap,
                vis.is_sliding,
                gate_stride,
                gate_offset,
                sink_offset,
            );

            if (is_boundary) {
                n_blocks += 1;
            }

            // _post: o_proj -> attn_conv -> fused mlp_prep -> [64-core loop_gate] -> NAX/32-core route -> MoE -> mlp_conv
            const cur_bank: usize = self.conv_bank;
            const nxt_bank: usize = self.conv_bank ^ 1;
            self.dispatchQmm(self.arena.attn_out.offset, lw.o_proj, self.arena.o_out.offset, rows);

            self.dispatchShortConv(
                self.arena.o_out.offset,
                false,
                lw.attn_conv,
                self.arena.conv_states[cur_bank][visit_idx][2],
                self.arena.conv_states[nxt_bank][visit_idx][2],
                if (is_boundary) null else self.arena.h_buf.offset,
                false,
                self.arena.residual_f32.offset,
                true,
                self.arena.verify_windows[visit_idx][2],
                opts.save_verify_windows,
                rows,
                Arch.hidden_size,
                Arch.hidden_size,
                0,
            );

            self.setABuf(self.arena.residual_f32, 0);
            self.setABuf(self.arena.blocks_buf, 1);
            self.setWBuf(lw.mlp_input_query, 2);
            if (vis.loop_pass == 0) {
                self.setWBuf(lw.mlp_norm, 3);
                self.setABuf(self.arena.xq_bf16, 4);
                c.ink_metal_set_buf(self.ctx, null, 0, 5);
                c.ink_metal_set_buf(self.ctx, null, 0, 6);
                c.ink_metal_set_buf(self.ctx, null, 0, 7);
            } else {
                c.ink_metal_set_buf(self.ctx, null, 0, 3);
                self.setABuf(self.arena.mix_f32, 4);
                self.setABuf(self.arena.messages_f32, 5);
                self.setABuf(self.arena.loop_ux_bf16, 6);
                self.setABuf(self.arena.loop_um_bf16, 7);
            }
            const mlp_ap = InkAttnResParams{
                .rows = rows,
                .n_blocks = n_blocks,
                .n_queries = 1,
                .block_stride = block_stride_elems,
                ._pad0 = if (vis.loop_pass == 0) 1 else 0,
            };
            self.setBytes(InkAttnResParams, &mlp_ap, 8);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.mlp_prep_fused, rows, 1, 1, 256, 1, 1);

            if (vis.loop_pass > 0) {
                self.dispatchLoopGate64Core(
                    lw,
                    rows,
                    1,
                    3,
                    3,
                    false,
                    true,
                    lw.mlp_norm,
                    .{},
                    .{},
                    self.arena.xq_bf16,
                    .{},
                    .{},
                );
            }

            // MoE: 32-core parallel router (rows <= 8) / Metal 4 NAX router (rows > 8) -> Decode/Verify vs NAX Prefill!
            const moe_p = InkMoeParams{
                .rows = rows,
                .mode = @backingInt(lw.w13.mode),
                ._pad0 = 1,
            };
            self.setABuf(self.arena.xq_bf16, 0);
            self.setWBuf(lw.router_weight, 1);
            self.setABuf(self.arena.router_logits, 2);
            self.setBytes(InkMoeParams, &moe_p, 3);
            if (rows <= 8) {
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_route_logits, 32, rows, 1, 128, 1, 1);
            } else {
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_route_logits_nax, 4, (rows + 31) / 32, 1, 64, 1, 1);
            }

            self.setABuf(self.arena.router_logits, 0);
            self.setWBuf(lw.router_bias, 1);
            self.setABuf(self.arena.topk_idx, 2);
            self.setABuf(self.arena.topk_weights, 3);
            self.setBytes(InkMoeParams, &moe_p, 4);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_route_select, rows, 1, 1, 32, 1, 1);

            if (rows <= 8) {
                self.dispatchDecodeW13(lw, &moe_p);
                self.dispatchDecodeW2(lw, &moe_p, visit_idx, opts.save_verify_windows);
            } else {
                const max_tiles: u32 = 128 + ((rows * @as(u32, Arch.top_k)) / 64);

                self.setABuf(self.arena.topk_idx, 0);
                self.setABuf(self.arena.moe_tile_count, 1);
                self.setABuf(self.arena.moe_tiles, 2);
                self.setABuf(self.arena.moe_rmap, 3);
                self.setBytes(InkMoeParams, &moe_p, 4);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_build_tiles, 1, 1, 1, 256, 1, 1);

                self.setABuf(self.arena.xq_bf16, 0);
                self.setABuf(self.arena.moe_tile_count, 1);
                self.setABuf(self.arena.moe_tiles, 2);
                self.setABuf(self.arena.moe_rmap, 3);
                self.setWBuf(lw.w13.weight, 4);
                self.setWBuf(lw.w13.scales, 5);
                self.setWBuf(lw.w13.biases, 6);
                self.setWBuf(lw.w13.global_scale, 7);
                self.setABuf(self.arena.moe_act, 8);
                self.setBytes(InkMoeParams, &moe_p, 9);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_w13_prefill, 36, max_tiles, 1, 128, 1, 1);

                self.setABuf(self.arena.moe_act, 0);
                self.setABuf(self.arena.moe_tile_count, 1);
                self.setABuf(self.arena.moe_tiles, 2);
                self.setABuf(self.arena.moe_rmap, 3);
                self.setWBuf(lw.w2.weight, 4);
                self.setWBuf(lw.w2.scales, 5);
                self.setWBuf(lw.w2.biases, 6);
                self.setABuf(self.arena.moe_slot_out, 7);
                self.setBytes(InkMoeParams, &moe_p, 8);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_w2_prefill, 36, max_tiles, 1, 128, 1, 1);

                if (rows <= 16) {
                    self.setABuf(self.arena.moe_slot_out, 0);
                    self.setABuf(self.arena.topk_idx, 1);
                    self.setABuf(self.arena.topk_weights, 2);
                    self.setWBuf(lw.w2.global_scale, 3);
                    self.setABuf(self.arena.mlp_out_f32, 4);
                    self.setBytes(InkMoeParams, &moe_p, 5);
                    c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_sum_slots, 9, rows, 1, 256, 1, 1);
                } else {
                    const strip: u32 = if (rows <= 512) 32 else 64;
                    const num_strips: u32 = (rows + strip - 1) / strip;
                    self.setABuf(self.arena.moe_slot_out, 0);
                    self.setABuf(self.arena.topk_idx, 1);
                    self.setABuf(self.arena.topk_weights, 2);
                    self.setWBuf(lw.w2.global_scale, 3);
                    self.setWBuf(lw.mlp_conv, 4);
                    self.setABuf(self.arena.conv_states[cur_bank][visit_idx][3], 5);
                    self.setABuf(self.arena.conv_states[nxt_bank][visit_idx][3], 6);
                    self.setABuf(self.arena.residual_f32, 7);
                    self.setABuf(self.arena.h_buf, 8);
                    self.setBytes(InkMoeParams, &moe_p, 9);
                    c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_sum_conv_strip, 9, num_strips, 1, 64, 1, 1);
                }
            }

            if (rows > 8 and rows <= 16) {
                self.dispatchShortConv(
                    self.arena.mlp_out_f32.offset,
                    true,
                    lw.mlp_conv,
                    self.arena.conv_states[cur_bank][visit_idx][3],
                    self.arena.conv_states[nxt_bank][visit_idx][3],
                    self.arena.residual_f32.offset,
                    true,
                    self.arena.h_buf.offset,
                    false,
                    self.arena.verify_windows[visit_idx][3],
                    opts.save_verify_windows,
                    rows,
                    Arch.hidden_size,
                    Arch.hidden_size,
                    0,
                );
            }
        }

        // 3. Final Attention-Residual Mix + Final RMSNorm (fused 1-dispatch!)
        self.setABuf(self.arena.h_buf, 0);
        self.setABuf(self.arena.blocks_buf, 1);
        self.setWBuf(self.weights.final_input_query, 2);
        self.setWBuf(self.weights.final_norm, 3);
        c.ink_metal_set_buf(self.ctx, null, 0, 4);
        c.ink_metal_set_buf(self.ctx, null, 0, 5);
        self.setABuf(self.arena.h_buf, 6);
        c.ink_metal_set_buf(self.ctx, null, 0, 7);
        c.ink_metal_set_buf(self.ctx, null, 0, 8);
        const fp = InkAttnResParams{
            .rows = rows,
            .n_blocks = n_blocks,
            .n_queries = 1,
            .block_stride = block_stride_elems,
            ._pad0 = 0,
            ._pad1 = 0,
        };
        self.setBytes(InkAttnResParams, &fp, 9);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.pre_attn_unlooped, rows, 1, 1, 256, 1, 1);

        if (opts.capture_dspark) {
            self.dispatchStoreTap(self.arena.h_buf.offset, self.arena.dspark_captures.offset, rows, 3, 4);
        }
        if (opts.capture_debug_visits) {
            self.dispatchStoreTap(last_row_h_off, self.arena.debug_captures.offset, 1, 6, 7);
        }

        // 4. LM Head + Logit Softcap + GPU Argmax
        if (opts.need_logits) {
            const logit_rows: u32 = if (opts.all_rows_logits) rows else 1;
            const h_src_off = if (opts.all_rows_logits)
                self.arena.h_buf.offset
            else
                last_row_h_off;

            self.dispatchQmm(h_src_off, self.weights.lm_head, self.arena.logits_raw_bf16.offset, logit_rows);

            const lp = InkLogitParams{ .rows = logit_rows };
            if (opts.compute_f32_logits) {
                self.setABuf(self.arena.logits_raw_bf16, 0);
                self.setABuf(self.arena.logits_f32, 1);
                self.setBytes(InkLogitParams, &lp, 2);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.logit_softcap, 1024, logit_rows, 1, 256, 1, 1);

                self.setABuf(self.arena.logits_f32, 0);
                self.setABuf(self.arena.out_tokens, 1);
                self.setBytes(InkLogitParams, &lp, 2);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.argmax_rows, logit_rows, 1, 1, 256, 1, 1);
            } else {
                self.dispatchLogitArgmax(&lp);
            }
        }

        self.seq_len = pos_before + rows;
        if (rows > 16) self.conv_bank ^= 1;
    }

    pub fn forwardStep(self: *Engine, tokens: []const u32, opts: ForwardOptions) !f64 {
        if (tokens.len == 0 or tokens.len > StateArena.max_batch) return error.InvalidBatchSize;
        const tok_dst = self.arena.sliceMut(i32, self.arena.token_ids);
        for (tokens, 0..) |t, i| tok_dst[i] = @intCast(t);

        c.ink_metal_begin(self.ctx, 0);
        try self.encodeBackboneForward(@intCast(tokens.len), opts);
        return c.ink_metal_commit_wait(self.ctx);
    }

    fn deferRollback(self: *Engine, accepted: u32, num_drafts: u32) void {
        if (accepted >= num_drafts) return;
        self.seq_len -= num_drafts - accepted;
        self.pending_keep_offset = accepted + 1;
    }

    fn encodePendingRollback(self: *Engine) void {
        if (self.pending_keep_offset == 0) return;
        // StateArena.bump does not insert padding between these aligned channel rows.
        comptime {
            std.debug.assert(Arch.dkv * @sizeOf(f32) % 256 == 0);
            std.debug.assert(Arch.hidden_size * @sizeOf(f32) % 256 == 0);
        }
        self.setABuf(self.arena.verify_windows[0][0], 0);
        self.setABuf(self.arena.conv_states[self.conv_bank][0][0], 1);
        self.setBytes(InkBatchedRollbackParams, &.{ .keep_offset = self.pending_keep_offset }, 2);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.conv_rollback_batched, (@max(Arch.dkv, Arch.hidden_size) + 255) / 256, 4, Arch.num_visits, 256, 1, 1);
        self.pending_keep_offset = 0;
    }

    pub fn rollbackVerify(self: *Engine, accepted: u32, num_drafts: u32) f64 {
        self.deferRollback(accepted, num_drafts);
        if (self.pending_keep_offset == 0) return 0;
        c.ink_metal_begin(self.ctx, 0);
        self.encodePendingRollback();
        return c.ink_metal_commit_wait(self.ctx);
    }

    pub fn finishPendingState(self: *Engine) void {
        if (self.pending_keep_offset == 0 and self.pending_dspark_rows == 0) return;
        c.ink_metal_begin(self.ctx, 0);
        self.encodePendingRollback();
        self.encodePendingCapture();
        _ = c.ink_metal_commit_wait(self.ctx);
    }

    // ------------------------------------------------------------------------
    // DSpark Bundled Block Drafter (Full-Vocab Q4, 100% Recall!)
    // ------------------------------------------------------------------------

    pub fn encodeDSparkContextAppend(
        self: *Engine,
        captures_off: usize,
        n_rows: u32,
        base_pos: u32,
        update_markov_rows_f: bool,
    ) void {
        if (n_rows == 0) return;
        const dw = &(self.weights.dspark orelse return);

        for (0..Arch.dspark_layers) |l| {
            const dl = &dw.layers[l];

            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, captures_off, 0);
            self.setABuf(self.arena.dspark_alphas[l], 1);
            self.setWBuf(dl.dflare_norm, 2);
            self.setABuf(self.arena.dspark_ctx_mixed, 3);
            const mp = InkDsparkMixParams{ .rows = n_rows };
            self.setBytes(InkDsparkMixParams, &mp, 4);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_mix_rmsnorm, n_rows, 1, 1, 256, 1, 1);

            self.dispatchQmm(self.arena.dspark_ctx_mixed.offset, dl.k_proj_ctx, self.arena.dspark_ctx_k.offset, n_rows);
            self.dispatchQmm(self.arena.dspark_ctx_mixed.offset, dl.v_proj_ctx, self.arena.dspark_ctx_v.offset, n_rows);

            self.setABuf(self.arena.dspark_ctx_k, 0);
            self.setWBuf(dl.k_norm_ctx, 1);
            self.setABuf(self.arena.dspark_k_ring[l], 2);
            const rp = InkRopeParams{
                .rows = n_rows,
                .n_heads = Arch.n_kv_heads,
                .pos_offset = base_pos,
                .apply_norm = 1,
                .out_cap = StateArena.dspark_ctx_cap,
                .ring_write_pos = base_pos % StateArena.dspark_ctx_cap,
            };
            self.setBytes(InkRopeParams, &rp, 3);
            const rope_tgs = @min(@as(u32, 512), @max(@as(u32, 1), (n_rows * @as(u32, Arch.n_kv_heads) + 7) / 8));
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.rope_qk, rope_tgs, 1, 1, 256, 1, 1);

            self.setABuf(self.arena.dspark_ctx_v, 0);
            self.setABuf(self.arena.dspark_v_ring[l], 1);
            const kvp = InkDsparkKvCopyParams{
                .rows = n_rows,
                .ring_cap = StateArena.dspark_ctx_cap,
                .ring_write_pos = base_pos % StateArena.dspark_ctx_cap,
            };
            self.setBytes(InkDsparkKvCopyParams, &kvp, 2);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_kv_append, 4, n_rows, 1, 256, 1, 1);
        }

        if (update_markov_rows_f) {
            const last_cap_off = captures_off + @as(usize, n_rows - 1) * 4 * Arch.hidden_size * 2;
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, last_cap_off, 0);
            self.setABuf(self.arena.dspark_alphas[Arch.dspark_layers], 1);
            self.setWBuf(dw.markov_dflare_norm, 2);
            self.setABuf(self.arena.dspark_rows_f, 3);
            const mrp = InkDsparkMixParams{ .rows = 1 };
            self.setBytes(InkDsparkMixParams, &mrp, 4);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_mix_rmsnorm, 1, 1, 1, 256, 1, 1);
        }

        self.dspark_ctx_total = base_pos + n_rows;
    }

    fn encodePendingCapture(self: *Engine) void {
        if (self.pending_dspark_rows > 0) {
            self.encodeDSparkContextAppend(
                self.pending_dspark_offset,
                self.pending_dspark_rows,
                self.pending_dspark_pos,
                true,
            );
            self.pending_dspark_rows = 0;
        }
    }

    pub fn encodeDSparkDraft(
        self: *Engine,
        depth: u32,
        use_fast_q4_head: bool,
    ) void {
        const dw = &(self.weights.dspark orelse return);
        const clamped_depth = @min(@max(depth, 1), @as(u32, Arch.dspark_max_drafts));

        self.encodePendingCapture();

        const B: u32 = Arch.dspark_block_size; // 8
        const block_elems: u32 = B * Arch.hidden_size;

        self.setABuf(self.arena.dspark_anchor, 0);
        self.setWBuf(self.weights.embed_w, 1);
        self.setWBuf(self.weights.embed_scales, 2);
        self.setWBuf(self.weights.embed_biases, 3);
        self.setWBuf(self.weights.embed_norm, 4);
        self.setWBuf(dw.mask_embed, 5);
        self.setABuf(self.arena.dspark_h, 6);
        const emb_p = InkDsparkEmbedParams{};
        self.setBytes(InkDsparkEmbedParams, &emb_p, 7);
        c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_embed_block, B, 1, 1, 256, 1, 1);

        for (0..Arch.dspark_layers) |l| {
            const dl = &dw.layers[l];

            self.dispatchRmsNormBf16(self.arena.dspark_h.offset, dl.input_layernorm, self.arena.dspark_norm.offset, B, false, 0, 0);

            // Fused DSpark Q+K+V Q8 launch (reads dspark_norm once via SRAM!)
            self.setABuf(self.arena.dspark_norm, 0);
            c.ink_metal_set_buf(self.ctx, null, 0, 1);
            c.ink_metal_set_buf(self.ctx, null, 0, 2);
            self.setWBuf(dl.q_proj.weight, 3);
            self.setWBuf(dl.q_proj.scales, 4);
            self.setWBuf(dl.q_proj.biases, 5);
            self.setWBuf(dl.k_proj.weight, 6);
            self.setWBuf(dl.k_proj.scales, 7);
            self.setWBuf(dl.k_proj.biases, 8);
            self.setWBuf(dl.v_proj.weight, 9);
            self.setWBuf(dl.v_proj.scales, 10);
            self.setWBuf(dl.v_proj.biases, 11);
            self.setABuf(self.arena.dspark_q, 12);
            self.setABuf(self.arena.dspark_k, 13);
            self.setABuf(self.arena.dspark_v, 14);
            const dqkv = InkFusedQkvGemmParams{ .rows = B, .variant = 2 };
            self.setBytes(InkFusedQkvGemmParams, &dqkv, 15);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qmm_qkv_fused, 320, 1, 1, 128, 1, 1);

            self.setABuf(self.arena.dspark_q, 0);
            self.setWBuf(dl.q_norm, 1);
            const rqp = InkRopeParams{
                .rows = B,
                .n_heads = Arch.n_heads,
                .pos_offset = self.dspark_ctx_total,
                .apply_norm = 1,
            };
            self.setBytes(InkRopeParams, &rqp, 2);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.rope_inplace, 24, 1, 1, 256, 1, 1);

            self.setABuf(self.arena.dspark_k, 0);
            self.setWBuf(dl.k_norm, 1);
            const rkp = InkRopeParams{
                .rows = B,
                .n_heads = Arch.n_kv_heads,
                .pos_offset = self.dspark_ctx_total,
                .apply_norm = 1,
            };
            self.setBytes(InkRopeParams, &rkp, 2);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.rope_inplace, 8, 1, 1, 256, 1, 1);

            self.setABuf(self.arena.dspark_q, 0);
            self.setABuf(self.arena.dspark_k_ring[l], 1);
            self.setABuf(self.arena.dspark_v_ring[l], 2);
            self.setABuf(self.arena.dspark_k, 3);
            self.setABuf(self.arena.dspark_v, 4);
            self.setABuf(self.arena.dspark_attn_out, 5);
            const dap = InkDsparkAttnParams{
                .ctx_total = self.dspark_ctx_total,
                .ctx_cap = StateArena.dspark_ctx_cap,
            };
            self.setBytes(InkDsparkAttnParams, &dap, 6);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_attention, 24, B, 1, 128, 1, 1);

            self.dispatchQmm(self.arena.dspark_attn_out.offset, dl.o_proj, self.arena.dspark_o_out.offset, B);

            self.setABuf(self.arena.dspark_h, 0);
            self.setABuf(self.arena.dspark_o_out, 1);
            self.setABuf(self.arena.dspark_h, 2);
            self.setBytes(u32, &block_elems, 3);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.residual_add_bf16, 72, 1, 1, 256, 1, 1);

            self.dispatchRmsNormBf16(self.arena.dspark_h.offset, dl.post_attention_layernorm, self.arena.dspark_norm.offset, B, false, 0, 0);

            // Fused DSpark Gate + Up + SwiGLU (1 launch instead of 3, skips 2x147KB DRAM round-trips!)
            self.setABuf(self.arena.dspark_norm, 0);
            self.setWBuf(dl.gate_proj.weight, 1);
            self.setWBuf(dl.gate_proj.scales, 2);
            self.setWBuf(dl.gate_proj.biases, 3);
            self.setWBuf(dl.up_proj.weight, 4);
            self.setWBuf(dl.up_proj.scales, 5);
            self.setWBuf(dl.up_proj.biases, 6);
            self.setABuf(self.arena.dspark_swiglu, 7);
            self.setBytes(u32, &B, 8);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_mlp_fused, 576, 1, 1, 128, 1, 1);

            self.dispatchQmm(self.arena.dspark_swiglu.offset, dl.down_proj, self.arena.dspark_down.offset, B);

            self.setABuf(self.arena.dspark_h, 0);
            self.setABuf(self.arena.dspark_down, 1);
            self.setABuf(self.arena.dspark_h, 2);
            self.setBytes(u32, &block_elems, 3);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.residual_add_bf16, 72, 1, 1, 256, 1, 1);
        }

        // 4. Final Draft Norm + Full-Vocab Base Logits (Q4 fast draft_lm_head vs Q8 target lm_head)
        self.dispatchRmsNormBf16(self.arena.dspark_h.offset, dw.norm, self.arena.dspark_norm.offset, B, false, 0, 0);
        const draft_hidden_off = self.arena.dspark_norm.offset + Arch.hidden_size * 2;
        const head_ref = if (use_fast_q4_head) dw.draft_lm_head else self.weights.lm_head;
        self.dispatchQmm(draft_hidden_off, head_ref, self.arena.logits_raw_bf16.offset, clamped_depth);

        // 5. 256-TG Parallel Full-Vocabulary Q4 Markov RNN Greedy Head across `0 .. clamped_depth - 1`
        const score_tgs: u32 = 256;
        var step: u32 = 0;
        while (step < clamped_depth) : (step += 1) {
            const mkp = InkMarkovParams{
                .step = step,
                .draft_vocab = Arch.unpadded_vocab_size,
                .rnn_mode = @backingInt(dw.rnn_proj.mode),
                .fold_mode = @backingInt(dw.fold_weight.mode),
                .use_vocab_map = 0,
                .base_is_pruned = 0,
                .num_score_tgs = score_tgs,
            };

            self.setABuf(self.arena.dspark_anchor, 0);
            self.setABuf(self.arena.dspark_draft_tokens, 1);
            self.setABuf(self.arena.dspark_rnn_state, 2);
            self.setWBuf(dw.markov_w1, 3);
            c.ink_metal_set_buf(self.ctx, self.arena.metal_buf, draft_hidden_off, 4);
            self.setABuf(self.arena.dspark_rows_f, 5);
            self.setWBuf(dw.rnn_proj.weight, 6);
            self.setWBuf(dw.rnn_proj.scales, 7);
            self.setWBuf(dw.rnn_proj.biases, 8);
            self.setWBuf(dw.rnn_proj_bias, 9);
            self.setABuf(self.arena.dspark_rnn_proj, 10);
            self.setBytes(InkMarkovParams, &mkp, 11);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_markov_rnn, 24, 1, 1, 256, 1, 1);

            self.setABuf(self.arena.dspark_rnn_proj, 0);
            self.setABuf(self.arena.dspark_rnn_state, 1);
            self.setABuf(self.arena.dspark_rnn_latent, 2);
            self.setBytes(InkMarkovParams, &mkp, 3);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_markov_gate, 1, 1, 1, 256, 1, 1);

            self.setABuf(self.arena.dspark_rnn_latent, 0);
            self.setWBuf(dw.fold_weight.weight, 1);
            self.setWBuf(dw.fold_weight.scales, 2);
            self.setWBuf(dw.fold_weight.biases, 3);
            self.setWBuf(dw.fold_bias, 4);
            self.setABuf(self.arena.logits_raw_bf16, 5);
            c.ink_metal_set_buf(self.ctx, null, 0, 6);
            self.setABuf(self.arena.dspark_tg_best_val, 7);
            self.setABuf(self.arena.dspark_tg_best_tok, 8);
            self.setBytes(InkMarkovParams, &mkp, 9);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_markov_score_tile, score_tgs, 1, 1, 256, 1, 1);

            self.setABuf(self.arena.dspark_tg_best_val, 0);
            self.setABuf(self.arena.dspark_tg_best_tok, 1);
            self.setABuf(self.arena.dspark_draft_tokens, 2);
            self.setBytes(InkMarkovParams, &mkp, 3);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.dspark_markov_select, 1, 1, 1, 256, 1, 1);
        }
    }

    pub fn draftBlock(
        self: *Engine,
        anchor_token: u32,
        depth: u32,
        use_fast_q4_head: bool,
        out_drafts: []u32,
    ) f64 {
        const clamped = @min(@min(depth, @as(u32, Arch.dspark_max_drafts)), @as(u32, @intCast(out_drafts.len)));
        if (clamped == 0 or self.weights.dspark == null) return 0.0;

        self.arena.sliceMut(u32, self.arena.dspark_anchor)[0] = anchor_token;

        c.ink_metal_begin(self.ctx, 0);
        self.encodeDSparkDraft(clamped, use_fast_q4_head);
        const gpu_ms = c.ink_metal_commit_wait(self.ctx);

        const drafts_src = self.arena.slice(u32, self.arena.dspark_draft_tokens);
        @memcpy(out_drafts[0..clamped], drafts_src[0..clamped]);
        return gpu_ms;
    }

    // ------------------------------------------------------------------------
    // Chunked Prefill & Speculative Decode Loop
    // ------------------------------------------------------------------------

    pub fn prefill(self: *Engine, prompt_ids: []const u32, use_dspark: bool) !u32 {
        return self.prefillChunked(prompt_ids, use_dspark, StateArena.max_batch);
    }

    pub fn prefillChunked(self: *Engine, prompt_ids: []const u32, use_dspark: bool, max_chunk: usize) !u32 {
        return self.prefillChunkedWithCache(prompt_ids, 0, use_dspark, max_chunk, null, null, null);
    }

    /// Chunked prefill supporting incremental continuation from a restored prefix (`start_offset > 0`),
    /// optional mid-prefill system-prefix checkpointing (`checkpoint_pos`), and per-chunk cancellation/heartbeat.
    pub fn prefillChunkedWithCache(
        self: *Engine,
        prompt_ids: []const u32,
        start_offset: usize,
        use_dspark: bool,
        max_chunk: usize,
        checkpoint_pos: ?usize,
        cache_opt: ?*PrefixStateCache,
        sink_opt: ?srv_mod.TokenSink,
    ) !u32 {
        if (prompt_ids.len == 0 or start_offset >= prompt_ids.len) return error.EmptyPrompt;
        const effective_chunk = @max(@as(usize, 1), @min(max_chunk, StateArena.max_batch));
        if (start_offset == 0) {
            self.resetState();
        } else {
            std.debug.assert(self.seq_len == start_offset);
        }

        const total = prompt_ids.len;
        const dspark_active = use_dspark and (self.weights.dspark != null);
        const ctx_keep_start: usize = if (total > Arch.dspark_window - 1) (total - (Arch.dspark_window - 1)) else 0;

        const eff_cp: ?usize = if (cache_opt != null) blk: {
            if (checkpoint_pos) |cp| {
                if (cp > start_offset and cp < total and cp >= 512) break :blk cp;
            }
            break :blk null;
        } else null;
        const cp_dspark_start: usize = if (eff_cp) |cp|
            (if (cp > Arch.dspark_window - 1) (cp - (Arch.dspark_window - 1)) else 0)
        else
            total;

        var offset: usize = start_offset;
        while (offset < total) {
            if (sink_opt) |sink| {
                if (sink.isCancelled()) {
                    self.finishPendingState();
                    return error.ClientDisconnected;
                }
                sink.heartbeat() catch {
                    self.finishPendingState();
                    return error.ClientDisconnected;
                };
            }

            var chunk_len: usize = @min(effective_chunk, total - offset);
            if (eff_cp) |cp| {
                if (offset < cp and offset + chunk_len > cp) {
                    chunk_len = cp - offset;
                }
            }
            const chunk_end = offset + chunk_len;
            const is_last = (chunk_end == total);
            const is_cp = (eff_cp != null and chunk_end == eff_cp.?);

            const need_final_dspark = dspark_active and (chunk_end > ctx_keep_start);
            const need_cp_dspark = dspark_active and (eff_cp != null) and (offset < eff_cp.?) and (chunk_end > cp_dspark_start);
            const chunk_has_dspark_ctx = need_final_dspark or need_cp_dspark;

            const tok_dst = self.arena.sliceMut(i32, self.arena.token_ids);
            for (prompt_ids[offset..chunk_end], 0..) |t, i| tok_dst[i] = @intCast(t);

            c.ink_metal_begin(self.ctx, 0);
            try self.encodeBackboneForward(@intCast(chunk_len), .{
                .capture_dspark = chunk_has_dspark_ctx,
                .need_logits = is_last,
                .all_rows_logits = false,
                .compute_f32_logits = false,
            });

            if (chunk_has_dspark_ctx) {
                const keep_start: usize = if (need_cp_dspark and need_final_dspark)
                    @min(cp_dspark_start, ctx_keep_start)
                else if (need_cp_dspark)
                    cp_dspark_start
                else
                    ctx_keep_start;
                const skip_in_chunk: usize = if (offset < keep_start) (keep_start - offset) else 0;
                const cap_off = self.arena.dspark_captures.offset + skip_in_chunk * 4 * Arch.hidden_size * 2;
                const n_ctx: u32 = @intCast(chunk_len - skip_in_chunk);
                const base_pos: u32 = @intCast(offset + skip_in_chunk);
                self.encodeDSparkContextAppend(cap_off, n_ctx, base_pos, is_last or is_cp);
            } else if (dspark_active) {
                self.dspark_ctx_total = @intCast(chunk_end);
            }

            _ = c.ink_metal_commit_wait(self.ctx);
            offset = chunk_end;

            if (is_cp) {
                if (cache_opt) |cache| {
                    cache.saveFromEngine(self, prompt_ids[0..offset], null, .system_checkpoint, dspark_active) catch {};
                }
            }
        }

        return self.arena.slice(u32, self.arena.out_tokens)[0];
    }

    pub fn generateTokens(
        self: *Engine,
        prompt_ids: []const u32,
        opts: GenerateOptions,
        out_ids: ?*std.ArrayList(u32),
        sink_opt: ?srv_mod.TokenSink,
        tok_opt: ?*const Tokenizer,
    ) !GenerateResult {
        if (opts.max_new_tokens == 0) {
            return .{
                .prompt_tokens = @intCast(prompt_ids.len),
                .cached_tokens = 0,
                .generated_tokens = 0,
                .prefill_ms = 0,
                .decode_ms = 0,
                .ttft_ms = 0,
                .prefill_tps = 0,
                .decode_tps = 0,
                .cycles = 0,
                .total_drafted = 0,
                .total_accepted = 0,
                .accept_rate = 0,
                .stopped_by_eos = false,
            };
        }

        if (sink_opt) |sink| {
            if (sink.isCancelled()) return error.ClientDisconnected;
        }

        const fixed_depth: ?u32 = if (opts.draft_depth_override) |ov| ov else self.config.fixed_draft_depth;
        const use_fast_q4 = opts.use_pruned_vocab_override orelse self.config.use_fast_q4_draft_head;
        const dspark_enabled = (self.weights.dspark != null) and (fixed_depth == null or fixed_depth.? > 0);
        var controller = DepthController.init(fixed_depth, self.config.max_draft_depth);

        const t0 = monotonicNs();
        var cached_tokens: usize = 0;
        var cur_tok: u32 = 0;
        var ran_prefill = false;

        if (opts.prefix_cache) |cache| {
            const rest = cache.restoreToEngine(self, prompt_ids, dspark_enabled);
            cached_tokens = rest.matched_tokens;
            if (rest.exact_next_token) |nt| {
                cur_tok = nt;
            } else {
                cur_tok = try self.prefillChunkedWithCache(
                    prompt_ids,
                    cached_tokens,
                    dspark_enabled,
                    StateArena.max_batch,
                    opts.system_checkpoint_len,
                    if (opts.save_prefix_cache) cache else null,
                    sink_opt,
                );
                ran_prefill = true;
            }
        } else {
            cur_tok = try self.prefillChunkedWithCache(
                prompt_ids,
                0,
                dspark_enabled,
                StateArena.max_batch,
                null,
                null,
                sink_opt,
            );
            ran_prefill = true;
        }

        const t_after_prefill = monotonicNs();
        const prefill_ms = @as(f64, @floatFromInt(t_after_prefill - t0)) / 1e6;

        const track_gen_for_cache = opts.save_prefix_cache and opts.prefix_cache != null;
        var gen_history: std.ArrayList(u32) = .empty;
        defer gen_history.deinit(self.allocator);

        var emitted: u32 = 0;
        var stopped_by_eos = false;
        var cancelled = false;

        if (out_ids) |list| try list.append(self.allocator, cur_tok);
        if (track_gen_for_cache) gen_history.append(self.allocator, cur_tok) catch {};
        emitted += 1;

        var first_emit_err: ?anyerror = null;
        if (sink_opt) |sink| {
            if (tok_opt) |t| {
                if (sink.emitToken(t, cur_tok)) |keep| {
                    if (!keep and opts.stop_on_eos) stopped_by_eos = true;
                } else |err| {
                    first_emit_err = err;
                }
            }
        }

        // Save prompt-end snapshot AFTER emitting token 0 (keeps TTFT low, and preserves the cache entry
        // even if the client timed out right at token 0 so an immediate retry hits 100% cache!).
        if (ran_prefill and opts.save_prefix_cache) {
            if (opts.prefix_cache) |cache| {
                cache.saveFromEngine(self, prompt_ids, cur_tok, .prompt_end, dspark_enabled) catch {};
            }
        }
        if (first_emit_err) |err| return err;

        if (opts.stop_on_eos and (cur_tok == SpecialTokens.content_model_end_sampling or cur_tok == SpecialTokens.endoftext)) {
            stopped_by_eos = true;
        }

        const t_decode_start = monotonicNs();
        var drafts: [Arch.dspark_max_drafts]u32 = undefined;
        var verify_batch: [Arch.dspark_block_size]u32 = undefined;

        errdefer self.finishPendingState();
        while (!stopped_by_eos and emitted < opts.max_new_tokens) {
            if (sink_opt) |sink| {
                if (sink.isCancelled()) {
                    cancelled = true;
                    break;
                }
            }

            const remaining = opts.max_new_tokens - emitted;
            const req_depth: u32 = if (dspark_enabled) @min(controller.nextDepth(), remaining - 1) else 0;

            if (!dspark_enabled or req_depth == 0) {
                verify_batch[0] = cur_tok;
                const step_ms = try self.forwardStep(verify_batch[0..1], .{
                    .capture_dspark = dspark_enabled,
                    .need_logits = true,
                    .all_rows_logits = false,
                });
                if (dspark_enabled) {
                    self.pending_dspark_offset = self.arena.dspark_captures.offset;
                    self.pending_dspark_rows = 1;
                    self.pending_dspark_pos = self.seq_len - 1;
                }
                const next_tok = self.arena.slice(u32, self.arena.out_tokens)[0];
                controller.recordCycle(0, 0, @floatCast(step_ms));

                cur_tok = next_tok;
                if (out_ids) |list| try list.append(self.allocator, cur_tok);
                if (track_gen_for_cache) gen_history.append(self.allocator, cur_tok) catch {};
                emitted += 1;
                if (sink_opt) |sink| {
                    const keep = if (tok_opt) |t| try sink.emitToken(t, cur_tok) else true;
                    if (!keep and opts.stop_on_eos) {
                        stopped_by_eos = true;
                        break;
                    }
                }
                if (opts.stop_on_eos and (cur_tok == SpecialTokens.content_model_end_sampling or cur_tok == SpecialTokens.endoftext)) {
                    stopped_by_eos = true;
                    break;
                }
            } else {
                const verify_len: u32 = 1 + req_depth;
                const pos_before_verify = self.seq_len;

                // Single-Command-Buffer Draft + On-GPU Token Stitch + Target Verify!
                // Zero mid-cycle GPU->CPU->GPU round-trip!
                self.arena.sliceMut(u32, self.arena.dspark_anchor)[0] = cur_tok;
                self.arena.sliceMut(i32, self.arena.token_ids)[0] = @intCast(cur_tok);

                if (self.seq_len + verify_len > self.arena.full_cap) return error.ContextOverflow;
                c.ink_metal_begin(self.ctx, 0);
                self.encodePendingRollback();
                self.encodeDSparkDraft(req_depth, use_fast_q4);
                self.dispatchCopyU32(
                    self.arena.dspark_draft_tokens.offset,
                    self.arena.token_ids.offset + @sizeOf(i32),
                    req_depth,
                );
                try self.encodeBackboneForward(verify_len, .{
                    .capture_dspark = true,
                    .need_logits = true,
                    .all_rows_logits = true,
                    .save_verify_windows = true,
                });
                const cycle_ms = c.ink_metal_commit_wait(self.ctx);

                const drafts_src = self.arena.slice(u32, self.arena.dspark_draft_tokens);
                @memcpy(drafts[0..req_depth], drafts_src[0..req_depth]);
                const target_out = self.arena.slice(u32, self.arena.out_tokens);
                var accepted: u32 = 0;
                // Publish only committed rows, including on EOS or a sink error.
                defer {
                    self.deferRollback(accepted, req_depth);
                    self.pending_dspark_offset = self.arena.dspark_captures.offset;
                    self.pending_dspark_rows = accepted + 1;
                    self.pending_dspark_pos = pos_before_verify;
                }
                var hit_eos = false;

                while (accepted < req_depth) {
                    const t_pred = target_out[accepted];
                    if (t_pred == drafts[accepted]) {
                        accepted += 1;
                        if (out_ids) |list| try list.append(self.allocator, t_pred);
                        if (track_gen_for_cache) gen_history.append(self.allocator, t_pred) catch {};
                        emitted += 1;
                        if (sink_opt) |sink| {
                            const keep = if (tok_opt) |t| try sink.emitToken(t, t_pred) else true;
                            if (!keep and opts.stop_on_eos) {
                                hit_eos = true;
                                break;
                            }
                        }
                        if (opts.stop_on_eos and (t_pred == SpecialTokens.content_model_end_sampling or t_pred == SpecialTokens.endoftext)) {
                            hit_eos = true;
                            break;
                        }
                        if (emitted >= opts.max_new_tokens) break;
                    } else {
                        break;
                    }
                }

                if (!hit_eos and emitted < opts.max_new_tokens) {
                    const bonus_tok = target_out[accepted];
                    cur_tok = bonus_tok;
                    if (out_ids) |list| try list.append(self.allocator, cur_tok);
                    if (track_gen_for_cache) gen_history.append(self.allocator, cur_tok) catch {};
                    emitted += 1;
                    if (sink_opt) |sink| {
                        const keep = if (tok_opt) |t| try sink.emitToken(t, cur_tok) else true;
                        if (!keep and opts.stop_on_eos) hit_eos = true;
                    }
                    if (opts.stop_on_eos and (cur_tok == SpecialTokens.content_model_end_sampling or cur_tok == SpecialTokens.endoftext)) {
                        hit_eos = true;
                    }
                }

                controller.recordCycle(req_depth, accepted, @floatCast(cycle_ms));

                if (hit_eos) {
                    stopped_by_eos = true;
                    break;
                }
            }
        }

        self.finishPendingState();
        if (cancelled) return error.ClientDisconnected;

        // Save completion-end snapshot (without overwriting prompt_end or system_checkpoint)
        // when at least 32 generated tokens were committed into the KV cache.
        if (track_gen_for_cache and self.seq_len > prompt_ids.len) {
            const fed_gen: usize = @as(usize, self.seq_len) - prompt_ids.len;
            if (fed_gen >= 32 and fed_gen <= gen_history.items.len) {
                if (opts.prefix_cache) |cache| {
                    if (self.allocator.alloc(u32, prompt_ids.len + fed_gen)) |full_toks| {
                        defer self.allocator.free(full_toks);
                        @memcpy(full_toks[0..prompt_ids.len], prompt_ids);
                        @memcpy(full_toks[prompt_ids.len..], gen_history.items[0..fed_gen]);
                        const next_after: ?u32 = if (fed_gen < gen_history.items.len) gen_history.items[fed_gen] else null;
                        cache.saveFromEngine(self, full_toks, next_after, .completion_end, dspark_enabled) catch {};
                    } else |_| {}
                }
            }
        }

        const t_end = monotonicNs();
        const decode_ms = @as(f64, @floatFromInt(t_end - t_decode_start)) / 1e6;
        const decode_tokens = if (emitted > 1) (emitted - 1) else 0;
        const uncached_tokens = prompt_ids.len - cached_tokens;
        const prefill_tps = if (prefill_ms > 0 and uncached_tokens > 0)
            (@as(f64, @floatFromInt(uncached_tokens)) * 1000.0 / prefill_ms)
        else
            0.0;
        const decode_tps = if (decode_ms > 0 and decode_tokens > 0)
            (@as(f64, @floatFromInt(decode_tokens)) * 1000.0 / decode_ms)
        else
            0.0;

        return .{
            .prompt_tokens = @intCast(prompt_ids.len),
            .cached_tokens = @intCast(cached_tokens),
            .generated_tokens = emitted,
            .prefill_ms = prefill_ms,
            .decode_ms = decode_ms,
            .ttft_ms = prefill_ms,
            .prefill_tps = prefill_tps,
            .decode_tps = decode_tps,
            .cycles = controller.cycles,
            .total_drafted = controller.total_drafted,
            .total_accepted = controller.total_accepted,
            .accept_rate = controller.acceptRate(),
            .stopped_by_eos = stopped_by_eos,
        };
    }

    // ------------------------------------------------------------------------
    // Stage-by-Stage Hardware GPU Profiler (`inkmax profile`)
    // ------------------------------------------------------------------------

    pub fn profileStep(self: *Engine, rows: u32, draft_depth: u32) !StageProfile {
        var prof = StageProfile{};

        self.resetState();
        var dummy: [512]u32 = undefined;
        for (&dummy, 0..) |*v, i| v.* = @intCast(100 + (i % 1000));
        _ = try self.prefill(&dummy, draft_depth > 0);

        var step_toks: [StateArena.max_batch]u32 = undefined;
        for (&step_toks, 0..) |*v, i| v.* = @intCast(500 + (i * 17) % 50000);

        const all_logits = (rows > 1) and (rows <= StateArena.max_logits_rows);
        const save_seq = self.seq_len;
        const save_bank = self.conv_bank;
        _ = try self.forwardStep(step_toks[0..rows], .{
            .capture_dspark = draft_depth > 0,
            .need_logits = true,
            .all_rows_logits = all_logits,
        });
        self.seq_len = save_seq;
        self.conv_bank = save_bank;

        var cb_times: [5]f64 = undefined;
        for (&cb_times) |*t| {
            self.seq_len = save_seq;
            self.conv_bank = save_bank;
            t.* = try self.forwardStep(step_toks[0..rows], .{
                .capture_dspark = draft_depth > 0,
                .need_logits = true,
                .all_rows_logits = all_logits,
            });
        }
        self.conv_bank = save_bank;
        std.mem.sort(f64, &cb_times, {}, std.sort.asc(f64));
        prof.single_cb_total_ms = cb_times[2];

        if (draft_depth > 0 and self.weights.dspark != null) {
            self.pending_dspark_offset = self.arena.dspark_captures.offset;
            self.pending_dspark_rows = 1;
            self.pending_dspark_pos = save_seq;
            var drafts: [7]u32 = undefined;
            var dt: [5]f64 = undefined;
            for (&dt) |*t| {
                self.pending_dspark_rows = 1;
                self.pending_dspark_pos = save_seq;
                t.* = self.draftBlock(89431, draft_depth, self.config.use_fast_q4_draft_head, drafts[0..draft_depth]);
            }
            std.mem.sort(f64, &dt, {}, std.sort.asc(f64));
            prof.dspark_draft_ms = dt[2];
        }

        // Populate realistic varied topk_idx across rows so MoE profile measures real expert coalescing!
        const tk_dst = self.arena.sliceMut(u32, self.arena.topk_idx);
        for (0..(rows * 8)) |idx| {
            const r = idx / 8;
            const k = idx % 8;
            if (rows <= 8) {
                tk_dst[idx] = @intCast(((k * 13) + (if (k < 4) 0 else r * 7)) % 128);
            } else {
                tk_dst[idx] = @intCast((r * 11 + k * 17) % 128);
            }
        }

        // Attention QMMs across actual 48 schedule visits (unique layer weights -> true DRAM BW!)
        c.ink_metal_begin(self.ctx, 0);
        for (self.schedule) |vis| {
            const lw = &self.weights.layers[vis.layer_idx];
            if (vis.is_sliding) {
                if (vis.loop_pass == 0) {
                    self.dispatchQmm(self.arena.xq_bf16.offset, lw.in_proj, self.arena.in_proj_buf.offset, rows);
                } else if (rows <= 8) {
                    self.setABuf(self.arena.xq_bf16, 0);
                    self.setABuf(self.arena.xk_bf16, 1);
                    self.setABuf(self.arena.xv_bf16, 2);
                    self.setWBuf(lw.in_proj.weight, 3);
                    self.setWBuf(lw.in_proj.scales, 4);
                    self.setWBuf(lw.in_proj.biases, 5);
                    c.ink_metal_set_buf(self.ctx, null, 0, 6);
                    c.ink_metal_set_buf(self.ctx, null, 0, 7);
                    c.ink_metal_set_buf(self.ctx, null, 0, 8);
                    c.ink_metal_set_buf(self.ctx, null, 0, 9);
                    c.ink_metal_set_buf(self.ctx, null, 0, 10);
                    c.ink_metal_set_buf(self.ctx, null, 0, 11);
                    self.setABuf(self.arena.in_proj_buf, 12);
                    self.setABuf(self.arena.k_proj_buf, 13);
                    self.setABuf(self.arena.v_proj_buf, 14);
                    const fqp = InkFusedQkvGemmParams{ .rows = rows, .variant = 1 };
                    self.setBytes(InkFusedQkvGemmParams, &fqp, 15);
                    c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qmm_qkv_fused, 538, 1, 1, 128, 1, 1);
                } else {
                    self.dispatchQmmQkvNax(lw, rows, 1);
                }
            } else if (rows <= 8) {
                self.setABuf(self.arena.xq_bf16, 0);
                self.setABuf(self.arena.xk_bf16, 1);
                self.setABuf(self.arena.xv_bf16, 2);
                self.setWBuf(lw.q_proj.weight, 3);
                self.setWBuf(lw.q_proj.scales, 4);
                self.setWBuf(lw.q_proj.biases, 5);
                self.setWBuf(lw.k_proj.weight, 6);
                self.setWBuf(lw.k_proj.scales, 7);
                self.setWBuf(lw.k_proj.biases, 8);
                self.setWBuf(lw.v_proj.weight, 9);
                self.setWBuf(lw.v_proj.scales, 10);
                self.setWBuf(lw.v_proj.biases, 11);
                self.setABuf(self.arena.in_proj_buf, 12);
                self.setABuf(self.arena.k_proj_buf, 13);
                self.setABuf(self.arena.v_proj_buf, 14);
                const fqp = InkFusedQkvGemmParams{ .rows = rows, .variant = 0 };
                self.setBytes(InkFusedQkvGemmParams, &fqp, 15);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.qmm_qkv_fused, 542, 1, 1, 128, 1, 1);
            } else {
                self.dispatchQmmQkvNax(lw, rows, 0);
            }
            self.dispatchQmm(self.arena.attn_out.offset, lw.o_proj, self.arena.o_out.offset, rows);
        }
        prof.attn_qmm_ms = c.ink_metal_commit_wait(self.ctx);

        const prof_max_tiles: u32 = 128 + ((rows * 8) / 64);

        c.ink_metal_begin(self.ctx, 0);
        for (self.schedule) |vis| {
            const lw = &self.weights.layers[vis.layer_idx];
            const mp = InkMoeParams{ .rows = rows, .mode = @backingInt(lw.w13.mode), ._pad0 = 1 };
            if (rows <= 8) {
                self.dispatchDecodeW13(lw, &mp);
            } else {
                self.setABuf(self.arena.topk_idx, 0);
                self.setABuf(self.arena.moe_tile_count, 1);
                self.setABuf(self.arena.moe_tiles, 2);
                self.setABuf(self.arena.moe_rmap, 3);
                self.setBytes(InkMoeParams, &mp, 4);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_build_tiles, 1, 1, 1, 256, 1, 1);

                self.setABuf(self.arena.xq_bf16, 0);
                self.setABuf(self.arena.moe_tile_count, 1);
                self.setABuf(self.arena.moe_tiles, 2);
                self.setABuf(self.arena.moe_rmap, 3);
                self.setWBuf(lw.w13.weight, 4);
                self.setWBuf(lw.w13.scales, 5);
                self.setWBuf(lw.w13.biases, 6);
                self.setWBuf(lw.w13.global_scale, 7);
                self.setABuf(self.arena.moe_act, 8);
                self.setBytes(InkMoeParams, &mp, 9);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_w13_prefill, 36, prof_max_tiles, 1, 128, 1, 1);
            }
        }
        prof.moe_w13_ms = c.ink_metal_commit_wait(self.ctx);

        c.ink_metal_begin(self.ctx, 0);
        for (self.schedule, 0..) |vis, visit| {
            const lw = &self.weights.layers[vis.layer_idx];
            const mp = InkMoeParams{ .rows = rows, .mode = @backingInt(lw.w2.mode), ._pad0 = 1 };
            if (rows <= 8) {
                self.dispatchDecodeW2(lw, &mp, visit, false);
            } else {
                self.setABuf(self.arena.moe_act, 0);
                self.setABuf(self.arena.moe_tile_count, 1);
                self.setABuf(self.arena.moe_tiles, 2);
                self.setABuf(self.arena.moe_rmap, 3);
                self.setWBuf(lw.w2.weight, 4);
                self.setWBuf(lw.w2.scales, 5);
                self.setWBuf(lw.w2.biases, 6);
                self.setABuf(self.arena.moe_slot_out, 7);
                self.setBytes(InkMoeParams, &mp, 8);
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_w2_prefill, 36, prof_max_tiles, 1, 128, 1, 1);

                if (rows <= 16) {
                    self.setABuf(self.arena.moe_slot_out, 0);
                    self.setABuf(self.arena.topk_idx, 1);
                    self.setABuf(self.arena.topk_weights, 2);
                    self.setWBuf(lw.w2.global_scale, 3);
                    self.setABuf(self.arena.mlp_out_f32, 4);
                    self.setBytes(InkMoeParams, &mp, 5);
                    c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_sum_slots, 9, rows, 1, 256, 1, 1);
                }
            }
        }
        prof.moe_w2_ms = c.ink_metal_commit_wait(self.ctx);

        c.ink_metal_begin(self.ctx, 0);
        for (self.schedule) |vis| {
            const lw = &self.weights.layers[vis.layer_idx];
            const mp = InkMoeParams{ .rows = rows, .mode = 4, ._pad0 = 1 };
            self.setABuf(self.arena.xq_bf16, 0);
            self.setWBuf(lw.router_weight, 1);
            self.setABuf(self.arena.router_logits, 2);
            self.setBytes(InkMoeParams, &mp, 3);
            if (rows <= 8) {
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_route_logits, 32, rows, 1, 128, 1, 1);
            } else {
                c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_route_logits_nax, 4, (rows + 31) / 32, 1, 64, 1, 1);
            }

            self.setABuf(self.arena.router_logits, 0);
            self.setWBuf(lw.router_bias, 1);
            self.setABuf(self.arena.topk_idx, 2);
            self.setABuf(self.arena.topk_weights, 3);
            self.setBytes(InkMoeParams, &mp, 4);
            c.ink_metal_dispatch_threadgroups(self.ctx, self.kernels.moe_route_select, rows, 1, 1, 32, 1, 1);
        }
        prof.moe_route_ms = c.ink_metal_commit_wait(self.ctx);

        const lw0 = &self.weights.layers[0];
        c.ink_metal_begin(self.ctx, 0);
        for (0..48) |_| {
            self.dispatchBandedAttention(
                lw0.rel_proj,
                self.arena.in_proj_buf.offset,
                self.arena.slide_k[0],
                self.arena.slide_v[0],
                self.arena.slide_scales[0],
                rows,
                save_seq + rows,
                StateArena.slide_cap,
                true,
                8600,
                5504,
                8576,
            );
        }
        prof.banded_attn_ms = c.ink_metal_commit_wait(self.ctx);

        const lrows: u32 = if (rows <= StateArena.max_logits_rows) rows else 1;
        c.ink_metal_begin(self.ctx, 0);
        self.dispatchQmm(self.arena.h_buf.offset, self.weights.lm_head, self.arena.logits_raw_bf16.offset, lrows);
        const lp = InkLogitParams{ .rows = lrows };
        self.dispatchLogitArgmax(&lp);
        prof.lm_head_ms = c.ink_metal_commit_wait(self.ctx);

        const accounted = prof.attn_qmm_ms + prof.moe_w13_ms + prof.moe_w2_ms + prof.moe_route_ms + prof.banded_attn_ms + prof.lm_head_ms;
        if (prof.single_cb_total_ms > accounted) {
            prof.convs_and_prep_ms = prof.single_cb_total_ms - accounted;
        }
        return prof;
    }
};

// ============================================================================
// Server Adapter (`server.GenerateFn`)
// ============================================================================

pub const ServerEngineContext = struct {
    engine: *Engine,
    tok: *const Tokenizer,
    prefix_cache: ?*PrefixStateCache = null,

    pub fn generateCallback(
        ctx_opt: ?*anyopaque,
        allocator: std.mem.Allocator,
        req: *const srv_mod.ChatRequest,
        sink: srv_mod.TokenSink,
    ) anyerror!srv_mod.GenerationStats {
        const self: *ServerEngineContext = @ptrCast(@alignCast(ctx_opt orelse return error.MissingEngine));
        var owned_ids: ?[]u32 = null;
        defer if (owned_ids) |ids| allocator.free(ids);
        var system_checkpoint_len: ?usize = null;

        const prompt_ids: []const u32 = if (req.raw_prompt_tokens) |ids|
            ids
        else if (req.raw_prompt) |rp| blk: {
            const enc = try self.tok.encode(allocator, rp);
            owned_ids = enc;
            break :blk enc;
        } else blk: {
            const fmt_opts = tok_mod.ChatFormatOptions{
                .reasoning_effort = req.reasoning_effort,
                .enable_thinking = req.enable_thinking,
                .prefill_assistant_text = req.prefill_assistant_text,
                .tools_declare_json = req.tools_declare_json,
            };
            const prompt_text = try self.tok.formatChatPromptWithOptions(allocator, req.messages, fmt_opts);
            defer allocator.free(prompt_text);

            // Detect leading system/tool_declare/effort prefix boundary so concurrent workers
            // sharing a large system prompt can snapshot & reuse that prefix on turn 1.
            var sys_byte_len: usize = 0;
            if (self.prefix_cache != null) {
                var n_sys: usize = 0;
                while (n_sys < req.messages.len and std.mem.eql(u8, req.messages[n_sys].role, "system")) : (n_sys += 1) {}
                const has_tools = req.tools_declare_json != null and req.tools_declare_json.?.len > 0;
                if ((n_sys > 0 or has_tools) and n_sys < req.messages.len) {
                    var sys_opts = fmt_opts;
                    sys_opts.prefill_assistant_text = false;
                    if (self.tok.formatChatPromptWithOptions(allocator, req.messages[0..n_sys], sys_opts)) |sys_text| {
                        defer allocator.free(sys_text);
                        if (sys_text.len > 0 and sys_text.len < prompt_text.len and std.mem.startsWith(u8, prompt_text, sys_text)) {
                            sys_byte_len = sys_text.len;
                        }
                    } else |_| {}
                }
            }

            if (sys_byte_len > 0) {
                var id_list: std.ArrayList(u32) = .empty;
                errdefer id_list.deinit(allocator);
                try id_list.ensureTotalCapacity(allocator, (prompt_text.len / 3) + 16);
                try self.tok.encodeInto(allocator, prompt_text[0..sys_byte_len], &id_list);
                const cp_len = id_list.items.len;
                try self.tok.encodeInto(allocator, prompt_text[sys_byte_len..], &id_list);
                const enc = try id_list.toOwnedSlice(allocator);
                owned_ids = enc;
                if (cp_len >= 512 and cp_len + 64 <= enc.len) {
                    system_checkpoint_len = cp_len;
                }
                break :blk enc;
            } else {
                const enc = try self.tok.encode(allocator, prompt_text);
                owned_ids = enc;
                break :blk enc;
            }
        };

        const avail_ctx: u32 = if (self.engine.arena.full_cap > prompt_ids.len)
            self.engine.arena.full_cap - @as(u32, @intCast(prompt_ids.len))
        else
            0;
        const effective_max_new: u32 = if (req.max_tokens == 0)
            avail_ctx
        else
            @min(req.max_tokens, avail_ctx);

        const res = try self.engine.generateTokens(
            prompt_ids,
            .{
                .max_new_tokens = effective_max_new,
                .stop_on_eos = true,
                .prefix_cache = self.prefix_cache,
                .system_checkpoint_len = system_checkpoint_len,
                .save_prefix_cache = self.prefix_cache != null,
            },
            null,
            sink,
            self.tok,
        );

        return .{
            .prompt_tokens = res.prompt_tokens,
            .cached_tokens = res.cached_tokens,
            .completion_tokens = res.generated_tokens,
            .prefill_tps = res.prefill_tps,
            .decode_tps = res.decode_tps,
            .accept_rate = res.accept_rate,
            .ttft_ms = res.ttft_ms,
            .stopped_by_eos = res.stopped_by_eos,
        };
    }
};

test "Engine schedule and KV byte calculations" {
    const sched = Arch.buildSchedule();
    try std.testing.expectEqual(@as(usize, 48), sched.len);
    try std.testing.expectEqual(@as(u8, 0), sched[0].layer_idx);
    try std.testing.expectEqual(@as(u8, 6), sched[6].layer_idx);
    try std.testing.expectEqual(@as(u8, 0), sched[6].loop_pass);
    try std.testing.expectEqual(@as(u8, 6), sched[18].layer_idx);
    try std.testing.expectEqual(@as(u8, 1), sched[18].loop_pass);
    try std.testing.expectEqual(@as(u8, 6), sched[30].layer_idx);
    try std.testing.expectEqual(@as(u8, 2), sched[30].loop_pass);
    try std.testing.expectEqual(@as(u8, 23), sched[47].layer_idx);

    const per_tok_q4 = 8 * (2 * StateArena.kvBytesPerTokenPerTensor(.q4) + StateArena.kvScaleBytesPerTokenPerVisit(.q4));
    try std.testing.expectEqual(@as(usize, 9216), per_tok_q4);
}

test "batched Metal rollback restores every visit and slot for either bank and all keep offsets" {
    var path_buf: [4096]u8 = undefined;
    const path = try resolveMetallibPath(null, &path_buf);
    const ctx = c.ink_metal_init(path.ptr) orelse return error.MetalInitFailed;
    defer c.ink_metal_free(ctx);

    var eng: Engine = undefined;
    eng.ctx = ctx;
    eng.kernels.conv_rollback_batched = c.ink_metal_get_kernel(ctx, "ink_conv_rollback_batched");
    try std.testing.expect(eng.kernels.conv_rollback_batched >= 0);
    var bytes: usize = 256;
    eng.arena.layoutConvBuffers(&bytes);
    const buf = c.ink_metal_alloc_shared(ctx, bytes) orelse return error.MetalStateAllocFailed;
    defer c.ink_metal_buf_free(buf);
    eng.arena.metal_buf = buf;
    eng.arena.base_ptr = @ptrCast(c.ink_metal_buf_ptr(buf).?);

    for (eng.arena.verify_windows) |slots| {
        for (slots) |window| {
            for (eng.arena.sliceMut(u32, window), 0..) |*word, i| {
                word.* = @as(u32, @intCast(window.offset / 4 + i)) *% 0x9e3779b9;
            }
        }
    }

    for (0..2) |bank| {
        eng.conv_bank = @intCast(bank);
        for (0..8) |accepted| {
            @memset(eng.arena.sliceMut(u32, eng.arena.conv_states_all), 0xdeadbeef);
            eng.pending_keep_offset = @intCast(accepted + 1);
            c.ink_metal_begin(ctx, 0);
            eng.encodePendingRollback();
            _ = c.ink_metal_commit_wait(ctx);
            try std.testing.expectEqual(0, eng.pending_keep_offset);
            for (eng.arena.verify_windows, 0..) |slots, v| {
                for (slots, 0..) |window, slot| {
                    const state = eng.arena.slice(u32, eng.arena.conv_states[bank][v][slot]);
                    const start = (accepted + 1) * (state.len / 3);
                    const expected = eng.arena.slice(u32, window)[start..][0..state.len];
                    try std.testing.expectEqualSlices(u32, expected, state);
                    const other = eng.arena.slice(u32, eng.arena.conv_states[bank ^ 1][v][slot]);
                    for (other) |word| try std.testing.expectEqual(@as(u32, 0xdeadbeef), word);
                }
            }
        }
    }
}

test "consecutive adaptive plain steps append each DSpark capture before reuse" {
    const env = struct {
        extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
    };
    const model_z = env.getenv("KILN_INKLING_MODEL_DIR") orelse env.getenv("INKMAX_MODEL_DIR") orelse return error.SkipZigTest;
    var path: [4096]u8 = undefined;
    const cache = try std.fmt.bufPrintSentinel(&path, "{s}/inkmax.weights", .{std.mem.span(model_z)}, 0);
    if (!st_mod.fileExists(cache)) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    var eng = try Engine.init(allocator, std.fs.path.dirname(cache).?, .{ .max_context = 64, .max_draft_depth = 0 });
    defer eng.deinit();
    if (eng.weights.dspark == null) return error.SkipZigTest;
    const prompt = [_]u32{101};
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(allocator);
    _ = try eng.generateTokens(&prompt, .{ .max_new_tokens = 5, .stop_on_eos = false }, &ids, null, null);
    try std.testing.expectEqual(5, eng.dspark_ctx_total);
    try std.testing.expectEqual(0, eng.pending_dspark_rows);

    // Replay the exact backbone inputs, appending each row immediately via prefill.
    const inputs = prompt ++ [4]u32{ ids.items[0], ids.items[1], ids.items[2], ids.items[3] };
    const ring_refs = eng.arena.dspark_k_ring ++ eng.arena.dspark_v_ring;
    var generated: [ring_refs.len][inputs.len * Arch.dkv]u16 = undefined;
    for (&generated, ring_refs) |*row, ref| {
        @memcpy(row, eng.arena.slice(u16, ref)[0..row.len]);
    }
    _ = try eng.prefillChunked(&inputs, true, 1);
    for (&generated, ring_refs) |*row, ref| {
        try std.testing.expectEqualSlices(u16, row, eng.arena.slice(u16, ref)[0..row.len]);
    }
}

test "PrefixStateCache live Metal GPU parity: exact hit, multi-turn extension, system_checkpoint, and mid-prefill cancel" {
    const env = struct {
        extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
    };
    const model_z = env.getenv("KILN_INKLING_MODEL_DIR") orelse env.getenv("INKMAX_MODEL_DIR") orelse return error.SkipZigTest;
    var path: [4096]u8 = undefined;
    const cache_file = try std.fmt.bufPrintSentinel(&path, "{s}/inkmax.weights", .{std.mem.span(model_z)}, 0);
    if (!st_mod.fileExists(cache_file)) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    var eng = try Engine.init(allocator, std.fs.path.dirname(cache_file).?, .{
        .max_context = 8192,
        .kv_mode = .q4,
        .load_dspark = true,
    });
    defer eng.deinit();

    // Build deterministic synthetic prompts:
    // - sys_prefix: 520 tokens (>= 512 so system_checkpoint triggers)
    // - prompt_a:   sys_prefix (520) + user_a (80) = 600 tokens
    // - prompt_a2:  prompt_a (600) + turn2 (40) = 640 tokens (multi-turn extension)
    // - prompt_b:   sys_prefix (520) + user_b (90) = 610 tokens (sibling worker sharing system prefix)
    var prompt_a: [600]u32 = undefined;
    var prompt_a2: [640]u32 = undefined;
    var prompt_b: [610]u32 = undefined;
    for (0..520) |i| {
        const tok: u32 = @intCast(200 + (i * 13) % 5000);
        prompt_a[i] = tok;
        prompt_a2[i] = tok;
        prompt_b[i] = tok;
    }
    for (520..600) |i| {
        const tok: u32 = @intCast(6000 + (i * 7) % 3000);
        prompt_a[i] = tok;
        prompt_a2[i] = tok;
    }
    for (600..640) |i| {
        prompt_a2[i] = @intCast(10000 + (i * 11) % 3000);
    }
    for (520..610) |i| {
        prompt_b[i] = @intCast(15000 + (i * 17) % 3000);
    }

    // 1. Cold references (no cache) for prompt_a2 and prompt_b
    var cold_a2: std.ArrayList(u32) = .empty;
    defer cold_a2.deinit(allocator);
    _ = try eng.generateTokens(&prompt_a2, .{ .max_new_tokens = 24, .stop_on_eos = false }, &cold_a2, null, null);

    var cold_b: std.ArrayList(u32) = .empty;
    defer cold_b.deinit(allocator);
    _ = try eng.generateTokens(&prompt_b, .{ .max_new_tokens = 24, .stop_on_eos = false }, &cold_b, null, null);

    // 2. Populate cache with prompt_a (system_checkpoint=520, prompt_end=600, completion_end=~647)
    var pcache = PrefixStateCache.init(allocator, 8);
    defer pcache.deinit();

    var warm_a: std.ArrayList(u32) = .empty;
    defer warm_a.deinit(allocator);
    const res_a = try eng.generateTokens(&prompt_a, .{
        .max_new_tokens = 48,
        .stop_on_eos = false,
        .prefix_cache = &pcache,
        .system_checkpoint_len = 520,
        .save_prefix_cache = true,
    }, &warm_a, null, null);
    try std.testing.expectEqual(@as(u32, 0), res_a.cached_tokens);
    // Should have saved system_checkpoint (520), prompt_end (600), and completion_end (>= 632)
    try std.testing.expect(pcache.count() >= 2);

    // 3. Exact retry on prompt_a -> 600/600 cached, 0 prefill, exact token match!
    var retry_a: std.ArrayList(u32) = .empty;
    defer retry_a.deinit(allocator);
    const res_retry = try eng.generateTokens(&prompt_a, .{
        .max_new_tokens = 48,
        .stop_on_eos = false,
        .prefix_cache = &pcache,
        .save_prefix_cache = false,
    }, &retry_a, null, null);
    try std.testing.expectEqual(@as(u32, 600), res_retry.cached_tokens);
    try std.testing.expectEqualSlices(u32, warm_a.items, retry_a.items);

    // 4. Multi-turn extension prompt_a2 -> hits prompt_end (600/640 cached), exact match vs cold_a2!
    var warm_a2: std.ArrayList(u32) = .empty;
    defer warm_a2.deinit(allocator);
    const res_a2 = try eng.generateTokens(&prompt_a2, .{
        .max_new_tokens = 24,
        .stop_on_eos = false,
        .prefix_cache = &pcache,
        .system_checkpoint_len = 520,
        .save_prefix_cache = true,
    }, &warm_a2, null, null);
    try std.testing.expectEqual(@as(u32, 600), res_a2.cached_tokens);
    try std.testing.expectEqualSlices(u32, cold_a2.items, warm_a2.items);

    // 5. Sibling worker prompt_b -> hits system_checkpoint (520/610 cached), exact match vs cold_b!
    var warm_b: std.ArrayList(u32) = .empty;
    defer warm_b.deinit(allocator);
    const res_b = try eng.generateTokens(&prompt_b, .{
        .max_new_tokens = 24,
        .stop_on_eos = false,
        .prefix_cache = &pcache,
        .system_checkpoint_len = 520,
        .save_prefix_cache = true,
    }, &warm_b, null, null);
    try std.testing.expectEqual(@as(u32, 520), res_b.cached_tokens);
    try std.testing.expectEqualSlices(u32, cold_b.items, warm_b.items);

    // 5b. Wrapped-ring long-context parity (> slide_cap=4096 and > dspark_ctx_cap=1040, multi-chunk conv_bank flip!)
    const long_a = try allocator.alloc(u32, 4300);
    defer allocator.free(long_a);
    const long_a2 = try allocator.alloc(u32, 4340);
    defer allocator.free(long_a2);
    for (0..4300) |i| {
        const tok: u32 = @intCast(300 + (i * 29) % 8000);
        long_a[i] = tok;
        long_a2[i] = tok;
    }
    for (4300..4340) |i| {
        long_a2[i] = @intCast(9000 + (i * 19) % 4000);
    }

    var cold_long: std.ArrayList(u32) = .empty;
    defer cold_long.deinit(allocator);
    _ = try eng.generateTokens(long_a2, .{ .max_new_tokens = 16, .stop_on_eos = false }, &cold_long, null, null);

    var warm_long_base: std.ArrayList(u32) = .empty;
    defer warm_long_base.deinit(allocator);
    _ = try eng.generateTokens(long_a, .{
        .max_new_tokens = 8,
        .stop_on_eos = false,
        .prefix_cache = &pcache,
        .system_checkpoint_len = 4150,
        .save_prefix_cache = true,
    }, &warm_long_base, null, null);

    var warm_long: std.ArrayList(u32) = .empty;
    defer warm_long.deinit(allocator);
    const res_long = try eng.generateTokens(long_a2, .{
        .max_new_tokens = 16,
        .stop_on_eos = false,
        .prefix_cache = &pcache,
        .save_prefix_cache = true,
    }, &warm_long, null, null);
    try std.testing.expectEqual(@as(u32, 4300), res_long.cached_tokens);
    try std.testing.expectEqualSlices(u32, cold_long.items, warm_long.items);

    // 6. Mid-prefill cancellation via TokenSink.isCancelled()
    const CancelCtx = struct {
        checks: usize = 0,
        fn onBytes(_: *anyopaque, _: []const u8) !bool {
            return true;
        }
        fn isCancelled(raw: *anyopaque) bool {
            const s: *@This() = @ptrCast(@alignCast(raw));
            s.checks += 1;
            return s.checks >= 2;
        }
    };
    var cctx = CancelCtx{};
    const csink = srv_mod.TokenSink{
        .ctx = &cctx,
        .on_bytes_fn = CancelCtx.onBytes,
        .is_cancelled_fn = CancelCtx.isCancelled,
    };
    try std.testing.expectError(
        error.ClientDisconnected,
        eng.prefillChunkedWithCache(&prompt_b, 0, true, 128, null, null, csink),
    );
    try std.testing.expectEqual(@as(usize, 2), cctx.checks);
}
