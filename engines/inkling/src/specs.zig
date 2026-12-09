const std = @import("std");

/// Exact architecture constants for Inkling 2 Mini (`Inkling2LoopForConditionalGeneration`).
pub const Arch = struct {
    pub const hidden_size: usize = 2304;
    pub const num_layers: usize = 24;
    pub const core_start: usize = 6;
    pub const core_end: usize = 18;
    pub const num_passes: usize = 3;
    /// 6 prelude (0..5) + 3 * 12 core (6..17) + 6 coda (18..23) = 48 visits.
    pub const num_visits: usize = 48;

    pub const vocab_size: usize = 201024;
    pub const unpadded_vocab_size: usize = 200058;
    pub const eos_token_id: u32 = 200006;

    pub const n_heads: usize = 24;
    pub const n_kv_heads: usize = 8;
    pub const head_dim: usize = 128;
    pub const dq: usize = n_heads * head_dim; // 3072
    pub const dkv: usize = n_kv_heads * head_dim; // 1024
    pub const d_rel: usize = 16;
    pub const dr: usize = n_heads * d_rel; // 384
    pub const rel_extent: usize = 1024;
    pub const sliding_window: usize = 1024;

    /// Sliding in_proj output rows: dq(3072) + dkv(1024) + dkv(1024) + dr(384) + gate(3072) + sink(24) = 8600
    pub const sliding_in_proj_out: usize = 8600;
    /// Full q_proj output rows: dq(3072) + dr(384) + gate(3072) + sink(24) = 6552
    pub const full_q_proj_out: usize = 6552;
    /// Full k_proj / v_proj output rows: dkv(1024) + n_kv_heads * conv_k(32) = 1056
    pub const full_kv_proj_out: usize = 1056;

    pub const conv_k: usize = 4;
    pub const conv_state_len: usize = 3;
    pub const sconv_scale: f32 = 1.0 / @sqrt(5.0);
    pub const dconv_scale: f32 = 1.0 / 3.0; // 1 / sqrt(2*4 + 1)

    pub const rms_eps: f32 = 1e-6;
    pub const qk_l2_clip: f32 = 22.627416997969522;
    pub const rel_l2_clip: f32 = 8.0;
    pub const attn_scale: f32 = 1.0 / @sqrt(128.0); // 0.08838834764831845
    pub const attn_res_scale: f32 = 1.0 / @sqrt(2304.0); // 1/48 = 0.020833333333333332
    pub const log_scaling_n_floor: f32 = 8192.0;
    pub const log_scaling_alpha: f32 = 0.1;

    pub const n_layers_per_block: usize = 6;
    /// Maximum completed blocks in any pass: prelude writes block@0 (none, boundary 0 is layer 0? Wait: layer_idx % 6 == 0 appends h_n at 0, 6, 12, 18 -> up to 6 blocks).
    pub const max_attn_res_blocks: usize = 8;
    pub const loop_gate_rank: usize = 64;

    pub const n_experts: usize = 128;
    pub const top_k: usize = 8;
    pub const intermediate_size: usize = 1152;
    pub const moe_w13_out: usize = 2 * intermediate_size; // 2304 (interleaved gate0, up0, gate1, up1...)
    pub const mlp_gate_softcap: f32 = 4.0;
    pub const mlp_up_softcap: f32 = 25.0;
    pub const route_scale: f32 = 8.0;
    pub const final_logit_softcap: f32 = 30.0;
    pub const nvfp4_denom: f32 = 448.0 * 6.0; // 2688.0

    // DSpark bundled drafter (`mtp.safetensors`)
    pub const dspark_layers: usize = 3;
    pub const dspark_inter: usize = 9216;
    pub const dspark_block_size: usize = 8; // 1 anchor + 7 proposals
    pub const dspark_max_drafts: usize = 7;
    pub const dspark_markov_rank: usize = 256;
    pub const dspark_window: usize = 1024;
    pub const dspark_rope_theta: f32 = 1_000_000.0;
    pub const dspark_target_visits = [4]usize{ 5, 23, 41, 48 };
    /// Pruned draft vocabulary size for ultra-fast lossless drafting (target verifies full 201,024).
    pub const dspark_pruned_vocab: usize = 32768;

    /// Full layers are 5, 11, 17, 23; all other layers (0..4, 6..10, 12..16, 18..22) are sliding.
    pub fn isSliding(layer_idx: usize) bool {
        return ((layer_idx + 1) % 6) != 0;
    }

    pub fn isBoundary(layer_idx: usize) bool {
        return (layer_idx % n_layers_per_block) == 0;
    }

    pub const Visit = struct {
        layer_idx: u8,
        loop_pass: u8,
        is_sliding: bool,
        full_cache_idx: u8, // 0..7 for full visits, 0xFF for sliding
        sliding_cache_idx: u8, // 0..39 for sliding visits, 0xFF for full
    };

    pub fn buildSchedule() [num_visits]Visit {
        var sched: [num_visits]Visit = undefined;
        var v: usize = 0;
        var full_idx: u8 = 0;
        var slide_idx: u8 = 0;

        // Prelude: 0..6
        for (0..core_start) |l| {
            const sl = isSliding(l);
            sched[v] = .{
                .layer_idx = @intCast(l),
                .loop_pass = 0,
                .is_sliding = sl,
                .full_cache_idx = if (sl) 0xFF else blk: {
                    const id = full_idx;
                    full_idx += 1;
                    break :blk id;
                },
                .sliding_cache_idx = if (sl) blk: {
                    const id = slide_idx;
                    slide_idx += 1;
                    break :blk id;
                } else 0xFF,
            };
            v += 1;
        }
        // Core: 3 passes of 6..18
        for (0..num_passes) |p| {
            for (core_start..core_end) |l| {
                const sl = isSliding(l);
                sched[v] = .{
                    .layer_idx = @intCast(l),
                    .loop_pass = @intCast(p),
                    .is_sliding = sl,
                    .full_cache_idx = if (sl) 0xFF else blk: {
                        const id = full_idx;
                        full_idx += 1;
                        break :blk id;
                    },
                    .sliding_cache_idx = if (sl) blk: {
                        const id = slide_idx;
                        slide_idx += 1;
                        break :blk id;
                    } else 0xFF,
                };
                v += 1;
            }
        }
        // Coda: 18..24
        for (core_end..num_layers) |l| {
            const sl = isSliding(l);
            sched[v] = .{
                .layer_idx = @intCast(l),
                .loop_pass = 0,
                .is_sliding = sl,
                .full_cache_idx = if (sl) 0xFF else blk: {
                    const id = full_idx;
                    full_idx += 1;
                    break :blk id;
                },
                .sliding_cache_idx = if (sl) blk: {
                    const id = slide_idx;
                    slide_idx += 1;
                    break :blk id;
                } else 0xFF,
            };
            v += 1;
        }
        return sched;
    }
};

pub const QuantMode = enum(u8) {
    bf16 = 0,
    f32 = 1,
    affine_q8_gs64 = 2,
    affine_q4_gs64 = 3,
    nvfp4_gs16 = 4,
};

pub const KvCacheMode = enum(u8) {
    bf16 = 0,
    q8 = 1,
    q4 = 2,
};

/// Byte offset reference into a Metal shared buffer.
pub const BufRef = struct {
    offset: usize = 0,
    len: usize = 0,
};

pub const QuantLinearRef = struct {
    mode: QuantMode,
    out_dim: u32,
    in_dim: u32,
    weight: BufRef, // U32 packed codes (or BF16 if mode == .bf16)
    scales: BufRef, // BF16 [out, in/64] for affine, U8 [out, in/16] for nvfp4
    biases: BufRef, // BF16 [out, in/64] for affine, empty for nvfp4
};

pub const ExpertProjRef = struct {
    mode: QuantMode, // .nvfp4_gs16 (layers 0..19) or .affine_q4_gs64 (layers 20..23)
    out_dim: u32,
    in_dim: u32,
    weight: BufRef, // U32 [128, out_dim, in_dim/8]
    scales: BufRef, // U8 [128, out_dim, in_dim/16] or BF16 [128, out_dim, in_dim/64]
    biases: BufRef, // empty for nvfp4, BF16 [128, out_dim, in_dim/64] for affine_q4
    global_scale: BufRef, // F32 [128] (pre-divided by 2688.0 at load, or 1.0 for affine!)
};
