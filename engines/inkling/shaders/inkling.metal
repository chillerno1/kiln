// ============================================================================
// inkmax.metal — Fused Metal 3.2 / Metal 4 Kernels for Inkling 2 Mini & DSpark
// Target: Apple M5 Ultra (64 GPU cores, native bfloat16 & simdgroup_bfloat8x8)
// ============================================================================
//
// Kernel Catalog & Buffer ABI Summary:
//
// 1. ink_embed_lookup_norm      [0] token_ids(i32*) [1] embed_w(u32*) [2] scales(bf16*)
//                               [3] biases(bf16*) [4] norm_w(bf16*) [5] out_h(bf16*) [6] InkEmbedParams
//                               Grid: (L, 1, 1), TG: (256, 1, 1)
//
// 2. ink_unit_rms               [0] x_in(bf16*|f32*) [1] out_f32(f32*) [2] InkRmsNormParams
//                               Grid: (rows, 1, 1), TG: (256, 1, 1)
//
// 3. ink_rms_norm_bf16          [0] x_in(bf16*|f32*) [1] norm_w(bf16*) [2] out_bf16(bf16*) [3] InkRmsNormParams
//                               Grid: (rows, 1, 1), TG: (256, 1, 1) (or 32/128 for dim=128)
//
// 4. ink_attn_res_mix           [0] blocks_buf(f32* [n_blocks, block_stride]) [1] partial_n(f32* [L, 2304])
//                               [2] query(f32* [Q, 2304]) [3] out_mix(f32* [L, Q, 2304]) [4] InkAttnResParams
//                               Grid: (L, 1, 1), TG: (256, 1, 1)
//
// 5. ink_loop_gate              [0] x_in(f32* [L, 1, 2304] if params._pad0==1 (in_is_shared), else [L, count, 2304])
//                               [1] messages(f32* [L, 4, 2304])
//                               [2] loop_down(f32* [4, 2, 2304, 64])
//                               [3] loop_gain_forget(f32* [4, 64, 4608])
//                               [4] out(f32* [L, count, 2304])
//                               [5] InkLoopGateParams (_pad0 = in_is_shared: 1 for sliding Q=1->3, 0 otherwise)
//                               Grid: (L, count, 1) or (L * count, 1, 1), TG: (256, 1, 1)
//
// 6. ink_qmm                    [0] x(bf16* [M, K]) [1] w(void*) [2] scales(void*) [3] biases(void*)
//                               [4] y(bf16* [M, N]) [5] InkGemmParams (modes: 0=bf16, 1=f32, 2=q8_gs64, 3=q4_gs64, 4=nvfp4_gs16)
//                               Decode/Verify (rows<=8): Grid ((N+31)/32, 1, 1), TG (128 or 256, 1, 1)
//                               Prefill (rows>8):        Grid ((N+31)/32, (M+31)/32, 1), TG (128, 1, 1)
//                               (Adaptive to any grid_tgs via [[threadgroups_per_grid]]!)
//
// 7. ink_window_pack            [0] x_in(void*) [1] state_in(f32* [3, C]) [2] window_out(f32* [L+3, C]) [3] InkConvParams
//                               (params._pad1 == 1 if x_in is f32*, else bf16*; also ink_window_pack_f32)
//                               Grid: ((C+255)/256, L+3, 1), TG: (256, 1, 1)
//    ink_short_conv             [0] x_in(bf16*) [1] conv_w(bf16* [C, 4]) [2] conv_state_inout(f32* [3, C])
//    ink_short_conv_f32         [3] residual_in(bf16* for short_conv unless _pad0==1; f32* for short_conv_f32)
//    ink_dynamic_conv           [4] out(bf16*|f32*) [5] verify_window(f32* [L+3, C]) [6] InkConvParams
//                               L<=16 fused 1-launch: Grid ((C+255)/256, 1, 1), TG (256, 1, 1)
//                               L>16 2-step prefill:  ink_window_pack then Grid ((C+255)/256, L, 1), TG (256, 1, 1)
//
// 8. ink_qkv_prep               [0] q_src(bf16*) [1] k_conv_out(bf16* [L, 1024]) [2] v_conv_out(f32* [L, 1024])
//                               [3] q_scale(bf16* [24, 128]) [4] r_scale(bf16* [24, 16])
//                               [5] q_out(bf16* [L, 24, 128]) [6] r_out(bf16* [L, 24, 16])
//                               [7] k_cache(void*) [8] v_cache(void*) [9] kv_scales(bf16*) [10] InkQkvPrepParams
//                               kv_scales layout: kv_mode==1 (Q8): [kv_cap, 16] bf16 (0..7 K, 8..15 V);
//                                                 kv_mode==2 (Q4): [kv_cap, 64] bf16 (0..31 K gs32, 32..63 V gs32)
//                               Grid: (3, L, 1) or (L, 1, 1), TG: (256, 1, 1)
//
// 9. ink_banded_attention       [0] q(bf16* [L, 24, 128]) [1] r(bf16* [L, 24, 16]) [2] rel_proj(bf16* [16, 1024])
//                               [3] gate_sink_src(bf16*) [4] k_cache(void*) [5] v_cache(void*)
//                               [6] kv_scales(bf16*) [7] attn_out(bf16* [L, 3072]) [8] InkAttnParams
//                               Decode/Verify: Grid (24, L, 1) or (L, 24, 1), TG (256, 1, 1)
//                               Prefill (BF16): Grid ((L+31)/32, 24, 1), TG (128, 1, 1) (or (24, L, 1))
//
// 10. ink_moe_route             [0] x_norm(bf16* [L, 2304]) [1] router_w(f32* [128, 2304]) [2] router_bias(f32* [128])
//                               [3] topk_idx(u32* [L, 8]) [4] topk_weights(f32* [L, 8]) [5] InkMoeParams
//                               Grid: (L, 1, 1), TG: (256, 1, 1)
//     ink_moe_w13_act           [0] x_norm(bf16* [L, 2304]) [1] topk_idx(u32* [L, 8]) [2] w13_weight(u32* [128, 2304, 288])
//                               [3] w13_scales(void*) [4] w13_biases(bf16*) [5] w13_global_scale(f32* [128])
//                               [6] act_out(bf16* [L, 8, 1152]) [7] InkMoeParams [8] DecodeExpertMap
//     ink_moe_w2_slot{,_affine} [0] act_in [1] topk_idx [2] DecodeExpertMap (NVFP4 only) [3..5] W2 weight/scales/biases
//                               [6] slot_out(bf16* [L, 8, 2304]) [7] InkMoeParams
//                               Both projections use 72 channel tiles and 128 threads/TG for L <= 8.
//     ink_moe_decode_sum_conv   Ordered FP32 slot sum, short convolution, residual and optional verify window.
//
// 11. ink_logit_softcap         [0] raw_logits(bf16* [L, V]) [1] out_logits_f32(f32* [L, V]) [2] InkLogitParams
//     ink_argmax_rows           [0] logits_f32(f32* [L, V]) [1] out_tokens(u32* [L]) [2] InkLogitParams
//     ink_logit_softcap_argmax  [0] raw_logits(bf16* [L, V]) [1] partials(uint2* [L, tiles]) [2] InkLogitParams
//     ink_logit_argmax_final    [0] partials [1] out_tokens(u32* [L]) [2] tiles
//
// 12. DSpark Helper Kernels:
//     ink_dspark_mix_rmsnorm, ink_rope_qk / ink_rope_inplace, ink_swiglu_bf16 / ink_swiglu_mul,
//     ink_dspark_attention, ink_dspark_embed_block, ink_residual_add_bf16,
//     ink_dspark_markov_7steps, ink_dspark_markov_step,
//     ink_dspark_markov_rnn, ink_dspark_markov_gate, ink_dspark_markov_score_tile, ink_dspark_markov_select
// ============================================================================

#include "../src/kernel_abi.h"
#include <metal_simdgroup_matrix>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ----------------------------------------------------------------------------
// Constants & Numerics Helpers
// ----------------------------------------------------------------------------

constant float k_nvfp4_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float decode_nvfp4_e2m1(uint nib) {
    const uint m2 = (0xC8643210u >> ((nib & 7u) * 4u)) & 0xFu;
    const float mag = float(m2) * 0.5f;
    return (nib & 8u) ? -mag : mag;
}

inline float safe_tanh(float x) {
    if (metal::abs(x) >= 12.0f) {
        return metal::copysign(1.0f, x);
    }
    return precise::tanh(x);
}

inline float safe_sigmoid(float x) {
    if (x >= 20.0f) return 1.0f;
    if (x <= -90.0f) return 0.0f;
    return 1.0f / (1.0f + metal::exp(-x));
}

// Pure bitwise IEEE-754 FP8 E4M3 -> FP32 decoder (replaces 2x metal::ldexp calls!):
inline float decode_fp8_e4m3(uint8_t u) {
    const uint32_t ub = uint32_t(u);
    const uint32_t mag7 = ub & 0x7Fu;
    if (mag7 == 0x7Fu) return 0.0f;
    const uint32_t sign_bit = (ub & 0x80u) << 24;
    const float mag = ((mag7 >> 3) == 0u)
        ? (float(mag7) * 0.001953125f)
        : as_type<float>((mag7 + (120u << 3)) << 20);
    return as_type<float>(as_type<uint32_t>(mag) | sign_bit);
}

inline float tg_reduce_sum(
    float val,
    uint lane,
    uint sg,
    uint num_sgs,
    threadgroup float* s_red
) {
    float s = simd_sum(val);
    if (num_sgs <= 1u) {
        return s;
    }
    if (lane == 0u) {
        s_red[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = (lane < num_sgs) ? s_red[lane] : 0.0f;
    total = simd_sum(total);
    return total;
}

// ============================================================================
// 1. ink_embed_lookup_norm
// ============================================================================

kernel void ink_embed_lookup_norm(
    const device int32_t* token_ids    [[buffer(0)]],
    const device uint32_t* embed_w     [[buffer(1)]],
    const device bfloat* embed_scales  [[buffer(2)]],
    const device bfloat* embed_biases  [[buffer(3)]],
    const device bfloat* norm_w        [[buffer(4)]],
    device bfloat* out_h               [[buffer(5)]],
    constant InkEmbedParams& params    [[buffer(6)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.L) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint H = params.hidden;
    const uint tok = uint(token_ids[row]);

    const size_t w_row_base = size_t(tok) * size_t(H >> 2);
    const size_t sb_row_base = size_t(tok) * size_t(H >> 6);
    const size_t out_row_base = size_t(row) * size_t(H);

    threadgroup float s_red[32];

    if (H == 2304u && nt == 256u) {
        bfloat vals[9];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            const uint32_t packed = embed_w[w_row_base + (c >> 2)];
            const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
            const uint g = c >> 6;
            const float sc = float(embed_scales[sb_row_base + g]);
            const float bi = float(embed_biases[sb_row_base + g]);
            const bfloat v_bf = bfloat(sc * float(code) + bi);
            vals[j] = v_bf;
            const float vf = float(v_bf);
            sum_sq += vf * vf;
        }
        const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
        const float inv_rms = metal::rsqrt(total_sq * (1.0f / 2304.0f) + params.eps);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            out_h[out_row_base + c] = bfloat(float(vals[j]) * inv_rms) * norm_w[c];
        }
    } else {
        float sum_sq = 0.0f;
        for (uint c = tid; c < H; c += nt) {
            const uint32_t packed = embed_w[w_row_base + (c >> 2)];
            const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
            const uint g = c >> 6;
            const float sc = float(embed_scales[sb_row_base + g]);
            const float bi = float(embed_biases[sb_row_base + g]);
            const float vf = float(bfloat(sc * float(code) + bi));
            sum_sq += vf * vf;
        }
        const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
        const float inv_rms = metal::rsqrt(total_sq / float(H) + params.eps);
        for (uint c = tid; c < H; c += nt) {
            const uint32_t packed = embed_w[w_row_base + (c >> 2)];
            const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
            const uint g = c >> 6;
            const float sc = float(embed_scales[sb_row_base + g]);
            const float bi = float(embed_biases[sb_row_base + g]);
            const bfloat v_bf = bfloat(sc * float(code) + bi);
            out_h[out_row_base + c] = bfloat(float(v_bf) * inv_rms) * norm_w[c];
        }
    }
}

// ============================================================================
// 2. ink_unit_rms
// ============================================================================

kernel void ink_unit_rms(
    const device void* x_in            [[buffer(0)]],
    device float* out_f32              [[buffer(1)]],
    constant InkRmsNormParams& params  [[buffer(2)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint D = params.dim;
    const size_t base = size_t(row) * size_t(D);

    threadgroup float s_red[32];

    if (D == 2304u && nt == 256u) {
        float xr[9];
        float sum_sq = 0.0f;
        if (params.input_is_f32 != 0u) {
            const device float* xp = (const device float*)x_in + base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = xp[tid + 256u * j];
                xr[j] = v;
                sum_sq += v * v;
            }
        } else {
            const device bfloat* xp = (const device bfloat*)x_in + base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = float(xp[tid + 256u * j]);
                xr[j] = v;
                sum_sq += v * v;
            }
        }
        const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
        const float inv_rms = metal::rsqrt(total_sq * (1.0f / 2304.0f) + params.eps);
        device float* op = out_f32 + base;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            op[tid + 256u * j] = xr[j] * inv_rms;
        }
    } else {
        float sum_sq = 0.0f;
        if (params.input_is_f32 != 0u) {
            const device float* xp = (const device float*)x_in + base;
            for (uint d = tid; d < D; d += nt) {
                const float v = xp[d];
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq / float(D) + params.eps);
            for (uint d = tid; d < D; d += nt) {
                out_f32[base + d] = xp[d] * inv_rms;
            }
        } else {
            const device bfloat* xp = (const device bfloat*)x_in + base;
            for (uint d = tid; d < D; d += nt) {
                const float v = float(xp[d]);
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq / float(D) + params.eps);
            for (uint d = tid; d < D; d += nt) {
                out_f32[base + d] = float(xp[d]) * inv_rms;
            }
        }
    }
}

// ============================================================================
// 3. ink_rms_norm_bf16
// ============================================================================

kernel void ink_rms_norm_bf16(
    const device void* x_in            [[buffer(0)]],
    const device bfloat* norm_w        [[buffer(1)]],
    device bfloat* out_bf16            [[buffer(2)]],
    constant InkRmsNormParams& params  [[buffer(3)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint D = params.dim;
    const uint in_st = (params.in_stride > 0u) ? params.in_stride : D;
    const size_t in_base = size_t(row) * size_t(in_st) + size_t(params.in_offset);
    const size_t out_base = size_t(row) * size_t(D);

    threadgroup float s_red[32];

    if (D == 2304u && nt == 256u) {
        float xr[9];
        float sum_sq = 0.0f;
        if (params.input_is_f32 != 0u) {
            const device float* xp = (const device float*)x_in + in_base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = xp[tid + 256u * j];
                xr[j] = v;
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq * (1.0f / 2304.0f) + params.eps);
            device bfloat* op = out_bf16 + out_base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint c = tid + 256u * j;
                op[c] = bfloat(xr[j] * inv_rms * float(norm_w[c]));
            }
        } else {
            const device bfloat* xp = (const device bfloat*)x_in + in_base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = float(xp[tid + 256u * j]);
                xr[j] = v;
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq * (1.0f / 2304.0f) + params.eps);
            device bfloat* op = out_bf16 + out_base;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint c = tid + 256u * j;
                op[c] = bfloat(xr[j] * inv_rms) * norm_w[c];
            }
        }
    } else {
        float sum_sq = 0.0f;
        if (params.input_is_f32 != 0u) {
            const device float* xp = (const device float*)x_in + in_base;
            for (uint d = tid; d < D; d += nt) {
                const float v = xp[d];
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq / float(D) + params.eps);
            for (uint d = tid; d < D; d += nt) {
                out_bf16[out_base + d] = bfloat(xp[d] * inv_rms * float(norm_w[d]));
            }
        } else {
            const device bfloat* xp = (const device bfloat*)x_in + in_base;
            for (uint d = tid; d < D; d += nt) {
                const float v = float(xp[d]);
                sum_sq += v * v;
            }
            const float total_sq = tg_reduce_sum(sum_sq, lane, sg, num_sgs, s_red);
            const float inv_rms = metal::rsqrt(total_sq / float(D) + params.eps);
            for (uint d = tid; d < D; d += nt) {
                out_bf16[out_base + d] = bfloat(float(xp[d]) * inv_rms) * norm_w[d];
            }
        }
    }
}

// ============================================================================
// 4. ink_attn_res_mix — Single-Pass Register-Cached Depth Attention
// ============================================================================

kernel void ink_attn_res_mix(
    const device float* blocks_buf     [[buffer(0)]],
    const device float* partial_n      [[buffer(1)]],
    const device float* query          [[buffer(2)]],
    device float* out_mix              [[buffer(3)]],
    constant InkAttnResParams& params  [[buffer(4)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint H = params.hidden;
    const uint NB = params.n_blocks;
    const uint NS = NB + 1u; // up to 7..8 sources
    const uint Q = params.n_queries; // 1, 3, or 4
    const size_t row_off = size_t(row) * size_t(H);

    // Fast path for NB == 0 (only partial_n -> softmax weight is identically 1.0f)
    if (NB == 0u) {
        const device float* pp = partial_n + row_off;
        for (uint h = tid; h < H; h += nt) {
            const float pv = pp[h];
            for (uint qi = 0; qi < Q; ++qi) {
                out_mix[(size_t(row) * size_t(Q) + qi) * size_t(H) + h] = pv;
            }
        }
        return;
    }

    threadgroup float red[32][32]; // [NS*Q <= 32][num_sgs <= 32]
    float acc[32];
    const uint nsq = NS * Q;
    for (uint i = 0; i < nsq; ++i) {
        acc[i] = 0.0f;
    }

    if (H == 2304u && nt == 256u && NS <= 8u && Q <= 4u) {
        float s_reg[8][9];
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint h = tid + 256u * j;
            for (uint b = 0; b < NB; ++b) {
                s_reg[b][j] = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + h];
            }
            s_reg[NB][j] = partial_n[row_off + h];

            for (uint qi = 0; qi < Q; ++qi) {
                const float qv = query[qi * 2304u + h];
                for (uint n = 0; n < NS; ++n) {
                    acc[n * Q + qi] += s_reg[n][j] * qv;
                }
            }
        }

        for (uint i = 0; i < nsq; ++i) {
            const float v = simd_sum(acc[i]);
            if (lane == 0u) {
                red[i][sg] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w[32];
        for (uint i = 0; i < nsq; ++i) {
            float t = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                t += red[i][j];
            }
            w[i] = t * params.scale;
        }

        for (uint qi = 0; qi < Q; ++qi) {
            float m = -INFINITY;
            for (uint n = 0; n < NS; ++n) {
                m = max(m, w[n * Q + qi]);
            }
            float z = 0.0f;
            for (uint n = 0; n < NS; ++n) {
                const float e = metal::exp(w[n * Q + qi] - m);
                w[n * Q + qi] = e;
                z += e;
            }
            const float inv_z = 1.0f / z;
            for (uint n = 0; n < NS; ++n) {
                w[n * Q + qi] *= inv_z;
            }
        }

        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint h = tid + 256u * j;
            for (uint qi = 0; qi < Q; ++qi) {
                float mix_val = 0.0f;
                for (uint n = 0; n < NS; ++n) {
                    mix_val += w[n * Q + qi] * s_reg[n][j];
                }
                out_mix[(size_t(row) * size_t(Q) + qi) * 2304ul + h] = mix_val;
            }
        }
    } else {
        for (uint h = tid; h < H; h += nt) {
            float sv[8];
            for (uint b = 0; b < NB; ++b) {
                sv[b] = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + h];
            }
            sv[NB] = partial_n[row_off + h];
            for (uint qi = 0; qi < Q; ++qi) {
                const float qv = query[qi * H + h];
                for (uint n = 0; n < NS; ++n) {
                    acc[n * Q + qi] += sv[n] * qv;
                }
            }
        }

        for (uint i = 0; i < nsq; ++i) {
            const float v = simd_sum(acc[i]);
            if (lane == 0u) red[i][sg] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float w[32];
        for (uint i = 0; i < nsq; ++i) {
            float t = 0.0f;
            for (uint j = 0; j < num_sgs; ++j) t += red[i][j];
            w[i] = t * params.scale;
        }
        for (uint qi = 0; qi < Q; ++qi) {
            float m = -INFINITY;
            for (uint n = 0; n < NS; ++n) m = max(m, w[n * Q + qi]);
            float z = 0.0f;
            for (uint n = 0; n < NS; ++n) {
                w[n * Q + qi] = metal::exp(w[n * Q + qi] - m);
                z += w[n * Q + qi];
            }
            for (uint n = 0; n < NS; ++n) w[n * Q + qi] /= z;
        }
        for (uint h = tid; h < H; h += nt) {
            float sv[8];
            for (uint b = 0; b < NB; ++b) {
                sv[b] = blocks_buf[size_t(b) * size_t(params.block_stride) + row_off + h];
            }
            sv[NB] = partial_n[row_off + h];
            for (uint qi = 0; qi < Q; ++qi) {
                float mix_val = 0.0f;
                for (uint n = 0; n < NS; ++n) mix_val += w[n * Q + qi] * sv[n];
                out_mix[(size_t(row) * size_t(Q) + qi) * size_t(H) + h] = mix_val;
            }
        }
    }
}

// ============================================================================
// 5. ink_loop_gate — 100% SRAM-Fused Loop Message Controller
//    x_in: [L, 1, 2304] if params._pad0 == 1 (in_is_shared), else [L, count, 2304]
//    messages: [L, 4, 2304]
//    loop_down: [4, 2, 2304, 64]
//    loop_gain_forget: [4, 64, 4608]
//    out: [L, count, 2304]
// ============================================================================

kernel void ink_loop_gate(
    const device float* x_in            [[buffer(0)]],
    const device float* messages        [[buffer(1)]],
    const device float* loop_down       [[buffer(2)]],
    const device float* loop_gain_forget[[buffer(3)]],
    device float* out                   [[buffer(4)]],
    constant InkLoopGateParams& params  [[buffer(5)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                  [[threadgroups_per_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    uint row = 0u;
    uint m = 0u;
    if (params.count > 1u && tgs_per_grid.y == params.count) {
        row = tg_pos.x;
        m = tg_pos.y;
    } else {
        row = tg_pos.x / params.count;
        m = tg_pos.x % params.count;
    }
    if (row >= params.rows || m >= params.count) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint num_sgs = (nt + 31u) >> 5;
    const uint H = params.hidden;   // 2304
    const uint R = params.rank;     // 64
    const uint ctrl = params.ctrl_offset + m;
    const uint msg_slot = params.msg_offset + m;

    const bool in_shared = (params._pad0 == 1u);
    const size_t x_base = in_shared
        ? (size_t(row) * size_t(H))
        : ((size_t(row) * size_t(params.count) + size_t(m)) * size_t(H));
    const size_t msg_base = (size_t(row) * 4ul + size_t(msg_slot)) * size_t(H);
    const size_t out_base = (size_t(row) * size_t(params.count) + size_t(m)) * size_t(H);

    // 18 KB SRAM for normalized BF16-rounded inputs + reduction scratch
    threadgroup float s_ux[2304];
    threadgroup float s_um[2304];
    threadgroup float s_part[4][64];
    threadgroup float s_low[64];

    if (H == 2304u && R == 64u && nt == 256u) {
        float x_orig[9];
        float m_orig[9];
        float sq_x = 0.0f;
        float sq_m = 0.0f;

        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float xv = x_in[x_base + d];
            const float mv = messages[msg_base + d];
            x_orig[j] = xv;
            m_orig[j] = mv;
            sq_x += xv * xv;
            sq_m += mv * mv;
        }

        const float sx_sg = simd_sum(sq_x);
        const float sm_sg = simd_sum(sq_m);
        if (lane == 0u) {
            s_part[0][sg] = sx_sg;
            s_part[1][sg] = sm_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float tot_x = (lane < 8u) ? s_part[0][lane] : 0.0f;
        float tot_m = (lane < 8u) ? s_part[1][lane] : 0.0f;
        tot_x = simd_sum(tot_x);
        tot_m = simd_sum(tot_m);
        const float inv_x = metal::rsqrt(tot_x * (1.0f / 2304.0f) + params.eps);
        const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + params.eps);

        // Round unit_rms(x) and unit_rms(msg) to bfloat then float, stage into SRAM
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            s_ux[d] = float(bfloat(x_orig[j] * inv_x));
            s_um[d] = float(bfloat(m_orig[j] * inv_m));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 2: Coalesced [2304] @ [2304, 64] across 4 groups of 64 threads
        const uint col = tid & 63u;
        const uint k_grp = tid >> 6; // 0..3, each handles 576 rows
        const uint k_start = k_grp * 576u;
        const uint k_end = k_start + 576u;

        const device float* down_x = loop_down + (size_t(ctrl) * 2ul + 0ul) * 2304ul * 64ul + col;
        const device float* down_m = loop_down + (size_t(ctrl) * 2ul + 1ul) * 2304ul * 64ul + col;

        float acc_x = 0.0f;
        float acc_m = 0.0f;
        for (uint k = k_start; k < k_end; k += 4u) {
            acc_x += s_ux[k + 0u] * down_x[(k + 0u) * 64u]
                   + s_ux[k + 1u] * down_x[(k + 1u) * 64u]
                   + s_ux[k + 2u] * down_x[(k + 2u) * 64u]
                   + s_ux[k + 3u] * down_x[(k + 3u) * 64u];
            acc_m += s_um[k + 0u] * down_m[(k + 0u) * 64u]
                   + s_um[k + 1u] * down_m[(k + 1u) * 64u]
                   + s_um[k + 2u] * down_m[(k + 2u) * 64u]
                   + s_um[k + 3u] * down_m[(k + 3u) * 64u];
        }
        s_part[k_grp][col] = acc_x + acc_m;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            const float sum64 = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
            s_low[tid] = float(bfloat(sum64));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage 3: Coalesced [64] @ [64, 4608] -> gain & forget -> gated mix from registers!
        const device float* gf_base = loop_gain_forget + size_t(ctrl) * 64ul * 4608ul;
        float g_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float f_acc[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint r = 0; r < 64u; ++r) {
            const float lv = s_low[r];
            const device float* gf_row = gf_base + size_t(r) * 4608ul;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint d = tid + 256u * j;
                g_acc[j] += lv * gf_row[d];
                f_acc[j] += lv * gf_row[2304u + d];
            }
        }

        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float gain = safe_tanh(g_acc[j]);
            const float forget = safe_tanh(f_acc[j]);
            out[out_base + d] = (1.0f - forget) * x_orig[j] + gain * m_orig[j];
        }
    } else {
        // General fallback for arbitrary TG size
        float sq_x = 0.0f, sq_m = 0.0f;
        for (uint d = tid; d < H; d += nt) {
            const float xv = x_in[x_base + d];
            const float mv = messages[msg_base + d];
            sq_x += xv * xv;
            sq_m += mv * mv;
        }
        const float tot_x = tg_reduce_sum(sq_x, lane, sg, num_sgs, s_part[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float tot_m = tg_reduce_sum(sq_m, lane, sg, num_sgs, s_part[1]);
        const float inv_x = metal::rsqrt(tot_x / float(H) + params.eps);
        const float inv_m = metal::rsqrt(tot_m / float(H) + params.eps);

        for (uint d = tid; d < H; d += nt) {
            s_ux[d] = float(bfloat(x_in[x_base + d] * inv_x));
            s_um[d] = float(bfloat(messages[msg_base + d] * inv_m));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* down_x = loop_down + (size_t(ctrl) * 2ul + 0ul) * size_t(H) * size_t(R);
        const device float* down_m = loop_down + (size_t(ctrl) * 2ul + 1ul) * size_t(H) * size_t(R);
        for (uint r = tid; r < R; r += nt) {
            float sum = 0.0f;
            for (uint k = 0; k < H; ++k) {
                sum += s_ux[k] * down_x[k * R + r] + s_um[k] * down_m[k * R + r];
            }
            s_low[r] = float(bfloat(sum));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* gf_base = loop_gain_forget + size_t(ctrl) * size_t(R) * size_t(2u * H);
        for (uint d = tid; d < H; d += nt) {
            float ga = 0.0f, fa = 0.0f;
            for (uint r = 0; r < R; ++r) {
                const float lv = s_low[r];
                ga += lv * gf_base[size_t(r) * size_t(2u * H) + d];
                fa += lv * gf_base[size_t(r) * size_t(2u * H) + H + d];
            }
            out[out_base + d] = (1.0f - safe_tanh(fa)) * x_in[x_base + d] + safe_tanh(ga) * messages[msg_base + d];
        }
    }
}

// ============================================================================
// 6. ink_qmm — High-Bandwidth Multi-Row GEMV (L<=8) & Tensor-Unit GEMM (L>8)
//    y[rows, out_dim] = x[rows, in_dim] @ W[out_dim, in_dim]^T
// ============================================================================

inline float dot_q8_u4(
    const uint4 qw,
    const float4 x0,
    const float4 x1,
    const float4 x2,
    const float4 x3
) {
    const float4 c0 = float4(float(qw.x & 0xFFu), float((qw.x >> 8) & 0xFFu), float((qw.x >> 16) & 0xFFu), float(qw.x >> 24));
    const float4 c1 = float4(float(qw.y & 0xFFu), float((qw.y >> 8) & 0xFFu), float((qw.y >> 16) & 0xFFu), float(qw.y >> 24));
    const float4 c2 = float4(float(qw.z & 0xFFu), float((qw.z >> 8) & 0xFFu), float((qw.z >> 16) & 0xFFu), float(qw.z >> 24));
    const float4 c3 = float4(float(qw.w & 0xFFu), float((qw.w >> 8) & 0xFFu), float((qw.w >> 16) & 0xFFu), float(qw.w >> 24));
    return dot(x0, c0) + dot(x1, c1) + dot(x2, c2) + dot(x3, c3);
}

// Strict IEEE-754 `metal::precise::fma` Q8 16-element dot+bias step: immune to `-ffast-math`
// reassociation so M==1 (zero-barrier) == M=2..8 (SRAM) 200/200 bit-exactly at full FMA speed!
inline float q8_accum_step(
    const float acc_in,
    const float sc,
    const float bi,
    const uint4 qw,
    const uint4 u0,
    const uint4 u1
) {
    const float4 x0 = float4(as_type<bfloat4>(u0.xy));
    const float4 x1 = float4(as_type<bfloat4>(u0.zw));
    const float4 x2 = float4(as_type<bfloat4>(u1.xy));
    const float4 x3 = float4(as_type<bfloat4>(u1.zw));

    const float sx0 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, x0.x, x0.y), metal::precise::fma(1.0f, x0.z, x0.w));
    const float sx1 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, x1.x, x1.y), metal::precise::fma(1.0f, x1.z, x1.w));
    const float sx2 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, x2.x, x2.y), metal::precise::fma(1.0f, x2.z, x2.w));
    const float sx3 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, x3.x, x3.y), metal::precise::fma(1.0f, x3.z, x3.w));
    const float xsum = metal::precise::fma(1.0f, metal::precise::fma(1.0f, sx0, sx1), metal::precise::fma(1.0f, sx2, sx3));

    const float d0 = metal::precise::fma(x0.w, float(qw.x >> 24),
                     metal::precise::fma(x0.z, float((qw.x >> 16) & 0xFFu),
                     metal::precise::fma(x0.y, float((qw.x >> 8) & 0xFFu), metal::precise::fma(x0.x, float(qw.x & 0xFFu), 0.0f))));
    const float d1 = metal::precise::fma(x1.w, float(qw.y >> 24),
                     metal::precise::fma(x1.z, float((qw.y >> 16) & 0xFFu),
                     metal::precise::fma(x1.y, float((qw.y >> 8) & 0xFFu), metal::precise::fma(x1.x, float(qw.y & 0xFFu), 0.0f))));
    const float d2 = metal::precise::fma(x2.w, float(qw.z >> 24),
                     metal::precise::fma(x2.z, float((qw.z >> 16) & 0xFFu),
                     metal::precise::fma(x2.y, float((qw.z >> 8) & 0xFFu), metal::precise::fma(x2.x, float(qw.z & 0xFFu), 0.0f))));
    const float d3 = metal::precise::fma(x3.w, float(qw.w >> 24),
                     metal::precise::fma(x3.z, float((qw.w >> 16) & 0xFFu),
                     metal::precise::fma(x3.y, float((qw.w >> 8) & 0xFFu), metal::precise::fma(x3.x, float(qw.w & 0xFFu), 0.0f))));

    const float dot16 = metal::precise::fma(1.0f, metal::precise::fma(1.0f, d0, d1), metal::precise::fma(1.0f, d2, d3));
    const float sb = metal::precise::fma(sc, dot16, metal::precise::fma(bi, xsum, 0.0f));
    return metal::precise::fma(1.0f, acc_in, sb);
}

inline float dot_q4_u2(
    const uint2 qw,
    const float4 x0,
    const float4 x1,
    const float4 x2,
    const float4 x3
) {
    const float4 c0 = float4(float(qw.x & 0xFu), float((qw.x >> 4) & 0xFu), float((qw.x >> 8) & 0xFu), float((qw.x >> 12) & 0xFu));
    const float4 c1 = float4(float((qw.x >> 16) & 0xFu), float((qw.x >> 20) & 0xFu), float((qw.x >> 24) & 0xFu), float((qw.x >> 28) & 0xFu));
    const float4 c2 = float4(float(qw.y & 0xFu), float((qw.y >> 4) & 0xFu), float((qw.y >> 8) & 0xFu), float((qw.y >> 12) & 0xFu));
    const float4 c3 = float4(float((qw.y >> 16) & 0xFu), float((qw.y >> 20) & 0xFu), float((qw.y >> 24) & 0xFu), float((qw.y >> 28) & 0xFu));
    return dot(x0, c0) + dot(x1, c1) + dot(x2, c2) + dot(x3, c3);
}

inline float dot_nvfp4_u2(
    const uint2 qw,
    const float4 x0,
    const float4 x1,
    const float4 x2,
    const float4 x3
) {
    const float4 c0 = float4(k_nvfp4_lut[qw.x & 0xFu], k_nvfp4_lut[(qw.x >> 4) & 0xFu], k_nvfp4_lut[(qw.x >> 8) & 0xFu], k_nvfp4_lut[(qw.x >> 12) & 0xFu]);
    const float4 c1 = float4(k_nvfp4_lut[(qw.x >> 16) & 0xFu], k_nvfp4_lut[(qw.x >> 20) & 0xFu], k_nvfp4_lut[(qw.x >> 24) & 0xFu], k_nvfp4_lut[(qw.x >> 28) & 0xFu]);
    const float4 c2 = float4(k_nvfp4_lut[qw.y & 0xFu], k_nvfp4_lut[(qw.y >> 4) & 0xFu], k_nvfp4_lut[(qw.y >> 8) & 0xFu], k_nvfp4_lut[(qw.y >> 12) & 0xFu]);
    const float4 c3 = float4(k_nvfp4_lut[(qw.y >> 16) & 0xFu], k_nvfp4_lut[(qw.y >> 20) & 0xFu], k_nvfp4_lut[(qw.y >> 24) & 0xFu], k_nvfp4_lut[(qw.y >> 28) & 0xFu]);
    return dot(x0, c0) + dot(x1, c1) + dot(x2, c2) + dot(x3, c3);
}

template <uint BN>
inline void qmm_multirow_sg(
    const device bfloat* x,
    const device void* w,
    const device void* scales,
    const device void* biases,
    device bfloat* y,
    const uint M_count,
    const uint m_base,
    const uint N,
    const uint K,
    const uint mode,
    const uint n0,
    const uint lane
) {
    // Ultra-high-bandwidth zero-spill 128-bit uint4 sub-simdgroup paths for K % 128 == 0:
    if (mode == 2u && (K & 127u) == 0u) {
        // 8 lanes per output column (8 * 16B = 128B cache line), 4 columns per pass
        constexpr uint COLS_PER_PASS = 4u;
        constexpr uint PASSES = BN / COLS_PER_PASS;
        const uint sub = lane & 7u;   // 0..7
        const uint r_sub = lane >> 3; // 0..3
        const uint w_stride = K >> 2;
        const uint sb_stride = K >> 6;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device bfloat* sp = (const device bfloat*)scales;
        const device bfloat* bp = (const device bfloat*)biases;

        if (M_count == 1u) {
            float acc0[PASSES];
            #pragma unroll
            for (uint p = 0; p < PASSES; ++p) acc0[p] = 0.0f;
            const device bfloat* xrow0 = x + size_t(m_base) * size_t(K);

            for (uint k_base = 0u; k_base < K; k_base += 128u) {
                const uint k_col = k_base + sub * 16u;
                const uint w_idx = k_col >> 2;
                const uint grp = k_col >> 6;

                const device uint4* xp = (const device uint4*)(xrow0 + k_col);
                const uint4 u0 = xp[0];
                const uint4 u1 = xp[1];

                #pragma unroll
                for (uint p = 0; p < PASSES; ++p) {
                    const uint col_n = n0 + p * 4u + r_sub;
                    if (col_n < N) {
                        const uint4 qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                        const float sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                        acc0[p] = q8_accum_step(acc0[p], sc, bi, qw, u0, u1);
                    }
                }
            }

            #pragma unroll
            for (uint p = 0; p < PASSES; ++p) {
                const uint col_n = n0 + p * 4u + r_sub;
                float sum = acc0[p];
                sum += simd_shuffle_xor(sum, 1u);
                sum += simd_shuffle_xor(sum, 2u);
                sum += simd_shuffle_xor(sum, 4u);
                if (sub == 0u && col_n < N) {
                    y[size_t(m_base) * size_t(N) + col_n] = bfloat(sum);
                }
            }
            return;
        }

        // Multi-row verify (M_count = 2..8): pure scalar accumulators -> ZERO stack spill!
        if (PASSES == 1u) {
            const uint col_n = n0 + r_sub;
            const bool active_col = (col_n < N);
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

            for (uint k_base = 0u; k_base < K; k_base += 128u) {
                const uint k_col = k_base + sub * 16u;
                const uint w_idx = k_col >> 2;
                const uint grp = k_col >> 6;

                uint4 qw = uint4(0u);
                float sc = 0.0f, bi = 0.0f;
                if (active_col) {
                    qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                    sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                    bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                }

                #define Q8_ROW_ACC(IDX, ACC_VAR) \
                    if (M_count > (IDX)) { \
                        const device uint4* xp = (const device uint4*)(x + size_t(m_base + (IDX)) * size_t(K) + k_col); \
                        const uint4 u0 = xp[0], u1 = xp[1]; \
                        const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw)); \
                        const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw)); \
                        const float4 s4 = (x0 + x1) + (x2 + x3); \
                        const float xsum = (s4.x + s4.y) + (s4.z + s4.w); \
                        if (active_col) ACC_VAR += sc * dot_q8_u4(qw, x0, x1, x2, x3) + bi * xsum; \
                    }
                Q8_ROW_ACC(0u, a0)
                Q8_ROW_ACC(1u, a1)
                Q8_ROW_ACC(2u, a2)
                Q8_ROW_ACC(3u, a3)
                Q8_ROW_ACC(4u, a4)
                Q8_ROW_ACC(5u, a5)
                Q8_ROW_ACC(6u, a6)
                Q8_ROW_ACC(7u, a7)
                #undef Q8_ROW_ACC
            }

            #define Q8_ROW_OUT(IDX, ACC_VAR) \
                if (M_count > (IDX)) { \
                    float sum = ACC_VAR; \
                    sum += simd_shuffle_xor(sum, 1u); \
                    sum += simd_shuffle_xor(sum, 2u); \
                    sum += simd_shuffle_xor(sum, 4u); \
                    if (sub == 0u && active_col) y[size_t(m_base + (IDX)) * size_t(N) + col_n] = bfloat(sum); \
                }
            Q8_ROW_OUT(0u, a0)
            Q8_ROW_OUT(1u, a1)
            Q8_ROW_OUT(2u, a2)
            Q8_ROW_OUT(3u, a3)
            Q8_ROW_OUT(4u, a4)
            Q8_ROW_OUT(5u, a5)
            Q8_ROW_OUT(6u, a6)
            Q8_ROW_OUT(7u, a7)
            #undef Q8_ROW_OUT
            return;
        }

        float acc[8][PASSES];
        #pragma unroll
        for (uint m = 0; m < 8u; ++m) {
            #pragma unroll
            for (uint p = 0; p < PASSES; ++p) acc[m][p] = 0.0f;
        }

        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + sub * 16u;
            const uint w_idx = k_col >> 2;
            const uint grp = k_col >> 6;

            uint4 qw_p[PASSES];
            float sc_p[PASSES], bi_p[PASSES];
            #pragma unroll
            for (uint p = 0; p < PASSES; ++p) {
                const uint col_n = n0 + p * 4u + r_sub;
                if (col_n < N) {
                    qw_p[p] = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                    sc_p[p] = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                    bi_p[p] = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                } else {
                    qw_p[p] = uint4(0u);
                    sc_p[p] = 0.0f;
                    bi_p[p] = 0.0f;
                }
            }

            for (uint m = 0; m < M_count; ++m) {
                const device uint4* xp = (const device uint4*)(x + size_t(m_base + m) * size_t(K) + k_col);
                const uint4 u0 = xp[0];
                const uint4 u1 = xp[1];
                const float4 x0 = float4(as_type<bfloat4>(u0.xy));
                const float4 x1 = float4(as_type<bfloat4>(u0.zw));
                const float4 x2 = float4(as_type<bfloat4>(u1.xy));
                const float4 x3 = float4(as_type<bfloat4>(u1.zw));
                const float4 s4 = (x0 + x1) + (x2 + x3);
                const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                #pragma unroll
                for (uint p = 0; p < PASSES; ++p) {
                    acc[m][p] += sc_p[p] * dot_q8_u4(qw_p[p], x0, x1, x2, x3) + bi_p[p] * xsum;
                }
            }
        }

        #pragma unroll
        for (uint p = 0; p < PASSES; ++p) {
            const uint col_n = n0 + p * 4u + r_sub;
            for (uint m = 0; m < M_count; ++m) {
                float sum = acc[m][p];
                sum += simd_shuffle_xor(sum, 1u);
                sum += simd_shuffle_xor(sum, 2u);
                sum += simd_shuffle_xor(sum, 4u);
                if (sub == 0u && col_n < N) {
                    y[size_t(m_base + m) * size_t(N) + col_n] = bfloat(sum);
                }
            }
        }
        return;
    }

    if (mode == 3u && (K & 127u) == 0u) {
        const uint sub = lane & 3u;   // 0..3
        const uint r_sub = lane >> 2; // 0..7
        const uint w_stride = K >> 3;
        const uint sb_stride = K >> 6;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device bfloat* sp = (const device bfloat*)scales;
        const device bfloat* bp = (const device bfloat*)biases;
        const uint col_n = n0 + r_sub;
        const bool active_col = (r_sub < BN) && (col_n < N);

        if (M_count == 1u) {
            float acc0 = 0.0f;
            const device bfloat* xrow0 = x + size_t(m_base) * size_t(K);
            for (uint k_base = 0u; k_base < K; k_base += 128u) {
                const uint k_col = k_base + sub * 32u;
                const device uint4* xp = (const device uint4*)(xrow0 + k_col);
                const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
                const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
                const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
                const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
                const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
                if (active_col) {
                    const uint w_idx = k_col >> 3;
                    const uint grp = k_col >> 6;
                    const uint4 qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                    const float sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                    const float bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                    const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                    const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                    acc0 += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum;
                }
            }
            acc0 += simd_shuffle_xor(acc0, 1u);
            acc0 += simd_shuffle_xor(acc0, 2u);
            if (sub == 0u && active_col) {
                y[size_t(m_base) * size_t(N) + col_n] = bfloat(acc0);
            }
            return;
        }

        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + sub * 32u;
            const uint w_idx = k_col >> 3;
            const uint grp = k_col >> 6;

            uint4 qw = uint4(0u);
            float sc = 0.0f, bi = 0.0f;
            if (active_col) {
                qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + w_idx);
                sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
            }

            #define Q4_ROW_ACC(IDX, ACC_VAR) \
                if (M_count > (IDX)) { \
                    const device uint4* xp = (const device uint4*)(x + size_t(m_base + (IDX)) * size_t(K) + k_col); \
                    const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3]; \
                    const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw)); \
                    const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw)); \
                    const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw)); \
                    const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw)); \
                    const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7); \
                    const float xsum = (s4.x + s4.y) + (s4.z + s4.w); \
                    if (active_col) ACC_VAR += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum; \
                }
            Q4_ROW_ACC(0u, a0)
            Q4_ROW_ACC(1u, a1)
            Q4_ROW_ACC(2u, a2)
            Q4_ROW_ACC(3u, a3)
            Q4_ROW_ACC(4u, a4)
            Q4_ROW_ACC(5u, a5)
            Q4_ROW_ACC(6u, a6)
            Q4_ROW_ACC(7u, a7)
            #undef Q4_ROW_ACC
        }

        #define Q4_ROW_OUT(IDX, ACC_VAR) \
            if (M_count > (IDX)) { \
                float sum = ACC_VAR; \
                sum += simd_shuffle_xor(sum, 1u); \
                sum += simd_shuffle_xor(sum, 2u); \
                if (sub == 0u && active_col) y[size_t(m_base + (IDX)) * size_t(N) + col_n] = bfloat(sum); \
            }
        Q4_ROW_OUT(0u, a0)
        Q4_ROW_OUT(1u, a1)
        Q4_ROW_OUT(2u, a2)
        Q4_ROW_OUT(3u, a3)
        Q4_ROW_OUT(4u, a4)
        Q4_ROW_OUT(5u, a5)
        Q4_ROW_OUT(6u, a6)
        Q4_ROW_OUT(7u, a7)
        #undef Q4_ROW_OUT
        return;
    }

    float acc[8][BN];
    #pragma unroll
    for (uint m = 0; m < 8u; ++m) {
        #pragma unroll
        for (uint b = 0; b < BN; ++b) {
            acc[m][b] = 0.0f;
        }
    }

    if (mode == 2u) {
        // Affine Q8, group_size = 64: 1 uint32 (4 bytes = 4 weights) per lane -> 128 weights (2 groups) per step!
        const uint w_stride = K >> 2;
        const uint sb_stride = K >> 6;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device bfloat* sp = (const device bfloat*)scales;
        const device bfloat* bp = (const device bfloat*)biases;

        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + lane * 4u;
            if (k_col < K) {
                const uint w_idx = k_col >> 2;
                const uint grp = k_col >> 6;

                float4 xv[8];
                float xsum[8];
                for (uint m = 0; m < M_count; ++m) {
                    const device bfloat* xrow = x + size_t(m_base + m) * size_t(K) + k_col;
                    const float x0 = float(xrow[0]);
                    const float x1 = float(xrow[1]);
                    const float x2 = float(xrow[2]);
                    const float x3 = float(xrow[3]);
                    xv[m] = float4(x0, x1, x2, x3);
                    xsum[m] = x0 + x1 + x2 + x3;
                }

                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const uint32_t packed = wp[size_t(col_n) * size_t(w_stride) + w_idx];
                        const float sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float4 codes = float4(
                            float(packed & 0xFFu),
                            float((packed >> 8) & 0xFFu),
                            float((packed >> 16) & 0xFFu),
                            float(packed >> 24)
                        );
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += sc * dot(xv[m], codes) + bi * xsum[m];
                        }
                    }
                }
            }
        }
    } else if (mode == 3u) {
        // Affine Q4, group_size = 64: 1 uint32 (8 nibbles = 8 weights) per lane -> 256 weights (4 groups) per step!
        const uint w_stride = K >> 3;
        const uint sb_stride = K >> 6;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device bfloat* sp = (const device bfloat*)scales;
        const device bfloat* bp = (const device bfloat*)biases;

        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            const uint k_col = k_base + lane * 8u;
            if (k_col < K) {
                const uint w_idx = k_col >> 3;
                const uint grp = k_col >> 6;

                float4 xv_lo[8];
                float4 xv_hi[8];
                float xsum[8];
                for (uint m = 0; m < M_count; ++m) {
                    const uint4 raw = *(const device uint4*)(x + size_t(m_base + m) * size_t(K) + k_col);
                    const bfloat4 bf_lo = as_type<bfloat4>(raw.xy);
                    const bfloat4 bf_hi = as_type<bfloat4>(raw.zw);
                    const float4 f_lo = float4(bf_lo);
                    const float4 f_hi = float4(bf_hi);
                    xv_lo[m] = f_lo;
                    xv_hi[m] = f_hi;
                    xsum[m] = (f_lo.x + f_lo.y + f_lo.z + f_lo.w) + (f_hi.x + f_hi.y + f_hi.z + f_hi.w);
                }

                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const uint32_t packed = wp[size_t(col_n) * size_t(w_stride) + w_idx];
                        const float sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                        const float4 c_lo = float4(
                            float(packed & 0xFu),
                            float((packed >> 4) & 0xFu),
                            float((packed >> 8) & 0xFu),
                            float((packed >> 12) & 0xFu)
                        );
                        const float4 c_hi = float4(
                            float((packed >> 16) & 0xFu),
                            float((packed >> 20) & 0xFu),
                            float((packed >> 24) & 0xFu),
                            float((packed >> 28) & 0xFu)
                        );
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += sc * (dot(xv_lo[m], c_lo) + dot(xv_hi[m], c_hi)) + bi * xsum[m];
                        }
                    }
                }
            }
        }
    } else if (mode == 0u) {
        // Dense BF16: 4 bfloats (uint2) per lane -> 128 elements per step
        const device bfloat* wp = (const device bfloat*)w;
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + lane * 4u;
            if (k_col + 3u < K) {
                float4 xv[8];
                for (uint m = 0; m < M_count; ++m) {
                    const uint2 xraw = *(const device uint2*)(x + size_t(m_base + m) * size_t(K) + k_col);
                    xv[m] = float4(as_type<bfloat4>(xraw));
                }
                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const uint2 wraw = *(const device uint2*)(wp + size_t(col_n) * size_t(K) + k_col);
                        const float4 wv = float4(as_type<bfloat4>(wraw));
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += dot(xv[m], wv);
                        }
                    }
                }
            } else {
                for (uint k = k_col; k < K; ++k) {
                    for (uint b = 0; b < BN; ++b) {
                        const uint col_n = n0 + b;
                        if (col_n < N) {
                            const float wv = float(wp[size_t(col_n) * size_t(K) + k]);
                            for (uint m = 0; m < M_count; ++m) {
                                acc[m][b] += float(x[size_t(m_base + m) * size_t(K) + k]) * wv;
                            }
                        }
                    }
                }
            }
        }
    } else if (mode == 1u) {
        // Dense F32: 4 floats per lane -> 128 elements per step
        const device float* wp = (const device float*)w;
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + lane * 4u;
            if (k_col + 3u < K) {
                float4 xv[8];
                for (uint m = 0; m < M_count; ++m) {
                    const uint2 xraw = *(const device uint2*)(x + size_t(m_base + m) * size_t(K) + k_col);
                    xv[m] = float4(as_type<bfloat4>(xraw));
                }
                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const float4 wv = *(const device float4*)(wp + size_t(col_n) * size_t(K) + k_col);
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += dot(xv[m], wv);
                        }
                    }
                }
            }
        }
    } else if (mode == 4u) {
        // NVFP4 gs=16 (with optional float global_scale in biases if non-null)
        const uint w_stride = K >> 3;
        const uint s_stride = K >> 4;
        const device uint32_t* wp = (const device uint32_t*)w;
        const device uint8_t* sp = (const device uint8_t*)scales;

        for (uint k_base = 0u; k_base < K; k_base += 256u) {
            const uint k_col = k_base + lane * 8u;
            if (k_col < K) {
                const uint w_idx = k_col >> 3;
                const uint grp = k_col >> 4;
                float4 xv_lo[8], xv_hi[8];
                for (uint m = 0; m < M_count; ++m) {
                    const uint4 raw = *(const device uint4*)(x + size_t(m_base + m) * size_t(K) + k_col);
                    xv_lo[m] = float4(as_type<bfloat4>(raw.xy));
                    xv_hi[m] = float4(as_type<bfloat4>(raw.zw));
                }
                #pragma unroll
                for (uint b = 0; b < BN; ++b) {
                    const uint col_n = n0 + b;
                    if (col_n < N) {
                        const uint32_t packed = wp[size_t(col_n) * size_t(w_stride) + w_idx];
                        const float sc = decode_fp8_e4m3(sp[size_t(col_n) * size_t(s_stride) + grp]);
                        const float4 c_lo = float4(
                            decode_nvfp4_e2m1(packed),
                            decode_nvfp4_e2m1(packed >> 4),
                            decode_nvfp4_e2m1(packed >> 8),
                            decode_nvfp4_e2m1(packed >> 12)
                        );
                        const float4 c_hi = float4(
                            decode_nvfp4_e2m1(packed >> 16),
                            decode_nvfp4_e2m1(packed >> 20),
                            decode_nvfp4_e2m1(packed >> 24),
                            decode_nvfp4_e2m1(packed >> 28)
                        );
                        for (uint m = 0; m < M_count; ++m) {
                            acc[m][b] += sc * (dot(xv_lo[m], c_lo) + dot(xv_hi[m], c_hi));
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (uint b = 0; b < BN; ++b) {
        const uint col_n = n0 + b;
        for (uint m = 0; m < M_count; ++m) {
            const float sum = simd_sum(acc[m][b]);
            if (lane == 0u && col_n < N) {
                y[size_t(m_base + m) * size_t(N) + col_n] = bfloat(sum);
            }
        }
    }
}

// Match the original Q8 pair of 32-activation partial sums and its shuffle.
kernel void ink_q8_xsum(
    const device bfloat* xq [[buffer(0)]],
    const device bfloat* xk [[buffer(1)]],
    const device bfloat* xv [[buffer(2)]],
    device float* sums      [[buffer(3)]],
    constant uint& groups   [[buffer(4)]],
    uint3 gid               [[thread_position_in_grid]],
    uint3 grid              [[threadgroups_per_grid]]
) {
    const uint g = gid.x >> 1;
    if (g >= groups) return;
    const device bfloat* x = gid.z == 0 ? xq : (gid.z == 1 ? xk : xv);
    const uint i = gid.y * groups + g;
    const device uint4* xp = (const device uint4*)(x + i * 64u + (gid.x & 1u) * 32u);
    float4 s4 = float4(0.0f);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        const uint4 u = xp[j];
        s4 += float4(as_type<bfloat4>(u.xy)) + float4(as_type<bfloat4>(u.zw));
    }
    const float half_sum = (s4.x + s4.y) + (s4.z + s4.w);
    const float sum = half_sum + simd_shuffle_xor(half_sum, 1u);
    if ((gid.x & 1u) == 0u) sums[gid.z * grid.y * groups + i] = sum;
}

kernel void ink_qmm(
    const device bfloat* x        [[buffer(0)]],
    const device void* w          [[buffer(1)]],
    const device void* scales     [[buffer(2)]],
    const device void* biases     [[buffer(3)]],
    device bfloat* y              [[buffer(4)]],
    constant InkGemmParams& params[[buffer(5)]],
    const device float* sums      [[buffer(6)]],
    uint3 tg_pos                  [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid            [[threadgroups_per_grid]],
    uint3 tid_vec                 [[thread_position_in_threadgroup]],
    uint3 tg_size                 [[threads_per_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]]
) {
    const uint M = params.rows;
    const uint N = params.out_dim;
    const uint K = params.in_dim;
    if (M == 0u || N == 0u || K == 0u) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = nt >> 5;

    // ------------------------------------------------------------------------
    // Path A: Decode & Speculative Verify (M <= 8), OR small TG (< 128)
    // Shared-weight multi-row register accumulation (reads W ONCE for all M!)
    // ------------------------------------------------------------------------
    if (M <= 8u || nt < 128u || (K & 63u) != 0u) {
        const uint global_sg = tg_pos.x * nsg + sg;
        const uint total_sgs = tgs_per_grid.x * nsg;

        // Fast SRAM-broadcast multi-row path (M = 2..8, nt = 128, K % 128 == 0):
        // M == 1 skips SRAM barriers completely and executes bit-identical q8_accum_step!
        if (M >= 2u && M <= 8u && nt == 128u && tgs_per_grid.y == 1u && (K & 127u) == 0u) {
            threadgroup uint4 sx_u4[128];

            if (params.mode == 2u && total_sgs * 4u >= N) {
                const uint sub = lane & 7u;
                const uint r_sub = lane >> 3;
                const uint col_n = global_sg * 4u + r_sub;
                const bool active_col = (col_n < N);
                const uint w_stride = K >> 2;
                const uint sb_stride = K >> 6;
                const device uint32_t* wp = (const device uint32_t*)w;
                const device bfloat* sp = (const device bfloat*)scales;
                const device bfloat* bp = (const device bfloat*)biases;

                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
                const uint rm_load = tid >> 4;
                const uint ru_load = tid & 15u;

                for (uint k_base = 0u; k_base < K; k_base += 128u) {
                    sx_u4[tid] = (rm_load < M)
                        ? *(const device uint4*)(x + size_t(rm_load) * size_t(K) + k_base + ru_load * 8u)
                        : uint4(0u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint4 qw = uint4(0u);
                    float sc = 0.0f, bi = 0.0f;
                    if (active_col) {
                        const uint k_col = k_base + sub * 16u;
                        qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + (k_col >> 2));
                        const uint grp = k_col >> 6;
                        sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                    }

                    #define Q8_SRAM_ACC(IDX, ACC_V) \
                        if (M > (IDX)) { \
                            const uint4 u0 = sx_u4[(IDX) * 16u + sub * 2u]; \
                            const uint4 u1 = sx_u4[(IDX) * 16u + sub * 2u + 1u]; \
                            if (active_col) ACC_V = q8_accum_step(ACC_V, sc, bi, qw, u0, u1); \
                        }
                    Q8_SRAM_ACC(0u, a0)
                    Q8_SRAM_ACC(1u, a1)
                    Q8_SRAM_ACC(2u, a2)
                    Q8_SRAM_ACC(3u, a3)
                    Q8_SRAM_ACC(4u, a4)
                    Q8_SRAM_ACC(5u, a5)
                    Q8_SRAM_ACC(6u, a6)
                    Q8_SRAM_ACC(7u, a7)
                    #undef Q8_SRAM_ACC
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                #define Q8_SRAM_OUT(IDX, ACC_V) \
                    if (M > (IDX)) { \
                        float sum = ACC_V; \
                        sum += simd_shuffle_xor(sum, 1u); \
                        sum += simd_shuffle_xor(sum, 2u); \
                        sum += simd_shuffle_xor(sum, 4u); \
                        if (sub == 0u && active_col) y[size_t(IDX) * size_t(N) + col_n] = bfloat(sum); \
                    }
                Q8_SRAM_OUT(0u, a0)
                Q8_SRAM_OUT(1u, a1)
                Q8_SRAM_OUT(2u, a2)
                Q8_SRAM_OUT(3u, a3)
                Q8_SRAM_OUT(4u, a4)
                Q8_SRAM_OUT(5u, a5)
                Q8_SRAM_OUT(6u, a6)
                Q8_SRAM_OUT(7u, a7)
                #undef Q8_SRAM_OUT
                return;
            }

            if (params.mode == 3u && total_sgs * 8u >= N) {
                const uint sub = lane & 3u;
                const uint r_sub = lane >> 2;
                const uint col_n = global_sg * 8u + r_sub;
                const bool active_col = (col_n < N);
                const uint w_stride = K >> 3;
                const uint sb_stride = K >> 6;
                const device uint32_t* wp = (const device uint32_t*)w;
                const device bfloat* sp = (const device bfloat*)scales;
                const device bfloat* bp = (const device bfloat*)biases;

                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
                const uint rm_load = tid >> 4;
                const uint ru_load = tid & 15u;

                for (uint k_base = 0u; k_base < K; k_base += 128u) {
                    sx_u4[tid] = (rm_load < M)
                        ? *(const device uint4*)(x + size_t(rm_load) * size_t(K) + k_base + ru_load * 8u)
                        : uint4(0u);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint4 qw = uint4(0u);
                    float sc = 0.0f, bi = 0.0f;
                    if (active_col) {
                        const uint k_col = k_base + sub * 32u;
                        qw = *(const device uint4*)(wp + size_t(col_n) * size_t(w_stride) + (k_col >> 3));
                        const uint grp = k_col >> 6;
                        sc = float(sp[size_t(col_n) * size_t(sb_stride) + grp]);
                        bi = float(bp[size_t(col_n) * size_t(sb_stride) + grp]);
                    }

                    #define Q4_SRAM_ACC(IDX, ACC_V) \
                        if (M > (IDX)) { \
                            const uint base_u = (IDX) * 16u + sub * 4u; \
                            const uint4 u0 = sx_u4[base_u], u1 = sx_u4[base_u + 1u], u2 = sx_u4[base_u + 2u], u3 = sx_u4[base_u + 3u]; \
                            const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw)); \
                            const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw)); \
                            const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw)); \
                            const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw)); \
                            const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7); \
                            const float xsum = (s4.x + s4.y) + (s4.z + s4.w); \
                            if (active_col) ACC_V += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum; \
                        }
                    Q4_SRAM_ACC(0u, a0)
                    Q4_SRAM_ACC(1u, a1)
                    Q4_SRAM_ACC(2u, a2)
                    Q4_SRAM_ACC(3u, a3)
                    Q4_SRAM_ACC(4u, a4)
                    Q4_SRAM_ACC(5u, a5)
                    Q4_SRAM_ACC(6u, a6)
                    Q4_SRAM_ACC(7u, a7)
                    #undef Q4_SRAM_ACC
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                #define Q4_SRAM_OUT(IDX, ACC_V) \
                    if (M > (IDX)) { \
                        float sum = ACC_V; \
                        sum += simd_shuffle_xor(sum, 1u); \
                        sum += simd_shuffle_xor(sum, 2u); \
                        if (sub == 0u && active_col) y[size_t(IDX) * size_t(N) + col_n] = bfloat(sum); \
                    }
                Q4_SRAM_OUT(0u, a0)
                Q4_SRAM_OUT(1u, a1)
                Q4_SRAM_OUT(2u, a2)
                Q4_SRAM_OUT(3u, a3)
                Q4_SRAM_OUT(4u, a4)
                Q4_SRAM_OUT(5u, a5)
                Q4_SRAM_OUT(6u, a6)
                Q4_SRAM_OUT(7u, a7)
                #undef Q4_SRAM_OUT
                return;
            }
        }

        // Determine row slice owned by tg_pos.y (normally tgs_per_grid.y == 1 -> all M rows!)
        const uint rows_per_gy = (M + tgs_per_grid.y - 1u) / tgs_per_grid.y;
        const uint m_start = tg_pos.y * rows_per_gy;
        if (m_start >= M) return;
        const uint m_end = min(M, m_start + rows_per_gy);

        for (uint mb = m_start; mb < m_end; mb += 8u) {
            const uint mc = min(8u, m_end - mb);
            if (total_sgs * 4u >= N) {
                const uint n0 = global_sg * 4u;
                if (n0 < N) {
                    qmm_multirow_sg<4u>(x, w, scales, biases, y, mc, mb, N, K, params.mode, n0, lane);
                }
            } else {
                for (uint n0 = global_sg * 8u; n0 < N; n0 += total_sgs * 8u) {
                    qmm_multirow_sg<8u>(x, w, scales, biases, y, mc, mb, N, K, params.mode, n0, lane);
                }
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Path B: Metal 4 NAX Double-Buffered Prefill GEMM (M > 8, BN=64, BK=64)
    // BM=64 when M>=64 & grid.y == ceil(M/64), else BM=32.
    // Direct device tA slices (0 As SRAM), Ws[2][64*64] double-buffered (1 barrier/K),
    // and direct cT register stores (0 Cs SRAM)!
    // ------------------------------------------------------------------------
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    const bool use_bm64 = (M >= 64u) && (tgs_per_grid.y == ((M + 63u) >> 6));
    const uint BM = use_bm64 ? 64u : 32u;

    threadgroup bfloat Ws[2][BN * BK];      // 16 KiB double-buffered weights (stride 64)
    threadgroup float s_sc[2][BN];          // 512 B FP32 scales for exact factored Q8 NAX
    threadgroup float s_bi[2][BN];          // 512 B FP32 biases for exact factored Q8 NAX
    threadgroup float s_xsum[2][64];        // 512 B FP32 row sums for exact factored Q8 NAX
    threadgroup bfloat2 s_lut_pair[256];    // 1 KiB byte-pair LUT (modes 3 & 4)

    if (params.mode == 3u || params.mode == 4u) {
        for (uint b = tid; b < 256u; b += nt) {
            if (params.mode == 4u) {
                s_lut_pair[b] = bfloat2(bfloat(decode_nvfp4_e2m1(b)), bfloat(decode_nvfp4_e2m1(b >> 4)));
            } else {
                s_lut_pair[b] = bfloat2(bfloat(float(b & 0xFu)), bfloat(float(b >> 4)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint m_tiles = (M + BM - 1u) / BM;
    const uint n_tiles = (N + BN - 1u) / BN;

    // 4 simdgroups (128 threads): 2x2 grid -> sg_m in {0,1}, sg_n in {0,1} (32 cols each)
    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = (sg & 1u);
    const uint rn = tid >> 1;          // 0..63
    const uint rk = (tid & 1u) << 5;   // 0 or 32

    using dtensor_bf = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using ttensor_bf = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    dtensor_bf tA(const_cast<device bfloat*>(x), dextents<int, 2>(int(K), int(M)), metal::array<int, 2>{1, int(K)});
    ttensor_bf tB0(Ws[0], dextents<int, 2>(int(BK), int(BN)), metal::array<int, 2>{1, int(BK)});
    ttensor_bf tB1(Ws[1], dextents<int, 2>(int(BK), int(BN)), metal::array<int, 2>{1, int(BK)});

    constexpr auto desc64 = matmul2d_descriptor(
        16, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc64_mul = matmul2d_descriptor(
        16, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc64, execution_simdgroup> op64;
    matmul2d<desc64_mul, execution_simdgroup> op64_mul;

    auto dequant_w32 = [&](uint buf_idx, uint n0, uint k0) {
        const uint gn = n0 + rn;
        threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Ws[buf_idx] + rn * BK + rk);
        if (gn < N) {
            if (params.mode == 2u) {
                const uint grp = k0 >> 6;
                const bfloat2 sc2 = bfloat2(((const device bfloat*)scales)[size_t(gn) * (K >> 6) + grp]);
                const bfloat2 bi2 = bfloat2(((const device bfloat*)biases)[size_t(gn) * (K >> 6) + grp]);
                const device uint4* qwp = (const device uint4*)(((const device uint32_t*)w) + size_t(gn) * (K >> 2) + ((k0 + rk) >> 2));
                const uint4 qw0 = qwp[0], qw1 = qwp[1];
                const uint32_t words[8] = { qw0.x, qw0.y, qw0.z, qw0.w, qw1.x, qw1.y, qw1.z, qw1.w };
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    const uint32_t word = words[j];
                    b_dst2[j * 2u + 0u] = bfloat2(bfloat(ushort(word & 0xFFu)), bfloat(ushort((word >> 8) & 0xFFu))) * sc2 + bi2;
                    b_dst2[j * 2u + 1u] = bfloat2(bfloat(ushort((word >> 16) & 0xFFu)), bfloat(ushort(word >> 24))) * sc2 + bi2;
                }
            } else if (params.mode == 3u) {
                const uint grp = k0 >> 6;
                const bfloat2 sc2 = bfloat2(((const device bfloat*)scales)[size_t(gn) * (K >> 6) + grp]);
                const bfloat2 bi2 = bfloat2(((const device bfloat*)biases)[size_t(gn) * (K >> 6) + grp]);
                const uint4 qw = *(const device uint4*)(((const device uint32_t*)w) + size_t(gn) * (K >> 3) + ((k0 + rk) >> 3));
                const uint32_t words[4] = { qw.x, qw.y, qw.z, qw.w };
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    b_dst2[j * 4u + 0u] = s_lut_pair[word & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 1u] = s_lut_pair[(word >> 8) & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 2u] = s_lut_pair[(word >> 16) & 0xFFu] * sc2 + bi2;
                    b_dst2[j * 4u + 3u] = s_lut_pair[word >> 24] * sc2 + bi2;
                }
            } else if (params.mode == 4u) {
                const uint grp0 = (k0 + rk) >> 4;
                const device uint8_t* sp_row = (const device uint8_t*)scales + size_t(gn) * (K >> 4) + grp0;
                const bfloat2 sc0 = bfloat2(bfloat(decode_fp8_e4m3(sp_row[0])));
                const bfloat2 sc1 = bfloat2(bfloat(decode_fp8_e4m3(sp_row[1])));
                const uint4 qw = *(const device uint4*)(((const device uint32_t*)w) + size_t(gn) * (K >> 3) + ((k0 + rk) >> 3));
                const uint32_t words[4] = { qw.x, qw.y, qw.z, qw.w };
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    const bfloat2 sc2 = (j < 2u) ? sc0 : sc1;
                    b_dst2[j * 4u + 0u] = s_lut_pair[word & 0xFFu] * sc2;
                    b_dst2[j * 4u + 1u] = s_lut_pair[(word >> 8) & 0xFFu] * sc2;
                    b_dst2[j * 4u + 2u] = s_lut_pair[(word >> 16) & 0xFFu] * sc2;
                    b_dst2[j * 4u + 3u] = s_lut_pair[word >> 24] * sc2;
                }
            } else if (params.mode == 0u) {
                const device uint4* wp = (const device uint4*)((const device bfloat*)w + size_t(gn) * size_t(K) + k0 + rk);
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = wp[j];
            } else if (params.mode == 1u) {
                const device float4* wp = (const device float4*)((const device float*)w + size_t(gn) * size_t(K) + k0 + rk);
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    ((threadgroup uint2*)b_dst2)[j] = as_type<uint2>(bfloat4(wp[j]));
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
        }
    };

    auto store_ct_tile = [&](thread auto& cT, uint row_base, uint col_base) {
        const auto c0 = cT.get_multidimensional_index(uint16_t(0));
        const uint fn = uint(c0[0]);
        const uint fm = uint(c0[1]);
        const uint r0 = row_base + fm;
        const uint r1 = row_base + fm + 8u;
        const uint cn0 = col_base + fn;
        const uint cn1 = col_base + fn + 16u;
        if (r0 < M) {
            if (cn0 + 3u < N) {
                *(device uint2*)(y + size_t(r0) * size_t(N) + cn0) = as_type<uint2>(bfloat4(bfloat(cT[0]), bfloat(cT[1]), bfloat(cT[2]), bfloat(cT[3])));
            } else {
                for (uint i = 0; i < 4u; ++i) if (cn0 + i < N) y[size_t(r0) * size_t(N) + cn0 + i] = bfloat(cT[i]);
            }
            if (cn1 + 3u < N) {
                *(device uint2*)(y + size_t(r0) * size_t(N) + cn1) = as_type<uint2>(bfloat4(bfloat(cT[8]), bfloat(cT[9]), bfloat(cT[10]), bfloat(cT[11])));
            } else {
                for (uint i = 0; i < 4u; ++i) if (cn1 + i < N) y[size_t(r0) * size_t(N) + cn1 + i] = bfloat(cT[8u + i]);
            }
        }
        if (r1 < M) {
            if (cn0 + 3u < N) {
                *(device uint2*)(y + size_t(r1) * size_t(N) + cn0) = as_type<uint2>(bfloat4(bfloat(cT[4]), bfloat(cT[5]), bfloat(cT[6]), bfloat(cT[7])));
            } else {
                for (uint i = 0; i < 4u; ++i) if (cn0 + i < N) y[size_t(r1) * size_t(N) + cn0 + i] = bfloat(cT[4u + i]);
            }
            if (cn1 + 3u < N) {
                *(device uint2*)(y + size_t(r1) * size_t(N) + cn1) = as_type<uint2>(bfloat4(bfloat(cT[12]), bfloat(cT[13]), bfloat(cT[14]), bfloat(cT[15])));
            } else {
                for (uint i = 0; i < 4u; ++i) if (cn1 + i < N) y[size_t(r1) * size_t(N) + cn1 + i] = bfloat(cT[12u + i]);
            }
        }
    };

    for (uint mt = tg_pos.y; mt < m_tiles; mt += tgs_per_grid.y) {
        const uint m0 = mt * BM;
        for (uint nt_idx = tg_pos.x; nt_idx < n_tiles; nt_idx += tgs_per_grid.x) {
            const uint n0 = nt_idx * BN;
            const uint gn = n0 + rn;

            if (params.mode == 2u) {
                // Exact Factored Q8 NAX (zero BF16 weight rounding loss! 0..255 is exact in bf16):
                // sum_k x[m,k] * (code[n,k]*sc + bi) = sc * (x @ code^T) + bi * sum_k x[m,k]
                const device uint32_t* wp = (const device uint32_t*)w;
                const device bfloat* sp = (const device bfloat*)scales;
                const device bfloat* bp = (const device bfloat*)biases;
                const uint w_st = K >> 2;
                const uint sb_st = K >> 6;

                uint4 pf_qw0 = uint4(0u), pf_qw1 = uint4(0u);
                float pf_sc = 0.0f, pf_bi = 0.0f, pf_xsum = 0.0f;
                auto fetch_q8 = [&](uint k_step) {
                    if (gn < N) {
                        const uint grp = k_step >> 6;
                        pf_sc = float(sp[size_t(gn) * sb_st + grp]);
                        pf_bi = float(bp[size_t(gn) * sb_st + grp]);
                        const device uint4* qwp = (const device uint4*)(wp + size_t(gn) * w_st + ((k_step + rk) >> 2));
                        pf_qw0 = qwp[0];
                        pf_qw1 = qwp[1];
                    } else {
                        pf_sc = 0.0f;
                        pf_bi = 0.0f;
                    }
                    pf_xsum = rn < BM && m0 + rn < M ? sums[(m0 + rn) * sb_st + (k_step >> 6)] : 0.0f;
                };
                auto store_q8 = [&](uint buf_idx) {
                    threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Ws[buf_idx] + rn * BK + rk);
                    if (gn < N) {
                        const uint32_t words[8] = { pf_qw0.x, pf_qw0.y, pf_qw0.z, pf_qw0.w, pf_qw1.x, pf_qw1.y, pf_qw1.z, pf_qw1.w };
                        #pragma unroll
                        for (uint j = 0; j < 8u; ++j) {
                            const uint32_t word = words[j];
                            b_dst2[j * 2u + 0u] = bfloat2(bfloat(ushort(word & 0xFFu)), bfloat(ushort((word >> 8) & 0xFFu)));
                            b_dst2[j * 2u + 1u] = bfloat2(bfloat(ushort((word >> 16) & 0xFFu)), bfloat(ushort(word >> 24)));
                        }
                    } else {
                        #pragma unroll
                        for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
                    }
                    if ((tid & 1u) == 0u) {
                        s_sc[buf_idx][rn] = pf_sc;
                        s_bi[buf_idx][rn] = pf_bi;
                        s_xsum[buf_idx][rn] = pf_xsum;
                    }
                };

                fetch_q8(0u);
                store_q8(0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto bs0_ref = tB0.slice<64, 32>(0, int(sg_n * 32u));
                auto as_ref = tA.slice<64, 16>(0, 0);
                auto cT0 = op64_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
                auto cT1 = op64_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
                auto cTmp = op64_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; cT1[i] = 0.0f; }

                const auto c0_idx = cT0.get_multidimensional_index(uint16_t(0));
                const uint c_fn = uint(c0_idx[0]);
                const uint c_fm = uint(c0_idx[1]);
                const uint sc_off0 = sg_n * 32u + c_fn;
                const uint sc_off1 = sc_off0 + 16u;
                const uint xs_loc0a = (use_bm64 ? sg_m * 32u : sg_m * 16u) + c_fm;
                const uint xs_loc0b = xs_loc0a + 8u;
                const uint xs_loc1a = xs_loc0a + 16u;
                const uint xs_loc1b = xs_loc1a + 8u;

                auto acc_q8_tile = [&](thread auto& cDst, uint buf_idx, uint loc_a, uint loc_b) {
                    const float4 sc0 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_off0);
                    const float4 bi0 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_off0);
                    const float4 sc1 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_off1);
                    const float4 bi1 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_off1);
                    const float xsa = s_xsum[buf_idx][loc_a];
                    const float xsb = s_xsum[buf_idx][loc_b];
                    cDst[0]  = fma(cTmp[0],  sc0.x, fma(xsa, bi0.x, cDst[0]));
                    cDst[1]  = fma(cTmp[1],  sc0.y, fma(xsa, bi0.y, cDst[1]));
                    cDst[2]  = fma(cTmp[2],  sc0.z, fma(xsa, bi0.z, cDst[2]));
                    cDst[3]  = fma(cTmp[3],  sc0.w, fma(xsa, bi0.w, cDst[3]));
                    cDst[4]  = fma(cTmp[4],  sc0.x, fma(xsb, bi0.x, cDst[4]));
                    cDst[5]  = fma(cTmp[5],  sc0.y, fma(xsb, bi0.y, cDst[5]));
                    cDst[6]  = fma(cTmp[6],  sc0.z, fma(xsb, bi0.z, cDst[6]));
                    cDst[7]  = fma(cTmp[7],  sc0.w, fma(xsb, bi0.w, cDst[7]));
                    cDst[8]  = fma(cTmp[8],  sc1.x, fma(xsa, bi1.x, cDst[8]));
                    cDst[9]  = fma(cTmp[9],  sc1.y, fma(xsa, bi1.y, cDst[9]));
                    cDst[10] = fma(cTmp[10], sc1.z, fma(xsa, bi1.z, cDst[10]));
                    cDst[11] = fma(cTmp[11], sc1.w, fma(xsa, bi1.w, cDst[11]));
                    cDst[12] = fma(cTmp[12], sc1.x, fma(xsb, bi1.x, cDst[12]));
                    cDst[13] = fma(cTmp[13], sc1.y, fma(xsb, bi1.y, cDst[13]));
                    cDst[14] = fma(cTmp[14], sc1.z, fma(xsb, bi1.z, cDst[14]));
                    cDst[15] = fma(cTmp[15], sc1.w, fma(xsb, bi1.w, cDst[15]));
                };

                const uint r_base0 = use_bm64 ? (m0 + sg_m * 32u) : (m0 + sg_m * 16u);
                const uint r_base1 = r_base0 + 16u;
                const bool full0 = (r_base0 + 16u <= M);
                const bool act0 = (r_base0 < M);
                const bool full1 = use_bm64 && (r_base1 + 16u <= M);
                const bool act1 = use_bm64 && (r_base1 < M);

                for (uint k0 = 0u; k0 < K; k0 += BK) {
                    const uint cur = (k0 >> 6) & 1u;
                    if (k0 + BK < K) fetch_q8(k0 + BK);

                    auto bs = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_n * 32u)) : tB1.slice<64, 32>(0, int(sg_n * 32u));
                    if (full0) {
                        auto as0 = tA.slice<64, 16>(int(k0), int(r_base0));
                        op64_mul.run(as0, bs, cTmp);
                        acc_q8_tile(cT0, cur, xs_loc0a, xs_loc0b);
                    } else if (act0) {
                        auto as0 = tA.slice(int(k0), int(r_base0));
                        op64_mul.run(as0, bs, cTmp);
                        acc_q8_tile(cT0, cur, xs_loc0a, xs_loc0b);
                    }
                    if (full1) {
                        auto as1 = tA.slice<64, 16>(int(k0), int(r_base1));
                        op64_mul.run(as1, bs, cTmp);
                        acc_q8_tile(cT1, cur, xs_loc1a, xs_loc1b);
                    } else if (act1) {
                        auto as1 = tA.slice(int(k0), int(r_base1));
                        op64_mul.run(as1, bs, cTmp);
                        acc_q8_tile(cT1, cur, xs_loc1a, xs_loc1b);
                    }

                    if (k0 + BK < K) {
                        store_q8(cur ^ 1u);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                if (act0) store_ct_tile(cT0, r_base0, n0 + sg_n * 32u);
                if (act1) store_ct_tile(cT1, r_base1, n0 + sg_n * 32u);
            } else {
                dequant_w32(0u, n0, 0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                auto bs0_ref = tB0.slice<64, 32>(0, int(sg_n * 32u));
                auto as_ref = tA.slice<64, 16>(0, 0);
                auto cT0 = op64.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
                auto cT1 = op64.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
                #pragma clang loop unroll(full)
                for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; cT1[i] = 0.0f; }

                const uint r_base0 = use_bm64 ? (m0 + sg_m * 32u) : (m0 + sg_m * 16u);
                const uint r_base1 = r_base0 + 16u;
                const bool full0 = (r_base0 + 16u <= M);
                const bool act0 = (r_base0 < M);
                const bool full1 = use_bm64 && (r_base1 + 16u <= M);
                const bool act1 = use_bm64 && (r_base1 < M);

                for (uint k0 = 0u; k0 < K; k0 += BK) {
                    const uint cur = (k0 >> 6) & 1u;
                    auto bs = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_n * 32u)) : tB1.slice<64, 32>(0, int(sg_n * 32u));
                    if (full0) {
                        auto as0 = tA.slice<64, 16>(int(k0), int(r_base0));
                        op64.run(as0, bs, cT0);
                    } else if (act0) {
                        auto as0 = tA.slice(int(k0), int(r_base0));
                        op64.run(as0, bs, cT0);
                    }
                    if (full1) {
                        auto as1 = tA.slice<64, 16>(int(k0), int(r_base1));
                        op64.run(as1, bs, cT1);
                    } else if (act1) {
                        auto as1 = tA.slice(int(k0), int(r_base1));
                        op64.run(as1, bs, cT1);
                    }
                    if (k0 + BK < K) {
                        dequant_w32(cur ^ 1u, n0, k0 + BK);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }

                if (act0) store_ct_tile(cT0, r_base0, n0 + sg_n * 32u);
                if (act1) store_ct_tile(cT1, r_base1, n0 + sg_n * 32u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 6B. ink_qmm_qkv_nax — Single-Launch Metal 4 NAX Prefill QKV GEMM (`rows > 8`)
//     - variant == 1 (looped sliding, Grid(135, ceil(M/BM), 1)):
//       in_proj [8600, 2304] -> in_proj_buf [M, 6552], k_proj_buf [M, 1024], v_proj_buf [M, 1024]
//       Eliminates 4x dispatchQmm + concat_2d_bf16 completely!
//     - variant == 0 (full attention, Grid(137, ceil(M/BM), 1)):
//       q_proj [6552], k_proj [1056], v_proj [1056] in 1 launch!
// ============================================================================

typedef struct {
    u32_t rows;
    u32_t variant;
    u32_t _pad0;
    u32_t _pad1;
} InkFusedQkvNaxParams;

kernel void ink_qmm_qkv_nax(
    const device bfloat* xq               [[buffer(0)]],
    const device bfloat* xk               [[buffer(1)]],
    const device bfloat* xv               [[buffer(2)]],
    const device uint32_t* w_q            [[buffer(3)]],
    const device bfloat* s_q              [[buffer(4)]],
    const device bfloat* b_q              [[buffer(5)]],
    const device uint32_t* w_k            [[buffer(6)]],
    const device bfloat* s_k              [[buffer(7)]],
    const device bfloat* b_k              [[buffer(8)]],
    const device uint32_t* w_v            [[buffer(9)]],
    const device bfloat* s_v              [[buffer(10)]],
    const device bfloat* b_v              [[buffer(11)]],
    device bfloat* q_out                  [[buffer(12)]],
    device bfloat* k_out                  [[buffer(13)]],
    device bfloat* v_out                  [[buffer(14)]],
    constant InkFusedQkvNaxParams& params [[buffer(15)]],
    const device float* sums              [[buffer(16)]],
    uint3 tg_pos                          [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                    [[threadgroups_per_grid]],
    uint3 tid_vec                         [[thread_position_in_threadgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]]
) {
    const uint M = params.rows;
    if (M == 0u) return;

    const uint tx = tg_pos.x;
    const device bfloat* x_src = xq;
    const device uint32_t* wp = w_q;
    const device bfloat* sp = s_q;
    const device bfloat* bp = b_q;
    device bfloat* y_dst = q_out;
    uint stream = 0u;
    uint w_row0 = 0u;
    uint w_lim = 0u;
    uint out_col0 = 0u;
    uint out_stride = 6552u;

    if (params.variant == 1u) {
        if (tx < 48u) {
            x_src = xq; w_row0 = tx * 64u; w_lim = 3072u; y_dst = q_out; out_col0 = tx * 64u; out_stride = 6552u;
        } else if (tx < 64u) {
            x_src = xk; stream = 1u; w_row0 = tx * 64u; w_lim = 4096u; y_dst = k_out; out_col0 = (tx - 48u) * 64u; out_stride = 1024u;
        } else if (tx < 80u) {
            x_src = xv; stream = 2u; w_row0 = tx * 64u; w_lim = 5120u; y_dst = v_out; out_col0 = (tx - 64u) * 64u; out_stride = 1024u;
        } else if (tx < 135u) {
            x_src = xq; w_row0 = tx * 64u; w_lim = 8600u; y_dst = q_out; out_col0 = 3072u + (tx - 80u) * 64u; out_stride = 6552u;
        } else {
            return;
        }
    } else {
        if (tx < 103u) {
            x_src = xq; wp = w_q; sp = s_q; bp = b_q; w_row0 = tx * 64u; w_lim = 6552u; y_dst = q_out; out_col0 = tx * 64u; out_stride = 6552u;
        } else if (tx < 120u) {
            x_src = xk; stream = 1u; wp = w_k; sp = s_k; bp = b_k; w_row0 = (tx - 103u) * 64u; w_lim = 1056u; y_dst = k_out; out_col0 = (tx - 103u) * 64u; out_stride = 1056u;
        } else if (tx < 137u) {
            x_src = xv; stream = 2u; wp = w_v; sp = s_v; bp = b_v; w_row0 = (tx - 120u) * 64u; w_lim = 1056u; y_dst = v_out; out_col0 = (tx - 120u) * 64u; out_stride = 1056u;
        } else {
            return;
        }
    }

    constexpr uint K = 2304u;
    constexpr uint BN = 64u;
    constexpr uint BK = 64u;
    constexpr uint w_st = K >> 2;  // 576
    constexpr uint sb_st = K >> 6; // 36
    sums += stream * M * sb_st;

    const bool use_bm64 = (M >= 64u) && (tgs_per_grid.y == ((M + 63u) >> 6));
    const uint BM = use_bm64 ? 64u : 32u;
    const uint m0 = tg_pos.y * BM;
    if (m0 >= M) return;

    const uint tid = tid_vec.x;
    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = (sg & 1u);
    const uint rn = tid >> 1;
    const uint rk = (tid & 1u) << 5;
    const uint w_row = w_row0 + rn;
    const uint valid_n = w_lim - w_row0;

    threadgroup bfloat Ws[2][BN * BK];
    threadgroup float s_sc[2][BN];
    threadgroup float s_bi[2][BN];
    threadgroup float s_xsum[2][64];

    using dtensor_bf = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using ttensor_bf = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    dtensor_bf tA(const_cast<device bfloat*>(x_src), dextents<int, 2>(int(K), int(M)), metal::array<int, 2>{1, int(K)});
    ttensor_bf tB0(Ws[0], dextents<int, 2>(int(BK), int(BN)), metal::array<int, 2>{1, int(BK)});
    ttensor_bf tB1(Ws[1], dextents<int, 2>(int(BK), int(BN)), metal::array<int, 2>{1, int(BK)});

    constexpr auto desc64_mul = matmul2d_descriptor(
        16, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc64_mul, execution_simdgroup> op64_mul;

    uint4 pf_qw0 = uint4(0u), pf_qw1 = uint4(0u);
    float pf_sc = 0.0f, pf_bi = 0.0f, pf_xsum = 0.0f;
    auto fetch_q8 = [&](uint k_step) {
        if (w_row < w_lim) {
            const uint grp = k_step >> 6;
            pf_sc = float(sp[size_t(w_row) * sb_st + grp]);
            pf_bi = float(bp[size_t(w_row) * sb_st + grp]);
            const device uint4* qwp = (const device uint4*)(wp + size_t(w_row) * w_st + ((k_step + rk) >> 2));
            pf_qw0 = qwp[0];
            pf_qw1 = qwp[1];
        } else {
            pf_sc = 0.0f;
            pf_bi = 0.0f;
        }
        pf_xsum = rn < BM && m0 + rn < M ? sums[(m0 + rn) * sb_st + (k_step >> 6)] : 0.0f;
    };
    auto store_q8 = [&](uint buf_idx) {
        threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Ws[buf_idx] + rn * BK + rk);
        if (w_row < w_lim) {
            const uint32_t words[8] = { pf_qw0.x, pf_qw0.y, pf_qw0.z, pf_qw0.w, pf_qw1.x, pf_qw1.y, pf_qw1.z, pf_qw1.w };
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const uint32_t word = words[j];
                b_dst2[j * 2u + 0u] = bfloat2(bfloat(ushort(word & 0xFFu)), bfloat(ushort((word >> 8) & 0xFFu)));
                b_dst2[j * 2u + 1u] = bfloat2(bfloat(ushort((word >> 16) & 0xFFu)), bfloat(ushort(word >> 24)));
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
        }
        if ((tid & 1u) == 0u) {
            s_sc[buf_idx][rn] = pf_sc;
            s_bi[buf_idx][rn] = pf_bi;
            s_xsum[buf_idx][rn] = pf_xsum;
        }
    };

    fetch_q8(0u);
    store_q8(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto bs0_ref = tB0.slice<64, 32>(0, int(sg_n * 32u));
    auto as_ref = tA.slice<64, 16>(0, 0);
    auto cT0 = op64_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
    auto cT1 = op64_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
    auto cTmp = op64_mul.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs0_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; cT1[i] = 0.0f; }

    const auto c0_idx = cT0.get_multidimensional_index(uint16_t(0));
    const uint c_fn = uint(c0_idx[0]);
    const uint c_fm = uint(c0_idx[1]);
    const uint sc_off0 = sg_n * 32u + c_fn;
    const uint sc_off1 = sc_off0 + 16u;
    const uint xs_loc0a = (use_bm64 ? sg_m * 32u : sg_m * 16u) + c_fm;
    const uint xs_loc0b = xs_loc0a + 8u;
    const uint xs_loc1a = xs_loc0a + 16u;
    const uint xs_loc1b = xs_loc1a + 8u;

    auto acc_q8_tile = [&](thread auto& cDst, uint buf_idx, uint loc_a, uint loc_b) {
        const float4 sc0 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_off0);
        const float4 bi0 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_off0);
        const float4 sc1 = *(const threadgroup float4*)(s_sc[buf_idx] + sc_off1);
        const float4 bi1 = *(const threadgroup float4*)(s_bi[buf_idx] + sc_off1);
        const float xsa = s_xsum[buf_idx][loc_a];
        const float xsb = s_xsum[buf_idx][loc_b];
        cDst[0]  = fma(cTmp[0],  sc0.x, fma(xsa, bi0.x, cDst[0]));
        cDst[1]  = fma(cTmp[1],  sc0.y, fma(xsa, bi0.y, cDst[1]));
        cDst[2]  = fma(cTmp[2],  sc0.z, fma(xsa, bi0.z, cDst[2]));
        cDst[3]  = fma(cTmp[3],  sc0.w, fma(xsa, bi0.w, cDst[3]));
        cDst[4]  = fma(cTmp[4],  sc0.x, fma(xsb, bi0.x, cDst[4]));
        cDst[5]  = fma(cTmp[5],  sc0.y, fma(xsb, bi0.y, cDst[5]));
        cDst[6]  = fma(cTmp[6],  sc0.z, fma(xsb, bi0.z, cDst[6]));
        cDst[7]  = fma(cTmp[7],  sc0.w, fma(xsb, bi0.w, cDst[7]));
        cDst[8]  = fma(cTmp[8],  sc1.x, fma(xsa, bi1.x, cDst[8]));
        cDst[9]  = fma(cTmp[9],  sc1.y, fma(xsa, bi1.y, cDst[9]));
        cDst[10] = fma(cTmp[10], sc1.z, fma(xsa, bi1.z, cDst[10]));
        cDst[11] = fma(cTmp[11], sc1.w, fma(xsa, bi1.w, cDst[11]));
        cDst[12] = fma(cTmp[12], sc1.x, fma(xsb, bi1.x, cDst[12]));
        cDst[13] = fma(cTmp[13], sc1.y, fma(xsb, bi1.y, cDst[13]));
        cDst[14] = fma(cTmp[14], sc1.z, fma(xsb, bi1.z, cDst[14]));
        cDst[15] = fma(cTmp[15], sc1.w, fma(xsb, bi1.w, cDst[15]));
    };

    const uint r_base0 = use_bm64 ? (m0 + sg_m * 32u) : (m0 + sg_m * 16u);
    const uint r_base1 = r_base0 + 16u;
    const bool full0 = (r_base0 + 16u <= M);
    const bool act0 = (r_base0 < M);
    const bool full1 = use_bm64 && (r_base1 + 16u <= M);
    const bool act1 = use_bm64 && (r_base1 < M);

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const uint cur = (k0 >> 6) & 1u;
        if (k0 + BK < K) fetch_q8(k0 + BK);

        auto bs = (cur == 0u) ? tB0.slice<64, 32>(0, int(sg_n * 32u)) : tB1.slice<64, 32>(0, int(sg_n * 32u));
        if (full0) {
            auto as0 = tA.slice<64, 16>(int(k0), int(r_base0));
            op64_mul.run(as0, bs, cTmp);
            acc_q8_tile(cT0, cur, xs_loc0a, xs_loc0b);
        } else if (act0) {
            auto as0 = tA.slice(int(k0), int(r_base0));
            op64_mul.run(as0, bs, cTmp);
            acc_q8_tile(cT0, cur, xs_loc0a, xs_loc0b);
        }
        if (full1) {
            auto as1 = tA.slice<64, 16>(int(k0), int(r_base1));
            op64_mul.run(as1, bs, cTmp);
            acc_q8_tile(cT1, cur, xs_loc1a, xs_loc1b);
        } else if (act1) {
            auto as1 = tA.slice(int(k0), int(r_base1));
            op64_mul.run(as1, bs, cTmp);
            acc_q8_tile(cT1, cur, xs_loc1a, xs_loc1b);
        }

        if (k0 + BK < K) {
            store_q8(cur ^ 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    auto store_qkv_tile = [&](thread auto& cT, uint row_base) {
        const auto c0 = cT.get_multidimensional_index(uint16_t(0));
        const uint fn = uint(c0[0]);
        const uint fm = uint(c0[1]);
        const uint ln0 = sg_n * 32u + fn;
        const uint ln1 = ln0 + 16u;
        const uint r0 = row_base + fm;
        const uint r1 = row_base + fm + 8u;
        if (r0 < M) {
            if (ln0 + 3u < valid_n) {
                *(device uint2*)(y_dst + size_t(r0) * size_t(out_stride) + out_col0 + ln0) =
                    as_type<uint2>(bfloat4(bfloat(cT[0]), bfloat(cT[1]), bfloat(cT[2]), bfloat(cT[3])));
            }
            if (ln1 + 3u < valid_n) {
                *(device uint2*)(y_dst + size_t(r0) * size_t(out_stride) + out_col0 + ln1) =
                    as_type<uint2>(bfloat4(bfloat(cT[8]), bfloat(cT[9]), bfloat(cT[10]), bfloat(cT[11])));
            }
        }
        if (r1 < M) {
            if (ln0 + 3u < valid_n) {
                *(device uint2*)(y_dst + size_t(r1) * size_t(out_stride) + out_col0 + ln0) =
                    as_type<uint2>(bfloat4(bfloat(cT[4]), bfloat(cT[5]), bfloat(cT[6]), bfloat(cT[7])));
            }
            if (ln1 + 3u < valid_n) {
                *(device uint2*)(y_dst + size_t(r1) * size_t(out_stride) + out_col0 + ln1) =
                    as_type<uint2>(bfloat4(bfloat(cT[12]), bfloat(cT[13]), bfloat(cT[14]), bfloat(cT[15])));
            }
        }
    };

    if (act0) store_qkv_tile(cT0, r_base0);
    if (act1) store_qkv_tile(cT1, r_base1);
}

// ============================================================================
// 7. Causal 4-Tap Convolutions: ink_window_pack, ink_short_conv,
//    ink_short_conv_f32, ink_dynamic_conv, ink_conv_rollback
// ============================================================================

kernel void ink_window_pack(
    const device void* x_in            [[buffer(0)]],
    const device float* conv_state_in  [[buffer(1)]],
    device float* window_out           [[buffer(2)]],
    constant InkConvParams& params     [[buffer(3)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]]
) {
    const uint c = gid.x;
    const uint C = params.channels;
    const uint L = params.rows;
    if (c >= C) return;

    const bool x_is_f32 = (params._pad1 != 0u);
    const uint stride = params.in_stride > 0u ? params.in_stride : C;

    if (tgs_per_grid.y <= 1u) {
        for (uint y = 0; y < L + 3u; ++y) {
            float val;
            if (y < 3u) {
                val = conv_state_in[size_t(y) * size_t(C) + c];
            } else {
                const size_t idx = size_t(y - 3u) * size_t(stride) + size_t(params.in_offset) + c;
                val = x_is_f32
                    ? float(bfloat(((const device float*)x_in)[idx]))
                    : float(((const device bfloat*)x_in)[idx]);
            }
            window_out[size_t(y) * size_t(C) + c] = val;
        }
    } else {
        const uint y = gid.y;
        if (y >= L + 3u) return;
        float val;
        if (y < 3u) {
            val = conv_state_in[size_t(y) * size_t(C) + c];
        } else {
            const size_t idx = size_t(y - 3u) * size_t(stride) + size_t(params.in_offset) + c;
            val = x_is_f32
                ? float(bfloat(((const device float*)x_in)[idx]))
                : float(((const device bfloat*)x_in)[idx]);
        }
        window_out[size_t(y) * size_t(C) + c] = val;
    }
}

inline void short_conv_impl(
    const device void* x_in,
    const bool x_is_f32,
    const device bfloat* conv_w,
    device float* conv_state_inout,
    const device void* residual_in,
    const bool res_is_f32,
    device void* out,
    device float* verify_window,
    constant InkConvParams& params,
    uint3 gid,
    uint3 tgs_per_grid
) {
    #pragma clang fp contract(off)
    const uint c = gid.x;
    const uint C = params.channels;
    const uint L = params.rows;
    if (c >= C || L == 0u) return;

    const uint stride = params.in_stride > 0u ? params.in_stride : C;
    const float tap0 = float(conv_w[c * 4u + 0u]);
    const float tap1 = float(conv_w[c * 4u + 1u]);
    const float tap2 = float(conv_w[c * 4u + 2u]);
    const float tap3 = float(conv_w[c * 4u + 3u]);

    // 1D per-channel register-pipeline mode (default for L <= 16, or any L if tgs_per_grid.y == 1):
    // 100% race-free in-place state update!
    if (tgs_per_grid.y == 1u) {
        float w0 = conv_state_inout[0ul * C + c];
        float w1 = conv_state_inout[1ul * C + c];
        float w2 = conv_state_inout[2ul * C + c];

        if (params.save_window != 0u && verify_window != nullptr) {
            verify_window[0ul * C + c] = w0;
            verify_window[1ul * C + c] = w1;
            verify_window[2ul * C + c] = w2;
        }

        for (uint t = 0u; t < L; ++t) {
            const size_t x_idx = size_t(t) * size_t(stride) + size_t(params.in_offset) + c;
            const float own = x_is_f32
                ? float(bfloat(((const device float*)x_in)[x_idx]))
                : float(((const device bfloat*)x_in)[x_idx]);

            if (params.save_window != 0u && verify_window != nullptr) {
                verify_window[size_t(t + 3u) * size_t(C) + c] = own;
            }

            float acc = tap0 * w0;
            acc = acc + (tap1 * w1);
            acc = acc + (tap2 * w2);
            acc = acc + (tap3 * own);

            const float conv = float(bfloat(acc));
            const float res = conv + own;
            const float o = res * params.scale;
            float v = float(bfloat(o));

            if (params.has_residual != 0u) {
                const size_t r_idx = size_t(t) * size_t(C) + c;
                const float rv = res_is_f32
                    ? ((const device float*)residual_in)[r_idx]
                    : float(((const device bfloat*)residual_in)[r_idx]);
                v = rv + v;
            }

            const size_t out_idx = size_t(t) * size_t(C) + c;
            if (params.out_is_f32 != 0u) {
                ((device float*)out)[out_idx] = v;
            } else {
                ((device bfloat*)out)[out_idx] = bfloat(v);
            }

            w0 = w1;
            w1 = w2;
            w2 = own;
        }

        conv_state_inout[0ul * C + c] = w0;
        conv_state_inout[1ul * C + c] = w1;
        conv_state_inout[2ul * C + c] = w2;
    } else {
        // 2D prefill mode (after ink_window_pack populated verify_window [L+3, C]):
        const uint t = gid.y;
        if (t >= L) return;

        const float w0 = verify_window[size_t(t + 0u) * size_t(C) + c];
        const float w1 = verify_window[size_t(t + 1u) * size_t(C) + c];
        const float w2 = verify_window[size_t(t + 2u) * size_t(C) + c];
        const float own = verify_window[size_t(t + 3u) * size_t(C) + c];

        float acc = tap0 * w0;
        acc = acc + (tap1 * w1);
        acc = acc + (tap2 * w2);
        acc = acc + (tap3 * own);

        const float conv = float(bfloat(acc));
        const float res = conv + own;
        const float o = res * params.scale;
        float v = float(bfloat(o));

        if (params.has_residual != 0u) {
            const size_t r_idx = size_t(t) * size_t(C) + c;
            const float rv = res_is_f32
                ? ((const device float*)residual_in)[r_idx]
                : float(((const device bfloat*)residual_in)[r_idx]);
            v = rv + v;
        }

        const size_t out_idx = size_t(t) * size_t(C) + c;
        if (params.out_is_f32 != 0u) {
            ((device float*)out)[out_idx] = v;
        } else {
            ((device bfloat*)out)[out_idx] = bfloat(v);
        }

        if (t == L - 1u) {
            conv_state_inout[0ul * C + c] = verify_window[size_t(L + 0u) * size_t(C) + c];
            conv_state_inout[1ul * C + c] = verify_window[size_t(L + 1u) * size_t(C) + c];
            conv_state_inout[2ul * C + c] = verify_window[size_t(L + 2u) * size_t(C) + c];
        }
    }
}

kernel void ink_short_conv(
    const device bfloat* x_in          [[buffer(0)]],
    const device bfloat* conv_w        [[buffer(1)]],
    device float* conv_state_inout     [[buffer(2)]],
    const device void* residual_in     [[buffer(3)]],
    device void* out                   [[buffer(4)]],
    device float* verify_window_out    [[buffer(5)]],
    constant InkConvParams& params     [[buffer(6)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]]
) {
    short_conv_impl(
        x_in, false, conv_w, conv_state_inout,
        residual_in, (params._pad0 != 0u),
        out, verify_window_out, params, gid, tgs_per_grid
    );
}

kernel void ink_short_conv_f32(
    const device float* x_in           [[buffer(0)]],
    const device bfloat* conv_w        [[buffer(1)]],
    device float* conv_state_inout     [[buffer(2)]],
    const device float* residual_in    [[buffer(3)]],
    device void* out                   [[buffer(4)]],
    device float* verify_window_out    [[buffer(5)]],
    constant InkConvParams& params     [[buffer(6)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]]
) {
    short_conv_impl(
        x_in, true, conv_w, conv_state_inout,
        residual_in, true,
        out, verify_window_out, params, gid, tgs_per_grid
    );
}

kernel void ink_dynamic_conv(
    const device bfloat* x_in          [[buffer(0)]],
    const device bfloat* static_w      [[buffer(1)]],
    device float* conv_state_inout     [[buffer(2)]],
    const device void* residual_unused [[buffer(3)]],
    device void* out                   [[buffer(4)]],
    device float* verify_window_out    [[buffer(5)]],
    constant InkConvParams& params     [[buffer(6)]],
    uint3 gid                          [[thread_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]]
) {
    #pragma clang fp contract(off)
    (void)residual_unused;
    const uint c = gid.x;
    const uint C = params.channels; // 1024
    const uint L = params.rows;
    if (c >= C || L == 0u) return;

    const uint H = params.n_heads > 0u ? params.n_heads : 8u;
    const uint head = c / (C / H);
    const uint stride = params.in_stride > 0u ? params.in_stride : (C + H * 4u);

    // static_w has shape [4, C]: lag 0 = newest (own), lag 3 = oldest (w0)
    const float sw0 = float(static_w[0ul * C + c]);
    const float sw1 = float(static_w[1ul * C + c]);
    const float sw2 = float(static_w[2ul * C + c]);
    const float sw3 = float(static_w[3ul * C + c]);

    if (tgs_per_grid.y == 1u) {
        float w0 = conv_state_inout[0ul * C + c];
        float w1 = conv_state_inout[1ul * C + c];
        float w2 = conv_state_inout[2ul * C + c];

        if (params.save_window != 0u && verify_window_out != nullptr) {
            verify_window_out[0ul * C + c] = w0;
            verify_window_out[1ul * C + c] = w1;
            verify_window_out[2ul * C + c] = w2;
        }

        for (uint t = 0u; t < L; ++t) {
            const device bfloat* row_ptr = x_in + size_t(t) * size_t(stride);
            const float own = float(row_ptr[params.in_offset + c]);
            if (params.save_window != 0u && verify_window_out != nullptr) {
                verify_window_out[size_t(t + 3u) * size_t(C) + c] = own;
            }

            const device bfloat* drow = row_ptr + params.dyn_offset + head * 4u;
            const float t_lag0 = sw0 + float(drow[0]);
            const float t_lag1 = sw1 + float(drow[1]);
            const float t_lag2 = sw2 + float(drow[2]);
            const float t_lag3 = sw3 + float(drow[3]);

            // Sum over lags newest first, no intermediate bf16 rounding before + own!
            float acc = own * t_lag0;
            acc = acc + (w2 * t_lag1);
            acc = acc + (w1 * t_lag2);
            acc = acc + (w0 * t_lag3);

            const float res = acc + own;
            const float o = res * params.scale;
            const bfloat v_bf = bfloat(o);

            const size_t out_idx = size_t(t) * size_t(C) + c;
            if (params.out_is_f32 != 0u) {
                ((device float*)out)[out_idx] = float(v_bf);
            } else {
                ((device bfloat*)out)[out_idx] = v_bf;
            }

            w0 = w1;
            w1 = w2;
            w2 = own;
        }

        conv_state_inout[0ul * C + c] = w0;
        conv_state_inout[1ul * C + c] = w1;
        conv_state_inout[2ul * C + c] = w2;
    } else {
        const uint t = gid.y;
        if (t >= L) return;

        const float w0 = verify_window_out[size_t(t + 0u) * size_t(C) + c];
        const float w1 = verify_window_out[size_t(t + 1u) * size_t(C) + c];
        const float w2 = verify_window_out[size_t(t + 2u) * size_t(C) + c];
        const float own = verify_window_out[size_t(t + 3u) * size_t(C) + c];

        const device bfloat* drow = x_in + size_t(t) * size_t(stride) + params.dyn_offset + head * 4u;
        float acc = own * (sw0 + float(drow[0]));
        acc = acc + (w2 * (sw1 + float(drow[1])));
        acc = acc + (w1 * (sw2 + float(drow[2])));
        acc = acc + (w0 * (sw3 + float(drow[3])));

        const float o = (acc + own) * params.scale;
        const bfloat v_bf = bfloat(o);

        const size_t out_idx = size_t(t) * size_t(C) + c;
        if (params.out_is_f32 != 0u) {
            ((device float*)out)[out_idx] = float(v_bf);
        } else {
            ((device bfloat*)out)[out_idx] = v_bf;
        }

        if (t == L - 1u) {
            conv_state_inout[0ul * C + c] = verify_window_out[size_t(L + 0u) * size_t(C) + c];
            conv_state_inout[1ul * C + c] = verify_window_out[size_t(L + 1u) * size_t(C) + c];
            conv_state_inout[2ul * C + c] = verify_window_out[size_t(L + 2u) * size_t(C) + c];
        }
    }
}

typedef struct {
    u32_t keep_offset; // accepted + 1
    u32_t channels;    // 1024 or 2304
} InkConvRollbackParams;

kernel void ink_conv_rollback(
    const device float* verify_window      [[buffer(0)]],
    device float* conv_state_out           [[buffer(1)]],
    constant InkConvRollbackParams& params [[buffer(2)]],
    uint c                                 [[thread_position_in_grid]]
) {
    if (c >= params.channels) return;
    const uint C = params.channels;
    const uint k = params.keep_offset;
    conv_state_out[0ul * C + c] = verify_window[size_t(k + 0u) * size_t(C) + c];
    conv_state_out[1ul * C + c] = verify_window[size_t(k + 1u) * size_t(C) + c];
    conv_state_out[2ul * C + c] = verify_window[size_t(k + 2u) * size_t(C) + c];
}

struct InkBatchedRollbackParams {
    uint keep_offset;
    uint window_rows;
    uint kv_channels;
    uint hidden_channels;
};

// Slots are packed in visit order: K, V, pre-MLP, post-MLP.
kernel void ink_conv_rollback_batched(
    device const uint* windows              [[buffer(0)]],
    device uint* states                     [[buffer(1)]],
    constant InkBatchedRollbackParams& p    [[buffer(2)]],
    uint3 gid                               [[thread_position_in_grid]]
) {
    const uint slot = gid.y;
    const uint channels = slot < 2 ? p.kv_channels : p.hidden_channels;
    if (gid.x >= channels) return;
    const uint prefix = gid.z * 2 * (p.kv_channels + p.hidden_channels)
                      + min(slot, 2u) * p.kv_channels + (slot == 3 ? p.hidden_channels : 0);
    const uint src = prefix * p.window_rows + p.keep_offset * channels + gid.x;
    const uint dst = prefix * 3 + gid.x;
    for (uint row = 0; row < 3; ++row)
        states[dst + row * channels] = windows[src + row * channels];
}

// 7B. Sliding-Strip 4-Tap Short Conv (rows > 16, 2-bank race-free, float4 vectorized)
//     Grid: (C/256, ceil(L/STRIP), 1), TG: (64, 1, 1) -> 4 channels/thread = 256 channels/TG!
kernel void ink_short_conv_strip(
    const device bfloat* x_in          [[buffer(0)]],
    const device bfloat* conv_w        [[buffer(1)]],
    const device float* conv_state_in  [[buffer(2)]],
    device float* conv_state_out       [[buffer(3)]],
    const device void* residual_in     [[buffer(4)]],
    device void* out                   [[buffer(5)]],
    constant InkConvParams& params     [[buffer(6)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    const uint C = params.channels;
    const uint L = params.rows;
    const uint c0 = (tg_pos.x * 64u + tid_vec.x) * 4u;
    if (c0 >= C || L == 0u) return;

    const uint STRIP = (L <= 512u) ? 32u : 64u;
    const uint r0 = tg_pos.y * STRIP;
    if (r0 >= L) return;
    const uint r_end = min(L, r0 + STRIP);
    const uint stride = params.in_stride > 0u ? params.in_stride : C;
    const bool res_is_f32 = (params._pad0 != 0u);

    const bfloat4 cw0 = as_type<bfloat4>(*(const device uint2*)(conv_w + (c0 + 0u) * 4u));
    const bfloat4 cw1 = as_type<bfloat4>(*(const device uint2*)(conv_w + (c0 + 1u) * 4u));
    const bfloat4 cw2 = as_type<bfloat4>(*(const device uint2*)(conv_w + (c0 + 2u) * 4u));
    const bfloat4 cw3 = as_type<bfloat4>(*(const device uint2*)(conv_w + (c0 + 3u) * 4u));
    const float4 tap0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
    const float4 tap1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
    const float4 tap2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
    const float4 tap3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

    auto load_x4 = [&](int r) -> float4 {
        if (r < 0) {
            return *(const device float4*)(conv_state_in + size_t(r + 3) * size_t(C) + c0);
        }
        return float4(as_type<bfloat4>(*(const device uint2*)(x_in + size_t(r) * size_t(stride) + size_t(params.in_offset) + c0)));
    };

    float4 w0 = load_x4(int(r0) - 3);
    float4 w1 = load_x4(int(r0) - 2);
    float4 w2 = load_x4(int(r0) - 1);

    for (uint r = r0; r < r_end; ++r) {
        const float4 own = float4(as_type<bfloat4>(*(const device uint2*)(x_in + size_t(r) * size_t(stride) + size_t(params.in_offset) + c0)));
        float4 acc = tap0 * w0;
        acc = acc + (tap1 * w1);
        acc = acc + (tap2 * w2);
        acc = acc + (tap3 * own);
        const float4 conv = float4(bfloat4(acc));
        float4 v = float4(bfloat4((conv + own) * params.scale));

        if (params.has_residual != 0u) {
            const size_t r_idx = size_t(r) * size_t(C) + c0;
            const float4 rv = res_is_f32
                ? *(const device float4*)((const device float*)residual_in + r_idx)
                : float4(as_type<bfloat4>(*(const device uint2*)((const device bfloat*)residual_in + r_idx)));
            v = rv + v;
        }

        const size_t out_idx = size_t(r) * size_t(C) + c0;
        if (params.out_is_f32 != 0u) {
            *(device float4*)((device float*)out + out_idx) = v;
        } else {
            *(device uint2*)((device bfloat*)out + out_idx) = as_type<uint2>(bfloat4(v));
        }

        w0 = w1;
        w1 = w2;
        w2 = own;
    }

    if (r_end == L) {
        *(device float4*)(conv_state_out + 0ul * size_t(C) + c0) = w0;
        *(device float4*)(conv_state_out + 1ul * size_t(C) + c0) = w1;
        *(device float4*)(conv_state_out + 2ul * size_t(C) + c0) = w2;
    }
}

// ============================================================================
// 8. ink_qkv_prep — Fused L2-Clip (Q, K, R), Unit-RMS (V), Log-Tau & KV Write
// ============================================================================

inline void write_kv_head_128(
    const float4 vals_f32, // 4 elems owned by lane (lane * 4 .. lane * 4 + 3)
    const uint lane,
    const uint slot,
    const uint hk,
    const bool is_v,
    const uint kv_mode,
    device void* cache_buf,
    device bfloat* kv_scales
) {
    const bfloat4 bf = bfloat4(vals_f32);
    if (kv_mode == 0u) {
        device bfloat* dst = (device bfloat*)cache_buf + (size_t(slot) * 8ul + hk) * 128ul + lane * 4u;
        *(device uint2*)dst = as_type<uint2>(bf);
    } else if (kv_mode == 1u) {
        // Symmetric Q8 per-head: kv_scales layout [kv_cap, 16] bf16 (0..7 K, 8..15 V)
        const float4 rf = float4(bf);
        float amax = max(max(metal::abs(rf.x), metal::abs(rf.y)),
                         max(metal::abs(rf.z), metal::abs(rf.w)));
        amax = simd_max(amax);
        const bfloat sc_bf = bfloat(amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f);
        if (lane == 0u) {
            kv_scales[size_t(slot) * 16ul + (is_v ? (8u + hk) : hk)] = sc_bf;
        }
        const float sc = float(sc_bf);
        const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const char4 q4 = char4(
            int8_t(clamp(rint(rf.x * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(rf.y * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(rf.z * inv_s), -127.0f, 127.0f)),
            int8_t(clamp(rint(rf.w * inv_s), -127.0f, 127.0f))
        );
        device char4* dst = (device char4*)((device int8_t*)cache_buf + (size_t(slot) * 8ul + hk) * 128ul + lane * 4u);
        *dst = q4;
    } else if (kv_mode == 2u) {
        // Symmetric Q4 group_size=32 (8 lanes = 32 elems per group -> 4 groups per head):
        // kv_scales layout [kv_cap, 64] bf16 (0..31 K, 32..63 V); cache_buf uint8 [kv_cap, 8, 64]
        const float4 rf = float4(bf);
        float amax = max(max(metal::abs(rf.x), metal::abs(rf.y)),
                         max(metal::abs(rf.z), metal::abs(rf.w)));
        // Reduce across 8-lane sub-warp (32 elements = 1 group)
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        amax = max(amax, simd_shuffle_xor(amax, 4u));
        const uint grp = lane >> 3; // 0..3
        const bfloat sc_bf = bfloat(amax > 0.0f ? (amax * (1.0f / 7.0f)) : 0.0f);
        if ((lane & 7u) == 0u) {
            kv_scales[size_t(slot) * 64ul + (is_v ? 32u : 0u) + hk * 4u + grp] = sc_bf;
        }
        const float sc = float(sc_bf);
        const float inv_s = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const uint8_t n0 = uint8_t(int(clamp(rint(rf.x * inv_s), -8.0f, 7.0f)) + 8);
        const uint8_t n1 = uint8_t(int(clamp(rint(rf.y * inv_s), -8.0f, 7.0f)) + 8);
        const uint8_t n2 = uint8_t(int(clamp(rint(rf.z * inv_s), -8.0f, 7.0f)) + 8);
        const uint8_t n3 = uint8_t(int(clamp(rint(rf.w * inv_s), -8.0f, 7.0f)) + 8);
        device uint8_t* dst = (device uint8_t*)cache_buf + (size_t(slot) * 8ul + hk) * 64ul + lane * 2u;
        dst[0] = uint8_t(n0 | (n1 << 4));
        dst[1] = uint8_t(n2 | (n3 << 4));
    }
}

kernel void ink_qkv_prep(
    const device bfloat* q_src          [[buffer(0)]],
    const device bfloat* k_conv_out     [[buffer(1)]],
    const device float* v_conv_out      [[buffer(2)]],
    const device bfloat* q_scale        [[buffer(3)]],
    const device bfloat* r_scale        [[buffer(4)]],
    device bfloat* q_out                [[buffer(5)]],
    device bfloat* r_out                [[buffer(6)]],
    device void* k_cache                [[buffer(7)]],
    device void* v_cache                [[buffer(8)]],
    device bfloat* kv_scales            [[buffer(9)]],
    constant InkQkvPrepParams& params   [[buffer(10)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                  [[threadgroups_per_grid]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint nsg = tg_size.x >> 5;
    uint row = 0u;
    uint sg_in_row = 0u;
    uint sgs_per_row = nsg;

    if (tgs_per_grid.y > 1u || (params.rows == 1u && tgs_per_grid.x > 1u)) {
        row = tg_pos.y;
        sg_in_row = tg_pos.x * nsg + sg;
        sgs_per_row = tgs_per_grid.x * nsg;
    } else {
        row = tg_pos.x;
        sg_in_row = sg;
        sgs_per_row = nsg;
    }
    if (row >= params.rows || sgs_per_row == 0u) return;

    const uint pos = params.pos_offset + row;
    float tau = 1.0f;
    if (params.is_sliding == 0u) {
        const float ratio = max(float(pos + 1u) / params.log_floor, 1.0f);
        tau = 1.0f + params.log_alpha * metal::log(ratio);
    }

    const uint slot = (params.kv_write_pos + row) % params.kv_cap;
    const device bfloat* q_row = q_src + size_t(row) * size_t(params.q_in_stride);

    for (uint w = sg_in_row; w < 24u; w += sgs_per_row) {
        // 1) Q head w: [128] L2 clip + tau
        const uint d0 = lane * 4u;
        const uint2 q_raw = *(const device uint2*)(q_row + w * 128u + d0);
        const uint2 qs_raw = *(const device uint2*)(q_scale + w * 128u + d0);
        const float4 qf = float4(as_type<bfloat4>(q_raw)) * float4(as_type<bfloat4>(qs_raw));
        const float q_sq = simd_sum(dot(qf, qf));
        const float q_fac = min(params.qk_clip / (metal::sqrt(q_sq) + 1e-6f), 1.0f);
        bfloat4 q_bf = bfloat4(qf * q_fac);
        if (params.is_sliding == 0u) {
            q_bf = bfloat4(float4(q_bf) * tau);
        }
        *(device uint2*)(q_out + (size_t(row) * 24ul + w) * 128ul + d0) = as_type<uint2>(q_bf);

        // 2) R head w: [16] L2 clip + tau (lanes 0..15)
        float rf = 0.0f;
        if (lane < 16u) {
            rf = float(q_row[params.r_in_offset + w * 16u + lane]) * float(r_scale[w * 16u + lane]);
        }
        const float r_sq = simd_sum(rf * rf);
        const float r_fac = min(params.r_clip / (metal::sqrt(r_sq) + 1e-6f), 1.0f);
        if (lane < 16u) {
            bfloat r_bf = bfloat(rf * r_fac);
            if (params.is_sliding == 0u) {
                r_bf = bfloat(float(r_bf) * tau);
            }
            r_out[(size_t(row) * 24ul + w) * 16ul + lane] = r_bf;
        }

        // 3) K head (w in 0..7): [128] L2 clip -> write k_cache
        if (w < 8u) {
            const uint2 k_raw = *(const device uint2*)(k_conv_out + (size_t(row) * 8ul + w) * 128ul + d0);
            const float4 kf = float4(as_type<bfloat4>(k_raw));
            const float k_sq = simd_sum(dot(kf, kf));
            const float k_fac = min(params.qk_clip / (metal::sqrt(k_sq) + 1e-6f), 1.0f);
            write_kv_head_128(kf * k_fac, lane, slot, w, false, params.kv_mode, k_cache, kv_scales);
        } else if (w < 16u) {
            // 4) V head (w - 8 in 0..7): [128] unit_rms -> write v_cache
            const uint hk = w - 8u;
            const float4 vf = *(const device float4*)(v_conv_out + (size_t(row) * 8ul + hk) * 128ul + d0);
            const float v_sq = simd_sum(dot(vf, vf));
            const float v_inv = metal::rsqrt(v_sq * (1.0f / 128.0f) + 1e-6f);
            write_kv_head_128(vf * v_inv, lane, slot, hk, true, params.kv_mode, v_cache, kv_scales);
        }
    }
}

// ============================================================================
// 9. ink_banded_attention — Fused Rel-Bias + Sink + Causal/Sliding Ring + Gate
//    Includes Multi-Simdgroup Flash-Decoding (L=1..16) & Matrix Flash-Prefill!
// ============================================================================

inline float4 read_kv_head_128(
    const uint lane,
    const uint slot,
    const uint hk,
    const bool is_v,
    const uint kv_mode,
    const device void* cache_buf,
    const device bfloat* kv_scales
) {
    if (kv_mode == 0u) {
        const device bfloat* src = (const device bfloat*)cache_buf + (size_t(slot) * 8ul + hk) * 128ul + lane * 4u;
        return float4(as_type<bfloat4>(*(const device uint2*)src));
    } else if (kv_mode == 1u) {
        const float sc = float(kv_scales[size_t(slot) * 16ul + (is_v ? (8u + hk) : hk)]);
        const device char4* src = (const device char4*)((const device int8_t*)cache_buf + (size_t(slot) * 8ul + hk) * 128ul + lane * 4u);
        const char4 q4 = *src;
        return float4(float(q4.x), float(q4.y), float(q4.z), float(q4.w)) * sc;
    } else {
        const uint grp = lane >> 3;
        const float sc = float(kv_scales[size_t(slot) * 64ul + (is_v ? 32u : 0u) + hk * 4u + grp]);
        const device uint8_t* src = (const device uint8_t*)cache_buf + (size_t(slot) * 8ul + hk) * 64ul + lane * 2u;
        const uint8_t b0 = src[0];
        const uint8_t b1 = src[1];
        return float4(
            float(int(b0 & 0xFu) - 8),
            float(int(b0 >> 4) - 8),
            float(int(b1 & 0xFu) - 8),
            float(int(b1 >> 4) - 8)
        ) * sc;
    }
}

inline void banded_attn_single_row_head(
    const uint row,
    const uint h,
    const device bfloat* q,
    const device bfloat* r,
    const device bfloat* rel_proj,
    const device bfloat* gate_sink_src,
    const device void* k_cache,
    const device void* v_cache,
    const device bfloat* kv_scales,
    device bfloat* attn_out,
    constant InkAttnParams& params,
    const uint tid,
    const uint nt,
    const uint lane,
    const uint sg,
    threadgroup float* sram // >= 1024 + 32 floats
) {
    const uint nsg = nt >> 5;
    const uint hk = h / 3u;
    const int L = int(params.rows);
    const int S = int(params.total_seq);
    const int a_row = S - L + int(row);
    const int k_lo = (params.is_sliding != 0u) ? max(0, a_row - 1023) : 0;
    const int max_dist = min(1024, a_row - k_lo + 1);

    // 1) Coalesced precomputation of rel_bias[0 .. max_dist-1] into SRAM (<= 4 KB)
    const device bfloat* rp = r + (size_t(row) * 24ul + h) * 16ul;
    float r_vec[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) {
        r_vec[i] = float(rp[i]);
    }
    for (int d = int(tid); d < max_dist; d += int(nt)) {
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 16u; ++i) {
            acc += r_vec[i] * float(rel_proj[uint(d) * 16u + i]);
        }
        sram[d] = float(bfloat(acc));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2) Multi-simdgroup Flash-Decoding split over keys [k_lo .. a_row]
    const uint2 q_raw = *(const device uint2*)(q + (size_t(row) * 24ul + h) * 128ul + lane * 4u);
    const float4 qv = float4(as_type<bfloat4>(q_raw));

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    int pos_k = k_lo + int(sg);
    const int step2 = int(nsg) * 2;
    for (; pos_k + int(nsg) <= a_row; pos_k += step2) {
        const int pos_k1 = pos_k + int(nsg);
        const uint slot0 = (params.is_sliding != 0u) ? (uint(pos_k) % params.kv_cap) : uint(pos_k);
        const uint slot1 = (params.is_sliding != 0u) ? (uint(pos_k1) % params.kv_cap) : uint(pos_k1);

        // Pipeline both KV key loads before simd_sum/exp to hide memory latency!
        const float4 kv0 = read_kv_head_128(lane, slot0, hk, false, params.kv_mode, k_cache, kv_scales);
        const float4 kv1 = read_kv_head_128(lane, slot1, hk, false, params.kv_mode, k_cache, kv_scales);
        const float4 vv0 = read_kv_head_128(lane, slot0, hk, true, params.kv_mode, v_cache, kv_scales);
        const float4 vv1 = read_kv_head_128(lane, slot1, hk, true, params.kv_mode, v_cache, kv_scales);

        const int dist0 = a_row - pos_k;
        float s0 = simd_sum(dot(qv, kv0)) * params.scale + ((dist0 < 1024) ? sram[dist0] : 0.0f);
        const float m_mid = max(m_sg, s0);
        const float alpha0 = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_mid);
        const float p0 = metal::exp(s0 - m_mid);
        l_sg = l_sg * alpha0 + p0;
        o_sg = o_sg * alpha0 + p0 * vv0;
        m_sg = m_mid;

        const int dist1 = a_row - pos_k1;
        float s1 = simd_sum(dot(qv, kv1)) * params.scale + ((dist1 < 1024) ? sram[dist1] : 0.0f);
        const float m_new = max(m_sg, s1);
        const float alpha1 = metal::exp(m_sg - m_new);
        const float p1 = metal::exp(s1 - m_new);
        l_sg = l_sg * alpha1 + p1;
        o_sg = o_sg * alpha1 + p1 * vv1;
        m_sg = m_new;
    }
    if (pos_k <= a_row) {
        const uint slot = (params.is_sliding != 0u) ? (uint(pos_k) % params.kv_cap) : uint(pos_k);
        const float4 kv = read_kv_head_128(lane, slot, hk, false, params.kv_mode, k_cache, kv_scales);
        const int dist = a_row - pos_k;
        float s = simd_sum(dot(qv, kv)) * params.scale + ((dist < 1024) ? sram[dist] : 0.0f);
        const float m_new = max(m_sg, s);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_new);
        const float p = metal::exp(s - m_new);
        const float4 vv = read_kv_head_128(lane, slot, hk, true, params.kv_mode, v_cache, kv_scales);
        l_sg = l_sg * alpha + p;
        o_sg = o_sg * alpha + p * vv;
        m_sg = m_new;
    }

    const float sink_logit = float(gate_sink_src[size_t(row) * size_t(params.gate_stride) + params.sink_offset + h]);

    if (nsg == 1u) {
        const float m_glob = max(sink_logit, m_sg);
        const float w_sg = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_glob);
        const float l_glob = metal::exp(sink_logit - m_glob) + l_sg * w_sg;
        const float inv_l = 1.0f / l_glob;
        const bfloat4 attn_bf = bfloat4(o_sg * (w_sg * inv_l));
        const uint2 g_raw = *(const device uint2*)(gate_sink_src + size_t(row) * size_t(params.gate_stride) + params.gate_offset + h * 128u + lane * 4u);
        const float4 gf = float4(as_type<bfloat4>(g_raw));
        const float4 sig_g = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
        const bfloat4 out_bf = bfloat4(float4(attn_bf) * sig_g);
        *(device uint2*)(attn_out + size_t(row) * 3072ul + h * 128u + lane * 4u) = as_type<uint2>(out_bf);
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Reuse sram: [0 .. nsg*128 - 1] (<= 2048) for o_sg, [2048 .. 2063] for m_sg, [2064 .. 2079] for l_sg
    *(threadgroup float4*)(sram + sg * 128u + lane * 4u) = o_sg;
    if (lane == 0u) {
        sram[2048u + sg] = m_sg;
        sram[2064u + sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_glob = sink_logit;
        for (uint s = 0; s < nsg; ++s) {
            m_glob = max(m_glob, sram[2048u + s]);
        }
        float l_glob = metal::exp(sink_logit - m_glob);
        float4 o_glob = float4(0.0f);
        for (uint s = 0; s < nsg; ++s) {
            const float ms = sram[2048u + s];
            if (ms > -INFINITY) {
                const float ws = metal::exp(ms - m_glob);
                l_glob += sram[2064u + s] * ws;
                o_glob += (*(threadgroup float4*)(sram + s * 128u + lane * 4u)) * ws;
            }
        }
        const float inv_l = 1.0f / l_glob;
        const bfloat4 attn_bf = bfloat4(o_glob * inv_l);
        const uint2 g_raw = *(const device uint2*)(gate_sink_src + size_t(row) * size_t(params.gate_stride) + params.gate_offset + h * 128u + lane * 4u);
        const float4 gf = float4(as_type<bfloat4>(g_raw));
        const float4 sig_g = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
        const bfloat4 out_bf = bfloat4(float4(attn_bf) * sig_g);
        *(device uint2*)(attn_out + size_t(row) * 3072ul + h * 128u + lane * 4u) = as_type<uint2>(out_bf);
    }
}

kernel void ink_banded_attention(
    const device bfloat* q             [[buffer(0)]],
    const device bfloat* r             [[buffer(1)]],
    const device bfloat* rel_proj      [[buffer(2)]],
    const device bfloat* gate_sink_src [[buffer(3)]],
    const device void* k_cache         [[buffer(4)]],
    const device void* v_cache         [[buffer(5)]],
    const device bfloat* kv_scales     [[buffer(6)]],
    device bfloat* attn_out            [[buffer(7)]],
    constant InkAttnParams& params     [[buffer(8)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint L = params.rows;
    if (L == 0u) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;

    // ------------------------------------------------------------------------
    // Flash Banded Prefill Path: Grid ((L+31)/32, 24, 1), TG=128, BF16/Q8/Q4 KV!
    // Uses simdgroup_bfloat8x8 (BQ=32, BK=16) on Apple GPU matrix units!
    // ------------------------------------------------------------------------
    const uint q_tiles_32 = (L + 31u) >> 5;
    if (L >= 32u && nt == 128u &&
        tgs_per_grid.y == 24u && tgs_per_grid.x == q_tiles_32 && L != 24u) {
        constexpr int BQ = 32;
        constexpr int BK = 16;
        constexpr int D = 128;
        constexpr int LDK = BK + 8; // 24
        constexpr int LDV = D + 8;  // 136
        constexpr float LOG2E = 1.4426950408889634f;

        threadgroup bfloat Ks[D * LDK];  // 6,144 bytes
        threadgroup bfloat Vs[BK * LDV]; // 4,352 bytes

        const int qt = int(tg_pos.x);
        const uint h = tg_pos.y;
        const uint hk = h / 3u;
        const int q0 = qt * BQ;
        const int S = int(params.total_seq);

        const short qid = short(lane >> 2);
        const short fm = (qid & 4) + short((lane >> 1) & 3u);
        const short fn = (qid & 2) * 2 + short(lane & 1u) * 2;
        const int row = q0 + int(sg) * 8 + int(fm);
        const bool row_ok = (row < int(L));
        const int a_row = S - int(L) + row;
        const float qscale = params.scale * LOG2E;

        simdgroup_bfloat8x8 Qf[D / 8];
        for (int db = 0; db < D / 8; ++db) {
            bfloat2 qv = bfloat2(bfloat(0.0f));
            if (row_ok) {
                const device bfloat* qp = q + (size_t(row) * 24ul + h) * 128ul + db * 8 + fn;
                qv = bfloat2(qp[0], qp[1]);
            }
            Qf[db].thread_elements()[0] = qv.x;
            Qf[db].thread_elements()[1] = qv.y;
        }

        float r_reg[16];
        if (row_ok) {
            const device bfloat* rp = r + (size_t(row) * 24ul + h) * 16ul;
            #pragma unroll
            for (int i = 0; i < 16; ++i) r_reg[i] = float(rp[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) r_reg[i] = 0.0f;
        }

        simdgroup_float8x8 Of[D / 8];
        for (int db = 0; db < D / 8; ++db) {
            Of[db] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        float m = row_ok
            ? float(gate_sink_src[size_t(row) * size_t(params.gate_stride) + params.sink_offset + h]) * LOG2E
            : 0.0f;
        float l = 1.0f;

        const int a_first = S - int(L) + q0;
        const int a_last = S - int(L) + min(q0 + BQ, int(L)) - 1;
        const int lo = (params.is_sliding != 0u) ? max(0, a_first - 1023) : 0;
        const int k_begin = (lo / BK) * BK;

        const device bfloat* k_base_ptr = (const device bfloat*)k_cache;
        const device bfloat* v_base_ptr = (const device bfloat*)v_cache;

        for (int k0 = k_begin; k0 <= a_last; k0 += BK) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int c = int(tid); c < (BK * D) / 8; c += 128) {
                const int rk = c / (D / 8);
                const int col = (c % (D / 8)) * 8;
                const int key = k0 + rk;
                bfloat4 k_lo4 = bfloat4(bfloat(0.0f));
                bfloat4 k_hi4 = bfloat4(bfloat(0.0f));
                bfloat4 v_lo4 = bfloat4(bfloat(0.0f));
                bfloat4 v_hi4 = bfloat4(bfloat(0.0f));
                if (key < S) {
                    const uint slot = (params.is_sliding != 0u)
                        ? (uint(key) % params.kv_cap)
                        : uint(key);
                    if (params.kv_mode == 0u) {
                        const size_t kv_off = (size_t(slot) * 8ul + hk) * 128ul + uint(col);
                        const uint4 kw = *(const device uint4*)(k_base_ptr + kv_off);
                        const uint4 vw = *(const device uint4*)(v_base_ptr + kv_off);
                        k_lo4 = as_type<bfloat4>(kw.xy);
                        k_hi4 = as_type<bfloat4>(kw.zw);
                        v_lo4 = as_type<bfloat4>(vw.xy);
                        v_hi4 = as_type<bfloat4>(vw.zw);
                    } else {
                        const uint lp0 = uint(col) >> 2;
                        k_lo4 = bfloat4(read_kv_head_128(lp0, slot, hk, false, params.kv_mode, k_cache, kv_scales));
                        k_hi4 = bfloat4(read_kv_head_128(lp0 + 1u, slot, hk, false, params.kv_mode, k_cache, kv_scales));
                        v_lo4 = bfloat4(read_kv_head_128(lp0, slot, hk, true, params.kv_mode, v_cache, kv_scales));
                        v_hi4 = bfloat4(read_kv_head_128(lp0 + 1u, slot, hk, true, params.kv_mode, v_cache, kv_scales));
                    }
                }

                threadgroup bfloat* kd = Ks + col * LDK + rk;
                kd[0 * LDK] = k_lo4.x; kd[1 * LDK] = k_lo4.y; kd[2 * LDK] = k_lo4.z; kd[3 * LDK] = k_lo4.w;
                kd[4 * LDK] = k_hi4.x; kd[5 * LDK] = k_hi4.y; kd[6 * LDK] = k_hi4.z; kd[7 * LDK] = k_hi4.w;

                threadgroup bfloat* vd = Vs + rk * LDV + col;
                vd[0] = v_lo4.x; vd[1] = v_lo4.y; vd[2] = v_lo4.z; vd[3] = v_lo4.w;
                vd[4] = v_hi4.x; vd[5] = v_hi4.y; vd[6] = v_hi4.z; vd[7] = v_hi4.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (q0 + int(sg) * 8 >= int(L)) {
                continue;
            }

            simdgroup_float8x8 Sf[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {
                Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                for (int db = 0; db < D / 8; ++db) {
                    simdgroup_bfloat8x8 Kt;
                    simdgroup_load(Kt, Ks + db * 8 * LDK + kb * 8, LDK);
                    simdgroup_multiply_accumulate(Sf[kb], Qf[db], Kt, Sf[kb]);
                }
            }

            float rmax = -INFINITY;
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const int key = k0 + kb * 8 + fn + e;
                    const int dist = a_row - key;
                    const bool vis = row_ok && (dist >= 0) && (key >= 0) &&
                                     (params.is_sliding == 0u || dist < 1024);
                    float s = Sf[kb].thread_elements()[e] * qscale;
                    if (vis) {
                        if (dist < 1024) {
                            float racc = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) {
                                racc += r_reg[i] * float(rel_proj[dist * 16 + i]);
                            }
                            s += float(bfloat(racc)) * LOG2E;
                        }
                    } else {
                        s = -INFINITY;
                    }
                    Sf[kb].thread_elements()[e] = s;
                    rmax = max(rmax, s);
                }
            }

            rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
            const float m_new = max(m, rmax);
            const float factor = fast::exp2(m - m_new);
            float rsum = 0.0f;
            simdgroup_bfloat8x8 Pf[BK / 8];
            for (int kb = 0; kb < BK / 8; ++kb) {
                for (int e = 0; e < 2; ++e) {
                    const float p = fast::exp2(Sf[kb].thread_elements()[e] - m_new);
                    Pf[kb].thread_elements()[e] = bfloat(p);
                    rsum += p;
                }
            }
            rsum += simd_shuffle_xor(rsum, 1u);
            rsum += simd_shuffle_xor(rsum, 8u);
            l = l * factor + rsum;
            m = m_new;

            for (int db = 0; db < D / 8; ++db) {
                Of[db].thread_elements()[0] *= factor;
                Of[db].thread_elements()[1] *= factor;
                for (int kb = 0; kb < BK / 8; ++kb) {
                    simdgroup_bfloat8x8 Vm;
                    simdgroup_load(Vm, Vs + kb * 8 * LDV + db * 8, LDV);
                    simdgroup_multiply_accumulate(Of[db], Pf[kb], Vm, Of[db]);
                }
            }
        }

        if (row_ok) {
            const float inv = 1.0f / l;
            device bfloat* op = attn_out + size_t(row) * 3072ul + h * 128u;
            const device bfloat* gp = gate_sink_src + size_t(row) * size_t(params.gate_stride) + params.gate_offset + h * 128u;
            for (int db = 0; db < D / 8; ++db) {
                const int c0 = db * 8 + fn;
                const bfloat a0 = bfloat(Of[db].thread_elements()[0] * inv);
                const bfloat a1 = bfloat(Of[db].thread_elements()[1] * inv);
                op[c0 + 0] = bfloat(float(a0) * safe_sigmoid(float(gp[c0 + 0])));
                op[c0 + 1] = bfloat(float(a1) * safe_sigmoid(float(gp[c0 + 1])));
            }
        }
        return;
    }

    // ------------------------------------------------------------------------
    // Multi-Simdgroup Flash-Decoding Path (TG = 512 -> 16 SGs, 8.3 KB SRAM!)
    // ------------------------------------------------------------------------
    threadgroup float sram[2080]; // 16*128 + 32 floats = 8.3 KB (3+ TGs/core!)

    if (tgs_per_grid.x == 24u && tgs_per_grid.y >= 1u) {
        const uint h = tg_pos.x;
        for (uint row = tg_pos.y; row < L; row += tgs_per_grid.y) {
            banded_attn_single_row_head(
                row, h, q, r, rel_proj, gate_sink_src,
                k_cache, v_cache, kv_scales, attn_out, params,
                tid, nt, lane, sg, sram
            );
            if (row + tgs_per_grid.y < L) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (tgs_per_grid.y == 24u) {
        const uint h = tg_pos.y;
        for (uint row = tg_pos.x; row < L; row += tgs_per_grid.x) {
            banded_attn_single_row_head(
                row, h, q, r, rel_proj, gate_sink_src,
                k_cache, v_cache, kv_scales, attn_out, params,
                tid, nt, lane, sg, sram
            );
            if (row + tgs_per_grid.x < L) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        const uint total_rh = L * 24u;
        for (uint rh = tg_pos.x; rh < total_rh; rh += tgs_per_grid.x) {
            const uint row = rh / 24u;
            const uint h = rh % 24u;
            banded_attn_single_row_head(
                row, h, q, r, rel_proj, gate_sink_src,
                k_cache, v_cache, kv_scales, attn_out, params,
                tid, nt, lane, sg, sram
            );
            if (rh + tgs_per_grid.x < total_rh) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// 9B. Metal 4 NAX Zero-SRAM Flash Banded Prefill Attention (BF16 KV, BQ=64, BK=32, D=128)
//     Grid: ((L+63)/64, 24, 1), TG: (128, 1, 1) -> 0 bytes SRAM, 0 barriers, 2-loop global split, rel_proj_t [1024, 16]!
inline float rel_proj_dot16(
    float4 r0, float4 r1, float4 r2, float4 r3,
    const device bfloat* rel_proj_t,
    int dist
) {
    const device uint2* rp = (const device uint2*)(rel_proj_t + size_t(dist) * 16ul);
    return dot(r0, float4(as_type<bfloat4>(rp[0])))
         + dot(r1, float4(as_type<bfloat4>(rp[1])))
         + dot(r2, float4(as_type<bfloat4>(rp[2])))
         + dot(r3, float4(as_type<bfloat4>(rp[3])));
}

kernel void ink_relattn_nax_bf16(
    const device bfloat* q             [[buffer(0)]],
    const device bfloat* r             [[buffer(1)]],
    const device bfloat* rel_proj_t    [[buffer(2)]], // [1024, 16] bf16 pre-transposed
    const device bfloat* gate_sink_src [[buffer(3)]],
    const device void* k_cache         [[buffer(4)]],
    const device void* v_cache         [[buffer(5)]],
    const device bfloat* kv_scales     [[buffer(6)]],
    device bfloat* attn_out            [[buffer(7)]],
    constant InkAttnParams& params     [[buffer(8)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    (void)kv_scales;
    const int L = int(params.rows);
    if (L <= 0) return;

    const int q_sg = int(tg_pos.x) * 64 + int(sg) * 16;
    if (q_sg >= L) return;

    constexpr float LOG2E = 1.4426950408889634f;
    const uint h = tg_pos.y;
    const uint hk = h / 3u;
    const int S = int(params.total_seq);
    const float qscale = params.scale * LOG2E;
    const bool q_full = (q_sg + 16 <= L);

    using dt_bf = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    const device bfloat* q_h = q + size_t(h) * 128ul;
    const device bfloat* k_h = (const device bfloat*)k_cache + size_t(hk) * 128ul;
    const device bfloat* v_h = (const device bfloat*)v_cache + size_t(hk) * 128ul;
    const int kv_ext = (params.is_sliding != 0u) ? int(params.kv_cap) : S;

    dt_bf tQ(const_cast<device bfloat*>(q_h), dextents<int, 2>(128, L),      metal::array<int, 2>{1, 3072});
    dt_bf tK(const_cast<device bfloat*>(k_h), dextents<int, 2>(128, kv_ext), metal::array<int, 2>{1, 1024});
    dt_bf tV(const_cast<device bfloat*>(v_h), dextents<int, 2>(128, kv_ext), metal::array<int, 2>{1, 1024});

    constexpr auto s_desc = matmul2d_descriptor(
        16, 32, 128, false, true, false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto o_desc = matmul2d_descriptor(
        16, 128, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<s_desc, execution_simdgroup> s_op;
    matmul2d<o_desc, execution_simdgroup> o_op;

    auto q_ref = tQ.slice<128, 16>(0, 0);
    auto k_ref = tK.slice<128, 32>(0, 0);
    auto v_ref = tV.slice<128, 32>(0, 0);
    auto Sc = s_op.get_destination_cooperative_tensor<decltype(q_ref), decltype(k_ref), float>();
    auto Pc = o_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto Oc = o_op.get_destination_cooperative_tensor<decltype(Pc), decltype(v_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) Oc[i] = 0.0f;

    const auto s0 = Sc.get_multidimensional_index(uint16_t(0));
    const uint fn = uint(s0[0]);
    const uint fm = uint(s0[1]);
    const int row0 = q_sg + int(fm);
    const int row1 = row0 + 8;
    const bool row0_ok = (row0 < L);
    const bool row1_ok = (row1 < L);
    const int a_row0 = S - L + row0;
    const int a_row1 = S - L + row1;

    float4 r0_0 = float4(0.0f), r0_1 = float4(0.0f), r0_2 = float4(0.0f), r0_3 = float4(0.0f);
    float4 r1_0 = float4(0.0f), r1_1 = float4(0.0f), r1_2 = float4(0.0f), r1_3 = float4(0.0f);
    if (row0_ok) {
        const device uint2* rp0 = (const device uint2*)(r + (size_t(row0) * 24ul + h) * 16ul);
        r0_0 = float4(as_type<bfloat4>(rp0[0])); r0_1 = float4(as_type<bfloat4>(rp0[1]));
        r0_2 = float4(as_type<bfloat4>(rp0[2])); r0_3 = float4(as_type<bfloat4>(rp0[3]));
    }
    if (row1_ok) {
        const device uint2* rp1 = (const device uint2*)(r + (size_t(row1) * 24ul + h) * 16ul);
        r1_0 = float4(as_type<bfloat4>(rp1[0])); r1_1 = float4(as_type<bfloat4>(rp1[1]));
        r1_2 = float4(as_type<bfloat4>(rp1[2])); r1_3 = float4(as_type<bfloat4>(rp1[3]));
    }

    float m0 = row0_ok ? float(gate_sink_src[size_t(row0) * size_t(params.gate_stride) + params.sink_offset + h]) * LOG2E : 0.0f;
    float l0 = 1.0f;
    float m1 = row1_ok ? float(gate_sink_src[size_t(row1) * size_t(params.gate_stride) + params.sink_offset + h]) * LOG2E : 0.0f;
    float l1 = 1.0f;

    const int a_sg_first = S - L + q_sg;
    const int a_sg_last = S - L + min(q_sg + 16, L) - 1;
    const int lo = (params.is_sliding != 0u) ? max(0, a_sg_first - 1023) : 0;
    int k0 = (lo / 32) * 32;

    auto softmax_update_pc = [&]() {
        float rmax0 = max(max(max(Sc[0], Sc[1]), max(Sc[2], Sc[3])),
                          max(max(Sc[8], Sc[9]), max(Sc[10], Sc[11])));
        float rmax1 = max(max(max(Sc[4], Sc[5]), max(Sc[6], Sc[7])),
                          max(max(Sc[12], Sc[13]), max(Sc[14], Sc[15])));
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, 1u));
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, 8u));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, 1u));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, 8u));

        const float m0_new = max(m0, rmax0);
        const float m1_new = max(m1, rmax1);
        const float f0 = fast::exp2(m0 - m0_new);
        const float f1 = fast::exp2(m1 - m1_new);

        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (uint16_t e = 0; e < 4u; ++e) {
            const float p0a = fast::exp2(Sc[e] - m0_new);
            const float p0b = fast::exp2(Sc[8u + e] - m0_new);
            Pc[e] = bfloat(p0a);
            Pc[8u + e] = bfloat(p0b);
            rsum0 += p0a + p0b;

            const float p1a = fast::exp2(Sc[4u + e] - m1_new);
            const float p1b = fast::exp2(Sc[12u + e] - m1_new);
            Pc[4u + e] = bfloat(p1a);
            Pc[12u + e] = bfloat(p1b);
            rsum1 += p1a + p1b;
        }
        rsum0 += simd_shuffle_xor(rsum0, 1u);
        rsum0 += simd_shuffle_xor(rsum0, 8u);
        rsum1 += simd_shuffle_xor(rsum1, 1u);
        rsum1 += simd_shuffle_xor(rsum1, 8u);

        l0 = l0 * f0 + rsum0; m0 = m0_new;
        l1 = l1 * f1 + rsum1; m1 = m1_new;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 64u; ++i) {
            Oc[i] *= (((i >> 2) & 1u) == 0u) ? f0 : f1;
        }
    };

    // Loop 1: Global far keys (dist >= 1024 guaranteed for all 16x32 pairs -> 0 rel_proj loads, 0 causal branches!)
    if (params.is_sliding == 0u) {
        for (; k0 + 31 <= a_sg_first - 1024; k0 += 32) {
            auto ks = tK.slice<128, 32>(0, k0);
            if (q_full) {
                auto qs = tQ.slice<128, 16>(0, q_sg);
                s_op.run(qs, ks, Sc);
            } else {
                auto qs = tQ.slice(0, q_sg);
                s_op.run(qs, ks, Sc);
            }
            #pragma unroll
            for (uint16_t e = 0; e < 4u; ++e) {
                Sc[e]       = row0_ok ? (Sc[e]       * qscale) : -INFINITY;
                Sc[8u + e]  = row0_ok ? (Sc[8u + e]  * qscale) : -INFINITY;
                Sc[4u + e]  = row1_ok ? (Sc[4u + e]  * qscale) : -INFINITY;
                Sc[12u + e] = row1_ok ? (Sc[12u + e] * qscale) : -INFINITY;
            }
            softmax_update_pc();
            auto vs = tV.slice<128, 32>(0, k0);
            o_op.run(Pc, vs, Oc);
        }
    }

    // Loop 2: Near / Causal / Sliding keys
    for (; k0 <= a_sg_last; k0 += 32) {
        const int slot0 = (params.is_sliding != 0u) ? int(uint(k0) % params.kv_cap) : k0;
        const bool k_full = (params.is_sliding != 0u) ? true : (k0 + 32 <= S);
        if (k_full) {
            auto ks = tK.slice<128, 32>(0, slot0);
            if (q_full) {
                auto qs = tQ.slice<128, 16>(0, q_sg);
                s_op.run(qs, ks, Sc);
            } else {
                auto qs = tQ.slice(0, q_sg);
                s_op.run(qs, ks, Sc);
            }
        } else {
            auto ks = tK.slice(0, slot0);
            if (q_full) {
                auto qs = tQ.slice<128, 16>(0, q_sg);
                s_op.run(qs, ks, Sc);
            } else {
                auto qs = tQ.slice(0, q_sg);
                s_op.run(qs, ks, Sc);
            }
        }

        #pragma unroll
        for (uint16_t e = 0; e < 4u; ++e) {
            const int ka = k0 + int(fn + e);
            const int kb = ka + 16;

            {
                const int da = a_row0 - ka;
                const bool va = row0_ok && (da >= 0) && (ka >= 0) && (params.is_sliding == 0u || da < 1024);
                float sa = Sc[e] * qscale;
                if (va) {
                    if (da < 1024) sa += float(bfloat(rel_proj_dot16(r0_0, r0_1, r0_2, r0_3, rel_proj_t, da))) * LOG2E;
                } else sa = -INFINITY;
                Sc[e] = sa;

                const int db = a_row0 - kb;
                const bool vb = row0_ok && (db >= 0) && (kb >= 0) && (params.is_sliding == 0u || db < 1024);
                float sb = Sc[8u + e] * qscale;
                if (vb) {
                    if (db < 1024) sb += float(bfloat(rel_proj_dot16(r0_0, r0_1, r0_2, r0_3, rel_proj_t, db))) * LOG2E;
                } else sb = -INFINITY;
                Sc[8u + e] = sb;
            }
            {
                const int da = a_row1 - ka;
                const bool va = row1_ok && (da >= 0) && (ka >= 0) && (params.is_sliding == 0u || da < 1024);
                float sa = Sc[4u + e] * qscale;
                if (va) {
                    if (da < 1024) sa += float(bfloat(rel_proj_dot16(r1_0, r1_1, r1_2, r1_3, rel_proj_t, da))) * LOG2E;
                } else sa = -INFINITY;
                Sc[4u + e] = sa;

                const int db = a_row1 - kb;
                const bool vb = row1_ok && (db >= 0) && (kb >= 0) && (params.is_sliding == 0u || db < 1024);
                float sb = Sc[12u + e] * qscale;
                if (vb) {
                    if (db < 1024) sb += float(bfloat(rel_proj_dot16(r1_0, r1_1, r1_2, r1_3, rel_proj_t, db))) * LOG2E;
                } else sb = -INFINITY;
                Sc[12u + e] = sb;
            }
        }

        softmax_update_pc();

        if (k_full) {
            auto vs = tV.slice<128, 32>(0, slot0);
            o_op.run(Pc, vs, Oc);
        } else {
            auto vs = tV.slice(0, slot0);
            o_op.run(Pc, vs, Oc);
        }
    }

    // Direct register-epilogue gated store (0 SRAM!)
    if (row0_ok) {
        const float inv0 = 1.0f / l0;
        device bfloat* op0 = attn_out + size_t(row0) * 3072ul + h * 128u;
        const device bfloat* gp0 = gate_sink_src + size_t(row0) * size_t(params.gate_stride) + params.gate_offset + h * 128u;
        #pragma unroll
        for (uint16_t db = 0; db < 8u; ++db) {
            const uint col = uint(db) * 16u + fn;
            const uint16_t ib = db * 8u;
            const bfloat4 a = bfloat4(float4(Oc[ib], Oc[ib + 1u], Oc[ib + 2u], Oc[ib + 3u]) * inv0);
            const float4 gf = float4(as_type<bfloat4>(*(const device uint2*)(gp0 + col)));
            const float4 sig = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
            *(device uint2*)(op0 + col) = as_type<uint2>(bfloat4(float4(a) * sig));
        }
    }
    if (row1_ok) {
        const float inv1 = 1.0f / l1;
        device bfloat* op1 = attn_out + size_t(row1) * 3072ul + h * 128u;
        const device bfloat* gp1 = gate_sink_src + size_t(row1) * size_t(params.gate_stride) + params.gate_offset + h * 128u;
        #pragma unroll
        for (uint16_t db = 0; db < 8u; ++db) {
            const uint col = uint(db) * 16u + fn;
            const uint16_t ib = db * 8u + 4u;
            const bfloat4 a = bfloat4(float4(Oc[ib], Oc[ib + 1u], Oc[ib + 2u], Oc[ib + 3u]) * inv1);
            const float4 gf = float4(as_type<bfloat4>(*(const device uint2*)(gp1 + col)));
            const float4 sig = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
            *(device uint2*)(op1 + col) = as_type<uint2>(bfloat4(float4(a) * sig));
        }
    }
}

kernel void ink_kv_unpack_bf16(
    const device void* k_cache       [[buffer(4)]],
    const device void* v_cache       [[buffer(5)]],
    const device bfloat* scales      [[buffer(6)]],
    constant InkAttnParams& params   [[buffer(8)]],
    device bfloat4* staged_k         [[buffer(9)]],
    device bfloat4* staged_v         [[buffer(10)]],
    constant uint& first_key         [[buffer(11)]],
    uint offset                      [[threadgroup_position_in_grid]],
    uint head                        [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    const uint key = first_key + offset;
    const uint slot = params.is_sliding ? key % params.kv_cap : key;
    const uint i = (slot * 8u + head) * 32u + lane;
    if (key >= params.total_seq) {
        staged_k[i] = staged_v[i] = bfloat4(0);
        return;
    }
    staged_k[i] = bfloat4(read_kv_head_128(lane, slot, head, false, params.kv_mode, k_cache, scales));
    staged_v[i] = bfloat4(read_kv_head_128(lane, slot, head, true, params.kv_mode, v_cache, scales));
}

// Full attention beyond the staging capacity unpacks both operands per tile.
kernel void ink_relattn_nax_qkv(
    const device bfloat* q             [[buffer(0)]],
    const device bfloat* r             [[buffer(1)]],
    const device bfloat* rel_proj_t    [[buffer(2)]], // [1024, 16] bf16 pre-transposed
    const device bfloat* gate_sink_src [[buffer(3)]],
    const device void* k_cache         [[buffer(4)]],
    const device void* v_cache         [[buffer(5)]],
    const device bfloat* kv_scales     [[buffer(6)]],
    device bfloat* attn_out            [[buffer(7)]],
    constant InkAttnParams& params     [[buffer(8)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const int L = int(params.rows);
    if (L <= 0) return;

    constexpr float LOG2E = 1.4426950408889634f;
    const uint tid = tid_vec.x;
    const int q0 = int(tg_pos.x) * 64;
    const uint h = tg_pos.y;
    const uint hk = h / 3u;
    const int S = int(params.total_seq);
    const float qscale = params.scale * LOG2E;

    const int q_sg = q0 + int(sg) * 16;
    const bool sg_act = (q_sg < L);
    const bool q_full = (q_sg + 16 <= L);

    threadgroup bfloat Ks[32 * 128], Vs[32 * 128];

    using dt_bf = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using tt_bf = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    dt_bf tQ(const_cast<device bfloat*>(q + size_t(h) * 128ul), dextents<int, 2>(128, L), metal::array<int, 2>{1, 3072});
    tt_bf tV(Vs, dextents<int, 2>(128, 32), metal::array<int, 2>{1, 128});
    tt_bf tK(Ks, dextents<int, 2>(128, 32), metal::array<int, 2>{1, 128});

    constexpr auto s_desc = matmul2d_descriptor(
        16, 32, 128, false, true, false,
        matmul2d_descriptor::mode::multiply);
    constexpr auto o_desc = matmul2d_descriptor(
        16, 128, 32, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<s_desc, execution_simdgroup> s_op;
    matmul2d<o_desc, execution_simdgroup> o_op;

    auto q_ref = tQ.slice<128, 16>(0, 0);
    auto kv_ref = tK.slice<128, 32>(0, 0);
    auto Sc = s_op.get_destination_cooperative_tensor<decltype(q_ref), decltype(kv_ref), float>();
    auto Pc = o_op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto Oc = o_op.get_destination_cooperative_tensor<decltype(Pc), decltype(kv_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < Oc.get_capacity(); ++i) Oc[i] = 0.0f;

    const auto s0 = Sc.get_multidimensional_index(uint16_t(0));
    const uint fn = uint(s0[0]);
    const uint fm = uint(s0[1]);
    const int row0 = q_sg + int(fm);
    const int row1 = row0 + 8;
    const bool row0_ok = (row0 < L);
    const bool row1_ok = (row1 < L);
    const int a_row0 = S - L + row0;
    const int a_row1 = S - L + row1;

    float4 r0_0 = float4(0.0f), r0_1 = float4(0.0f), r0_2 = float4(0.0f), r0_3 = float4(0.0f);
    float4 r1_0 = float4(0.0f), r1_1 = float4(0.0f), r1_2 = float4(0.0f), r1_3 = float4(0.0f);
    if (row0_ok) {
        const device uint2* rp0 = (const device uint2*)(r + (size_t(row0) * 24ul + h) * 16ul);
        r0_0 = float4(as_type<bfloat4>(rp0[0])); r0_1 = float4(as_type<bfloat4>(rp0[1]));
        r0_2 = float4(as_type<bfloat4>(rp0[2])); r0_3 = float4(as_type<bfloat4>(rp0[3]));
    }
    if (row1_ok) {
        const device uint2* rp1 = (const device uint2*)(r + (size_t(row1) * 24ul + h) * 16ul);
        r1_0 = float4(as_type<bfloat4>(rp1[0])); r1_1 = float4(as_type<bfloat4>(rp1[1]));
        r1_2 = float4(as_type<bfloat4>(rp1[2])); r1_3 = float4(as_type<bfloat4>(rp1[3]));
    }

    float m0 = row0_ok ? float(gate_sink_src[size_t(row0) * size_t(params.gate_stride) + params.sink_offset + h]) * LOG2E : 0.0f;
    float l0 = 1.0f;
    float m1 = row1_ok ? float(gate_sink_src[size_t(row1) * size_t(params.gate_stride) + params.sink_offset + h]) * LOG2E : 0.0f;
    float l1 = 1.0f;

    const int a_first = S - L + q0;
    const int a_last = S - L + min(q0 + 64, L) - 1;
    const int a_sg_last = S - L + min(q_sg + 16, L) - 1;
    const int lo = (params.is_sliding != 0u) ? max(0, a_first - 1023) : 0;
    int k0 = (lo / 32) * 32;

    auto unpack_kv32 = [&](uint base_k) {
        #pragma unroll
        for (uint j = 0; j < 8u; ++j) {
            const uint idx = j * 128u + tid;
            const uint key = base_k + (idx >> 5);
            const uint lane = idx & 31u;
            bfloat4 k = bfloat4(0), v = bfloat4(0);
            if (key < params.total_seq) {
                k = bfloat4(read_kv_head_128(lane, key, hk, false, params.kv_mode, k_cache, kv_scales));
                v = bfloat4(read_kv_head_128(lane, key, hk, true, params.kv_mode, v_cache, kv_scales));
            }
            ((threadgroup bfloat4*)Ks)[idx] = k;
            ((threadgroup bfloat4*)Vs)[idx] = v;
        }
    };

    auto softmax_update_pc = [&]() {
        float rmax0 = max(max(max(Sc[0], Sc[1]), max(Sc[2], Sc[3])),
                          max(max(Sc[8], Sc[9]), max(Sc[10], Sc[11])));
        float rmax1 = max(max(max(Sc[4], Sc[5]), max(Sc[6], Sc[7])),
                          max(max(Sc[12], Sc[13]), max(Sc[14], Sc[15])));
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, 1u));
        rmax0 = max(rmax0, simd_shuffle_xor(rmax0, 8u));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, 1u));
        rmax1 = max(rmax1, simd_shuffle_xor(rmax1, 8u));

        const float m0_new = max(m0, rmax0);
        const float m1_new = max(m1, rmax1);
        const float f0 = fast::exp2(m0 - m0_new);
        const float f1 = fast::exp2(m1 - m1_new);

        float rsum0 = 0.0f, rsum1 = 0.0f;
        #pragma unroll
        for (uint16_t e = 0; e < 4u; ++e) {
            const float p0a = fast::exp2(Sc[e] - m0_new);
            const float p0b = fast::exp2(Sc[8u + e] - m0_new);
            Pc[e] = bfloat(p0a);
            Pc[8u + e] = bfloat(p0b);
            rsum0 += p0a + p0b;

            const float p1a = fast::exp2(Sc[4u + e] - m1_new);
            const float p1b = fast::exp2(Sc[12u + e] - m1_new);
            Pc[4u + e] = bfloat(p1a);
            Pc[12u + e] = bfloat(p1b);
            rsum1 += p1a + p1b;
        }
        rsum0 += simd_shuffle_xor(rsum0, 1u);
        rsum0 += simd_shuffle_xor(rsum0, 8u);
        rsum1 += simd_shuffle_xor(rsum1, 1u);
        rsum1 += simd_shuffle_xor(rsum1, 8u);

        l0 = l0 * f0 + rsum0; m0 = m0_new;
        l1 = l1 * f1 + rsum1; m1 = m1_new;

        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < 64u; ++i) {
            Oc[i] *= (((i >> 2) & 1u) == 0u) ? f0 : f1;
        }
    };

    // Loop 1: Global far keys (dist >= 1024 for all 64x32 pairs)
    if (params.is_sliding == 0u) {
        for (; k0 + 31 <= a_first - 1024; k0 += 32) {
            unpack_kv32(k0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_act) {
                auto ks = tK.slice<128, 32>(0, 0);
                if (q_full) { auto qs = tQ.slice<128, 16>(0, q_sg); s_op.run(qs, ks, Sc); }
                else        { auto qs = tQ.slice(0, q_sg);          s_op.run(qs, ks, Sc); }
                #pragma unroll
                for (uint16_t e = 0; e < 4u; ++e) {
                    Sc[e]       = row0_ok ? (Sc[e]       * qscale) : -INFINITY;
                    Sc[8u + e]  = row0_ok ? (Sc[8u + e]  * qscale) : -INFINITY;
                    Sc[4u + e]  = row1_ok ? (Sc[4u + e]  * qscale) : -INFINITY;
                    Sc[12u + e] = row1_ok ? (Sc[12u + e] * qscale) : -INFINITY;
                }
                softmax_update_pc();
                auto vs = tV.slice<128, 32>(0, 0);
                o_op.run(Pc, vs, Oc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Loop 2: Near / Causal / Sliding keys
    for (; k0 <= a_last; k0 += 32) {
        const bool sg_work = sg_act && (k0 <= a_sg_last);
        unpack_kv32(k0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_work) {
            auto ks = tK.slice<128, 32>(0, 0);
            if (q_full) { auto qs = tQ.slice<128, 16>(0, q_sg); s_op.run(qs, ks, Sc); }
            else        { auto qs = tQ.slice(0, q_sg);          s_op.run(qs, ks, Sc); }
            #pragma unroll
            for (uint16_t e = 0; e < 4u; ++e) {
                const int ka = k0 + int(fn + e);
                const int kb = ka + 16;

                {
                    const int da = a_row0 - ka;
                    const bool va = row0_ok && (da >= 0) && (ka >= 0) && (params.is_sliding == 0u || da < 1024);
                    float sa = Sc[e] * qscale;
                    if (va) {
                        if (da < 1024) sa += float(bfloat(rel_proj_dot16(r0_0, r0_1, r0_2, r0_3, rel_proj_t, da))) * LOG2E;
                    } else sa = -INFINITY;
                    Sc[e] = sa;

                    const int db = a_row0 - kb;
                    const bool vb = row0_ok && (db >= 0) && (kb >= 0) && (params.is_sliding == 0u || db < 1024);
                    float sb = Sc[8u + e] * qscale;
                    if (vb) {
                        if (db < 1024) sb += float(bfloat(rel_proj_dot16(r0_0, r0_1, r0_2, r0_3, rel_proj_t, db))) * LOG2E;
                    } else sb = -INFINITY;
                    Sc[8u + e] = sb;
                }
                {
                    const int da = a_row1 - ka;
                    const bool va = row1_ok && (da >= 0) && (ka >= 0) && (params.is_sliding == 0u || da < 1024);
                    float sa = Sc[4u + e] * qscale;
                    if (va) {
                        if (da < 1024) sa += float(bfloat(rel_proj_dot16(r1_0, r1_1, r1_2, r1_3, rel_proj_t, da))) * LOG2E;
                    } else sa = -INFINITY;
                    Sc[4u + e] = sa;

                    const int db = a_row1 - kb;
                    const bool vb = row1_ok && (db >= 0) && (kb >= 0) && (params.is_sliding == 0u || db < 1024);
                    float sb = Sc[12u + e] * qscale;
                    if (vb) {
                        if (db < 1024) sb += float(bfloat(rel_proj_dot16(r1_0, r1_1, r1_2, r1_3, rel_proj_t, db))) * LOG2E;
                    } else sb = -INFINITY;
                    Sc[12u + e] = sb;
                }
            }
            softmax_update_pc();
            auto vs = tV.slice<128, 32>(0, 0);
            o_op.run(Pc, vs, Oc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0_ok) {
        const float inv0 = 1.0f / l0;
        device bfloat* op0 = attn_out + size_t(row0) * 3072ul + h * 128u;
        const device bfloat* gp0 = gate_sink_src + size_t(row0) * size_t(params.gate_stride) + params.gate_offset + h * 128u;
        #pragma unroll
        for (uint16_t db = 0; db < 8u; ++db) {
            const uint col = uint(db) * 16u + fn;
            const uint16_t ib = db * 8u;
            const bfloat4 a = bfloat4(float4(Oc[ib], Oc[ib + 1u], Oc[ib + 2u], Oc[ib + 3u]) * inv0);
            const float4 gf = float4(as_type<bfloat4>(*(const device uint2*)(gp0 + col)));
            const float4 sig = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
            *(device uint2*)(op0 + col) = as_type<uint2>(bfloat4(float4(a) * sig));
        }
    }
    if (row1_ok) {
        const float inv1 = 1.0f / l1;
        device bfloat* op1 = attn_out + size_t(row1) * 3072ul + h * 128u;
        const device bfloat* gp1 = gate_sink_src + size_t(row1) * size_t(params.gate_stride) + params.gate_offset + h * 128u;
        #pragma unroll
        for (uint16_t db = 0; db < 8u; ++db) {
            const uint col = uint(db) * 16u + fn;
            const uint16_t ib = db * 8u + 4u;
            const bfloat4 a = bfloat4(float4(Oc[ib], Oc[ib + 1u], Oc[ib + 2u], Oc[ib + 3u]) * inv1);
            const float4 gf = float4(as_type<bfloat4>(*(const device uint2*)(gp1 + col)));
            const float4 sig = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
            *(device uint2*)(op1 + col) = as_type<uint2>(bfloat4(float4(a) * sig));
        }
    }
}

// 9D. GQA 3:1 + Row-Deterministic Split-K Decode Attention (rows <= 32, BF16/Q8/Q4 KV)
//     Grid: (grid_splits, 8, rows), TG: (128, 1, 1) -> 4 simdgroups, 3 Q heads share each K/V load!
//     Row-deterministic split count row_splits = min(32, ceil(n_keys / 64)) depends ONLY on a_row,
//     guaranteeing 100% bit-exact speculative decode parity across L=1 vs L=2..8!
inline void splitk_step_head(
    float4 qv, float4 kv, float4 vv, float qscale, float bias,
    thread float& m_sg, thread float& l_sg, thread float4& o_sg
) {
    #pragma clang fp contract(off)
    const float s = simd_sum(dot(qv, kv)) * qscale + bias;
    const float m_new = max(m_sg, s);
    const float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_new);
    const float p = metal::exp(s - m_new);
    l_sg = l_sg * alpha + p;
    o_sg = o_sg * alpha + p * vv;
    m_sg = m_new;
}

inline void splitk_step_head_nonempty(
    float4 qv, float4 kv, float4 vv, float qscale, float bias,
    thread float& m_sg, thread float& l_sg, thread float4& o_sg
) {
    #pragma clang fp contract(off)
    const float s = simd_sum(dot(qv, kv)) * qscale + bias;
    const float m_new = max(m_sg, s);
    const float alpha = metal::exp(m_sg - m_new);
    const float p = metal::exp(s - m_new);
    l_sg = l_sg * alpha + p;
    o_sg = o_sg * alpha + p * vv;
    m_sg = m_new;
}

inline uint splitk_row_splits(int n_keys) {
    return min(32u, uint((n_keys + 63) >> 6));
}

kernel void ink_relslots_splitk(
    const device bfloat* q             [[buffer(0)]],
    const device bfloat* r             [[buffer(1)]],
    const device bfloat* rel_proj_t    [[buffer(2)]], // [1024, 16] bf16 pre-transposed
    const device bfloat* gate_sink_src [[buffer(3)]],
    const device void* k_cache         [[buffer(4)]],
    const device void* v_cache         [[buffer(5)]],
    const device bfloat* kv_scales     [[buffer(6)]],
    device bfloat* attn_out            [[buffer(7)]],
    device float* part_o               [[buffer(8)]], // [max_splitk_rows, 24, 32, 128] f32
    device float* part_ml              [[buffer(9)]], // [max_splitk_rows, 24, 32, 2] f32
    constant InkAttnParams& params     [[buffer(10)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    const uint split_idx = tg_pos.x;
    const uint hk = tg_pos.y;
    const uint row = tg_pos.z;
    if (row >= params.rows || hk >= 8u) return;

    const int L = int(params.rows);
    const int S = int(params.total_seq);
    const int a_row = S - L + int(row);
    const int k_lo = (params.is_sliding != 0u) ? max(0, a_row - 1023) : 0;
    const int n_keys = a_row - k_lo + 1;
    const uint row_splits = splitk_row_splits(n_keys);
    if (split_idx >= row_splits) return;

    const int chunk = (n_keys + int(row_splits) - 1) / int(row_splits);
    const int s_lo = k_lo + int(split_idx) * chunk;
    const int s_hi = min(a_row + 1, s_lo + chunk);
    const uint h0 = hk * 3u;

    if (s_lo >= s_hi) {
        if (sg < 3u && lane == 0u) {
            const uint h = h0 + sg;
            const size_t ml_off = ((size_t(row) * 24ul + h) * 32ul + split_idx) * 2ul;
            part_ml[ml_off + 0ul] = -INFINITY;
            part_ml[ml_off + 1ul] = 0.0f;
        }
        return;
    }

    const uint tid = tid_vec.x;
    const float qscale = params.scale;

    // 1) Precompute ONLY the distances [rel_lo .. rel_hi] visited by this split (<= 1024, typically <= 64!).
    //    Reads contiguous rel_proj_t[d, 0..15] ONCE for all 3 Q heads; zero work on global far splits!
    threadgroup float sram[3072]; // 12 KiB: [3][1024] biases, then reused for 4-SG reduction (1560 floats)
    const int rel_lo = a_row - (s_hi - 1);
    const int rel_hi = min(1023, a_row - s_lo);
    const int n_rel = (rel_lo <= rel_hi) ? (rel_hi - rel_lo + 1) : 0;
    if (n_rel > 0) {
        const device uint2* rp0 = (const device uint2*)(r + (size_t(row) * 24ul + (h0 + 0u)) * 16ul);
        const device uint2* rp1 = (const device uint2*)(r + (size_t(row) * 24ul + (h0 + 1u)) * 16ul);
        const device uint2* rp2 = (const device uint2*)(r + (size_t(row) * 24ul + (h0 + 2u)) * 16ul);
        const float4 r0_0 = float4(as_type<bfloat4>(rp0[0])), r0_1 = float4(as_type<bfloat4>(rp0[1]));
        const float4 r0_2 = float4(as_type<bfloat4>(rp0[2])), r0_3 = float4(as_type<bfloat4>(rp0[3]));
        const float4 r1_0 = float4(as_type<bfloat4>(rp1[0])), r1_1 = float4(as_type<bfloat4>(rp1[1]));
        const float4 r1_2 = float4(as_type<bfloat4>(rp1[2])), r1_3 = float4(as_type<bfloat4>(rp1[3]));
        const float4 r2_0 = float4(as_type<bfloat4>(rp2[0])), r2_1 = float4(as_type<bfloat4>(rp2[1]));
        const float4 r2_2 = float4(as_type<bfloat4>(rp2[2])), r2_3 = float4(as_type<bfloat4>(rp2[3]));

        for (int i = int(tid); i < n_rel; i += 128) {
            const int d = rel_lo + i;
            const device uint2* wp = (const device uint2*)(rel_proj_t + size_t(d) * 16ul);
            const float4 w0 = float4(as_type<bfloat4>(wp[0]));
            const float4 w1 = float4(as_type<bfloat4>(wp[1]));
            const float4 w2 = float4(as_type<bfloat4>(wp[2]));
            const float4 w3 = float4(as_type<bfloat4>(wp[3]));
            sram[0u * 1024u + uint(d)] = float(bfloat(dot(r0_0, w0) + dot(r0_1, w1) + dot(r0_2, w2) + dot(r0_3, w3)));
            sram[1u * 1024u + uint(d)] = float(bfloat(dot(r1_0, w0) + dot(r1_1, w1) + dot(r1_2, w2) + dot(r1_3, w3)));
            sram[2u * 1024u + uint(d)] = float(bfloat(dot(r2_0, w0) + dot(r2_1, w1) + dot(r2_2, w2) + dot(r2_3, w3)));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2) Load all 3 GQA Q heads into registers; stream K/V once across 4 simdgroups (2-way pipelined!)
    const device bfloat* q_base = q + (size_t(row) * 24ul + h0) * 128ul + lane * 4u;
    const float4 qv0 = float4(as_type<bfloat4>(*(const device uint2*)(q_base + 0u)));
    const float4 qv1 = float4(as_type<bfloat4>(*(const device uint2*)(q_base + 128u)));
    const float4 qv2 = float4(as_type<bfloat4>(*(const device uint2*)(q_base + 256u)));

    float m0 = -INFINITY, l0 = 0.0f; float4 o0 = float4(0.0f);
    float m1 = -INFINITY, l1 = 0.0f; float4 o1 = float4(0.0f);
    float m2 = -INFINITY, l2 = 0.0f; float4 o2 = float4(0.0f);

    int pos_k = s_lo + int(sg);
    for (; pos_k + 4 < s_hi; pos_k += 8) {
        const int pos_k1 = pos_k + 4;
        const uint slot0 = (params.is_sliding != 0u) ? (uint(pos_k) % params.kv_cap) : uint(pos_k);
        const uint slot1 = (params.is_sliding != 0u) ? (uint(pos_k1) % params.kv_cap) : uint(pos_k1);

        const float4 kv0 = read_kv_head_128(lane, slot0, hk, false, params.kv_mode, k_cache, kv_scales);
        const float4 kv1 = read_kv_head_128(lane, slot1, hk, false, params.kv_mode, k_cache, kv_scales);
        const float4 vv0 = read_kv_head_128(lane, slot0, hk, true, params.kv_mode, v_cache, kv_scales);
        const float4 vv1 = read_kv_head_128(lane, slot1, hk, true, params.kv_mode, v_cache, kv_scales);

        const int dist0 = a_row - pos_k;
        const bool has_b0 = (dist0 < 1024);
        splitk_step_head(qv0, kv0, vv0, qscale, has_b0 ? sram[0u * 1024u + uint(dist0)] : 0.0f, m0, l0, o0);
        splitk_step_head(qv1, kv0, vv0, qscale, has_b0 ? sram[1u * 1024u + uint(dist0)] : 0.0f, m1, l1, o1);
        splitk_step_head(qv2, kv0, vv0, qscale, has_b0 ? sram[2u * 1024u + uint(dist0)] : 0.0f, m2, l2, o2);

        const int dist1 = a_row - pos_k1;
        const bool has_b1 = (dist1 < 1024);
        splitk_step_head_nonempty(qv0, kv1, vv1, qscale, has_b1 ? sram[0u * 1024u + uint(dist1)] : 0.0f, m0, l0, o0);
        splitk_step_head_nonempty(qv1, kv1, vv1, qscale, has_b1 ? sram[1u * 1024u + uint(dist1)] : 0.0f, m1, l1, o1);
        splitk_step_head_nonempty(qv2, kv1, vv1, qscale, has_b1 ? sram[2u * 1024u + uint(dist1)] : 0.0f, m2, l2, o2);
    }
    if (pos_k < s_hi) {
        const uint slot = (params.is_sliding != 0u) ? (uint(pos_k) % params.kv_cap) : uint(pos_k);
        const float4 kv = read_kv_head_128(lane, slot, hk, false, params.kv_mode, k_cache, kv_scales);
        const float4 vv = read_kv_head_128(lane, slot, hk, true, params.kv_mode, v_cache, kv_scales);
        const int dist = a_row - pos_k;
        const bool has_b = (dist < 1024);
        splitk_step_head(qv0, kv, vv, qscale, has_b ? sram[0u * 1024u + uint(dist)] : 0.0f, m0, l0, o0);
        splitk_step_head(qv1, kv, vv, qscale, has_b ? sram[1u * 1024u + uint(dist)] : 0.0f, m1, l1, o1);
        splitk_step_head(qv2, kv, vv, qscale, has_b ? sram[2u * 1024u + uint(dist)] : 0.0f, m2, l2, o2);
    }

    // 3) Reuse sram for deterministic 4-SG reduction (sg = 0,1,2 reduce all 3 Q heads in parallel!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    *(threadgroup float4*)(sram + (0u * 4u + sg) * 128u + lane * 4u) = o0;
    *(threadgroup float4*)(sram + (1u * 4u + sg) * 128u + lane * 4u) = o1;
    *(threadgroup float4*)(sram + (2u * 4u + sg) * 128u + lane * 4u) = o2;
    if (lane == 0u) {
        sram[1536u + 0u * 4u + sg] = m0;
        sram[1536u + 1u * 4u + sg] = m1;
        sram[1536u + 2u * 4u + sg] = m2;
        sram[1548u + 0u * 4u + sg] = l0;
        sram[1548u + 1u * 4u + sg] = l1;
        sram[1548u + 2u * 4u + sg] = l2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 3u) {
        const uint g = sg;
        const uint h = h0 + g;
        float m_s = -INFINITY;
        #pragma unroll
        for (uint s = 0; s < 4u; ++s) {
            m_s = max(m_s, sram[1536u + g * 4u + s]);
        }
        float l_s = 0.0f;
        float4 o_s = float4(0.0f);
        if (m_s > -INFINITY) {
            #pragma unroll
            for (uint s = 0; s < 4u; ++s) {
                const float ms = sram[1536u + g * 4u + s];
                if (ms > -INFINITY) {
                    const float ws = metal::exp(ms - m_s);
                    l_s += sram[1548u + g * 4u + s] * ws;
                    o_s += (*(threadgroup float4*)(sram + (g * 4u + s) * 128u + lane * 4u)) * ws;
                }
            }
        }

        if (params._pad0 != 0u) {
            // DIRECT=1 single-launch fast path (bit-identical to ink_relslots_combine with row_splits=1!)
            const float sink_logit = float(gate_sink_src[size_t(row) * size_t(params.gate_stride) + params.sink_offset + h]);
            float m_glob = sink_logit;
            m_glob = max(m_glob, m_s);
            float l_glob = metal::exp(sink_logit - m_glob);
            float4 o_glob = float4(0.0f);
            if (m_s > -INFINITY) {
                const float ws = metal::exp(m_s - m_glob);
                l_glob += l_s * ws;
                o_glob += o_s * ws;
            }
            const float inv_l = 1.0f / l_glob;
            const bfloat4 attn_bf = bfloat4(o_glob * inv_l);
            const uint2 g_raw = *(const device uint2*)(gate_sink_src + size_t(row) * size_t(params.gate_stride) + params.gate_offset + h * 128u + lane * 4u);
            const float4 gf = float4(as_type<bfloat4>(g_raw));
            const float4 sig_g = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
            const bfloat4 out_bf = bfloat4(float4(attn_bf) * sig_g);
            *(device uint2*)(attn_out + size_t(row) * 3072ul + h * 128u + lane * 4u) = as_type<uint2>(out_bf);
        } else {
            const size_t o_off = ((size_t(row) * 24ul + h) * 32ul + split_idx) * 128ul + lane * 4u;
            *(device float4*)(part_o + o_off) = o_s;
            if (lane == 0u) {
                const size_t ml_off = ((size_t(row) * 24ul + h) * 32ul + split_idx) * 2ul;
                part_ml[ml_off + 0ul] = m_s;
                part_ml[ml_off + 1ul] = l_s;
            }
        }
    }
}

// 9E. Deterministic Split-K Reduction + Sink + Sigmoid Gate Epilogue
//     Grid: (24, rows, 1), TG: (32, 1, 1)
kernel void ink_relslots_combine(
    const device float* part_o         [[buffer(0)]],
    const device float* part_ml        [[buffer(1)]],
    const device bfloat* gate_sink_src [[buffer(2)]],
    device bfloat* attn_out            [[buffer(3)]],
    constant InkAttnParams& params     [[buffer(4)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    const uint h = tg_pos.x;
    const uint row = tg_pos.y;
    const uint lane = tid_vec.x;
    if (h >= 24u || row >= params.rows) return;

    const int L = int(params.rows);
    const int S = int(params.total_seq);
    const int a_row = S - L + int(row);
    const int k_lo = (params.is_sliding != 0u) ? max(0, a_row - 1023) : 0;
    const int n_keys = a_row - k_lo + 1;
    const uint row_splits = splitk_row_splits(n_keys);

    const size_t ml_base = (size_t(row) * 24ul + h) * 64ul;
    const size_t o_base = (size_t(row) * 24ul + h) * 32ul;

    const float sink_logit = float(gate_sink_src[size_t(row) * size_t(params.gate_stride) + params.sink_offset + h]);
    float m_glob = sink_logit;
    for (uint s = 0; s < row_splits; ++s) {
        m_glob = max(m_glob, part_ml[ml_base + s * 2ul]);
    }
    float l_glob = metal::exp(sink_logit - m_glob);
    float4 o_glob = float4(0.0f);
    for (uint s = 0; s < row_splits; ++s) {
        const float ms = part_ml[ml_base + s * 2ul];
        if (ms > -INFINITY) {
            const float ws = metal::exp(ms - m_glob);
            l_glob += part_ml[ml_base + s * 2ul + 1ul] * ws;
            o_glob += (*(const device float4*)(part_o + (o_base + s) * 128ul + lane * 4u)) * ws;
        }
    }
    const float inv_l = 1.0f / l_glob;
    const bfloat4 attn_bf = bfloat4(o_glob * inv_l);
    const uint2 g_raw = *(const device uint2*)(gate_sink_src + size_t(row) * size_t(params.gate_stride) + params.gate_offset + h * 128u + lane * 4u);
    const float4 gf = float4(as_type<bfloat4>(g_raw));
    const float4 sig_g = float4(safe_sigmoid(gf.x), safe_sigmoid(gf.y), safe_sigmoid(gf.z), safe_sigmoid(gf.w));
    const bfloat4 out_bf = bfloat4(float4(attn_bf) * sig_g);
    *(device uint2*)(attn_out + size_t(row) * 3072ul + h * 128u + lane * 4u) = as_type<uint2>(out_bf);
}

// ============================================================================
// 10A. ink_moe_route — Fused 128-Expert Dot + Sigmoid + Biased Top-8 Selection
// ============================================================================

kernel void ink_moe_route(
    const device bfloat* x_norm        [[buffer(0)]],
    const device float* router_w       [[buffer(1)]],
    const device float* router_bias    [[buffer(2)]],
    device uint32_t* topk_idx          [[buffer(3)]],
    device float* topk_weights         [[buffer(4)]],
    constant InkMoeParams& params      [[buffer(5)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = nt >> 5;
    const uint H = params.hidden;    // 2304
    const uint E = params.n_experts; // 128
    const uint K = params.top_k;     // 8

    threadgroup float sx[2304];
    threadgroup float s_logits[128];

    const device bfloat* xp = x_norm + size_t(row) * size_t(H);
    for (uint d = tid; d < H; d += nt) {
        sx[d] = float(xp[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute 128 expert logits with coalesced float4 loads across 32 lanes
    if (H == 2304u && E == 128u && nsg >= 4u) {
        // Each simdgroup processes 4 experts per step (e0..e0+3), reusing sx[d..d+3]!
        for (uint e0 = sg * 4u; e0 < 128u; e0 += nsg * 4u) {
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            const device float* rw0 = router_w + size_t(e0 + 0u) * 2304ul;
            const device float* rw1 = router_w + size_t(e0 + 1u) * 2304ul;
            const device float* rw2 = router_w + size_t(e0 + 2u) * 2304ul;
            const device float* rw3 = router_w + size_t(e0 + 3u) * 2304ul;

            for (uint d_base = 0u; d_base < 2304u; d_base += 128u) {
                const uint d = d_base + lane * 4u;
                const float4 xv = float4(sx[d + 0u], sx[d + 1u], sx[d + 2u], sx[d + 3u]);
                acc0 += dot(xv, *(const device float4*)(rw0 + d));
                acc1 += dot(xv, *(const device float4*)(rw1 + d));
                acc2 += dot(xv, *(const device float4*)(rw2 + d));
                acc3 += dot(xv, *(const device float4*)(rw3 + d));
            }
            const float s0 = simd_sum(acc0);
            const float s1 = simd_sum(acc1);
            const float s2 = simd_sum(acc2);
            const float s3 = simd_sum(acc3);
            if (lane == 0u) {
                s_logits[e0 + 0u] = s0;
                s_logits[e0 + 1u] = s1;
                s_logits[e0 + 2u] = s2;
                s_logits[e0 + 3u] = s3;
            }
        }
    } else {
        for (uint e = sg; e < E; e += max(nsg, 1u)) {
            float acc = 0.0f;
            const device float* rw = router_w + size_t(e) * size_t(H);
            for (uint d = lane; d < H; d += 32u) {
                acc += sx[d] * rw[d];
            }
            const float s = simd_sum(acc);
            if (lane == 0u) s_logits[e] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact Inkling 2 Top-8 selection in simdgroup 0 (matches _ROUTER_SOURCE)
    if (sg == 0u) {
        float sc[4];
        float key[4];
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            const uint e = lane + 32u * j;
            if (e < E) {
                const float s = safe_sigmoid(s_logits[e]);
                sc[j] = s;
                key[j] = s + router_bias[e];
            } else {
                sc[j] = 0.0f;
                key[j] = -INFINITY;
            }
        }

        float picked[8];
        uint chosen[8];
        float total = 0.0f;

        for (uint k = 0; k < K; ++k) {
            float best = -INFINITY;
            uint bj = 0u;
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                if (key[j] > best) {
                    best = key[j];
                    bj = j;
                }
            }
            const float top = simd_max(best);
            const uint mine = (best == top) ? (lane + 32u * bj) : 0xFFFFFFFFu;
            const uint win = simd_min(mine);
            float s = (lane == (win & 31u)) ? sc[win >> 5] : 0.0f;
            s = simd_sum(s);
            if (lane == (win & 31u)) {
                key[win >> 5] = -INFINITY;
            }
            picked[k] = s;
            chosen[k] = win;
            total += s;
        }

        if (lane == 0u) {
            const float norm = params.route_scale / (total + 1e-20f);
            for (uint k = 0; k < K; ++k) {
                topk_idx[row * K + k] = chosen[k];
                topk_weights[row * K + k] = picked[k] * norm;
            }
        }
    }
}

// ============================================================================
// Decode/verify expert projections
// ============================================================================

// One group builds the compact list in first-slot order. Router top-k is
// unique within a row, so an expert has at most eight matching slots.
struct DecodeExpert {
    uchar expert;
    uchar count;
    uchar slots[8];
};
struct DecodeExpertMap {
    uint count;
    DecodeExpert entries[64];
};

kernel void ink_moe_decode_map(
    const device uint* topk [[buffer(0)]],
    device DecodeExpertMap& map [[buffer(1)]],
    constant InkMoeParams& params [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint ids[64];
    threadgroup uint counts[2];
    const uint slot_count = params.rows * 8u;
    ids[tid] = tid < slot_count ? topk[tid] : 128u;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint expert = ids[tid];
    uint leader = tid < slot_count;
    for (uint i = 0; i < tid; ++i) {
        if (ids[i] == expert) leader = 0;
    }
    const uint prefix = simd_prefix_exclusive_sum(leader);
    const uint count = simd_sum(leader);
    if (lane == 0) counts[sg] = count;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) map.count = counts[0] + counts[1];
    if (!leader) return;

    device DecodeExpert& entry = map.entries[prefix + (sg ? counts[0] : 0)];
    uint n = 0;
    for (uint i = tid; i < slot_count; ++i) {
        if (ids[i] == expert) entry.slots[n++] = uchar(i);
    }
    entry.expert = uchar(expert);
    entry.count = uchar(n);
}

// A SIMD group computes eight output channels. Each lane keeps the same
// 32 successive K values in every 128-value block for decode and verify.
template<bool GateUp, bool Nvfp4, uint Matches>
inline void moe_decode_project(
    const device bfloat* input, const device uint* weight, const device void* scales,
    const device bfloat* biases, device bfloat* output, constant InkMoeParams& params,
    uint expert, const thread uint* slots, bfloat post_scale, uint col, uint lane
) {
    constexpr uint K = GateUp ? 2304u : 1152u;
    const uint sub = lane & 3u;
    const uint wrow = expert * 2304u + col;
    const device uint4* w = (const device uint4*)(weight + wrow * (K / 8u));
    float acc[Matches] = {};
    for (uint k = sub * 32u; k < K; k += 128u) {
        const uint4 qw = w[k / 32u];
        float sc0, sc1;
        if (Nvfp4) {
            const device uchar* sp = (const device uchar*)scales + wrow * (K / 16u) + k / 16u;
            sc0 = decode_fp8_e4m3(sp[0]);
            sc1 = decode_fp8_e4m3(sp[1]);
        } else {
            const uint group = wrow * (K / 64u) + k / 64u;
            sc0 = float(((const device bfloat*)scales)[group]);
            sc1 = float(biases[group]);
        }
        #pragma unroll
        for (uint m = 0; m < Matches; ++m) {
            const uint row = GateUp ? slots[m] / 8u : slots[m];
            const device bfloat4* x = (const device bfloat4*)(input + row * K + k);
            const float4 x0 = float4(x[0]), x1 = float4(x[1]), x2 = float4(x[2]), x3 = float4(x[3]);
            const float4 x4 = float4(x[4]), x5 = float4(x[5]), x6 = float4(x[6]), x7 = float4(x[7]);
            if (Nvfp4) {
                acc[m] += sc0 * dot_nvfp4_u2(qw.xy, x0, x1, x2, x3)
                        + sc1 * dot_nvfp4_u2(qw.zw, x4, x5, x6, x7);
            } else {
                const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                acc[m] += sc0 * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + sc1 * xsum;
            }
        }
    }

    #pragma unroll
    for (uint m = 0; m < Matches; ++m) {
        float sum = acc[m];
        sum += simd_shuffle_xor(sum, 1u);
        sum += simd_shuffle_xor(sum, 2u);
        if (GateUp) {
            const float up = simd_shuffle_down(sum, 4u);
            if ((lane & 7u) == 0u) {
                const float gf = float(bfloat(sum) * post_scale);
                const float uf = float(bfloat(up) * post_scale);
                const float gate = safe_tanh(gf / params.gate_cap) * params.gate_cap * safe_sigmoid(gf);
                output[slots[m] * 1152u + col / 2u] = bfloat(gate * (safe_tanh(uf / params.up_cap) * params.up_cap));
            }
        } else if (sub == 0u) {
            output[slots[m] * 2304u + col] = bfloat(sum);
        }
    }
}

template<bool GateUp, bool Nvfp4>
inline void moe_decode_group(
    const device bfloat* input, const device uint* weight, const device void* scales,
    const device bfloat* biases, const device float* global_scale, device bfloat* output,
    const device uint* topk, const device DecodeExpertMap& map, constant InkMoeParams& params,
    uint col, uint group_index, uint stride, uint lane
) {
    const bool single = params.rows == 1u;
    const uint groups = single ? 8u : map.count;
    for (; group_index < groups; group_index += stride) {
        const uint expert = single ? topk[group_index] : map.entries[group_index].expert;
        const uint n = single ? 1u : map.entries[group_index].count;
        bfloat scale = bfloat(1.0f);
        if (GateUp && Nvfp4 && global_scale != nullptr) {
            scale = bfloat(params._pad0 == 1u ? global_scale[expert] : global_scale[expert] * (1.0f / 2688.0f));
        }
        uint slots[8];
        for (uint m = 0; m < n; ++m) slots[m] = single ? group_index : map.entries[group_index].slots[m];
        // Reuse a weight load across four, two, or one matching inputs
        // using compile-time accumulator counts for each projection.
        uint m = 0;
        for (; m + 4u <= n; m += 4u) {
            moe_decode_project<GateUp, Nvfp4, 4>(input, weight, scales, biases, output, params, expert, slots + m, scale, col, lane);
        }
        if (m + 2u <= n) {
            moe_decode_project<GateUp, Nvfp4, 2>(input, weight, scales, biases, output, params, expert, slots + m, scale, col, lane);
            m += 2u;
        }
        if (m < n) {
            moe_decode_project<GateUp, Nvfp4, 1>(input, weight, scales, biases, output, params, expert, slots + m, scale, col, lane);
        }
    }
}

kernel void ink_moe_w13_act(
    const device bfloat* x_norm          [[buffer(0)]],
    const device uint32_t* topk_idx      [[buffer(1)]],
    const device uint32_t* w13_weight    [[buffer(2)]],
    const device void* w13_scales        [[buffer(3)]],
    const device bfloat* w13_biases      [[buffer(4)]],
    const device float* w13_global_scale [[buffer(5)]],
    device bfloat* act_out               [[buffer(6)]],
    constant InkMoeParams& params        [[buffer(7)]],
    const device DecodeExpertMap& map    [[buffer(8)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                   [[threadgroups_per_grid]],
    uint3 tg_size                        [[threads_per_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    const uint col = (tg_pos.x * (tg_size.x / 32u) + sg) * 8u + lane / 4u;
    if (params.mode == 4u) {
        moe_decode_group<true, true>(x_norm, w13_weight, w13_scales, w13_biases, w13_global_scale,
            act_out, topk_idx, map, params, col, tg_pos.y, tgs_per_grid.y, lane);
    } else {
        moe_decode_group<true, false>(x_norm, w13_weight, w13_scales, w13_biases, nullptr,
            act_out, topk_idx, map, params, col, tg_pos.y, tgs_per_grid.y, lane);
    }
}

// Keep the affine K loop and strided channel loop in the v5 form. Moving
// this dot into the multi-row specialization changes FP contraction on M5.
kernel void ink_moe_w2_slot_affine(
    const device bfloat* act_in          [[buffer(0)]],
    const device uint32_t* topk_idx      [[buffer(1)]],
    const device uint32_t* w2_weight     [[buffer(3)]],
    const device void* w2_scales         [[buffer(4)]],
    const device bfloat* w2_biases       [[buffer(5)]],
    device bfloat* slot_out              [[buffer(6)]],
    constant InkMoeParams& params        [[buffer(7)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                   [[threadgroups_per_grid]],
    uint3 tg_size                        [[threads_per_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    const uint L = params.rows;
    const uint H = params.hidden;
    if (L == 0u || H == 0u) return;

    const uint nsg = tg_size.x >> 5;
    const uint total_sgs = tgs_per_grid.x * nsg;
    const uint sub = lane & 3u;
    const uint r_sub = lane >> 2;

    for (uint c0 = (tg_pos.x * nsg + sg) * 8u; c0 < H; c0 += total_sgs * 8u) {
        const uint col_c = c0 + r_sub;
        const bool valid_col = (col_c < H);
        const uint rs = tg_pos.y;
        const uint expert_e = topk_idx[rs];
        const device bfloat* arow = act_in + size_t(rs) * params.inter;
        float dacc = 0.0f;

        const uint w_stride = params.inter >> 3;
        const uint sb_stride = params.inter >> 6;
        const size_t row_w_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(w_stride);
        const size_t row_sb_off = (size_t(expert_e) * size_t(H) + size_t(col_c)) * size_t(sb_stride);
        for (uint k_base = 0u; k_base < params.inter; k_base += 128u) {
            const uint k_col = k_base + sub * 32u;
            const device uint4* xp = (const device uint4*)(arow + k_col);
            const uint4 u0 = xp[0], u1 = xp[1], u2 = xp[2], u3 = xp[3];
            const float4 x0 = float4(as_type<bfloat4>(u0.xy)), x1 = float4(as_type<bfloat4>(u0.zw));
            const float4 x2 = float4(as_type<bfloat4>(u1.xy)), x3 = float4(as_type<bfloat4>(u1.zw));
            const float4 x4 = float4(as_type<bfloat4>(u2.xy)), x5 = float4(as_type<bfloat4>(u2.zw));
            const float4 x6 = float4(as_type<bfloat4>(u3.xy)), x7 = float4(as_type<bfloat4>(u3.zw));
            if (valid_col) {
                const uint4 qw = *(const device uint4*)(w2_weight + row_w_off + (k_col >> 3));
                const uint grp = k_col >> 6;
                const float sc = float(((const device bfloat*)w2_scales)[row_sb_off + grp]);
                const float bi = float(w2_biases[row_sb_off + grp]);
                const float4 s4 = (x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7);
                const float xsum = (s4.x + s4.y) + (s4.z + s4.w);
                dacc += sc * (dot_q4_u2(qw.xy, x0, x1, x2, x3) + dot_q4_u2(qw.zw, x4, x5, x6, x7)) + bi * xsum;
            }
        }

        dacc += simd_shuffle_xor(dacc, 1u);
        dacc += simd_shuffle_xor(dacc, 2u);
        if (sub == 0u && valid_col) {
            slot_out[size_t(rs) * H + col_c] = bfloat(dacc);
        }
    }
}

kernel void ink_moe_w2_slot(
    const device bfloat* act_in          [[buffer(0)]],
    const device uint32_t* topk_idx      [[buffer(1)]],
    const device DecodeExpertMap& map    [[buffer(2)]],
    const device uint32_t* w2_weight     [[buffer(3)]],
    const device void* w2_scales         [[buffer(4)]],
    const device bfloat* w2_biases       [[buffer(5)]],
    device bfloat* slot_out              [[buffer(6)]],
    constant InkMoeParams& params        [[buffer(7)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                   [[threadgroups_per_grid]],
    uint3 tg_size                        [[threads_per_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    const uint col = (tg_pos.x * (tg_size.x / 32u) + sg) * 8u + lane / 4u;
    moe_decode_group<false, true>(act_in, w2_weight, w2_scales, w2_biases, nullptr,
        slot_out, topk_idx, map, params, col, tg_pos.y, tgs_per_grid.y, lane);
}

// One SIMD group per row, one lane per channel. Each threadgroup owns
// its 32 channels of the in-place convolution state and rollback window.
kernel void ink_moe_decode_sum_conv(
    const device bfloat* slots [[buffer(0)]],
    const device uint* topk [[buffer(1)]],
    const device float* weights [[buffer(2)]],
    const device float* global_scale [[buffer(3)]],
    const device bfloat4* taps [[buffer(4)]],
    device float* state [[buffer(5)]],
    const device float* residual [[buffer(6)]],
    device bfloat* out [[buffer(7)]],
    device float* saved [[buffer(8)]],
    constant InkMoeParams& params [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint row [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    #pragma clang fp contract(off)
    constexpr uint H = 2304u;
    const uint col = tg.x * 32u + lane;
    threadgroup float window[3 + 8][32];
    if (row == 0u) {
        for (uint t = 0; t < 3u; ++t) {
            const float v = state[t * H + col];
            window[t][lane] = v;
            if (saved != nullptr) saved[t * H + col] = v;
        }
    }
    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        const uint rs = row * 8u + k;
        float scale = 1.0f;
        if (params.mode == 4u && global_scale != nullptr) {
            const float gs = global_scale[topk[rs]];
            scale = params._pad0 == 1u ? gs : gs * (1.0f / 2688.0f);
        }
        sum = fma(float(slots[rs * H + col]), weights[rs] * scale, sum);
    }
    const float own = float(bfloat(sum));
    window[row + 3u][lane] = own;
    if (saved != nullptr) saved[(row + 3u) * H + col] = own;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float4 tap = float4(taps[col]);
    float acc = tap.x * window[row][lane];
    acc += tap.y * window[row + 1u][lane];
    acc += tap.z * window[row + 2u][lane];
    acc += tap.w * own;
    const float conv = float(bfloat(acc));
    const float v = float(bfloat((conv + own) * 0.4472135954999579f));
    out[row * H + col] = bfloat(residual[row * H + col] + v);
    if (row + 1u == params.rows) {
        for (uint t = 0; t < 3u; ++t) state[t * H + col] = window[params.rows + t][lane];
    }
}

// ============================================================================
// 11. Logit Softcapping & GPU Argmax:
//     ink_logit_softcap, ink_argmax_rows, ink_logit_softcap_argmax
// ============================================================================

kernel void ink_logit_softcap(
    const device bfloat* raw_logits     [[buffer(0)]],
    device float* out_logits_f32        [[buffer(1)]],
    constant InkLogitParams& params     [[buffer(2)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                  [[threadgroups_per_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]]
) {
    const uint V = params.vocab_size;
    const uint UV = params.unpadded_vocab;
    const float cap = params.softcap;
    const float inv_cap = 1.0f / cap;

    if (tgs_per_grid.y > 1u) {
        const uint stride_v = tgs_per_grid.x * tg_size.x;
        for (uint r = tg_pos.y; r < params.rows; r += tgs_per_grid.y) {
            const size_t base = size_t(r) * size_t(V);
            for (uint v = tg_pos.x * tg_size.x + tid_vec.x; v < V; v += stride_v) {
                out_logits_f32[base + v] = (v >= UV)
                    ? -INFINITY
                    : (safe_tanh(float(raw_logits[base + v]) * inv_cap) * cap);
            }
        }
    } else {
        const size_t total = size_t(params.rows) * size_t(V);
        const size_t stride = size_t(tgs_per_grid.x) * size_t(tg_size.x);
        const size_t start = size_t(tg_pos.x) * size_t(tg_size.x) + size_t(tid_vec.x);
        for (size_t idx = start; idx < total; idx += stride) {
            const uint v = uint(idx % size_t(V));
            out_logits_f32[idx] = (v >= UV)
                ? -INFINITY
                : (safe_tanh(float(raw_logits[idx]) * inv_cap) * cap);
        }
    }
}

kernel void ink_argmax_rows(
    const device float* logits_f32      [[buffer(0)]],
    device uint32_t* out_tokens         [[buffer(1)]],
    constant InkLogitParams& params     [[buffer(2)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = (nt + 31u) >> 5;
    const uint UV = min(params.unpadded_vocab, params.vocab_size);
    const device float* row_ptr = logits_f32 + size_t(row) * size_t(params.vocab_size);

    float best_val = -INFINITY;
    uint best_idx = 0u;
    for (uint v = tid; v < UV; v += nt) {
        const float val = row_ptr[v];
        if (val > best_val) {
            best_val = val;
            best_idx = v;
        }
    }

    const float sg_best = simd_max(best_val);
    const uint sg_idx = simd_min((best_val == sg_best) ? best_idx : 0xFFFFFFFFu);

    threadgroup float s_val[32];
    threadgroup uint s_idx[32];
    if (lane == 0u) {
        s_val[sg] = sg_best;
        s_idx[sg] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = (lane < nsg) ? s_val[lane] : -INFINITY;
        const uint idx = (lane < nsg) ? s_idx[lane] : 0xFFFFFFFFu;
        const float top = simd_max(v);
        const uint win = simd_min((v == top) ? idx : 0xFFFFFFFFu);
        if (lane == 0u) {
            out_tokens[row] = win;
        }
    }
}

// One SIMD group per vocabulary tile. Compare the softcapped FP32 values
// at both levels so that ties caused by saturation select the first token.
kernel void ink_logit_softcap_argmax(
    const device bfloat* raw_logits [[buffer(0)]],
    device uint2* partials          [[buffer(1)]],
    constant InkLogitParams& params [[buffer(2)]],
    uint2 tile                      [[threadgroup_position_in_grid]],
    uint2 grid                      [[threadgroups_per_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    const uint count = min(params.unpadded_vocab, params.vocab_size);
    const device bfloat* row = raw_logits + size_t(tile.y) * params.vocab_size;
    const float inv_cap = 1.0f / params.softcap;
    float best = -INFINITY;
    uint idx = 0;
    for (uint v = tile.x * 32u + lane; v < count; v += grid.x * 32u) {
        const float val = safe_tanh(float(row[v]) * inv_cap) * params.softcap;
        if (val > best) {
            best = val;
            idx = v;
        }
    }
    const float top = simd_max(best);
    const uint win = simd_min(best == top ? idx : UINT_MAX);
    if (lane == 0) partials[tile.y * grid.x + tile.x] = uint2(as_type<uint>(top), win);
}

kernel void ink_logit_argmax_final(
    const device uint2* partials [[buffer(0)]],
    device uint* out_tokens      [[buffer(1)]],
    constant uint& tiles         [[buffer(2)]],
    uint row                     [[threadgroup_position_in_grid]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    float best = -INFINITY;
    uint idx = UINT_MAX;
    for (uint i = lane; i < tiles; i += 32u) {
        const uint2 p = partials[row * tiles + i];
        const float val = as_type<float>(p.x);
        if (val > best || (val == best && p.y < idx)) {
            best = val;
            idx = p.y;
        }
    }
    const float top = simd_max(best);
    const uint win = simd_min(best == top ? idx : UINT_MAX);
    if (lane == 0) out_tokens[row] = win;
}

// ============================================================================
// 12. DSpark Bundled Block Drafter Helper Kernels
// ============================================================================

typedef struct {
    u32_t rows;    // L
    u32_t hidden;  // 2304
    f32_t eps;     // 1e-6
    u32_t n_taps;  // 4
} InkDsparkMixParams;

kernel void ink_dspark_mix_rmsnorm(
    const device bfloat* captures          [[buffer(0)]], // [rows, n_taps=4, hidden=2304]
    const device float* alpha              [[buffer(1)]], // [4] softmax tap weights
    const device bfloat* norm_w            [[buffer(2)]], // [2304] dflare_norm.weight
    device bfloat* out                     [[buffer(3)]], // [rows, 2304]
    constant InkDsparkMixParams& params    [[buffer(4)]],
    uint3 tg_pos                           [[threadgroup_position_in_grid]],
    uint3 tid_vec                          [[thread_position_in_threadgroup]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = (nt + 31u) >> 5;
    const uint H = params.hidden > 0u ? params.hidden : 2304u;
    const uint T = params.n_taps > 0u ? params.n_taps : 4u;
    const size_t row_base = size_t(row) * size_t(T) * size_t(H);
    const size_t out_base = size_t(row) * size_t(H);

    threadgroup float s_red[32];

    if (H == 2304u && T == 4u && nt == 256u) {
        const float a0 = alpha[0], a1 = alpha[1], a2 = alpha[2], a3 = alpha[3];
        float mixed[9];
        float sum_sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float v = float(captures[row_base + 0ul * 2304ul + d]) * a0
                          + float(captures[row_base + 1ul * 2304ul + d]) * a1
                          + float(captures[row_base + 2ul * 2304ul + d]) * a2
                          + float(captures[row_base + 3ul * 2304ul + d]) * a3;
            mixed[j] = v;
            sum_sq += v * v;
        }
        const float tot_sq = tg_reduce_sum(sum_sq, lane, sg, nsg, s_red);
        const float inv_rms = metal::rsqrt(tot_sq * (1.0f / 2304.0f) + params.eps);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            out[out_base + d] = bfloat(mixed[j] * inv_rms * float(norm_w[d]));
        }
    } else {
        float sum_sq = 0.0f;
        for (uint d = tid; d < H; d += nt) {
            float v = 0.0f;
            for (uint t = 0; t < T; ++t) {
                v += float(captures[row_base + size_t(t) * size_t(H) + d]) * alpha[t];
            }
            sum_sq += v * v;
        }
        const float tot_sq = tg_reduce_sum(sum_sq, lane, sg, nsg, s_red);
        const float inv_rms = metal::rsqrt(tot_sq / float(H) + params.eps);
        for (uint d = tid; d < H; d += nt) {
            float v = 0.0f;
            for (uint t = 0; t < T; ++t) {
                v += float(captures[row_base + size_t(t) * size_t(H) + d]) * alpha[t];
            }
            out[out_base + d] = bfloat(v * inv_rms * float(norm_w[d]));
        }
    }
}

typedef struct {
    u32_t rows;           // L
    u32_t n_heads;        // 24 for Q, 8 for K
    u32_t pos_offset;     // starting sequence position for row 0
    f32_t eps;            // 1e-6
    f32_t theta;          // 1000000.0f
    u32_t apply_norm;     // 1 to apply per-head RMSNorm(128) before RoPE, 0 for RoPE only
    u32_t out_cap;        // if > 0, writes to ring slot = (ring_write_pos + row) % out_cap
    u32_t ring_write_pos;
} InkRopeParams;

inline void rope_qk_core(
    const device bfloat* x_in,
    const device bfloat* norm_w,
    device bfloat* x_out,
    constant InkRopeParams& params,
    uint3 tg_pos,
    uint3 tgs_per_grid,
    uint3 tg_size,
    uint lane,
    uint sg
) {
    const uint nsg = tg_size.x >> 5;
    const uint total_rh = params.rows * params.n_heads;
    if (total_rh == 0u || nsg == 0u) return;

    const float theta = params.theta > 0.0f ? params.theta : 1000000.0f;
    const float log_theta = metal::log(theta);

    const uint global_sg = (tg_pos.y * tgs_per_grid.x + tg_pos.x) * nsg + sg;
    const uint stride_sg = tgs_per_grid.x * tgs_per_grid.y * nsg;

    for (uint rh = global_sg; rh < total_rh; rh += stride_sg) {
        const uint row = rh / params.n_heads;
        const uint h = rh % params.n_heads;
        const size_t in_base = (size_t(row) * size_t(params.n_heads) + h) * 128ul;
        const uint dst_row = (params.out_cap > 0u)
            ? ((params.ring_write_pos + row) % params.out_cap)
            : row;
        const size_t out_base = (size_t(dst_row) * size_t(params.n_heads) + h) * 128ul;

        // Each of the 32 lanes handles 2 half-rotated pairs: i0 = lane (0..31), i1 = lane + 32 (32..63)
        const uint i0 = lane;
        const uint i1 = lane + 32u;

        bfloat x0_a = x_in[in_base + i0];
        bfloat x0_b = x_in[in_base + i0 + 64u];
        bfloat x1_a = x_in[in_base + i1];
        bfloat x1_b = x_in[in_base + i1 + 64u];

        if (params.apply_norm != 0u && norm_w != nullptr) {
            const float f0a = float(x0_a), f0b = float(x0_b), f1a = float(x1_a), f1b = float(x1_b);
            const float sq = simd_sum(f0a * f0a + f0b * f0b + f1a * f1a + f1b * f1b);
            const float inv = metal::rsqrt(sq * (1.0f / 128.0f) + params.eps);
            x0_a = bfloat(f0a * inv) * norm_w[i0];
            x0_b = bfloat(f0b * inv) * norm_w[i0 + 64u];
            x1_a = bfloat(f1a * inv) * norm_w[i1];
            x1_b = bfloat(f1b * inv) * norm_w[i1 + 64u];
        }

        const float pos_f = float(params.pos_offset + row);
        const float freq0 = metal::exp(-float(2u * i0) * (1.0f / 128.0f) * log_theta);
        const float freq1 = metal::exp(-float(2u * i1) * (1.0f / 128.0f) * log_theta);
        const float ang0 = pos_f * freq0;
        const float ang1 = pos_f * freq1;

        const float c0 = metal::cos(ang0), s0 = metal::sin(ang0);
        const float c1 = metal::cos(ang1), s1 = metal::sin(ang1);

        const float u0a = float(x0_a), u0b = float(x0_b);
        const float u1a = float(x1_a), u1b = float(x1_b);

        x_out[out_base + i0]       = bfloat(u0a * c0 - u0b * s0);
        x_out[out_base + i0 + 64u] = bfloat(u0b * c0 + u0a * s0);
        x_out[out_base + i1]       = bfloat(u1a * c1 - u1b * s1);
        x_out[out_base + i1 + 64u] = bfloat(u1b * c1 + u1a * s1);
    }
}

kernel void ink_rope_qk(
    const device bfloat* x_in      [[buffer(0)]],
    const device bfloat* norm_w    [[buffer(1)]],
    device bfloat* x_out           [[buffer(2)]],
    constant InkRopeParams& params [[buffer(3)]],
    uint3 tg_pos                   [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid             [[threadgroups_per_grid]],
    uint3 tg_size                  [[threads_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]
) {
    rope_qk_core(x_in, norm_w, x_out, params, tg_pos, tgs_per_grid, tg_size, lane, sg);
}

kernel void ink_rope_inplace(
    device bfloat* x_inout         [[buffer(0)]],
    const device bfloat* norm_w    [[buffer(1)]],
    constant InkRopeParams& params [[buffer(2)]],
    uint3 tg_pos                   [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid             [[threadgroups_per_grid]],
    uint3 tg_size                  [[threads_per_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]]
) {
    rope_qk_core(x_inout, norm_w, x_inout, params, tg_pos, tgs_per_grid, tg_size, lane, sg);
}

typedef struct {
    u32_t rows;        // e.g. 8
    u32_t dim;         // e.g. 9216 (if 0, rows is treated as total element count)
    u32_t gate_stride; // 0 or dim if separate gate & up buffers; 2*dim if interleaved/stacked
    u32_t up_offset;   // 0 if separate up buffer; dim if gate & up share one [rows, 2*dim] buffer
} InkSwigluParams;

inline void swiglu_bf16_core(
    const device bfloat* gate,
    const device bfloat* up,
    device bfloat* out,
    constant InkSwigluParams& params,
    uint3 tg_pos,
    uint3 tgs_per_grid,
    uint3 tid_vec,
    uint3 tg_size
) {
    const uint D = params.dim > 0u ? params.dim : params.rows;
    const uint R = params.dim > 0u ? params.rows : 1u;
    const size_t total = size_t(R) * size_t(D);
    const size_t g_stride = params.gate_stride > 0u ? size_t(params.gate_stride) : size_t(D);

    const size_t start = size_t(tg_pos.x) * size_t(tg_size.x) + size_t(tid_vec.x);
    const size_t step = size_t(tgs_per_grid.x) * size_t(tg_size.x);

    for (size_t idx = start; idx < total; idx += step) {
        const size_t r = idx / size_t(D);
        const size_t c = idx % size_t(D);
        const float gf = float(gate[r * g_stride + c]);
        const float uf = float(up[r * g_stride + size_t(params.up_offset) + c]);
        const float silu_g = gf * safe_sigmoid(gf);
        out[idx] = bfloat(silu_g * uf);
    }
}

kernel void ink_swiglu_bf16(
    const device bfloat* gate        [[buffer(0)]],
    const device bfloat* up          [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant InkSwigluParams& params [[buffer(3)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid               [[threadgroups_per_grid]],
    uint3 tid_vec                    [[thread_position_in_threadgroup]],
    uint3 tg_size                    [[threads_per_threadgroup]]
) {
    swiglu_bf16_core(gate, up, out, params, tg_pos, tgs_per_grid, tid_vec, tg_size);
}

kernel void ink_swiglu_mul(
    const device bfloat* gate        [[buffer(0)]],
    const device bfloat* up          [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant InkSwigluParams& params [[buffer(3)]],
    uint3 tg_pos                     [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid               [[threadgroups_per_grid]],
    uint3 tid_vec                    [[thread_position_in_threadgroup]],
    uint3 tg_size                    [[threads_per_threadgroup]]
) {
    swiglu_bf16_core(gate, up, out, params, tg_pos, tgs_per_grid, tid_vec, tg_size);
}

// Residual add & DSpark block embedding helpers
kernel void ink_residual_add_bf16(
    const device bfloat* a     [[buffer(0)]],
    const device bfloat* b     [[buffer(1)]],
    device bfloat* out         [[buffer(2)]],
    constant uint32_t& n_elems [[buffer(3)]],
    uint3 gid                  [[thread_position_in_grid]],
    uint3 tgs_per_grid         [[threadgroups_per_grid]],
    uint3 tg_size              [[threads_per_threadgroup]]
) {
    const uint step = tgs_per_grid.x * tg_size.x;
    for (uint i = gid.x; i < n_elems; i += step) {
        out[i] = a[i] + b[i];
    }
}

typedef struct {
    u32_t block_size; // 8 (row 0 = normalized anchor embedding, rows 1..7 = mask_embed)
    u32_t hidden;     // 2304
    f32_t eps;        // 1e-6
    u32_t _pad;
} InkDsparkEmbedParams;

kernel void ink_dspark_embed_block(
    const device int32_t* anchor_tok       [[buffer(0)]], // [1]
    const device uint32_t* embed_w         [[buffer(1)]], // [201024, 576]
    const device bfloat* embed_scales      [[buffer(2)]], // [201024, 36]
    const device bfloat* embed_biases      [[buffer(3)]], // [201024, 36]
    const device bfloat* embed_norm_w      [[buffer(4)]], // [2304]
    const device bfloat* mask_embed        [[buffer(5)]], // [2304]
    device bfloat* out_block_h             [[buffer(6)]], // [block_size=8, 2304]
    constant InkDsparkEmbedParams& params  [[buffer(7)]],
    uint3 tg_pos                           [[threadgroup_position_in_grid]],
    uint3 tid_vec                          [[thread_position_in_threadgroup]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.block_size) return;

    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint H = params.hidden;

    if (row > 0u) {
        for (uint c = tid; c < H; c += nt) {
            out_block_h[size_t(row) * size_t(H) + c] = mask_embed[c];
        }
        return;
    }

    const uint nsg = (nt + 31u) >> 5;
    const uint tok = uint(anchor_tok[0]);
    const size_t w_base = size_t(tok) * size_t(H >> 2);
    const size_t sb_base = size_t(tok) * size_t(H >> 6);
    threadgroup float s_red[32];

    float sum_sq = 0.0f;
    for (uint c = tid; c < H; c += nt) {
        const uint32_t packed = embed_w[w_base + (c >> 2)];
        const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
        const uint g = c >> 6;
        const float vf = float(bfloat(float(embed_scales[sb_base + g]) * float(code) + float(embed_biases[sb_base + g])));
        sum_sq += vf * vf;
    }
    const float tot_sq = tg_reduce_sum(sum_sq, lane, sg, nsg, s_red);
    const float inv = metal::rsqrt(tot_sq / float(H) + params.eps);
    for (uint c = tid; c < H; c += nt) {
        const uint32_t packed = embed_w[w_base + (c >> 2)];
        const uint32_t code = (packed >> ((c & 3u) * 8u)) & 0xFFu;
        const uint g = c >> 6;
        const bfloat v_bf = bfloat(float(embed_scales[sb_base + g]) * float(code) + float(embed_biases[sb_base + g]));
        out_block_h[c] = bfloat(float(v_bf) * inv) * embed_norm_w[c];
    }
}

typedef struct {
    u32_t rows;          // L_ctx
    u32_t row_elems;     // 1024 (8 * 128)
    u32_t ring_cap;      // 1024 (or 1031)
    u32_t ring_write_pos;// start slot in ring
} InkDsparkKvCopyParams;

kernel void ink_dspark_kv_append(
    const device bfloat* v_ctx              [[buffer(0)]], // [rows, 1024]
    device bfloat* v_ring                   [[buffer(1)]], // [ring_cap, 1024]
    constant InkDsparkKvCopyParams& params  [[buffer(2)]],
    uint2 gid                               [[thread_position_in_grid]]
) {
    if (gid.x >= params.row_elems || gid.y >= params.rows) return;
    const uint slot = (params.ring_write_pos + gid.y) % params.ring_cap;
    v_ring[size_t(slot) * size_t(params.row_elems) + gid.x] =
        v_ctx[size_t(gid.y) * size_t(params.row_elems) + gid.x];
}

typedef struct {
    u32_t block_rows; // 8
    u32_t ctx_total;  // total committed context tokens fed so far
    u32_t ctx_window; // max context tokens attended (e.g. 1023 = sliding_window - 1)
    u32_t ctx_cap;    // ring buffer capacity (e.g. 1024 or 1031)
    f32_t scale;      // 1 / sqrt(128)
    u32_t _pad0;
    u32_t _pad1;
    u32_t _pad2;
} InkDsparkAttnParams;

// Bidirectional Block + Sliding Context Ring Attention for DSpark (Grid: (24, block_rows, 1), TG: (256, 1, 1))
kernel void ink_dspark_attention(
    const device bfloat* q_block           [[buffer(0)]], // [block_rows, 24, 128]
    const device bfloat* k_ctx_ring        [[buffer(1)]], // [ctx_cap, 8, 128]
    const device bfloat* v_ctx_ring        [[buffer(2)]], // [ctx_cap, 8, 128]
    const device bfloat* k_block           [[buffer(3)]], // [block_rows, 8, 128]
    const device bfloat* v_block           [[buffer(4)]], // [block_rows, 8, 128]
    device bfloat* attn_out                [[buffer(5)]], // [block_rows, 3072]
    constant InkDsparkAttnParams& params   [[buffer(6)]],
    uint3 tg_pos                           [[threadgroup_position_in_grid]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint h = tg_pos.x;
    const uint row = tg_pos.y;
    if (h >= 24u || row >= params.block_rows) return;

    const uint nsg = tg_size.x >> 5;
    const uint hk = h / 3u;
    const uint d0 = lane * 4u;

    const float4 qv = float4(as_type<bfloat4>(*(const device uint2*)(q_block + (size_t(row) * 24ul + h) * 128ul + d0)));

    const uint ctx_n = min(params.ctx_total, params.ctx_window);
    const uint ctx_start = params.ctx_total - ctx_n;
    const uint total_keys = ctx_n + params.block_rows;

    float m_sg = -INFINITY;
    float l_sg = 0.0f;
    float4 o_sg = float4(0.0f);

    for (uint ki = sg; ki < total_keys; ki += nsg) {
        float4 kv, vv;
        if (ki < ctx_n) {
            const uint slot = (ctx_start + ki) % params.ctx_cap;
            kv = float4(as_type<bfloat4>(*(const device uint2*)(k_ctx_ring + (size_t(slot) * 8ul + hk) * 128ul + d0)));
            vv = float4(as_type<bfloat4>(*(const device uint2*)(v_ctx_ring + (size_t(slot) * 8ul + hk) * 128ul + d0)));
        } else {
            const uint bk = ki - ctx_n;
            kv = float4(as_type<bfloat4>(*(const device uint2*)(k_block + (size_t(bk) * 8ul + hk) * 128ul + d0)));
            vv = float4(as_type<bfloat4>(*(const device uint2*)(v_block + (size_t(bk) * 8ul + hk) * 128ul + d0)));
        }
        const float s = simd_sum(dot(qv, kv)) * params.scale;
        const float m_new = max(m_sg, s);
        const float alpha = (m_sg == -INFINITY) ? 0.0f : metal::exp(m_sg - m_new);
        const float p = metal::exp(s - m_new);
        l_sg = l_sg * alpha + p;
        o_sg = o_sg * alpha + p * vv;
        m_sg = m_new;
    }

    threadgroup float s_o[32 * 128];
    threadgroup float s_m[32];
    threadgroup float s_l[32];

    *(threadgroup float4*)(s_o + sg * 128u + d0) = o_sg;
    if (lane == 0u) {
        s_m[sg] = m_sg;
        s_l[sg] = l_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_glob = -INFINITY;
        for (uint s = 0; s < nsg; ++s) m_glob = max(m_glob, s_m[s]);
        float l_glob = 0.0f;
        float4 o_glob = float4(0.0f);
        for (uint s = 0; s < nsg; ++s) {
            if (s_m[s] > -INFINITY) {
                const float ws = metal::exp(s_m[s] - m_glob);
                l_glob += s_l[s] * ws;
                o_glob += (*(threadgroup float4*)(s_o + s * 128u + d0)) * ws;
            }
        }
        const bfloat4 res_bf = bfloat4(o_glob / max(l_glob, 1e-20f));
        *(device uint2*)(attn_out + size_t(row) * 3072ul + h * 128u + d0) = as_type<uint2>(res_bf);
    }
}

// ----------------------------------------------------------------------------
// DSpark Markov RNN Greedy Head Kernels (High-Occupancy 64-Core Pipeline +
// Single-Dispatch Fused Fallback)
// ----------------------------------------------------------------------------

typedef struct {
    u32_t step;           // current step 0..6 (or depth 1..7 for ink_dspark_markov_7steps)
    u32_t hidden;         // 2304
    u32_t rank;           // 256
    u32_t draft_vocab;    // 32768 (pruned) or 200058 / 201024 (full)
    u32_t full_vocab;     // 201024 (row stride of base_logits)
    u32_t unpadded_vocab; // 200058
    u32_t rnn_mode;       // 0=bf16, 2=affine_q8_gs64, 3=affine_q4_gs64
    u32_t fold_mode;      // 0=bf16, 2=affine_q8_gs64, 3=affine_q4_gs64
    u32_t use_vocab_map;  // 1 if vocab_map [draft_vocab] maps pruned row -> full token_id, 0 if identity
    u32_t base_is_pruned; // 1 if base_logits has stride draft_vocab, 0 if stride full_vocab
    f32_t softcap;        // 30.0
    u32_t num_score_tgs;  // number of TGs launched in ink_dspark_markov_score_tile
} InkMarkovParams;

// Step 1: Multi-TG rnn_proj ([768, 5120] + bias [768]) reading prev_token directly on GPU!
// Grid: (24, 1, 1), TG: (256, 1, 1) (8 SGs * 4 rows = 32 rows/TG * 24 TGs = 768 rows)
kernel void ink_dspark_markov_rnn(
    const device uint32_t* anchor_tok      [[buffer(0)]], // [1] anchor token for step == 0
    const device uint32_t* draft_tokens    [[buffer(1)]], // [7] reads draft_tokens[step - 1] for step > 0
    const device bfloat* state_bf16        [[buffer(2)]], // [256] (zeroed before step 0, or auto-zeroed when step == 0!)
    const device bfloat* markov_w1         [[buffer(3)]], // [201024, 256] bf16 token embedding
    const device bfloat* draft_hidden      [[buffer(4)]], // [7, 2304] norm(h)[1..7]
    const device bfloat* rows_f            [[buffer(5)]], // [2304] mix_rmsnorm(last_ctx)
    const device void* rnn_w               [[buffer(6)]], // [768, 5120] (bf16 or q8/q4)
    const device bfloat* rnn_scales        [[buffer(7)]], // optional [768, 80] for q8/q4
    const device bfloat* rnn_biases        [[buffer(8)]], // optional [768, 80] for q8/q4
    const device bfloat* rnn_proj_bias     [[buffer(9)]], // [768] bf16 linear bias
    device float* proj_out                 [[buffer(10)]],// [768] f32 output
    constant InkMarkovParams& params       [[buffer(11)]],
    uint3 tg_pos                           [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                     [[threadgroups_per_grid]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    const uint step = params.step;
    const uint prev_tok = (step == 0u) ? anchor_tok[0] : draft_tokens[step - 1u];
    const device bfloat* w1_row = markov_w1 + size_t(prev_tok) * 256ul;
    const device bfloat* dh_row = draft_hidden + size_t(step) * 2304ul;

    const uint nsg = tg_size.x >> 5;
    const uint total_sgs = tgs_per_grid.x * nsg;
    constexpr uint K = 5120u; // 256 + 256 + 2304 + 2304
    constexpr uint N = 768u;

    for (uint n0 = (tg_pos.x * nsg + sg) * 4u; n0 < N; n0 += total_sgs * 4u) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};

        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + lane * 4u;
            float4 xv;
            if (k_col < 256u) {
                xv = (step == 0u)
                    ? float4(0.0f)
                    : float4(as_type<bfloat4>(*(const device uint2*)(state_bf16 + k_col)));
            } else if (k_col < 512u) {
                xv = float4(as_type<bfloat4>(*(const device uint2*)(w1_row + (k_col - 256u))));
            } else if (k_col < 2816u) {
                xv = float4(as_type<bfloat4>(*(const device uint2*)(dh_row + (k_col - 512u))));
            } else {
                xv = float4(as_type<bfloat4>(*(const device uint2*)(rows_f + (k_col - 2816u))));
            }

            if (params.rnn_mode == 0u) {
                const device bfloat* wp = (const device bfloat*)rnn_w;
                #pragma unroll
                for (uint b = 0; b < 4u; ++b) {
                    if (n0 + b < N) {
                        const float4 wv = float4(as_type<bfloat4>(*(const device uint2*)(wp + size_t(n0 + b) * K + k_col)));
                        acc[b] += dot(xv, wv);
                    }
                }
            } else if (params.rnn_mode == 2u) {
                const device uint32_t* wp = (const device uint32_t*)rnn_w;
                const uint w_idx = k_col >> 2;
                const uint grp = k_col >> 6;
                const float xsum = xv.x + xv.y + xv.z + xv.w;
                #pragma unroll
                for (uint b = 0; b < 4u; ++b) {
                    if (n0 + b < N) {
                        const uint32_t pw = wp[size_t(n0 + b) * (K >> 2) + w_idx];
                        const float sc = float(rnn_scales[size_t(n0 + b) * (K >> 6) + grp]);
                        const float bi = float(rnn_biases[size_t(n0 + b) * (K >> 6) + grp]);
                        const float4 c4 = float4(float(pw & 0xFFu), float((pw >> 8) & 0xFFu), float((pw >> 16) & 0xFFu), float(pw >> 24));
                        acc[b] += sc * dot(xv, c4) + bi * xsum;
                    }
                }
            }
        }

        #pragma unroll
        for (uint b = 0; b < 4u; ++b) {
            const float sum = simd_sum(acc[b]);
            if (lane == 0u && (n0 + b) < N) {
                // Match MLX Linear(bf16): bfloat(dot) + bias_bf16 -> float
                const bfloat lin_bf = bfloat(sum) + rnn_proj_bias[n0 + b];
                proj_out[n0 + b] = float(lin_bf);
            }
        }
    }
}

// Step 2: Update RNN state [256] and write latent [256] (Grid: (1, 1, 1), TG: (256, 1, 1))
kernel void ink_dspark_markov_gate(
    const device float* proj_in        [[buffer(0)]], // [768]
    device bfloat* state_inout         [[buffer(1)]], // [256]
    device bfloat* latent_out          [[buffer(2)]], // [256]
    constant InkMarkovParams& params   [[buffer(3)]],
    uint tid                           [[thread_position_in_grid]]
) {
    if (tid >= 256u) return;
    const bfloat prev_s = (params.step == 0u) ? bfloat(0.0f) : state_inout[tid];
    const bfloat gate = bfloat(safe_sigmoid(proj_in[tid]));
    const bfloat kept = gate * prev_s;
    const bfloat cand = bfloat(safe_tanh(proj_in[256u + tid]));
    const bfloat blend = bfloat((1.0f - float(gate)) * float(cand));
    state_inout[tid] = kept + blend;
    latent_out[tid] = bfloat(safe_tanh(proj_in[512u + tid]));
}

// Step 3: Parallel score + per-TG argmax over draft_vocab (Grid: (num_score_tgs, 1, 1), TG: (256, 1, 1))
kernel void ink_dspark_markov_score_tile(
    const device bfloat* latent_in     [[buffer(0)]], // [256]
    const device void* fold_w          [[buffer(1)]], // [draft_vocab, 256] (bf16, q8, or q4)
    const device bfloat* fold_scales   [[buffer(2)]], // optional [draft_vocab, 4]
    const device bfloat* fold_biases   [[buffer(3)]], // optional [draft_vocab, 4]
    const device float* fold_lin_bias  [[buffer(4)]], // [draft_vocab] f32 _fold_bias
    const device bfloat* base_logits   [[buffer(5)]], // [7, full_vocab] or [7, draft_vocab] bf16
    const device uint32_t* vocab_map   [[buffer(6)]], // optional [draft_vocab] -> full token_id
    device float* tg_best_val          [[buffer(7)]], // [num_score_tgs]
    device uint32_t* tg_best_tok       [[buffer(8)]], // [num_score_tgs]
    constant InkMarkovParams& params   [[buffer(9)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                 [[threadgroups_per_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = nt >> 5;

    // Cache latent [256] in registers (both 4-per-lane Q8/BF16 and 8-per-lane Q4 views!)
    const float4 lat0 = float4(as_type<bfloat4>(*(const device uint2*)(latent_in + lane * 4u)));
    const float4 lat1 = float4(as_type<bfloat4>(*(const device uint2*)(latent_in + 128u + lane * 4u)));
    const float lat0_sum = lat0.x + lat0.y + lat0.z + lat0.w;
    const float lat1_sum = lat1.x + lat1.y + lat1.z + lat1.w;
    const uint4 lraw_q4 = *(const device uint4*)(latent_in + lane * 8u);
    const float4 xl_q4 = float4(as_type<bfloat4>(lraw_q4.xy));
    const float4 xh_q4 = float4(as_type<bfloat4>(lraw_q4.zw));
    const float xsum_q4 = (xl_q4.x + xl_q4.y + xl_q4.z + xl_q4.w) + (xh_q4.x + xh_q4.y + xh_q4.z + xh_q4.w);

    const uint DV = params.draft_vocab;
    const uint base_stride = (params.base_is_pruned != 0u) ? DV : params.full_vocab;
    const device bfloat* base_row = base_logits + size_t(params.step) * size_t(base_stride);

    float my_best = -INFINITY;
    uint my_tok = 0xFFFFFFFFu;

    const uint total_sgs = tgs_per_grid.x * nsg;
    for (uint v = tg_pos.x * nsg + sg; v < DV; v += total_sgs) {
        const uint full_tok = (params.use_vocab_map != 0u && vocab_map != nullptr) ? vocab_map[v] : v;
        if (full_tok >= params.unpadded_vocab) continue;

        float acc = 0.0f;
        if (params.fold_mode == 0u) {
            const device bfloat* wp = (const device bfloat*)fold_w + size_t(v) * 256ul;
            const float4 w0 = float4(as_type<bfloat4>(*(const device uint2*)(wp + lane * 4u)));
            const float4 w1 = float4(as_type<bfloat4>(*(const device uint2*)(wp + 128u + lane * 4u)));
            acc = dot(lat0, w0) + dot(lat1, w1);
        } else if (params.fold_mode == 2u) {
            const device uint32_t* wp = (const device uint32_t*)fold_w + size_t(v) * 64ul;
            const device bfloat* sp = fold_scales + size_t(v) * 4ul;
            const device bfloat* bp = fold_biases + size_t(v) * 4ul;
            const uint g0 = lane >> 4;        // 0..1
            const uint g1 = 2u + (lane >> 4); // 2..3
            const uint32_t p0 = wp[lane];
            const uint32_t p1 = wp[32u + lane];
            const float4 c0 = float4(float(p0 & 0xFFu), float((p0 >> 8) & 0xFFu), float((p0 >> 16) & 0xFFu), float(p0 >> 24));
            const float4 c1 = float4(float(p1 & 0xFFu), float((p1 >> 8) & 0xFFu), float((p1 >> 16) & 0xFFu), float(p1 >> 24));
            acc = float(sp[g0]) * dot(lat0, c0) + float(bp[g0]) * lat0_sum
                + float(sp[g1]) * dot(lat1, c1) + float(bp[g1]) * lat1_sum;
        } else if (params.fold_mode == 3u) {
            const device uint32_t* wp = (const device uint32_t*)fold_w + size_t(v) * 32ul;
            const device bfloat* sp = fold_scales + size_t(v) * 4ul;
            const device bfloat* bp = fold_biases + size_t(v) * 4ul;
            const uint32_t pw = wp[lane];
            const uint grp = lane >> 3; // 0..3
            const float sc = float(sp[grp]);
            const float bi = float(bp[grp]);
            const float4 cl = float4(float(pw & 0xFu), float((pw >> 4) & 0xFu), float((pw >> 8) & 0xFu), float((pw >> 12) & 0xFu));
            const float4 ch = float4(float((pw >> 16) & 0xFu), float((pw >> 20) & 0xFu), float((pw >> 24) & 0xFu), float((pw >> 28) & 0xFu));
            acc = sc * (dot(xl_q4, cl) + dot(xh_q4, ch)) + bi * xsum_q4;
        }

        const float dot_sum = simd_sum(acc);
        if (lane == 0u) {
            const float bias_f = float(bfloat(dot_sum)) + fold_lin_bias[v];
            const uint base_idx = (params.base_is_pruned != 0u) ? v : full_tok;
            float logit = float(base_row[base_idx]) + bias_f;
            if (params.softcap > 0.0f) {
                logit = safe_tanh(logit / params.softcap) * params.softcap;
            }
            if (logit > my_best || (logit == my_best && full_tok < my_tok)) {
                my_best = logit;
                my_tok = full_tok;
            }
        }
    }

    threadgroup float s_val[32];
    threadgroup uint s_tok[32];
    if (lane == 0u) {
        s_val[sg] = my_best;
        s_tok[sg] = my_tok;
    } else if (tid < 32u && tid >= nsg) {
        s_val[tid] = -INFINITY;
        s_tok[tid] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = (lane < nsg) ? s_val[lane] : -INFINITY;
        const uint tok = (lane < nsg) ? s_tok[lane] : 0xFFFFFFFFu;
        const float top = simd_max(v);
        const uint win = simd_min((v == top) ? tok : 0xFFFFFFFFu);
        if (lane == 0u) {
            tg_best_val[tg_pos.x] = top;
            tg_best_tok[tg_pos.x] = win;
        }
    }
}

// Step 4: Final argmax reduction writing draft_tokens[step] on GPU! (Grid: (1, 1, 1), TG: (256, 1, 1))
kernel void ink_dspark_markov_select(
    const device float* tg_best_val    [[buffer(0)]],
    const device uint32_t* tg_best_tok [[buffer(1)]],
    device uint32_t* draft_tokens_out  [[buffer(2)]],
    constant InkMarkovParams& params   [[buffer(3)]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const uint nt = tg_size.x;
    const uint nsg = (nt + 31u) >> 5;
    const uint N = params.num_score_tgs;

    float best_v = -INFINITY;
    uint best_t = 0xFFFFFFFFu;
    for (uint i = tid; i < N; i += nt) {
        const float v = tg_best_val[i];
        const uint t = tg_best_tok[i];
        if (v > best_v || (v == best_v && t < best_t)) {
            best_v = v;
            best_t = t;
        }
    }

    const float sg_v = simd_max(best_v);
    const uint sg_t = simd_min((best_v == sg_v) ? best_t : 0xFFFFFFFFu);

    threadgroup float s_v[32];
    threadgroup uint s_t[32];
    if (lane == 0u) {
        s_v[sg] = sg_v;
        s_t[sg] = sg_t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v = (lane < nsg) ? s_v[lane] : -INFINITY;
        const uint t = (lane < nsg) ? s_t[lane] : 0xFFFFFFFFu;
        const float top = simd_max(v);
        const uint win = simd_min((v == top) ? t : 0xFFFFFFFFu);
        if (lane == 0u) {
            draft_tokens_out[params.step] = win;
        }
    }
}

// Single-Dispatch Fused 7-Step Markov Greedy Kernel (Grid: (1, 1, 1), TG: (1024 or 256, 1, 1))
// Runs `params.step` (depth 1..7) sequential RNN steps inside one single threadgroup!
inline void dspark_markov_multistep_tg(
    const uint depth,
    const device uint32_t* anchor_tok,
    const device bfloat* markov_w1,
    const device bfloat* draft_hidden,
    const device bfloat* rows_f,
    const device void* rnn_w,
    const device bfloat* rnn_scales,
    const device bfloat* rnn_biases,
    const device bfloat* rnn_proj_bias,
    const device void* fold_w,
    const device bfloat* fold_scales,
    const device bfloat* fold_biases,
    const device float* fold_lin_bias,
    const device bfloat* base_logits,
    const device uint32_t* vocab_map,
    device uint32_t* draft_tokens_out,
    constant InkMarkovParams& params,
    uint tid,
    uint nt,
    uint lane,
    uint sg,
    threadgroup bfloat* s_state,
    threadgroup bfloat* s_latent,
    threadgroup float* s_proj,
    threadgroup float* s_val,
    threadgroup uint* s_tok,
    threadgroup uint& s_prev_tok
) {
    const uint nsg = nt >> 5;

    for (uint i = tid; i < 256u; i += nt) {
        s_state[i] = bfloat(0.0f);
    }
    if (tid == 0u) {
        s_prev_tok = anchor_tok[0];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint DV = params.draft_vocab;
    const uint base_stride = (params.base_is_pruned != 0u) ? DV : params.full_vocab;

    for (uint step = 0u; step < depth; ++step) {
        const uint prev_tok = s_prev_tok;
        const device bfloat* w1_row = markov_w1 + size_t(prev_tok) * 256ul;
        const device bfloat* dh_row = draft_hidden + size_t(step) * 2304ul;

        // 1) Compute rnn_proj [768, 5120] across nsg simdgroups
        for (uint n0 = sg; n0 < 768u; n0 += nsg) {
            float acc = 0.0f;
            for (uint k_base = 0u; k_base < 5120u; k_base += 128u) {
                const uint k_col = k_base + lane * 4u;
                float4 xv;
                if (k_col < 256u) {
                    xv = float4(s_state[k_col + 0u], s_state[k_col + 1u], s_state[k_col + 2u], s_state[k_col + 3u]);
                } else if (k_col < 512u) {
                    xv = float4(as_type<bfloat4>(*(const device uint2*)(w1_row + (k_col - 256u))));
                } else if (k_col < 2816u) {
                    xv = float4(as_type<bfloat4>(*(const device uint2*)(dh_row + (k_col - 512u))));
                } else {
                    xv = float4(as_type<bfloat4>(*(const device uint2*)(rows_f + (k_col - 2816u))));
                }

                if (params.rnn_mode == 0u) {
                    const float4 wv = float4(as_type<bfloat4>(*(const device uint2*)(((const device bfloat*)rnn_w) + size_t(n0) * 5120ul + k_col)));
                    acc += dot(xv, wv);
                } else if (params.rnn_mode == 2u) {
                    const uint32_t pw = ((const device uint32_t*)rnn_w)[size_t(n0) * 1280ul + (k_col >> 2)];
                    const uint grp = k_col >> 6;
                    const float sc = float(rnn_scales[size_t(n0) * 80ul + grp]);
                    const float bi = float(rnn_biases[size_t(n0) * 80ul + grp]);
                    const float4 c4 = float4(float(pw & 0xFFu), float((pw >> 8) & 0xFFu), float((pw >> 16) & 0xFFu), float(pw >> 24));
                    acc += sc * dot(xv, c4) + bi * (xv.x + xv.y + xv.z + xv.w);
                }
            }
            const float sum = simd_sum(acc);
            if (lane == 0u) {
                s_proj[n0] = float(bfloat(sum) + rnn_proj_bias[n0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) Gate update & latent
        for (uint i = tid; i < 256u; i += nt) {
            const bfloat gate = bfloat(safe_sigmoid(s_proj[i]));
            const bfloat kept = gate * s_state[i];
            const bfloat cand = bfloat(safe_tanh(s_proj[256u + i]));
            s_state[i] = kept + bfloat((1.0f - float(gate)) * float(cand));
            s_latent[i] = bfloat(safe_tanh(s_proj[512u + i]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Score draft_vocab & argmax
        const float4 lat0 = float4(s_latent[lane * 4u + 0u], s_latent[lane * 4u + 1u], s_latent[lane * 4u + 2u], s_latent[lane * 4u + 3u]);
        const float4 lat1 = float4(s_latent[128u + lane * 4u + 0u], s_latent[128u + lane * 4u + 1u], s_latent[128u + lane * 4u + 2u], s_latent[128u + lane * 4u + 3u]);
        const float lsum0 = lat0.x + lat0.y + lat0.z + lat0.w;
        const float lsum1 = lat1.x + lat1.y + lat1.z + lat1.w;
        const device bfloat* base_row = base_logits + size_t(step) * size_t(base_stride);

        float my_best = -INFINITY;
        uint my_tok = 0xFFFFFFFFu;

        for (uint v = sg; v < DV; v += nsg) {
            const uint full_tok = (params.use_vocab_map != 0u && vocab_map != nullptr) ? vocab_map[v] : v;
            if (full_tok >= params.unpadded_vocab) continue;

            float acc = 0.0f;
            if (params.fold_mode == 0u) {
                const device bfloat* wp = (const device bfloat*)fold_w + size_t(v) * 256ul;
                const float4 w0 = float4(as_type<bfloat4>(*(const device uint2*)(wp + lane * 4u)));
                const float4 w1 = float4(as_type<bfloat4>(*(const device uint2*)(wp + 128u + lane * 4u)));
                acc = dot(lat0, w0) + dot(lat1, w1);
            } else if (params.fold_mode == 2u) {
                const device uint32_t* wp = (const device uint32_t*)fold_w + size_t(v) * 64ul;
                const device bfloat* sp = fold_scales + size_t(v) * 4ul;
                const device bfloat* bp = fold_biases + size_t(v) * 4ul;
                const uint g0 = lane >> 4;
                const uint g1 = 2u + (lane >> 4);
                const uint32_t p0 = wp[lane];
                const uint32_t p1 = wp[32u + lane];
                const float4 c0 = float4(float(p0 & 0xFFu), float((p0 >> 8) & 0xFFu), float((p0 >> 16) & 0xFFu), float(p0 >> 24));
                const float4 c1 = float4(float(p1 & 0xFFu), float((p1 >> 8) & 0xFFu), float((p1 >> 16) & 0xFFu), float(p1 >> 24));
                acc = float(sp[g0]) * dot(lat0, c0) + float(bp[g0]) * lsum0
                    + float(sp[g1]) * dot(lat1, c1) + float(bp[g1]) * lsum1;
            }
            const float dsum = simd_sum(acc);
            if (lane == 0u) {
                const float bias_f = float(bfloat(dsum)) + fold_lin_bias[v];
                const uint bidx = (params.base_is_pruned != 0u) ? v : full_tok;
                float logit = float(base_row[bidx]) + bias_f;
                if (params.softcap > 0.0f) {
                    logit = safe_tanh(logit / params.softcap) * params.softcap;
                }
                if (logit > my_best || (logit == my_best && full_tok < my_tok)) {
                    my_best = logit;
                    my_tok = full_tok;
                }
            }
        }

        if (lane == 0u) {
            s_val[sg] = my_best;
            s_tok[sg] = my_tok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float v = (lane < nsg) ? s_val[lane] : -INFINITY;
            const uint t = (lane < nsg) ? s_tok[lane] : 0xFFFFFFFFu;
            const float top = simd_max(v);
            const uint win = simd_min((v == top) ? t : 0xFFFFFFFFu);
            if (lane == 0u) {
                draft_tokens_out[step] = win;
                s_prev_tok = win;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void ink_dspark_markov_7steps(
    const device uint32_t* anchor_tok      [[buffer(0)]],
    const device bfloat* markov_w1         [[buffer(1)]],
    const device bfloat* draft_hidden      [[buffer(2)]],
    const device bfloat* rows_f            [[buffer(3)]],
    const device void* rnn_w               [[buffer(4)]],
    const device bfloat* rnn_scales        [[buffer(5)]],
    const device bfloat* rnn_biases        [[buffer(6)]],
    const device bfloat* rnn_proj_bias     [[buffer(7)]],
    const device void* fold_w              [[buffer(8)]],
    const device bfloat* fold_scales       [[buffer(9)]],
    const device bfloat* fold_biases       [[buffer(10)]],
    const device float* fold_lin_bias      [[buffer(11)]],
    const device bfloat* base_logits       [[buffer(12)]],
    const device uint32_t* vocab_map       [[buffer(13)]],
    device uint32_t* draft_tokens_out      [[buffer(14)]],
    constant InkMarkovParams& params       [[buffer(15)]],
    uint3 tid_vec                          [[thread_position_in_threadgroup]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat s_state[256];
    threadgroup bfloat s_latent[256];
    threadgroup float s_proj[768];
    threadgroup float s_val[32];
    threadgroup uint s_tok[32];
    threadgroup uint s_prev_tok;
    const uint depth = min(max(params.step, 1u), 7u);
    dspark_markov_multistep_tg(
        depth, anchor_tok, markov_w1, draft_hidden, rows_f,
        rnn_w, rnn_scales, rnn_biases, rnn_proj_bias,
        fold_w, fold_scales, fold_biases, fold_lin_bias,
        base_logits, vocab_map, draft_tokens_out, params,
        tid_vec.x, tg_size.x, lane, sg,
        s_state, s_latent, s_proj, s_val, s_tok, s_prev_tok
    );
}

kernel void ink_dspark_markov_step(
    const device uint32_t* anchor_tok      [[buffer(0)]],
    const device bfloat* markov_w1         [[buffer(1)]],
    const device bfloat* draft_hidden      [[buffer(2)]],
    const device bfloat* rows_f            [[buffer(3)]],
    const device void* rnn_w               [[buffer(4)]],
    const device bfloat* rnn_scales        [[buffer(5)]],
    const device bfloat* rnn_biases        [[buffer(6)]],
    const device bfloat* rnn_proj_bias     [[buffer(7)]],
    const device void* fold_w              [[buffer(8)]],
    const device bfloat* fold_scales       [[buffer(9)]],
    const device bfloat* fold_biases       [[buffer(10)]],
    const device float* fold_lin_bias      [[buffer(11)]],
    const device bfloat* base_logits       [[buffer(12)]],
    const device uint32_t* vocab_map       [[buffer(13)]],
    device uint32_t* draft_tokens_out      [[buffer(14)]],
    constant InkMarkovParams& params       [[buffer(15)]],
    uint3 tid_vec                          [[thread_position_in_threadgroup]],
    uint3 tg_size                          [[threads_per_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]],
    uint sg                                [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat s_state[256];
    threadgroup bfloat s_latent[256];
    threadgroup float s_proj[768];
    threadgroup float s_val[32];
    threadgroup uint s_tok[32];
    threadgroup uint s_prev_tok;
    const uint depth = min(max(params.step, 1u), 7u);
    dspark_markov_multistep_tg(
        depth, anchor_tok, markov_w1, draft_hidden, rows_f,
        rnn_w, rnn_scales, rnn_biases, rnn_proj_bias,
        fold_w, fold_scales, fold_biases, fold_lin_bias,
        base_logits, vocab_map, draft_tokens_out, params,
        tid_vec.x, tg_size.x, lane, sg,
        s_state, s_latent, s_proj, s_val, s_tok, s_prev_tok
    );
}

// ============================================================================
// 13. Zero-Encoder-Switch On-GPU Buffer Copy & Tap Helpers
// ============================================================================

kernel void ink_copy_u32(
    const device uint32_t* src [[buffer(0)]],
    device uint32_t* dst       [[buffer(1)]],
    constant uint32_t& count   [[buffer(2)]],
    uint3 gid                  [[thread_position_in_grid]],
    uint3 tgs_per_grid         [[threadgroups_per_grid]],
    uint3 tg_size              [[threads_per_threadgroup]]
) {
    const uint step = tgs_per_grid.x * tg_size.x;
    for (uint i = gid.x; i < count; i += step) {
        dst[i] = src[i];
    }
}

typedef struct {
    u32_t rows;
    u32_t hidden;    // 2304
    u32_t tap_idx;   // 0..3
    u32_t n_taps;    // 4
} InkTapStoreParams;

kernel void ink_store_tap(
    const device bfloat* src            [[buffer(0)]], // [rows, hidden]
    device bfloat* dst_captures         [[buffer(1)]], // [rows, n_taps, hidden]
    constant InkTapStoreParams& params  [[buffer(2)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    if (gid.x >= params.hidden || gid.y >= params.rows) return;
    dst_captures[(size_t(gid.y) * size_t(params.n_taps) + params.tap_idx) * size_t(params.hidden) + gid.x] =
        src[size_t(gid.y) * size_t(params.hidden) + gid.x];
}

typedef struct {
    u32_t rows;
    u32_t cols_a;
    u32_t cols_b;
    u32_t _pad;
} InkConcat2dParams;

kernel void ink_concat_2d_bf16(
    const device bfloat* a              [[buffer(0)]], // [rows, cols_a]
    const device bfloat* b              [[buffer(1)]], // [rows, cols_b]
    device bfloat* out                  [[buffer(2)]], // [rows, cols_a + cols_b]
    constant InkConcat2dParams& params  [[buffer(3)]],
    uint2 gid                           [[thread_position_in_grid]]
) {
    const uint total_c = params.cols_a + params.cols_b;
    if (gid.x >= total_c || gid.y >= params.rows) return;
    const size_t r = size_t(gid.y);
    out[r * size_t(total_c) + gid.x] = (gid.x < params.cols_a)
        ? a[r * size_t(params.cols_a) + gid.x]
        : b[r * size_t(params.cols_b) + (gid.x - params.cols_a)];
}

// ============================================================================
// 14. M5 Ultra 64-Core Fused Super-Kernels (Eliminating ~400 Serial Barriers!)
// ============================================================================

// 14A. 32-Core Parallel Router Logits + 1-Warp Top-8 Selection
kernel void ink_moe_route_logits(
    const device bfloat* x_norm        [[buffer(0)]], // [L, 2304]
    const device float* router_w       [[buffer(1)]], // [128, 2304]
    device float* logits_out           [[buffer(2)]], // [L, 128]
    constant InkMoeParams& params      [[buffer(3)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tg_size                      [[threads_per_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.y;
    const uint nsg = tg_size.x >> 5;
    const uint e = tg_pos.x * nsg + sg;
    if (row >= params.rows || e >= params.n_experts) return;

    const device bfloat* xp = x_norm + size_t(row) * 2304ul;
    const device float* rw = router_w + size_t(e) * 2304ul;
    float acc = 0.0f;
    for (uint d_base = 0u; d_base < 2304u; d_base += 128u) {
        const uint d = d_base + lane * 4u;
        const float4 xv = float4(as_type<bfloat4>(*(const device uint2*)(xp + d)));
        acc += dot(xv, *(const device float4*)(rw + d));
    }
    const float s = simd_sum(acc);
    if (lane == 0u) {
        logits_out[size_t(row) * 128ul + e] = s;
    }
}

// 14A-2. Metal 4 NAX Router Logits (rows > 8, zero SRAM, zero barriers, FP32 weights!)
//        Grid: (4, ceil(rows/32), 1), TG: (64, 1, 1) -> 2 SGs x (16x32) = 32x32 output tile!
kernel void ink_moe_route_logits_nax(
    const device bfloat* x_norm        [[buffer(0)]], // [L, 2304]
    const device float* router_w       [[buffer(1)]], // [128, 2304]
    device float* logits_out           [[buffer(2)]], // [L, 128]
    constant InkMoeParams& params      [[buffer(3)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint M = params.rows;
    const uint n0 = tg_pos.x * 32u;
    const uint m0 = tg_pos.y * 32u + sg * 16u;
    if (n0 >= 128u || m0 >= M) return;

    using dt_bf = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using dt_f  = metal::tensor<device float,  dextents<int, 2>, tensor_inline>;
    dt_bf tA(const_cast<device bfloat*>(x_norm), dextents<int, 2>(2304, int(M)), metal::array<int, 2>{1, 2304});
    dt_f  tB(const_cast<device float*>(router_w), dextents<int, 2>(2304, 128),   metal::array<int, 2>{1, 2304});
    dt_f  tC(logits_out,                          dextents<int, 2>(128, int(M)), metal::array<int, 2>{1, 128});

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a_ref = tA.slice<64, 16>(0, 0);
    auto b_ref = tB.slice<64, 32>(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(a_ref), decltype(b_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const bool full = (m0 + 16u <= M);
    for (int k0 = 0; k0 < 2304; k0 += 64) {
        auto bs = tB.slice<64, 32>(k0, int(n0));
        if (full) {
            auto as = tA.slice<64, 16>(k0, int(m0));
            op.run(as, bs, cT);
        } else {
            auto as = tA.slice(k0, int(m0));
            op.run(as, bs, cT);
        }
    }

    if (full) {
        auto cs = tC.slice<32, 16>(int(n0), int(m0));
        cT.store(cs);
    } else {
        auto cs = tC.slice(int(n0), int(m0));
        cT.store(cs);
    }
}

kernel void ink_moe_route_select(
    const device float* logits_in      [[buffer(0)]], // [L, 128]
    const device float* router_bias    [[buffer(1)]], // [128]
    device uint32_t* topk_idx          [[buffer(2)]], // [L, 8]
    device float* topk_weights         [[buffer(3)]], // [L, 8]
    constant InkMoeParams& params      [[buffer(4)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows || sg > 0u) return;

    const device float* lp = logits_in + size_t(row) * 128ul;
    float sc[4];
    float key[4];
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
        const uint e = lane + 32u * j;
        const float s = safe_sigmoid(lp[e]);
        sc[j] = s;
        key[j] = s + router_bias[e];
    }

    float picked[8];
    uint chosen[8];
    float total = 0.0f;
    for (uint k = 0; k < 8u; ++k) {
        float best = -INFINITY;
        uint bj = 0u;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            if (key[j] > best) {
                best = key[j];
                bj = j;
            }
        }
        const float top = simd_max(best);
        const uint mine = (best == top) ? (lane + 32u * bj) : 0xFFFFFFFFu;
        const uint win = simd_min(mine);
        float s = (lane == (win & 31u)) ? sc[win >> 5] : 0.0f;
        s = simd_sum(s);
        if (lane == (win & 31u)) {
            key[win >> 5] = -INFINITY;
        }
        picked[k] = s;
        chosen[k] = win;
        total += s;
    }

    if (lane == 0u) {
        const float norm = params.route_scale / (total + 1e-20f);
        for (uint k = 0; k < 8u; ++k) {
            topk_idx[row * 8u + k] = chosen[k];
            topk_weights[row * 8u + k] = picked[k] * norm;
        }
    }
}

// 14B. Fused Unlooped Pre-Attention: unit_rms(h) + [boundary store] + attn_res_mix + RMSNorm(q[,k,v])
//      params._pad0: 1 if boundary layer (writes h_n into blocks_buf[n_blocks]), 0 otherwise
//      params._pad1: 1 if layer_idx == 0 (skips attn_res_mix, norms h directly + writes blocks_buf[0]!)
kernel void ink_pre_attn_unlooped(
    const device bfloat* h_in          [[buffer(0)]], // [L, 2304]
    device float* blocks_buf           [[buffer(1)]], // [6, block_stride]
    const device float* query          [[buffer(2)]], // [Q, 2304]
    const device bfloat* norm_q        [[buffer(3)]], // [2304]
    const device bfloat* norm_k        [[buffer(4)]], // [2304] optional
    const device bfloat* norm_v        [[buffer(5)]], // [2304] optional
    device bfloat* xq_out              [[buffer(6)]], // [L, 2304]
    device bfloat* xk_out              [[buffer(7)]], // [L, 2304] optional
    device bfloat* xv_out              [[buffer(8)]], // [L, 2304] optional
    constant InkAttnResParams& params  [[buffer(9)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x; // TG = 256
    const size_t row_off = size_t(row) * 2304ul;
    threadgroup float s_red[32];
    threadgroup float red[24][8];

    float h_reg[9];
    float sq_h = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const float v = float(h_in[row_off + tid + 256u * j]);
        h_reg[j] = v;
        sq_h += v * v;
    }
    const float tot_h = tg_reduce_sum(sq_h, lane, sg, 8u, s_red);
    const float inv_h = metal::rsqrt(tot_h * (1.0f / 2304.0f) + 1e-6f);

    float hn_reg[9];
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        hn_reg[j] = h_reg[j] * inv_h;
    }

    if (params._pad0 != 0u) {
        device float* bdst = blocks_buf + size_t(params.n_blocks) * size_t(params.block_stride) + row_off;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            bdst[tid + 256u * j] = hn_reg[j];
        }
    }

    // Layer 0 fast-path: xq = attn_norm(h_in) (uses inv_h directly!)
    if (params._pad1 != 0u) {
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            xq_out[row_off + c] = bfloat(hn_reg[j] * float(norm_q[c]));
        }
        return;
    }

    const uint NB = params.n_blocks;
    const uint NS = NB + 1u;
    const uint Q = params.n_queries; // 1 or 3

    threadgroup float s_w[3][8];

    // Pass 1: stream blocks_buf & hn_reg -> zero local array stack spill!
    for (uint b = 0u; b < NB; ++b) {
        const device float* bp = blocks_buf + size_t(b) * size_t(params.block_stride) + row_off;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint h = tid + 256u * j;
            const float bv = bp[h];
            d0 += bv * query[h];
            if (Q > 1u) {
                d1 += bv * query[2304u + h];
                d2 += bv * query[4608u + h];
            }
        }
        const float s0 = simd_sum(d0);
        if (lane == 0u) red[b * Q + 0u][sg] = s0;
        if (Q > 1u) {
            const float s1 = simd_sum(d1);
            const float s2 = simd_sum(d2);
            if (lane == 0u) {
                red[b * Q + 1u][sg] = s1;
                red[b * Q + 2u][sg] = s2;
            }
        }
    }
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint h = tid + 256u * j;
            const float bv = hn_reg[j];
            d0 += bv * query[h];
            if (Q > 1u) {
                d1 += bv * query[2304u + h];
                d2 += bv * query[4608u + h];
            }
        }
        const float s0 = simd_sum(d0);
        if (lane == 0u) red[NB * Q + 0u][sg] = s0;
        if (Q > 1u) {
            const float s1 = simd_sum(d1);
            const float s2 = simd_sum(d2);
            if (lane == 0u) {
                red[NB * Q + 1u][sg] = s1;
                red[NB * Q + 2u][sg] = s2;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < Q) {
        const uint qi = tid;
        float m = -INFINITY;
        for (uint n = 0; n < NS; ++n) {
            float t = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) t += red[n * Q + qi][k];
            const float val = t * params.scale;
            s_w[qi][n] = val;
            m = max(m, val);
        }
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {
            const float e = metal::exp(s_w[qi][n] - m);
            s_w[qi][n] = e;
            z += e;
        }
        const float inv_z = 1.0f / z;
        for (uint n = 0; n < NS; ++n) s_w[qi][n] *= inv_z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: stream blocks_buf once into compile-time-indexed mix registers (0 spill!)
    if (Q == 1u) {
        float mix0[9];
        const float wn0 = s_w[0][NB];
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) mix0[j] = wn0 * hn_reg[j];
        for (uint b = 0u; b < NB; ++b) {
            const float wb0 = s_w[0][b];
            const device float* bp = blocks_buf + size_t(b) * size_t(params.block_stride) + row_off;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) mix0[j] += wb0 * bp[tid + 256u * j];
        }
        float m_sq = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) m_sq += mix0[j] * mix0[j];
        const float tot_m = tg_reduce_sum(m_sq, lane, sg, 8u, s_red);
        const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + 1e-6f);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            xq_out[row_off + c] = bfloat(mix0[j] * inv_m * float(norm_q[c]));
        }
    } else {
        float mix0[9], mix1[9], mix2[9];
        const float wn0 = s_w[0][NB], wn1 = s_w[1][NB], wn2 = s_w[2][NB];
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const float hv = hn_reg[j];
            mix0[j] = wn0 * hv;
            mix1[j] = wn1 * hv;
            mix2[j] = wn2 * hv;
        }
        for (uint b = 0u; b < NB; ++b) {
            const float wb0 = s_w[0][b], wb1 = s_w[1][b], wb2 = s_w[2][b];
            const device float* bp = blocks_buf + size_t(b) * size_t(params.block_stride) + row_off;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float bv = bp[tid + 256u * j];
                mix0[j] += wb0 * bv;
                mix1[j] += wb1 * bv;
                mix2[j] += wb2 * bv;
            }
        }
        float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            sq0 += mix0[j] * mix0[j];
            sq1 += mix1[j] * mix1[j];
            sq2 += mix2[j] * mix2[j];
        }
        const float s0 = simd_sum(sq0), s1 = simd_sum(sq1), s2 = simd_sum(sq2);
        if (lane == 0u) {
            s_red[sg] = s0;
            s_red[8u + sg] = s1;
            s_red[16u + sg] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv0 = metal::rsqrt(simd_sum((lane < 8u) ? s_red[lane] : 0.0f) * (1.0f / 2304.0f) + 1e-6f);
        const float inv1 = metal::rsqrt(simd_sum((lane < 8u) ? s_red[8u + lane] : 0.0f) * (1.0f / 2304.0f) + 1e-6f);
        const float inv2 = metal::rsqrt(simd_sum((lane < 8u) ? s_red[16u + lane] : 0.0f) * (1.0f / 2304.0f) + 1e-6f);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint c = tid + 256u * j;
            xq_out[row_off + c] = bfloat(mix0[j] * inv0 * float(norm_q[c]));
            xk_out[row_off + c] = bfloat(mix1[j] * inv1 * float(norm_k[c]));
            xv_out[row_off + c] = bfloat(mix2[j] * inv2 * float(norm_v[c]));
        }
    }
}

// 14C. Fused Loop Gate + Immediate Register RMSNorm -> BF16 (xq, xk, xv or mlp_x)
kernel void ink_loop_gate_norm_bf16(
    const device float* x_in            [[buffer(0)]],
    const device float* messages        [[buffer(1)]],
    const device float* loop_down       [[buffer(2)]],
    const device float* loop_gain_forget[[buffer(3)]],
    const device bfloat* norm_0         [[buffer(4)]],
    const device bfloat* norm_1         [[buffer(5)]],
    const device bfloat* norm_2         [[buffer(6)]],
    device bfloat* out_0                [[buffer(7)]],
    device bfloat* out_1                [[buffer(8)]],
    device bfloat* out_2                [[buffer(9)]],
    constant InkLoopGateParams& params  [[buffer(10)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tgs_per_grid                  [[threadgroups_per_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    uint row = 0u;
    uint m = 0u;
    if (params.count > 1u && tgs_per_grid.y == params.count) {
        row = tg_pos.x;
        m = tg_pos.y;
    } else {
        row = tg_pos.x / params.count;
        m = tg_pos.x % params.count;
    }
    if (row >= params.rows || m >= params.count) return;

    const uint tid = tid_vec.x; // TG = 256
    const uint ctrl = params.ctrl_offset + m;
    const uint msg_slot = params.msg_offset + m;
    const bool in_shared = (params._pad0 == 1u);
    const size_t x_base = in_shared
        ? (size_t(row) * 2304ul)
        : ((size_t(row) * size_t(params.count) + size_t(m)) * 2304ul);
    const size_t msg_base = (size_t(row) * 4ul + size_t(msg_slot)) * 2304ul;
    const size_t out_base = size_t(row) * 2304ul;

    threadgroup float s_ux[2304];
    threadgroup float s_um[2304];
    threadgroup float s_part[4][64];
    threadgroup float s_low[64];

    float x_orig[9];
    float m_orig[9];
    float sq_x = 0.0f;
    float sq_m = 0.0f;

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        const float xv = x_in[x_base + d];
        const float mv = messages[msg_base + d];
        x_orig[j] = xv;
        m_orig[j] = mv;
        sq_x += xv * xv;
        sq_m += mv * mv;
    }

    const float sx_sg = simd_sum(sq_x);
    const float sm_sg = simd_sum(sq_m);
    if (lane == 0u) {
        s_part[0][sg] = sx_sg;
        s_part[1][sg] = sm_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_x = (lane < 8u) ? s_part[0][lane] : 0.0f;
    float tot_m = (lane < 8u) ? s_part[1][lane] : 0.0f;
    tot_x = simd_sum(tot_x);
    tot_m = simd_sum(tot_m);
    const float inv_x = metal::rsqrt(tot_x * (1.0f / 2304.0f) + params.eps);
    const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + params.eps);

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        s_ux[d] = float(bfloat(x_orig[j] * inv_x));
        s_um[d] = float(bfloat(m_orig[j] * inv_m));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint col = tid & 63u;
    const uint k_grp = tid >> 6;
    const uint k_start = k_grp * 576u;
    const uint k_end = k_start + 576u;
    const device float* down_x = loop_down + (size_t(ctrl) * 2ul + 0ul) * 2304ul * 64ul + col;
    const device float* down_m = loop_down + (size_t(ctrl) * 2ul + 1ul) * 2304ul * 64ul + col;

    float acc_x = 0.0f;
    float acc_m = 0.0f;
    for (uint k = k_start; k < k_end; k += 4u) {
        acc_x += s_ux[k + 0u] * down_x[(k + 0u) * 64u]
               + s_ux[k + 1u] * down_x[(k + 1u) * 64u]
               + s_ux[k + 2u] * down_x[(k + 2u) * 64u]
               + s_ux[k + 3u] * down_x[(k + 3u) * 64u];
        acc_m += s_um[k + 0u] * down_m[(k + 0u) * 64u]
               + s_um[k + 1u] * down_m[(k + 1u) * 64u]
               + s_um[k + 2u] * down_m[(k + 2u) * 64u]
               + s_um[k + 3u] * down_m[(k + 3u) * 64u];
    }
    s_part[k_grp][col] = acc_x + acc_m;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u) {
        const float sum64 = s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
        s_low[tid] = float(bfloat(sum64));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* gf_base = loop_gain_forget + size_t(ctrl) * 64ul * 4608ul;
    float g_acc[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float f_acc[9] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (uint r = 0; r < 64u; ++r) {
        const float lv = s_low[r];
        const device float* gf_row = gf_base + size_t(r) * 4608ul;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            g_acc[j] += lv * gf_row[d];
            f_acc[j] += lv * gf_row[2304u + d];
        }
    }

    float gated[9];
    float sq_out = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const float gain = safe_tanh(g_acc[j]);
        const float forget = safe_tanh(f_acc[j]);
        const float gv = (1.0f - forget) * x_orig[j] + gain * m_orig[j];
        gated[j] = gv;
        sq_out += gv * gv;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_out = tg_reduce_sum(sq_out, lane, sg, 8u, s_part[0]);
    const float inv_out = metal::rsqrt(tot_out * (1.0f / 2304.0f) + params.eps);

    const device bfloat* nw = (m == 0u) ? norm_0 : ((m == 1u) ? norm_1 : norm_2);
    device bfloat* od = (m == 0u) ? out_0 : ((m == 1u) ? out_1 : out_2);
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        od[out_base + d] = bfloat(gated[j] * inv_out * float(nw[d]));
    }
}

// 14D. Fused Post-Attention MLP Prep: unit_rms(residual_f32) + attn_res_mix(Q=1) +
//      [unlooped: mlp_norm -> bf16 | looped: mix_f32 + unit_rms(mix, msg[3]) -> ux_out, um_out!]
kernel void ink_mlp_prep_fused(
    const device float* residual_f32   [[buffer(0)]], // [L, 2304]
    const device float* blocks_buf     [[buffer(1)]], // [6, block_stride]
    const device float* query          [[buffer(2)]], // [1, 2304]
    const device bfloat* mlp_norm_w    [[buffer(3)]], // [2304] optional
    device void* out_buf               [[buffer(4)]], // bf16* if _pad0==1, else f32* mix_f32
    const device float* messages_in    [[buffer(5)]], // [L, 4, 2304] optional (for _pad0==0)
    device bfloat* ux_out              [[buffer(6)]], // [1, L, 2304] optional (for _pad0==0)
    device bfloat* um_out              [[buffer(7)]], // [1, L, 2304] optional (for _pad0==0)
    constant InkAttnResParams& params  [[buffer(8)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x; // TG = 256
    const size_t row_off = size_t(row) * 2304ul;
    threadgroup float s_red[32];
    threadgroup float red[8][8];

    float r_reg[9];
    float sq_r = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const float v = residual_f32[row_off + tid + 256u * j];
        r_reg[j] = v;
        sq_r += v * v;
    }
    const float tot_r = tg_reduce_sum(sq_r, lane, sg, 8u, s_red);
    const float inv_r = metal::rsqrt(tot_r * (1.0f / 2304.0f) + 1e-6f);

    const uint NB = params.n_blocks;
    const uint NS = NB + 1u;
    threadgroup float s_w[8];

    // Pass 1: stream blocks_buf & r_reg*inv_r (0 stack spill!)
    for (uint b = 0u; b < NB; ++b) {
        const device float* bp = blocks_buf + size_t(b) * size_t(params.block_stride) + row_off;
        float d = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint h = tid + 256u * j;
            d += bp[h] * query[h];
        }
        const float sv = simd_sum(d);
        if (lane == 0u) red[b][sg] = sv;
    }
    {
        float d = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint h = tid + 256u * j;
            d += (r_reg[j] * inv_r) * query[h];
        }
        const float sv = simd_sum(d);
        if (lane == 0u) red[NB][sg] = sv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float m = -INFINITY;
        for (uint n = 0; n < NS; ++n) {
            float t = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) t += red[n][k];
            const float val = t * params.scale;
            s_w[n] = val;
            m = max(m, val);
        }
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {
            const float e = metal::exp(s_w[n] - m);
            s_w[n] = e;
            z += e;
        }
        const float inv_z = 1.0f / z;
        for (uint n = 0; n < NS; ++n) s_w[n] *= inv_z;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: stream blocks_buf into compile-time-indexed mix_v[9] (0 spill!)
    float mix_v[9];
    const float w_last = s_w[NB] * inv_r;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) mix_v[j] = w_last * r_reg[j];
    for (uint b = 0u; b < NB; ++b) {
        const float wb = s_w[b];
        const device float* bp = blocks_buf + size_t(b) * size_t(params.block_stride) + row_off;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) mix_v[j] += wb * bp[tid + 256u * j];
    }
    float sq_m = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) sq_m += mix_v[j] * mix_v[j];

    if (params._pad0 == 0u) {
        device float* out_f = (device float*)out_buf + row_off;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            out_f[tid + 256u * j] = mix_v[j];
        }
        if (messages_in != nullptr && ux_out != nullptr && um_out != nullptr) {
            const size_t msg_base = (size_t(row) * 4ul + 3ul) * 2304ul;
            float mr[9];
            float sq_msg = 0.0f;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float v = messages_in[msg_base + tid + 256u * j];
                mr[j] = v;
                sq_msg += v * v;
            }
            const float sx = simd_sum(sq_m);
            const float sm = simd_sum(sq_msg);
            if (lane == 0u) {
                s_red[sg] = sx;
                s_red[8u + sg] = sm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float tot_x = simd_sum((lane < 8u) ? s_red[lane] : 0.0f);
            const float tot_msg = simd_sum((lane < 8u) ? s_red[8u + lane] : 0.0f);
            const float inv_x = metal::rsqrt(tot_x * (1.0f / 2304.0f) + 1e-6f);
            const float inv_msg = metal::rsqrt(tot_msg * (1.0f / 2304.0f) + 1e-6f);
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint d = tid + 256u * j;
                ux_out[row_off + d] = bfloat(mix_v[j] * inv_x);
                um_out[row_off + d] = bfloat(mr[j] * inv_msg);
            }
        }
        return;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float tot_m = tg_reduce_sum(sq_m, lane, sg, 8u, s_red);
    const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + 1e-6f);
    device bfloat* out_bf = (device bfloat*)out_buf + row_off;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        out_bf[d] = bfloat(mix_v[j] * inv_m * float(mlp_norm_w[d]));
    }
}

// 14D-2. Super-Fused Looped Pre-Attention:
//        loop_message_mix(4) + unit_rms(h) + [boundary] + attn_input_mix(Q) + loop_gate_prep(3)
//        Replaces 4 serial kernel launches (96 -> 24 dispatches!) with 1 single register-fused launch!
kernel void ink_pre_attn_looped(
    const device bfloat* h_in          [[buffer(0)]], // [L, 2304]
    device float* blocks_buf           [[buffer(1)]], // [6, block_stride]
    const device float* bank_block     [[buffer(2)]], // [L, 2304]
    const device float* bank_partial_n [[buffer(3)]], // [L, 2304]
    const device float* msg_query      [[buffer(4)]], // [4, 2304]
    const device float* attn_query     [[buffer(5)]], // [Q, 2304] (Q=1 sliding, Q=3 full)
    device float* messages_out         [[buffer(6)]], // [L, 4, 2304]
    device float* mix_out              [[buffer(7)]], // [L, Q, 2304]
    device bfloat* ux_out              [[buffer(8)]], // [3, L, 2304]
    device bfloat* um_out              [[buffer(9)]], // [3, L, 2304]
    constant InkAttnResParams& params  [[buffer(10)]],
    uint3 tg_pos                       [[threadgroup_position_in_grid]],
    uint3 tid_vec                      [[thread_position_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    if (row >= params.rows) return;

    const uint tid = tid_vec.x; // TG = 256
    const size_t row_off = size_t(row) * 2304ul;
    threadgroup float s_red[32];
    threadgroup float red[24][8];

    // Part 1: Loop messages [4, 2304] + unit_rms(msg[0..2]) -> um_out[0..2]
    {
        float b0[9], b1[9];
        float m_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float v0 = bank_block[row_off + d];
            const float v1 = bank_partial_n[row_off + d];
            b0[j] = v0;
            b1[j] = v1;
            #pragma unroll
            for (uint qi = 0; qi < 4u; ++qi) {
                const float qv = msg_query[qi * 2304u + d];
                m_acc[0u * 4u + qi] += v0 * qv;
                m_acc[1u * 4u + qi] += v1 * qv;
            }
        }
        #pragma unroll
        for (uint i = 0; i < 8u; ++i) {
            const float sv = simd_sum(m_acc[i]);
            if (lane == 0u) red[i][sg] = sv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mw0[4], mw1[4];
        #pragma unroll
        for (uint qi = 0; qi < 4u; ++qi) {
            float t0 = 0.0f, t1 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) {
                t0 += red[qi][k];
                t1 += red[4u + qi][k];
            }
            t0 *= params.scale;
            t1 *= params.scale;
            const float mx = max(t0, t1);
            const float e0 = metal::exp(t0 - mx);
            const float e1 = metal::exp(t1 - mx);
            const float iz = 1.0f / (e0 + e1);
            mw0[qi] = e0 * iz;
            mw1[qi] = e1 * iz;
        }

        for (uint qi = 0; qi < 4u; ++qi) {
            float mv[9];
            float sq = 0.0f;
            const size_t msg_base = (size_t(row) * 4ul + qi) * 2304ul;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const uint d = tid + 256u * j;
                const float val = mw0[qi] * b0[j] + mw1[qi] * b1[j];
                mv[j] = val;
                messages_out[msg_base + d] = val;
                sq += val * val;
            }
            if (qi < 3u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const float tot = tg_reduce_sum(sq, lane, sg, 8u, s_red);
                const float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
                const size_t um_base = (size_t(qi) * size_t(params.rows) + size_t(row)) * 2304ul;
                #pragma unroll
                for (uint j = 0; j < 9u; ++j) {
                    const uint d = tid + 256u * j;
                    um_out[um_base + d] = bfloat(mv[j] * inv);
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Part 2: unit_rms(h) + [boundary] + attn_input_mix(Q) + unit_rms(mix) -> ux_out[0..2]
    float hn_reg[9];
    {
        float h_reg[9];
        float sq_h = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const float v = float(h_in[row_off + tid + 256u * j]);
            h_reg[j] = v;
            sq_h += v * v;
        }
        const float tot_h = tg_reduce_sum(sq_h, lane, sg, 8u, s_red);
        const float inv_h = metal::rsqrt(tot_h * (1.0f / 2304.0f) + 1e-6f);
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            hn_reg[j] = h_reg[j] * inv_h;
        }
        if (params._pad0 != 0u) {
            device float* bdst = blocks_buf + size_t(params.n_blocks) * size_t(params.block_stride) + row_off;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                bdst[tid + 256u * j] = hn_reg[j];
            }
        }
    }

    const uint NB = params.n_blocks;
    const uint NS = NB + 1u;
    const uint Q = params.n_queries; // 1 or 3
    threadgroup float s_w[3][8];

    // Pass 1: stream blocks_buf & hn_reg (0 local stack spill!)
    for (uint b = 0u; b < NB; ++b) {
        const device float* bp = blocks_buf + size_t(b) * size_t(params.block_stride) + row_off;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float bv = bp[d];
            d0 += bv * attn_query[d];
            if (Q > 1u) {
                d1 += bv * attn_query[2304u + d];
                d2 += bv * attn_query[4608u + d];
            }
        }
        const float s0 = simd_sum(d0);
        if (lane == 0u) red[b * Q + 0u][sg] = s0;
        if (Q > 1u) {
            const float s1 = simd_sum(d1);
            const float s2 = simd_sum(d2);
            if (lane == 0u) {
                red[b * Q + 1u][sg] = s1;
                red[b * Q + 2u][sg] = s2;
            }
        }
    }
    {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float bv = hn_reg[j];
            d0 += bv * attn_query[d];
            if (Q > 1u) {
                d1 += bv * attn_query[2304u + d];
                d2 += bv * attn_query[4608u + d];
            }
        }
        const float s0 = simd_sum(d0);
        if (lane == 0u) red[NB * Q + 0u][sg] = s0;
        if (Q > 1u) {
            const float s1 = simd_sum(d1);
            const float s2 = simd_sum(d2);
            if (lane == 0u) {
                red[NB * Q + 1u][sg] = s1;
                red[NB * Q + 2u][sg] = s2;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < Q) {
        const uint qi = tid;
        float mx = -INFINITY;
        for (uint n = 0; n < NS; ++n) {
            float t = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8u; ++k) t += red[n * Q + qi][k];
            const float val = t * params.scale;
            s_w[qi][n] = val;
            mx = max(mx, val);
        }
        float z = 0.0f;
        for (uint n = 0; n < NS; ++n) {
            const float e = metal::exp(s_w[qi][n] - mx);
            s_w[qi][n] = e;
            z += e;
        }
        const float iz = 1.0f / z;
        for (uint n = 0; n < NS; ++n) s_w[qi][n] *= iz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: stream blocks_buf once into compile-time-indexed mix registers (0 spill!)
    if (Q == 1u) {
        float mix0[9];
        const float wn0 = s_w[0][NB];
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) mix0[j] = wn0 * hn_reg[j];
        for (uint b = 0u; b < NB; ++b) {
            const float wb0 = s_w[0][b];
            const device float* bp = blocks_buf + size_t(b) * size_t(params.block_stride) + row_off;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) mix0[j] += wb0 * bp[tid + 256u * j];
        }
        float sq = 0.0f;
        const size_t mix_base = size_t(row) * 2304ul;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const float val = mix0[j];
            mix_out[mix_base + d] = val;
            sq += val * val;
        }
        const float tot = tg_reduce_sum(sq, lane, sg, 8u, s_red);
        const float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + 1e-6f);
        const size_t u0_b = (0ul * size_t(params.rows) + size_t(row)) * 2304ul;
        const size_t u1_b = (1ul * size_t(params.rows) + size_t(row)) * 2304ul;
        const size_t u2_b = (2ul * size_t(params.rows) + size_t(row)) * 2304ul;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            const bfloat ubf = bfloat(mix0[j] * inv);
            ux_out[u0_b + d] = ubf;
            ux_out[u1_b + d] = ubf;
            ux_out[u2_b + d] = ubf;
        }
    } else {
        float mix0[9], mix1[9], mix2[9];
        const float wn0 = s_w[0][NB], wn1 = s_w[1][NB], wn2 = s_w[2][NB];
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const float hv = hn_reg[j];
            mix0[j] = wn0 * hv;
            mix1[j] = wn1 * hv;
            mix2[j] = wn2 * hv;
        }
        for (uint b = 0u; b < NB; ++b) {
            const float wb0 = s_w[0][b], wb1 = s_w[1][b], wb2 = s_w[2][b];
            const device float* bp = blocks_buf + size_t(b) * size_t(params.block_stride) + row_off;
            #pragma unroll
            for (uint j = 0; j < 9u; ++j) {
                const float bv = bp[tid + 256u * j];
                mix0[j] += wb0 * bv;
                mix1[j] += wb1 * bv;
                mix2[j] += wb2 * bv;
            }
        }
        float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
        const size_t m0_b = (size_t(row) * 3ul + 0ul) * 2304ul;
        const size_t m1_b = (size_t(row) * 3ul + 1ul) * 2304ul;
        const size_t m2_b = (size_t(row) * 3ul + 2ul) * 2304ul;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            mix_out[m0_b + d] = mix0[j]; sq0 += mix0[j] * mix0[j];
            mix_out[m1_b + d] = mix1[j]; sq1 += mix1[j] * mix1[j];
            mix_out[m2_b + d] = mix2[j]; sq2 += mix2[j] * mix2[j];
        }
        const float s0 = simd_sum(sq0), s1 = simd_sum(sq1), s2 = simd_sum(sq2);
        if (lane == 0u) {
            s_red[sg] = s0;
            s_red[8u + sg] = s1;
            s_red[16u + sg] = s2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv0 = metal::rsqrt(simd_sum((lane < 8u) ? s_red[lane] : 0.0f) * (1.0f / 2304.0f) + 1e-6f);
        const float inv1 = metal::rsqrt(simd_sum((lane < 8u) ? s_red[8u + lane] : 0.0f) * (1.0f / 2304.0f) + 1e-6f);
        const float inv2 = metal::rsqrt(simd_sum((lane < 8u) ? s_red[16u + lane] : 0.0f) * (1.0f / 2304.0f) + 1e-6f);
        const size_t u0_b = (0ul * size_t(params.rows) + size_t(row)) * 2304ul;
        const size_t u1_b = (1ul * size_t(params.rows) + size_t(row)) * 2304ul;
        const size_t u2_b = (2ul * size_t(params.rows) + size_t(row)) * 2304ul;
        #pragma unroll
        for (uint j = 0; j < 9u; ++j) {
            const uint d = tid + 256u * j;
            ux_out[u0_b + d] = bfloat(mix0[j] * inv0);
            ux_out[u1_b + d] = bfloat(mix1[j] * inv1);
            ux_out[u2_b + d] = bfloat(mix2[j] * inv2);
        }
    }
}

// 14E. Fused Zero-Spill Multi-Row QKV Q8 GEMV (`rows <= 8`, K = 2304):
//      - variant == 1 (looped sliding): single `in_proj` [8600, 2304], writes q_out [L, 6552], k_out [L, 1024], v_out [L, 1024]
//      - variant == 0 (full attention): separate q_proj [6552], k_proj [1056], v_proj [1056] in 1 launch!
typedef struct {
    u32_t rows;    // 1..8
    u32_t variant; // 1 = looped sliding, 0 = full attention
    u32_t _pad0;
    u32_t _pad1;
} InkFusedQkvGemmParams;

kernel void ink_qmm_qkv_fused(
    const device bfloat* xq               [[buffer(0)]], // [rows, 2304]
    const device bfloat* xk               [[buffer(1)]], // [rows, 2304]
    const device bfloat* xv               [[buffer(2)]], // [rows, 2304]
    const device uint32_t* w_q            [[buffer(3)]], // in_proj or q_proj
    const device bfloat* s_q              [[buffer(4)]],
    const device bfloat* b_q              [[buffer(5)]],
    const device uint32_t* w_k            [[buffer(6)]], // null for looped sliding, k_proj for full
    const device bfloat* s_k              [[buffer(7)]],
    const device bfloat* b_k              [[buffer(8)]],
    const device uint32_t* w_v            [[buffer(9)]], // null for looped sliding, v_proj for full
    const device bfloat* s_v              [[buffer(10)]],
    const device bfloat* b_v              [[buffer(11)]],
    device bfloat* q_out                  [[buffer(12)]],// [rows, 6552]
    device bfloat* k_out                  [[buffer(13)]],// [rows, 1024 or 1056]
    device bfloat* v_out                  [[buffer(14)]],// [rows, 1024 or 1056]
    constant InkFusedQkvGemmParams& params[[buffer(15)]],
    uint3 tg_pos                          [[threadgroup_position_in_grid]],
    uint3 tid_vec                         [[thread_position_in_threadgroup]],
    uint3 tg_size                         [[threads_per_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]],
    uint sg                               [[simdgroup_index_in_threadgroup]]
) {
    const uint M_count = params.rows;
    if (M_count == 0u || M_count > 8u) return;

    const uint tid = tid_vec.x;
    const uint nsg = tg_size.x >> 5;
    const uint sub = lane & 7u;   // 0..7 (16 weights per lane -> 128 weights per step!)
    const uint r_sub = lane >> 3; // 0..3 (4 output cols per SG!)
    const uint vcol = (tg_pos.x * nsg + sg) * 4u + r_sub;

    const device bfloat* x_src = xq;
    const device uint32_t* wp = w_q;
    const device bfloat* sp = s_q;
    const device bfloat* bp = b_q;
    device bfloat* y_dst = q_out;
    uint w_row = 0u;
    uint out_col = 0u;
    uint out_stride = 6552u;
    bool active = true;

    if (params.variant == 1u) {
        if (vcol < 3072u) {
            x_src = xq; w_row = vcol; y_dst = q_out; out_col = vcol; out_stride = 6552u;
        } else if (vcol < 6552u) {
            x_src = xq; w_row = vcol + 2048u; y_dst = q_out; out_col = vcol; out_stride = 6552u;
        } else if (vcol < 7576u) {
            x_src = xk; w_row = vcol - 3480u; y_dst = k_out; out_col = vcol - 6552u; out_stride = 1024u;
        } else if (vcol < 8600u) {
            x_src = xv; w_row = vcol - 3480u; y_dst = v_out; out_col = vcol - 7576u; out_stride = 1024u;
        } else {
            active = false;
        }
    } else if (params.variant == 2u) {
        // DSpark shared-input QKV Q8: q_proj [3072], k_proj [1024], v_proj [1024] (320 TGs, zero straddle!)
        if (vcol < 3072u) {
            x_src = xq; wp = w_q; sp = s_q; bp = b_q; w_row = vcol; y_dst = q_out; out_col = vcol; out_stride = 3072u;
        } else if (vcol < 4096u) {
            x_src = xq; wp = w_k; sp = s_k; bp = b_k; w_row = vcol - 3072u; y_dst = k_out; out_col = vcol - 3072u; out_stride = 1024u;
        } else if (vcol < 5120u) {
            x_src = xq; wp = w_v; sp = s_v; bp = b_v; w_row = vcol - 4096u; y_dst = v_out; out_col = vcol - 4096u; out_stride = 1024u;
        } else {
            active = false;
        }
    } else {
        if (vcol < 6552u) {
            x_src = xq; wp = w_q; sp = s_q; bp = b_q; w_row = vcol; y_dst = q_out; out_col = vcol; out_stride = 6552u;
        } else if (vcol < 7608u) {
            x_src = xk; wp = w_k; sp = s_k; bp = b_k; w_row = vcol - 6552u; y_dst = k_out; out_col = vcol - 6552u; out_stride = 1056u;
        } else if (vcol < 8664u) {
            x_src = xv; wp = w_v; sp = s_v; bp = b_v; w_row = vcol - 7608u; y_dst = v_out; out_col = vcol - 7608u; out_stride = 1056u;
        } else {
            active = false;
        }
    }

    constexpr uint K = 2304u;
    constexpr uint w_stride = K >> 2;  // 576
    constexpr uint sb_stride = K >> 6; // 36

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f, a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;

    // For M_count >= 2, non-straddling TGs broadcast x via SRAM; M_count == 1 runs zero-barrier q8_accum_step!
    const bool uniform_tg = (tg_size.x == 128u) && (M_count >= 2u) && (
        (params.variant == 2u) ? (tg_pos.x < 320u) :
        ((tg_pos.x != 409u) && ((params.variant == 1u) ? (tg_pos.x != 473u && tg_pos.x < 537u) : (tg_pos.x != 475u && tg_pos.x < 541u)))
    );

    threadgroup uint4 sx_u4[128];

    if (uniform_tg) {
        const uint rm_load = tid >> 4;
        const uint ru_load = tid & 15u;
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            sx_u4[tid] = (rm_load < M_count)
                ? *(const device uint4*)(x_src + size_t(rm_load) * K + k_base + ru_load * 8u)
                : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_col = k_base + sub * 16u;
            const uint4 qw = *(const device uint4*)(wp + size_t(w_row) * w_stride + (k_col >> 2));
            const uint grp = k_col >> 6;
            const float sc = float(sp[size_t(w_row) * sb_stride + grp]);
            const float bi = float(bp[size_t(w_row) * sb_stride + grp]);

            #define FQKV_SRAM_ACC(IDX, ACC_V) \
                if (M_count > (IDX)) { \
                    const uint4 u0 = sx_u4[(IDX) * 16u + sub * 2u], u1 = sx_u4[(IDX) * 16u + sub * 2u + 1u]; \
                    ACC_V = q8_accum_step(ACC_V, sc, bi, qw, u0, u1); \
                }
            FQKV_SRAM_ACC(0u, a0)
            FQKV_SRAM_ACC(1u, a1)
            FQKV_SRAM_ACC(2u, a2)
            FQKV_SRAM_ACC(3u, a3)
            FQKV_SRAM_ACC(4u, a4)
            FQKV_SRAM_ACC(5u, a5)
            FQKV_SRAM_ACC(6u, a6)
            FQKV_SRAM_ACC(7u, a7)
            #undef FQKV_SRAM_ACC
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        for (uint k_base = 0u; k_base < K; k_base += 128u) {
            const uint k_col = k_base + sub * 16u;
            uint4 qw = uint4(0u);
            float sc = 0.0f, bi = 0.0f;
            if (active) {
                qw = *(const device uint4*)(wp + size_t(w_row) * w_stride + (k_col >> 2));
                const uint grp = k_col >> 6;
                sc = float(sp[size_t(w_row) * sb_stride + grp]);
                bi = float(bp[size_t(w_row) * sb_stride + grp]);
            }

            #define FQKV_ACC(IDX, ACC_V) \
                if (M_count > (IDX)) { \
                    const device uint4* xp = (const device uint4*)(x_src + size_t(IDX) * K + k_col); \
                    const uint4 u0 = xp[0], u1 = xp[1]; \
                    if (active) ACC_V = q8_accum_step(ACC_V, sc, bi, qw, u0, u1); \
                }
            FQKV_ACC(0u, a0)
            FQKV_ACC(1u, a1)
            FQKV_ACC(2u, a2)
            FQKV_ACC(3u, a3)
            FQKV_ACC(4u, a4)
            FQKV_ACC(5u, a5)
            FQKV_ACC(6u, a6)
            FQKV_ACC(7u, a7)
            #undef FQKV_ACC
        }
    }

    #define FQKV_OUT(IDX, ACC_V) \
        if (M_count > (IDX)) { \
            float sum = ACC_V; \
            sum += simd_shuffle_xor(sum, 1u); \
            sum += simd_shuffle_xor(sum, 2u); \
            sum += simd_shuffle_xor(sum, 4u); \
            if (sub == 0u && active) y_dst[size_t(IDX) * size_t(out_stride) + out_col] = bfloat(sum); \
        }
    FQKV_OUT(0u, a0)
    FQKV_OUT(1u, a1)
    FQKV_OUT(2u, a2)
    FQKV_OUT(3u, a3)
    FQKV_OUT(4u, a4)
    FQKV_OUT(5u, a5)
    FQKV_OUT(6u, a6)
    FQKV_OUT(7u, a7)
    #undef FQKV_OUT
}

// 14F. Fused Dual K+V Causal Conv (`rows <= 16`, C = 1024):
//      Grid: (8, 1, 1), TG: (256, 1, 1) -> tg 0..3 compute K (bf16), tg 4..7 compute V (f32)!
typedef struct {
    u32_t rows;        // 1..16
    u32_t is_dynamic;  // 0 = short_conv, 1 = dynamic_conv
    u32_t save_window; // 1 for verify rollback
    u32_t in_stride;   // 8600 (unlooped sliding), 1024 (looped sliding), or 1056 (full)
    u32_t k_in_offset; // 3072 (unlooped sliding) or 0
    u32_t v_in_offset; // 4096 (unlooped sliding) or 0
    f32_t scale;       // 1/sqrt(5) or 1/3
    u32_t _pad;
} InkDualKvConvParams;

kernel void ink_kv_conv_fused(
    const device bfloat* k_in             [[buffer(0)]],
    const device bfloat* v_in             [[buffer(1)]],
    const device bfloat* k_w              [[buffer(2)]],
    const device bfloat* v_w              [[buffer(3)]],
    device float* k_state                 [[buffer(4)]],
    device float* v_state                 [[buffer(5)]],
    device bfloat* k_out_bf16             [[buffer(6)]],
    device float* v_out_f32               [[buffer(7)]],
    device float* k_verify_win            [[buffer(8)]],
    device float* v_verify_win            [[buffer(9)]],
    constant InkDualKvConvParams& params  [[buffer(10)]],
    uint3 tg_pos                          [[threadgroup_position_in_grid]],
    uint3 tid_vec                         [[thread_position_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    const bool is_v = (tg_pos.x >= 4u);
    const uint c = (is_v ? (tg_pos.x - 4u) : tg_pos.x) * 256u + tid_vec.x;
    if (c >= 1024u || params.rows == 0u) return;

    const device bfloat* xin = is_v ? v_in : k_in;
    const device bfloat* cw = is_v ? v_w : k_w;
    device float* st = is_v ? v_state : k_state;
    device float* vwin = is_v ? v_verify_win : k_verify_win;
    const uint in_off = is_v ? params.v_in_offset : params.k_in_offset;

    float w0 = st[0ul * 1024ul + c];
    float w1 = st[1ul * 1024ul + c];
    float w2 = st[2ul * 1024ul + c];

    if (params.save_window != 0u && vwin != nullptr) {
        vwin[0ul * 1024ul + c] = w0;
        vwin[1ul * 1024ul + c] = w1;
        vwin[2ul * 1024ul + c] = w2;
    }

    if (params.is_dynamic == 0u) {
        const float tap0 = float(cw[c * 4u + 0u]);
        const float tap1 = float(cw[c * 4u + 1u]);
        const float tap2 = float(cw[c * 4u + 2u]);
        const float tap3 = float(cw[c * 4u + 3u]);

        for (uint t = 0u; t < params.rows; ++t) {
            const float own = float(xin[size_t(t) * size_t(params.in_stride) + in_off + c]);
            if (params.save_window != 0u && vwin != nullptr) {
                vwin[size_t(t + 3u) * 1024ul + c] = own;
            }
            float acc = tap0 * w0;
            acc = acc + (tap1 * w1);
            acc = acc + (tap2 * w2);
            acc = acc + (tap3 * own);
            const bfloat v_bf = bfloat((float(bfloat(acc)) + own) * params.scale);
            if (is_v) {
                v_out_f32[size_t(t) * 1024ul + c] = float(v_bf);
            } else {
                k_out_bf16[size_t(t) * 1024ul + c] = v_bf;
            }
            w0 = w1; w1 = w2; w2 = own;
        }
    } else {
        const uint head = c >> 7; // c / 128
        const float sw0 = float(cw[0ul * 1024ul + c]);
        const float sw1 = float(cw[1ul * 1024ul + c]);
        const float sw2 = float(cw[2ul * 1024ul + c]);
        const float sw3 = float(cw[3ul * 1024ul + c]);

        for (uint t = 0u; t < params.rows; ++t) {
            const device bfloat* row_ptr = xin + size_t(t) * size_t(params.in_stride);
            const float own = float(row_ptr[c]);
            if (params.save_window != 0u && vwin != nullptr) {
                vwin[size_t(t + 3u) * 1024ul + c] = own;
            }
            const device bfloat* drow = row_ptr + 1024u + head * 4u;
            float acc = own * (sw0 + float(drow[0]));
            acc = acc + (w2 * (sw1 + float(drow[1])));
            acc = acc + (w1 * (sw2 + float(drow[2])));
            acc = acc + (w0 * (sw3 + float(drow[3])));
            const bfloat v_bf = bfloat((acc + own) * params.scale);
            if (is_v) {
                v_out_f32[size_t(t) * 1024ul + c] = float(v_bf);
            } else {
                k_out_bf16[size_t(t) * 1024ul + c] = v_bf;
            }
            w0 = w1; w1 = w2; w2 = own;
        }
    }

    st[0ul * 1024ul + c] = w0;
    st[1ul * 1024ul + c] = w1;
    st[2ul * 1024ul + c] = w2;
}

// 14G. Sliding-Strip Dual K+V Causal Conv (rows > 16, 2-bank race-free, float4 vectorized)
//      Grid: (4, ceil(rows/STRIP), 2) (z=0 K, z=1 V), TG: (64, 1, 1) -> 256 channels/TG!
kernel void ink_dual_kv_conv_strip(
    const device bfloat* k_in             [[buffer(0)]],
    const device bfloat* v_in             [[buffer(1)]],
    const device bfloat* k_w              [[buffer(2)]],
    const device bfloat* v_w              [[buffer(3)]],
    const device float* k_state_in        [[buffer(4)]],
    const device float* v_state_in        [[buffer(5)]],
    device float* k_state_out             [[buffer(6)]],
    device float* v_state_out             [[buffer(7)]],
    device bfloat* k_out_bf16             [[buffer(8)]],
    device float* v_out_f32               [[buffer(9)]],
    constant InkDualKvConvParams& params  [[buffer(10)]],
    uint3 tg_pos                          [[threadgroup_position_in_grid]],
    uint3 tid_vec                         [[thread_position_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    const uint L = params.rows;
    const bool is_v = (tg_pos.z == 1u);
    const uint c0 = (tg_pos.x * 64u + tid_vec.x) * 4u;
    if (c0 >= 1024u || L == 0u) return;

    const uint STRIP = (L <= 512u) ? 32u : 64u;
    const uint r0 = tg_pos.y * STRIP;
    if (r0 >= L) return;
    const uint r_end = min(L, r0 + STRIP);

    const device bfloat* xin = is_v ? v_in : k_in;
    const device bfloat* cw = is_v ? v_w : k_w;
    const device float* st_in = is_v ? v_state_in : k_state_in;
    device float* st_out = is_v ? v_state_out : k_state_out;
    const uint in_off = is_v ? params.v_in_offset : params.k_in_offset;
    const uint stride = params.in_stride;

    auto load_x4 = [&](int r) -> float4 {
        if (r < 0) {
            return *(const device float4*)(st_in + size_t(r + 3) * 1024ul + c0);
        }
        return float4(as_type<bfloat4>(*(const device uint2*)(xin + size_t(r) * size_t(stride) + in_off + c0)));
    };

    float4 w0 = load_x4(int(r0) - 3);
    float4 w1 = load_x4(int(r0) - 2);
    float4 w2 = load_x4(int(r0) - 1);

    if (params.is_dynamic == 0u) {
        const bfloat4 cw0 = as_type<bfloat4>(*(const device uint2*)(cw + (c0 + 0u) * 4u));
        const bfloat4 cw1 = as_type<bfloat4>(*(const device uint2*)(cw + (c0 + 1u) * 4u));
        const bfloat4 cw2 = as_type<bfloat4>(*(const device uint2*)(cw + (c0 + 2u) * 4u));
        const bfloat4 cw3 = as_type<bfloat4>(*(const device uint2*)(cw + (c0 + 3u) * 4u));
        const float4 tap0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
        const float4 tap1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
        const float4 tap2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
        const float4 tap3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

        for (uint r = r0; r < r_end; ++r) {
            const float4 own = float4(as_type<bfloat4>(*(const device uint2*)(xin + size_t(r) * size_t(stride) + in_off + c0)));
            float4 acc = tap0 * w0;
            acc = acc + (tap1 * w1);
            acc = acc + (tap2 * w2);
            acc = acc + (tap3 * own);
            const bfloat4 v_bf = bfloat4((float4(bfloat4(acc)) + own) * params.scale);
            if (is_v) {
                *(device float4*)(v_out_f32 + size_t(r) * 1024ul + c0) = float4(v_bf);
            } else {
                *(device uint2*)(k_out_bf16 + size_t(r) * 1024ul + c0) = as_type<uint2>(v_bf);
            }
            w0 = w1; w1 = w2; w2 = own;
        }
    } else {
        const uint head = c0 >> 7; // c0..c0+3 share the same head (128 % 4 == 0)
        const float4 sw0 = float4(as_type<bfloat4>(*(const device uint2*)(cw + 0ul * 1024ul + c0)));
        const float4 sw1 = float4(as_type<bfloat4>(*(const device uint2*)(cw + 1ul * 1024ul + c0)));
        const float4 sw2 = float4(as_type<bfloat4>(*(const device uint2*)(cw + 2ul * 1024ul + c0)));
        const float4 sw3 = float4(as_type<bfloat4>(*(const device uint2*)(cw + 3ul * 1024ul + c0)));

        for (uint r = r0; r < r_end; ++r) {
            const device bfloat* row_ptr = xin + size_t(r) * size_t(stride);
            const float4 own = float4(as_type<bfloat4>(*(const device uint2*)(row_ptr + c0)));
            const float4 d = float4(as_type<bfloat4>(*(const device uint2*)(row_ptr + 1024u + head * 4u)));
            float4 acc = own * (sw0 + d.x);
            acc = acc + (w2 * (sw1 + d.y));
            acc = acc + (w1 * (sw2 + d.z));
            acc = acc + (w0 * (sw3 + d.w));
            const bfloat4 v_bf = bfloat4((acc + own) * params.scale);
            if (is_v) {
                *(device float4*)(v_out_f32 + size_t(r) * 1024ul + c0) = float4(v_bf);
            } else {
                *(device uint2*)(k_out_bf16 + size_t(r) * 1024ul + c0) = as_type<uint2>(v_bf);
            }
            w0 = w1; w1 = w2; w2 = own;
        }
    }

    if (r_end == L) {
        *(device float4*)(st_out + 0ul * 1024ul + c0) = w0;
        *(device float4*)(st_out + 1ul * 1024ul + c0) = w1;
        *(device float4*)(st_out + 2ul * 1024ul + c0) = w2;
    }
}

// ============================================================================
// 15. M5 Ultra 64-Core Coalesced Loop Gate (Decode/Verify + Tensor-Unit Prefill)
//     & Expert-Bucketed simdgroup_bfloat8x8 MoE Prefill (47x Less DRAM!)
// ============================================================================

// 15A. Loop Gate Prep: unit_rms(x) & unit_rms(msg) -> contiguous [count, rows, 2304] BF16
//      Grid: (rows, count, 1), TG: (256, 1, 1)
kernel void ink_loop_gate_prep(
    const device float* x_in            [[buffer(0)]],
    const device float* messages        [[buffer(1)]],
    device bfloat* ux_out               [[buffer(2)]], // [count, rows, 2304]
    device bfloat* um_out               [[buffer(3)]], // [count, rows, 2304]
    constant InkLoopGateParams& params  [[buffer(4)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    const uint m = tg_pos.y;
    if (row >= params.rows || m >= params.count) return;

    const uint tid = tid_vec.x;
    const uint msg_slot = params.msg_offset + m;
    const bool in_shared = (params._pad0 == 1u);
    const size_t x_base = in_shared
        ? (size_t(row) * 2304ul)
        : ((size_t(row) * size_t(params.count) + size_t(m)) * 2304ul);
    const size_t msg_base = (size_t(row) * 4ul + size_t(msg_slot)) * 2304ul;
    const size_t out_base = (size_t(m) * size_t(params.rows) + size_t(row)) * 2304ul;

    threadgroup float s_red[2][8];
    float xr[9], mr[9];
    float sq_x = 0.0f, sq_m = 0.0f;

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        const float xv = x_in[x_base + d];
        const float mv = messages[msg_base + d];
        xr[j] = xv; mr[j] = mv;
        sq_x += xv * xv; sq_m += mv * mv;
    }

    const float sx = simd_sum(sq_x);
    const float sm = simd_sum(sq_m);
    if (lane == 0u) {
        s_red[0][sg] = sx;
        s_red[1][sg] = sm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_x = simd_sum((lane < 8u) ? s_red[0][lane] : 0.0f);
    const float tot_m = simd_sum((lane < 8u) ? s_red[1][lane] : 0.0f);
    const float inv_x = metal::rsqrt(tot_x * (1.0f / 2304.0f) + params.eps);
    const float inv_m = metal::rsqrt(tot_m * (1.0f / 2304.0f) + params.eps);

    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        ux_out[out_base + d] = bfloat(xr[j] * inv_x);
        um_out[out_base + d] = bfloat(mr[j] * inv_m);
    }
}

// 15B. 64-Core Coalesced Loop Down Projection:
//      - rows <= 8: Grid (16, rows * count, 1), TG (256, 1, 1) -> writes part_out [rows*count, 16, 64] f32
//      - rows >  8: Grid (2, (rows+31)/32, count), TG (128, 1, 1) -> writes low_out [count, rows, 64] bf16 via simdgroup_bfloat8x8!
kernel void ink_loop_gate_down_64core(
    const device bfloat* ux_in          [[buffer(0)]], // [count, rows, 2304]
    const device bfloat* um_in          [[buffer(1)]], // [count, rows, 2304]
    const device float* loop_down       [[buffer(2)]], // [4, 2, 2304, 64]
    device float* part_out              [[buffer(3)]], // [rows*count, 16, 64] (used for rows <= 8)
    device bfloat* low_out              [[buffer(4)]], // [count, rows, 64] (used for rows > 8)
    constant InkLoopGateParams& params  [[buffer(5)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    if (params.rows <= 8u) {
        const uint kx = tg_pos.x; // 0..15 (144 rows of K each)
        const uint rc = tg_pos.y; // 0..rows*count - 1
        if (kx >= 16u || rc >= params.rows * params.count) return;

        const uint m = rc / params.rows;
        const uint row = rc % params.rows;
        const uint ctrl = params.ctrl_offset + m;
        const uint k_tile = kx * 144u;
        const size_t u_base = (size_t(m) * size_t(params.rows) + size_t(row)) * 2304ul + k_tile;

        threadgroup float s_ux[144];
        threadgroup float s_um[144];
        threadgroup float s_part[4][64];

        if (tid < 144u) {
            s_ux[tid] = float(ux_in[u_base + tid]);
            s_um[tid] = float(um_in[u_base + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = tid & 63u;
        const uint sub = tid >> 6; // 0..3 (36 rows each!)
        const uint k_start = sub * 36u;
        const uint k_end = k_start + 36u;
        const device float* dx = loop_down + ((size_t(ctrl) * 2ul + 0ul) * 2304ul + k_tile) * 64ul + col;
        const device float* dm = loop_down + ((size_t(ctrl) * 2ul + 1ul) * 2304ul + k_tile) * 64ul + col;

        float acc = 0.0f;
        for (uint k = k_start; k < k_end; k += 4u) {
            acc += s_ux[k + 0u] * dx[(k + 0u) * 64u] + s_um[k + 0u] * dm[(k + 0u) * 64u]
                 + s_ux[k + 1u] * dx[(k + 1u) * 64u] + s_um[k + 1u] * dm[(k + 1u) * 64u]
                 + s_ux[k + 2u] * dx[(k + 2u) * 64u] + s_um[k + 2u] * dm[(k + 2u) * 64u]
                 + s_ux[k + 3u] * dx[(k + 3u) * 64u] + s_um[k + 3u] * dm[(k + 3u) * 64u];
        }
        s_part[sub][col] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            part_out[(size_t(rc) * 16ul + kx) * 64ul + tid] =
                s_part[0][tid] + s_part[1][tid] + s_part[2][tid] + s_part[3][tid];
        }
        return;
    }

    // Metal 4 NAX Zero-SRAM Prefill (rows > 8): Grid (2, ceil(rows/16), count), TG (32, 1, 1)
    // BM=16, BN=32, BK=64 -> 64 TGs even at count=1, rows=512 (100% 64-core saturation!), 0 SRAM, 0 barriers!
    const uint n0 = tg_pos.x * 32u; // 0 or 32
    const uint m0 = tg_pos.y * 16u;
    const uint m = tg_pos.z;
    const uint M = params.rows;
    if (n0 >= 64u || m0 >= M || m >= params.count || sg > 0u) return;

    const uint ctrl = params.ctrl_offset + m;
    const device bfloat* ux_m = ux_in + size_t(m) * size_t(M) * 2304ul;
    const device bfloat* um_m = um_in + size_t(m) * size_t(M) * 2304ul;
    const device float* dx_base = loop_down + (size_t(ctrl) * 2ul + 0ul) * 2304ul * 64ul;
    const device float* dm_base = loop_down + (size_t(ctrl) * 2ul + 1ul) * 2304ul * 64ul;

    using dt_bf = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using dt_f  = metal::tensor<device float,  dextents<int, 2>, tensor_inline>;
    dt_bf tAx(const_cast<device bfloat*>(ux_m), dextents<int, 2>(2304, int(M)), metal::array<int, 2>{1, 2304});
    dt_bf tAm(const_cast<device bfloat*>(um_m), dextents<int, 2>(2304, int(M)), metal::array<int, 2>{1, 2304});
    dt_f  tBx(const_cast<device float*>(dx_base), dextents<int, 2>(64, 2304),   metal::array<int, 2>{1, 64});
    dt_f  tBm(const_cast<device float*>(dm_base), dextents<int, 2>(64, 2304),   metal::array<int, 2>{1, 64});

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a_ref = tAx.slice<64, 16>(0, 0);
    auto b_ref = tBx.slice<32, 64>(0, 0);
    auto cT = op.get_destination_cooperative_tensor<decltype(a_ref), decltype(b_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    const bool full = (m0 + 16u <= M);
    for (int k0 = 0; k0 < 2304; k0 += 64) {
        auto bx = tBx.slice<32, 64>(int(n0), k0);
        auto bm = tBm.slice<32, 64>(int(n0), k0);
        if (full) {
            auto ax = tAx.slice<64, 16>(k0, int(m0));
            auto am = tAm.slice<64, 16>(k0, int(m0));
            op.run(ax, bx, cT);
            op.run(am, bm, cT);
        } else {
            auto ax = tAx.slice(k0, int(m0));
            auto am = tAm.slice(k0, int(m0));
            op.run(ax, bx, cT);
            op.run(am, bm, cT);
        }
    }

    device bfloat* low_m_out = low_out + size_t(m) * size_t(M) * 64ul;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            const uint gm = m0 + uint(idx[1]);
            const uint gn = n0 + uint(idx[0]);
            if (gm < M) {
                low_m_out[size_t(gm) * 64ul + gn] = bfloat(cT[i]);
            }
        }
    }
}

// 15C. 64-Core Coalesced Loop Up (Gain+Forget) + Gated Mix:
//      - rows <= 8: Grid (36, rows * count, 1), TG (256, 1, 1) -> 64 contiguous cols/TG!
//      - rows >  8: Grid (72, (rows+31)/32, count), TG (64, 1, 1) -> Zero-SRAM Metal 4 NAX!
kernel void ink_loop_gate_up_64core(
    const device float* x_in            [[buffer(0)]],
    const device float* messages        [[buffer(1)]],
    const device float* part_in         [[buffer(2)]], // [rows*count, 16, 64]
    const device bfloat* low_in         [[buffer(3)]], // [count, rows, 64]
    const device float* loop_gain_forget[[buffer(4)]], // [4, 64, 4608]
    device float* gated_out             [[buffer(5)]], // [count, rows, 2304]
    constant InkLoopGateParams& params  [[buffer(6)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint3 tg_size                       [[threads_per_threadgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const bool in_shared = (params._pad0 == 1u);

    if (params.rows <= 8u) {
        const uint dx = tg_pos.x; // 0..35 (64 cols each)
        const uint rc = tg_pos.y; // 0..rows*count - 1
        if (dx >= 36u || rc >= params.rows * params.count) return;

        const uint m = rc / params.rows;
        const uint row = rc % params.rows;
        const uint ctrl = params.ctrl_offset + m;
        const uint msg_slot = params.msg_offset + m;
        const uint col = tid & 63u;
        const uint r_grp = tid >> 6; // 0..3 (16 rank rows each)
        const uint d = dx * 64u + col;

        threadgroup float s_low[64];
        threadgroup float s_g[4][64];
        threadgroup float s_f[4][64];

        if (tid < 64u) {
            float sum16 = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 16u; ++k) {
                sum16 += part_in[(size_t(rc) * 16ul + k) * 64ul + tid];
            }
            s_low[tid] = float(bfloat(sum16));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const device float* gf_base = loop_gain_forget + size_t(ctrl) * 64ul * 4608ul;
        float ga = 0.0f, fa = 0.0f;
        const uint r0 = r_grp * 16u;
        #pragma unroll
        for (uint r = 0; r < 16u; ++r) {
            const float lv = s_low[r0 + r];
            const device float* gf_row = gf_base + size_t(r0 + r) * 4608ul;
            ga += lv * gf_row[d];
            fa += lv * gf_row[2304u + d];
        }
        s_g[r_grp][col] = ga;
        s_f[r_grp][col] = fa;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            const float g_tot = s_g[0][tid] + s_g[1][tid] + s_g[2][tid] + s_g[3][tid];
            const float f_tot = s_f[0][tid] + s_f[1][tid] + s_f[2][tid] + s_f[3][tid];
            const size_t x_base = in_shared
                ? (size_t(row) * 2304ul)
                : ((size_t(row) * size_t(params.count) + size_t(m)) * 2304ul);
            const size_t msg_base = (size_t(row) * 4ul + size_t(msg_slot)) * 2304ul;
            const size_t out_base = (size_t(m) * size_t(params.rows) + size_t(row)) * 2304ul;
            gated_out[out_base + d] = (1.0f - safe_tanh(f_tot)) * x_in[x_base + d] + safe_tanh(g_tot) * messages[msg_base + d];
        }
        return;
    }

    // Metal 4 NAX Zero-SRAM Prefill (rows > 8): Grid (72, ceil(rows/32), count), TG (64, 1, 1)
    // 2 SGs each run 16x32x64 for Gain & Forget (1 single K=64 step, 0 SRAM, 0 barriers!)
    const uint d0 = tg_pos.x * 32u;
    const uint m0 = tg_pos.y * 32u + sg * 16u;
    const uint m = tg_pos.z;
    const uint M = params.rows;
    if (d0 >= 2304u || m0 >= M || m >= params.count || sg >= 2u) return;

    const uint ctrl = params.ctrl_offset + m;
    const uint msg_slot = params.msg_offset + m;
    const device bfloat* low_m = low_in + size_t(m) * size_t(M) * 64ul;
    const device float* gf_base = loop_gain_forget + size_t(ctrl) * 64ul * 4608ul;

    using dt_bf = metal::tensor<device bfloat, dextents<int, 2>, tensor_inline>;
    using dt_f  = metal::tensor<device float,  dextents<int, 2>, tensor_inline>;
    dt_bf tA(const_cast<device bfloat*>(low_m), dextents<int, 2>(64, int(M)), metal::array<int, 2>{1, 64});
    dt_f  tB(const_cast<device float*>(gf_base), dextents<int, 2>(4608, 64),  metal::array<int, 2>{1, 4608});

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 64, false, false, false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    auto a_ref = tA.slice<64, 16>(0, 0);
    auto b_ref = tB.slice<32, 64>(0, 0);
    auto cG = op.get_destination_cooperative_tensor<decltype(a_ref), decltype(b_ref), float>();
    auto cF = op.get_destination_cooperative_tensor<decltype(a_ref), decltype(b_ref), float>();

    auto bg = tB.slice<32, 64>(int(d0), 0);
    auto bf = tB.slice<32, 64>(int(2304u + d0), 0);
    if (m0 + 16u <= M) {
        auto as = tA.slice<64, 16>(0, int(m0));
        op.run(as, bg, cG);
        op.run(as, bf, cF);
    } else {
        auto as = tA.slice(0, int(m0));
        op.run(as, bg, cG);
        op.run(as, bf, cF);
    }

    const size_t out_m_off = size_t(m) * size_t(M) * 2304ul;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            const uint gm = m0 + uint(idx[1]);
            const uint gd = d0 + uint(idx[0]);
            if (gm < M) {
                const size_t x_base = in_shared
                    ? (size_t(gm) * 2304ul)
                    : ((size_t(gm) * size_t(params.count) + size_t(m)) * 2304ul);
                const size_t msg_base = (size_t(gm) * 4ul + size_t(msg_slot)) * 2304ul;
                gated_out[out_m_off + size_t(gm) * 2304ul + gd] =
                    (1.0f - safe_tanh(cF[i])) * x_in[x_base + gd] + safe_tanh(cG[i]) * messages[msg_base + gd];
            }
        }
    }
}

// 15D. SLC-Hot Multi-Output RMSNorm: gated_in [count, rows, 2304] -> out_0, out_1, out_2 [rows, 2304] bf16
//      Grid: (rows, count, 1), TG: (256, 1, 1)
kernel void ink_rms_norm_gated_bf16(
    const device float* gated_in        [[buffer(0)]], // [count, rows, 2304]
    const device bfloat* norm_0         [[buffer(1)]],
    const device bfloat* norm_1         [[buffer(2)]],
    const device bfloat* norm_2         [[buffer(3)]],
    device bfloat* out_0                [[buffer(4)]],
    device bfloat* out_1                [[buffer(5)]],
    device bfloat* out_2                [[buffer(6)]],
    constant InkLoopGateParams& params  [[buffer(7)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint row = tg_pos.x;
    const uint m = tg_pos.y;
    if (row >= params.rows || m >= params.count) return;

    const uint tid = tid_vec.x;
    const size_t in_base = (size_t(m) * size_t(params.rows) + size_t(row)) * 2304ul;
    const size_t out_base = size_t(row) * 2304ul;

    threadgroup float s_red[32];
    float xr[9];
    float sq = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const float v = gated_in[in_base + tid + 256u * j];
        xr[j] = v;
        sq += v * v;
    }
    const float tot = tg_reduce_sum(sq, lane, sg, 8u, s_red);
    const float inv = metal::rsqrt(tot * (1.0f / 2304.0f) + params.eps);

    const device bfloat* nw = (m == 0u) ? norm_0 : ((m == 1u) ? norm_1 : norm_2);
    device bfloat* od = (m == 0u) ? out_0 : ((m == 1u) ? out_1 : out_2);
    #pragma unroll
    for (uint j = 0; j < 9u; ++j) {
        const uint d = tid + 256u * j;
        od[out_base + d] = bfloat(xr[j] * inv * float(nw[d]));
    }
}

// 15E. Single-TG Compact MoE Tile Descriptor Builder (Grid: (1, 1, 1), TG: (256, 1, 1))
//      Supports arbitrary max_batch (up to 2048+) & per-expert BM=32/64.
kernel void ink_moe_build_tiles(
    const device uint32_t* topk_idx     [[buffer(0)]], // [rows * 8]
    device uint32_t* tile_count_out     [[buffer(1)]], // [4] -> [0] = total_tiles
    device uint4* tiles_out             [[buffer(2)]], // [max_tiles] {expert, tile_rmap_base, live_rows, tile_bm}
    device uint32_t* rmap_out           [[buffer(3)]], // [rows * 8] rs indices grouped by expert
    constant InkMoeParams& params       [[buffer(4)]],
    uint3 tid_vec                       [[thread_position_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]],
    uint sg                             [[simdgroup_index_in_threadgroup]]
) {
    const uint tid = tid_vec.x;
    const uint total_rs = params.rows * params.top_k;

    threadgroup atomic_uint s_cnt[128];
    threadgroup atomic_uint s_cur[128];
    threadgroup uint s_warp_rmap[4];
    threadgroup uint s_warp_tile[4];

    if (tid < 128u) {
        atomic_store_explicit(&s_cnt[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rs = tid; rs < total_rs; rs += 256u) {
        const uint e = topk_idx[rs];
        if (e < 128u) {
            atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_cnt = 0u, my_nt = 0u, r_excl = 0u, t_excl = 0u;
    if (tid < 128u) {
        my_cnt = atomic_load_explicit(&s_cnt[tid], memory_order_relaxed);
        my_nt = (my_cnt + 63u) / 64u;
        r_excl = simd_prefix_exclusive_sum(my_cnt);
        const uint r_sum = simd_sum(my_cnt);
        t_excl = simd_prefix_exclusive_sum(my_nt);
        const uint t_sum = simd_sum(my_nt);
        if (lane == 0u) {
            s_warp_rmap[sg] = r_sum;
            s_warp_tile[sg] = t_sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 128u) {
        const uint r_wbase = ((sg > 0u) ? s_warp_rmap[0] : 0u)
                           + ((sg > 1u) ? s_warp_rmap[1] : 0u)
                           + ((sg > 2u) ? s_warp_rmap[2] : 0u);
        const uint t_wbase = ((sg > 0u) ? s_warp_tile[0] : 0u)
                           + ((sg > 1u) ? s_warp_tile[1] : 0u)
                           + ((sg > 2u) ? s_warp_tile[2] : 0u);
        const uint r_off = r_wbase + r_excl;
        const uint t_off = t_wbase + t_excl;
        atomic_store_explicit(&s_cur[tid], r_off, memory_order_relaxed);
        if (tid == 0u) {
            tile_count_out[0] = s_warp_tile[0] + s_warp_tile[1] + s_warp_tile[2] + s_warp_tile[3];
        }
        for (uint t = 0u; t < my_nt; ++t) {
            const uint start = t * 64u;
            const uint live = min(my_cnt - start, 64u);
            tiles_out[t_off + t] = uint4(tid, r_off + start, live, live <= 32u ? 32u : 64u);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rs = tid; rs < total_rs; rs += 256u) {
        const uint e = topk_idx[rs];
        if (e < 128u) {
            const uint dst = atomic_fetch_add_explicit(&s_cur[e], 1u, memory_order_relaxed);
            rmap_out[dst] = rs;
        }
    }
}

// Legacy bucket builder retained so existing unit-test kernel loads keep working if referenced
kernel void ink_moe_build_buckets(
    const device uint32_t* topk_idx     [[buffer(0)]],
    device uint32_t* counts_out         [[buffer(1)]],
    device uint32_t* buckets_out        [[buffer(2)]],
    constant InkMoeParams& params       [[buffer(3)]],
    uint3 tg_pos                        [[threadgroup_position_in_grid]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    const uint e = tg_pos.x;
    if (e >= params.n_experts) return;
    const uint total_rs = params.rows * params.top_k;
    device uint32_t* dst = buckets_out + size_t(e) * 512ul;
    uint count = 0u;
    for (uint base = 0u; base < total_rs; base += 32u) {
        const uint rs = base + lane;
        const bool hit = (rs < total_rs) && (topk_idx[rs] == e);
        const uint pref = simd_prefix_exclusive_sum(hit ? 1u : 0u);
        if (hit && (count + pref) < 512u) dst[count + pref] = rs;
        count += simd_sum(hit ? 1u : 0u);
    }
    if (lane == 0u) counts_out[e] = min(count, 512u);
}

// 15F. Metal 4 NAX Double-Buffered BM=32/64, BN=64, BK=64 MoE W13 + Register-Epilogue Softcap SwiGLU
//      Grid: (36, max_tiles, 1), TG: (128, 1, 1) — Zero As SRAM, Zero Cs SRAM, 1 barrier per BK=64!
kernel void ink_moe_w13_prefill(
    const device bfloat* x_norm          [[buffer(0)]], // [rows, 2304]
    const device uint32_t* tile_count_in [[buffer(1)]], // [4]
    const device uint4* tiles_in         [[buffer(2)]], // [max_tiles]
    const device uint32_t* rmap_in       [[buffer(3)]], // [rows * 8]
    const device uint32_t* w13_weight    [[buffer(4)]],
    const device void* w13_scales        [[buffer(5)]],
    const device bfloat* w13_biases      [[buffer(6)]],
    const device float* w13_global_scale [[buffer(7)]],
    device bfloat* act_out               [[buffer(8)]], // [rows * 8, 1152]
    constant InkMoeParams& params        [[buffer(9)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tid_vec                        [[thread_position_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    if (tg_pos.y >= tile_count_in[0]) return;
    const uint n0 = tg_pos.x * 64u; // 64 w13 rows = 32 gate+up pairs
    const uint p0 = tg_pos.x * 32u;
    if (p0 >= params.inter) return;

    const uint4 tile = tiles_in[tg_pos.y];
    const uint expert_e = tile.x;
    const uint rmap_base = tile.y;
    const uint cnt = tile.z;

    const bool use_bm64 = (tile.w == 64u);
    const bool is_nvfp4 = (params.mode == 4u);
    const uint tid = tid_vec.x;

    constexpr uint BN = 64u, BK = 64u, K = 2304u;
    threadgroup bfloat Ws[2][BN * BK];      // 16 KiB
    threadgroup bfloat2 s_lut_pair[256];    // 1 KiB

    for (uint b = tid; b < 256u; b += 128u) {
        if (is_nvfp4) {
            s_lut_pair[b] = bfloat2(bfloat(k_nvfp4_lut[b & 0xFu]), bfloat(k_nvfp4_lut[b >> 4]));
        } else {
            s_lut_pair[b] = bfloat2(bfloat(float(b & 0xFu)), bfloat(float(b >> 4)));
        }
    }

    bfloat post_s_bf = bfloat(1.0f);
    if (is_nvfp4 && w13_global_scale != nullptr) {
        const float gs = (params._pad0 == 1u)
            ? w13_global_scale[expert_e]
            : (w13_global_scale[expert_e] * (1.0f / 2688.0f));
        post_s_bf = bfloat(gs);
    }

    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = (sg & 1u);
    const uint rn = tid >> 1;
    const uint rk_b = (tid & 1u) << 5;
    const uint gn = n0 + rn;
    const bool w_ok = (gn < 2u * params.inter);
    const size_t erow = size_t(expert_e) * size_t(2u * params.inter) + size_t(gn);

    using ttensor_bf = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    ttensor_bf tB0(Ws[0], dextents<int, 2>(int(BK), int(BN)), metal::array<int, 2>{1, int(BK)});
    ttensor_bf tB1(Ws[1], dextents<int, 2>(int(BK), int(BN)), metal::array<int, 2>{1, int(BK)});

    constexpr auto desc16 = matmul2d_descriptor(
        16, 32, 16, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroup> op16;

    auto aT = op16.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto bs_ref = tB0.slice<16, 32>(0, int(sg_n * 32u));
    auto cT0 = op16.get_destination_cooperative_tensor<decltype(aT), decltype(bs_ref), float>();
    auto cT1 = op16.get_destination_cooperative_tensor<decltype(aT), decltype(bs_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; cT1[i] = 0.0f; }

    const auto a0_coord = aT.get_multidimensional_index(uint16_t(0));
    const uint fk = uint(a0_coord[0]);
    const uint fm = uint(a0_coord[1]);

    const uint r_loc0 = sg_m * (use_bm64 ? 32u : 16u);
    const uint r_loc1 = r_loc0 + 16u;

    const bool ok0a = (r_loc0 + fm < cnt);
    const bool ok0b = (r_loc0 + fm + 8u < cnt);
    const uint rs0a = ok0a ? rmap_in[rmap_base + r_loc0 + fm] : 0u;
    const uint rs0b = ok0b ? rmap_in[rmap_base + r_loc0 + fm + 8u] : 0u;
    const device bfloat* xp0a = x_norm + size_t(rs0a >> 3) * K + fk;
    const device bfloat* xp0b = x_norm + size_t(rs0b >> 3) * K + fk;

    const bool ok1a = use_bm64 && (r_loc1 + fm < cnt);
    const bool ok1b = use_bm64 && (r_loc1 + fm + 8u < cnt);
    const uint rs1a = ok1a ? rmap_in[rmap_base + r_loc1 + fm] : 0u;
    const uint rs1b = ok1b ? rmap_in[rmap_base + r_loc1 + fm + 8u] : 0u;
    const device bfloat* xp1a = x_norm + size_t(rs1a >> 3) * K + fk;
    const device bfloat* xp1b = x_norm + size_t(rs1b >> 3) * K + fk;

    uint4 pf_qw = uint4(0u);
    float pf_sc0 = 0.0f, pf_sc1 = 0.0f, pf_bi = 0.0f;
    auto fetch_w = [&](uint k_step) {
        if (w_ok) {
            pf_qw = *(const device uint4*)(w13_weight + erow * (K >> 3) + ((k_step + rk_b) >> 3));
            if (is_nvfp4) {
                const uint grp0 = (k_step + rk_b) >> 4;
                const device uint8_t* sp_row = (const device uint8_t*)w13_scales + erow * (K >> 4) + grp0;
                pf_sc0 = decode_fp8_e4m3(sp_row[0]);
                pf_sc1 = decode_fp8_e4m3(sp_row[1]);
            } else {
                const uint grp = k_step >> 6;
                pf_sc0 = float(((const device bfloat*)w13_scales)[erow * (K >> 6) + grp]);
                pf_bi = float(w13_biases[erow * (K >> 6) + grp]);
            }
        }
    };
    auto store_w = [&](uint buf_idx) {
        threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Ws[buf_idx] + rn * BK + rk_b);
        if (w_ok) {
            const uint32_t words[4] = { pf_qw.x, pf_qw.y, pf_qw.z, pf_qw.w };
            if (is_nvfp4) {
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    const float sc = (j < 2u) ? pf_sc0 : pf_sc1;
                    b_dst2[j * 4u + 0u] = bfloat2(float2(s_lut_pair[word & 0xFFu]) * sc);
                    b_dst2[j * 4u + 1u] = bfloat2(float2(s_lut_pair[(word >> 8) & 0xFFu]) * sc);
                    b_dst2[j * 4u + 2u] = bfloat2(float2(s_lut_pair[(word >> 16) & 0xFFu]) * sc);
                    b_dst2[j * 4u + 3u] = bfloat2(float2(s_lut_pair[word >> 24]) * sc);
                }
            } else {
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    b_dst2[j * 4u + 0u] = bfloat2(fma(float2(s_lut_pair[word & 0xFFu]), pf_sc0, pf_bi));
                    b_dst2[j * 4u + 1u] = bfloat2(fma(float2(s_lut_pair[(word >> 8) & 0xFFu]), pf_sc0, pf_bi));
                    b_dst2[j * 4u + 2u] = bfloat2(fma(float2(s_lut_pair[(word >> 16) & 0xFFu]), pf_sc0, pf_bi));
                    b_dst2[j * 4u + 3u] = bfloat2(fma(float2(s_lut_pair[word >> 24]), pf_sc0, pf_bi));
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
        }
    };

    // Wait for s_lut_pair init before storing first weight tile
    fetch_w(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store_w(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const uint cur = (k0 >> 6) & 1u;
        if (k0 + BK < K) fetch_w(k0 + BK);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 16u) {
            auto bs = (cur == 0u) ? tB0.slice<16, 32>(int(kk), int(sg_n * 32u))
                                  : tB1.slice<16, 32>(int(kk), int(sg_n * 32u));
            {
                const bfloat4 va = ok0a ? as_type<bfloat4>(*(const device uint2*)(xp0a + k0 + kk)) : bfloat4(bfloat(0.0f));
                const bfloat4 vb = ok0b ? as_type<bfloat4>(*(const device uint2*)(xp0b + k0 + kk)) : bfloat4(bfloat(0.0f));
                aT[0] = va.x; aT[1] = va.y; aT[2] = va.z; aT[3] = va.w;
                aT[4] = vb.x; aT[5] = vb.y; aT[6] = vb.z; aT[7] = vb.w;
                op16.run(aT, bs, cT0);
            }
            if (use_bm64) {
                const bfloat4 va = ok1a ? as_type<bfloat4>(*(const device uint2*)(xp1a + k0 + kk)) : bfloat4(bfloat(0.0f));
                const bfloat4 vb = ok1b ? as_type<bfloat4>(*(const device uint2*)(xp1b + k0 + kk)) : bfloat4(bfloat(0.0f));
                aT[0] = va.x; aT[1] = va.y; aT[2] = va.z; aT[3] = va.w;
                aT[4] = vb.x; aT[5] = vb.y; aT[6] = vb.z; aT[7] = vb.w;
                op16.run(aT, bs, cT1);
            }
        }

        if (k0 + BK < K) {
            store_w(cur ^ 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Direct register-epilogue interleaved soft-capped SwiGLU (0 Cs SRAM!)
    const float inv_gcap = 1.0f / params.gate_cap;
    const float inv_ucap = 1.0f / params.up_cap;
    const uint p_col0 = p0 + sg_n * 16u + (fk >> 1);
    const uint p_col1 = p_col0 + 8u;

    auto softcap_act = [&](float g_raw, float u_raw) -> bfloat {
        const bfloat g_bf = bfloat(g_raw);
        const bfloat u_bf = bfloat(u_raw);
        const float gf = is_nvfp4 ? float(g_bf * post_s_bf) : float(g_bf);
        const float uf = is_nvfp4 ? float(u_bf * post_s_bf) : float(u_bf);
        const float sg_v = safe_tanh(gf * inv_gcap) * params.gate_cap * safe_sigmoid(gf);
        const float su_v = safe_tanh(uf * inv_ucap) * params.up_cap;
        return bfloat(sg_v * su_v);
    };

    auto store_act_tile = [&](thread auto& cT, bool oka, uint rsa, bool okb, uint rsb) {
        if (oka) {
            *(device bfloat2*)(act_out + size_t(rsa) * size_t(params.inter) + p_col0) =
                bfloat2(softcap_act(cT[0], cT[1]), softcap_act(cT[2], cT[3]));
            *(device bfloat2*)(act_out + size_t(rsa) * size_t(params.inter) + p_col1) =
                bfloat2(softcap_act(cT[8], cT[9]), softcap_act(cT[10], cT[11]));
        }
        if (okb) {
            *(device bfloat2*)(act_out + size_t(rsb) * size_t(params.inter) + p_col0) =
                bfloat2(softcap_act(cT[4], cT[5]), softcap_act(cT[6], cT[7]));
            *(device bfloat2*)(act_out + size_t(rsb) * size_t(params.inter) + p_col1) =
                bfloat2(softcap_act(cT[12], cT[13]), softcap_act(cT[14], cT[15]));
        }
    };

    store_act_tile(cT0, ok0a, rs0a, ok0b, rs0b);
    if (use_bm64) store_act_tile(cT1, ok1a, rs1a, ok1b, rs1b);
}

// 15G. Metal 4 NAX Double-Buffered BM=32/64, BN=64, BK=64 MoE W2 Prefill
//      Grid: (36, max_tiles, 1), TG: (128, 1, 1) — Zero As SRAM, Zero Cs SRAM, 1 barrier per BK=64!
kernel void ink_moe_w2_prefill(
    const device bfloat* act_in          [[buffer(0)]], // [rows * 8, 1152]
    const device uint32_t* tile_count_in [[buffer(1)]], // [4]
    const device uint4* tiles_in         [[buffer(2)]], // [max_tiles]
    const device uint32_t* rmap_in       [[buffer(3)]], // [rows * 8]
    const device uint32_t* w2_weight     [[buffer(4)]],
    const device void* w2_scales         [[buffer(5)]],
    const device bfloat* w2_biases       [[buffer(6)]],
    device bfloat* slot_out              [[buffer(7)]], // [rows * 8, 2304]
    constant InkMoeParams& params        [[buffer(8)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tid_vec                        [[thread_position_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]]
) {
    if (tg_pos.y >= tile_count_in[0]) return;
    const uint n0 = tg_pos.x * 64u;
    if (n0 >= params.hidden) return;

    const uint4 tile = tiles_in[tg_pos.y];
    const uint expert_e = tile.x;
    const uint rmap_base = tile.y;
    const uint cnt = tile.z;

    const bool use_bm64 = (tile.w == 64u);
    const bool is_nvfp4 = (params.mode == 4u);
    const uint tid = tid_vec.x;

    constexpr uint BN = 64u, BK = 64u, K = 1152u;
    threadgroup bfloat Ws[2][BN * BK];      // 16 KiB
    threadgroup bfloat2 s_lut_pair[256];    // 1 KiB

    for (uint b = tid; b < 256u; b += 128u) {
        if (is_nvfp4) {
            s_lut_pair[b] = bfloat2(bfloat(k_nvfp4_lut[b & 0xFu]), bfloat(k_nvfp4_lut[b >> 4]));
        } else {
            s_lut_pair[b] = bfloat2(bfloat(float(b & 0xFu)), bfloat(float(b >> 4)));
        }
    }

    const uint sg_m = (sg & 3u) >> 1;
    const uint sg_n = (sg & 1u);
    const uint rn = tid >> 1;
    const uint rk_b = (tid & 1u) << 5;
    const uint gn = n0 + rn;
    const bool w_ok = (gn < params.hidden);
    const size_t erow = size_t(expert_e) * size_t(params.hidden) + size_t(gn);

    using ttensor_bf = metal::tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>;
    ttensor_bf tB0(Ws[0], dextents<int, 2>(int(BK), int(BN)), metal::array<int, 2>{1, int(BK)});
    ttensor_bf tB1(Ws[1], dextents<int, 2>(int(BK), int(BN)), metal::array<int, 2>{1, int(BK)});

    constexpr auto desc16 = matmul2d_descriptor(
        16, 32, 16, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc16, execution_simdgroup> op16;

    auto aT = op16.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto bs_ref = tB0.slice<16, 32>(0, int(sg_n * 32u));
    auto cT0 = op16.get_destination_cooperative_tensor<decltype(aT), decltype(bs_ref), float>();
    auto cT1 = op16.get_destination_cooperative_tensor<decltype(aT), decltype(bs_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT0.get_capacity(); ++i) { cT0[i] = 0.0f; cT1[i] = 0.0f; }

    const auto a0_coord = aT.get_multidimensional_index(uint16_t(0));
    const uint fk = uint(a0_coord[0]);
    const uint fm = uint(a0_coord[1]);

    const uint r_loc0 = sg_m * (use_bm64 ? 32u : 16u);
    const uint r_loc1 = r_loc0 + 16u;

    const bool ok0a = (r_loc0 + fm < cnt);
    const bool ok0b = (r_loc0 + fm + 8u < cnt);
    const uint rs0a = ok0a ? rmap_in[rmap_base + r_loc0 + fm] : 0u;
    const uint rs0b = ok0b ? rmap_in[rmap_base + r_loc0 + fm + 8u] : 0u;
    const device bfloat* ap0a = act_in + size_t(rs0a) * K + fk;
    const device bfloat* ap0b = act_in + size_t(rs0b) * K + fk;

    const bool ok1a = use_bm64 && (r_loc1 + fm < cnt);
    const bool ok1b = use_bm64 && (r_loc1 + fm + 8u < cnt);
    const uint rs1a = ok1a ? rmap_in[rmap_base + r_loc1 + fm] : 0u;
    const uint rs1b = ok1b ? rmap_in[rmap_base + r_loc1 + fm + 8u] : 0u;
    const device bfloat* ap1a = act_in + size_t(rs1a) * K + fk;
    const device bfloat* ap1b = act_in + size_t(rs1b) * K + fk;

    uint4 pf_qw = uint4(0u);
    float pf_sc0 = 0.0f, pf_sc1 = 0.0f, pf_bi = 0.0f;
    auto fetch_w = [&](uint k_step) {
        if (w_ok) {
            pf_qw = *(const device uint4*)(w2_weight + erow * (K >> 3) + ((k_step + rk_b) >> 3));
            if (is_nvfp4) {
                const uint grp0 = (k_step + rk_b) >> 4;
                const device uint8_t* sp_row = (const device uint8_t*)w2_scales + erow * (K >> 4) + grp0;
                pf_sc0 = decode_fp8_e4m3(sp_row[0]);
                pf_sc1 = decode_fp8_e4m3(sp_row[1]);
            } else {
                const uint grp = k_step >> 6;
                pf_sc0 = float(((const device bfloat*)w2_scales)[erow * (K >> 6) + grp]);
                pf_bi = float(w2_biases[erow * (K >> 6) + grp]);
            }
        }
    };
    auto store_w = [&](uint buf_idx) {
        threadgroup bfloat2* b_dst2 = (threadgroup bfloat2*)(Ws[buf_idx] + rn * BK + rk_b);
        if (w_ok) {
            const uint32_t words[4] = { pf_qw.x, pf_qw.y, pf_qw.z, pf_qw.w };
            if (is_nvfp4) {
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    const float sc = (j < 2u) ? pf_sc0 : pf_sc1;
                    b_dst2[j * 4u + 0u] = bfloat2(float2(s_lut_pair[word & 0xFFu]) * sc);
                    b_dst2[j * 4u + 1u] = bfloat2(float2(s_lut_pair[(word >> 8) & 0xFFu]) * sc);
                    b_dst2[j * 4u + 2u] = bfloat2(float2(s_lut_pair[(word >> 16) & 0xFFu]) * sc);
                    b_dst2[j * 4u + 3u] = bfloat2(float2(s_lut_pair[word >> 24]) * sc);
                }
            } else {
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    const uint32_t word = words[j];
                    b_dst2[j * 4u + 0u] = bfloat2(fma(float2(s_lut_pair[word & 0xFFu]), pf_sc0, pf_bi));
                    b_dst2[j * 4u + 1u] = bfloat2(fma(float2(s_lut_pair[(word >> 8) & 0xFFu]), pf_sc0, pf_bi));
                    b_dst2[j * 4u + 2u] = bfloat2(fma(float2(s_lut_pair[(word >> 16) & 0xFFu]), pf_sc0, pf_bi));
                    b_dst2[j * 4u + 3u] = bfloat2(fma(float2(s_lut_pair[word >> 24]), pf_sc0, pf_bi));
                }
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) ((threadgroup uint4*)b_dst2)[j] = uint4(0u);
        }
    };

    fetch_w(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    store_w(0u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < K; k0 += BK) {
        const uint cur = (k0 >> 6) & 1u;
        if (k0 + BK < K) fetch_w(k0 + BK);

        #pragma clang loop unroll(full)
        for (uint kk = 0u; kk < BK; kk += 16u) {
            auto bs = (cur == 0u) ? tB0.slice<16, 32>(int(kk), int(sg_n * 32u))
                                  : tB1.slice<16, 32>(int(kk), int(sg_n * 32u));
            {
                const bfloat4 va = ok0a ? as_type<bfloat4>(*(const device uint2*)(ap0a + k0 + kk)) : bfloat4(bfloat(0.0f));
                const bfloat4 vb = ok0b ? as_type<bfloat4>(*(const device uint2*)(ap0b + k0 + kk)) : bfloat4(bfloat(0.0f));
                aT[0] = va.x; aT[1] = va.y; aT[2] = va.z; aT[3] = va.w;
                aT[4] = vb.x; aT[5] = vb.y; aT[6] = vb.z; aT[7] = vb.w;
                op16.run(aT, bs, cT0);
            }
            if (use_bm64) {
                const bfloat4 va = ok1a ? as_type<bfloat4>(*(const device uint2*)(ap1a + k0 + kk)) : bfloat4(bfloat(0.0f));
                const bfloat4 vb = ok1b ? as_type<bfloat4>(*(const device uint2*)(ap1b + k0 + kk)) : bfloat4(bfloat(0.0f));
                aT[0] = va.x; aT[1] = va.y; aT[2] = va.z; aT[3] = va.w;
                aT[4] = vb.x; aT[5] = vb.y; aT[6] = vb.z; aT[7] = vb.w;
                op16.run(aT, bs, cT1);
            }
        }

        if (k0 + BK < K) {
            store_w(cur ^ 1u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col0 = n0 + sg_n * 32u + fk;
    const uint col1 = col0 + 16u;
    auto store_w2_tile = [&](thread auto& cT, bool oka, uint rsa, bool okb, uint rsb) {
        if (oka) {
            *(device uint2*)(slot_out + size_t(rsa) * size_t(params.hidden) + col0) =
                as_type<uint2>(bfloat4(bfloat(cT[0]), bfloat(cT[1]), bfloat(cT[2]), bfloat(cT[3])));
            *(device uint2*)(slot_out + size_t(rsa) * size_t(params.hidden) + col1) =
                as_type<uint2>(bfloat4(bfloat(cT[8]), bfloat(cT[9]), bfloat(cT[10]), bfloat(cT[11])));
        }
        if (okb) {
            *(device uint2*)(slot_out + size_t(rsb) * size_t(params.hidden) + col0) =
                as_type<uint2>(bfloat4(bfloat(cT[4]), bfloat(cT[5]), bfloat(cT[6]), bfloat(cT[7])));
            *(device uint2*)(slot_out + size_t(rsb) * size_t(params.hidden) + col1) =
                as_type<uint2>(bfloat4(bfloat(cT[12]), bfloat(cT[13]), bfloat(cT[14]), bfloat(cT[15])));
        }
    };

    store_w2_tile(cT0, ok0a, rs0a, ok0b, rs0b);
    if (use_bm64) store_w2_tile(cT1, ok1a, rs1a, ok1b, rs1b);
}

// 15I. Fused DSpark Gate + Up Q8 GEMV + SwiGLU (rows = 8, inter = 9216, K = 2304):
//      Grid: (576, 1, 1), TG: (128, 1, 1) -> reads dspark_norm ONCE & skips 2x147KB DRAM round-trips!
kernel void ink_dspark_mlp_fused(
    const device bfloat* x_norm     [[buffer(0)]], // [8, 2304]
    const device uint32_t* w_gate   [[buffer(1)]], // [9216, 576]
    const device bfloat* s_gate     [[buffer(2)]], // [9216, 36]
    const device bfloat* b_gate     [[buffer(3)]], // [9216, 36]
    const device uint32_t* w_up     [[buffer(4)]], // [9216, 576]
    const device bfloat* s_up       [[buffer(5)]], // [9216, 36]
    const device bfloat* b_up       [[buffer(6)]], // [9216, 36]
    device bfloat* swiglu_out       [[buffer(7)]], // [8, 9216]
    constant uint32_t& rows         [[buffer(8)]],
    uint3 tg_pos                    [[threadgroup_position_in_grid]],
    uint3 tid_vec                   [[thread_position_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]]
) {
    const uint M = rows;
    if (M == 0u || M > 8u) return;

    const uint tid = tid_vec.x;
    const uint sub = lane & 7u;
    const uint r_sub = lane >> 3;
    const uint col = (tg_pos.x * 4u + sg) * 4u + r_sub;
    const bool active = (col < 9216u);

    constexpr uint K = 2304u;
    constexpr uint w_stride = K >> 2;  // 576
    constexpr uint sb_stride = K >> 6; // 36

    threadgroup uint4 sx_u4[128];
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f, g4 = 0.f, g5 = 0.f, g6 = 0.f, g7 = 0.f;
    float u0_a = 0.f, u1_a = 0.f, u2_a = 0.f, u3_a = 0.f, u4_a = 0.f, u5_a = 0.f, u6_a = 0.f, u7_a = 0.f;

    const uint rm_load = tid >> 4;
    const uint ru_load = tid & 15u;

    for (uint k_base = 0u; k_base < K; k_base += 128u) {
        sx_u4[tid] = (rm_load < M)
            ? *(const device uint4*)(x_norm + size_t(rm_load) * K + k_base + ru_load * 8u)
            : uint4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 qwg = uint4(0u), qwu = uint4(0u);
        float scg = 0.0f, big = 0.0f, scu = 0.0f, biu = 0.0f;
        if (active) {
            const uint k_col = k_base + sub * 16u;
            const uint w_idx = k_col >> 2;
            const uint grp = k_col >> 6;
            qwg = *(const device uint4*)(w_gate + size_t(col) * w_stride + w_idx);
            scg = float(s_gate[size_t(col) * sb_stride + grp]);
            big = float(b_gate[size_t(col) * sb_stride + grp]);
            qwu = *(const device uint4*)(w_up + size_t(col) * w_stride + w_idx);
            scu = float(s_up[size_t(col) * sb_stride + grp]);
            biu = float(b_up[size_t(col) * sb_stride + grp]);
        }

        #define DSP_MLP_ACC(IDX, GV, UV) \
            if (M > (IDX)) { \
                const uint4 xu0 = sx_u4[(IDX) * 16u + sub * 2u], xu1 = sx_u4[(IDX) * 16u + sub * 2u + 1u]; \
                if (active) { \
                    GV = q8_accum_step(GV, scg, big, qwg, xu0, xu1); \
                    UV = q8_accum_step(UV, scu, biu, qwu, xu0, xu1); \
                } \
            }
        DSP_MLP_ACC(0u, g0, u0_a)
        DSP_MLP_ACC(1u, g1, u1_a)
        DSP_MLP_ACC(2u, g2, u2_a)
        DSP_MLP_ACC(3u, g3, u3_a)
        DSP_MLP_ACC(4u, g4, u4_a)
        DSP_MLP_ACC(5u, g5, u5_a)
        DSP_MLP_ACC(6u, g6, u6_a)
        DSP_MLP_ACC(7u, g7, u7_a)
        #undef DSP_MLP_ACC
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #define DSP_MLP_OUT(IDX, GV, UV) \
        if (M > (IDX)) { \
            float gs = GV, us = UV; \
            gs += simd_shuffle_xor(gs, 1u); gs += simd_shuffle_xor(gs, 2u); gs += simd_shuffle_xor(gs, 4u); \
            us += simd_shuffle_xor(us, 1u); us += simd_shuffle_xor(us, 2u); us += simd_shuffle_xor(us, 4u); \
            if (sub == 0u && active) { \
                const float gf = float(bfloat(gs)); \
                const float uf = float(bfloat(us)); \
                swiglu_out[size_t(IDX) * 9216ul + col] = bfloat((gf * safe_sigmoid(gf)) * uf); \
            } \
        }
    DSP_MLP_OUT(0u, g0, u0_a)
    DSP_MLP_OUT(1u, g1, u1_a)
    DSP_MLP_OUT(2u, g2, u2_a)
    DSP_MLP_OUT(3u, g3, u3_a)
    DSP_MLP_OUT(4u, g4, u4_a)
    DSP_MLP_OUT(5u, g5, u5_a)
    DSP_MLP_OUT(6u, g6, u6_a)
    DSP_MLP_OUT(7u, g7, u7_a)
    #undef DSP_MLP_OUT
}

// 15H. Exact k=0..7 Weighted Sum of MoE Slot Outputs (Grid: (9, rows, 1), TG: (256, 1, 1))
kernel void ink_moe_sum_slots(
    const device bfloat* slot_in         [[buffer(0)]], // [rows * 8, 2304]
    const device uint32_t* topk_idx      [[buffer(1)]], // [rows * 8]
    const device float* topk_weights     [[buffer(2)]], // [rows * 8]
    const device float* w2_global_scale  [[buffer(3)]], // [128]
    device float* mlp_out_f32            [[buffer(4)]], // [rows, 2304]
    constant InkMoeParams& params        [[buffer(5)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tid_vec                        [[thread_position_in_threadgroup]]
) {
    const uint row = tg_pos.y;
    const uint col = tg_pos.x * 256u + tid_vec.x;
    if (row >= params.rows || col >= params.hidden) return;

    float sum = 0.0f;
    #pragma unroll
    for (uint k = 0; k < 8u; ++k) {
        const uint rs = row * 8u + k;
        const uint32_t expert_e = topk_idx[rs];
        float post_s = 1.0f;
        if (params.mode == 4u && w2_global_scale != nullptr) {
            post_s = (params._pad0 == 1u) ? w2_global_scale[expert_e] : (w2_global_scale[expert_e] * (1.0f / 2688.0f));
        }
        const float wt = topk_weights[rs] * post_s;
        sum += float(slot_in[size_t(rs) * size_t(params.hidden) + col]) * wt;
    }
    mlp_out_f32[size_t(row) * size_t(params.hidden) + col] = sum;
}

// 15J. Sliding-Strip Fused MoE Slot Sum + 4-Tap Short Conv + Residual Add + 2-Bank State (rows > 16)
//      Replaces ink_moe_sum_slots + ink_window_pack + ink_short_conv_f32 (3 launches -> 1 launch, 0 mlp_out_f32 DRAM!)
//      Grid: (9, ceil(rows/STRIP), 1), TG: (64, 1, 1) -> float4 vectorized = 256 channels/TG!
kernel void ink_moe_sum_conv_strip(
    const device bfloat* slot_in         [[buffer(0)]], // [rows * 8, 2304]
    const device uint32_t* topk_idx      [[buffer(1)]], // [rows * 8]
    const device float* topk_weights     [[buffer(2)]], // [rows * 8]
    const device float* w2_global_scale  [[buffer(3)]], // [128]
    const device bfloat* conv_w          [[buffer(4)]], // [2304, 4]
    const device float* conv_state_in    [[buffer(5)]], // [3, 2304]
    device float* conv_state_out         [[buffer(6)]], // [3, 2304]
    const device float* residual_f32     [[buffer(7)]], // [rows, 2304]
    device bfloat* h_out                 [[buffer(8)]], // [rows, 2304]
    constant InkMoeParams& params        [[buffer(9)]],
    uint3 tg_pos                         [[threadgroup_position_in_grid]],
    uint3 tid_vec                        [[thread_position_in_threadgroup]]
) {
    #pragma clang fp contract(off)
    const uint L = params.rows;
    const uint c0 = (tg_pos.x * 64u + tid_vec.x) * 4u;
    if (c0 >= 2304u || L == 0u) return;

    const uint STRIP = (L <= 512u) ? 32u : 64u;
    const uint r0 = tg_pos.y * STRIP;
    if (r0 >= L) return;
    const uint r_end = min(L, r0 + STRIP);
    const bool is_nvfp4 = (params.mode == 4u);
    constexpr float k_sconv_scale = 0.4472135954999579f; // 1 / sqrt(5)

    const bfloat4 cw0 = as_type<bfloat4>(*(const device uint2*)(conv_w + (c0 + 0u) * 4u));
    const bfloat4 cw1 = as_type<bfloat4>(*(const device uint2*)(conv_w + (c0 + 1u) * 4u));
    const bfloat4 cw2 = as_type<bfloat4>(*(const device uint2*)(conv_w + (c0 + 2u) * 4u));
    const bfloat4 cw3 = as_type<bfloat4>(*(const device uint2*)(conv_w + (c0 + 3u) * 4u));
    const float4 tap0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
    const float4 tap1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
    const float4 tap2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
    const float4 tap3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

    auto sum_moe_row4 = [&](uint row) -> float4 {
        float4 sum = float4(0.0f);
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            const uint rs = row * 8u + k;
            const uint32_t expert_e = topk_idx[rs];
            float post_s = 1.0f;
            if (is_nvfp4 && w2_global_scale != nullptr) {
                post_s = (params._pad0 == 1u) ? w2_global_scale[expert_e] : (w2_global_scale[expert_e] * (1.0f / 2688.0f));
            }
            const float wt = topk_weights[rs] * post_s;
            const float4 sv = float4(as_type<bfloat4>(*(const device uint2*)(slot_in + size_t(rs) * 2304ul + c0)));
            sum = fma(sv, wt, sum);
        }
        return float4(bfloat4(sum));
    };

    auto load_seed4 = [&](int r) -> float4 {
        if (r < 0) {
            return *(const device float4*)(conv_state_in + size_t(r + 3) * 2304ul + c0);
        }
        return sum_moe_row4(uint(r));
    };

    float4 w0 = load_seed4(int(r0) - 3);
    float4 w1 = load_seed4(int(r0) - 2);
    float4 w2 = load_seed4(int(r0) - 1);

    for (uint r = r0; r < r_end; ++r) {
        const float4 own = sum_moe_row4(r);
        float4 acc = tap0 * w0;
        acc = acc + (tap1 * w1);
        acc = acc + (tap2 * w2);
        acc = acc + (tap3 * own);
        const float4 conv = float4(bfloat4(acc));
        const float4 o = float4(bfloat4((conv + own) * k_sconv_scale));
        const float4 rv = *(const device float4*)(residual_f32 + size_t(r) * 2304ul + c0);
        *(device uint2*)(h_out + size_t(r) * 2304ul + c0) = as_type<uint2>(bfloat4(rv + o));
        w0 = w1;
        w1 = w2;
        w2 = own;
    }

    if (r_end == L) {
        *(device float4*)(conv_state_out + 0ul * 2304ul + c0) = w0;
        *(device float4*)(conv_state_out + 1ul * 2304ul + c0) = w1;
        *(device float4*)(conv_state_out + 2ul * 2304ul + c0) = w2;
    }
}



