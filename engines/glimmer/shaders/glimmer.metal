// ============================================================================
// glimmer.metal — Native Metal 4.0 (NAX) Engine for Meta Muse Glimmer 1.5 30B
// Full-precision BF16 target decoder (52L, H=6656, I=19968, 32Q/2KV, d=128,
// 3:1 SWA-2048/NoPE-Global, QK-norm*3.87, gated attention, sandwich 1+w RMSNorm,
// plain final RMSNorm, output_multiplier + tanh softcap) +
// Full-precision BF16 DFlash-2 assistant (5L, block_size=16, CandidateSelector) +
// Native ViT-G/14 perception encoder (`glimmer_vision.metal`).
// ============================================================================

#include "glimmer_abi.h"
#include "include/kiln_nax_gemm.h"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// 1. Alignment-Safe High-Bandwidth BF16 Decode GEMV (M = 1..4) &
//    Zero-Barrier 4-SG K-Split Metal 4.0 NAX GEMM (M = 5..16)
// ============================================================================

template <typename Out, uint Rows>
inline void glimmer_gemv_skinny_impl(
    const device bfloat* A,
    const device bfloat* B,
    device Out* C,
    constant GlimmerGemmParams& p,
    uint col,
    uint lane
) {
    const uint K = p.K;
    const device bfloat* w_row = B + size_t(col) * size_t(K);
    const bool aligned8 = ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u) && ((K & 3u) == 0u);
    float acc[Rows] = {};

    if (aligned8) {
        const uint vecs = K >> 2;
        const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(w_row);
        uint k = lane;
        for (; k + 32u < vecs; k += 64u) {
            const float4 wa = float4(w4[k]);
            const float4 wb = float4(w4[k + 32u]);
            #pragma unroll
            for (uint r = 0u; r < Rows; ++r) {
                const device bfloat4* a4 = reinterpret_cast<const device bfloat4*>(A + size_t(r) * size_t(K));
                acc[r] += dot(float4(a4[k]), wa) + dot(float4(a4[k + 32u]), wb);
            }
        }
        for (; k < vecs; k += 32u) {
            const float4 wv = float4(w4[k]);
            #pragma unroll
            for (uint r = 0u; r < Rows; ++r) {
                const device bfloat4* a4 = reinterpret_cast<const device bfloat4*>(A + size_t(r) * size_t(K));
                acc[r] += dot(float4(a4[k]), wv);
            }
        }
    } else {
        for (uint k = lane * 4u; k + 3u < K; k += 128u) {
            const float4 wv = float4(float(w_row[k]), float(w_row[k + 1u]), float(w_row[k + 2u]), float(w_row[k + 3u]));
            #pragma unroll
            for (uint r = 0u; r < Rows; ++r) {
                const device bfloat* ar = A + size_t(r) * size_t(K) + k;
                const float4 av = float4(float(ar[0]), float(ar[1]), float(ar[2]), float(ar[3]));
                acc[r] += dot(av, wv);
            }
        }
        for (uint k = (K & ~3u) + lane; k < K; k += 32u) {
            const float wv = float(w_row[k]);
            #pragma unroll
            for (uint r = 0u; r < Rows; ++r) {
                acc[r] += float(A[size_t(r) * size_t(K) + k]) * wv;
            }
        }
    }

    #pragma unroll
    for (uint r = 0u; r < Rows; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u) {
            const size_t idx = size_t(r) * size_t(p.N) + col;
            const float out_v = (p.flags & 1u) ? (sum + float(C[idx])) : sum;
            C[idx] = Out(out_v);
        }
    }
}

// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1) (4 SIMDgroups = 4 output columns per TG)
kernel void glimmer_gemv_bf16(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    constant GlimmerGemmParams& p [[buffer(3)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col = group_x * 4u + simd;
    if (col >= p.N) return;
    switch (p.M) {
        case 1: glimmer_gemv_skinny_impl<bfloat, 1>(A, B, C, p, col, lane); break;
        case 2: glimmer_gemv_skinny_impl<bfloat, 2>(A, B, C, p, col, lane); break;
        case 3: glimmer_gemv_skinny_impl<bfloat, 3>(A, B, C, p, col, lane); break;
        case 4: glimmer_gemv_skinny_impl<bfloat, 4>(A, B, C, p, col, lane); break;
        default: break;
    }
}

kernel void glimmer_gemv_bf16_f32(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GlimmerGemmParams& p [[buffer(3)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col = group_x * 4u + simd;
    if (col >= p.N) return;
    switch (p.M) {
        case 1: glimmer_gemv_skinny_impl<float, 1>(A, B, C, p, col, lane); break;
        case 2: glimmer_gemv_skinny_impl<float, 2>(A, B, C, p, col, lane); break;
        case 3: glimmer_gemv_skinny_impl<float, 3>(A, B, C, p, col, lane); break;
        case 4: glimmer_gemv_skinny_impl<float, 4>(A, B, C, p, col, lane); break;
        default: break;
    }
}

// Zero-Barrier 4-SG K-Split Metal 4.0 NAX GEMM for M = 1..16 (ideal for DFlash-2 M=15/16!).
// Each of 4 SIMDgroups holds its own private 2 KiB BF16 weight tile (`16 x 64`) -> 8 KiB total SRAM,
// zero threadgroup barriers inside K-loop, reads every BF16 weight ONLY ONCE across all M rows!
// Requires K % 256 == 0 (all Glimmer dims: 6656, 19968, 4096, 33280 are exact multiples of 256!).
// Grid: ((N + 15) / 16, 1, 1), TG: (128, 1, 1)
template <typename Out>
inline void glimmer_gemm_m16_nax_impl(
    device bfloat* x,
    const device bfloat* w,
    device Out* y,
    constant GlimmerGemmParams& p,
    threadgroup uint* Ws_raw,
    uint tg_id,
    uint tid,
    uint sg_id,
    uint lane
) {
    constexpr uint BN = 16u;
    constexpr uint BK = 64u;
    const uint M = p.M;
    const uint N = p.N;
    const uint K = p.K;
    const uint n0 = tg_id * BN;
    if (n0 >= N) return;

    threadgroup bfloat* my_ws = ((threadgroup bfloat*)Ws_raw) + sg_id * (BN * BK);

    const uint r_loc = lane >> 1; // 0..15
    const uint h_loc = lane & 1u; // 0: k 0..31, 1: k 32..63
    const uint gn = n0 + r_loc;
    const bool valid_n = (gn < N);
    const bool full_m = (M == 16u);
    const bool w_aligned16 = ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u);

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(x, dextents<int, 2>(int(K), int(M)));
    auto tB = tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline>(my_ws, dextents<int, 2>(64, 16));
    auto bs_ref = tB.slice<64, 16>(0, 0);
    auto as_ref = tA.slice<64, 16>(0, 0);

    constexpr auto desc_acc = matmul2d_descriptor(
        16, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto cAcc = op_acc.get_destination_cooperative_tensor<decltype(as_ref), decltype(bs_ref), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) cAcc[i] = 0.0f;

    for (uint k_step = sg_id * BK; k_step < K; k_step += 4u * BK) {
        const uint k_off = k_step + h_loc * 32u;
        threadgroup bfloat* dst_p = my_ws + r_loc * BK + h_loc * 32u;
        if (valid_n) {
            const device bfloat* src_p = w + size_t(gn) * size_t(K) + k_off;
            if (w_aligned16) {
                threadgroup uint4* d4 = (threadgroup uint4*)dst_p;
                const device uint4* s4 = (const device uint4*)src_p;
                d4[0] = s4[0]; d4[1] = s4[1]; d4[2] = s4[2]; d4[3] = s4[3];
            } else {
                #pragma unroll
                for (uint j = 0u; j < 32u; ++j) dst_p[j] = src_p[j];
            }
        } else {
            threadgroup uint4* d4 = (threadgroup uint4*)dst_p;
            d4[0] = uint4(0u); d4[1] = uint4(0u); d4[2] = uint4(0u); d4[3] = uint4(0u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (full_m) {
            auto as0 = tA.slice<64, 16>(int(k_step), 0);
            op_acc.run(as0, bs_ref, cAcc);
        } else {
            auto as0 = tA.slice(int(k_step), 0);
            op_acc.run(as0, bs_ref, cAcc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* s_Red = ((threadgroup float*)Ws_raw) + sg_id * 256u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cAcc.get_capacity(); ++i) {
        const auto idx = cAcc.get_multidimensional_index(i);
        s_Red[uint(idx[1]) * 16u + uint(idx[0])] = cAcc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float* red_base = (threadgroup float*)Ws_raw;
    for (uint idx = tid; idx < 256u; idx += 128u) {
        const uint mr = idx >> 4;
        const uint nc = idx & 15u;
        if (mr < M && (n0 + nc) < N) {
            float tot = (red_base[0u * 256u + idx] + red_base[1u * 256u + idx])
                      + (red_base[2u * 256u + idx] + red_base[3u * 256u + idx]);
            const size_t out_off = size_t(mr) * size_t(N) + (n0 + nc);
            if (p.flags & 1u) tot += float(y[out_off]);
            y[out_off] = Out(tot);
        }
    }
}

kernel void glimmer_gemm_bf16_m16_nax(
    device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GlimmerGemmParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint Ws_raw[4 * 512]; // 8 KiB = 4 SGs x (16 * 64 bf16)
    glimmer_gemm_m16_nax_impl<bfloat>(x, w, y, p, Ws_raw, tg_id, tid, sg_id, lane);
}

kernel void glimmer_gemm_bf16_f32_m16_nax(
    device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant GlimmerGemmParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint Ws_raw[4 * 512]; // 8 KiB = 4 SGs x (16 * 64 bf16)
    glimmer_gemm_m16_nax_impl<float>(x, w, y, p, Ws_raw, tg_id, tid, sg_id, lane);
}

// ============================================================================
// 2. Embedding & Sandwich / Final RMSNorm Kernels
// ============================================================================

// Token embedding lookup with optional weightless RMSNorm (`apply_norm=1` for target, `0` for DFlash2).
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
kernel void glimmer_embed_bf16(
    const device uint32_t* tok_ids [[buffer(0)]],
    const device bfloat* embed_table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant GlimmerEmbedParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_tokens) return;
    const uint H = p.hidden_size;
    const uint tid_tok = tok_ids[row];
    const device bfloat* src = embed_table + size_t(tid_tok) * size_t(H);
    device bfloat* dst = out + size_t(row) * size_t(H);

    if (p.apply_norm == 0u) {
        for (uint d = tid; d < H; d += 256u) dst[d] = src[d];
        return;
    }

    float sum_sq = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float v = float(src[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) red[0] = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = red[0];
    for (uint d = tid; d < H; d += 256u) {
        dst[d] = bfloat(float(src[d]) * inv_rms);
    }
}

// Standalone RMSNorm: `centered=1` -> `(1.0 + w)` (per-layer norms), `centered=0` -> `w` (final norm / DFlash2).
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_rmsnorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant GlimmerRmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const uint D = p.dim;
    const device bfloat* xr = x + size_t(row) * size_t(D);
    device bfloat* yr = y + size_t(row) * size_t(D);

    float sum_sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const float v = float(xr[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) red[0] = rsqrt(tot / float(D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = red[0];

    if (p.centered != 0u) {
        for (uint d = tid; d < D; d += 256u) {
            yr[d] = bfloat(float(xr[d]) * inv_rms * (1.0f + float(w[d])));
        }
    } else {
        for (uint d = tid; d < D; d += 256u) {
            yr[d] = bfloat(float(xr[d]) * inv_rms * float(w[d]));
        }
    }
}

// Fused Post-Norm (1+w, post_eps=1e-8) + Residual Add + Optional DFlash-2 Tap Capture +
// Optional Next Pre-Norm (1+w, next_eps=1e-5)!
// Exact BF16 rounding match to PyTorch:
//   post_out = bfloat(branch * inv_rms_post * (1 + post_w))
//   residual = bfloat(residual + post_out)
//   if (capture_tap) tap_out[row, tap_slot, :] = residual
//   if (do_next_norm) normed_out = bfloat(residual * inv_rms_next * (1 + next_w))
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_post_norm_res_bf16(
    const device bfloat* branch [[buffer(0)]],      // [rows, 6656]
    const device bfloat* post_w [[buffer(1)]],      // [6656]
    device bfloat* residual [[buffer(2)]],          // [rows, 6656] (in/out)
    const device bfloat* next_w [[buffer(3)]],      // [6656] (used if do_next_norm != 0)
    device bfloat* normed_out [[buffer(4)]],        // [rows, 6656] (used if do_next_norm != 0)
    device bfloat* tap_out [[buffer(5)]],           // [rows, num_taps, 6656] (used if capture_tap != 0)
    constant GlimmerPostNormResParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const uint D = p.dim;
    const size_t base = size_t(row) * size_t(D);
    const device bfloat* br = branch + base;
    device bfloat* rr = residual + base;

    // Pass 1: RMS of branch
    float sum_sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const float v = float(br[d]);
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) red[0] = rsqrt(tot / float(D) + p.post_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_post = red[0];

    // Pass 2: residual += bfloat(post_norm(branch)), capture tap, accumulate next RMS
    device bfloat* tr = (p.capture_tap != 0u)
        ? (tap_out + (size_t(row) * size_t(p.num_taps) + size_t(p.tap_slot)) * size_t(D))
        : nullptr;
    float next_sq = 0.0f;
    for (uint d = tid; d < D; d += 256u) {
        const float pn = float(bfloat(float(br[d]) * inv_post * (1.0f + float(post_w[d]))));
        const bfloat nr = bfloat(float(rr[d]) + pn);
        rr[d] = nr;
        if (tr != nullptr) tr[d] = nr;
        if (p.do_next_norm != 0u) {
            const float nrf = float(nr);
            next_sq += nrf * nrf;
        }
    }

    if (p.do_next_norm == 0u) return;

    next_sq = simd_sum(next_sq);
    if (lane == 0u) red[sg] = next_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) red[0] = rsqrt(tot / float(D) + p.next_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_next = red[0];

    device bfloat* nr_out = normed_out + base;
    for (uint d = tid; d < D; d += 256u) {
        nr_out[d] = bfloat(float(rr[d]) * inv_next * (1.0f + float(next_w[d])));
    }
}

// ============================================================================
// 3. QK-Norm (* qk_scale) + Conditional Half-Split NeoX RoPE + KV Cache Write
// ============================================================================

inline void glimmer_apply_neox_rope_pair(
    thread float& lo,
    thread float& hi,
    uint pair_idx,
    uint head_dim,
    uint pos,
    float theta
) {
    const float inv_freq = 1.0f / metal::precise::pow(theta, float(2u * pair_idx) / float(head_dim));
    const float ang = float(pos) * inv_freq;
    const float cs = metal::precise::cos(ang);
    const float sn = metal::precise::sin(ang);
    const float nlo = lo * cs - hi * sn;
    const float nhi = hi * cs + lo * sn;
    lo = nlo;
    hi = nhi;
}

// Weightless FP32 QK-norm + Q*3.87 + conditional RoPE (local) / NoPE (global) + KV write (BF16 or Q8_0).
// Grid: (n_heads + n_kv_heads = 34, n_tokens, 1), TG: (32, 1, 1) (ZERO SRAM, ZERO barriers!)
kernel void glimmer_qk_norm_rope_kv_write(
    device bfloat* q_buf [[buffer(0)]],             // [M, 32, 128] (in/out)
    const device bfloat* k_in [[buffer(1)]],        // [M, 2, 128]
    const device bfloat* v_in [[buffer(2)]],        // [M, 2, 128]
    device void* k_cache [[buffer(3)]],             // [cap, 2, 128] (bfloat or int8_t)
    device void* v_cache [[buffer(4)]],             // [cap, 2, 128] (bfloat or int8_t)
    device float* k_scales [[buffer(5)]],           // [cap, 2, 4] (if kv_mode == 1)
    device float* v_scales [[buffer(6)]],           // [cap, 2, 4] (if kv_mode == 1)
    const device uint32_t* positions [[buffer(7)]], // [M]
    constant GlimmerQkRopeKvParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint unit = tg.x;
    const uint row = tg.y;
    if (row >= p.n_tokens) return;
    const uint D = p.head_dim; // 128 -> stride-32 gives (lane, lane+64) & (lane+32, lane+96)
    const uint pos = positions[row];

    if (unit < p.n_heads) {
        device bfloat* qp = q_buf + (size_t(row) * size_t(p.n_heads) + unit) * size_t(D);
        float v0 = float(qp[lane + 0u]);
        float v1 = float(qp[lane + 32u]);
        float v2 = float(qp[lane + 64u]);
        float v3 = float(qp[lane + 96u]);
        const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) / float(D) + p.eps);
        // Exact PyTorch BF16 round: q = bfloat(q_normed) * qk_scale
        v0 = float(bfloat(float(bfloat(v0 * inv_rms)) * p.qk_scale));
        v1 = float(bfloat(float(bfloat(v1 * inv_rms)) * p.qk_scale));
        v2 = float(bfloat(float(bfloat(v2 * inv_rms)) * p.qk_scale));
        v3 = float(bfloat(float(bfloat(v3 * inv_rms)) * p.qk_scale));
        if (p.is_local != 0u) {
            glimmer_apply_neox_rope_pair(v0, v2, lane, D, pos, p.rope_theta);
            glimmer_apply_neox_rope_pair(v1, v3, lane + 32u, D, pos, p.rope_theta);
        }
        qp[lane + 0u] = bfloat(v0);
        qp[lane + 32u] = bfloat(v1);
        qp[lane + 64u] = bfloat(v2);
        qp[lane + 96u] = bfloat(v3);
        return;
    }

    const uint kvh = unit - p.n_heads;
    if (kvh >= p.n_kv_heads) return;
    const size_t src_off = (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
    const device bfloat* kp = k_in + src_off;
    const device bfloat* vp = v_in + src_off;

    float k0 = float(kp[lane + 0u]);
    float k1 = float(kp[lane + 32u]);
    float k2 = float(kp[lane + 64u]);
    float k3 = float(kp[lane + 96u]);
    const float inv_rms = rsqrt(simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) / float(D) + p.eps);
    k0 = float(bfloat(k0 * inv_rms));
    k1 = float(bfloat(k1 * inv_rms));
    k2 = float(bfloat(k2 * inv_rms));
    k3 = float(bfloat(k3 * inv_rms));
    if (p.is_local != 0u) {
        glimmer_apply_neox_rope_pair(k0, k2, lane, D, pos, p.rope_theta);
        glimmer_apply_neox_rope_pair(k1, k3, lane + 32u, D, pos, p.rope_theta);
    }

    const uint dst_slot = (p.is_local != 0u) ? (pos % p.ring_cap) : pos;
    const size_t dst_off = (size_t(dst_slot) * size_t(p.n_kv_heads) + kvh) * size_t(D);

    if (p.kv_mode == 0u) {
        device bfloat* kd = (device bfloat*)k_cache + dst_off;
        device bfloat* vd = (device bfloat*)v_cache + dst_off;
        kd[lane + 0u] = bfloat(k0);  vd[lane + 0u] = vp[lane + 0u];
        kd[lane + 32u] = bfloat(k1); vd[lane + 32u] = vp[lane + 32u];
        kd[lane + 64u] = bfloat(k2); vd[lane + 64u] = vp[lane + 64u];
        kd[lane + 96u] = bfloat(k3); vd[lane + 96u] = vp[lane + 96u];
    } else {
        // Group-32 symmetric INT8 quantization: 4 groups of 32 elements match 32 lanes directly!
        device int8_t* kd = (device int8_t*)k_cache + dst_off;
        device int8_t* vd = (device int8_t*)v_cache + dst_off;
        const size_t sc_off = (size_t(dst_slot) * size_t(p.n_kv_heads) + kvh) * 4u;
        const float kv_arr[4] = { k0, k1, k2, k3 };
        const float vv_arr[4] = { float(vp[lane]), float(vp[lane + 32u]), float(vp[lane + 64u]), float(vp[lane + 96u]) };
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const float amax_k = simd_max(fabs(kv_arr[g]));
            const float sc_k = max(amax_k * (1.0f / 127.0f), 1e-20f);
            const float inv_k = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
            kd[g * 32u + lane] = int8_t(int(clamp(rint(kv_arr[g] * inv_k), -127.0f, 127.0f)));
            if (lane == 0u) k_scales[sc_off + g] = sc_k;

            const float amax_v = simd_max(fabs(vv_arr[g]));
            const float sc_v = max(amax_v * (1.0f / 127.0f), 1e-20f);
            const float inv_v = (amax_v > 0.0f) ? (127.0f / amax_v) : 0.0f;
            vd[g * 32u + lane] = int8_t(int(clamp(rint(vv_arr[g] * inv_v), -127.0f, 127.0f)));
            if (lane == 0u) v_scales[sc_off + g] = sc_v;
        }
    }
}

// ============================================================================
// 4. Split-K Decode/Verify Attention + Fused Sigmoid Output Gate
// ============================================================================

// Zero-SRAM Split-K GQA 16:1 attention for M = 1..16 (plain decode & DFlash-2 verify).
// Each TG has 4 SIMDgroups = 4 consecutive Q heads sharing 1 KV head (`kvh = h / 16`).
// Grid: (n_heads / 4 = 8, num_splits, M), TG: (128, 1, 1)
kernel void glimmer_attn_decode_splitk(
    const device bfloat* q_in [[buffer(0)]],        // [M, 32, 128]
    const device void* k_cache [[buffer(1)]],       // [cap, 2, 128]
    const device void* v_cache [[buffer(2)]],       // [cap, 2, 128]
    const device float* k_scales [[buffer(3)]],     // [cap, 2, 4] (if kv_mode == 1)
    const device float* v_scales [[buffer(4)]],     // [cap, 2, 4] (if kv_mode == 1)
    const device uint32_t* positions [[buffer(5)]], // [M]
    device float* split_o [[buffer(6)]],            // [M, 32, num_splits, 128]
    device float2* split_ml [[buffer(7)]],          // [M, 32, num_splits]
    constant GlimmerAttnParams& p [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x * 4u + sg;
    const uint split_id = tg.y;
    const uint row = tg.z;
    const uint num_splits = max(1u, p.num_splits);
    if (h >= p.n_heads || split_id >= num_splits || row >= p.n_tokens) return;

    const uint kvh = h / (p.n_heads / p.n_kv_heads); // 32 / 2 = 16
    const uint D = p.head_dim; // 128
    const uint q_pos = positions[row];
    const uint k_begin = (p.is_local != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    const uint total_keys = (q_pos + 1u) - k_begin;

    const uint per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint s_start = split_id * per_split;
    const uint s_end = min(total_keys, s_start + per_split);

    const uint d0 = lane * 4u;
    const size_t q_off = (size_t(row) * size_t(p.n_heads) + h) * size_t(D) + d0;
    const float4 qv = float4(as_type<bfloat4>(*(const device uint2*)(q_in + q_off))) * p.scale;

    float4 ov = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    if (p.kv_mode == 0u) {
        const device bfloat* kb = (const device bfloat*)k_cache;
        const device bfloat* vb = (const device bfloat*)v_cache;
        for (uint step = s_start; step < s_end; ++step) {
            const uint kp = k_begin + step;
            const uint slot = (p.is_local != 0u) ? (kp % p.ring_cap) : kp;
            const size_t off = (size_t(slot) * size_t(p.n_kv_heads) + kvh) * size_t(D) + d0;
            const float4 kv = float4(as_type<bfloat4>(*(const device uint2*)(kb + off)));
            const float4 vv = float4(as_type<bfloat4>(*(const device uint2*)(vb + off)));
            const float sc = simd_sum(dot(qv, kv));
            const float mn = max(m_val, sc);
            const float al = (m_val == -INFINITY) ? 0.0f : metal::exp(m_val - mn);
            const float w = metal::exp(sc - mn);
            l_val = l_val * al + w;
            m_val = mn;
            ov = fma(vv, w, ov * al);
        }
    } else {
        const device int8_t* kb = (const device int8_t*)k_cache;
        const device int8_t* vb = (const device int8_t*)v_cache;
        const uint grp = d0 >> 5; // 0..3
        for (uint step = s_start; step < s_end; ++step) {
            const uint kp = k_begin + step;
            const uint slot = (p.is_local != 0u) ? (kp % p.ring_cap) : kp;
            const size_t off = (size_t(slot) * size_t(p.n_kv_heads) + kvh) * size_t(D) + d0;
            const size_t sc_off = (size_t(slot) * size_t(p.n_kv_heads) + kvh) * 4u + grp;
            const char4 kq = *(const device char4*)(kb + off);
            const char4 vq = *(const device char4*)(vb + off);
            const float4 kv = float4(float(kq.x), float(kq.y), float(kq.z), float(kq.w)) * k_scales[sc_off];
            const float4 vv = float4(float(vq.x), float(vq.y), float(vq.z), float(vq.w)) * v_scales[sc_off];
            const float sc = simd_sum(dot(qv, kv));
            const float mn = max(m_val, sc);
            const float al = (m_val == -INFINITY) ? 0.0f : metal::exp(m_val - mn);
            const float w = metal::exp(sc - mn);
            l_val = l_val * al + w;
            m_val = mn;
            ov = fma(vv, w, ov * al);
        }
    }

    const size_t base = (size_t(row) * size_t(p.n_heads) + h) * size_t(num_splits) + split_id;
    *(device float4*)(split_o + base * size_t(D) + d0) = ov;
    if (lane == 0u) split_ml[base] = float2(m_val, l_val);
}

// Combine Split-K partials + fuse `attn_out = attn_out * sigmoid(gate_buf)`!
// Grid: (n_heads = 32, 2, M), TG: (32, 1, 1)
kernel void glimmer_attn_combine_gated(
    const device float* split_o [[buffer(0)]],   // [M, 32, num_splits, 128]
    const device float2* split_ml [[buffer(1)]], // [M, 32, num_splits]
    const device bfloat* gate [[buffer(2)]],     // [M, 32 * 128]
    device bfloat* attn_out [[buffer(3)]],       // [M, 32 * 128]
    constant GlimmerAttnParams& p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x;
    const uint half_d = tg.y;
    const uint row = tg.z;
    const uint num_splits = max(1u, p.num_splits);
    if (h >= p.n_heads || half_d >= 2u || row >= p.n_tokens) return;

    const uint D = p.head_dim; // 128
    const size_t hs_base = (size_t(row) * size_t(p.n_heads) + h) * size_t(num_splits);
    const device float2* mlp = split_ml + hs_base;
    const uint d0 = half_d * 64u + lane * 2u;

    float gm = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) gm = max(gm, mlp[s].x);
    float gl = 0.0f;
    float2 acc = float2(0.0f);
    for (uint s = 0u; s < num_splits; ++s) {
        const float2 ml = mlp[s];
        if (ml.y > 0.0f) {
            const float w = metal::exp(ml.x - gm);
            gl += ml.y * w;
            const device float* op = split_o + (hs_base + s) * size_t(D) + d0;
            acc.x = fma(op[0], w, acc.x);
            acc.y = fma(op[1], w, acc.y);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    const size_t out_off = (size_t(row) * size_t(p.n_heads) + h) * size_t(D) + d0;
    const float g0 = float(gate[out_off + 0u]);
    const float g1 = float(gate[out_off + 1u]);
    const float s0 = 1.0f / (1.0f + metal::exp(-g0));
    const float s1 = 1.0f / (1.0f + metal::exp(-g1));
    // Exact PyTorch BF16 round: bfloat(attn) * bfloat(sigmoid(gate))
    attn_out[out_off + 0u] = bfloat(float(bfloat(acc.x * inv_l)) * float(bfloat(s0)));
    attn_out[out_off + 1u] = bfloat(float(bfloat(acc.y * inv_l)) * float(bfloat(s1)));
}

// ============================================================================
// 5. Metal 4.0 NAX FlashAttention-2 Prefill + Fused Sigmoid Output Gate
// ============================================================================

namespace glimmer_fa {
constant constexpr uint BQ = 16u;
constant constexpr uint BK = 32u;
constant constexpr uint STEP = 32u;
constant constexpr uint D = 128u;
constant constexpr uint DC = 32u;

using TensorBf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
constant constexpr auto qk_desc = matmul2d_descriptor(
    BQ, BK, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto pv_desc = matmul2d_descriptor(
    BQ, DC, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
using QK = matmul2d<qk_desc, execution_simdgroup>;
using PV = matmul2d<pv_desc, execution_simdgroup>;
using ProbTile = decltype(PV{}.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
using VStaticSlice = decltype(TensorBf16(nullptr, dextents<int, 2>(512, 32)).template slice<DC, BK>(0, 0));
using OutAcc = decltype(PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>());

template <bool FullQ, bool FullK, bool MaskCheck>
inline void step_tile(
    TensorBf16 q_ten,
    TensorBf16 k_ten,
    TensorBf16 v_ten,
    const device uint32_t* positions,
    uint n_tokens,
    uint q_col,
    uint kv_col,
    uint qrow,
    uint k_phys_start,
    uint k_log_start,
    uint k_count,
    uint is_local,
    uint window_size,
    float scale_log2,
    thread float2& peak_state,
    thread float2& mass_state,
    thread OutAcc& out0,
    thread OutAcc& out1,
    thread OutAcc& out2,
    thread OutAcc& out3
) {
    using QSlice = decltype(q_ten.template slice<STEP, BQ>(0, 0));
    using KSlice = decltype(k_ten.template slice<STEP, BK>(0, 0));
    auto scores = QK{}.template get_destination_cooperative_tensor<QSlice, KSlice, float>();
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) scores[i] = 0.0f;

    #pragma unroll
    for (uint d = 0; d < D; d += STEP) {
        if constexpr (FullQ && FullK) {
            auto qs = q_ten.template slice<STEP, BQ>(q_col + d, qrow);
            auto ks = k_ten.template slice<STEP, BK>(kv_col + d, k_phys_start);
            QK{}.run(qs, ks, scores);
        } else if constexpr (FullQ && !FullK) {
            auto qs = q_ten.template slice<STEP, BQ>(q_col + d, qrow);
            auto ks = k_ten.slice(kv_col + d, k_phys_start);
            QK{}.run(qs, ks, scores);
        } else if constexpr (!FullQ && FullK) {
            auto qs = q_ten.slice(q_col + d, qrow);
            auto ks = k_ten.template slice<STEP, BK>(kv_col + d, k_phys_start);
            QK{}.run(qs, ks, scores);
        } else {
            auto qs = q_ten.slice(q_col + d, qrow);
            auto ks = k_ten.slice(kv_col + d, k_phys_start);
            QK{}.run(qs, ks, scores);
        }
    }

    float2 next_peak = peak_state;
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) {
        const auto ij = scores.get_multidimensional_index(i);
        const uint k_off = uint(ij[0]);
        const uint q_abs = qrow + uint(ij[1]);
        bool valid = (k_off < k_count) && (q_abs < n_tokens);
        if constexpr (MaskCheck) {
            if (valid) {
                const uint q_pos = positions[q_abs];
                const uint k_pos = k_log_start + k_off;
                if (k_pos > q_pos) valid = false;
                if (is_local != 0u && q_pos + 1u > window_size && k_pos < q_pos + 1u - window_size) valid = false;
            }
        }
        const float sc = valid ? (scores[i] * scale_log2) : -INFINITY;
        scores[i] = sc;
        const uint r = (i % 8u) / 4u;
        next_peak[r] = max(next_peak[r], sc);
    }
    next_peak = max(next_peak, simd_shuffle_xor(next_peak, 1));
    next_peak = max(next_peak, simd_shuffle_xor(next_peak, 8));

    const float2 carry = float2(
        (peak_state.x == -INFINITY) ? 0.0f : fast::exp2(peak_state.x - next_peak.x),
        (peak_state.y == -INFINITY) ? 0.0f : fast::exp2(peak_state.y - next_peak.y)
    );
    peak_state = next_peak;

    auto probs = PV{}.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    float2 tile_mass = float2(0.0f);
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) {
        const uint r = (i % 8u) / 4u;
        const float w = (scores[i] == -INFINITY) ? 0.0f : fast::exp2(scores[i] - next_peak[r]);
        tile_mass[r] += w;
        probs[i] = bfloat(w);
    }
    tile_mass += simd_shuffle_xor(tile_mass, 1);
    tile_mass += simd_shuffle_xor(tile_mass, 8);
    mass_state = mass_state * carry + tile_mass;

    #pragma unroll
    for (uint i = 0; i < out0.get_capacity(); ++i) {
        const float c = carry[(i % 8u) / 4u];
        out0[i] *= c;
        out1[i] *= c;
        out2[i] *= c;
        out3[i] *= c;
    }

    if constexpr (FullK) {
        auto v0 = v_ten.template slice<DC, BK>(kv_col + 0u * DC, k_phys_start);
        auto v1 = v_ten.template slice<DC, BK>(kv_col + 1u * DC, k_phys_start);
        auto v2 = v_ten.template slice<DC, BK>(kv_col + 2u * DC, k_phys_start);
        auto v3 = v_ten.template slice<DC, BK>(kv_col + 3u * DC, k_phys_start);
        PV{}.run(probs, v0, out0);
        PV{}.run(probs, v1, out1);
        PV{}.run(probs, v2, out2);
        PV{}.run(probs, v3, out3);
    } else {
        auto v0 = v_ten.slice(kv_col + 0u * DC, k_phys_start);
        auto v1 = v_ten.slice(kv_col + 1u * DC, k_phys_start);
        auto v2 = v_ten.slice(kv_col + 2u * DC, k_phys_start);
        auto v3 = v_ten.slice(kv_col + 3u * DC, k_phys_start);
        PV{}.run(probs, v0, out0);
        PV{}.run(probs, v1, out1);
        PV{}.run(probs, v2, out2);
        PV{}.run(probs, v3, out3);
    }
}
} // namespace glimmer_fa

// Blazing-fast Metal 4.0 NAX FlashAttention-2 for BF16 KV prefill (both sliding-window & global!).
// Handles sliding-window ring wrap seamlessly by splitting any K tile that crosses `ring_cap`.
// Grid: (ceil(M / 32), n_heads = 32, 1), TG: (64, 1, 1) — 2 SIMDgroups x 16 query rows.
kernel void glimmer_attn_prefill_nax_gated(
    device bfloat* q_in [[buffer(0)]],              // [M, 32 * 128]
    device bfloat* k_cache [[buffer(1)]],           // [kv_rows, 2 * 128]
    device bfloat* v_cache [[buffer(2)]],           // [kv_rows, 2 * 128]
    const device uint32_t* positions [[buffer(3)]], // [M] (contiguous ascending positions!)
    const device bfloat* gate [[buffer(4)]],        // [M, 32 * 128]
    device bfloat* attn_out [[buffer(5)]],          // [M, 32 * 128]
    constant GlimmerAttnParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    using namespace glimmer_fa;
    const uint h = group.y;
    const uint qrow = group.x * 32u + sg * BQ;
    if (h >= p.n_heads || qrow >= p.n_tokens) return;

    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const uint q_last = min(qrow + BQ, p.n_tokens) - 1u;
    const uint min_q_pos = positions[qrow];
    const uint max_q_pos = positions[q_last];
    const uint k_min = (p.is_local != 0u && min_q_pos + 1u > p.window_size) ? (min_q_pos + 1u - p.window_size) : 0u;
    const uint k_max_excl = max_q_pos + 1u;
    const uint kv_rows = (p.is_local != 0u) ? p.ring_cap : k_max_excl;

    TensorBf16 q_ten(q_in, dextents<int, 2>(int(p.n_heads * D), int(p.n_tokens)));
    TensorBf16 k_ten(k_cache, dextents<int, 2>(int(p.n_kv_heads * D), int(kv_rows)));
    TensorBf16 v_ten(v_cache, dextents<int, 2>(int(p.n_kv_heads * D), int(kv_rows)));

    float2 peak_state = float2(-INFINITY);
    float2 mass_state = float2(0.0f);
    OutAcc out0 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    OutAcc out1 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    OutAcc out2 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    OutAcc out3 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    #pragma unroll
    for (uint i = 0; i < out0.get_capacity(); ++i) {
        out0[i] = 0.0f; out1[i] = 0.0f; out2[i] = 0.0f; out3[i] = 0.0f;
    }

    const float scale_log2 = p.scale * M_LOG2E_F;
    const uint q_col = h * D;
    const uint kv_col = kvh * D;
    const bool full_q = (qrow + BQ <= p.n_tokens);

    uint k_log = k_min;
    while (k_log < k_max_excl) {
        const uint k_phys = (p.is_local != 0u) ? (k_log % p.ring_cap) : k_log;
        uint chunk = min(BK, k_max_excl - k_log);
        if (p.is_local != 0u) chunk = min(chunk, p.ring_cap - k_phys);

        const bool full_k = (chunk == BK);
        // Entire tile strictly inside [max_win_start .. min_q_pos] needs no per-element mask check!
        const uint max_win_start = (p.is_local != 0u && max_q_pos + 1u > p.window_size) ? (max_q_pos + 1u - p.window_size) : 0u;
        const bool interior = full_k && (k_log >= max_win_start) && (k_log + BK - 1u <= min_q_pos);

        if (full_q && interior) {
            step_tile<true, true, false>(q_ten, k_ten, v_ten, positions, p.n_tokens, q_col, kv_col, qrow, k_phys, k_log, chunk, p.is_local, p.window_size, scale_log2, peak_state, mass_state, out0, out1, out2, out3);
        } else if (full_q && full_k) {
            step_tile<true, true, true>(q_ten, k_ten, v_ten, positions, p.n_tokens, q_col, kv_col, qrow, k_phys, k_log, chunk, p.is_local, p.window_size, scale_log2, peak_state, mass_state, out0, out1, out2, out3);
        } else if (full_q) {
            step_tile<true, false, true>(q_ten, k_ten, v_ten, positions, p.n_tokens, q_col, kv_col, qrow, k_phys, k_log, chunk, p.is_local, p.window_size, scale_log2, peak_state, mass_state, out0, out1, out2, out3);
        } else if (full_k) {
            step_tile<false, true, true>(q_ten, k_ten, v_ten, positions, p.n_tokens, q_col, kv_col, qrow, k_phys, k_log, chunk, p.is_local, p.window_size, scale_log2, peak_state, mass_state, out0, out1, out2, out3);
        } else {
            step_tile<false, false, true>(q_ten, k_ten, v_ten, positions, p.n_tokens, q_col, kv_col, qrow, k_phys, k_log, chunk, p.is_local, p.window_size, scale_log2, peak_state, mass_state, out0, out1, out2, out3);
        }
        k_log += chunk;
    }

    const float2 inv_mass = float2(
        (mass_state.x > 0.0f) ? (1.0f / mass_state.x) : 0.0f,
        (mass_state.y > 0.0f) ? (1.0f / mass_state.y) : 0.0f
    );
    #pragma unroll
    for (uint i = 0; i < out0.get_capacity(); ++i) {
        const auto idx = out0.get_multidimensional_index(i);
        const uint row = qrow + uint(idx[1]);
        if (row < p.n_tokens) {
            const float im = inv_mass[(i % 8u) / 4u];
            const uint d0 = uint(idx[0]);
            const size_t base = (size_t(row) * size_t(p.n_heads) + h) * size_t(D);
            const uint offs[4] = { d0, DC + d0, 2u * DC + d0, 3u * DC + d0 };
            const float vals[4] = { out0[i] * im, out1[i] * im, out2[i] * im, out3[i] * im };
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                const float g = float(gate[base + offs[c]]);
                const float sig = 1.0f / (1.0f + metal::exp(-g));
                attn_out[base + offs[c]] = bfloat(float(bfloat(vals[c])) * float(bfloat(sig)));
            }
        }
    }
}

// Q8_0 KV prefill fallback (also works for BF16 if needed): 4 query rows per TG.
// Grid: (ceil(M / 4), n_heads = 32, 1), TG: (128, 1, 1)
kernel void glimmer_attn_prefill_q8_gated(
    const device bfloat* q_in [[buffer(0)]],
    const device int8_t* k_cache [[buffer(1)]],
    const device int8_t* v_cache [[buffer(2)]],
    const device float* k_scales [[buffer(3)]],
    const device float* v_scales [[buffer(4)]],
    const device uint32_t* positions [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]],
    device bfloat* attn_out [[buffer(7)]],
    constant GlimmerAttnParams& p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = tg.x * 4u + sg;
    const uint h = tg.y;
    if (row >= p.n_tokens || h >= p.n_heads) return;

    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const uint D = p.head_dim; // 128
    const uint q_pos = positions[row];
    const uint k_begin = (p.is_local != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    const uint d0 = lane * 4u;
    const uint grp = d0 >> 5;
    const size_t q_off = (size_t(row) * size_t(p.n_heads) + h) * size_t(D) + d0;
    const float4 qv = float4(as_type<bfloat4>(*(const device uint2*)(q_in + q_off))) * p.scale;

    float4 ov = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint kp = k_begin; kp <= q_pos; ++kp) {
        const uint slot = (p.is_local != 0u) ? (kp % p.ring_cap) : kp;
        const size_t off = (size_t(slot) * size_t(p.n_kv_heads) + kvh) * size_t(D) + d0;
        const size_t sc_off = (size_t(slot) * size_t(p.n_kv_heads) + kvh) * 4u + grp;
        const char4 kq = *(const device char4*)(k_cache + off);
        const char4 vq = *(const device char4*)(v_cache + off);
        const float4 kv = float4(float(kq.x), float(kq.y), float(kq.z), float(kq.w)) * k_scales[sc_off];
        const float4 vv = float4(float(vq.x), float(vq.y), float(vq.z), float(vq.w)) * v_scales[sc_off];
        const float sc = simd_sum(dot(qv, kv));
        const float mn = max(m_val, sc);
        const float al = (m_val == -INFINITY) ? 0.0f : metal::exp(m_val - mn);
        const float w = metal::exp(sc - mn);
        l_val = l_val * al + w;
        m_val = mn;
        ov = fma(vv, w, ov * al);
    }

    const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    const float4 gv = float4(as_type<bfloat4>(*(const device uint2*)(gate + q_off)));
    const float4 sig = 1.0f / (1.0f + metal::exp(-gv));
    const float4 res = float4(bfloat4(ov * inv_l)) * float4(bfloat4(sig));
    *(device uint2*)(attn_out + q_off) = as_type<uint2>(bfloat4(res));
}

// ============================================================================
// 6. SwiGLU, Output Multiplier + Tanh Logit Softcap, Deterministic Argmax
// ============================================================================

kernel void glimmer_swiglu_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant GlimmerElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_elems) return;
    const float g = float(gate[gid]);
    const float u = float(up[gid]);
    const float sg = g / (1.0f + metal::exp(-g));
    out[gid] = bfloat(float(bfloat(sg)) * u);
}

// In-place output_multiplier + tanh softcap on FP32 logits `[rows, vocab_size]`.
// Grid: (ceil(rows * vocab_size / 256), 1, 1), TG: (256, 1, 1)
kernel void glimmer_softcap_f32(
    device float* logits [[buffer(0)]],
    constant GlimmerSoftcapParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    const size_t total = size_t(p.rows) * size_t(p.vocab_size);
    if (size_t(gid) >= total) return;
    float v = logits[gid] * p.output_multiplier;
    if (p.final_logit_softcap > 0.0f) {
        v = p.final_logit_softcap * metal::tanh(v / p.final_logit_softcap);
    }
    logits[gid] = v;
}

// Deterministic 2-stage Argmax over FP32 logits `[rows, vocab_size]` (lowest-ID tie-break!).
// Stage 1: Grid: (num_chunks = 256, rows, 1), TG: (256, 1, 1)
kernel void glimmer_argmax_s1_f32(
    const device float* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint32_t* part_id [[buffer(2)]],
    constant GlimmerTopkParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint chunk = tg.x;
    const uint row = tg.y;
    if (chunk >= p.num_chunks || row >= p.rows) return;
    const uint V = p.vocab_size;
    const uint stride = p.num_chunks * 256u;
    const device float* row_l = logits + size_t(row) * size_t(V);

    float lv = -INFINITY;
    uint li = 0xFFFFFFFFu;
    for (uint idx = chunk * 256u + tid; idx < V; idx += stride) {
        const float v = row_l[idx];
        if (v > lv || (v == lv && idx < li)) { lv = v; li = idx; }
    }
    const float sm = simd_max(lv);
    const uint si = simd_min((lv == sm) ? li : 0xFFFFFFFFu);
    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        const uint ti = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(tv);
        const uint gi = simd_min((tv == gm) ? ti : 0xFFFFFFFFu);
        if (lane == 0u) {
            part_val[size_t(row) * size_t(p.num_chunks) + chunk] = gm;
            part_id[size_t(row) * size_t(p.num_chunks) + chunk] = gi;
        }
    }
}

// Stage 2: Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_argmax_s2_f32(
    const device float* part_val [[buffer(0)]],
    const device uint32_t* part_id [[buffer(1)]],
    device uint32_t* out_id [[buffer(2)]],
    constant GlimmerTopkParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const size_t base = size_t(row) * size_t(p.num_chunks);
    const float lv = (tid < p.num_chunks) ? part_val[base + tid] : -INFINITY;
    const uint li = (tid < p.num_chunks) ? part_id[base + tid] : 0xFFFFFFFFu;
    const float sm = simd_max(lv);
    const uint si = simd_min((lv == sm) ? li : 0xFFFFFFFFu);
    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
        const uint ti = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
        const float gm = simd_max(tv);
        const uint gi = simd_min((tv == gm) ? ti : 0xFFFFFFFFu);
        if (lane == 0u) out_id[row] = gi;
    }
}

// ============================================================================
// 7. Full-Precision BF16 DFlash-2 Speculative Drafter Kernels
//    (5L, H=6656, I=19968, 32Q/8KV, d=128, B=16, P=15, V=202048)
// ============================================================================

// Write projected context K/V into DFlash2 sliding-window ring `[window_size=2048, 8, 128]`:
// plain RMSNorm `k_norm` (no +1) + full NeoX RoPE (theta = 500000).
// Grid: (n_kv_heads = 8, n_tokens = M, 1), TG: (32, 1, 1)
kernel void glimmer_dflash_ctx_kv_write(
    const device bfloat* k_in [[buffer(0)]],
    const device bfloat* v_in [[buffer(1)]],
    const device bfloat* k_norm_w [[buffer(2)]],
    device bfloat* k_ring [[buffer(3)]],
    device bfloat* v_ring [[buffer(4)]],
    const device uint32_t* positions [[buffer(5)]],
    constant GlimmerDflashAttnParams& p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg.x;
    const uint row = tg.y;
    if (kvh >= p.n_kv_heads || row >= p.n_tokens) return;
    const uint D = p.head_dim; // 128
    const uint pos = positions[row];
    const uint ring_idx = pos % p.window_size;

    const device bfloat* ks = k_in + (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
    const device bfloat* vs = v_in + (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
    const size_t dst_off = (size_t(ring_idx) * size_t(p.n_kv_heads) + kvh) * size_t(D);
    device bfloat* kd = k_ring + dst_off;
    device bfloat* vd = v_ring + dst_off;

    float v0 = float(ks[lane + 0u]);
    float v1 = float(ks[lane + 32u]);
    float v2 = float(ks[lane + 64u]);
    float v3 = float(ks[lane + 96u]);
    const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) / float(D) + p.eps);
    v0 = v0 * inv_rms * float(k_norm_w[lane + 0u]);
    v1 = v1 * inv_rms * float(k_norm_w[lane + 32u]);
    v2 = v2 * inv_rms * float(k_norm_w[lane + 64u]);
    v3 = v3 * inv_rms * float(k_norm_w[lane + 96u]);

    glimmer_apply_neox_rope_pair(v0, v2, lane, D, pos, p.rope_theta);
    glimmer_apply_neox_rope_pair(v1, v3, lane + 32u, D, pos, p.rope_theta);

    kd[lane + 0u] = bfloat(v0);  vd[lane + 0u] = vs[lane + 0u];
    kd[lane + 32u] = bfloat(v1); vd[lane + 32u] = vs[lane + 32u];
    kd[lane + 64u] = bfloat(v2); vd[lane + 64u] = vs[lane + 64u];
    kd[lane + 96u] = bfloat(v3); vd[lane + 96u] = vs[lane + 96u];
}

// DFlash2 Grouped Dynamic Causal Conv Prepare (side 0), arbitrary H (6656), G (416):
//   y[t, c] = sum_{j=0..1, t%B>=j} (base0[j, c] + proj[t, 0, j, g]) * x[t - j, c]
//   d1[t, j, g] = proj[t, 1, j, g]
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_dflash_conv_prepare(
    const device bfloat* proj [[buffer(0)]],   // [rows, 4 * G] = [rows, 1664]
    const device bfloat* x_in [[buffer(1)]],   // [rows, 6656]
    const device bfloat* base0 [[buffer(2)]],  // [2, 6656]
    device bfloat* y_out [[buffer(3)]],        // [rows, 6656]
    device bfloat* d1_out [[buffer(4)]],       // [rows, 2, 416]
    constant GlimmerDflashConvParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.rows) return;
    const uint H = p.hidden_size; // 6656
    const uint G = p.num_groups;  // 416
    const uint pos = row % p.block_size;
    const device bfloat* pr = proj + size_t(row) * size_t(4u * G);
    device bfloat* d1r = d1_out + size_t(row) * size_t(2u * G);

    for (uint i = tid; i < 2u * G; i += 256u) {
        d1r[i] = pr[2u * G + i];
    }

    const device bfloat* xr0 = x_in + size_t(row) * size_t(H);
    const device bfloat* xr1 = (pos >= 1u) ? (x_in + size_t(row - 1u) * size_t(H)) : nullptr;
    device bfloat* yr = y_out + size_t(row) * size_t(H);

    for (uint c = tid; c < H; c += 256u) {
        const uint g = c / p.group_size;
        const float d0_0 = float(pr[0u * G + g]);
        float a = (float(base0[c]) + d0_0) * float(xr0[c]);
        if (pos >= 1u) {
            const float d0_1 = float(pr[1u * G + g]);
            a = fma(float(base0[H + c]) + d0_1, float(xr1[c]), a);
        }
        yr[c] = bfloat(a);
    }
}

// DFlash2 Fused Conv Finish (side 1) + Residual Add + Next Plain RMSNorm (H = 6656, G = 416).
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_dflash_conv_finish_add_rms(
    const device bfloat* x_in [[buffer(0)]],        // [rows, 6656]
    const device bfloat* d1_in [[buffer(1)]],       // [rows, 2, 416]
    const device bfloat* base1 [[buffer(2)]],       // [2, 6656]
    device bfloat* residual [[buffer(3)]],          // [rows, 6656] (in/out)
    const device bfloat* next_norm_w [[buffer(4)]], // [6656] plain RMSNorm weight
    device bfloat* normed_out [[buffer(5)]],        // [rows, 6656]
    constant GlimmerDflashConvParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const uint H = p.hidden_size; // 6656
    const uint G = p.num_groups;  // 416
    const uint pos = row % p.block_size;
    const device bfloat* d1r = d1_in + size_t(row) * size_t(2u * G);
    const device bfloat* xr0 = x_in + size_t(row) * size_t(H);
    const device bfloat* xr1 = (pos >= 1u) ? (x_in + size_t(row - 1u) * size_t(H)) : nullptr;
    device bfloat* rr = residual + size_t(row) * size_t(H);

    float sum_sq = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        const uint g = c / p.group_size;
        const float d1_0 = float(d1r[0u * G + g]);
        float a = (float(base1[c]) + d1_0) * float(xr0[c]);
        if (pos >= 1u) {
            const float d1_1 = float(d1r[1u * G + g]);
            a = fma(float(base1[H + c]) + d1_1, float(xr1[c]), a);
        }
        const float s = float(bfloat(a)) + float(rr[c]);
        rr[c] = bfloat(s);
        sum_sq += s * s;
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float red[8];
    if (lane == 0u) red[sg] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float tot = (lane < 8u) ? red[lane] : 0.0f;
        tot = simd_sum(tot);
        if (lane == 0u) red[0] = rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = red[0];

    device bfloat* nr = normed_out + size_t(row) * size_t(H);
    for (uint c = tid; c < H; c += 256u) {
        nr[c] = bfloat(float(rr[c]) * inv_rms * float(next_norm_w[c]));
    }
}

// In-place DFlash2 Q/K Plain RMSNorm + Full NeoX RoPE (`n_heads=32, n_kv_heads=8, d=128`).
// Grid: (n_heads + n_kv_heads = 40, n_tokens = 16, 1), TG: (32, 1, 1)
kernel void glimmer_dflash_qk_rope(
    device bfloat* q_buf [[buffer(0)]],
    device bfloat* k_buf [[buffer(1)]],
    const device bfloat* q_norm_w [[buffer(2)]],
    const device bfloat* k_norm_w [[buffer(3)]],
    const device uint32_t* positions [[buffer(4)]],
    constant GlimmerDflashAttnParams& p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint unit = tg.x;
    const uint row = tg.y;
    if (row >= p.n_tokens) return;
    const uint D = p.head_dim; // 128
    const uint pos = positions[row];

    device bfloat* ptr;
    const device bfloat* nw;
    if (unit < p.n_heads) {
        ptr = q_buf + (size_t(row) * size_t(p.n_heads) + unit) * size_t(D);
        nw = q_norm_w;
    } else {
        const uint kvh = unit - p.n_heads;
        if (kvh >= p.n_kv_heads) return;
        ptr = k_buf + (size_t(row) * size_t(p.n_kv_heads) + kvh) * size_t(D);
        nw = k_norm_w;
    }

    float v0 = float(ptr[lane + 0u]);
    float v1 = float(ptr[lane + 32u]);
    float v2 = float(ptr[lane + 64u]);
    float v3 = float(ptr[lane + 96u]);
    const float inv_rms = rsqrt(simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3) / float(D) + p.eps);
    v0 = v0 * inv_rms * float(nw[lane + 0u]);
    v1 = v1 * inv_rms * float(nw[lane + 32u]);
    v2 = v2 * inv_rms * float(nw[lane + 64u]);
    v3 = v3 * inv_rms * float(nw[lane + 96u]);

    glimmer_apply_neox_rope_pair(v0, v2, lane, D, pos, p.rope_theta);
    glimmer_apply_neox_rope_pair(v1, v3, lane + 32u, D, pos, p.rope_theta);

    ptr[lane + 0u] = bfloat(v0);
    ptr[lane + 32u] = bfloat(v1);
    ptr[lane + 64u] = bfloat(v2);
    ptr[lane + 96u] = bfloat(v3);
}

// DFlash2 4:1 GQA Split-K Sliding-Window Attention (`n_heads=32, n_kv_heads=8, block_size=16`).
// Note: `is_causal = false` inside the 16-token draft block (attends over context ring + ENTIRE block [0..B-1]!).
// Wait — check DFlash2 block attention mask: `is_causal = false` in `Muse-Glimmer-1.5-30B-assistant/config.json`!
// Every block token attends to `[win_start .. ctx_len-1]` in context ring AND all `block_size` self-block tokens!
// Grid: (n_kv_heads = 8, num_splits, n_tokens = 16), TG: (128, 1, 1) (1 SIMDgroup per Q head!)
kernel void glimmer_dflash_attn_splitk(
    const device bfloat* q_in [[buffer(0)]],   // [16, 32, 128]
    const device bfloat* k_blk [[buffer(1)]],  // [16, 8, 128]
    const device bfloat* v_blk [[buffer(2)]],  // [16, 8, 128]
    const device bfloat* k_ring [[buffer(3)]], // [2048, 8, 128]
    const device bfloat* v_ring [[buffer(4)]], // [2048, 8, 128]
    device float* split_o [[buffer(5)]],       // [16, 32, num_splits, 128]
    device float2* split_ml [[buffer(6)]],     // [16, 32, num_splits]
    constant GlimmerDflashAttnParams& p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg.x;
    const uint split_id = tg.y;
    const uint row = tg.z;
    const uint num_splits = max(1u, p.num_splits);
    if (kvh >= p.n_kv_heads || split_id >= num_splits || row >= p.n_tokens) return;

    const uint D = p.head_dim; // 128
    const uint d0 = lane * 4u;
    const uint h = kvh * 4u + sg; // 32 / 8 = 4 heads per KV head -> 1 SG per Q head!
    const float4 qv = float4(as_type<bfloat4>(*(const device uint2*)(q_in + (size_t(row) * size_t(p.n_heads) + h) * size_t(D) + d0))) * p.scale;

    const uint t = row % p.block_size;
    const uint blk_start = row - t;
    const uint q_pos = p.ctx_len + t;
    const uint win_start = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    const uint ctx_begin = min(win_start, p.ctx_len);
    const uint n_ctx = p.ctx_len - ctx_begin;
    // Non-causal across the draft block (`is_causal = false`): all `block_size` draft tokens attend to each other!
    const uint total_keys = n_ctx + p.block_size;

    const uint per_split = (total_keys + num_splits - 1u) / num_splits;
    const uint s_start = split_id * per_split;
    const uint s_end = min(total_keys, s_start + per_split);

    float4 ov = float4(0.0f);
    float m_val = -INFINITY;
    float l_val = 0.0f;

    for (uint step = s_start; step < s_end; ++step) {
        float4 kv, vv;
        if (step < n_ctx) {
            const uint ring_idx = (ctx_begin + step) % p.window_size;
            const size_t off = (size_t(ring_idx) * size_t(p.n_kv_heads) + kvh) * size_t(D) + d0;
            kv = float4(as_type<bfloat4>(*(const device uint2*)(k_ring + off)));
            vv = float4(as_type<bfloat4>(*(const device uint2*)(v_ring + off)));
        } else {
            const uint j = step - n_ctx;
            const size_t off = (size_t(blk_start + j) * size_t(p.n_kv_heads) + kvh) * size_t(D) + d0;
            kv = float4(as_type<bfloat4>(*(const device uint2*)(k_blk + off)));
            vv = float4(as_type<bfloat4>(*(const device uint2*)(v_blk + off)));
        }
        const float sc = simd_sum(dot(qv, kv));
        const float mn = max(m_val, sc);
        const float al = (m_val == -INFINITY) ? 0.0f : metal::exp(m_val - mn);
        const float w = metal::exp(sc - mn);
        l_val = l_val * al + w;
        m_val = mn;
        ov = fma(vv, w, ov * al);
    }

    const size_t base = (size_t(row) * size_t(p.n_heads) + h) * size_t(num_splits) + split_id;
    *(device float4*)(split_o + base * size_t(D) + d0) = ov;
    if (lane == 0u) split_ml[base] = float2(m_val, l_val);
}

// Combine Split-K partial (O, m, l) for DFlash2 (no output gate).
// Grid: (n_heads = 32, 2, n_tokens = 16), TG: (32, 1, 1)
kernel void glimmer_dflash_attn_combine(
    const device float* split_o [[buffer(0)]],
    const device float2* split_ml [[buffer(1)]],
    device bfloat* attn_out [[buffer(2)]],
    constant GlimmerDflashAttnParams& p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg.x;
    const uint half_d = tg.y;
    const uint row = tg.z;
    const uint num_splits = max(1u, p.num_splits);
    if (h >= p.n_heads || half_d >= 2u || row >= p.n_tokens) return;

    const uint D = p.head_dim;
    const size_t hs_base = (size_t(row) * size_t(p.n_heads) + h) * size_t(num_splits);
    const device float2* mlp = split_ml + hs_base;
    const uint d0 = half_d * 64u + lane * 2u;

    float gm = -INFINITY;
    for (uint s = 0u; s < num_splits; ++s) gm = max(gm, mlp[s].x);
    float gl = 0.0f;
    float2 acc = float2(0.0f);
    for (uint s = 0u; s < num_splits; ++s) {
        const float2 ml = mlp[s];
        if (ml.y > 0.0f) {
            const float w = metal::exp(ml.x - gm);
            gl += ml.y * w;
            const device float* op = split_o + (hs_base + s) * size_t(D) + d0;
            acc.x = fma(op[0], w, acc.x);
            acc.y = fma(op[1], w, acc.y);
        }
    }
    const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    device bfloat* dst = attn_out + (size_t(row) * size_t(p.n_heads) + h) * size_t(D) + d0;
    dst[0] = bfloat(acc.x * inv_l);
    dst[1] = bfloat(acc.y * inv_l);
}

// Parallel Exact Top-16 Stage 1 over BF16 logits `[rows, vocab_size <= 262144]` (lowest-ID tie-break!).
// Grid: (num_chunks = 256, rows, 1), TG: (256, 1, 1)
kernel void glimmer_topk16_s1_bf16(
    const device bfloat* logits [[buffer(0)]],
    device float* part_val [[buffer(1)]],
    device uint32_t* part_id [[buffer(2)]],
    constant GlimmerTopkParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint chunk = tg.x;
    const uint row = tg.y;
    if (chunk >= p.num_chunks || row >= p.rows) return;

    const uint V = p.vocab_size;
    const uint stride = p.num_chunks * 256u; // 65536
    const uint base_id = chunk * 256u + tid;
    const device bfloat* row_l = logits + size_t(row) * size_t(V);

    float v0 = (base_id + 0u * stride < V) ? float(row_l[base_id + 0u * stride]) : -INFINITY;
    float v1 = (base_id + 1u * stride < V) ? float(row_l[base_id + 1u * stride]) : -INFINITY;
    float v2 = (base_id + 2u * stride < V) ? float(row_l[base_id + 2u * stride]) : -INFINITY;
    float v3 = (base_id + 3u * stride < V) ? float(row_l[base_id + 3u * stride]) : -INFINITY;
    const uint i0 = base_id + 0u * stride;
    const uint i1 = base_id + 1u * stride;
    const uint i2 = base_id + 2u * stride;
    const uint i3 = base_id + 3u * stride;

    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    threadgroup uint32_t winner;

    const size_t out_off = (size_t(row) * size_t(p.num_chunks) + chunk) * size_t(p.top_k);
    for (uint k = 0u; k < p.top_k; ++k) {
        float lv = v0; uint li = i0;
        if (v1 > lv || (v1 == lv && i1 < li)) { lv = v1; li = i1; }
        if (v2 > lv || (v2 == lv && i2 < li)) { lv = v2; li = i2; }
        if (v3 > lv || (v3 == lv && i3 < li)) { lv = v3; li = i3; }

        const float sm = simd_max(lv);
        const uint best_sg_i = simd_min((lv == sm) ? li : 0xFFFFFFFFu);
        if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = best_sg_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint ti = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            const float gm = simd_max(tv);
            const uint gi = simd_min((tv == gm) ? ti : 0xFFFFFFFFu);
            if (lane == 0u) {
                winner = gi;
                part_val[out_off + k] = gm;
                part_id[out_off + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint win = winner;
        if (win == i0) v0 = -INFINITY;
        else if (win == i1) v1 = -INFINITY;
        else if (win == i2) v2 = -INFINITY;
        else if (win == i3) v3 = -INFINITY;
    }
}

// Parallel Exact Top-16 Stage 2: merges 256 sorted top-16 lists + optional unary logit transform.
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_topk16_s2(
    const device float* part_val [[buffer(0)]],
    const device uint32_t* part_id [[buffer(1)]],
    device uint32_t* topk_id [[buffer(2)]],
    device float* topk_val [[buffer(3)]],
    constant GlimmerTopkParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const uint K = p.top_k;
    const size_t base = (size_t(row) * size_t(p.num_chunks) + tid) * size_t(K);
    uint ptr = 0u;
    float cur_v = (tid < p.num_chunks) ? part_val[base] : -INFINITY;
    uint cur_i = (tid < p.num_chunks) ? part_id[base] : 0xFFFFFFFFu;

    threadgroup float sg_v[8];
    threadgroup uint32_t sg_i[8];
    threadgroup uint32_t winner;

    const size_t out_off = size_t(row) * size_t(K);
    for (uint k = 0u; k < K; ++k) {
        const float sm = simd_max(cur_v);
        const uint best_sg_i = simd_min((cur_v == sm) ? cur_i : 0xFFFFFFFFu);
        if (lane == 0u) { sg_v[sg] = sm; sg_i[sg] = best_sg_i; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float tv = (lane < 8u) ? sg_v[lane] : -INFINITY;
            const uint ti = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
            const float gm = simd_max(tv);
            const uint gi = simd_min((tv == gm) ? ti : 0xFFFFFFFFu);
            if (lane == 0u) {
                winner = gi;
                float uval = gm * p.output_multiplier;
                if (p.final_logit_softcap > 0.0f) {
                    uval = p.final_logit_softcap * metal::tanh(uval / p.final_logit_softcap);
                }
                topk_val[out_off + k] = uval;
                topk_id[out_off + k] = gi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (cur_i == winner && tid < p.num_chunks) {
            ptr += 1u;
            if (ptr < K) {
                cur_v = part_val[base + ptr];
                cur_i = part_id[base + ptr];
            } else {
                cur_v = -INFINITY;
                cur_i = 0xFFFFFFFFu;
            }
        }
    }
}

// DFlash2 CandidateSelector Greedy Path Walk (rank=256 = 32 lanes x 8 dims/lane).
// Alignment-safe for raw mmap'd safetensors codebooks.
// Grid: (1, 1, 1), TG: (32, 1, 1)
kernel void glimmer_dflash_selector_walk(
    const device uint32_t* cand_ids [[buffer(0)]],   // [15, 16]
    const device float* unary_logits [[buffer(1)]],  // [15, 16]
    const device bfloat* h_proj [[buffer(2)]],       // [15, 256]
    const device bfloat* pred_cb [[buffer(3)]],      // [202048, 256]
    const device bfloat* succ_cb [[buffer(4)]],      // [202048, 256]
    device uint32_t* draft_tokens_out [[buffer(5)]], // [15]
    constant GlimmerDflashWalkParams& p [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint R = p.rank; // 256
    const uint r0 = lane * 8u;
    uint prev_tok = p.anchor_token;

    for (uint e = 0u; e < p.n_slots; ++e) {
        const device bfloat* hp = h_proj + size_t(e) * size_t(R) + r0;
        const device bfloat* pp = pred_cb + size_t(prev_tok) * size_t(R) + r0;
        float ph[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) ph[j] = float(hp[j]) * float(pp[j]);

        float best_sc = -INFINITY;
        uint best_tok = cand_ids[size_t(e) * size_t(p.top_k)];
        for (uint c = 0u; c < p.top_k; ++c) {
            const uint cid = cand_ids[size_t(e) * size_t(p.top_k) + c];
            const device bfloat* sp = succ_cb + size_t(cid) * size_t(R) + r0;
            float partial = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) partial = fma(ph[j], float(sp[j]), partial);
            const float dp = simd_sum(partial);
            const float sc = unary_logits[size_t(e) * size_t(p.top_k) + c] + dp;
            if (sc > best_sc) {
                best_sc = sc;
                best_tok = cid;
            }
        }
        prev_tok = best_tok;
        if (lane == 0u) draft_tokens_out[e] = best_tok;
    }
}

#include "glimmer_vision.metal"
