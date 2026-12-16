// ============================================================================
// qwen4_vision.metal — Metal 4.0 (NAX) Qwen3-VL Vision Tower + M-RoPE helpers
// (Qwen4-35B-A3B: 27 ViT blocks, hidden 1152, 16 heads x 72, 2x2 patch merger -> 2048)
//
// Included from `qwen4.metal` so the tower shares the engine's single Metal context
// and command buffer. Dense projections reuse the shared `kiln_gemm_bf16_nax` NAX
// GEMM (`shaders/include/kiln_nax_gemm.h`, bias folded before a single rounding,
// matching MLX `addmm`). Elementwise kernels reproduce the MLX reference rounding
// points (bf16 per op, f32 RoPE, `mx.fast.layer_norm`, MLX `erf`).
// ============================================================================

#include "include/kiln_nax_gemm.h"

namespace q4v {

inline float rb(float v) {
    return float(bfloat(v));
}

// MLX `expm1f` (Norbert Juffa), compiled with safe FP so the double-float
// canonicalization below is not reassociated by fast-math.
inline float expm1f_scaled_unchecked(float a, float b) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    float f, j, r, s, t, u, v, x, y;
    int i;
    j = metal::fma(1.442695f, a, 12582912.f);
    j = j - 12582912.0f;
    i = (int)j;
    f = metal::fma(j, -6.93145752e-1f, a);
    s = f * f;
    if (a == 0.0f) s = a;
    r = 1.97350979e-4f;
    r = metal::fma(r, f, 1.39309070e-3f);
    r = metal::fma(r, f, 8.33343994e-3f);
    r = metal::fma(r, f, 4.16668020e-2f);
    r = metal::fma(r, f, 1.66666716e-1f);
    r = metal::fma(r, f, 4.99999970e-1f);
    u = (j == 1) ? (f + 0.5f) : f;
    v = metal::fma(r, s, u);
    s = 0.5f * b;
    t = metal::ldexp(s, i);
    y = t - s;
    x = (t - y) - s;
    r = metal::fma(v, t, x) + y;
    r = r + r;
    if (j == 0) r = v;
    if (j == 1) r = v + v;
    return r;
}

inline float expm1f(float a) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    float r = expm1f_scaled_unchecked(a, 1.0f);
    if (metal::abs(a - 1.0f) > 88.0f) {
        r = metal::precise::pow(2.0f, a);
        r = metal::fma(r, r, -1.0f);
    }
    return r;
}

// MLX `erf` (faithfully rounded erff approximation).
inline float erf(float a) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    float r, s, t, u;
    t = metal::abs(a);
    s = a * a;
    if (t > 0.927734375f) {
        r = metal::fma(-1.72853470e-5f, t, 3.83197126e-4f);
        u = metal::fma(-3.88396438e-3f, t, 2.42546219e-2f);
        r = metal::fma(r, s, u);
        r = metal::fma(r, t, -1.06777877e-1f);
        r = metal::fma(r, t, -6.34846687e-1f);
        r = metal::fma(r, t, -1.28717512e-1f);
        r = metal::fma(r, t, -t);
        r = -expm1f(r);
        r = metal::copysign(r, a);
    } else {
        r = -5.96761703e-4f;
        r = metal::fma(r, s, 4.99119423e-3f);
        r = metal::fma(r, s, -2.67681349e-2f);
        r = metal::fma(r, s, 1.12819925e-1f);
        r = metal::fma(r, s, -3.76125336e-1f);
        r = metal::fma(r, s, 1.28379166e-1f);
        r = metal::fma(r, a, a);
    }
    return r;
}

// `nn.GELU(approx="tanh")` under `mx.compile`: every intermediate is a bf16 array.
inline float gelu_tanh_bf16(float x) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const float c0 = float(bfloat(0.044715f));
    const float c1 = float(bfloat(0.7978845608028654f));
    const float x3 = rb(metal::precise::pow(x, 3.0f));
    const float a = rb(c0 * x3);
    const float s = rb(x + a);
    const float k = rb(c1 * s);
    const float t = rb(metal::precise::tanh(k));
    const float u = rb(1.0f + t);
    const float h = rb(0.5f * x);
    return h * u;
}

// `nn.GELU()` (exact): `x * (1 + erf(x / sqrt(2))) / 2` with bf16 intermediates.
inline float gelu_erf_bf16(float x) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const float sq2 = float(bfloat(1.4142135623730951f));
    const float a = rb(metal::precise::divide(x, sq2));
    const float e = rb(q4v::erf(a));
    const float b = rb(1.0f + e);
    const float c = rb(x * b);
    return c * 0.5f;
}

} // namespace q4v

// ----------------------------------------------------------------------------
// V1. Patch embed epilogue + bilinear position embedding (merge-block order).
//   x = bf16(bf16(conv + bias) + pos),  pos = ((p0 + p1) + p2) + p3,  p_i = bf16(E[idx_i] * w_i)
// Grid: (n_patches, 1, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4v_patch_finish(
    const device bfloat* conv [[buffer(0)]],        // [N, 1152] (GEMM output, no bias)
    const device bfloat* bias [[buffer(1)]],        // [1152]
    const device bfloat* pos_table [[buffer(2)]],   // [2304, 1152]
    const device uint4* pos_idx [[buffer(3)]],      // [N] 4 bilinear row indices
    const device uint2* pos_w [[buffer(4)]],        // [N] 4 bf16 weights (packed)
    device bfloat* x_out [[buffer(5)]],             // [N, 1152]
    constant Q4VisPatchParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
#pragma METAL fp contract(off)
    if (row >= p.n_patches) return;
    const uint H = p.hidden;
    const uint4 idx = pos_idx[row];
    const float4 w = float4(as_type<bfloat4>(pos_w[row]));
    const device bfloat* e0 = pos_table + size_t(idx.x) * H;
    const device bfloat* e1 = pos_table + size_t(idx.y) * H;
    const device bfloat* e2 = pos_table + size_t(idx.z) * H;
    const device bfloat* e3 = pos_table + size_t(idx.w) * H;
    const size_t base = size_t(row) * H;
    for (uint d = tid; d < H; d += 128u) {
        const float x = q4v::rb(float(conv[base + d]) + float(bias[d]));
        const float p0 = q4v::rb(float(e0[d]) * w.x);
        const float p1 = q4v::rb(float(e1[d]) * w.y);
        const float p2 = q4v::rb(float(e2[d]) * w.z);
        const float p3 = q4v::rb(float(e3[d]) * w.w);
        const float pos = q4v::rb(q4v::rb(q4v::rb(p0 + p1) + p2) + p3);
        x_out[base + d] = bfloat(x + pos);
    }
}

// ----------------------------------------------------------------------------
// V2. (Optional residual add +) LayerNorm (`mx.fast.layer_norm`, eps 1e-6, affine).
//   add_residual: x = bf16(x + t) (written back), then y = bf16(bf16(w * bf16(norm(x))) + b)
// Grid: (rows, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4v_add_layernorm(
    device bfloat* x [[buffer(0)]],                 // [rows, dim] residual stream
    const device bfloat* t [[buffer(1)]],           // [rows, dim] branch output (add_residual)
    const device bfloat* w [[buffer(2)]],           // [dim]
    const device bfloat* b [[buffer(3)]],           // [dim]
    device bfloat* y [[buffer(4)]],                 // [rows, dim]
    constant Q4VisLnParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    constexpr uint MAX_PER = 8u; // dim <= 2048
    threadgroup float red[8];
    const uint D = p.dim;
    const size_t base = size_t(row) * D;
    float v[MAX_PER];
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < MAX_PER; ++j) {
        const uint d = tid + j * 256u;
        float val = 0.0f;
        if (d < D) {
            val = float(x[base + d]);
            if (p.add_residual != 0u) {
                val = q4v::rb(val + float(t[base + d]));
                x[base + d] = bfloat(val);
            }
            sum += val;
        }
        v[j] = val;
    }
    sum = simd_sum(sum);
    if (lane == 0u) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) tot += red[i];
    const float mean = metal::precise::divide(tot, float(D));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < MAX_PER; ++j) {
        const uint d = tid + j * 256u;
        if (d < D) {
            const float c = v[j] - mean;
            v[j] = c;
            var += c * c;
        }
    }
    var = simd_sum(var);
    if (lane == 0u) red[sg] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float vt = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) vt += red[i];
    const float normalizer = metal::precise::rsqrt(metal::precise::divide(vt, float(D)) + p.eps);

    #pragma unroll
    for (uint j = 0u; j < MAX_PER; ++j) {
        const uint d = tid + j * 256u;
        if (d < D) {
            const float n = q4v::rb(v[j] * normalizer);
            const float wn = q4v::rb(float(w[d]) * n);
            y[base + d] = bfloat(wn + float(b[d]));
        }
    }
}

// ----------------------------------------------------------------------------
// V3. Split fused QKV, apply 2-D vision RoPE (rows: freqs[0:18], cols: freqs[18:36]) to Q/K
// and write zero-padded [N, 16, 96] Q/K/V tiles for the NAX attention kernel.
// Merge-block order: patch n -> block (n >> 2), intra (n & 3) -> (row, col).
// Grid: (n_patches, n_heads, 1), TG: (96, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4v_rope_split(
    const device bfloat* qkv [[buffer(0)]],         // [N, 3 * 1152]
    device bfloat* q_out [[buffer(1)]],             // [N, 16, 96]
    device bfloat* k_out [[buffer(2)]],             // [N, 16, 96]
    device bfloat* v_out [[buffer(3)]],             // [N, 16, 96]
    constant Q4VisRopeParams& p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
    const uint n = tg.x;
    const uint h = tg.y;
    if (n >= p.n_patches || h >= p.n_heads) return;
    const uint HD = p.head_dim;          // 72
    const uint half_d = HD >> 1;         // 36
    const uint quarter = half_d >> 1;    // 18
    const size_t out_off = (size_t(n) * p.n_heads + h) * p.pad_dim + d;
    if (d >= HD) {
        if (d < p.pad_dim) {
            q_out[out_off] = bfloat(0.0f);
            k_out[out_off] = bfloat(0.0f);
            v_out[out_off] = bfloat(0.0f);
        }
        return;
    }
    const uint gwm = p.grid_w >> 1;
    const uint blk = n >> 2;
    const uint intra = n & 3u;
    const uint row = (blk / gwm) * 2u + (intra >> 1);
    const uint col = (blk % gwm) * 2u + (intra & 1u);

    const uint j = d % half_d;
    const uint fj = (j < quarter) ? j : (j - quarter);
    const float pos = float((j < quarter) ? row : col);
    const float expo = metal::precise::divide(float(2u * fj), float(half_d));
    const float inv_freq = metal::precise::divide(1.0f, metal::precise::pow(p.theta, expo));
    const float ang = pos * inv_freq;
    const float cs = metal::precise::cos(ang);
    const float sn = metal::precise::sin(ang);

    const size_t hid = size_t(p.n_heads) * HD;
    const size_t base = size_t(n) * 3u * hid + size_t(h) * HD;
    const device bfloat* qs = qkv + base;
    const device bfloat* ks = qkv + base + hid;
    const device bfloat* vs = qkv + base + 2u * hid;
    const uint pd = (d < half_d) ? (d + half_d) : (d - half_d);
    const float sgn = (d < half_d) ? -1.0f : 1.0f;

    const float qa = float(qs[d]) * cs;
    const float qb = (sgn * float(qs[pd])) * sn;
    const float ka = float(ks[d]) * cs;
    const float kb = (sgn * float(ks[pd])) * sn;
    q_out[out_off] = bfloat(qa + qb);
    k_out[out_off] = bfloat(ka + kb);
    v_out[out_off] = vs[d];
}

// ----------------------------------------------------------------------------
// V4. Bidirectional NAX flash attention over one image (head_dim 72 zero-padded to 96).
// Grid: (ceil(N / 32), n_heads, 1), TG: (64, 1, 1) — 2 SIMDgroups x 16 query rows.
// ----------------------------------------------------------------------------
namespace q4v_fa {
constant constexpr uint BQ = 16u;
constant constexpr uint BK = 32u;
constant constexpr uint STEP = 32u;
constant constexpr uint DP = 96u;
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

template <bool FullQ, bool FullK>
inline void step_tile(
    TensorBf16 q_ten,
    TensorBf16 k_ten,
    TensorBf16 v_ten,
    uint col_base,
    uint qrow,
    uint k_start,
    uint n_kv,
    float scale_log2,
    thread float2& peak_state,
    thread float2& mass_state,
    thread OutAcc& out0,
    thread OutAcc& out1,
    thread OutAcc& out2
) {
    using QSlice = decltype(q_ten.template slice<STEP, BQ>(0, 0));
    using KSlice = decltype(k_ten.template slice<STEP, BK>(0, 0));
    auto scores = QK{}.template get_destination_cooperative_tensor<QSlice, KSlice, float>();
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) scores[i] = 0.0f;

    #pragma unroll
    for (uint d = 0; d < DP; d += STEP) {
        if constexpr (FullQ && FullK) {
            auto qs = q_ten.template slice<STEP, BQ>(col_base + d, qrow);
            auto ks = k_ten.template slice<STEP, BK>(col_base + d, k_start);
            QK{}.run(qs, ks, scores);
        } else if constexpr (FullQ && !FullK) {
            auto qs = q_ten.template slice<STEP, BQ>(col_base + d, qrow);
            auto ks = k_ten.slice(col_base + d, k_start);
            QK{}.run(qs, ks, scores);
        } else if constexpr (!FullQ && FullK) {
            auto qs = q_ten.slice(col_base + d, qrow);
            auto ks = k_ten.template slice<STEP, BK>(col_base + d, k_start);
            QK{}.run(qs, ks, scores);
        } else {
            auto qs = q_ten.slice(col_base + d, qrow);
            auto ks = k_ten.slice(col_base + d, k_start);
            QK{}.run(qs, ks, scores);
        }
    }

    float2 next_peak = peak_state;
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) {
        const auto ij = scores.get_multidimensional_index(i);
        const uint k_pos = k_start + uint(ij[0]);
        const float sc = (k_pos < n_kv) ? (scores[i] * scale_log2) : -INFINITY;
        scores[i] = sc;
        const uint r = (i % 8u) / 4u;
        next_peak[r] = max(next_peak[r], sc);
    }
    next_peak = max(next_peak, simd_shuffle_xor(next_peak, 1));
    next_peak = max(next_peak, simd_shuffle_xor(next_peak, 8));

    const float2 carry = fast::exp2(peak_state - next_peak);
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
    }

    if constexpr (FullK) {
        auto v0 = v_ten.template slice<DC, BK>(col_base, k_start);
        auto v1 = v_ten.template slice<DC, BK>(col_base + DC, k_start);
        auto v2 = v_ten.template slice<DC, BK>(col_base + 2u * DC, k_start);
        PV{}.run(probs, v0, out0);
        PV{}.run(probs, v1, out1);
        PV{}.run(probs, v2, out2);
    } else {
        auto v0 = v_ten.slice(col_base, k_start);
        auto v1 = v_ten.slice(col_base + DC, k_start);
        auto v2 = v_ten.slice(col_base + 2u * DC, k_start);
        PV{}.run(probs, v0, out0);
        PV{}.run(probs, v1, out1);
        PV{}.run(probs, v2, out2);
    }
}
} // namespace q4v_fa

kernel void q4v_attn_nax(
    device bfloat* q_in [[buffer(0)]],              // [N, 16, 96]
    device bfloat* k_in [[buffer(1)]],              // [N, 16, 96]
    device bfloat* v_in [[buffer(2)]],              // [N, 16, 96]
    device bfloat* attn_out [[buffer(3)]],          // [N, 16 * 72]
    constant Q4VisAttnParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    using namespace q4v_fa;
    const uint h = group.y;
    const uint qrow = group.x * 32u + sg * BQ;
    if (h >= p.n_heads || qrow >= p.n_tokens) return;

    const uint stride = p.n_heads * DP;
    TensorBf16 q_ten(q_in, dextents<int, 2>(int(stride), int(p.n_tokens)));
    TensorBf16 k_ten(k_in, dextents<int, 2>(int(stride), int(p.n_tokens)));
    TensorBf16 v_ten(v_in, dextents<int, 2>(int(stride), int(p.n_tokens)));

    float2 peak_state = float2(-INFINITY);
    float2 mass_state = float2(0.0f);
    OutAcc out0 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    OutAcc out1 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    OutAcc out2 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    #pragma unroll
    for (uint i = 0; i < out0.get_capacity(); ++i) {
        out0[i] = 0.0f;
        out1[i] = 0.0f;
        out2[i] = 0.0f;
    }

    const float scale_log2 = p.scale * M_LOG2E_F;
    const uint col = h * DP;
    const uint n_kv = p.n_tokens;
    const bool full_q = (qrow + BQ <= p.n_tokens);

    uint k_start = 0u;
    if (full_q) {
        for (; k_start + BK <= n_kv; k_start += BK) {
            step_tile<true, true>(q_ten, k_ten, v_ten, col, qrow, k_start, n_kv, scale_log2, peak_state, mass_state, out0, out1, out2);
        }
        if (k_start < n_kv) {
            step_tile<true, false>(q_ten, k_ten, v_ten, col, qrow, k_start, n_kv, scale_log2, peak_state, mass_state, out0, out1, out2);
        }
    } else {
        for (; k_start + BK <= n_kv; k_start += BK) {
            step_tile<false, true>(q_ten, k_ten, v_ten, col, qrow, k_start, n_kv, scale_log2, peak_state, mass_state, out0, out1, out2);
        }
        if (k_start < n_kv) {
            step_tile<false, false>(q_ten, k_ten, v_ten, col, qrow, k_start, n_kv, scale_log2, peak_state, mass_state, out0, out1, out2);
        }
    }

    const float2 inv_mass = float2(
        (mass_state.x > 0.0f) ? (1.0f / mass_state.x) : 0.0f,
        (mass_state.y > 0.0f) ? (1.0f / mass_state.y) : 0.0f
    );
    const uint HD = p.head_dim;
    #pragma unroll
    for (uint i = 0; i < out0.get_capacity(); ++i) {
        const auto idx = out0.get_multidimensional_index(i);
        const uint row = qrow + uint(idx[1]);
        if (row < p.n_tokens) {
            const float im = inv_mass[(i % 8u) / 4u];
            const uint d0 = uint(idx[0]);
            const size_t base = (size_t(row) * p.n_heads + h) * HD;
            attn_out[base + d0] = bfloat(out0[i] * im);
            attn_out[base + DC + d0] = bfloat(out1[i] * im);
            if (2u * DC + d0 < HD) attn_out[base + 2u * DC + d0] = bfloat(out2[i] * im);
        }
    }
}

// ----------------------------------------------------------------------------
// V5. In-place GELU (mode 0: tanh approximation, mode 1: exact erf) with bf16 intermediates.
// Grid: (ceil(n / 256), 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4v_gelu(
    device bfloat* x [[buffer(0)]],
    constant Q4VisGeluParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_elems) return;
    const float v = float(x[gid]);
    x[gid] = bfloat((p.mode == 0u) ? q4v::gelu_tanh_bf16(v) : q4v::gelu_erf_bf16(v));
}

// ----------------------------------------------------------------------------
// V6. Scatter vision embeddings into the token embedding stream (masked_scatter at
// `<|image_pad|>` rows). `src_rows[r] < 0` keeps the text embedding.
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void q4_vis_embed_inject(
    const device int32_t* src_rows [[buffer(0)]],   // [M]
    const device bfloat* vis_emb [[buffer(1)]],     // [n_vis, 2048]
    device bfloat* dst [[buffer(2)]],               // [M, hc, 2048]
    constant Q4VisInjectParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.n_tokens) return;
    const int src = src_rows[row];
    if (src < 0) return;
    const uint H = p.hidden_size;
    const device bfloat* s = vis_emb + size_t(src) * H;
    device bfloat* d = dst + size_t(row) * size_t(H * p.hc_count);
    for (uint i = tid; i < H; i += 256u) {
        const bfloat v = s[i];
        for (uint c = 0; c < p.hc_count; ++c) d[c * H + i] = v;
    }
}
