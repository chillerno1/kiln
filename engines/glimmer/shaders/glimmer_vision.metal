// ============================================================================
// glimmer_vision.metal — Metal 4.0 (NAX) Muse Glimmer 1.5 Perception Encoder
// (50-layer ViT-G/14: hidden=1536, intermediate=8960, 16 heads x 96,
//  2D axial RoPE, window/full segmented NAX attention, 2x2 pixel_shuffle,
//  vision_adapter + vision_projection + weightless perception_emb_norm)
// ============================================================================

namespace gvis {

inline float expm1f_scaled(float a, float b) {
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
    float r = expm1f_scaled(a, 1.0f);
    if (metal::abs(a - 1.0f) > 88.0f) {
        r = metal::precise::pow(2.0f, a);
        r = metal::fma(r, r, -1.0f);
    }
    return r;
}

inline float erf_approx(float a) {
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

inline float gelu_exact(float x) {
    return 0.5f * x * (1.0f + erf_approx(x * 0.7071067811865475244f));
}

} // namespace gvis

// V1. Add bilinear interpolated 2D position embedding to patch projection output.
// `x_out[row, d] = bfloat(float(patch_out[row, d]) + float(bfloat(sum_{k=0..3} pos_table[idx[k], d] * w[k])))`
// Grid: (n_patches, 1, 1), TG: (256, 1, 1)
kernel void glimmer_vis_patch_finish(
    const device bfloat* patch_out [[buffer(0)]],   // [N, 1536]
    const device bfloat* pos_table [[buffer(1)]],   // [1024, 1536]
    const device uint4* pos_idx [[buffer(2)]],      // [N]
    const device float4* pos_w [[buffer(3)]],       // [N]
    device bfloat* x_out [[buffer(4)]],             // [N, 1536]
    constant GlimmerVisPatchParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.n_patches) return;
    const uint H = p.hidden;
    const uint4 idx = pos_idx[row];
    const float4 w = pos_w[row];
    const device bfloat* e0 = pos_table + size_t(idx.x) * size_t(H);
    const device bfloat* e1 = pos_table + size_t(idx.y) * size_t(H);
    const device bfloat* e2 = pos_table + size_t(idx.z) * size_t(H);
    const device bfloat* e3 = pos_table + size_t(idx.w) * size_t(H);
    const size_t base = size_t(row) * size_t(H);
    for (uint d = tid; d < H; d += 256u) {
        const float pos = float(e0[d]) * w.x + float(e1[d]) * w.y + float(e2[d]) * w.z + float(e3[d]) * w.w;
        x_out[base + d] = bfloat(float(patch_out[base + d]) + float(bfloat(pos)));
    }
}

// V2. Optional residual add + affine LayerNorm (dim <= 2048, e.g. 1536).
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_vis_add_layernorm(
    device bfloat* x [[buffer(0)]],         // [rows, dim] residual stream (in/out)
    const device bfloat* t [[buffer(1)]],   // [rows, dim] branch output (used if add_residual != 0)
    const device bfloat* w [[buffer(2)]],   // [dim]
    const device bfloat* b [[buffer(3)]],   // [dim]
    device bfloat* y [[buffer(4)]],         // [rows, dim]
    constant GlimmerVisLnParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    constexpr uint MAX_PER = 8u; // 256 * 8 = 2048 >= 1536
    threadgroup float red[8];
    const uint D = p.dim;
    const size_t base = size_t(row) * size_t(D);
    float v[MAX_PER];
    float sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < MAX_PER; ++j) {
        const uint d = tid + j * 256u;
        float val = 0.0f;
        if (d < D) {
            val = float(x[base + d]);
            if (p.add_residual != 0u) {
                val = float(bfloat(val + float(t[base + d])));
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
    const float mean = tot / float(D);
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
    const float inv_std = rsqrt(vt / float(D) + p.eps);

    #pragma unroll
    for (uint j = 0u; j < MAX_PER; ++j) {
        const uint d = tid + j * 256u;
        if (d < D) {
            y[base + d] = bfloat(v[j] * inv_std * float(w[d]) + float(b[d]));
        }
    }
}

// V3. In-place 2D axial RoPE on separate Q and K `[N, 16, 96]` using pre-ordered `pos_ids[N, 2]`.
// Matches `MuseGlimmerVisionRotaryEmbedding` + `apply_rotary_pos_emb_vision`:
//   spatial_dim = 48, quarter = 24; freq[0..23] = pos_ids[n, 0] * inv_freq, freq[24..47] = pos_ids[n, 1] * inv_freq;
//   emb = cat([freq, freq], dim=-1), rotate_half: (-x2, x1).
// Grid: (n_patches, n_heads, 1), TG: (96, 1, 1)
kernel void glimmer_vis_rope_qk(
    device bfloat* q_buf [[buffer(0)]],             // [N, 16 * 96]
    device bfloat* k_buf [[buffer(1)]],             // [N, 16 * 96]
    const device float2* pos_ids [[buffer(2)]],     // [N] (coord0, coord1)
    constant GlimmerVisRopeParams& p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]
) {
    const uint n = tg.x;
    const uint h = tg.y;
    if (n >= p.n_patches || h >= p.n_heads || d >= p.head_dim) return;
    const uint HD = p.head_dim;    // 96
    const uint half_d = HD >> 1;   // 48
    const uint quarter = half_d >> 1; // 24

    const float2 pos2 = pos_ids[n];
    const uint j = d % half_d;
    const uint fj = (j < quarter) ? j : (j - quarter);
    const float coord = (j < quarter) ? pos2.x : pos2.y;
    const float inv_freq = 1.0f / metal::precise::pow(p.theta, float(2u * fj) / float(half_d));
    const float ang = coord * inv_freq;
    const float cs = metal::precise::cos(ang);
    const float sn = metal::precise::sin(ang);

    const size_t base = (size_t(n) * size_t(p.n_heads) + h) * size_t(HD);
    const uint pd = (d < half_d) ? (d + half_d) : (d - half_d);
    const float sgn = (d < half_d) ? -1.0f : 1.0f;

    const float q0 = float(q_buf[base + d]);
    const float qp = float(q_buf[base + pd]);
    const float k0 = float(k_buf[base + d]);
    const float kp = float(k_buf[base + pd]);
    threadgroup_barrier(mem_flags::mem_device);
    q_buf[base + d] = bfloat(q0 * cs + (sgn * qp) * sn);
    k_buf[base + d] = bfloat(k0 * cs + (sgn * kp) * sn);
}

// V4. Segmented Bidirectional NAX FlashAttention over `cu_seqlens` (works for both window & full layers!).
// `head_dim = 96` exact (`3 * 32`).
// Grid: (ceil(N / 32), n_heads, 1), TG: (64, 1, 1) — 2 SIMDgroups x 16 query rows.
// Note: requires all 16 rows in a Q tile to stay inside their own segment; we mask out any key outside
// row `r`'s segment `[seg_start, seg_end)` by passing `row_seg_bounds[N]` = `uint2(seg_start, seg_end)`.
namespace gvis_fa {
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
inline void step_tile_seg(
    TensorBf16 q_ten,
    TensorBf16 k_ten,
    TensorBf16 v_ten,
    const device uint2* row_seg,
    uint n_tokens,
    uint col_base,
    uint qrow,
    uint k_start,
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
        const uint q_abs = qrow + uint(ij[1]);
        bool valid = false;
        if (q_abs < n_tokens) {
            const uint2 seg = row_seg[q_abs];
            valid = (k_pos >= seg.x && k_pos < seg.y);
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
} // namespace gvis_fa

kernel void glimmer_vis_attn_nax(
    device bfloat* q_in [[buffer(0)]],            // [N, 16 * 96]
    device bfloat* k_in [[buffer(1)]],            // [N, 16 * 96]
    device bfloat* v_in [[buffer(2)]],            // [N, 16 * 96]
    const device uint2* row_seg [[buffer(3)]],    // [N] (seg_start, seg_end)
    device bfloat* attn_out [[buffer(4)]],        // [N, 16 * 96]
    constant GlimmerVisAttnParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    using namespace gvis_fa;
    const uint h = group.y;
    const uint qrow = group.x * 32u + sg * BQ;
    if (h >= p.n_heads || qrow >= p.n_tokens) return;

    const uint q_end = min(qrow + BQ, p.n_tokens);
    uint min_k = p.n_tokens;
    uint max_k = 0u;
    for (uint r = qrow; r < q_end; ++r) {
        const uint2 seg = row_seg[r];
        min_k = min(min_k, seg.x);
        max_k = max(max_k, seg.y);
    }
    if (min_k >= max_k) return;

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
    const bool full_q = (qrow + BQ <= p.n_tokens);

    uint k_start = min_k;
    if (full_q) {
        for (; k_start + BK <= max_k; k_start += BK) {
            step_tile_seg<true, true>(q_ten, k_ten, v_ten, row_seg, p.n_tokens, col, qrow, k_start, scale_log2, peak_state, mass_state, out0, out1, out2);
        }
        if (k_start < max_k) {
            step_tile_seg<true, false>(q_ten, k_ten, v_ten, row_seg, p.n_tokens, col, qrow, k_start, scale_log2, peak_state, mass_state, out0, out1, out2);
        }
    } else {
        for (; k_start + BK <= max_k; k_start += BK) {
            step_tile_seg<false, true>(q_ten, k_ten, v_ten, row_seg, p.n_tokens, col, qrow, k_start, scale_log2, peak_state, mass_state, out0, out1, out2);
        }
        if (k_start < max_k) {
            step_tile_seg<false, false>(q_ten, k_ten, v_ten, row_seg, p.n_tokens, col, qrow, k_start, scale_log2, peak_state, mass_state, out0, out1, out2);
        }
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
            const size_t base = (size_t(row) * size_t(p.n_heads) + h) * size_t(DP);
            attn_out[base + d0] = bfloat(out0[i] * im);
            attn_out[base + DC + d0] = bfloat(out1[i] * im);
            attn_out[base + 2u * DC + d0] = bfloat(out2[i] * im);
        }
    }
}

// V5. Row permute for window ordering: direction=0 gather dst[r]=src[idx[r]], direction=1 scatter dst[idx[r]]=src[r].
// Grid: (n_rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_vis_permute(
    const device bfloat* src [[buffer(0)]],
    const device uint32_t* idx [[buffer(1)]],
    device bfloat* dst [[buffer(2)]],
    constant GlimmerVisPermuteParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.n_rows) return;
    const uint s_row = (p.direction == 0u) ? idx[row] : row;
    const uint d_row = (p.direction == 0u) ? row : idx[row];
    const device bfloat* sp = src + size_t(s_row) * size_t(p.dim);
    device bfloat* dp = dst + size_t(d_row) * size_t(p.dim);
    for (uint d = tid; d < p.dim; d += 256u) dp[d] = sp[d];
}

// V6. MuseGlimmer 2x2 pixel_shuffle matching HF `modeling_muse_glimmer.py`:
//   `x = x[shuffle_idx].view(n_merged, 4, dim).permute(0, 2, 1).reshape(n_merged, dim * 4)`
//   i.e., `out[m, d * 4 + k] = src[shuffle_idx[m * 4 + k], d]`.
// Grid: (n_merged, 1, 1), TG: (256, 1, 1)
kernel void glimmer_vis_pixel_shuffle(
    const device bfloat* src [[buffer(0)]],           // [n_merged * 4, 1536]
    const device uint32_t* shuffle_idx [[buffer(1)]], // [n_merged * 4]
    device bfloat* dst [[buffer(2)]],                 // [n_merged, 6144]
    constant GlimmerVisShuffleParams& p [[buffer(3)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (m >= p.n_merged) return;
    const uint D = p.dim;
    const uint i0 = shuffle_idx[m * 4u + 0u];
    const uint i1 = shuffle_idx[m * 4u + 1u];
    const uint i2 = shuffle_idx[m * 4u + 2u];
    const uint i3 = shuffle_idx[m * 4u + 3u];
    const device bfloat* s0 = src + size_t(i0) * size_t(D);
    const device bfloat* s1 = src + size_t(i1) * size_t(D);
    const device bfloat* s2 = src + size_t(i2) * size_t(D);
    const device bfloat* s3 = src + size_t(i3) * size_t(D);
    device bfloat* out = dst + size_t(m) * size_t(D * 4u);
    for (uint d = tid; d < D; d += 256u) {
        out[d * 4u + 0u] = s0[d];
        out[d * 4u + 1u] = s1[d];
        out[d * 4u + 2u] = s2[d];
        out[d * 4u + 3u] = s3[d];
    }
}

// V7. In-place exact GELU (`nn.GELU()`) for ViT MLP and vision_adapter.
// Grid: (ceil(n_elems / 256), 1, 1), TG: (256, 1, 1)
kernel void glimmer_vis_gelu(
    device bfloat* x [[buffer(0)]],
    constant GlimmerElemParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n_elems) return;
    x[gid] = bfloat(gvis::gelu_exact(float(x[gid])));
}

// V8. Weightless RMSNorm (`perception_emb_norm`, eps=1e-5) on [rows, 6656].
// Grid: (rows, 1, 1), TG: (256, 1, 1)
kernel void glimmer_vis_rms_norm(
    device bfloat* x [[buffer(0)]],
    constant GlimmerRmsNormParams& p [[buffer(1)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const uint D = p.dim;
    device bfloat* xr = x + size_t(row) * size_t(D);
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
    for (uint d = tid; d < D; d += 256u) {
        xr[d] = bfloat(float(xr[d]) * inv_rms);
    }
}

// V9. Scatter encoded vision embeddings into token embedding rows (`src_rows[r] >= 0`).
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
kernel void glimmer_vis_embed_inject(
    const device int32_t* src_rows [[buffer(0)]], // [M] (-1 = text token)
    const device bfloat* vis_emb [[buffer(1)]],   // [n_vis, 6656]
    device bfloat* dst [[buffer(2)]],             // [M, 6656]
    constant GlimmerVisInjectParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.n_tokens) return;
    const int src = src_rows[row];
    if (src < 0) return;
    const uint H = p.hidden_size;
    const device bfloat* s = vis_emb + size_t(src) * size_t(H);
    device bfloat* d = dst + size_t(row) * size_t(H);
    for (uint i = tid; i < H; i += 256u) d[i] = s[i];
}
