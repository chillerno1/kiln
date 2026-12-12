// ============================================================================
// acemusic.metal — Metal 4.0 (NAX) Kernels for ACE-Music-V1-Flash
//   1. Looped Qwen3.5-2B Language Model (orthoinj [8, 8, 8] + GDN + FullAttn)
//   2. Bidirectional/Causal Qwen3.5 DiT & Text Encoders + 6-Layer Refiner
//   3. NAX Implicit-GEMM 2-D Spectral Audio Decoder + 4096-pt Hann iSTFT OLA
// ============================================================================

#include "acemusic_abi.h"

namespace acemusic {

inline float silu(float x) {
    return x / (1.0f + metal::exp(-x));
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + metal::exp(-x));
}

inline float softplus(float x) {
    return (x > 20.0f) ? x : metal::log(1.0f + metal::exp(x));
}

// One 16x16 times 16x32 FP16->FP32 cooperative-tensor MMA on Metal 4.0 NAX.
inline void tensor_mma_f16(
    thread float* c0,
    thread float* c1,
    const thread half* a,
    const thread half* b0,
    const thread half* b1
) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, false, true, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ta = op.template get_left_input_cooperative_tensor<half, half, float>();
    auto tb = op.template get_right_input_cooperative_tensor<half, half, float>();
    auto tc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ta)>, metal::remove_addrspace_t<decltype(tb)>, float>();
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        ta[i] = a[i];
        tb[i] = b0[i];
        tb[8 + i] = b1[i];
        tc[i] = c0[i];
        tc[8 + i] = c1[i];
    }
    op.run(ta, tb, tc);
    #pragma clang loop unroll(full)
    for (short i = 0; i < 8; ++i) {
        c0[i] = tc[i];
        c1[i] = tc[8 + i];
    }
}

} // namespace acemusic

// ----------------------------------------------------------------------------
// 1. BF16 Token Embedding Gather -> FP32 Residual Stream [n_tokens, d_model]
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_embed_bf16_f32(
    const device uint32_t* tok_ids [[buffer(0)]],
    const device bfloat* embd [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    constant AMAceEmbedParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.n_tokens) return;
    const uint32_t tok = tok_ids[row];
    device float* dst = x_out + size_t(row) * p.d_model;
    if (tok >= p.vocab_size) {
        for (uint d = tid; d < p.d_model; d += 256u) dst[d] = 0.0f;
        return;
    }
    const device bfloat* src = embd + size_t(tok) * p.d_model;
    for (uint d = tid; d < p.d_model; d += 256u) {
        dst[d] = float(src[d]);
    }
}

// ----------------------------------------------------------------------------
// 2. Qwen3.5 RMSNorm (`(1 + w)` when unit_offset == 1, `w` when 0) -> BF16
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_rmsnorm_bf16(
    const device float* x_in [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y_out [[buffer(2)]],
    constant AMAceNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_tokens) return;
    const device float* x = x_in + size_t(row) * p.d_model;
    device bfloat* y = y_out + size_t(row) * p.d_model;

    float sum_sq = 0.0f;
    for (uint d = tid; d < p.d_model; d += 256u) {
        const float v = x[d];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float sg_sums[8];
    if (lane == 0u) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = (tid < 8u) ? sg_sums[tid] : 0.0f;
    if (sg_id == 0u) {
        total = simd_sum(total);
        if (lane == 0u) {
            sg_sums[0] = rsqrt(total / float(p.d_model) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_sums[0];
    const float offset = (p.unit_offset != 0u) ? 1.0f : 0.0f;

    for (uint d = tid; d < p.d_model; d += 256u) {
        y[d] = bfloat(x[d] * inv_rms * (offset + float(w[d])));
    }
}

// ----------------------------------------------------------------------------
// 3. Cast FP32 <-> BF16 and SwiGLU helpers
// ----------------------------------------------------------------------------
kernel void am_ace_f32_to_bf16(
    const device float* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant AMAceElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count) dst[gid] = bfloat(src[gid]);
}

kernel void am_ace_add_bf16_to_f32(
    const device bfloat* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant AMAceElemParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < p.count) dst[gid] += float(src[gid]);
}

kernel void am_ace_swiglu_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant AMAceElemParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    const float g = float(gate[gid]);
    const float u = float(up[gid]);
    out[gid] = bfloat(acemusic::silu(g) * u);
}

// ----------------------------------------------------------------------------
// 4. Looped Transformer Orthogonal Injection (`orthoinj`) Boundary
//    Visit 0: write_bf16[d] = bfloat(proj_bf16[d] * scale_bf16[d]);
//             state = initial_state[(pos_offset + row) % initial_rows, d]
//    Visit >0: state = bfloat(x_f32[row, d])
//    All visits:
//      retained = bfloat(float(state) * float(decay_bf16[d]))
//      coeff = dot(float(retained), float(write)) / (dot(float(write), float(write)) + ortho_eps)
//      retained = bfloat(float(retained) - coeff * float(write))
//      x_f32 = float(bfloat(float(retained) + float(write)))
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_loop_boundary_f32(
    device float* x_inout [[buffer(0)]],          // [n_tokens, d_model]
    const device bfloat* proj_in [[buffer(1)]],   // [n_tokens, d_model] (used on first visit)
    device bfloat* loop_write [[buffer(2)]],      // [n_tokens, d_model] (written on visit 0, read on later visits)
    const device bfloat* scale [[buffer(3)]],     // [d_model]
    const device bfloat* decay [[buffer(4)]],     // [d_model]
    const device bfloat* initial [[buffer(5)]],   // [initial_rows, d_model]
    constant AMAceLoopParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_tokens) return;
    device float* x = x_inout + size_t(row) * p.d_model;
    device bfloat* w_buf = loop_write + size_t(row) * p.d_model;
    const uint pos = (p.pos_offset + row) % p.initial_rows;
    const device bfloat* init_row = initial + size_t(pos) * p.d_model;

    if (p.is_first_visit != 0u) {
        const device bfloat* pr = proj_in + size_t(row) * p.d_model;
        for (uint d = tid; d < p.d_model; d += 256u) {
            w_buf[d] = bfloat(float(pr[d]) * float(scale[d]));
        }
    }

    float dot_rw = 0.0f;
    float dot_ww = 0.0f;
    for (uint d = tid; d < p.d_model; d += 256u) {
        const bfloat st = (p.is_first_visit != 0u) ? init_row[d] : bfloat(x[d]);
        const float ret = float(bfloat(float(st) * float(decay[d])));
        const float anc = float(w_buf[d]);
        dot_rw = fma(ret, anc, dot_rw);
        dot_ww = fma(anc, anc, dot_ww);
    }
    dot_rw = simd_sum(dot_rw);
    dot_ww = simd_sum(dot_ww);

    threadgroup float sg_rw[8];
    threadgroup float sg_ww[8];
    if (lane == 0u) {
        sg_rw[sg_id] = dot_rw;
        sg_ww[sg_id] = dot_ww;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_rw = (tid < 8u) ? sg_rw[tid] : 0.0f;
    float tot_ww = (tid < 8u) ? sg_ww[tid] : 0.0f;
    if (sg_id == 0u) {
        tot_rw = simd_sum(tot_rw);
        tot_ww = simd_sum(tot_ww);
        if (lane == 0u) {
            sg_rw[0] = (p.ortho_eps > 0.0f) ? (tot_rw / (tot_ww + p.ortho_eps)) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float coeff = sg_rw[0];

    for (uint d = tid; d < p.d_model; d += 256u) {
        const bfloat st = (p.is_first_visit != 0u) ? init_row[d] : bfloat(x[d]);
        float ret = float(bfloat(float(st) * float(decay[d])));
        const float anc = float(w_buf[d]);
        if (p.ortho_eps > 0.0f) {
            ret = float(bfloat(ret - coeff * anc));
        }
        x[d] = float(bfloat(ret + anc));
    }
}

// ----------------------------------------------------------------------------
// 5. GatedDeltaNet Causal Depthwise Conv1d (k = 4) + SiLU -> BF16
//    Supports stateful LM prefill/decode (`has_state = 1`) and zero-copy
//    reverse-time scan for odd DiT layers (`reverse = 1`, `valid_len`).
// Grid: (ceil(channels / 256), n_tokens, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_gdn_conv1d_silu_bf16(
    const device bfloat* qkv_in [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    const device bfloat* conv_state [[buffer(2)]], // [3, channels] when has_state == 1
    device bfloat* conv_out [[buffer(3)]],
    constant AMAceGdnConvParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_pos.x * 256u + tid;
    const uint t = tg_pos.y;
    if (c >= p.channels || t >= p.n_tokens) return;

    const device bfloat* w = conv_w + size_t(c) * 4u;
    float acc = 0.0f;

    if (p.reverse != 0u) {
        if (t < p.valid_len) {
            acc = float(w[3]) * float(qkv_in[size_t(t) * p.channels + c]);
            if (t + 1u < p.valid_len) acc = fma(float(w[2]), float(qkv_in[size_t(t + 1u) * p.channels + c]), acc);
            if (t + 2u < p.valid_len) acc = fma(float(w[1]), float(qkv_in[size_t(t + 2u) * p.channels + c]), acc);
            if (t + 3u < p.valid_len) acc = fma(float(w[0]), float(qkv_in[size_t(t + 3u) * p.channels + c]), acc);
        } else {
            acc = float(w[3]) * float(qkv_in[size_t(t) * p.channels + c]);
        }
    } else {
        acc = float(w[3]) * float(qkv_in[size_t(t) * p.channels + c]);
        #pragma unroll
        for (uint lag = 1u; lag <= 3u; ++lag) {
            float prev = 0.0f;
            if (t >= lag) {
                prev = float(qkv_in[size_t(t - lag) * p.channels + c]);
            } else if (p.has_state != 0u) {
                const uint st_row = 3u + t - lag;
                prev = float(conv_state[size_t(st_row) * p.channels + c]);
            }
            acc = fma(float(w[3u - lag]), prev, acc);
        }
    }

    conv_out[size_t(t) * p.channels + c] = bfloat(acemusic::silu(acc));
}

// Update `conv_state [3, channels]` after `am_ace_gdn_conv1d_silu_bf16`.
// Grid: (ceil(channels / 256), 1, 1), TG: (256, 1, 1)
kernel void am_ace_gdn_conv_state_update(
    const device bfloat* qkv_in [[buffer(0)]],
    device bfloat* conv_state [[buffer(1)]],
    constant AMAceGdnConvParams& p [[buffer(2)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_x * 256u + tid;
    if (c >= p.channels || p.n_tokens == 0u) return;

    bfloat s1 = conv_state[p.channels + c];
    bfloat s2 = conv_state[2u * p.channels + c];

    if (p.n_tokens == 1u) {
        conv_state[c] = s1;
        conv_state[p.channels + c] = s2;
        conv_state[2u * p.channels + c] = qkv_in[c];
    } else if (p.n_tokens == 2u) {
        conv_state[c] = s2;
        conv_state[p.channels + c] = qkv_in[c];
        conv_state[2u * p.channels + c] = qkv_in[p.channels + c];
    } else {
        const size_t base = size_t(p.n_tokens - 3u);
        conv_state[c] = qkv_in[base * p.channels + c];
        conv_state[p.channels + c] = qkv_in[(base + 1u) * p.channels + c];
        conv_state[2u * p.channels + c] = qkv_in[(base + 2u) * p.channels + c];
    }
}

// ----------------------------------------------------------------------------
// 6. Register-Resident FP32 GatedDeltaNet Recurrent Scan (dk = 128, dv = 128)
//    Supports both stateful LM prefill/decode (`has_state = 1`, `state [n_v, dv, dk]`)
//    and stateless forward/reverse DiT/TextTower scan (`has_state = 0`).
// Grid: (n_v, ceil(dv / AM_ACE_GDN_ROWS), 1), TG: (128, 1, 1) (4 SIMDgroups)
// ----------------------------------------------------------------------------
kernel void am_ace_gdn_scan_bf16(
    const device bfloat* conv_out [[buffer(0)]], // [n_tokens, 2*n_k*dk + n_v*dv]
    const device float* a_in [[buffer(1)]],      // [n_tokens, n_v]
    const device float* b_in [[buffer(2)]],      // [n_tokens, n_v]
    const device bfloat* A_log [[buffer(3)]],    // [n_v]
    const device bfloat* dt_bias [[buffer(4)]],  // [n_v]
    device float* state_buf [[buffer(5)]],       // [n_v, dv, dk] when has_state == 1
    device bfloat* y_out [[buffer(6)]],          // [n_tokens, n_v * dv]
    constant AMAceGdnScanParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    constexpr uint rows = AM_ACE_GDN_ROWS / 4u;
    const uint v_base = tg_pos.y * AM_ACE_GDN_ROWS + sg_id * rows;
    if (hv >= p.n_v || v_base >= p.dv) return;

    const uint group_rep = p.n_v / p.n_k;
    const uint hk = hv / group_rep;
    const uint key_dim = p.n_k * p.dk;
    const uint val_dim = p.n_v * p.dv;
    const uint stride = 2u * key_dim + val_dim;
    const uint k0 = lane * 4u;

    const float neg_A = -metal::exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);

    float4 sRow[rows];
    if (p.has_state != 0u) {
        #pragma unroll
        for (uint r = 0u; r < rows; ++r) {
            const uint vi = v_base + r;
            if (vi < p.dv) {
                const device float* sp = state_buf + (size_t(hv) * p.dv + vi) * p.dk + k0;
                sRow[r] = *(const device float4*)sp;
            } else {
                sRow[r] = float4(0.0f);
            }
        }
    } else {
        #pragma unroll
        for (uint r = 0u; r < rows; ++r) {
            sRow[r] = float4(0.0f);
        }
    }

    const uint scan_len = (p.reverse != 0u) ? p.valid_len : p.n_tokens;
    for (uint s = 0u; s < scan_len; ++s) {
        const uint t = (p.reverse != 0u) ? (p.valid_len - 1u - s) : s;
        const device bfloat* row_ptr = conv_out + size_t(t) * stride;
        const device bfloat* q_src = row_ptr + size_t(hk) * p.dk + k0;
        const device bfloat* k_src = row_ptr + key_dim + size_t(hk) * p.dk + k0;
        const device bfloat* v_src = row_ptr + 2u * key_dim + size_t(hv) * p.dv;

        float4 q4 = float4(*reinterpret_cast<const device bfloat4*>(q_src));
        float4 k4 = float4(*reinterpret_cast<const device bfloat4*>(k_src));

        q4 *= rsqrt(simd_sum(dot(q4, q4)) + p.eps) * p.q_inv_scale;
        k4 *= rsqrt(simd_sum(dot(k4, k4)) + p.eps);

        const float a_val = a_in[size_t(t) * p.n_v + hv];
        const float b_val = b_in[size_t(t) * p.n_v + hv];
        const float decay = metal::exp(neg_A * acemusic::softplus(a_val + dt_b));
        const float beta = acemusic::sigmoid(b_val);

        device bfloat* y_dst = y_out + (size_t(t) * p.n_v + hv) * p.dv;
        #pragma unroll
        for (uint r = 0u; r < rows; ++r) {
            const uint vi = v_base + r;
            if (vi < p.dv) {
                const float vt = float(v_src[vi]);
                sRow[r] *= decay;
                const float kv_mem = simd_sum(dot(sRow[r], k4));
                const float delta = (vt - kv_mem) * beta;
                sRow[r] = fma(k4, float4(delta), sRow[r]);
                const float yv = simd_sum(dot(sRow[r], q4));
                if (lane == 0u) {
                    y_dst[vi] = bfloat(yv);
                }
            }
        }
    }

    if (p.reverse != 0u && p.valid_len < p.n_tokens) {
        if (lane == 0u) {
            for (uint t = p.valid_len; t < p.n_tokens; ++t) {
                device bfloat* y_dst = y_out + (size_t(t) * p.n_v + hv) * p.dv;
                for (uint r = 0u; r < rows; ++r) {
                    if (v_base + r < p.dv) y_dst[v_base + r] = bfloat(0.0f);
                }
            }
        }
    }

    if (p.has_state != 0u) {
        #pragma unroll
        for (uint r = 0u; r < rows; ++r) {
            const uint vi = v_base + r;
            if (vi < p.dv) {
                device float* sp = state_buf + (size_t(hv) * p.dv + vi) * p.dk + k0;
                *(device float4*)sp = sRow[r];
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 7. Qwen3_5RMSNormGated(y, z, activation="silu") -> BF16 [n_tokens, n_v * dv]
//    Note: `norm_w` [dv] is unit-initialized `w` (NOT `1 + w`!).
// Grid: (n_v, n_tokens, 1), TG: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_gdn_rmsnorm_gated_bf16(
    const device bfloat* x_in [[buffer(0)]],
    const device bfloat* z_gate [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* y_out [[buffer(3)]],
    constant AMAceGdnGateParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    const uint row = tg_pos.y;
    if (hv >= p.n_v || row >= p.n_tokens) return;

    const size_t off = (size_t(row) * p.n_v + hv) * p.dv;
    const device bfloat* xr = x_in + off;
    const device bfloat* zr = z_gate + off;
    device bfloat* yr = y_out + off;

    float sum_sq = 0.0f;
    for (uint d = lane; d < p.dv; d += 32u) {
        const float xv = float(xr[d]);
        sum_sq = fma(xv, xv, sum_sq);
    }
    const float inv_rms = rsqrt(simd_sum(sum_sq) / float(p.dv) + p.eps);

    for (uint d = lane; d < p.dv; d += 32u) {
        const float normed = float(bfloat(float(xr[d]) * inv_rms)) * float(norm_w[d]);
        const float gated = normed * acemusic::silu(float(zr[d]));
        yr[d] = bfloat(gated);
    }
}

// ----------------------------------------------------------------------------
// 8. Full-Attention Q/Gate Split + Zero-Centered Q/K RMSNorm + Partial NeoX RoPE
//    Writes `k_cache [pos_offset + row, kvh, D]` and `v_cache [pos_offset + row, kvh, D]`.
// Grid: (n_heads + n_kv_heads, n_tokens, 1), TG: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_qknorm_rope_bf16(
    const device bfloat* q_proj_out [[buffer(0)]], // [n_tokens, n_heads * 2 * D]
    const device bfloat* k_proj_out [[buffer(1)]], // [n_tokens, n_kv_heads * D]
    const device bfloat* v_proj_out [[buffer(2)]], // [n_tokens, n_kv_heads * D]
    const device bfloat* q_norm_w [[buffer(3)]],   // [D] (1 + w)
    const device bfloat* k_norm_w [[buffer(4)]],   // [D] (1 + w)
    device bfloat* q_out [[buffer(5)]],            // [n_tokens, n_heads * D]
    device bfloat* gate_out [[buffer(6)]],         // [n_tokens, n_heads * D]
    device bfloat* k_cache [[buffer(7)]],          // [kv_stride, n_kv_heads * D]
    device bfloat* v_cache [[buffer(8)]],          // [kv_stride, n_kv_heads * D]
    constant AMAceAttnPrepParams& p [[buffer(9)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint unit = tg_pos.x;
    const uint row = tg_pos.y;
    if (row >= p.n_tokens) return;
    const uint D = p.head_dim;
    const uint half_rot = p.rotary_dim >> 1;
    const uint abs_pos = p.pos_offset + row;

    threadgroup float s_vec[256];

    if (unit < p.n_heads) {
        const uint h = unit;
        const device bfloat* q_src = q_proj_out + (size_t(row) * p.n_heads + h) * (2u * D);
        const device bfloat* g_src = q_src + D;
        device bfloat* q_dst = q_out + (size_t(row) * p.n_heads + h) * D;
        device bfloat* g_dst = gate_out + (size_t(row) * p.n_heads + h) * D;

        float sq = 0.0f;
        for (uint d = lane; d < D; d += 32u) {
            const float xv = float(q_src[d]);
            s_vec[d] = xv;
            sq = fma(xv, xv, sq);
            g_dst[d] = g_src[d];
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint d = lane; d < D; d += 32u) {
            s_vec[d] = float(bfloat(s_vec[d] * inv_rms * (1.0f + float(q_norm_w[d]))));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d = lane; d < D; d += 32u) {
            float out_v = s_vec[d];
            if (d < half_rot) {
                const float inv_freq = 1.0f / metal::pow(p.rope_theta, float(2u * d) / float(p.rotary_dim));
                const float ang = float(abs_pos) * inv_freq;
                out_v = s_vec[d] * metal::cos(ang) - s_vec[d + half_rot] * metal::sin(ang);
            } else if (d < p.rotary_dim) {
                const uint pair = d - half_rot;
                const float inv_freq = 1.0f / metal::pow(p.rope_theta, float(2u * pair) / float(p.rotary_dim));
                const float ang = float(abs_pos) * inv_freq;
                out_v = s_vec[d] * metal::cos(ang) + s_vec[pair] * metal::sin(ang);
            }
            q_dst[d] = bfloat(out_v);
        }
    } else {
        const uint kvh = unit - p.n_heads;
        if (kvh >= p.n_kv_heads || abs_pos >= p.kv_stride) return;
        const device bfloat* k_src = k_proj_out + (size_t(row) * p.n_kv_heads + kvh) * D;
        const device bfloat* v_src = v_proj_out + (size_t(row) * p.n_kv_heads + kvh) * D;
        device bfloat* k_dst = k_cache + (size_t(abs_pos) * p.n_kv_heads + kvh) * D;
        device bfloat* v_dst = v_cache + (size_t(abs_pos) * p.n_kv_heads + kvh) * D;

        float sq = 0.0f;
        for (uint d = lane; d < D; d += 32u) {
            const float xv = float(k_src[d]);
            s_vec[d] = xv;
            sq = fma(xv, xv, sq);
            v_dst[d] = v_src[d];
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint d = lane; d < D; d += 32u) {
            s_vec[d] = float(bfloat(s_vec[d] * inv_rms * (1.0f + float(k_norm_w[d]))));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d = lane; d < D; d += 32u) {
            float out_v = s_vec[d];
            if (d < half_rot) {
                const float inv_freq = 1.0f / metal::pow(p.rope_theta, float(2u * d) / float(p.rotary_dim));
                const float ang = float(abs_pos) * inv_freq;
                out_v = s_vec[d] * metal::cos(ang) - s_vec[d + half_rot] * metal::sin(ang);
            } else if (d < p.rotary_dim) {
                const uint pair = d - half_rot;
                const float inv_freq = 1.0f / metal::pow(p.rope_theta, float(2u * pair) / float(p.rotary_dim));
                const float ang = float(abs_pos) * inv_freq;
                out_v = s_vec[d] * metal::cos(ang) + s_vec[pair] * metal::sin(ang);
            }
            k_dst[d] = bfloat(out_v);
        }
    }
}

// ----------------------------------------------------------------------------
// 9. 4-SIMDgroup Striped GQA Online-Softmax + Fused `sigmoid(gate)` (D = 256)
//    Supports causal (`causal = 1`, keys `0..pos_offset + row`) and
//    bidirectional (`causal = 0`, keys `0..kv_len - 1`).
// Grid: (n_heads, n_tokens, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_sdpa_gated_bf16(
    const device bfloat* q_in [[buffer(0)]],      // [n_tokens, n_heads * 256]
    const device bfloat* k_cache [[buffer(1)]],   // [kv_stride, n_kv_heads * 256]
    const device bfloat* v_cache [[buffer(2)]],   // [kv_stride, n_kv_heads * 256]
    const device bfloat* gate_in [[buffer(3)]],   // [n_tokens, n_heads * 256]
    device bfloat* attn_out [[buffer(4)]],        // [n_tokens, n_heads * 256]
    constant AMAceSdpaParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_pos.x;
    const uint row = tg_pos.y;
    if (h >= p.n_heads || row >= p.n_tokens) return;

    constexpr uint D = 256u;
    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const size_t kv_row_stride = size_t(p.n_kv_heads) * D;
    const uint end_key = (p.causal != 0u) ? min(p.pos_offset + row + 1u, p.kv_len) : p.kv_len;

    const device bfloat* q_ptr = q_in + (size_t(row) * p.n_heads + h) * D;
    const uint d0 = lane * 8u;
    float4 q0 = float4(q_ptr[d0 + 0u], q_ptr[d0 + 1u], q_ptr[d0 + 2u], q_ptr[d0 + 3u]);
    float4 q1 = float4(q_ptr[d0 + 4u], q_ptr[d0 + 5u], q_ptr[d0 + 6u], q_ptr[d0 + 7u]);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint s = sg_id; s < end_key; s += 4u) {
        const device bfloat* kp = k_cache + size_t(s) * kv_row_stride + size_t(kvh) * D + d0;
        const device bfloat* vp = v_cache + size_t(s) * kv_row_stride + size_t(kvh) * D + d0;
        const float4 k0 = float4(kp[0], kp[1], kp[2], kp[3]);
        const float4 k1 = float4(kp[4], kp[5], kp[6], kp[7]);
        const float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;

        const float m_new = (l_i == 0.0f) ? score : max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : metal::exp(m_i - m_new);
        const float w = metal::exp(score - m_new);
        l_i = l_i * alpha + w;
        const float4 v0 = float4(vp[0], vp[1], vp[2], vp[3]);
        const float4 v1 = float4(vp[4], vp[5], vp[6], vp[7]);
        acc0 = acc0 * alpha + v0 * w;
        acc1 = acc1 * alpha + v1 * w;
        m_i = m_new;
    }

    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_acc[4][256];

    if (lane == 0u) {
        s_m[sg_id] = m_i;
        s_l[sg_id] = l_i;
    }
    s_acc[sg_id][d0 + 0u] = acc0.x;
    s_acc[sg_id][d0 + 1u] = acc0.y;
    s_acc[sg_id][d0 + 2u] = acc0.z;
    s_acc[sg_id][d0 + 3u] = acc0.w;
    s_acc[sg_id][d0 + 4u] = acc1.x;
    s_acc[sg_id][d0 + 5u] = acc1.y;
    s_acc[sg_id][d0 + 6u] = acc1.z;
    s_acc[sg_id][d0 + 7u] = acc1.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        const device bfloat* g_ptr = gate_in + (size_t(row) * p.n_heads + h) * D;
        device bfloat* o_ptr = attn_out + (size_t(row) * p.n_heads + h) * D;

        if ((s_l[0] + s_l[1] + s_l[2] + s_l[3]) == 0.0f) {
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) o_ptr[d0 + c] = bfloat(0.0f);
            return;
        }

        float m_max = -1e30f;
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            if (s_l[g] > 0.0f) m_max = max(m_max, s_m[g]);
        }

        float w_sg[4];
        float l_tot = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            w_sg[g] = (s_l[g] == 0.0f) ? 0.0f : metal::exp(s_m[g] - m_max);
            l_tot += s_l[g] * w_sg[g];
        }
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            const uint d = d0 + c;
            const float sum_v = s_acc[0][d] * w_sg[0] + s_acc[1][d] * w_sg[1] +
                                s_acc[2][d] * w_sg[2] + s_acc[3][d] * w_sg[3];
            const float o_val = sum_v * inv_l;
            o_ptr[d] = bfloat(o_val * acemusic::sigmoid(float(g_ptr[d])));
        }
    }
}

// ----------------------------------------------------------------------------
// 10. DiT 6-Layer 16-Key Audio Refiner (`layers.18..23`)
//     Reads `query [row, h, D]` (for GDN: first 2048 cols of `conv_out` with stride 6144;
//     for FullAttn: `q_out` with stride 2048), attends over `refiner_key [16, 2048]`
//     and `refiner_value [16, 2048]`, scales by `refiner_scale` (FP32), and adds
//     into `update_inout [row, h, D]` for `row in [audio_start .. valid_len)`.
// Grid: (n_heads, valid_len - audio_start, 1), TG: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_dit_refiner_bf16(
    device bfloat* update_inout [[buffer(0)]],    // [seq_len, 2048]
    const device bfloat* query_in [[buffer(1)]],  // [seq_len, query_row_stride]
    const device bfloat* ref_key [[buffer(2)]],   // [16, 2048]
    const device bfloat* ref_val [[buffer(3)]],   // [16, 2048]
    const device float* ref_scale [[buffer(4)]],  // scalar float
    constant uint32_t& query_row_stride [[buffer(5)]],
    constant AMAceRefinerParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_pos.x;
    const uint row = p.audio_start + tg_pos.y;
    if (h >= p.n_heads || row >= p.valid_len) return;

    const uint D = p.head_dim; // 128 or 256
    const device bfloat* q_ptr = query_in + size_t(row) * query_row_stride + size_t(h) * D;
    device bfloat* u_ptr = update_inout + size_t(row) * 2048u + size_t(h) * D;

    float q_reg[8];
    const uint elems = D >> 5; // 4 (for 128) or 8 (for 256)
    for (uint i = 0u; i < elems; ++i) {
        q_reg[i] = float(q_ptr[lane + i * 32u]);
    }

    float scores[16];
    float m_max = -1e30f;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        const device bfloat* kp = ref_key + size_t(j) * 2048u + size_t(h) * D;
        float dot_qk = 0.0f;
        for (uint i = 0u; i < elems; ++i) {
            dot_qk = fma(q_reg[i], float(kp[lane + i * 32u]), dot_qk);
        }
        const float sc = simd_sum(dot_qk) * p.attn_scale;
        scores[j] = sc;
        m_max = max(m_max, sc);
    }

    float weights[16];
    float l_sum = 0.0f;
    #pragma unroll
    for (uint j = 0u; j < 16u; ++j) {
        const float w = metal::exp(scores[j] - m_max);
        weights[j] = w;
        l_sum += w;
    }
    const float inv_l = 1.0f / l_sum;
    const float scale = ref_scale[0];

    for (uint i = 0u; i < elems; ++i) {
        const uint d = lane + i * 32u;
        float acc = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            const device bfloat* vp = ref_val + size_t(j) * 2048u + size_t(h) * D;
            acc = fma(weights[j] * inv_l, float(vp[d]), acc);
        }
        const bfloat delta = bfloat(acc * scale);
        u_ptr[d] = bfloat(float(u_ptr[d]) + float(delta));
    }
}

// ----------------------------------------------------------------------------
// 10b. DiT Step Sequence Assembly Helpers
// ----------------------------------------------------------------------------
kernel void am_ace_dit_copy_target_bf16(
    const device bfloat* target_in [[buffer(0)]], // [model_frames, d_model]
    device bfloat* patches_inout [[buffer(1)]],   // [model_frames, patch_stride]
    constant AMAceDitSeqParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = p.model_frames * p.d_model;
    if (gid >= total) return;
    const uint r = gid / p.d_model;
    const uint d = gid % p.d_model;
    patches_inout[size_t(r) * p.patch_stride + d] = target_in[gid];
}

kernel void am_ace_dit_assemble_seq_f32(
    const device bfloat* text_in [[buffer(0)]],    // [text_len, d_model]
    const device bfloat* time_in [[buffer(1)]],    // [1, d_model]
    const device bfloat* proj_in [[buffer(2)]],    // [model_frames, d_model]
    const device bfloat* music_in [[buffer(3)]],   // [model_frames, d_model]
    device float* seq_out [[buffer(4)]],           // [text_len + 1 + model_frames, d_model]
    constant AMAceDitSeqParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total_rows = p.text_len + 1u + p.model_frames;
    const uint total = total_rows * p.d_model;
    if (gid >= total) return;
    const uint row = gid / p.d_model;
    const uint d = gid % p.d_model;
    if (row < p.text_len) {
        seq_out[gid] = float(text_in[size_t(row) * p.d_model + d]);
    } else if (row == p.text_len) {
        seq_out[gid] = float(time_in[d]);
    } else {
        const size_t idx = size_t(row - p.text_len - 1u) * p.d_model + d;
        seq_out[gid] = float(bfloat(float(proj_in[idx]) + float(music_in[idx])));
    }
}

// ----------------------------------------------------------------------------
// 11. Audio Decoder Snake Activation (FP32 & FP16, 1-D per-channel or 2-D per-bin)
//     y = x + inverse_beta[idx] * sin(x * alpha[idx])^2
// ----------------------------------------------------------------------------
kernel void am_ace_snake_f32(
    const device float* x_in [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* inv_beta [[buffer(2)]],
    device float* y_out [[buffer(3)]],
    constant AMAceSnakeParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_size) return;
    const uint factor_idx = (p.is_1d != 0u) ? (gid % p.channels) : ((gid / p.channels) % p.bins);
    const float v = x_in[gid];
    const float wave = metal::sin(v * alpha[factor_idx]);
    y_out[gid] = fma(inv_beta[factor_idx] * wave, wave, v);
}

kernel void am_ace_snake_f16(
    const device half* x_in [[buffer(0)]],
    const device float* alpha [[buffer(1)]],
    const device float* inv_beta [[buffer(2)]],
    device half* y_out [[buffer(3)]],
    constant AMAceSnakeParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.total_size) return;
    const uint factor_idx = (p.is_1d != 0u) ? (gid % p.channels) : ((gid / p.channels) % p.bins);
    const float v = float(x_in[gid]);
    const float wave = metal::sin(v * float(half(alpha[factor_idx])));
    y_out[gid] = half(fma(float(half(inv_beta[factor_idx])) * wave, wave, v));
}

// ----------------------------------------------------------------------------
// 12. Metal 4.0 NAX Implicit-GEMM 2-D Stride-1 Convolution (`[B, H, W, C_in] -> [B, H, W, C_out]`)
//     Works for arbitrary (B, H, W) without unfolding, using 16x32x16 `matmul2d`
//     cooperative tensors (`C_in % 32 == 0`, `C_out % 32 == 0`).
//     `w` is packed as `[K_h * K_w * C_in, C_out]` FP16.
// Grid: (ceil(C_out / 128), ceil(B * H * W / 64), 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_conv2d_nax_f16(
    const device half* x [[buffer(0)]],
    const device half* w [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    const device half* zeros [[buffer(3)]], // >= 64 zero halfs
    device half* y [[buffer(4)]],
    constant AMAceConv2dParams& p [[buffer(5)]],
    const device float* alpha [[buffer(6)]],
    const device float* inv_beta [[buffer(7)]],
    const device half* shortcut [[buffer(8)]],
    uint2 block [[threadgroup_position_in_grid]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint positions = p.batch * p.height * p.width;
    const uint row0 = block.y * 64u + (group / 4u) * 32u;
    const uint col0 = block.x * 128u + (group % 4u) * 32u;
    if (row0 >= positions || col0 >= p.out_channels) return;

    const uint quad = lane >> 2;
    const uint fm = (quad & 4u) | ((lane >> 1) & 3u);
    const uint fn = ((quad & 2u) | (lane & 1u)) * 4u;

    uint pos[4];
    uint b_idx[4];
    int r_idx[4];
    int c_idx[4];
    const uint hw = p.height * p.width;
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 4u; ++r) {
        pos[r] = row0 + (r >> 1) * 16u + fm + (r & 1u) * 8u;
        const uint clamped = min(pos[r], positions - 1u);
        b_idx[r] = clamped / hw;
        const uint rem = clamped % hw;
        r_idx[r] = int(rem / p.width);
        c_idx[r] = int(rem % p.width);
    }

    float sum[2][2][8];
    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 2u; ++m)
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 2u; ++n)
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 8u; ++i) sum[m][n][i] = 0.0f;

    for (uint th = 0u; th < p.kernel_h; ++th) {
        const int dh = int(th) - int(p.low_h);
        for (uint tw = 0u; tw < p.kernel_w; ++tw) {
            const int dw = int(tw) - int(p.low_w);
            const uint tap = th * p.kernel_w + tw;

            const device half* src_row[4];
            #pragma clang loop unroll(full)
            for (uint r = 0u; r < 4u; ++r) {
                const int rr = r_idx[r] + dh;
                const int cc = c_idx[r] + dw;
                const bool inside = (pos[r] < positions) &&
                                    (uint(rr) < p.height) &&
                                    (uint(cc) < p.width);
                const size_t pixel = (size_t(b_idx[r]) * p.height + uint(rr)) * p.width + uint(cc);
                src_row[r] = inside ? (x + pixel * p.in_channels + fn) : (zeros + fn);
            }

            const device half* weight = w + (size_t(tap) * p.in_channels + fm) * p.out_channels + col0 + fn;
            for (uint ch = 0u; ch < p.in_channels; ch += 32u) {
                half a[2][2][8];
                half b_frag[2][2][8];
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 2u; ++m)
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 2u; ++k)
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const device half* sp = src_row[m * 2u + i] + (ch + k * 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) a[m][k][i * 4u + j] = sp[j];
                }
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 2u; ++k)
                #pragma clang loop unroll(full)
                for (uint n = 0u; n < 2u; ++n)
                #pragma clang loop unroll(full)
                for (uint i = 0u; i < 2u; ++i) {
                    const device half* wp = weight + size_t(ch + k * 16u + i * 8u) * p.out_channels + n * 16u;
                    #pragma clang loop unroll(full)
                    for (uint j = 0u; j < 4u; ++j) b_frag[k][n][i * 4u + j] = wp[j];
                }
                #pragma clang loop unroll(full)
                for (uint m = 0u; m < 2u; ++m)
                #pragma clang loop unroll(full)
                for (uint k = 0u; k < 2u; ++k) {
                    acemusic::tensor_mma_f16(sum[m][0], sum[m][1], a[m][k], b_frag[k][0], b_frag[k][1]);
                }
            }
        }
    }

    const uint y_stride = (p.out_stride != 0u) ? p.out_stride : p.out_channels;

    #pragma clang loop unroll(full)
    for (uint m = 0u; m < 2u; ++m)
    #pragma clang loop unroll(full)
    for (uint n = 0u; n < 2u; ++n)
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < 2u; ++i) {
        const uint r = m * 2u + i;
        if (pos[r] < positions) {
            const uint first = col0 + n * 16u + fn;
            size_t at = size_t(pos[r]) * y_stride + first;
            size_t sc = 0;
            // A 32-channel tile never crosses a phase boundary. Map its
            // low-resolution cell directly to the interleaved output.
            if (p.stride_w != 0u) {
                const uint col = p.out_col_offset + first;
                const uint phase = col / y_stride;
                const uint c = col % y_stride;
                const uint oh = uint(r_idx[r]) * p.stride_h + phase / p.stride_w;
                const uint ow = uint(c_idx[r]) * p.stride_w + phase % p.stride_w;
                at = ((size_t(b_idx[r]) * p.height * p.stride_h + oh) * p.width * p.stride_w + ow) * y_stride + c;
                sc = size_t(pos[r]) * y_stride + c;
            }
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 4u; ++j) {
                if (first + j < p.out_channels) {
                    float val = sum[m][n][i * 4u + j];
                    if (p.has_bias != 0u) val += bias[first + j];
                    // Preserve the original half store before each epilogue.
                    const float v = float(half(val));
                    if (p.snake != 0u) {
                        const uint bin = uint(c_idx[r]);
                        const float wave = metal::sin(v * float(half(alpha[bin])));
                        y[at + j] = half(fma(float(half(inv_beta[bin])) * wave, wave, v));
                    } else if (p.stride_w != 0u) {
                        y[at + j] = half(v + float(shortcut[sc + j]));
                    } else {
                        y[at + j] = half(v);
                    }
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 12b. Split Pre-Split Stereo Channels `[1, T, 8, 2 * C] -> left [1, T, 8, C], right [1, T, 8, C]`
// ----------------------------------------------------------------------------
kernel void am_ace_split_stereo_f16(
    const device half* src [[buffer(0)]],
    device half* left_out [[buffer(1)]],
    device half* right_out [[buffer(2)]],
    constant AMAceSplitStereoParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint spatial = p.frames * 8u;
    const uint total = spatial * p.half_channels;
    if (gid >= total) return;
    const uint pixel = gid / p.half_channels;
    const uint c = gid % p.half_channels;
    const size_t base = size_t(pixel) * (2u * p.half_channels);
    left_out[gid] = src[base + c];
    right_out[gid] = src[base + p.half_channels + c];
}

// ----------------------------------------------------------------------------
// 13. Output 7x7 Convolution (`[B, H, W=2048, C=128] -> [B, H, W=2048, 2]` FP32)
//     `w` is `[2, 7, 7, 128]` FP32, `bias` is `[2]` FP32, `padding = (3, 3)`.
//     One SIMDgroup (32 lanes) computes both (real, imag) outputs for one (b, r, c) pixel!
// Grid: (W, H, B), TG: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_output_conv7x7_f32(
    const device half* x_in [[buffer(0)]],
    const device float* w [[buffer(1)]],     // [2, 7, 7, 128]
    const device float* bias [[buffer(2)]],  // [2]
    device float* y_out [[buffer(3)]],       // [B, H, W, 2]
    constant AMAceConv2dParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col = tg_pos.x;
    const uint row = tg_pos.y;
    const uint b = tg_pos.z;
    if (col >= p.width || row >= p.height || b >= p.batch) return;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const size_t tap_stride = 128u;
    const size_t out1_off = 7u * 7u * 128u;

    for (uint th = 0u; th < 7u; ++th) {
        const int rr = int(row) + int(th) - 3;
        if (uint(rr) >= p.height) continue;
        for (uint tw = 0u; tw < 7u; ++tw) {
            const int cc = int(col) + int(tw) - 3;
            if (uint(cc) >= p.width) continue;
            const device half* xp = x_in + ((size_t(b) * p.height + uint(rr)) * p.width + uint(cc)) * 128u + lane * 4u;
            const size_t w_off = size_t(th * 7u + tw) * tap_stride + lane * 4u;
            const float4 xv = float4(xp[0], xp[1], xp[2], xp[3]);
            const float4 w0 = *(const device float4*)(w + w_off);
            const float4 w1 = *(const device float4*)(w + out1_off + w_off);
            acc0 += dot(xv, w0);
            acc1 += dot(xv, w1);
        }
    }
    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    if (lane == 0u) {
        const size_t dst = ((size_t(b) * p.height + row) * p.width + col) * 2u;
        y_out[dst + 0u] = s0 + bias[0];
        y_out[dst + 1u] = s1 + bias[1];
    }
}

// ----------------------------------------------------------------------------
// 14b. 4096-Point Inverse Real FFT via 16 KiB Shared-Memory 2048-pt Complex IFFT
//      `spectrum_in` [total_frames, 2048, 2] FP32 (bins 0..2047; DC imag & Nyquist = 0)
//      `frames_out`  [total_frames, 4096] FP32 (`1 / 4096` scaled)
// Grid: (total_frames, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_irfft4096_f32(
    const device float2* spectrum_in [[buffer(0)]],
    device float* frames_out [[buffer(1)]],
    constant AMAceIrfftParams& p [[buffer(2)]],
    uint frame_idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (frame_idx >= p.total_frames) return;

    constexpr uint M = 2048u; // N / 2
    constexpr float two_pi_over_N = 6.28318530717958647692f / 4096.0f;
    constexpr float two_pi_over_M = 6.28318530717958647692f / 2048.0f;

    const device float2* X = spectrum_in + size_t(frame_idx) * M;
    threadgroup float2 s_z[M]; // 16 KiB

    // Unpack 4096-pt Hermitian spectrum X[0..2047] (X[0] real, X[2048]=0) into Z[0..2047]
    // and store in 11-bit bit-reversed order for in-place radix-2 DIT IFFT.
    for (uint k = tid; k < M; k += 256u) {
        float2 zk;
        if (k == 0u) {
            const float dc = 0.5f * X[0].x;
            zk = float2(dc, dc);
        } else {
            const float2 a = X[k];
            const float2 b_conj = float2(X[M - k].x, -X[M - k].y);
            const float2 sum = 0.5f * (a + b_conj);
            const float2 diff = 0.5f * (a - b_conj);
            const float ang = two_pi_over_N * float(k);
            const float c = metal::cos(ang);
            const float s = metal::sin(ang);
            // i * exp(+i * ang) * diff = (-s + i * c) * (diff.x + i * diff.y)
            const float2 rot = float2(-s * diff.x - c * diff.y, c * diff.x - s * diff.y);
            zk = sum + rot;
        }
        uint rev = 0u;
        #pragma clang loop unroll(full)
        for (uint bit = 0u; bit < 11u; ++bit) {
            rev |= ((k >> bit) & 1u) << (10u - bit);
        }
        s_z[rev] = zk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 11 stages of radix-2 DIT inverse FFT (`exp(+2*pi*i * j / (2 * half))`).
    for (uint half_len = 1u; half_len < M; half_len <<= 1u) {
        const float base_ang = two_pi_over_M * float(M / (2u * half_len));
        // 1024 butterflies per stage across 256 threads = 4 butterflies/thread.
        for (uint bf = tid; bf < (M >> 1u); bf += 256u) {
            const uint group = bf / half_len;
            const uint j = bf % half_len;
            const uint i0 = group * (2u * half_len) + j;
            const uint i1 = i0 + half_len;
            const float ang = base_ang * float(j);
            const float c = metal::cos(ang);
            const float s = metal::sin(ang);
            const float2 u = s_z[i0];
            const float2 v = s_z[i1];
            const float2 tw_v = float2(v.x * c - v.y * s, v.x * s + v.y * c);
            s_z[i0] = u + tw_v;
            s_z[i1] = u - tw_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* dst = frames_out + size_t(frame_idx) * 4096u;
    constexpr float inv_M = 1.0f / 2048.0f;
    for (uint m = tid; m < M; m += 256u) {
        const float2 zm = s_z[m] * inv_M;
        dst[2u * m + 0u] = zm.x;
        dst[2u * m + 1u] = zm.y;
    }
}

// ----------------------------------------------------------------------------
// 15. Centered 4096-pt Periodic-Hann iSTFT Windowed Overlap-Add
//     Matches `torch.istft(center=True)` & `istft.py`:
//     `frames_in` [channels, stft_frames, 4096] -> `audio_out` [channels, samples]
// ----------------------------------------------------------------------------
kernel void am_ace_istft_ola_f32(
    const device float* frames_in [[buffer(0)]],
    const device float* window [[buffer(1)]],
    device float* audio_out [[buffer(2)]],
    constant AMAceIstftOlaParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = p.channels * p.samples;
    if (gid >= total) return;

    const uint ch = gid / p.samples;
    const int sample = int(gid % p.samples) + int(p.fft_size >> 1);
    const int hop = int(p.hop_size);
    const int fft = int(p.fft_size);
    const int first = max(0, (sample - fft + hop) / hop);
    const int last = min(int(p.stft_frames) - 1, sample / hop);

    float sig = 0.0f;
    float norm = 0.0f;
    for (int f = first; f <= last; ++f) {
        const int off = sample - f * hop;
        const float w = window[off];
        sig = fma(frames_in[(size_t(ch) * p.stft_frames + uint(f)) * p.fft_size + uint(off)], w, sig);
        norm = fma(w, w, norm);
    }
    audio_out[gid] = (norm > 0.0f) ? (sig / norm) : 0.0f;
}
