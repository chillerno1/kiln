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
//     16-column shared-memory stencil tile: 4 SIMDgroups (`128` threads) cooperatively
//     load `16 + 6 = 22` horizontal 128-channel `half4` pixels once per kernel row and
//     reuse each `(w0, w1)` tap across 4 output columns in registers!
// Grid: (ceil(W / 16), H, B), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_output_conv7x7_f32(
    const device half* x_in [[buffer(0)]],
    const device float* w [[buffer(1)]],     // [2, 7, 7, 128]
    const device float* bias [[buffer(2)]],  // [2]
    device float* y_out [[buffer(3)]],       // [B, H, W, 2]
    constant AMAceConv2dParams& p [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col_base = tg_pos.x * 16u;
    const uint row = tg_pos.y;
    const uint b = tg_pos.z;
    if (col_base >= p.width || row >= p.height || b >= p.batch) return;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    constexpr size_t tap_stride = 128u;
    constexpr size_t out1_off = 7u * 7u * 128u;

    threadgroup float4 s_x[22][32]; // 22 pixels x 128 channels = 11 KiB

    for (uint th = 0u; th < 7u; ++th) {
        const int rr = int(row) + int(th) - 3;
        if (uint(rr) < p.height) {
            const device half* row_base = x_in + (size_t(b) * p.height + uint(rr)) * p.width * 128u;
            for (uint idx = tid; idx < 22u * 32u; idx += 128u) {
                const uint px = idx >> 5;
                const uint ch4 = idx & 31u;
                const int cc = int(col_base) + int(px) - 3;
                if (uint(cc) < p.width) {
                    const device half4* hp = reinterpret_cast<const device half4*>(row_base + uint(cc) * 128u + ch4 * 4u);
                    s_x[px][ch4] = float4(*hp);
                } else {
                    s_x[px][ch4] = float4(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (uint(rr) < p.height) {
            const uint sg_col_off = sg_id * 4u;
            #pragma unroll
            for (uint tw = 0u; tw < 7u; ++tw) {
                const size_t w_off = size_t(th * 7u + tw) * tap_stride + lane * 4u;
                const float4 w0 = *reinterpret_cast<const device float4*>(w + w_off);
                const float4 w1 = *reinterpret_cast<const device float4*>(w + out1_off + w_off);
                const uint base_px = sg_col_off + tw;
                const float4 x0 = s_x[base_px + 0u][lane];
                const float4 x1 = s_x[base_px + 1u][lane];
                const float4 x2 = s_x[base_px + 2u][lane];
                const float4 x3 = s_x[base_px + 3u][lane];
                acc0.x += dot(x0, w0);
                acc0.y += dot(x1, w0);
                acc0.z += dot(x2, w0);
                acc0.w += dot(x3, w0);
                acc1.x += dot(x0, w1);
                acc1.y += dot(x1, w1);
                acc1.z += dot(x2, w1);
                acc1.w += dot(x3, w1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float b0 = bias[0];
    const float b1 = bias[1];
    const float s0_0 = simd_sum(acc0.x);
    const float s1_0 = simd_sum(acc1.x);
    const float s0_1 = simd_sum(acc0.y);
    const float s1_1 = simd_sum(acc1.y);
    const float s0_2 = simd_sum(acc0.z);
    const float s1_2 = simd_sum(acc1.z);
    const float s0_3 = simd_sum(acc0.w);
    const float s1_3 = simd_sum(acc1.w);

    if (lane == 0u) {
        const uint c0 = col_base + sg_id * 4u;
        const size_t row_dst = (size_t(b) * p.height + row) * p.width;
        if (c0 + 0u < p.width) { y_out[(row_dst + c0 + 0u) * 2u + 0u] = s0_0 + b0; y_out[(row_dst + c0 + 0u) * 2u + 1u] = s1_0 + b1; }
        if (c0 + 1u < p.width) { y_out[(row_dst + c0 + 1u) * 2u + 0u] = s0_1 + b0; y_out[(row_dst + c0 + 1u) * 2u + 1u] = s1_1 + b1; }
        if (c0 + 2u < p.width) { y_out[(row_dst + c0 + 2u) * 2u + 0u] = s0_2 + b0; y_out[(row_dst + c0 + 2u) * 2u + 1u] = s1_2 + b1; }
        if (c0 + 3u < p.width) { y_out[(row_dst + c0 + 3u) * 2u + 0u] = s0_3 + b0; y_out[(row_dst + c0 + 3u) * 2u + 1u] = s1_3 + b1; }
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

// ============================================================================
// 16. Hill-Climb Kernels:
//     - GQA-4 Split-KV Flash-Decoding (`M <= 8`) & Metal 4.0 NAX FlashAttention-2 (`M > 8`)
//     - Zero-ULP Fused NAX BF16 SwiGLU (`2048 -> 6144` & `1024 -> 3584`)
//     - Q8_0 Skinny (`M = 1..8`) & Prompt (`M > 8`) Fused Linear / Split / SwiGLU
//     - DSpark 5-Layer Qwen3 Drafter Prep, Tap Capture, Zero-Recompute GDN Verify/Commit,
//       Q8 Markov Bias & 2-Stage GPU Exact Penalized Top-K / Top-P Sampler
// ============================================================================

// ----------------------------------------------------------------------------
// 16a. Qwen3 DSpark Drafter Attention Prep (Ungated, Unit-Centered Q/K RMSNorm, 256-dim RoPE)
//      `am_ace_drafter_ctx_kv_bf16`: projects context `[n_tokens, 512]` K/V into `k_cache`/`v_cache`.
//      `am_ace_drafter_qknorm_rope_bf16`: projects block `[B, 2048]` Q and `[B, 512]` K/V.
// ----------------------------------------------------------------------------
kernel void am_ace_drafter_ctx_kv_bf16(
    const device bfloat* k_proj_out [[buffer(0)]], // [n_tokens, n_kv_heads * D]
    const device bfloat* v_proj_out [[buffer(1)]], // [n_tokens, n_kv_heads * D]
    const device bfloat* k_norm_w [[buffer(2)]],   // [D] (unit-centered `w`)
    device bfloat* k_cache [[buffer(3)]],          // [kv_stride, n_kv_heads * D]
    device bfloat* v_cache [[buffer(4)]],          // [kv_stride, n_kv_heads * D]
    constant AMAceAttnPrepParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg_pos.x;
    const uint row = tg_pos.y;
    const uint abs_pos = p.pos_offset + row;
    if (kvh >= p.n_kv_heads || row >= p.n_tokens || abs_pos >= p.kv_stride) return;

    const uint D = p.head_dim;
    const uint half_rot = p.rotary_dim >> 1;
    threadgroup float s_vec[256];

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
        s_vec[d] = float(bfloat(s_vec[d] * inv_rms * float(k_norm_w[d])));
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

kernel void am_ace_drafter_qknorm_rope_bf16(
    const device bfloat* q_proj_out [[buffer(0)]], // [n_tokens, n_heads * D] (ungated!)
    const device bfloat* k_proj_out [[buffer(1)]], // [n_tokens, n_kv_heads * D]
    const device bfloat* v_proj_out [[buffer(2)]], // [n_tokens, n_kv_heads * D]
    const device bfloat* q_norm_w [[buffer(3)]],   // [D] (unit-centered `w`)
    const device bfloat* k_norm_w [[buffer(4)]],   // [D] (unit-centered `w`)
    device bfloat* q_out [[buffer(5)]],            // [n_tokens, n_heads * D]
    device bfloat* k_cache [[buffer(6)]],          // [kv_stride, n_kv_heads * D]
    device bfloat* v_cache [[buffer(7)]],          // [kv_stride, n_kv_heads * D]
    constant AMAceAttnPrepParams& p [[buffer(8)]],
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
        const device bfloat* q_src = q_proj_out + (size_t(row) * p.n_heads + h) * D;
        device bfloat* q_dst = q_out + (size_t(row) * p.n_heads + h) * D;

        float sq = 0.0f;
        for (uint d = lane; d < D; d += 32u) {
            const float xv = float(q_src[d]);
            s_vec[d] = xv;
            sq = fma(xv, xv, sq);
        }
        const float inv_rms = rsqrt(simd_sum(sq) / float(D) + p.eps);
        for (uint d = lane; d < D; d += 32u) {
            s_vec[d] = float(bfloat(s_vec[d] * inv_rms * float(q_norm_w[d])));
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
            s_vec[d] = float(bfloat(s_vec[d] * inv_rms * float(k_norm_w[d])));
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
// 16b. GQA-4 Flash-Decoding Split-KV (`n_heads = 8, n_kv_heads = 2, D = 256`)
//      Each TG (`128` threads = 4 SIMDgroups) processes ONE KV head across ALL 4
//      GQA query heads (`h = 4*kvh + sg_id`) simultaneously with zero inner barriers,
//      sharing 1 `bfloat4` L1 KV cache line across all 4 query heads!
// Grid: (n_kv_heads = 2, n_tokens, num_splits), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_sdpa_gqa_split_bf16(
    const device bfloat* q_in [[buffer(0)]],      // [n_tokens, 8 * 256]
    const device bfloat* k_cache [[buffer(1)]],   // [kv_stride, 2 * 256]
    const device bfloat* v_cache [[buffer(2)]],   // [kv_stride, 2 * 256]
    const device bfloat* gate_in [[buffer(3)]],   // [n_tokens, 8 * 256] (used when has_gate != 0 && num_splits == 1)
    device bfloat* attn_out [[buffer(4)]],        // [n_tokens, 8 * 256] (written directly when num_splits == 1)
    device float* split_acc [[buffer(5)]],        // [n_tokens, 8, num_splits, 256]
    device float2* split_ml [[buffer(6)]],        // [n_tokens, 8, num_splits]
    constant AMAceSdpaSplitParams& p [[buffer(7)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kvh = tg_pos.x;
    const uint row = tg_pos.y;
    const uint split = tg_pos.z;
    const uint h = kvh * 4u + sg_id;
    if (kvh >= p.n_kv_heads || row >= p.n_tokens || split >= p.num_splits || h >= p.n_heads) return;

    constexpr uint D = 256u;
    const size_t kv_row_stride = size_t(p.n_kv_heads) * D;
    const uint end_key = (p.causal != 0u) ? min(p.pos_offset + row + 1u, p.kv_len) : p.kv_len;
    const uint s_begin = split * p.split_kv;
    const uint s_end = min(s_begin + p.split_kv, end_key);

    const uint d0 = lane * 8u;
    const device bfloat* q_ptr = q_in + (size_t(row) * p.n_heads + h) * D + d0;
    const float4 q0 = float4(*reinterpret_cast<const device bfloat4*>(q_ptr));
    const float4 q1 = float4(*reinterpret_cast<const device bfloat4*>(q_ptr + 4u));

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    for (uint s = s_begin; s < s_end; ++s) {
        const size_t kv_off = size_t(s) * kv_row_stride + size_t(kvh) * D + d0;
        const device bfloat* kp = k_cache + kv_off;
        const device bfloat* vp = v_cache + kv_off;
        const float4 k0 = float4(*reinterpret_cast<const device bfloat4*>(kp));
        const float4 k1 = float4(*reinterpret_cast<const device bfloat4*>(kp + 4u));
        const float score = simd_sum(dot(q0, k0) + dot(q1, k1)) * p.scale;

        const float m_new = (l_i == 0.0f) ? score : max(m_i, score);
        const float alpha = (l_i == 0.0f) ? 0.0f : metal::exp(m_i - m_new);
        const float w = metal::exp(score - m_new);
        l_i = fma(l_i, alpha, w);
        const float4 v0 = float4(*reinterpret_cast<const device bfloat4*>(vp));
        const float4 v1 = float4(*reinterpret_cast<const device bfloat4*>(vp + 4u));
        acc0 = acc0 * alpha + v0 * w;
        acc1 = acc1 * alpha + v1 * w;
        m_i = m_new;
    }

    if (p.num_splits == 1u) {
        device bfloat* o_ptr = attn_out + (size_t(row) * p.n_heads + h) * D + d0;
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float4 o0 = acc0 * inv_l;
        float4 o1 = acc1 * inv_l;
        if (p.has_gate != 0u) {
            const device bfloat* g_ptr = gate_in + (size_t(row) * p.n_heads + h) * D + d0;
            const float4 g0 = float4(*reinterpret_cast<const device bfloat4*>(g_ptr));
            const float4 g1 = float4(*reinterpret_cast<const device bfloat4*>(g_ptr + 4u));
            o0 *= 1.0f / (1.0f + metal::exp(-g0));
            o1 *= 1.0f / (1.0f + metal::exp(-g1));
        }
        *reinterpret_cast<device bfloat4*>(o_ptr) = bfloat4(o0);
        *reinterpret_cast<device bfloat4*>(o_ptr + 4u) = bfloat4(o1);
        return;
    }

    const size_t slot = (size_t(row) * p.n_heads + h) * p.num_splits + split;
    if (lane == 0u) {
        split_ml[slot] = float2(m_i, l_i);
    }
    device float4* dst4 = reinterpret_cast<device float4*>(split_acc + slot * D + d0);
    dst4[0] = acc0;
    dst4[1] = acc1;
}

// Grid: (n_heads = 8, n_tokens, 1), TG: (32, 1, 1)
kernel void am_ace_sdpa_gqa_reduce_bf16(
    const device float* split_acc [[buffer(0)]],
    const device float2* split_ml [[buffer(1)]],
    const device bfloat* gate_in [[buffer(2)]],
    device bfloat* attn_out [[buffer(3)]],
    constant AMAceSdpaSplitParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_pos.x;
    const uint row = tg_pos.y;
    if (h >= p.n_heads || row >= p.n_tokens) return;

    constexpr uint D = 256u;
    const uint d0 = lane * 8u;
    const size_t base_slot = (size_t(row) * p.n_heads + h) * p.num_splits;

    float m_max = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float2 ml = split_ml[base_slot + s];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }

    float l_tot = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        const float2 ml = split_ml[base_slot + s];
        if (ml.y <= 0.0f) continue;
        const float w = metal::exp(ml.x - m_max);
        l_tot = fma(ml.y, w, l_tot);
        const device float4* src4 = reinterpret_cast<const device float4*>(split_acc + (base_slot + s) * D + d0);
        acc0 = fma(src4[0], float4(w), acc0);
        acc1 = fma(src4[1], float4(w), acc1);
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    float4 o0 = acc0 * inv_l;
    float4 o1 = acc1 * inv_l;
    if (p.has_gate != 0u) {
        const device bfloat* g_ptr = gate_in + (size_t(row) * p.n_heads + h) * D + d0;
        const float4 g0 = float4(*reinterpret_cast<const device bfloat4*>(g_ptr));
        const float4 g1 = float4(*reinterpret_cast<const device bfloat4*>(g_ptr + 4u));
        o0 *= 1.0f / (1.0f + metal::exp(-g0));
        o1 *= 1.0f / (1.0f + metal::exp(-g1));
    }
    device bfloat* o_ptr = attn_out + (size_t(row) * p.n_heads + h) * D + d0;
    *reinterpret_cast<device bfloat4*>(o_ptr) = bfloat4(o0);
    *reinterpret_cast<device bfloat4*>(o_ptr + 4u) = bfloat4(o1);
}

// ----------------------------------------------------------------------------
// 16c. Metal 4.0 NAX `matmul2d` FlashAttention-2 (`D = 256`, BF16 -> FP32 online softmax)
//      Accelerates DiT bidirectional full-attention (`M ~ 850`), Text Encoders, and LM Prefill!
// Grid: (ceil(n_tokens / 32), n_heads, 1), TG: (64, 1, 1) (2 SIMDgroups x 16 query rows)
// ----------------------------------------------------------------------------
namespace ace_fa_nax {
constant constexpr uint BQ = 16u;
constant constexpr uint BK = 32u;
constant constexpr uint STEP = 64u;
constant constexpr uint HALF_D = 128u;
constant constexpr uint FULL_D = 256u;

using TensorBf16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>;
constant constexpr auto qk_desc = matmul2d_descriptor(
    BQ, BK, STEP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
constant constexpr auto pv_desc = matmul2d_descriptor(
    BQ, HALF_D, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
using QK = matmul2d<qk_desc, execution_simdgroup>;
using PV = matmul2d<pv_desc, execution_simdgroup>;
using ProbTile = decltype(PV{}.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
using VStaticSlice = decltype(TensorBf16(nullptr, dextents<int, 2>(512, 32)).template slice<HALF_D, BK>(0, 0));
using OutAcc = decltype(PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>());

template <bool FullQ, bool FullK>
inline void step_tile(
    TensorBf16 q_ten,
    TensorBf16 k_ten,
    TensorBf16 v_ten,
    uint q_col_base,
    uint kv_col_base,
    uint qrow,
    uint k_start,
    uint end_kv,
    uint pos_offset,
    bool causal,
    float scale_log2,
    thread float2& peak_state,
    thread float2& mass_state,
    thread OutAcc& out0,
    thread OutAcc& out1
) {
    using QSlice = decltype(q_ten.template slice<STEP, BQ>(0, 0));
    using KSlice = decltype(k_ten.template slice<STEP, BK>(0, 0));
    auto scores = QK{}.template get_destination_cooperative_tensor<QSlice, KSlice, float>();
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) scores[i] = 0.0f;

    #pragma unroll
    for (uint d = 0; d < FULL_D; d += STEP) {
        if constexpr (FullQ && FullK) {
            auto qs = q_ten.template slice<STEP, BQ>(q_col_base + d, qrow);
            auto ks = k_ten.template slice<STEP, BK>(kv_col_base + d, k_start);
            QK{}.run(qs, ks, scores);
        } else if constexpr (FullQ && !FullK) {
            auto qs = q_ten.template slice<STEP, BQ>(q_col_base + d, qrow);
            auto ks = k_ten.slice(kv_col_base + d, k_start);
            QK{}.run(qs, ks, scores);
        } else if constexpr (!FullQ && FullK) {
            auto qs = q_ten.slice(q_col_base + d, qrow);
            auto ks = k_ten.template slice<STEP, BK>(kv_col_base + d, k_start);
            QK{}.run(qs, ks, scores);
        } else {
            auto qs = q_ten.slice(q_col_base + d, qrow);
            auto ks = k_ten.slice(kv_col_base + d, k_start);
            QK{}.run(qs, ks, scores);
        }
    }

    float2 next_peak = peak_state;
    #pragma unroll
    for (uint i = 0; i < scores.get_capacity(); ++i) {
        const auto ij = scores.get_multidimensional_index(i);
        const uint k_pos = k_start + uint(ij[0]);
        const uint q_pos = pos_offset + qrow + uint(ij[1]);
        const bool valid = (k_pos < end_kv) && (!causal || k_pos <= q_pos);
        const float sc = valid ? (scores[i] * scale_log2) : -INFINITY;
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
    }

    if constexpr (FullK) {
        auto v0 = v_ten.template slice<HALF_D, BK>(kv_col_base, k_start);
        auto v1 = v_ten.template slice<HALF_D, BK>(kv_col_base + HALF_D, k_start);
        PV{}.run(probs, v0, out0);
        PV{}.run(probs, v1, out1);
    } else {
        auto v0 = v_ten.slice(kv_col_base, k_start);
        auto v1 = v_ten.slice(kv_col_base + HALF_D, k_start);
        PV{}.run(probs, v0, out0);
        PV{}.run(probs, v1, out1);
    }
}
} // namespace ace_fa_nax

kernel void am_ace_flash_attn_nax_bf16(
    device bfloat* q_in [[buffer(0)]],
    device bfloat* k_cache [[buffer(1)]],
    device bfloat* v_cache [[buffer(2)]],
    const device bfloat* gate_in [[buffer(3)]],
    device bfloat* attn_out [[buffer(4)]],
    constant AMAceSdpaSplitParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    using namespace ace_fa_nax;
    const uint h = group.y;
    const uint qrow = group.x * 32u + sg * BQ;
    if (h >= p.n_heads || qrow >= p.n_tokens) return;

    const uint kvh = h / (p.n_heads / p.n_kv_heads);
    const bool causal = (p.causal != 0u);
    const uint end_kv = causal ? min(p.kv_len, p.pos_offset + min(qrow + BQ, p.n_tokens)) : p.kv_len;
    const uint q_stride = p.n_heads * FULL_D;
    const uint kv_stride = p.n_kv_heads * FULL_D;

    if (end_kv == 0u) {
        for (uint r = 0; r < BQ && (qrow + r) < p.n_tokens; ++r) {
            device bfloat* dst = attn_out + (size_t(qrow + r) * p.n_heads + h) * FULL_D;
            for (uint d = lane; d < FULL_D; d += 32u) dst[d] = bfloat(0.0f);
        }
        return;
    }

    TensorBf16 q_ten(q_in, dextents<int, 2>(int(q_stride), int(p.n_tokens)));
    TensorBf16 k_ten(k_cache, dextents<int, 2>(int(kv_stride), int(end_kv)));
    TensorBf16 v_ten(v_cache, dextents<int, 2>(int(kv_stride), int(end_kv)));

    float2 peak_state = float2(-INFINITY);
    float2 mass_state = float2(0.0f);
    OutAcc out0 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    OutAcc out1 = PV{}.template get_destination_cooperative_tensor<ProbTile, VStaticSlice, float>();
    #pragma unroll
    for (uint i = 0; i < out0.get_capacity(); ++i) {
        out0[i] = 0.0f;
        out1[i] = 0.0f;
    }

    const float scale_log2 = p.scale * M_LOG2E_F;
    const uint q_col = h * FULL_D;
    const uint kv_col = kvh * FULL_D;
    const bool full_q = (qrow + BQ <= p.n_tokens);

    uint k_start = 0u;
    if (full_q) {
        for (; k_start + BK <= end_kv; k_start += BK) {
            step_tile<true, true>(q_ten, k_ten, v_ten, q_col, kv_col, qrow, k_start, end_kv, p.pos_offset, causal, scale_log2, peak_state, mass_state, out0, out1);
        }
        if (k_start < end_kv) {
            step_tile<true, false>(q_ten, k_ten, v_ten, q_col, kv_col, qrow, k_start, end_kv, p.pos_offset, causal, scale_log2, peak_state, mass_state, out0, out1);
        }
    } else {
        for (; k_start + BK <= end_kv; k_start += BK) {
            step_tile<false, true>(q_ten, k_ten, v_ten, q_col, kv_col, qrow, k_start, end_kv, p.pos_offset, causal, scale_log2, peak_state, mass_state, out0, out1);
        }
        if (k_start < end_kv) {
            step_tile<false, false>(q_ten, k_ten, v_ten, q_col, kv_col, qrow, k_start, end_kv, p.pos_offset, causal, scale_log2, peak_state, mass_state, out0, out1);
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
            const uint r_sel = (i % 8u) / 4u;
            const uint d_lo = uint(idx[0]);
            const uint d_hi = HALF_D + d_lo;
            const size_t base = (size_t(row) * p.n_heads + h) * FULL_D;
            float v_lo = out0[i] * inv_mass[r_sel];
            float v_hi = out1[i] * inv_mass[r_sel];
            if (p.has_gate != 0u) {
                v_lo *= acemusic::sigmoid(float(gate_in[base + d_lo]));
                v_hi *= acemusic::sigmoid(float(gate_in[base + d_hi]));
            }
            attn_out[base + d_lo] = bfloat(v_lo);
            attn_out[base + d_hi] = bfloat(v_hi);
        }
    }
}

// ----------------------------------------------------------------------------
// 16d. Zero-ULP Metal 4.0 NAX Fused BF16 SwiGLU (`2048 -> 6144` & `1024 -> 3584`)
//      Matches `linearBf16(gate) + linearBf16(up) + am_ace_swiglu_bf16` bit-for-bit
//      while eliminating 2 kernel launches and 3x intermediate global memory traffic!
// Grid: (N / 64, ceil(rows / 64), 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
template <uint K, uint N>
inline void ace_gemm_bf16_swiglu_nax(
    device bfloat* input,
    device bfloat* gate_weight,
    device bfloat* up_weight,
    device bfloat* output,
    uint rows,
    uint2 group,
    uint simd
) {
    constexpr uint Step = 128u;
    constexpr uint tile = 32u;
    static_assert(K % Step == 0 && N % 64 == 0);
    const uint m = group.y * 64u + (simd >> 1) * tile;
    const uint n = group.x * 64u + (simd & 1u) * tile;
    if (m >= rows || n >= N) return;

    auto a = tensor<device bfloat, dextents<int, 2>, tensor_inline>(input, dextents<int, 2>(int(K), int(rows)));
    using Weights = tensor<device bfloat, extents<int, K, N>, tensor_inline>;
    Weights up(up_weight, extents<int, K, N>()), gates(gate_weight, extents<int, K, N>());
    constexpr auto desc = matmul2d_descriptor(
        tile, tile, Step, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Tile = decltype(a.template slice<Step, tile>(0, 0));
    auto value = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    auto gate = op.template get_destination_cooperative_tensor<Tile, Tile, float>();
    #pragma unroll
    for (uint i = 0; i < value.get_capacity(); ++i) {
        value[i] = 0.0f;
        gate[i] = 0.0f;
    }
    for (uint k = 0; k < K; k += Step) {
        auto wv = up.template slice<Step, tile>(k, n);
        auto wg = gates.template slice<Step, tile>(k, n);
        if (rows - m >= tile) {
            auto x = a.template slice<Step, tile>(k, m);
            op.run(x, wv, value);
            op.run(x, wg, gate);
        } else {
            auto x = a.slice(k, m);
            op.run(x, wv, value);
            op.run(x, wg, gate);
        }
    }
    #pragma unroll
    for (uint i = 0; i < value.get_capacity(); ++i) {
        const auto ij = value.get_multidimensional_index(i);
        const uint row = m + uint(ij[1]);
        const uint col = n + uint(ij[0]);
        if (row < rows) {
            const float g = float(bfloat(gate[i]));
            const float u = float(bfloat(value[i]));
            output[size_t(row) * N + col] = bfloat(acemusic::silu(g) * u);
        }
    }
}

kernel void am_ace_gemm_bf16_swiglu_2048(
    device bfloat* input [[buffer(0)]],
    device bfloat* gate_weight [[buffer(1)]],
    device bfloat* up_weight [[buffer(2)]],
    device bfloat* output [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    ace_gemm_bf16_swiglu_nax<2048u, 6144u>(input, gate_weight, up_weight, output, rows, group, simd);
}

kernel void am_ace_gemm_bf16_swiglu_1024(
    device bfloat* input [[buffer(0)]],
    device bfloat* gate_weight [[buffer(1)]],
    device bfloat* up_weight [[buffer(2)]],
    device bfloat* output [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    ace_gemm_bf16_swiglu_nax<1024u, 3584u>(input, gate_weight, up_weight, output, rows, group, simd);
}

// Zero-copy `Step = 128` Fused BF16 NAX QKV (`4096 + 512 + 512`) and GDN QKV+Z (`6144 + 2048`) for DiT (`K = 2048`)
kernel void am_ace_bf16_qkv_nax_2048(
    device bfloat* input [[buffer(0)]],
    device bfloat* wq [[buffer(1)]],
    device bfloat* wk [[buffer(2)]],
    device bfloat* wv [[buffer(3)]],
    device bfloat* q [[buffer(4)]],
    device bfloat* k [[buffer(5)]],
    device bfloat* v [[buffer(6)]],
    constant uint& rows [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint q_tiles = 4096u / 64u; // 64
    constexpr uint k_tiles = 512u / 64u;  // 8
    const bool is_q = group.x < q_tiles;
    const bool is_v = group.x >= (q_tiles + k_tiles);
    group.x -= is_q ? 0u : (is_v ? (q_tiles + k_tiles) : q_tiles);
    const AMGemmParams p = { rows, is_q ? 4096u : 512u, 2048u, 0u };
    am_gemm_mpp<bfloat, bfloat, false, 32, 128>(
        input,
        is_q ? wq : (is_v ? wv : wk),
        is_q ? q : (is_v ? v : k),
        input,
        p,
        group,
        simd
    );
}

kernel void am_ace_bf16_qkv_z_nax_2048(
    device bfloat* input [[buffer(0)]],
    device bfloat* w_qkv [[buffer(1)]],
    device bfloat* w_z [[buffer(2)]],
    device bfloat* out_qkv [[buffer(3)]],
    device bfloat* out_z [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint qkv_tiles = 6144u / 64u; // 96
    const bool is_qkv = group.x < qkv_tiles;
    if (!is_qkv) group.x -= qkv_tiles;
    const AMGemmParams p = { rows, is_qkv ? 6144u : 2048u, 2048u, 0u };
    am_gemm_mpp<bfloat, bfloat, false, 32, 128>(
        input,
        is_qkv ? w_qkv : w_z,
        is_qkv ? out_qkv : out_z,
        input,
        p,
        group,
        simd
    );
}

// ----------------------------------------------------------------------------
// 16e. Fused BF16 Skinny GDN `[in_proj_a (16); in_proj_b (16)]` -> FP32 (`K = 2048`, any `M`)
// Grid: (8, ceil(M / 8), 1), TG: (128, 1, 1) (4 SIMDgroups -> 4 cols/TG -> 32 cols across 8 TGs)
// ----------------------------------------------------------------------------
template <uint Rows>
inline void ace_bf16_ab_rows(
    const device bfloat4* x,
    const device bfloat4* wa,
    const device bfloat4* wb,
    device float* out_a,
    device float* out_b,
    uint first_row,
    uint valid_rows,
    uint col,
    uint lane
) {
    const device bfloat4* w = (col < 16u) ? (wa + size_t(col) * 512u) : (wb + size_t(col - 16u) * 512u);
    float acc[Rows] = {};
    am_dot_bf16_2048<Rows>(x + size_t(first_row) * 512u, w, acc, lane);
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float sum = simd_sum(acc[r]);
        if (lane == 0u && r < valid_rows) {
            if (col < 16u) {
                out_a[size_t(first_row + r) * 16u + col] = sum;
            } else {
                out_b[size_t(first_row + r) * 16u + (col - 16u)] = sum;
            }
        }
    }
}

kernel void am_ace_bf16_ab_f32(
    const device bfloat4* x [[buffer(0)]],
    const device bfloat4* wa [[buffer(1)]],
    const device bfloat4* wb [[buffer(2)]],
    device float* out_a [[buffer(3)]],
    device float* out_b [[buffer(4)]],
    constant uint& rows [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col = group.x * 4u + sg;
    const uint first = group.y * 8u;
    if (col >= 32u || first >= rows) return;
    const uint rem = min(8u, rows - first);
    switch (rem) {
        case 1: ace_bf16_ab_rows<1>(x, wa, wb, out_a, out_b, first, 1, col, lane); break;
        case 2: ace_bf16_ab_rows<2>(x, wa, wb, out_a, out_b, first, 2, col, lane); break;
        case 3: ace_bf16_ab_rows<3>(x, wa, wb, out_a, out_b, first, 3, col, lane); break;
        case 4: ace_bf16_ab_rows<4>(x, wa, wb, out_a, out_b, first, 4, col, lane); break;
        case 5: ace_bf16_ab_rows<5>(x, wa, wb, out_a, out_b, first, 5, col, lane); break;
        case 6: ace_bf16_ab_rows<6>(x, wa, wb, out_a, out_b, first, 6, col, lane); break;
        case 7: ace_bf16_ab_rows<7>(x, wa, wb, out_a, out_b, first, 7, col, lane); break;
        default: ace_bf16_ab_rows<8>(x, wa, wb, out_a, out_b, first, 8, col, lane); break;
    }
}

// ----------------------------------------------------------------------------
// 16f. Aligned Q8_0 Multi-Row (`M = 1..8` & tiled `M > 8`) Fused Linear / Split / SwiGLU
//      Weight layout: `quants [N, K]` int8 (`uint4` aligned) + `scales [N, K/32]` half.
// ----------------------------------------------------------------------------
namespace ace_q8 {

template <uint Rows, uint FixedK>
inline void dot_rows(
    const device bfloat4* x,
    const device uint4* weights,
    const device half* scales,
    uint col,
    uint k,
    uint lane,
    thread float (&acc)[Rows]
) {
    const uint width = FixedK ? FixedK : k;
    const uint vec16 = width / 16u;
    const uint vec4 = width / 4u;
    const size_t w_base = size_t(col) * vec16;
    for (uint i = lane; i < vec16; i += 32u) {
        const size_t j = w_base + i;
        const uint4 q = weights[j];
        const float d = float(scales[j >> 1]);
        const float4 q0 = float4(as_type<char4>(q.x));
        const float4 q1 = float4(as_type<char4>(q.y));
        const float4 q2 = float4(as_type<char4>(q.z));
        const float4 q3 = float4(as_type<char4>(q.w));
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const device bfloat4* a = x + size_t(r) * vec4 + i * 4u;
            const float sum = dot(float4(a[0]), q0) + dot(float4(a[1]), q1) +
                              dot(float4(a[2]), q2) + dot(float4(a[3]), q3);
            acc[r] = fma(sum, d, acc[r]);
        }
    }
}

template <typename Out, uint Rows>
inline void run_linear(
    const device bfloat4* x,
    const device uint4* w,
    const device half* scales,
    device Out* out,
    constant AMAceQ8LinearParams& p,
    uint first_row,
    uint valid_rows,
    uint col,
    uint lane
) {
    float v[Rows] = {};
    const device bfloat4* x_tile = x + size_t(first_row) * (p.K / 4u);
    if (p.K == 2048u) dot_rows<Rows, 2048u>(x_tile, w, scales, col, p.K, lane, v);
    else if (p.K == 6144u) dot_rows<Rows, 6144u>(x_tile, w, scales, col, p.K, lane, v);
    else if (p.K == 10240u) dot_rows<Rows, 10240u>(x_tile, w, scales, col, p.K, lane, v);
    else dot_rows<Rows, 0u>(x_tile, w, scales, col, p.K, lane, v);

    const bool res = (p.flags & AM_GEMM_RESIDUAL) != 0u;
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float sum = simd_sum(v[r]);
        if (lane == 0u && r < valid_rows) {
            const size_t idx = size_t(first_row + r) * p.N + col;
            if (res) sum += float(out[idx]);
            out[idx] = Out(sum);
        }
    }
}

template <uint Rows>
inline void run_split(
    const device bfloat4* x,
    const device uint4* w,
    const device half* scales,
    device bfloat* out0,
    device bfloat* out1,
    device bfloat* out2,
    constant AMAceQ8LinearParams& p,
    uint first_row,
    uint valid_rows,
    uint col,
    uint lane
) {
    float v[Rows] = {};
    const device bfloat4* x_tile = x + size_t(first_row) * (p.K / 4u);
    if (p.K == 2048u) dot_rows<Rows, 2048u>(x_tile, w, scales, col, p.K, lane, v);
    else dot_rows<Rows, 0u>(x_tile, w, scales, col, p.K, lane, v);

    device bfloat* dst = out0;
    uint local_col = col;
    uint stride = p.n0;
    if (col >= p.n0) {
        if (col < p.n0 + p.n1) {
            dst = out1;
            local_col = col - p.n0;
            stride = p.n1;
        } else {
            dst = out2;
            local_col = col - (p.n0 + p.n1);
            stride = p.N - (p.n0 + p.n1);
        }
    }

    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float sum = simd_sum(v[r]);
        if (lane == 0u && r < valid_rows) {
            dst[size_t(first_row + r) * stride + local_col] = bfloat(sum);
        }
    }
}

template <uint Rows>
inline void run_gate_up_swiglu(
    const device bfloat4* x,
    const device uint4* w_gate,
    const device half* s_gate,
    const device uint4* w_up,
    const device half* s_up,
    device bfloat* out,
    uint ff_dim,
    uint first_row,
    uint valid_rows,
    uint col,
    uint lane
) {
    float g[Rows] = {};
    float u[Rows] = {};
    constexpr uint vec16 = 2048u / 16u;
    constexpr uint vec4 = 2048u / 4u;
    const device bfloat4* x_tile = x + size_t(first_row) * vec4;
    const size_t w_base = size_t(col) * vec16;
    for (uint i = lane; i < vec16; i += 32u) {
        const size_t j = w_base + i;
        const uint4 qg = w_gate[j];
        const uint4 qu = w_up[j];
        const float dg = float(s_gate[j >> 1]);
        const float du = float(s_up[j >> 1]);
        const float4 qg0 = float4(as_type<char4>(qg.x));
        const float4 qg1 = float4(as_type<char4>(qg.y));
        const float4 qg2 = float4(as_type<char4>(qg.z));
        const float4 qg3 = float4(as_type<char4>(qg.w));
        const float4 qu0 = float4(as_type<char4>(qu.x));
        const float4 qu1 = float4(as_type<char4>(qu.y));
        const float4 qu2 = float4(as_type<char4>(qu.z));
        const float4 qu3 = float4(as_type<char4>(qu.w));
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const device bfloat4* a = x_tile + size_t(r) * vec4 + i * 4u;
            const float4 a0 = float4(a[0]);
            const float4 a1 = float4(a[1]);
            const float4 a2 = float4(a[2]);
            const float4 a3 = float4(a[3]);
            const float sum_g = dot(a0, qg0) + dot(a1, qg1) + dot(a2, qg2) + dot(a3, qg3);
            const float sum_u = dot(a0, qu0) + dot(a1, qu1) + dot(a2, qu2) + dot(a3, qu3);
            g[r] = fma(sum_g, dg, g[r]);
            u[r] = fma(sum_u, du, u[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        const float gv = float(bfloat(simd_sum(g[r])));
        const float uv = float(bfloat(simd_sum(u[r])));
        if (lane == 0u && r < valid_rows) {
            out[size_t(first_row + r) * ff_dim + col] = bfloat(acemusic::silu(gv) * uv);
        }
    }
}

} // namespace ace_q8

#define AM_ACE_Q8_LINEAR_KERNEL(name, Out) \
kernel void name( \
    const device bfloat4* x [[buffer(0)]], \
    const device uint4* w [[buffer(1)]], \
    const device half* scales [[buffer(2)]], \
    device Out* out [[buffer(3)]], \
    constant AMAceQ8LinearParams& p [[buffer(4)]], \
    uint2 group [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    const uint col = group.x * 4u + sg; \
    const uint first = group.y * 8u; \
    if (col >= p.N || first >= p.M) return; \
    const uint rem = min(8u, p.M - first); \
    switch (rem) { \
        case 1: ace_q8::run_linear<Out, 1>(x, w, scales, out, p, first, 1, col, lane); break; \
        case 2: ace_q8::run_linear<Out, 2>(x, w, scales, out, p, first, 2, col, lane); break; \
        case 3: ace_q8::run_linear<Out, 3>(x, w, scales, out, p, first, 3, col, lane); break; \
        case 4: ace_q8::run_linear<Out, 4>(x, w, scales, out, p, first, 4, col, lane); break; \
        case 5: ace_q8::run_linear<Out, 5>(x, w, scales, out, p, first, 5, col, lane); break; \
        case 6: ace_q8::run_linear<Out, 6>(x, w, scales, out, p, first, 6, col, lane); break; \
        case 7: ace_q8::run_linear<Out, 7>(x, w, scales, out, p, first, 7, col, lane); break; \
        default: ace_q8::run_linear<Out, 8>(x, w, scales, out, p, first, 8, col, lane); break; \
    } \
}

AM_ACE_Q8_LINEAR_KERNEL(am_ace_q8_linear_f32, float)
AM_ACE_Q8_LINEAR_KERNEL(am_ace_q8_linear_bf16, bfloat)
#undef AM_ACE_Q8_LINEAR_KERNEL

kernel void am_ace_q8_split_bf16(
    const device bfloat4* x [[buffer(0)]],
    const device uint4* w [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device bfloat* out1 [[buffer(4)]],
    device bfloat* out2 [[buffer(5)]],
    constant AMAceQ8LinearParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col = group.x * 4u + sg;
    const uint first = group.y * 8u;
    if (col >= p.N || first >= p.M) return;
    const uint rem = min(8u, p.M - first);
    switch (rem) {
        case 1: ace_q8::run_split<1>(x, w, scales, out0, out1, out2, p, first, 1, col, lane); break;
        case 2: ace_q8::run_split<2>(x, w, scales, out0, out1, out2, p, first, 2, col, lane); break;
        case 3: ace_q8::run_split<3>(x, w, scales, out0, out1, out2, p, first, 3, col, lane); break;
        case 4: ace_q8::run_split<4>(x, w, scales, out0, out1, out2, p, first, 4, col, lane); break;
        case 5: ace_q8::run_split<5>(x, w, scales, out0, out1, out2, p, first, 5, col, lane); break;
        case 6: ace_q8::run_split<6>(x, w, scales, out0, out1, out2, p, first, 6, col, lane); break;
        case 7: ace_q8::run_split<7>(x, w, scales, out0, out1, out2, p, first, 7, col, lane); break;
        default: ace_q8::run_split<8>(x, w, scales, out0, out1, out2, p, first, 8, col, lane); break;
    }
}

kernel void am_ace_q8_gate_up_swiglu(
    const device bfloat4* x [[buffer(0)]],
    const device uint4* w_gate [[buffer(1)]],
    const device half* s_gate [[buffer(2)]],
    const device uint4* w_up [[buffer(3)]],
    const device half* s_up [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant AMAceQ8LinearParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint col = group.x * 4u + sg;
    const uint first = group.y * 8u;
    if (col >= p.N || first >= p.M) return;
    const uint rem = min(8u, p.M - first);
    switch (rem) {
        case 1: ace_q8::run_gate_up_swiglu<1>(x, w_gate, s_gate, w_up, s_up, out, p.N, first, 1, col, lane); break;
        case 2: ace_q8::run_gate_up_swiglu<2>(x, w_gate, s_gate, w_up, s_up, out, p.N, first, 2, col, lane); break;
        case 3: ace_q8::run_gate_up_swiglu<3>(x, w_gate, s_gate, w_up, s_up, out, p.N, first, 3, col, lane); break;
        case 4: ace_q8::run_gate_up_swiglu<4>(x, w_gate, s_gate, w_up, s_up, out, p.N, first, 4, col, lane); break;
        case 5: ace_q8::run_gate_up_swiglu<5>(x, w_gate, s_gate, w_up, s_up, out, p.N, first, 5, col, lane); break;
        case 6: ace_q8::run_gate_up_swiglu<6>(x, w_gate, s_gate, w_up, s_up, out, p.N, first, 6, col, lane); break;
        case 7: ace_q8::run_gate_up_swiglu<7>(x, w_gate, s_gate, w_up, s_up, out, p.N, first, 7, col, lane); break;
        default: ace_q8::run_gate_up_swiglu<8>(x, w_gate, s_gate, w_up, s_up, out, p.N, first, 8, col, lane); break;
    }
}

// ----------------------------------------------------------------------------
// 16g. DSpark Target Tap Capture & Zero-Recompute GDN Verify / Commit
// ----------------------------------------------------------------------------
kernel void am_ace_tap_copy_bf16(
    const device float* x_in [[buffer(0)]],   // [n_tokens, d_model]
    device bfloat* taps_out [[buffer(1)]],    // [n_tokens, num_taps * d_model]
    constant AMAceTapCopyParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    const uint total = p.n_tokens * p.d_model;
    if (gid >= total) return;
    const uint row = gid / p.d_model;
    const uint col = gid % p.d_model;
    const size_t dst_stride = size_t(p.num_taps) * p.d_model;
    taps_out[size_t(row) * dst_stride + size_t(p.tap_slot) * p.d_model + col] = bfloat(x_in[gid]);
}

// Runs GDN scan across `n_tokens <= 8` verify tokens WITHOUT mutating `state_in`,
// snapshotting `sRow` after EVERY token `s in 0..n_tokens-1` into `rec_hist` so
// partial speculative acceptance rolls back in 0.04 ms with zero recomputation!
kernel void am_ace_gdn_scan_verify_bf16(
    const device bfloat* conv_out [[buffer(0)]], // [n_tokens, 2*n_k*dk + n_v*dv]
    const device float* a_in [[buffer(1)]],      // [n_tokens, n_v]
    const device float* b_in [[buffer(2)]],      // [n_tokens, n_v]
    const device bfloat* A_log [[buffer(3)]],    // [n_v]
    const device bfloat* dt_bias [[buffer(4)]],  // [n_v]
    const device float* state_in [[buffer(5)]],  // [n_v, dv, dk] (read-only during verify!)
    device float* rec_hist [[buffer(6)]],        // [n_tokens, num_gdn_visits, n_v * dv * dk]
    device bfloat* y_out [[buffer(7)]],          // [n_tokens, n_v * dv]
    constant AMAceGdnVerifyParams& p [[buffer(8)]],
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
    const size_t state_elems = size_t(p.n_v) * p.dv * p.dk;

    const float neg_A = -metal::exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);

    float4 sRow[rows];
    #pragma unroll
    for (uint r = 0u; r < rows; ++r) {
        const uint vi = v_base + r;
        if (vi < p.dv) {
            const device float* sp = state_in + (size_t(hv) * p.dv + vi) * p.dk + k0;
            sRow[r] = *(const device float4*)sp;
        } else {
            sRow[r] = float4(0.0f);
        }
    }

    for (uint s = 0u; s < p.n_tokens; ++s) {
        const device bfloat* row_ptr = conv_out + size_t(s) * stride;
        const device bfloat* q_src = row_ptr + size_t(hk) * p.dk + k0;
        const device bfloat* k_src = row_ptr + key_dim + size_t(hk) * p.dk + k0;
        const device bfloat* v_src = row_ptr + 2u * key_dim + size_t(hv) * p.dv;

        float4 q4 = float4(*reinterpret_cast<const device bfloat4*>(q_src));
        float4 k4 = float4(*reinterpret_cast<const device bfloat4*>(k_src));

        q4 *= rsqrt(simd_sum(dot(q4, q4)) + p.eps) * p.q_inv_scale;
        k4 *= rsqrt(simd_sum(dot(k4, k4)) + p.eps);

        const float a_val = a_in[size_t(s) * p.n_v + hv];
        const float b_val = b_in[size_t(s) * p.n_v + hv];
        const float decay = metal::exp(neg_A * acemusic::softplus(a_val + dt_b));
        const float beta = acemusic::sigmoid(b_val);

        device bfloat* y_dst = y_out + (size_t(s) * p.n_v + hv) * p.dv;
        device float* hist_dst = rec_hist + (size_t(s) * p.num_gdn_visits + p.gdn_visit_idx) * state_elems;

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
                device float* hp = hist_dst + (size_t(hv) * p.dv + vi) * p.dk + k0;
                *(device float4*)hp = sRow[r];
            }
        }
    }
}

// Commits `accepted_step` (`committed_rows = 1 + accepted_step`) across ALL 24 GDN visits in ONE dispatch!
// `visit_byte_offs[g]` holds `uint2(conv_state_byte_off, rec_state_byte_off)` inside `cache_buf`.
// Grid: (ceil(state_elems / 256), num_gdn_visits, 1), TG: (256, 1, 1)
kernel void am_ace_gdn_commit_verify(
    device uchar* cache_buf [[buffer(0)]],
    const device float* rec_hist [[buffer(1)]],
    const device bfloat* qkv_hist [[buffer(2)]],
    constant uint2* visit_byte_offs [[buffer(3)]],
    constant AMAceGdnCommitParams& p [[buffer(4)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint idx = tg_pos.x * 256u + tid;
    const uint g = tg_pos.y;
    if (g >= p.num_gdn_visits) return;

    const uint2 offs = visit_byte_offs[g];
    if (idx < p.state_elems) {
        device float* rec_dst = reinterpret_cast<device float*>(cache_buf + offs.y);
        const device float* rec_src = rec_hist + (size_t(p.accepted_step) * p.num_gdn_visits + g) * p.state_elems;
        rec_dst[idx] = rec_src[idx];
    }

    if (idx < p.channels && p.committed_rows > 0u) {
        const uint c = idx;
        device bfloat* conv_st = reinterpret_cast<device bfloat*>(cache_buf + offs.x);
        const device bfloat* qkv_in = qkv_hist + size_t(g) * p.max_verify_rows * p.channels;
        const bfloat s1 = conv_st[p.channels + c];
        const bfloat s2 = conv_st[2u * p.channels + c];

        if (p.committed_rows == 1u) {
            conv_st[c] = s1;
            conv_st[p.channels + c] = s2;
            conv_st[2u * p.channels + c] = qkv_in[c];
        } else if (p.committed_rows == 2u) {
            conv_st[c] = s2;
            conv_st[p.channels + c] = qkv_in[c];
            conv_st[2u * p.channels + c] = qkv_in[p.channels + c];
        } else {
            const size_t base = size_t(p.committed_rows - 3u);
            conv_st[c] = qkv_in[base * p.channels + c];
            conv_st[p.channels + c] = qkv_in[(base + 1u) * p.channels + c];
            conv_st[2u * p.channels + c] = qkv_in[(base + 2u) * p.channels + c];
        }
    }
}

// ----------------------------------------------------------------------------
// 16h. DSpark Q8 Markov Bias (`logits[col] += dot(w2_q8[vocab_offset + col], w1_bf16[ids[slot_idx]])`)
//      `rank = 256`: 32 lanes x 8 int8 elements (`uint2` load) = 256 elements in 1 unlooped step!
// Grid: (ceil(vocab_count / 4), 1, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_dspark_markov_q8_add(
    const device uint32_t* ids_buf [[buffer(0)]],
    const device bfloat4* w1_bf16 [[buffer(1)]],   // [vocab_size, 256 / 4]
    const device uint2* w2_quants [[buffer(2)]],   // [vocab_size, 256 / 8]
    const device half* w2_scales [[buffer(3)]],    // [vocab_size, 256 / 32]
    device float* logits_inout [[buffer(4)]],      // [vocab_count] (row `slot_idx`)
    constant AMAceMarkovParams& p [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 s_w1[64]; // 256 floats = 1 KiB
    const uint32_t prev_tok = ids_buf[p.slot_idx];
    if (tid < 64u) {
        s_w1[tid] = float4(w1_bf16[size_t(prev_tok) * 64u + tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint local_col = group * 4u + sg;
    if (local_col >= p.vocab_count) return;
    const size_t abs_col = size_t(p.vocab_offset) + local_col;

    // Each lane owns 8 elements (`2 * lane` and `2 * lane + 1` in `s_w1`), sharing 1 scale per 4 lanes (`lane >> 2`).
    const uint2 q8 = w2_quants[abs_col * 32u + lane];
    const float sc = float(w2_scales[abs_col * 8u + (lane >> 2)]);
    const float4 q_lo = float4(as_type<char4>(q8.x));
    const float4 q_hi = float4(as_type<char4>(q8.y));
    const float part = (dot(s_w1[2u * lane], q_lo) + dot(s_w1[2u * lane + 1u], q_hi)) * sc;
    const float bias = simd_sum(part);
    if (lane == 0u) {
        logits_inout[local_col] += bias;
    }
}

// ----------------------------------------------------------------------------
// 16i. 2-Stage GPU Exact Penalized Top-K + Top-P Sampler (`limit <= 128`, lowest-ID tie-break)
//      Stage 1 Grid: (AM_ACE_TOPK_GROUPS = 64, n_rows, 1), TG: (256, 1, 1)
//      Stage 2 Grid: (1, n_rows, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void am_ace_topk_stage1(
    const device float* logits_base [[buffer(0)]],   // [total_rows, vocab_stride]
    const device uint32_t* hist_ids [[buffer(1)]],   // [hist_len]
    const device uint32_t* draft_ids [[buffer(2)]],  // `ids_buf` (`draft_ids[1 .. 1 + seq_step]`)
    device float* stage1_vals [[buffer(3)]],         // [n_rows, 64, AM_ACE_TOPK_MAX_K]
    device uint32_t* stage1_ids [[buffer(4)]],       // [n_rows, 64, AM_ACE_TOPK_MAX_K]
    device atomic_uint* nonfinite_flag [[buffer(5)]],
    constant AMAceTopkParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint grp = tg_pos.x;
    const uint r = tg_pos.y;
    if (grp >= AM_ACE_TOPK_GROUPS || r >= p.n_rows) return;

    const uint seq_step = p.row_offset + r;
    const uint d_cnt = (p.window > 0u && p.penalty > 1.0f) ? min(seq_step, p.window) : 0u;
    const uint h_budget = (p.window > d_cnt && p.penalty > 1.0f) ? (p.window - d_cnt) : 0u;
    const uint h_cnt = min(p.hist_len, h_budget);
    const uint win_cnt = h_cnt + d_cnt;

    threadgroup uint32_t s_win[128];
    if (tid < win_cnt && tid < 128u) {
        if (tid < h_cnt) {
            s_win[tid] = hist_ids[p.hist_len - h_cnt + tid];
        } else {
            s_win[tid] = draft_ids[1u + seq_step - d_cnt + (tid - h_cnt)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint MAX_PER_THREAD = 18u; // ceil(280845 / (64 * 256)) = 18
    float l_val[MAX_PER_THREAD];
    uint32_t l_id[MAX_PER_THREAD];
    #pragma unroll
    for (uint m = 0; m < MAX_PER_THREAD; ++m) {
        l_val[m] = -INFINITY;
        l_id[m] = 0xffffffffu;
    }

    const device float* row_logits = logits_base + size_t(seq_step) * p.vocab_stride;
    const uint stride = AM_ACE_TOPK_GROUPS * 256u;
    uint slot = 0u;
    bool bad = false;
    for (uint i = grp * 256u + tid; i < p.vocab_count && slot < MAX_PER_THREAD; i += stride, ++slot) {
        const uint32_t tok_id = p.vocab_first + i;
        if (p.is_music_stage != 0u) {
            const bool allowed = (tok_id == p.stop_lo) || (tok_id == p.stop_hi) ||
                                 (tok_id >= p.music_first && tok_id <= p.music_last);
            if (!allowed) continue;
        }
        const float raw = row_logits[i];
        if (!isfinite(raw)) {
            bad = true;
            continue;
        }
        float v = raw;
        if (win_cnt > 0u) {
            uint occ = 0u;
            for (uint w = 0u; w < win_cnt && w < 128u; ++w) {
                occ += uint(s_win[w] == tok_id);
            }
            if (occ > 0u) {
                const float alpha = metal::pow(p.penalty, float(occ));
                v = (raw < 0.0f) ? (raw * alpha) : (raw / alpha);
            }
        }
        l_val[slot] = v;
        l_id[slot] = tok_id;
    }
    if (bad) {
        atomic_store_explicit(nonfinite_flag, 1u, memory_order_relaxed);
    }

    threadgroup float s_v[8];
    threadgroup uint32_t s_i[8];
    const size_t out_base = (size_t(r) * AM_ACE_TOPK_GROUPS + grp) * AM_ACE_TOPK_MAX_K;

    for (uint iter = 0u; iter < p.limit; ++iter) {
        float best_v = -INFINITY;
        uint32_t best_id = 0xffffffffu;
        uint best_m = 0u;
        #pragma unroll
        for (uint m = 0; m < MAX_PER_THREAD; ++m) {
            const float mv = l_val[m];
            const uint32_t mid = l_id[m];
            if (mid != 0xffffffffu && (mv > best_v || (mv == best_v && mid < best_id))) {
                best_v = mv;
                best_id = mid;
                best_m = m;
            }
        }

        const float sg_v = simd_max(best_v);
        const uint32_t sg_i = (sg_v == -INFINITY)
            ? 0xffffffffu
            : simd_min((best_v == sg_v) ? best_id : 0xffffffffu);
        if (lane == 0u) {
            s_v[sg_id] = sg_v;
            s_i[sg_id] = sg_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            const float v8 = (lane < 8u) ? s_v[lane] : -INFINITY;
            const uint32_t i8 = (lane < 8u) ? s_i[lane] : 0xffffffffu;
            const float w_v = simd_max(v8);
            const uint32_t w_i = (w_v == -INFINITY)
                ? 0xffffffffu
                : simd_min((v8 == w_v) ? i8 : 0xffffffffu);
            if (lane == 0u) {
                s_v[0] = w_v;
                s_i[0] = w_i;
                stage1_vals[out_base + iter] = w_v;
                stage1_ids[out_base + iter] = w_i;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t chosen = s_i[0];
        if (chosen == 0xffffffffu) {
            if (tid == 0u) {
                for (uint rest = iter + 1u; rest < p.limit; ++rest) {
                    stage1_vals[out_base + rest] = -INFINITY;
                    stage1_ids[out_base + rest] = 0xffffffffu;
                }
            }
            break;
        }
        if (best_id == chosen) {
            l_val[best_m] = -INFINITY;
            l_id[best_m] = 0xffffffffu;
        }
    }
}

kernel void am_ace_topk_stage2(
    const device float* stage1_vals [[buffer(0)]],   // [n_rows, 64, AM_ACE_TOPK_MAX_K]
    const device uint32_t* stage1_ids [[buffer(1)]], // [n_rows, 64, AM_ACE_TOPK_MAX_K]
    const device float* u_rand [[buffer(2)]],        // [total_rows] uniform [0, 1)
    device float* top_vals_out [[buffer(3)]],        // [total_rows, AM_ACE_TOPK_MAX_K] (logits when do_sample=0, probs when do_sample=1)
    device uint32_t* top_ids_out [[buffer(4)]],      // [total_rows, AM_ACE_TOPK_MAX_K]
    device uint32_t* kept_len_out [[buffer(5)]],     // [total_rows]
    device uint32_t* sampled_ids_out [[buffer(6)]],  // `ids_buf` (writes `sampled_ids_out[1 + seq_step]` when do_sample=1)
    constant AMAceTopkParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint r = tg_pos.y;
    if (tg_pos.x > 0u || r >= p.n_rows) return;

    // 64 * 128 / 256 = 32 candidates max per thread!
    constexpr uint MAX_S2 = 32u;
    float l_val[MAX_S2];
    uint32_t l_id[MAX_S2];
    #pragma unroll
    for (uint m = 0; m < MAX_S2; ++m) {
        l_val[m] = -INFINITY;
        l_id[m] = 0xffffffffu;
    }

    const uint total_cands = AM_ACE_TOPK_GROUPS * p.limit;
    const size_t s1_row_base = size_t(r) * AM_ACE_TOPK_GROUPS * AM_ACE_TOPK_MAX_K;
    uint slot = 0u;
    for (uint c = tid; c < total_cands && slot < MAX_S2; c += 256u, ++slot) {
        const uint grp = c / p.limit;
        const uint k = c % p.limit;
        const size_t idx = s1_row_base + size_t(grp) * AM_ACE_TOPK_MAX_K + k;
        l_val[slot] = stage1_vals[idx];
        l_id[slot] = stage1_ids[idx];
    }

    threadgroup float s_v[8];
    threadgroup uint32_t s_i[8];
    threadgroup float s_top_v[AM_ACE_TOPK_MAX_K];
    threadgroup uint32_t s_top_i[AM_ACE_TOPK_MAX_K];
    threadgroup uint32_t s_actual_k;
    if (tid == 0u) s_actual_k = 0u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint iter = 0u; iter < p.limit; ++iter) {
        float best_v = -INFINITY;
        uint32_t best_id = 0xffffffffu;
        uint best_m = 0u;
        #pragma unroll
        for (uint m = 0; m < MAX_S2; ++m) {
            const float mv = l_val[m];
            const uint32_t mid = l_id[m];
            if (mid != 0xffffffffu && (mv > best_v || (mv == best_v && mid < best_id))) {
                best_v = mv;
                best_id = mid;
                best_m = m;
            }
        }

        const float sg_v = simd_max(best_v);
        const uint32_t sg_i = (sg_v == -INFINITY)
            ? 0xffffffffu
            : simd_min((best_v == sg_v) ? best_id : 0xffffffffu);
        if (lane == 0u) {
            s_v[sg_id] = sg_v;
            s_i[sg_id] = sg_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            const float v8 = (lane < 8u) ? s_v[lane] : -INFINITY;
            const uint32_t i8 = (lane < 8u) ? s_i[lane] : 0xffffffffu;
            const float w_v = simd_max(v8);
            const uint32_t w_i = (w_v == -INFINITY)
                ? 0xffffffffu
                : simd_min((v8 == w_v) ? i8 : 0xffffffffu);
            if (lane == 0u) {
                s_v[0] = w_v;
                s_i[0] = w_i;
                if (w_i != 0xffffffffu) {
                    s_top_v[iter] = w_v;
                    s_top_i[iter] = w_i;
                    s_actual_k = iter + 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint32_t chosen = s_i[0];
        if (chosen == 0xffffffffu) break;
        if (best_id == chosen) {
            l_val[best_m] = -INFINITY;
            l_id[best_m] = 0xffffffffu;
        }
    }

    const uint seq_step = p.row_offset + r;
    const size_t dst_base = size_t(seq_step) * AM_ACE_TOPK_MAX_K;
    const uint k_len = s_actual_k;

    if (p.do_sample == 0u) {
        for (uint k = tid; k < k_len; k += 256u) {
            top_vals_out[dst_base + k] = s_top_v[k];
            top_ids_out[dst_base + k] = s_top_i[k];
        }
        if (tid == 0u) kept_len_out[seq_step] = k_len;
        return;
    }

    if (tid == 0u) {
        if (k_len == 0u) {
            kept_len_out[seq_step] = 0u;
            return;
        }
        if (p.inv_temp <= 0.0f || k_len == 1u) {
            top_vals_out[dst_base] = 1.0f;
            top_ids_out[dst_base] = s_top_i[0];
            kept_len_out[seq_step] = 1u;
            sampled_ids_out[1u + seq_step] = s_top_i[0];
            return;
        }

        const float max_sc = s_top_v[0] * p.inv_temp;
        float sum_exp = 0.0f;
        for (uint k = 0u; k < k_len; ++k) {
            const float pr = metal::exp(s_top_v[k] * p.inv_temp - max_sc);
            s_top_v[k] = pr;
            sum_exp += pr;
        }

        uint kept = k_len;
        float kept_mass = sum_exp;
        if (p.top_p < 1.0f) {
            const float thr = p.top_p * sum_exp;
            float run = 0.0f;
            for (uint k = 0u; k < k_len; ++k) {
                run += s_top_v[k];
                if (run >= thr) {
                    kept = k + 1u;
                    kept_mass = run;
                    break;
                }
            }
        }

        const float inv_mass = (kept_mass > 0.0f) ? (1.0f / kept_mass) : 0.0f;
        const float target_u = u_rand[seq_step] * kept_mass;
        float acc = 0.0f;
        uint32_t chosen_tok = s_top_i[kept - 1u];
        bool picked = false;
        for (uint k = 0u; k < kept; ++k) {
            const float raw_p = s_top_v[k];
            acc += raw_p;
            if (!picked && target_u <= acc) {
                chosen_tok = s_top_i[k];
                picked = true;
            }
            top_vals_out[dst_base + k] = raw_p * inv_mass;
            top_ids_out[dst_base + k] = s_top_i[k];
        }
        kept_len_out[seq_step] = kept;
        sampled_ids_out[1u + seq_step] = chosen_tok;
    }
}
