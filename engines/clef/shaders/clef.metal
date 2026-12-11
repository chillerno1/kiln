// ============================================================================
// clef.metal — Metal 4.0 (NAX) Kernels for Cloudflare Clef (`Qwen3_5` + `JointSchemaHead`)
// Target: Apple Silicon Metal 4.0 (MTLGPUFamilyMetal4, Unified Memory)
// ============================================================================

#include "clef_abi.h"
#include "include/kiln_nax_gemm.h"

using namespace metal;

inline float clef_silu(float x) {
    return x / (1.0f + metal::exp(-x));
}

inline float clef_sigmoid(float x) {
    return 1.0f / (1.0f + metal::exp(-x));
}

inline float clef_softplus(float x) {
    return (x > 20.0f) ? x : metal::log(1.0f + metal::exp(x));
}

// ----------------------------------------------------------------------------
// 1. BF16 Token Embedding Gather -> FP32 Residual Stream [n_tokens, d_model]
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void clef_embed_bf16_f32(
    const device uint32_t* tok_ids [[buffer(0)]],
    const device bfloat* embd [[buffer(1)]],
    device float* x_out [[buffer(2)]],
    constant ClefEmbedParams& p [[buffer(3)]],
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
// 2. Zero-Centered Qwen3_5RMSNorm (`(1.0 + float(w[d]))`) -> BF16 [n_tokens, d_model]
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void clef_rmsnorm_1pw_bf16(
    const device float* x_in [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y_out [[buffer(2)]],
    constant ClefNormParams& p [[buffer(3)]],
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

    for (uint d = tid; d < p.d_model; d += 256u) {
        y[d] = bfloat(x[d] * inv_rms * (1.0f + float(w[d])));
    }
}

// ----------------------------------------------------------------------------
// 3. GatedDeltaNet Causal Depthwise Conv1d (k = 4, padding = 3) + SiLU -> BF16
// Grid: (ceil(channels / 256), n_tokens, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void clef_gdn_conv1d_silu_bf16(
    const device bfloat* qkv_in [[buffer(0)]],
    const device bfloat* conv_w [[buffer(1)]],
    device bfloat* conv_out [[buffer(2)]],
    constant ClefGdnConvParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c = tg_pos.x * 256u + tid;
    const uint t = tg_pos.y;
    if (c >= p.channels || t >= p.n_tokens) return;

    const device bfloat* w = conv_w + size_t(c) * p.kernel_size; // k = 4
    float acc = float(w[3]) * float(qkv_in[size_t(t) * p.channels + c]);
    if (t >= 1u) acc = fma(float(w[2]), float(qkv_in[size_t(t - 1u) * p.channels + c]), acc);
    if (t >= 2u) acc = fma(float(w[1]), float(qkv_in[size_t(t - 2u) * p.channels + c]), acc);
    if (t >= 3u) acc = fma(float(w[0]), float(qkv_in[size_t(t - 3u) * p.channels + c]), acc);

    conv_out[size_t(t) * p.channels + c] = bfloat(clef_silu(acc));
}

// ----------------------------------------------------------------------------
// 4. Register-Resident FP32 GatedDeltaNet Recurrent Scan (`use_cache = false`)
// Each 32-lane SIMDgroup owns 8 `v`-rows (`float4 sRow[8]` in registers for `dk <= 128`),
// scanning `t = 0..n_tokens-1` with zero DRAM state traffic and zero barriers.
// Grid: (n_v, ceil(dv / 32), 1), TG: (128, 1, 1) (4 SIMDgroups * 8 rows = 32 dv rows/TG)
// ----------------------------------------------------------------------------
kernel void clef_gdn_scan_reg_bf16(
    const device bfloat* conv_out [[buffer(0)]], // [n_tokens, 2*n_k*dk + n_v*dv]
    const device float* a_in [[buffer(1)]],      // [n_tokens, n_v]
    const device float* b_in [[buffer(2)]],      // [n_tokens, n_v]
    const device bfloat* A_log [[buffer(3)]],    // [n_v]
    const device bfloat* dt_bias [[buffer(4)]],  // [n_v]
    device bfloat* y_out [[buffer(5)]],          // [n_tokens, n_v * dv]
    constant ClefGdnScanParams& p [[buffer(6)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint hv = tg_pos.x;
    const uint v_base = tg_pos.y * 32u + sg_id * 8u;
    if (hv >= p.n_v || v_base >= p.dv) return;

    const uint group_rep = p.n_v / p.n_k;
    const uint hk = hv / group_rep;
    const uint key_dim = p.n_k * p.dk;
    const uint val_dim = p.n_v * p.dv;
    const uint stride = 2u * key_dim + val_dim;

    const float neg_A = -metal::exp(float(A_log[hv]));
    const float dt_b = float(dt_bias[hv]);

    float4 sRow[8];
    #pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
        sRow[r] = float4(0.0f);
    }

    for (uint t = 0u; t < p.n_tokens; ++t) {
        const device bfloat* row_ptr = conv_out + size_t(t) * stride;
        const device bfloat* q_src = row_ptr + size_t(hk) * p.dk;
        const device bfloat* k_src = row_ptr + key_dim + size_t(hk) * p.dk;
        const device bfloat* v_src = row_ptr + 2u * key_dim + size_t(hv) * p.dv;

        float4 q4 = float4(0.0f);
        float4 k4 = float4(0.0f);
        if (p.dk == 128u) {
            const uint k0 = lane * 4u;
            q4 = float4(as_type<bfloat4>(*(const device uint2*)(q_src + k0)));
            k4 = float4(as_type<bfloat4>(*(const device uint2*)(k_src + k0)));
        } else {
            for (uint c = 0u; c < 4u; ++c) {
                const uint ki = lane * 4u + c;
                if (ki < p.dk) {
                    q4[c] = float(q_src[ki]);
                    k4[c] = float(k_src[ki]);
                }
            }
        }
        q4 *= rsqrt(simd_sum(dot(q4, q4)) + p.eps) * p.q_inv_scale;
        k4 *= rsqrt(simd_sum(dot(k4, k4)) + p.eps);

        const float a_val = a_in[size_t(t) * p.n_v + hv];
        const float b_val = b_in[size_t(t) * p.n_v + hv];
        const float decay = metal::exp(neg_A * clef_softplus(a_val + dt_b));
        const float beta = clef_sigmoid(b_val);

        device bfloat* y_dst = y_out + (size_t(t) * p.n_v + hv) * p.dv;
        #pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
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
}

// ----------------------------------------------------------------------------
// 5. Qwen3_5RMSNormGated(y, z, activation="silu") -> BF16 [n_tokens, n_v * dv]
// Note: `norm_w` [dv] is standard unit-initialized weight (NOT 1 + w!), and
// gate activation in Qwen3_5 is `silu(z)` (unlike Qwen4's `sigmoid(z)`).
// Grid: (n_v, n_tokens, 1), TG: (32, 1, 1)
// ----------------------------------------------------------------------------
kernel void clef_gdn_rmsnorm_gated_silu_bf16(
    const device bfloat* x_in [[buffer(0)]],
    const device bfloat* z_gate [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    device bfloat* y_out [[buffer(3)]],
    constant ClefGdnNormGateParams& p [[buffer(4)]],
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
        const float gated = normed * clef_silu(float(zr[d]));
        yr[d] = bfloat(gated);
    }
}

// ----------------------------------------------------------------------------
// 6. Full-Attention Q/Gate Split + Zero-Centered Q/K RMSNorm + Partial NeoX RoPE
// Grid: (n_heads + n_kv_heads, n_tokens, 1), TG: (32, 1, 1)
// Supports arbitrary `head_dim <= 256` (`head_dim % 32 == 0`) and even `rotary_dim`.
// ----------------------------------------------------------------------------
kernel void clef_full_attn_qknorm_rope_bf16(
    const device bfloat* q_proj_out [[buffer(0)]], // [n_tokens, n_heads * 2 * head_dim]
    const device bfloat* k_proj_out [[buffer(1)]], // [n_tokens, n_kv_heads * head_dim]
    const device bfloat* q_norm_w [[buffer(2)]],   // [head_dim] (zero-centered 1 + w)
    const device bfloat* k_norm_w [[buffer(3)]],   // [head_dim] (zero-centered 1 + w)
    device bfloat* q_out [[buffer(4)]],            // [n_tokens, n_heads * head_dim]
    device bfloat* gate_out [[buffer(5)]],         // [n_tokens, n_heads * head_dim]
    device bfloat* k_out [[buffer(6)]],            // [n_tokens, n_kv_heads * head_dim]
    constant ClefFullAttnPrepParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint unit = tg_pos.x;
    const uint row = tg_pos.y;
    if (row >= p.n_tokens) return;
    const uint D = p.head_dim;
    const uint half_rot = p.rotary_dim >> 1;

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
                const float ang = float(row) * inv_freq;
                out_v = s_vec[d] * metal::cos(ang) - s_vec[d + half_rot] * metal::sin(ang);
            } else if (d < p.rotary_dim) {
                const uint pair = d - half_rot;
                const float inv_freq = 1.0f / metal::pow(p.rope_theta, float(2u * pair) / float(p.rotary_dim));
                const float ang = float(row) * inv_freq;
                out_v = s_vec[d] * metal::cos(ang) + s_vec[pair] * metal::sin(ang);
            }
            q_dst[d] = bfloat(out_v);
        }
    } else {
        const uint kvh = unit - p.n_heads;
        if (kvh >= p.n_kv_heads) return;
        const device bfloat* k_src = k_proj_out + (size_t(row) * p.n_kv_heads + kvh) * D;
        device bfloat* k_dst = k_out + (size_t(row) * p.n_kv_heads + kvh) * D;

        float sq = 0.0f;
        for (uint d = lane; d < D; d += 32u) {
            const float xv = float(k_src[d]);
            s_vec[d] = xv;
            sq = fma(xv, xv, sq);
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
                const float ang = float(row) * inv_freq;
                out_v = s_vec[d] * metal::cos(ang) - s_vec[d + half_rot] * metal::sin(ang);
            } else if (d < p.rotary_dim) {
                const uint pair = d - half_rot;
                const float inv_freq = 1.0f / metal::pow(p.rope_theta, float(2u * pair) / float(p.rotary_dim));
                const float ang = float(row) * inv_freq;
                out_v = s_vec[d] * metal::cos(ang) + s_vec[pair] * metal::sin(ang);
            }
            k_dst[d] = bfloat(out_v);
        }
    }
}

// ----------------------------------------------------------------------------
// 7. 4-SIMDgroup Striped Causal GQA Online-Softmax + Fused `sigmoid(gate)` Output
// Grid: (n_heads, n_tokens, 1), TG: (128, 1, 1) (4 SIMDgroups stripe over keys 0..row)
// Supports `head_dim <= 256` (`head_dim % 32 == 0`, up to 8 elements/lane).
// ----------------------------------------------------------------------------
kernel void clef_full_attn_sdpa_gated_bf16(
    const device bfloat* q_in [[buffer(0)]],     // [n_tokens, n_heads * head_dim]
    const device bfloat* k_in [[buffer(1)]],     // [n_tokens, n_kv_heads * head_dim]
    const device bfloat* v_in [[buffer(2)]],     // [n_tokens, n_kv_heads * head_dim]
    const device bfloat* gate_in [[buffer(3)]],  // [n_tokens, n_heads * head_dim]
    device bfloat* attn_out [[buffer(4)]],       // [n_tokens, n_heads * head_dim]
    constant ClefFullAttnSdpaParams& p [[buffer(5)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint h = tg_pos.x;
    const uint row = tg_pos.y;
    if (h >= p.n_heads || row >= p.n_tokens) return;

    const uint D = p.head_dim;
    const uint chunks = D >> 5; // 1..8 (8 for D=256)
    const uint group_rep = p.n_heads / p.n_kv_heads;
    const uint kvh = h / group_rep;
    const size_t kv_row_stride = size_t(p.n_kv_heads) * D;

    const device bfloat* q_ptr = q_in + (size_t(row) * p.n_heads + h) * D;
    float qv[8];
    float acc[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        qv[j] = (j < chunks) ? float(q_ptr[lane + j * 32u]) : 0.0f;
        acc[j] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint s = sg_id; s <= row; s += 4u) {
        const device bfloat* k_ptr = k_in + size_t(s) * kv_row_stride + size_t(kvh) * D;
        const device bfloat* v_ptr = v_in + size_t(s) * kv_row_stride + size_t(kvh) * D;

        float dot_part = 0.0f;
        for (uint j = 0u; j < chunks; ++j) {
            dot_part = fma(qv[j], float(k_ptr[lane + j * 32u]), dot_part);
        }
        const float score = simd_sum(dot_part) * p.scale;
        const float m_new = metal::max(m_i, score);
        const float alpha = (l_i > 0.0f) ? metal::exp(m_i - m_new) : 0.0f;
        const float beta = metal::exp(score - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        for (uint j = 0u; j < chunks; ++j) {
            acc[j] = fma(beta, float(v_ptr[lane + j * 32u]), acc[j] * alpha);
        }
    }

    threadgroup float sg_m[4];
    threadgroup float sg_l[4];
    threadgroup float sg_acc[4][256];

    if (lane == 0u) {
        sg_m[sg_id] = m_i;
        sg_l[sg_id] = l_i;
    }
    for (uint j = 0u; j < chunks; ++j) {
        sg_acc[sg_id][lane + j * 32u] = acc[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float M = -INFINITY;
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            if (sg_l[g] > 0.0f) M = metal::max(M, sg_m[g]);
        }
        float w[4];
        float L = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            w[g] = (sg_l[g] > 0.0f) ? metal::exp(sg_m[g] - M) : 0.0f;
            L += w[g] * sg_l[g];
        }
        const float inv_L = (L > 0.0f) ? (1.0f / L) : 0.0f;

        const device bfloat* g_ptr = gate_in + (size_t(row) * p.n_heads + h) * D;
        device bfloat* o_ptr = attn_out + (size_t(row) * p.n_heads + h) * D;
        for (uint j = 0u; j < chunks; ++j) {
            const uint d = lane + j * 32u;
            const float sum_v = w[0] * sg_acc[0][d] + w[1] * sg_acc[1][d] + w[2] * sg_acc[2][d] + w[3] * sg_acc[3][d];
            const float attn_val = sum_v * inv_L;
            o_ptr[d] = bfloat(attn_val * clef_sigmoid(float(g_ptr[d])));
        }
    }
}

// ----------------------------------------------------------------------------
// 8. SwiGLU (`bfloat(silu(gate) * up)`) -> BF16 [n_tokens, ffn_dim]
// Grid: (ceil((n_tokens * ffn_dim) / 256), 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void clef_swiglu_bf16(
    const device bfloat* gate_in [[buffer(0)]],
    const device bfloat* up_in [[buffer(1)]],
    device bfloat* act_out [[buffer(2)]],
    constant ClefSwigluParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    const size_t total = size_t(p.n_tokens) * p.ffn_dim;
    if (size_t(gid) >= total) return;
    const float g = float(gate_in[gid]);
    const float u = float(up_in[gid]);
    act_out[gid] = bfloat(clef_silu(g) * u);
}

// ----------------------------------------------------------------------------
// 9. Fused Final `Qwen3_5RMSNorm` (1 + w_rms) + `JointSchemaHead.hidden_norm` (LayerNorm)
// Emits BOTH `seq_hidden_f32 [n_tokens, d_model]` (for exact FP32 span pooling) and
// `seq_hidden_bf16 [n_tokens, d_model]` (for immediate NAX `memory_projection` GEMM).
// Grid: (n_tokens, 1, 1), TG: (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void clef_final_rmsnorm_layernorm(
    const device float* x_in [[buffer(0)]],
    const device bfloat* rms_w [[buffer(1)]],
    const device bfloat* ln_w [[buffer(2)]],
    const device bfloat* ln_b [[buffer(3)]],
    device float* seq_hidden_f32 [[buffer(4)]],
    device bfloat* seq_hidden_bf16 [[buffer(5)]],
    constant ClefFinalNormParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.n_tokens) return;
    const device float* x = x_in + size_t(row) * p.d_model;
    device float* out_f32 = seq_hidden_f32 + size_t(row) * p.d_model;
    device bfloat* out_bf16 = seq_hidden_bf16 + size_t(row) * p.d_model;

    threadgroup float sg_red[8];

    // Step A: Qwen3_5RMSNorm(x) -> round to BF16 (matching `outputs.last_hidden_state` in BF16)
    float sum_sq = 0.0f;
    for (uint d = tid; d < p.d_model; d += 256u) {
        const float v = x[d];
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) sg_red[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_sq = (tid < 8u) ? sg_red[tid] : 0.0f;
    if (sg_id == 0u) {
        tot_sq = simd_sum(tot_sq);
        if (lane == 0u) sg_red[0] = rsqrt(tot_sq / float(p.d_model) + p.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms = sg_red[0];

    // Store intermediate BF16-rounded hidden state in `out_f32` and accumulate mean for LayerNorm
    float sum_val = 0.0f;
    for (uint d = tid; d < p.d_model; d += 256u) {
        const float h = float(bfloat(x[d] * inv_rms * (1.0f + float(rms_w[d]))));
        out_f32[d] = h;
        sum_val += h;
    }
    sum_val = simd_sum(sum_val);
    if (lane == 0u) sg_red[sg_id] = sum_val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_mean = (tid < 8u) ? sg_red[tid] : 0.0f;
    if (sg_id == 0u) {
        tot_mean = simd_sum(tot_mean);
        if (lane == 0u) sg_red[0] = tot_mean / float(p.d_model);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sg_red[0];

    // Step B: LayerNorm variance & affine transform
    float var_sq = 0.0f;
    for (uint d = tid; d < p.d_model; d += 256u) {
        const float diff = out_f32[d] - mean;
        var_sq = fma(diff, diff, var_sq);
    }
    var_sq = simd_sum(var_sq);
    if (lane == 0u) sg_red[sg_id] = var_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot_var = (tid < 8u) ? sg_red[tid] : 0.0f;
    if (sg_id == 0u) {
        tot_var = simd_sum(tot_var);
        if (lane == 0u) sg_red[0] = rsqrt(tot_var / float(p.d_model) + p.ln_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = sg_red[0];

    for (uint d = tid; d < p.d_model; d += 256u) {
        const float y = (out_f32[d] - mean) * inv_std * float(ln_w[d]) + float(ln_b[d]);
        out_f32[d] = y;
        out_bf16[d] = bfloat(y);
    }
}
