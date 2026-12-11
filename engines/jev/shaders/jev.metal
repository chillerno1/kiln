#include "kiln_nax_gemm.h"
#include "jev_abi.h"

struct JevQ8Block {
    half scale;
    char2 quants[16];
};
static_assert(sizeof(JevQ8Block) == 34, "GGML Q8_0 block must be 34 bytes");

// GPU load-time Q8_0 -> BF16 dequantizer (1 thread = 1 32-element Q8_0 block).
kernel void jev_q8_to_bf16(
    const device JevQ8Block* src [[buffer(0)]],
    device bfloat2* dst [[buffer(1)]],
    constant uint32_t& blocks [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= blocks) return;
    const float sc = float(src[tid].scale);
    device bfloat2* out = dst + size_t(tid) * 16u;
    #pragma unroll
    for (uint j = 0; j < 16u; ++j) {
        out[j] = bfloat2(float2(src[tid].quants[j]) * sc);
    }
}

// Q8_0 token embedding gather directly into FP32 residual stream X[T, dim].
kernel void jev_embed_q8_f32(
    const device uint32_t* token_ids [[buffer(0)]],
    const device JevQ8Block* table [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant JevEmbedParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.T) return;
    const uint32_t tok = token_ids[row];
    const uint blocks_per_row = p.dim >> 5;
    const device JevQ8Block* row_blocks = table + size_t(tok) * blocks_per_row;
    device float* dst = out + size_t(row) * p.dim;

    for (uint i = tid; i < p.dim; i += 128u) {
        const uint b = i >> 5;
        const uint elem = i & 31u;
        const char2 pair = row_blocks[b].quants[elem >> 1];
        const int q = (elem & 1u) ? int(pair.y) : int(pair.x);
        dst[i] = float(row_blocks[b].scale) * float(q);
    }
}

// Zero-SRAM FP32 RMSNorm -> BF16 normed activations (4 SIMDgroups = 4 rows per threadgroup).
kernel void jev_rmsnorm_bf16(
    const device float* x [[buffer(0)]],
    const device float* weight [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant JevNormParams& p [[buffer(3)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group_x * 4u + simd;
    if (row >= p.rows) return;

    const uint vecs = p.dim >> 2;
    const device float4* xr = reinterpret_cast<const device float4*>(x + size_t(row) * p.dim);
    const device float4* wr = reinterpret_cast<const device float4*>(weight);
    device bfloat4* yr = reinterpret_cast<device bfloat4*>(out + size_t(row) * p.dim);

    float ss = 0.0f;
    for (uint i = lane; i < vecs; i += 32u) {
        const float4 v = xr[i];
        ss += dot(v, v);
    }
    const float mean_sq = simd_sum(ss) / float(p.dim);
    const float inv_rms = precise::rsqrt(mean_sq + p.eps);

    for (uint i = lane; i < vecs; i += 32u) {
        yr[i] = bfloat4(xr[i] * inv_rms * wr[i]);
    }
}

// Gathers K leaf answer rows from X[T, dim] into X_leaf[K, dim] (`last_layer_at_answers`).
kernel void jev_gather_f32(
    const device float* src [[buffer(0)]],
    const device uint32_t* indices [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant JevGatherParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (row >= p.count) return;
    const uint32_t src_row = indices[row];
    const uint vecs = p.dim >> 2;
    const device float4* s4 = reinterpret_cast<const device float4*>(src + size_t(src_row) * p.dim);
    device float4* d4 = reinterpret_cast<device float4*>(dst + size_t(row) * p.dim);
    for (uint i = tid; i < vecs; i += 128u) {
        d4[i] = s4[i];
    }
}

// Classic interleaved Llama RoPE `(2*pair, 2*pair+1)` in FP32 + KV cache append `[past_len .. past_len + T)`.
// TG = (64, 1, 1) (1 thread per rotary frequency pair for head_dim = 128).
kernel void jev_rope_kv_f32(
    const device float* q_in [[buffer(0)]],
    const device float* kv_in [[buffer(1)]],
    const device uint32_t* pos_ids [[buffer(2)]],
    const device uint32_t* logit_index [[buffer(3)]],
    const device float* inv_freq [[buffer(4)]],
    device float* q_out [[buffer(5)]],
    device float* k_cache [[buffer(6)]],
    device float* v_cache [[buffer(7)]],
    constant JevRopeKvParams& p [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]],
    uint pair [[thread_index_in_threadgroup]]
) {
    const uint half_dim = p.head_dim >> 1;
    if (t >= p.T || pair >= half_dim) return;

    const float freq = inv_freq[pair];
    const float angle = float(pos_ids[t]) * freq;
    const float s = precise::sin(angle);
    const float c = precise::cos(angle);

    const uint kv_dim = p.kv_heads * p.head_dim;
    const uint q_dim = p.q_heads * p.head_dim;
    const uint d0 = pair * 2u;
    const uint d1 = d0 + 1u;

    // 1. Rotate K and store K, V into `[past_len + t, kv_heads, head_dim]`.
    const device float* kv_row = kv_in + size_t(t) * p.kv_stride;
    const device float* k_src = kv_row;
    const device float* v_src = kv_row + kv_dim;
    device float* k_dst = k_cache + size_t(p.past_len + t) * kv_dim;
    device float* v_dst = v_cache + size_t(p.past_len + t) * kv_dim;

    for (uint h = 0; h < p.kv_heads; ++h) {
        const uint base = h * p.head_dim;
        const float k0 = k_src[base + d0];
        const float k1 = k_src[base + d1];
        k_dst[base + d0] = k0 * c - k1 * s;
        k_dst[base + d1] = k0 * s + k1 * c;
        v_dst[base + d0] = v_src[base + d0];
        v_dst[base + d1] = v_src[base + d1];
    }

    // 2. Rotate Q (all T rows on layers 0..15, or K leaf rows on layer 16).
    if (p.q_uses_logit_idx == 0u) {
        const device float* q_src = q_in + size_t(t) * p.q_stride;
        device float* q_dst = q_out + size_t(t) * q_dim;
        for (uint h = 0; h < p.q_heads; ++h) {
            const uint base = h * p.head_dim;
            const float q0 = q_src[base + d0];
            const float q1 = q_src[base + d1];
            q_dst[base + d0] = q0 * c - q1 * s;
            q_dst[base + d1] = q0 * s + q1 * c;
        }
    } else if (t < p.q_rows) {
        const uint32_t q_tok = logit_index[t];
        const float q_angle = float(pos_ids[q_tok]) * freq;
        const float qs = precise::sin(q_angle);
        const float qc = precise::cos(q_angle);
        const device float* q_src = q_in + size_t(t) * p.q_stride;
        device float* q_dst = q_out + size_t(t) * q_dim;
        for (uint h = 0; h < p.q_heads; ++h) {
            const uint base = h * p.head_dim;
            const float q0 = q_src[base + d0];
            const float q1 = q_src[base + d1];
            q_dst[base + d0] = q0 * qc - q1 * qs;
            q_dst[base + d1] = q0 * qs + q1 * qc;
        }
    }
}

// Zero-SRAM, zero-barrier online FlashAttention in FP32 with explicit `PromptTree` visibility mask.
// Grid: ((q_heads + 3) / 4, q_rows, 1), TG: (128, 1, 1) (1 SIMDgroup = 32 lanes x float4 = 128 dims).
kernel void jev_sdpa_tree_bf16(
    const device float* Q [[buffer(0)]],
    const device float* K [[buffer(1)]],
    const device float* V [[buffer(2)]],
    const device uint8_t* mask [[buffer(3)]],
    const device uint32_t* logit_index [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant JevSdpaParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint qh = group.x * 4u + simd;
    const uint r = group.y;
    if (qh >= p.q_heads || r >= p.q_rows) return;

    const uint group_ratio = p.q_heads / p.kv_heads;
    const uint kvh = qh / group_ratio;

    const float4 q4 = reinterpret_cast<const device float4*>(
        Q + (size_t(r) * p.q_heads + qh) * 128u
    )[lane] * p.scale;

    const uint32_t mask_row = (p.use_logit_idx_for_mask != 0u) ? logit_index[r] : r;
    const device uint8_t* mrow = mask + size_t(mask_row) * p.total_kv;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float4 acc = float4(0.0f);

    for (uint w = 0; w < p.total_kv; ++w) {
        if (mrow[w] == 0u) continue;
        const size_t kv_base = (size_t(w) * p.kv_heads + kvh) * 128u;
        const float4 k4 = reinterpret_cast<const device float4*>(K + kv_base)[lane];
        const float score = simd_sum(dot(q4, k4));
        const float new_max = max(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : precise::exp(m_max - new_max);
        const float beta = precise::exp(score - new_max);
        const float4 v4 = reinterpret_cast<const device float4*>(V + kv_base)[lane];
        acc = acc * alpha + v4 * beta;
        l_sum = l_sum * alpha + beta;
        m_max = new_max;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    reinterpret_cast<device bfloat4*>(
        out + (size_t(r) * p.q_heads + qh) * 128u
    )[lane] = bfloat4(acc * inv_l);
}

// Fused SwiGLU (`silu(gate) * up`) from fused FP32 `[rows, 2 * ffn_dim]` -> BF16 `[rows, ffn_dim]`.
kernel void jev_swiglu_bf16(
    const device float* gate_up [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant JevSwigluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col4 = gid.x;
    const uint row = gid.y;
    const uint vecs = p.ffn_dim >> 2;
    if (row >= p.rows || col4 >= vecs) return;

    const device float* row_ptr = gate_up + size_t(row) * (2u * p.ffn_dim);
    const float4 g = reinterpret_cast<const device float4*>(row_ptr)[col4];
    const float4 u = reinterpret_cast<const device float4*>(row_ptr + p.ffn_dim)[col4];
    const float4 silu = g / (1.0f + precise::exp(-g));
    reinterpret_cast<device bfloat4*>(out + size_t(row) * p.ffn_dim)[col4] = bfloat4(silu * u);
}

// Fused FP32 final RMSNorm (`output_norm`) + 2-row binary answer head (`"0"` = row 0, `"1"` = row 1).
// Grid: ((K + 3) / 4, 1, 1), TG: (128, 1, 1) (1 SIMDgroup per leaf row).
kernel void jev_answer_head_f32(
    const device float* h_leaf [[buffer(0)]],
    const device float* norm_w [[buffer(1)]],
    const device float* answer_rows [[buffer(2)]],
    device float* logits_out [[buffer(3)]],
    constant JevNormParams& p [[buffer(4)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group_x * 4u + simd;
    if (row >= p.rows) return;

    const uint vecs = p.dim >> 2;
    const device float4* xr = reinterpret_cast<const device float4*>(h_leaf + size_t(row) * p.dim);
    const device float4* nw = reinterpret_cast<const device float4*>(norm_w);
    const device float4* a0 = reinterpret_cast<const device float4*>(answer_rows);
    const device float4* a1 = reinterpret_cast<const device float4*>(answer_rows + p.dim);

    float ss = 0.0f;
    for (uint i = lane; i < vecs; i += 32u) {
        const float4 v = xr[i];
        ss += dot(v, v);
    }
    const float inv_rms = precise::rsqrt(simd_sum(ss) / float(p.dim) + p.eps);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint i = lane; i < vecs; i += 32u) {
        const float4 normed = xr[i] * inv_rms * nw[i];
        acc0 += dot(normed, a0[i]);
        acc1 += dot(normed, a1[i]);
    }
    const float l0 = simd_sum(acc0);
    const float l1 = simd_sum(acc1);
    if (lane == 0u) {
        logits_out[size_t(row) * 2u + 0u] = l0;
        logits_out[size_t(row) * 2u + 1u] = l1;
    }
}
