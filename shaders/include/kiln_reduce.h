#ifndef KILN_REDUCE_H
#define KILN_REDUCE_H

#include "kiln_abi.h"
#include <metal_stdlib>

using namespace metal;

// Order-preserving bijection from IEEE-754 float to uint32_t (NaNs excluded upstream).
inline uint kiln_float_to_ord(float x) {
    uint bits = as_type<uint>(x);
    return (bits & 0x80000000u) ? (~bits) : (bits ^ 0x80000000u);
}

// Packs (logit, token_id) into a 64-bit unsigned integer whose natural `max()`
// strictly maximizes logit and breaks exact ties toward the LOWEST token_id.
// Implements: kb/upstream/techniques/sampling/deterministic-multiblock-argmax-lowest-index.md
inline ulong kiln_pack_argmax(float val, uint idx) {
    return (ulong(kiln_float_to_ord(val)) << 32) | ulong(~idx);
}

inline uint kiln_unpack_argmax_idx(ulong packed) {
    return ~uint(packed & 0xfffffffful);
}

// Metal `simd_shuffle_xor` supports 32-bit vector `uint2` directly (not scalar 64-bit `ulong`).
inline ulong kiln_simd_max_ulong(ulong v, uint active_lanes = 32u) {
    for (ushort offset = ushort(active_lanes >> 1); offset > 0; offset >>= 1) {
        const ulong peer = as_type<ulong>(simd_shuffle_xor(as_type<uint2>(v), offset));
        v = max(v, peer);
    }
    return v;
}

// 1. Fused BF16 RMSNorm supporting standard w[i] and zero-centered (1.0f + w[i]) conventions.
// One threadgroup (256 threads = 8 SIMDgroups) per row.
kernel void kiln_rmsnorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant KilnRmsNormParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float sg_sums[8];

    const device bfloat* x_row = x + size_t(row) * p.dim;
    device bfloat* y_row = y + size_t(row) * p.dim;

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.dim; i += 256u) {
        const float v = float(x_row[i]);
        sum_sq = fma(v, v, sum_sq);
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0) sg_sums[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float total = (lane < 8u) ? sg_sums[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) sg_sums[0] = metal::rsqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_sums[0];
    const bool unit_offset = (p.flags & KILN_RMSNORM_UNIT_OFFSET) != 0u;
    for (uint i = tid; i < p.dim; i += 256u) {
        const float scale = unit_offset ? (1.0f + float(w[i])) : float(w[i]);
        y_row[i] = bfloat(float(x_row[i]) * inv_rms * scale);
    }
}

// 2. Deterministic Two-Level Parallel Softcap Argmax (Stage 1: vocab chunk -> packed ulong).
// Grid: (num_chunks, rows, 1), Threadgroup: (256, 1, 1).
kernel void kiln_argmax_stage1_bf16(
    const device bfloat* logits [[buffer(0)]],
    device ulong* partial_best [[buffer(1)]],
    constant KilnArgmaxParams& p [[buffer(2)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint chunk_id = tg_pos.x;
    const uint row = tg_pos.y;
    if (row >= p.rows || chunk_id >= p.num_chunks) return;

    const uint chunk_span = (p.vocab_size + p.num_chunks - 1u) / p.num_chunks;
    const uint start = chunk_id * chunk_span;
    const uint end = min(start + chunk_span, p.vocab_size);
    const device bfloat* row_ptr = logits + size_t(row) * p.vocab_size;

    ulong best = 0ul;
    for (uint idx = start + tid; idx < end; idx += 256u) {
        float val = float(row_ptr[idx]);
        if (p.softcap > 0.0f) {
            val = p.softcap * precise::tanh(val / p.softcap);
        }
        if (!isnan(val)) {
            best = max(best, kiln_pack_argmax(val, idx));
        }
    }

    // 32-lane SIMD reduction via uint2 shuffle
    best = kiln_simd_max_ulong(best, 32u);

    threadgroup ulong sg_best[8];
    if (lane == 0) sg_best[sg_id] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        ulong b = (lane < 8u) ? sg_best[lane] : 0ul;
        b = kiln_simd_max_ulong(b, 8u);
        if (lane == 0) {
            partial_best[size_t(row) * p.num_chunks + chunk_id] = b;
        }
    }
}

// Stage 2: Reduces num_chunks (<= 256) packed ulongs into deterministic lowest-index winning token_id.
// Grid: (rows, 1, 1), Threadgroup: (256, 1, 1).
kernel void kiln_argmax_stage2(
    const device ulong* partial_best [[buffer(0)]],
    device uint* out_tokens [[buffer(1)]],
    constant KilnArgmaxParams& p [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const device ulong* row_partials = partial_best + size_t(row) * p.num_chunks;

    ulong best = 0ul;
    for (uint c = tid; c < p.num_chunks; c += 256u) {
        best = max(best, row_partials[c]);
    }
    best = kiln_simd_max_ulong(best, 32u);

    threadgroup ulong sg_best[8];
    if (lane == 0) sg_best[sg_id] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        ulong b = (lane < 8u) ? sg_best[lane] : 0ul;
        b = kiln_simd_max_ulong(b, 8u);
        if (lane == 0) {
            out_tokens[row] = kiln_unpack_argmax_idx(b);
        }
    }
}

#endif
