#ifndef KILN_NAX_GEMM_H
#define KILN_NAX_GEMM_H

#include "kiln_abi.h"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Templated Metal 4.0 NAX GEMM: C[M, N] = A[M, K] * B[N, K]^T (+ bias + residual).
// Uses static compile-time slices on interior tiles and dynamic bounds-constrained
// slices on ragged edges so arbitrary sequence lengths run without padding buffers.
template <typename T, typename Out, bool Residual = false, uint Rows = 32, uint Step = 64, uint Cols = 32>
inline void kiln_gemm_mpp(
    device T* A,
    device T* B,
    device Out* C,
    const device void* bias,
    KilnGemmParams p,
    uint2 group,
    uint simd
) {
    const uint m = group.y * (2 * Rows) + (simd >> 1) * Rows;
    const uint n = group.x * (2 * Cols) + (simd & 1) * Cols;
    if (m >= p.M || n >= p.N) return;

    auto a = tensor<device T, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto b = tensor<device T, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(
        Rows, Cols, Step, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Left = decltype(a.template slice<Step, Rows>(0, 0));
    using Right = decltype(b.template slice<Step, Cols>(0, 0));
    auto result = op.template get_destination_cooperative_tensor<Left, Right, float>();
    #pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) result[i] = 0.0f;

    const uint bulk = (p.K / Step) * Step;
    if (p.M - m >= Rows && p.N - n >= Cols) {
        for (uint k = 0; k < bulk; k += Step) {
            auto sa = a.template slice<Step, Rows>(k, m);
            auto sb = b.template slice<Step, Cols>(k, n);
            op.run(sa, sb, result);
        }
        if (bulk < p.K) {
            auto sa = a.slice(bulk, m);
            auto sb = b.slice(bulk, n);
            op.run(sa, sb, result);
        }
    } else {
        for (uint k = 0; k < p.K; k += Step) {
            auto sa = a.slice(k, m);
            auto sb = b.slice(k, n);
            op.run(sa, sb, result);
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) {
        auto index = result.get_multidimensional_index(i);
        const uint col = n + index[0];
        const uint row = m + index[1];
        if (col < p.N && row < p.M) {
            const size_t offset = size_t(row) * p.N + col;
            float value = result[i];
            if (p.flags & KILN_GEMM_BIAS) {
                if ((p.flags & KILN_GEMM_BIAS_F32) || is_same_v<T, float>)
                    value += static_cast<const device float*>(bias)[col];
                else if constexpr (is_same_v<T, bfloat>)
                    value += float(static_cast<const device bfloat*>(bias)[col]);
                else
                    value += float(static_cast<const device half*>(bias)[col]);
            }
            if (Residual || (p.flags & KILN_GEMM_RESIDUAL)) value += float(C[offset]);
            C[offset] = Out(value);
        }
    }
}

#define KILN_MPP_KERNEL(name, input, output, residual, rows, step, cols) \
kernel void name( \
    device input* A [[buffer(0)]], \
    device input* B [[buffer(1)]], \
    device output* C [[buffer(2)]], \
    const device void* bias [[buffer(3)]], \
    constant KilnGemmParams& p [[buffer(4)]], \
    uint2 group [[threadgroup_position_in_grid]], \
    uint simd [[simdgroup_index_in_threadgroup]] \
) { kiln_gemm_mpp<input, output, residual, rows, step, cols>(A, B, C, bias, p, group, simd); }

KILN_MPP_KERNEL(kiln_gemm_f16_nax, half, half, false, 32, 64, 32)
KILN_MPP_KERNEL(kiln_gemm_f16_nax_short, half, half, false, 16, 128, 32)
KILN_MPP_KERNEL(kiln_gemm_f16_nax_residual, half, half, true, 32, 64, 32)
KILN_MPP_KERNEL(kiln_gemm_f16_f32_nax, half, float, false, 32, 64, 32)
KILN_MPP_KERNEL(kiln_gemm_f32_nax, float, float, false, 32, 64, 32)
KILN_MPP_KERNEL(kiln_gemm_bf16_nax, bfloat, bfloat, false, 32, 64, 32)
KILN_MPP_KERNEL(kiln_gemm_bf16_f32_nax, bfloat, float, false, 32, 64, 32)
KILN_MPP_KERNEL(kiln_gemm_bf16_f32_nax_wide, bfloat, float, false, 32, 128, 64)

#undef KILN_MPP_KERNEL

// Skinny decode GEMV (M = 1..4, K % 8 == 0): one 32-lane SIMDgroup per output column,
// reusing each aligned bfloat4 weight load across all M input rows (CFG / small batch).
template <typename Out, uint Rows>
inline void kiln_gemm_bf16_skinny(
    const device bfloat* A,
    const device bfloat* B,
    device Out* C,
    const device void* bias,
    constant KilnGemmParams& p,
    uint col,
    uint lane
) {
    const uint vecs = p.K / 4u;
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(B + size_t(col) * p.K);
    float acc[Rows] = {};

    for (uint k = lane; k < vecs; k += 32u) {
        const float4 weight = float4(w4[k]);
        #pragma unroll
        for (uint r = 0; r < Rows; ++r) {
            const device bfloat4* a4 = reinterpret_cast<const device bfloat4*>(A + size_t(r) * p.K);
            acc[r] += dot(float4(a4[k]), weight);
        }
    }

    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        float sum = simd_sum(acc[r]);
        if (lane == 0) {
            const size_t idx = size_t(r) * p.N + col;
            if (p.flags & KILN_GEMM_BIAS) {
                if (p.flags & KILN_GEMM_BIAS_F32)
                    sum += static_cast<const device float*>(bias)[col];
                else
                    sum += float(static_cast<const device bfloat*>(bias)[col]);
            }
            if (p.flags & KILN_GEMM_RESIDUAL) sum += float(C[idx]);
            C[idx] = Out(sum);
        }
    }
}

template <typename Out>
inline void kiln_gemm_bf16_decode_dispatch(
    const device bfloat* A,
    const device bfloat* B,
    device Out* C,
    const device void* bias,
    constant KilnGemmParams& p,
    uint group_x,
    uint simd,
    uint lane
) {
    const uint col = group_x * KILN_GEMM_DECODE_COLS + simd;
    if (col >= p.N) return;
    switch (p.M) {
        case 1: kiln_gemm_bf16_skinny<Out, 1>(A, B, C, bias, p, col, lane); break;
        case 2: kiln_gemm_bf16_skinny<Out, 2>(A, B, C, bias, p, col, lane); break;
        case 3: kiln_gemm_bf16_skinny<Out, 3>(A, B, C, bias, p, col, lane); break;
        case 4: kiln_gemm_bf16_skinny<Out, 4>(A, B, C, bias, p, col, lane); break;
        default: break;
    }
}

kernel void kiln_gemm_bf16_decode(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device bfloat* C [[buffer(2)]],
    const device void* bias [[buffer(3)]],
    constant KilnGemmParams& p [[buffer(4)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    kiln_gemm_bf16_decode_dispatch<bfloat>(A, B, C, bias, p, group_x, simd, lane);
}

kernel void kiln_gemm_bf16_f32_decode(
    const device bfloat* A [[buffer(0)]],
    const device bfloat* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    const device void* bias [[buffer(3)]],
    constant KilnGemmParams& p [[buffer(4)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    kiln_gemm_bf16_decode_dispatch<float>(A, B, C, bias, p, group_x, simd, lane);
}

#endif
