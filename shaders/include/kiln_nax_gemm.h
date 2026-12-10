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

// ============================================================================
// Metal 4.0 INT8 x INT8 -> INT32 NAX GEMM & Fast Symmetric Activation Quantizers
// ============================================================================

// Per-row symmetric INT8 quantizer: X[rows, K] (bfloat) -> Xq[rows, K] (int8_t) + Xscale[rows] (float).
// Grid: ((rows + 3) / 4, 1, 1), TG: (128, 1, 1) (1 SIMDgroup per row, 0 SRAM, 0 barriers).
kernel void kiln_quantize_i8_row_bf16(
    const device bfloat* X [[buffer(0)]],
    device int8_t* Xq [[buffer(1)]],
    device float* Xscale [[buffer(2)]],
    constant KilnI8QuantParams& p [[buffer(3)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group_x * 4u + simd;
    if (row >= p.rows) return;

    const device bfloat* xr = X + size_t(row) * p.K;
    device int8_t* qr = Xq + size_t(row) * p.K;
    const uint vec4s = p.K / 4u;

    float local_max = 0.0f;
    for (uint i = lane; i < vec4s; i += 32u) {
        const float4 v = float4(reinterpret_cast<const device bfloat4*>(xr)[i]);
        const float4 av = fabs(v);
        local_max = max(local_max, max(max(av.x, av.y), max(av.z, av.w)));
    }
    for (uint k = vec4s * 4u + lane; k < p.K; k += 32u) {
        local_max = max(local_max, fabs(float(xr[k])));
    }
    const float amax = simd_max(local_max);
    const float sc = max(amax * (1.0f / 127.0f), 1e-20f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) Xscale[row] = sc;

    for (uint i = lane; i < vec4s; i += 32u) {
        const float4 v = float4(reinterpret_cast<const device bfloat4*>(xr)[i]);
        const int4 q = int4(clamp(rint(v * inv), -127.0f, 127.0f));
        reinterpret_cast<device char4*>(qr)[i] = char4(q);
    }
    for (uint k = vec4s * 4u + lane; k < p.K; k += 32u) {
        qr[k] = int8_t(int(clamp(rint(float(xr[k]) * inv), -127.0f, 127.0f)));
    }
}

// Single-pass group-64 symmetric INT8 activation quantizer + exact quantized xsum sidecar:
// X[rows, K] (bfloat, K % 64 == 0) -> Xq[rows, K] (int8_t) + Xstat[rows, K/64] (float2(scale, xsum)).
// Grid: (K / 64, (rows + 3) / 4, 1), TG: (128, 1, 1) (4 SGs = 4 rows x 1 group, 0 SRAM, 0 barriers).
kernel void kiln_quantize_i8_gs64_bf16(
    const device bfloat* X [[buffer(0)]],
    device int8_t* Xq [[buffer(1)]],
    device float2* Xstat [[buffer(2)]],
    constant KilnI8QuantParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint n_groups = p.K >> 6;
    const uint g = group.x;
    const uint row = group.y * 4u + simd;
    if (g >= n_groups || row >= p.rows) return;

    const size_t base = size_t(row) * p.K + (size_t(g) << 6) + (lane << 1);
    const bfloat2 bf2 = *reinterpret_cast<const device bfloat2*>(X + base);
    const float v0 = float(bf2.x);
    const float v1 = float(bf2.y);

    const float amax = simd_max(max(fabs(v0), fabs(v1)));
    const float sc = max(amax * (1.0f / 127.0f), 1e-20f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    const int q0 = int(clamp(rint(v0 * inv), -127.0f, 127.0f));
    const int q1 = int(clamp(rint(v1 * inv), -127.0f, 127.0f));
    const int qsum = simd_sum(q0 + q1);

    *reinterpret_cast<device char2*>(Xq + base) = char2(int8_t(q0), int8_t(q1));
    if (lane == 0u) {
        Xstat[size_t(row) * n_groups + g] = float2(sc, sc * float(qsum));
    }
}

// Per-row/per-column scaled INT8 x INT8 -> INT32 Metal 4.0 NAX GEMM:
// C[m, n] = float(sum_k A[m, k] * B[n, k]) * (a_scale[m] * b_scale[n]) (+ bias + residual).
template <typename Out, uint Rows = 32, uint Step = 64, uint Cols = 32>
inline void kiln_gemm_i8_mpp(
    device int8_t* A,
    device int8_t* B,
    const device float* a_scale,
    const device float* b_scale,
    device Out* C,
    const device void* bias,
    KilnGemmParams p,
    uint2 group,
    uint simd
) {
    const uint m = group.y * (2u * Rows) + (simd >> 1) * Rows;
    const uint n = group.x * (2u * Cols) + (simd & 1u) * Cols;
    if (m >= p.M || n >= p.N) return;

    auto a = tensor<device int8_t, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(p.K, p.M));
    auto b = tensor<device int8_t, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(
        Rows, Cols, Step, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    using Left = decltype(a.template slice<Step, Rows>(0, 0));
    using Right = decltype(b.template slice<Step, Cols>(0, 0));
    auto result = op.template get_destination_cooperative_tensor<Left, Right, int>();
    #pragma unroll
    for (uint16_t i = 0; i < result.get_capacity(); ++i) result[i] = 0;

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
        const uint col = n + uint(index[0]);
        const uint row = m + uint(index[1]);
        if (col < p.N && row < p.M) {
            const size_t offset = size_t(row) * p.N + col;
            float value = float(result[i]) * (a_scale[row] * b_scale[col]);
            if (p.flags & KILN_GEMM_BIAS) {
                if (p.flags & KILN_GEMM_BIAS_F32)
                    value += static_cast<const device float*>(bias)[col];
                else if constexpr (is_same_v<Out, float>)
                    value += static_cast<const device float*>(bias)[col];
                else
                    value += float(static_cast<const device Out*>(bias)[col]);
            }
            if (p.flags & KILN_GEMM_RESIDUAL) value += float(C[offset]);
            C[offset] = Out(value);
        }
    }
}

kernel void kiln_gemm_i8_bf16_nax(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    const device float* a_scale [[buffer(2)]],
    const device float* b_scale [[buffer(3)]],
    device bfloat* C [[buffer(4)]],
    const device void* bias [[buffer(5)]],
    constant KilnGemmParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    kiln_gemm_i8_mpp<bfloat, 32, 64, 32>(A, B, a_scale, b_scale, C, bias, p, group, simd);
}

kernel void kiln_gemm_i8_f32_nax(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    const device float* a_scale [[buffer(2)]],
    const device float* b_scale [[buffer(3)]],
    device float* C [[buffer(4)]],
    const device void* bias [[buffer(5)]],
    constant KilnGemmParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    kiln_gemm_i8_mpp<float, 32, 64, 32>(A, B, a_scale, b_scale, C, bias, p, group, simd);
}

#endif
