#ifndef KILN_ROOFLINE_H
#define KILN_ROOFLINE_H

#include "kiln_abi.h"
#include <metal_stdlib>
#include <metal_tensor>
#include <metal_cooperative_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// 1. Streaming Unified-Memory Copy Bandwidth Probe (uint4 = 16 bytes/load+store)
kernel void kiln_bench_bw_copy(
    const device uint4* src [[buffer(0)]],
    device uint4* dst [[buffer(1)]],
    constant KilnBwProbeParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint gsize [[threads_per_grid]]
) {
    for (uint idx = gid; idx < p.n_vec4; idx += gsize) {
        dst[idx] = src[idx];
    }
}

// 2. Dense BF16 NAX Compute Roofline Probe (32x32x64 SIMD tiles, FP32 accumulate)
kernel void kiln_bench_nax_bf16(
    device bfloat* A [[buffer(0)]],
    device bfloat* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant KilnGemmParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;
    const uint m0 = tg_pos.y * 64u + sg_m * 32u;
    const uint n0 = tg_pos.x * 64u + sg_n * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        A, dextents<int, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        B, dextents<int, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto as0 = tA.slice<64, 32>(0, int(m0));
    auto bs0 = tB.slice<64, 32>(0, int(n0));
    auto cT = op.get_destination_cooperative_tensor<decltype(as0), decltype(bs0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        auto sA = tA.slice<64, 32>(int(k0), int(m0));
        auto sB = tB.slice<64, 32>(int(k0), int(n0));
        op.run(sA, sB, cT);
    }

    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        C, dextents<int, 2>(int(p.N), int(p.M)));
    auto sC = tC.slice<32, 32>(int(n0), int(m0));
    cT.store(sC);
}

// 3. Dense FP16 NAX Compute Roofline Probe (32x32x64 SIMD tiles, FP32 accumulate)
kernel void kiln_bench_nax_f16(
    device half* A [[buffer(0)]],
    device half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant KilnGemmParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;
    const uint m0 = tg_pos.y * 64u + sg_m * 32u;
    const uint n0 = tg_pos.x * 64u + sg_n * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(
        A, dextents<int, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device half, dextents<int, 2>, tensor_inline>(
        B, dextents<int, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto as0 = tA.slice<64, 32>(0, int(m0));
    auto bs0 = tB.slice<64, 32>(0, int(n0));
    auto cT = op.get_destination_cooperative_tensor<decltype(as0), decltype(bs0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0.0f;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        auto sA = tA.slice<64, 32>(int(k0), int(m0));
        auto sB = tB.slice<64, 32>(int(k0), int(n0));
        op.run(sA, sB, cT);
    }

    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(
        C, dextents<int, 2>(int(p.N), int(p.M)));
    auto sC = tC.slice<32, 32>(int(n0), int(m0));
    cT.store(sC);
}

// 4. Dense INT8 NAX Compute Roofline Probe (int8_t x int8_t -> int32_t)
kernel void kiln_bench_nax_i8(
    device int8_t* A [[buffer(0)]],
    device int8_t* B [[buffer(1)]],
    device int* C [[buffer(2)]],
    constant KilnGemmParams& p [[buffer(3)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    const uint sg_m = sg_id >> 1;
    const uint sg_n = sg_id & 1u;
    const uint m0 = tg_pos.y * 64u + sg_m * 32u;
    const uint n0 = tg_pos.x * 64u + sg_n * 32u;
    if (m0 >= p.M || n0 >= p.N) return;

    auto tA = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
        A, dextents<int, 2>(int(p.K), int(p.M)));
    auto tB = tensor<device int8_t, dextents<int, 2>, tensor_inline>(
        B, dextents<int, 2>(int(p.K), int(p.N)));

    constexpr auto desc = matmul2d_descriptor(
        32, 32, 64, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;

    auto as0 = tA.slice<64, 32>(0, int(m0));
    auto bs0 = tB.slice<64, 32>(0, int(n0));
    auto cT = op.get_destination_cooperative_tensor<decltype(as0), decltype(bs0), int>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) cT[i] = 0;

    for (uint k0 = 0; k0 < p.K; k0 += 64u) {
        auto sA = tA.slice<64, 32>(int(k0), int(m0));
        auto sB = tB.slice<64, 32>(int(k0), int(n0));
        op.run(sA, sB, cT);
    }

    auto tC = tensor<device int, dextents<int, 2>, tensor_inline>(
        C, dextents<int, 2>(int(p.N), int(p.M)));
    auto sC = tC.slice<32, 32>(int(n0), int(m0));
    cT.store(sC);
}

#endif
