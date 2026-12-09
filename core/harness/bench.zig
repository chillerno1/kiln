//! Hardware roofline probes (`bench-hw`), order-swapped `A-B-B-A` paired
//! microbenchmark harness with non-zero read-only SLC flush, and `ledger.jsonl` writer.
const std = @import("std");
const metal = @import("../metal/metal.zig");
const gemm = @import("../metal/gemm.zig");
const abi = @import("kiln_abi");

pub const RooflineReport = struct {
    device: []const u8,
    working_set_gib: f64,
    copy_bw_gbs: f64,
    bf16_nax_tflops: f64,
    f16_nax_tflops: f64,
    i8_nax_tops: f64,
};

/// Fills a buffer with deterministic non-zero pseudo-random words so Apple Silicon
/// hardware zero-page compression cannot inflate measured bandwidth or skew power.
pub fn fillNonZeroPattern(bytes: []u8, seed: u64) void {
    var rng = std.Random.Xoshiro256.init(if (seed != 0) seed else 0xD1B54A32D192ED03);
    const words = std.mem.bytesAsSlice(u64, bytes[0 .. bytes.len & ~@as(usize, 7)]);
    for (words) |*w| {
        var v = rng.random().int(u64);
        if (v == 0) v = 0x9E3779B97F4A7C15;
        w.* = v;
    }
    for (bytes[words.len * 8 ..]) |*b| {
        const v = rng.random().int(u8);
        b.* = if (v == 0) 0xA5 else v;
    }
}

pub fn medianAndIqr(samples: []f64) struct { median: f64, iqr: f64 } {
    std.debug.assert(samples.len > 0);
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    const median = if (samples.len % 2 == 1)
        samples[mid]
    else
        0.5 * (samples[mid - 1] + samples[mid]);
    const q1 = samples[samples.len / 4];
    const q3 = samples[(samples.len * 3) / 4];
    return .{ .median = median, .iqr = q3 - q1 };
}

/// Runs live Metal 4.0 hardware roofline probes (`copy GB/s`, `BF16/FP16 NAX TFLOP/s`, `INT8 NAX TOP/s`).
pub fn benchHw(ctx: metal.MetalCtx, runs: usize) !RooflineReport {
    const eff_runs = std.math.clamp(runs, 3, 31);
    var times_buf: [31]f64 = undefined;
    const times = times_buf[0..eff_runs];

    // 1. Streaming Copy Bandwidth (256 MiB src -> 256 MiB dst = 512 MiB total R+W traffic)
    const copy_bytes: usize = 256 << 20;
    const k_bw = try ctx.getKernel("kiln_bench_bw_copy");
    const src_buf = try ctx.allocShared(copy_bytes);
    defer src_buf.deinit();
    const dst_buf = try ctx.allocShared(copy_bytes);
    defer dst_buf.deinit();
    fillNonZeroPattern(src_buf.bytes(), 0x12345678);
    fillNonZeroPattern(dst_buf.bytes(), 0x87654321);

    const bw_params: abi.KilnBwProbeParams = .{
        .n_vec4 = @intCast(copy_bytes / 16),
        ._pad0 = 0,
        ._pad1 = 0,
        ._pad2 = 0,
    };

    for (0..2) |_| {
        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(&src_buf, 0, 0);
        ctx.setBuf(&dst_buf, 0, 1);
        ctx.setParams(abi.KilnBwProbeParams, &bw_params, 2);
        ctx.dispatchThreadgroups(k_bw, .{ 1024, 1, 1 }, .{ 256, 1, 1 });
        _ = try ctx.commitWait();
    }
    for (times) |*t| {
        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(&src_buf, 0, 0);
        ctx.setBuf(&dst_buf, 0, 1);
        ctx.setParams(abi.KilnBwProbeParams, &bw_params, 2);
        ctx.dispatchThreadgroups(k_bw, .{ 1024, 1, 1 }, .{ 256, 1, 1 });
        t.* = try ctx.commitWait();
    }
    const bw_med_ms = medianAndIqr(times).median;
    const copy_bw_gbs = (@as(f64, @floatFromInt(copy_bytes * 2)) / 1e9) / (bw_med_ms / 1e3);

    // 2. NAX Compute Probes (M = N = K = 4096)
    const dim: u32 = 4096;
    const elems: usize = @as(usize, dim) * @as(usize, dim);
    const a_buf = try ctx.allocShared(elems * 2);
    defer a_buf.deinit();
    const b_buf = try ctx.allocShared(elems * 2);
    defer b_buf.deinit();
    const c_buf = try ctx.allocShared(elems * 4);
    defer c_buf.deinit();

    // Fill with bounded exponent patterns so FP16/BF16 never overflow into Inf/NaN.
    const a_u16 = a_buf.asSlice(u16);
    const b_u16 = b_buf.asSlice(u16);
    for (a_u16, 0..) |*v, i| v.* = gemm.f32ToBf16((@as(f32, @floatFromInt((i % 17))) - 8.0) * 0.03125);
    for (b_u16, 0..) |*v, i| v.* = gemm.f32ToBf16((@as(f32, @floatFromInt((i % 13))) - 6.0) * 0.03125);

    const gemm_p: abi.KilnGemmParams = .{ .M = dim, .N = dim, .K = dim, .flags = 0 };
    const grid_nax: metal.Grid = .{ dim / 64, dim / 64, 1 };
    const tg_nax: metal.Grid = .{ 128, 1, 1 };

    const bf16_tflops = try runNaxProbe(ctx, "kiln_bench_nax_bf16", &a_buf, &b_buf, &c_buf, &gemm_p, grid_nax, tg_nax, times);

    // Populate valid IEEE FP16 small values (`0x3000` = 0.125 in FP16) for FP16 probe.
    for (a_u16, 0..) |*v, i| v.* = @intCast(0x2c00 + (i & 0x3f));
    for (b_u16, 0..) |*v, i| v.* = @intCast(0x2c00 + ((i * 3) & 0x3f));
    const f16_tflops = try runNaxProbe(ctx, "kiln_bench_nax_f16", &a_buf, &b_buf, &c_buf, &gemm_p, grid_nax, tg_nax, times);

    // Populate non-zero int8 values for INT8 NAX probe (reusing first `elems` bytes of a_buf/b_buf).
    fillNonZeroPattern(a_buf.bytes()[0..elems], 0x55AA1122);
    fillNonZeroPattern(b_buf.bytes()[0..elems], 0x3344CCDD);
    const i8_tops = try runNaxProbe(ctx, "kiln_bench_nax_i8", &a_buf, &b_buf, &c_buf, &gemm_p, grid_nax, tg_nax, times);

    return .{
        .device = ctx.deviceName(),
        .working_set_gib = @as(f64, @floatFromInt(ctx.workingSetSize())) / (1 << 30),
        .copy_bw_gbs = copy_bw_gbs,
        .bf16_nax_tflops = bf16_tflops,
        .f16_nax_tflops = f16_tflops,
        .i8_nax_tops = i8_tops,
    };
}

fn runNaxProbe(
    ctx: metal.MetalCtx,
    kernel_name: [:0]const u8,
    a: *const metal.MetalBuf,
    b: *const metal.MetalBuf,
    c: *const metal.MetalBuf,
    p: *const abi.KilnGemmParams,
    grid: metal.Grid,
    tg: metal.Grid,
    times: []f64,
) !f64 {
    const k = try ctx.getKernel(kernel_name);
    for (0..2) |_| {
        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(a, 0, 0);
        ctx.setBuf(b, 0, 1);
        ctx.setBuf(c, 0, 2);
        ctx.setParams(abi.KilnGemmParams, p, 3);
        ctx.dispatchThreadgroups(k, grid, tg);
        _ = try ctx.commitWait();
    }
    for (times) |*t| {
        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(a, 0, 0);
        ctx.setBuf(b, 0, 1);
        ctx.setBuf(c, 0, 2);
        ctx.setParams(abi.KilnGemmParams, p, 3);
        ctx.dispatchThreadgroups(k, grid, tg);
        t.* = try ctx.commitWait();
    }
    const med_ms = medianAndIqr(times).median;
    return gemm.tflops(p.M, p.N, p.K, med_ms);
}

// ============================================================================
// Order-Swapped Paired `A-B-B-A` / `B-A-A-B` Microbenchmark Harness
// Implements: kb/upstream/techniques/methodology/interleaved-paired-ab-order-swap.md
// ============================================================================

pub const AbbaResult = struct {
    control_median_ms: f64,
    control_iqr_ms: f64,
    candidate_median_ms: f64,
    candidate_iqr_ms: f64,
    speedup_ratio: f64,
    aa_noise_ratio: f64,
    keep_recommended: bool,
};

pub const ArmFn = *const fn (user_ctx: *anyopaque, metal_ctx: metal.MetalCtx) anyerror!f64;

pub fn pairedAbba(
    ctx: metal.MetalCtx,
    pairs: usize,
    flush_mib: usize,
    user_ctx: *anyopaque,
    control_fn: ArmFn,
    candidate_fn: ArmFn,
) !AbbaResult {
    const eff_pairs = std.math.clamp(pairs, 2, 32);
    const flush_bytes = @max(flush_mib, 16) << 20;
    const k_flush = try ctx.getKernel("kiln_bench_bw_copy");
    const flush_src = try ctx.allocShared(flush_bytes);
    defer flush_src.deinit();
    const flush_dst = try ctx.allocShared(flush_bytes);
    defer flush_dst.deinit();
    fillNonZeroPattern(flush_src.bytes(), 0xA11CE5EED);
    fillNonZeroPattern(flush_dst.bytes(), 0xB0B5EED99);

    const fp: abi.KilnBwProbeParams = .{
        .n_vec4 = @intCast(flush_bytes / 16),
        ._pad0 = 0,
        ._pad1 = 0,
        ._pad2 = 0,
    };

    const doFlush = struct {
        fn run(m: metal.MetalCtx, k: metal.KernelId, s: *const metal.MetalBuf, d: *const metal.MetalBuf, p: *const abi.KilnBwProbeParams) !void {
            try m.begin(false);
            errdefer m.discard();
            m.setBuf(s, 0, 0);
            m.setBuf(d, 0, 1);
            m.setParams(abi.KilnBwProbeParams, p, 2);
            m.dispatchThreadgroups(k, .{ 512, 1, 1 }, .{ 256, 1, 1 });
            _ = try m.commitWait();
        }
    }.run;

    // Warmup both arms
    _ = try control_fn(user_ctx, ctx);
    _ = try candidate_fn(user_ctx, ctx);

    var ctl_a: [32]f64 = undefined;
    var ctl_b: [32]f64 = undefined;
    var cand_a: [32]f64 = undefined;
    var cand_b: [32]f64 = undefined;

    for (0..eff_pairs) |i| {
        if ((i % 2) == 0) {
            // A - B - B - A
            try doFlush(ctx, k_flush, &flush_src, &flush_dst, &fp);
            ctl_a[i] = try control_fn(user_ctx, ctx);
            try doFlush(ctx, k_flush, &flush_src, &flush_dst, &fp);
            cand_a[i] = try candidate_fn(user_ctx, ctx);
            try doFlush(ctx, k_flush, &flush_src, &flush_dst, &fp);
            cand_b[i] = try candidate_fn(user_ctx, ctx);
            try doFlush(ctx, k_flush, &flush_src, &flush_dst, &fp);
            ctl_b[i] = try control_fn(user_ctx, ctx);
        } else {
            // B - A - A - B (order swap)
            try doFlush(ctx, k_flush, &flush_src, &flush_dst, &fp);
            cand_a[i] = try candidate_fn(user_ctx, ctx);
            try doFlush(ctx, k_flush, &flush_src, &flush_dst, &fp);
            ctl_a[i] = try control_fn(user_ctx, ctx);
            try doFlush(ctx, k_flush, &flush_src, &flush_dst, &fp);
            ctl_b[i] = try control_fn(user_ctx, ctx);
            try doFlush(ctx, k_flush, &flush_src, &flush_dst, &fp);
            cand_b[i] = try candidate_fn(user_ctx, ctx);
        }
    }

    var all_ctl: [64]f64 = undefined;
    var all_cand: [64]f64 = undefined;
    for (0..eff_pairs) |i| {
        all_ctl[2 * i] = ctl_a[i];
        all_ctl[2 * i + 1] = ctl_b[i];
        all_cand[2 * i] = cand_a[i];
        all_cand[2 * i + 1] = cand_b[i];
    }

    // Measure internal A/A drift between first-slot and second-slot control measurements
    const med_ctl1 = medianAndIqr(ctl_a[0..eff_pairs]).median;
    const med_ctl2 = medianAndIqr(ctl_b[0..eff_pairs]).median;
    const aa_noise = @abs(med_ctl1 - med_ctl2) / @max(med_ctl1, 1e-9);

    const ctl_stats = medianAndIqr(all_ctl[0 .. eff_pairs * 2]);
    const cand_stats = medianAndIqr(all_cand[0 .. eff_pairs * 2]);
    const speedup = ctl_stats.median / @max(cand_stats.median, 1e-9);
    const rel_gain = (ctl_stats.median - cand_stats.median) / @max(ctl_stats.median, 1e-9);

    return .{
        .control_median_ms = ctl_stats.median,
        .control_iqr_ms = ctl_stats.iqr,
        .candidate_median_ms = cand_stats.median,
        .candidate_iqr_ms = cand_stats.iqr,
        .speedup_ratio = speedup,
        .aa_noise_ratio = aa_noise,
        .keep_recommended = rel_gain > @max(0.01, 2.0 * aa_noise),
    };
}

pub const LedgerRecord = struct {
    tag: []const u8,
    engine: []const u8,
    device: []const u8,
    binding_resource: []const u8, // "bandwidth" | "nax_compute" | "launch_latency" | "sram_occupancy"
    predicted_speedup: f64,
    kill_threshold_speedup: f64,
    control_median_ms: f64,
    candidate_median_ms: f64,
    candidate_iqr_ms: f64,
    realized_speedup: f64,
    kept: bool,
};
