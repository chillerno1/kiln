const std = @import("std");
const kiln = @import("root.zig");
const engines = @import("../engines/registry.zig");
const test_options = @import("test_options");

fn openTestMetal() !kiln.metal.MetalCtx {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const raw = test_options.metallib;
    if (raw.len >= buf.len) return error.PathTooLong;
    @memcpy(buf[0..raw.len], raw);
    buf[raw.len] = 0;
    return kiln.metal.MetalCtx.init(buf[0..raw.len :0]);
}

test "Metal 4.0 static PSO resource gate passes on all core kernels" {
    const ctx = try openTestMetal();
    defer ctx.deinit();
    try std.testing.expect(ctx.deviceName().len > 0);
    try std.testing.expect(ctx.workingSetSize() > (1 << 30));

    for (std.enums.values(kiln.gemm.Variant)) |v| {
        const k = try kiln.gemm.Kernel.load(ctx, v);
        const info = try ctx.pipelineInfo(k.id);
        try info.checkGate(128, 32768);
    }

    for (std.enums.values(kiln.gemm.I8Variant)) |v| {
        const k = try kiln.gemm.I8Kernel.load(ctx, v);
        const info = try ctx.pipelineInfo(k.id);
        try info.checkGate(128, 32768);
    }

    for ([_][:0]const u8{
        "kiln_bench_bw_copy",
        "kiln_bench_nax_bf16",
        "kiln_bench_nax_f16",
        "kiln_bench_nax_i8",
        "kiln_quantize_i8_row_bf16",
        "kiln_quantize_i8_gs64_bf16",
        "kiln_rmsnorm_bf16",
        "kiln_argmax_stage1_bf16",
        "kiln_argmax_stage2",
    }) |name| {
        const kid = try ctx.getKernel(name);
        const info = try ctx.pipelineInfo(kid);
        try info.checkGate(256, 32768);
    }
}

test "Metal 4.0 NAX BF16 GEMM handles ragged dynamic edge slices + FP32 bias + residual" {
    const ctx = try openTestMetal();
    defer ctx.deinit();

    const M: u32 = 37;
    const N: u32 = 69;
    const K: u32 = 132;

    const a_buf = try ctx.allocShared(M * K * 2);
    defer a_buf.deinit();
    const b_buf = try ctx.allocShared(N * K * 2);
    defer b_buf.deinit();
    const bias_buf = try ctx.allocShared(N * 4);
    defer bias_buf.deinit();
    const c_buf = try ctx.allocShared(M * N * 4);
    defer c_buf.deinit();

    const a = a_buf.asSlice(u16);
    const b = b_buf.asSlice(u16);
    const bias = bias_buf.asSlice(f32);
    const c = c_buf.asSlice(f32);

    for (a, 0..) |*v, i| v.* = kiln.gemm.f32ToBf16((@as(f32, @floatFromInt(i % 11)) - 5.0) * 0.25);
    for (b, 0..) |*v, i| v.* = kiln.gemm.f32ToBf16((@as(f32, @floatFromInt((i * 3) % 9)) - 4.0) * 0.25);
    for (bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.125;
    for (c, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 7)) * -0.5;

    var expected = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(expected);
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f32 = 0.0;
            for (0..K) |k| {
                acc += kiln.gemm.bf16ToF32(a[m * K + k]) * kiln.gemm.bf16ToF32(b[n * K + k]);
            }
            expected[m * N + n] = acc + bias[n] + c[m * N + n];
        }
    }

    const kernel = try kiln.gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_nax);
    try ctx.begin(false);
    errdefer ctx.discard();
    try kiln.gemm.dispatch(
        ctx,
        kernel,
        .{ .M = M, .N = N, .K = K, .flags = kiln.gemm.flag_bias_f32 | kiln.gemm.flag_residual },
        .whole(&a_buf),
        .whole(&b_buf),
        .whole(&c_buf),
        .whole(&bias_buf),
    );
    const gpu_ms = try ctx.commitWait();
    try std.testing.expect(gpu_ms >= 0.0);

    for (expected, c) |exp, got| {
        try std.testing.expectApproxEqAbs(exp, got, 1e-4);
    }
}

test "Metal 4.0 INT8 x INT8 -> INT32 NAX GEMM and INT8 quantizers match CPU oracle on ragged shapes" {
    const ctx = try openTestMetal();
    defer ctx.deinit();

    const M: u32 = 37;
    const N: u32 = 69;
    const K: u32 = 192; // 3 x 64 groups

    const x_bf16_buf = try ctx.allocShared(M * K * 2);
    defer x_bf16_buf.deinit();
    const a_buf = try ctx.allocShared(M * K);
    defer a_buf.deinit();
    const b_buf = try ctx.allocShared(N * K);
    defer b_buf.deinit();
    const a_scale_buf = try ctx.allocShared(M * 4);
    defer a_scale_buf.deinit();
    const b_scale_buf = try ctx.allocShared(N * 4);
    defer b_scale_buf.deinit();
    const xstat_buf = try ctx.allocShared(M * (K / 64) * 8);
    defer xstat_buf.deinit();
    const bias_buf = try ctx.allocShared(N * 4);
    defer bias_buf.deinit();
    const c_buf = try ctx.allocShared(M * N * 4);
    defer c_buf.deinit();

    const x_bf16 = x_bf16_buf.asSlice(u16);
    for (x_bf16, 0..) |*v, i| v.* = kiln.gemm.f32ToBf16((@as(f32, @floatFromInt(i % 23)) - 11.0) * 0.25);

    const b = b_buf.asSlice(i8);
    for (b, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast((i * 7) % 127)) - 63);
    const b_sc = b_scale_buf.asSlice(f32);
    for (b_sc, 0..) |*v, i| v.* = 0.0125 + @as(f32, @floatFromInt(i % 5)) * 0.005;
    const bias = bias_buf.asSlice(f32);
    for (bias, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * -0.0625;
    const c = c_buf.asSlice(f32);
    for (c, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 9)) * 0.25;

    const c_init = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(c_init);
    @memcpy(c_init, c);

    // 1. Verify group-64 quantizer + exact quantized xsum sidecar
    const k_qgs64 = try ctx.getKernel("kiln_quantize_i8_gs64_bf16");
    const qp: kiln.gemm.I8QuantParams = .{ .rows = M, .K = K, .group_size = 64, ._pad0 = 0 };
    try ctx.begin(false);
    errdefer ctx.discard();
    ctx.setBuf(&x_bf16_buf, 0, 0);
    ctx.setBuf(&a_buf, 0, 1);
    ctx.setBuf(&xstat_buf, 0, 2);
    ctx.setParams(kiln.gemm.I8QuantParams, &qp, 3);
    ctx.dispatchThreadgroups(k_qgs64, .{ K / 64, (M + 3) / 4, 1 }, .{ 128, 1, 1 });
    _ = try ctx.commitWait();

    const a_gs = a_buf.asSlice(i8);
    const xstat = xstat_buf.asSlice([2]f32);
    for (0..M) |m| {
        for (0..(K / 64)) |g| {
            const st = xstat[m * (K / 64) + g];
            var qsum: i32 = 0;
            for (0..64) |j| qsum += a_gs[m * K + g * 64 + j];
            try std.testing.expectApproxEqAbs(st[0] * @as(f32, @floatFromInt(qsum)), st[1], 1e-5);
        }
    }

    // 2. Quantize per-row and run INT8 x INT8 -> INT32 NAX GEMM
    const k_qrow = try ctx.getKernel("kiln_quantize_i8_row_bf16");
    const kernel = try kiln.gemm.I8Kernel.load(ctx, .kiln_gemm_i8_f32_nax);
    try ctx.begin(false);
    errdefer ctx.discard();
    ctx.setBuf(&x_bf16_buf, 0, 0);
    ctx.setBuf(&a_buf, 0, 1);
    ctx.setBuf(&a_scale_buf, 0, 2);
    ctx.setParams(kiln.gemm.I8QuantParams, &qp, 3);
    ctx.dispatchThreadgroups(k_qrow, .{ (M + 3) / 4, 1, 1 }, .{ 128, 1, 1 });
    try kiln.gemm.dispatchI8(
        ctx,
        kernel,
        .{ .M = M, .N = N, .K = K, .flags = kiln.gemm.flag_bias_f32 | kiln.gemm.flag_residual },
        .whole(&a_buf),
        .whole(&b_buf),
        .whole(&a_scale_buf),
        .whole(&b_scale_buf),
        .whole(&c_buf),
        .whole(&bias_buf),
    );
    _ = try ctx.commitWait();

    const a = a_buf.asSlice(i8);
    const a_sc = a_scale_buf.asSlice(f32);
    for (0..M) |m| {
        for (0..N) |n| {
            var isum: i32 = 0;
            for (0..K) |k| {
                isum += @as(i32, a[m * K + k]) * @as(i32, b[n * K + k]);
            }
            const exp = @as(f32, @floatFromInt(isum)) * (a_sc[m] * b_sc[n]) + bias[n] + c_init[m * N + n];
            try std.testing.expectApproxEqAbs(exp, c[m * N + n], 1e-4);
        }
    }
}

test "Metal 4.0 skinny BF16 decode GEMV (M=3) matches CPU reference" {
    const ctx = try openTestMetal();
    defer ctx.deinit();

    const M: u32 = 3;
    const N: u32 = 96;
    const K: u32 = 256;

    const a_buf = try ctx.allocShared(M * K * 2);
    defer a_buf.deinit();
    const b_buf = try ctx.allocShared(N * K * 2);
    defer b_buf.deinit();
    const c_buf = try ctx.allocShared(M * N * 4);
    defer c_buf.deinit();

    const a = a_buf.asSlice(u16);
    const b = b_buf.asSlice(u16);
    for (a, 0..) |*v, i| v.* = kiln.gemm.f32ToBf16((@as(f32, @floatFromInt(i % 13)) - 6.0) * 0.125);
    for (b, 0..) |*v, i| v.* = kiln.gemm.f32ToBf16((@as(f32, @floatFromInt((i * 5) % 15)) - 7.0) * 0.125);

    const kernel = try kiln.gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_decode);
    try ctx.begin(false);
    errdefer ctx.discard();
    try kiln.gemm.dispatch(ctx, kernel, .{ .M = M, .N = N, .K = K, .flags = 0 }, .whole(&a_buf), .whole(&b_buf), .whole(&c_buf), null);
    _ = try ctx.commitWait();

    const c = c_buf.asSlice(f32);
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f32 = 0.0;
            for (0..K) |k| {
                acc += kiln.gemm.bf16ToF32(a[m * K + k]) * kiln.gemm.bf16ToF32(b[n * K + k]);
            }
            try std.testing.expectApproxEqAbs(acc, c[m * N + n], 1e-4);
        }
    }
}

test "Metal 4.0 RMSNorm (1+w convention) and deterministic lowest-index multi-block Argmax" {
    const ctx = try openTestMetal();
    defer ctx.deinit();

    // 1. RMSNorm unit-offset test
    const dim: u32 = 512;
    const x_buf = try ctx.allocShared(dim * 2);
    defer x_buf.deinit();
    const w_buf = try ctx.allocShared(dim * 2);
    defer w_buf.deinit();
    const y_buf = try ctx.allocShared(dim * 2);
    defer y_buf.deinit();

    const x = x_buf.asSlice(u16);
    const w = w_buf.asSlice(u16);
    var sum_sq: f32 = 0.0;
    for (0..dim) |i| {
        const xf = (@as(f32, @floatFromInt(i % 19)) - 9.0) * 0.25;
        x[i] = kiln.gemm.f32ToBf16(xf);
        w[i] = kiln.gemm.f32ToBf16(0.125);
        const qx = kiln.gemm.bf16ToF32(x[i]);
        sum_sq += qx * qx;
    }
    const inv_rms = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(dim)) + 1e-6);

    const k_rms = try ctx.getKernel("kiln_rmsnorm_bf16");
    const rms_p: kiln.abi.KilnRmsNormParams = .{
        .rows = 1,
        .dim = dim,
        .eps = 1e-6,
        .flags = kiln.abi.KILN_RMSNORM_UNIT_OFFSET,
    };
    try ctx.begin(false);
    errdefer ctx.discard();
    ctx.setBuf(&x_buf, 0, 0);
    ctx.setBuf(&w_buf, 0, 1);
    ctx.setBuf(&y_buf, 0, 2);
    ctx.setParams(kiln.abi.KilnRmsNormParams, &rms_p, 3);
    ctx.dispatchThreadgroups(k_rms, .{ 1, 1, 1 }, .{ 256, 1, 1 });
    _ = try ctx.commitWait();

    const y = y_buf.asSlice(u16);
    for (0..dim) |i| {
        const exp = kiln.gemm.f32ToBf16(kiln.gemm.bf16ToF32(x[i]) * inv_rms * 1.125);
        try std.testing.expectApproxEqAbs(kiln.gemm.bf16ToF32(exp), kiln.gemm.bf16ToF32(y[i]), 2e-2);
    }

    // 2. Deterministic multi-chunk Argmax tie-breaking test:
    // Place identical peak value `7.5` across 3 different chunks (indices 17, 1500, 7200);
    // stage1 + stage2 MUST deterministically select index 17 (lowest index wins).
    const vocab: u32 = 8192;
    const chunks: u32 = 16;
    const logits_buf = try ctx.allocShared(vocab * 2);
    defer logits_buf.deinit();
    const partials_buf = try ctx.allocShared(chunks * 8);
    defer partials_buf.deinit();
    const out_buf = try ctx.allocShared(4);
    defer out_buf.deinit();

    const logits = logits_buf.asSlice(u16);
    for (logits) |*v| v.* = kiln.gemm.f32ToBf16(-2.0);
    logits[7200] = kiln.gemm.f32ToBf16(7.5);
    logits[1500] = kiln.gemm.f32ToBf16(7.5);
    logits[17] = kiln.gemm.f32ToBf16(7.5);

    const k_arg1 = try ctx.getKernel("kiln_argmax_stage1_bf16");
    const k_arg2 = try ctx.getKernel("kiln_argmax_stage2");
    const arg_p: kiln.abi.KilnArgmaxParams = .{
        .rows = 1,
        .vocab_size = vocab,
        .num_chunks = chunks,
        .softcap = 30.0,
    };

    try ctx.begin(false);
    errdefer ctx.discard();
    ctx.setBuf(&logits_buf, 0, 0);
    ctx.setBuf(&partials_buf, 0, 1);
    ctx.setParams(kiln.abi.KilnArgmaxParams, &arg_p, 2);
    ctx.dispatchThreadgroups(k_arg1, .{ chunks, 1, 1 }, .{ 256, 1, 1 });
    ctx.setBuf(&partials_buf, 0, 0);
    ctx.setBuf(&out_buf, 0, 1);
    ctx.setParams(kiln.abi.KilnArgmaxParams, &arg_p, 2);
    ctx.dispatchThreadgroups(k_arg2, .{ 1, 1, 1 }, .{ 256, 1, 1 });
    _ = try ctx.commitWait();

    try std.testing.expectEqual(@as(u32, 17), out_buf.asSlice(u32)[0]);
}

test "KILNW001 zero-copy container maps directly into Metal wrapNoCopy" {
    const ctx = try openTestMetal();
    defer ctx.deinit();

    const alloc = std.testing.allocator;
    const raw_payload = "kiln-zero-copy-payload-verification";
    const blob = try kiln.container.buildContainerAlloc(
        alloc,
        "{\"engine\":\"kiln\",\"tensors\":[]}",
        raw_payload,
    );
    defer alloc.free(blob);

    const parsed = try kiln.container.parseContainerBytes(blob);
    try std.testing.expectEqual(@as(usize, 16384), parsed.payload_offset);
    try std.testing.expectEqual(@as(usize, 16384), parsed.payload_bytes);

    const payload_window = blob[parsed.payload_offset..][0..parsed.payload_bytes];
    const gpu_buf = try ctx.wrapNoCopy(payload_window);
    defer gpu_buf.deinit();
    try std.testing.expectEqualStrings(raw_payload, gpu_buf.bytes()[0..raw_payload.len]);
}

test "SafetensorsView, SpecGovernor, DepthController VL1, PagedKvScheduler & cross-modality ResidencyManager" {
    const alloc = std.testing.allocator;

    // 1. Safetensors zero-copy parse
    const header = "{\"w\":{\"dtype\":\"BF16\",\"shape\":[2,4],\"data_offsets\":[0,16]}}";
    var st_blob: std.ArrayList(u8) = .empty;
    defer st_blob.deinit(alloc);
    var len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_bytes, header.len, .little);
    try st_blob.appendSlice(alloc, &len_bytes);
    try st_blob.appendSlice(alloc, header);
    try st_blob.appendNTimes(alloc, 0x3F, 16);

    var st = try kiln.safetensors.SafetensorsView.parse(alloc, st_blob.items);
    defer st.deinit(alloc);
    const tv = st.get("w").?;
    try std.testing.expectEqual(kiln.safetensors.DType.BF16, tv.dtype);
    try std.testing.expectEqual(@as(usize, 8), tv.numel());

    // 2. DepthController VL1 effectiveVerifyRows & SpecGovernor ratio-of-sums cutoff
    var ctrl = kiln.spec.DepthController.init(.dflash2, null, 7);
    const eff_rows = ctrl.effectiveVerifyRows(7, 0.25);
    try std.testing.expect(eff_rows >= 2 and eff_rows < 8);

    var gov: kiln.spec.SpecGovernor = .{};
    gov.recordStep(false, 1, 6.0); // plain baseline = 6.0 ms/tok
    for (0..10) |_| gov.recordStep(true, 1, 9.5); // bad speculative drag = 9.5 ms/tok
    try std.testing.expect(!gov.shouldSpeculate(1));

    // 3. PagedKvScheduler K8V4 accounting & conservative admission
    try std.testing.expect(kiln.kv.KvCodec.k8v4.bytesPerTokenLayer(8, 128) < kiln.kv.KvCodec.q8.bytesPerTokenLayer(8, 128));
    try std.testing.expect(kiln.kv.KvCodec.k8v4.bytesPerTokenLayer(8, 128) > kiln.kv.KvCodec.q4.bytesPerTokenLayer(8, 128));
    var sched = try kiln.kv.PagedKvScheduler.init(alloc, 4, 32, 16);
    defer sched.deinit();
    try std.testing.expect(sched.canAdmit(512));
    try std.testing.expect(!sched.canAdmit(513));
    const slot = try sched.acquireSlot(64);
    try sched.ensureKvCapacity(slot, 256);
    try std.testing.expectEqual(@as(usize, 16), sched.freeBlocks());
    sched.releaseSlot(slot);
    try std.testing.expectEqual(@as(usize, 32), sched.freeBlocks());

    // 4. Cross-modality UMA ResidencyManager LRU eviction (`StreamEngine` <-> `StepJobBackend`)
    const ctx = try openTestMetal();
    defer ctx.deinit();
    const rctx: kiln.engine.RuntimeContext = .{
        .metal = ctx,
        .allocator = alloc,
        .io = std.testing.io,
    };

    var residency: kiln.residency.ResidencyManager = .{};
    var catalog: engines.BuiltinCatalog = .{
        .probe_chat = .{ .arena_bytes = 2 << 20 },
        .probe_job = .{ .arena_bytes = 2 << 20 },
    };
    try catalog.registerAll(&residency);
    defer residency.unloadAll();
    // Budget fits ONE 2 MiB engine + scratch, forcing LRU eviction when switching modalities!
    residency.configureBudget(3 << 20, null);

    _ = try residency.acquire(0, rctx, .{ .weight_bytes = 2 << 20, .scratch_bytes = 64 << 10 });
    try std.testing.expect(catalog.probe_chat.buf != null);
    residency.release(0);

    _ = try residency.acquire(1, rctx, .{ .weight_bytes = 2 << 20, .scratch_bytes = 64 << 10 });
    try std.testing.expect(catalog.probe_chat.buf == null); // Evicted cleanly!
    try std.testing.expect(catalog.probe_job.buf != null);
    residency.release(1);

    // 5. KB UMA Tier Classification
    try std.testing.expectEqual(kiln.kb.UmaTier.native_metal4, kiln.kb.classifyCard(true, "metal4-nax", "any", ""));
    try std.testing.expectEqual(kiln.kb.UmaTier.tier_c_cuda, kiln.kb.classifyCard(false, "multi-gpu", "nvlink-allreduce", ""));
    try std.testing.expectEqual(kiln.kb.UmaTier.tier_c_cuda, kiln.kb.classifyCard(false, "low-level-gpu", "sm120-sass-control-code", ""));
    try std.testing.expectEqual(kiln.kb.UmaTier.tier_a_uma, kiln.kb.classifyCard(false, "speculative", "in-graph-verify-truncation", ""));
    try std.testing.expectEqual(kiln.kb.UmaTier.tier_b_port, kiln.kb.classifyCard(false, "moe", "unique-expert-dedup", ""));
}

test "Order-swapped paired A-B-B-A benchmark harness runs with non-zero SLC flush" {
    const ctx = try openTestMetal();
    defer ctx.deinit();

    const BenchCtx = struct {
        buf: kiln.metal.MetalBuf,
        k_copy: kiln.metal.KernelId,

        fn runSmall(raw: *anyopaque, m: kiln.metal.MetalCtx) !f64 {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const p: kiln.abi.KilnBwProbeParams = .{ .n_vec4 = 16384, ._pad0 = 0, ._pad1 = 0, ._pad2 = 0 };
            try m.begin(false);
            errdefer m.discard();
            m.setBuf(&self.buf, 0, 0);
            m.setBuf(&self.buf, 1 << 20, 1);
            m.setParams(kiln.abi.KilnBwProbeParams, &p, 2);
            m.dispatchThreadgroups(self.k_copy, .{ 64, 1, 1 }, .{ 256, 1, 1 });
            return m.commitWait();
        }
    };

    var bctx: BenchCtx = .{
        .buf = try ctx.allocShared(4 << 20),
        .k_copy = try ctx.getKernel("kiln_bench_bw_copy"),
    };
    defer bctx.buf.deinit();
    kiln.bench.fillNonZeroPattern(bctx.buf.bytes(), 42);

    const res = try kiln.bench.pairedAbba(ctx, 2, 16, &bctx, BenchCtx.runSmall, BenchCtx.runSmall);
    try std.testing.expect(res.control_median_ms > 0.0);
    try std.testing.expect(res.candidate_median_ms > 0.0);
}

test "3-gram CopyIndex & CopyPolicy context-copy drafting and zero-PII privacy scanner" {
    const alloc = std.testing.allocator;

    // 1. CopyIndex proposes exact continuation from most recent 3-gram match & reports longest suffix match_len
    var cidx: kiln.spec.CopyIndex = .{};
    defer cidx.deinit(alloc);

    // Sequence: [10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40] -> anchor at index 11 (`40`) matches pos 3 (`40`), match_len=4, proposes `[50, 60, 70, 99]`
    const seq = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 40 };
    var drafts: [7]u32 = undefined;
    const prop = try cidx.propose(alloc, &seq, seq.len - 1, &drafts);
    try std.testing.expectEqual(@as(u32, 4), prop.match_len);
    try std.testing.expectEqual(@as(u32, 7), prop.len);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 50, 60, 70, 99, 10, 20, 30 }, drafts[0..prop.len]);

    // CopyPolicy selects longer chain when match_len is high (bucket 4: 33+ match) vs short 3-row MTP verify
    var pol: kiln.spec.CopyPolicy = .{};
    const chosen_hi = pol.chooseDepth(36, 12, 3);
    try std.testing.expect(chosen_hi >= 6);
    pol.recordCopyOutcome(36, chosen_hi, chosen_hi + 1);

    // 2. Zero-PII & secret scanner detects violations while passing generic placeholders & noreply emails
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var clean_hits: std.ArrayList(kiln.privacy.Finding) = .empty;
    try kiln.privacy.scanLine(arena, "doc.md:1", "Example path /Users/user/models and /home/runner/work and 100.8 tok/s", &clean_hits);
    try std.testing.expectEqual(@as(usize, 0), clean_hits.items.len);

    var bad_hits: std.ArrayList(kiln.privacy.Finding) = .empty;
    const bad_home = "/" ++ "Users/" ++ "jdoe/secret";
    const bad_mdns = "workstation-01" ++ ".local";
    const bad_ts = "100." ++ "94.12.5";
    const bad_tok = "sk-" ++ "proj-1234567890abcdefghijklmnop";
    try kiln.privacy.scanLine(arena, "leak.txt:1", bad_home, &bad_hits);
    try kiln.privacy.scanLine(arena, "leak.txt:2", bad_mdns, &bad_hits);
    try kiln.privacy.scanLine(arena, "leak.txt:3", bad_ts, &bad_hits);
    try kiln.privacy.scanLine(arena, "leak.txt:4", bad_tok, &bad_hits);
    try std.testing.expectEqual(@as(usize, 4), bad_hits.items.len);
    try std.testing.expectEqual(kiln.privacy.Rule.user_home_path, bad_hits.items[0].rule);
    try std.testing.expectEqual(kiln.privacy.Rule.mdns_host, bad_hits.items[1].rule);
    try std.testing.expectEqual(kiln.privacy.Rule.tailscale_ip, bad_hits.items[2].rule);
    try std.testing.expectEqual(kiln.privacy.Rule.secret_api_token, bad_hits.items[3].rule);

    try std.testing.expect(kiln.privacy.isAllowedCommitEmail("17304934+chillerno1@users.noreply.github.com", false));
    try std.testing.expect(kiln.privacy.isAllowedCommitEmail("dependabot[bot]@users.noreply.github.com", false));
    try std.testing.expect(kiln.privacy.isAllowedCommitEmail("noreply@github.com", true));
    try std.testing.expect(!kiln.privacy.isAllowedCommitEmail("noreply@github.com", false));
    try std.testing.expect(!kiln.privacy.isAllowedCommitEmail("dev@example.com", false));
}

test "Documentation integrity scanner (check-docs) validates links, registry parity, and CLI flags" {
    const alloc = std.testing.allocator;
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    // 1. Valid links, external URLs, anchors, and links inside fenced code blocks pass cleanly
    var ok_links: std.ArrayList(kiln.docs.Finding) = .empty;
    const good_md =
        \\Read [THEORY](./THEORY.md#section-1), [engines](./engines/README.md), and [MIT](./LICENSE).
        \\External [Zig](https://ziglang.org/) and [badge](https://img.shields.io/badge/KB-803_(CC0)-blue) are ignored.
        \\```md
        \\Ignored inside fence: [missing](./does/not/exist.md)
        \\```
        \\
    ;
    const checked_links = try kiln.docs.scanMarkdownLinks(arena, std.testing.io, ".", "README.md", good_md, &ok_links);
    try std.testing.expectEqual(@as(usize, 3), checked_links);
    try std.testing.expectEqual(@as(usize, 0), ok_links.items.len);

    // 2. Broken relative link is caught with line number
    var bad_links: std.ArrayList(kiln.docs.Finding) = .empty;
    const broken_md = "See [gone](./assets/does-not-exist.svg#frag) for details.\n";
    _ = try kiln.docs.scanMarkdownLinks(arena, std.testing.io, ".", "README.md", broken_md, &bad_links);
    try std.testing.expectEqual(@as(usize, 1), bad_links.items.len);
    try std.testing.expectEqual(kiln.docs.Rule.broken_link, bad_links.items[0].rule);

    // 3. Missing model ID is caught by checkRequiredMentions
    var missing_hits: std.ArrayList(kiln.docs.Finding) = .empty;
    const incomplete_doc = "qwen4 inkling glimmer audio jev clef speech Qwen4-35B-A3B inkling-2-mini Muse-Glimmer-1.5-30B stable-audio-3-medium stable-audio-3-sm-music yue2-rs-ftw-4.6b jevos-v4 clef-flash parakeet-tdt-0.6b-v3 whisper-large-v3-turbo";
    try kiln.docs.checkRequiredMentions(arena, "engines/README.md", incomplete_doc, false, &missing_hits);
    try std.testing.expectEqual(@as(usize, 1), missing_hits.items.len);
    try std.testing.expectEqual(kiln.docs.Rule.missing_model_doc, missing_hits.items[0].rule);
    try std.testing.expect(std.mem.indexOf(u8, missing_hits.items[0].detail, "ace-music-v1-flash") != null);

    // 4. Valid kiln CLI invocations pass; unknown flags & unknown subcommands are caught
    var cli_ok: std.ArrayList(kiln.docs.Finding) = .empty;
    const good_cli_md =
        \\```sh
        \\./zig-out/bin/kiln serve \
        \\  --host 127.0.0.1 --port 8090 \
        \\  --acemusic-dir /path/to/ACE-Music-V1-Flash \
        \\  --speech-models-dir /path/to/speech-models
        \\./zig-out/bin/kiln audio serve --models-dir /path/to/sa3 --acemusic-dir /path/to/ace --codec-precision fast
        \\./zig-out/bin/kiln check-docs
        \\```
        \\
    ;
    const n_ok = try kiln.docs.scanKilnCommandsInMarkdown(arena, "README.md", good_cli_md, &cli_ok);
    try std.testing.expectEqual(@as(usize, 3), n_ok);
    try std.testing.expectEqual(@as(usize, 0), cli_ok.items.len);

    var cli_bad: std.ArrayList(kiln.docs.Finding) = .empty;
    const bad_cli_md =
        \\```sh
        \\./zig-out/bin/kiln serve --nonexistent-flag 123
        \\./zig-out/bin/kiln audio bogus-sub --models-dir /tmp
        \\```
        \\
    ;
    _ = try kiln.docs.scanKilnCommandsInMarkdown(arena, "README.md", bad_cli_md, &cli_bad);
    try std.testing.expectEqual(@as(usize, 2), cli_bad.items.len);
    try std.testing.expectEqual(kiln.docs.Rule.unknown_cli_flag, cli_bad.items[0].rule);
    try std.testing.expectEqual(kiln.docs.Rule.unknown_cli_command, cli_bad.items[1].rule);
}

test "PagedKvScheduler ref-counted CoW sharing, partial-tail unsharing, and zero-leak reclamation" {
    const alloc = std.testing.allocator;
    // 256 blocks total; 4 concurrent slots share a 2055-token prefix (129 blocks, P % 16 == 7 != 0)
    var sched = try kiln.kv.PagedKvScheduler.init(alloc, 8, 256, 16);
    defer sched.deinit();

    const s0 = try sched.acquireSlot(64);
    try sched.ensureKvCapacity(s0, 2055);
    try std.testing.expectEqual(@as(usize, 129), sched.slots[s0].numBlocks());
    try std.testing.expectEqual(@as(usize, 256 - 129), sched.freeBlocks());

    // Simulate PrefixStateCache retaining all 129 prefix blocks zero-copy
    const cached_blks = try alloc.dupe(u32, sched.slots[s0].kv_blocks.items);
    defer alloc.free(cached_blks);
    for (cached_blks) |b| sched.retainBlock(b);
    for (cached_blks) |b| try std.testing.expectEqual(@as(u16, 2), sched.blockRefCount(b));

    // Attach the same 129 blocks zero-copy to 3 additional concurrent slots (4 total + cache = refcount 5)
    var slots: [4]u16 = .{ s0, 0, 0, 0 };
    for (1..4) |i| {
        slots[i] = try sched.acquireSlot(64);
        try sched.attachSharedBlocks(slots[i], cached_blks);
    }
    // 0 additional physical blocks consumed for the 3 extra slots!
    try std.testing.expectEqual(@as(usize, 256 - 129), sched.freeBlocks());
    for (cached_blks) |b| try std.testing.expectEqual(@as(u16, 5), sched.blockRefCount(b));

    // Partial tail write at pos=2055 (block 128) needs exactly 1 CoW block (0 new blocks)
    try std.testing.expectEqual(@as(usize, 1), sched.blocksNeededForWrite(slots[0], 2055, 2056));
    // Aligned write starting at pos=2064 (block 129) needs 1 new block and 0 CoW blocks
    try std.testing.expectEqual(@as(usize, 1), sched.blocksNeededForWrite(slots[0], 2064, 2065));

    // CoW-unshare tail block 128 on all 4 slots: each gets its own private block while blocks 0..127 stay shared!
    for (slots) |sid| {
        const swap = (try sched.cowReplaceBlock(sid, 128)).?;
        try std.testing.expectEqual(cached_blks[128], swap.old_phys);
        try std.testing.expect(swap.new_phys != swap.old_phys);
        try std.testing.expectEqual(@as(u16, 1), sched.blockRefCount(swap.new_phys));
    }
    // Blocks 0..127 still have refcount 5; old tail block 128 has refcount 1 (owned only by cache)
    try std.testing.expectEqual(@as(u16, 5), sched.blockRefCount(cached_blks[0]));
    try std.testing.expectEqual(@as(u16, 5), sched.blockRefCount(cached_blks[127]));
    try std.testing.expectEqual(@as(u16, 1), sched.blockRefCount(cached_blks[128]));
    // Total used blocks = 129 (shared + cached tail) + 4 (CoW tails) = 133 instead of 4 * 129 = 516!
    try std.testing.expectEqual(@as(usize, 256 - 133), sched.freeBlocks());

    // Release all 4 active slots: cached blocks remain pinned (refcount 1), CoW tails freed immediately
    for (slots) |sid| sched.releaseSlot(sid);
    try std.testing.expectEqual(@as(usize, 256 - 129), sched.freeBlocks());
    for (cached_blks) |b| try std.testing.expectEqual(@as(u16, 1), sched.blockRefCount(b));

    // Evict cache entry -> every single block returns to free pool with refcount == 0
    for (cached_blks) |b| sched.releaseBlock(b);
    try std.testing.expectEqual(@as(usize, 256), sched.freeBlocks());
    for (0..256) |b| try std.testing.expectEqual(@as(u16, 0), sched.blockRefCount(@intCast(b)));
}
