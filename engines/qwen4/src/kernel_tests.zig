const std = @import("std");
const c = @import("metal.zig");
const safetensors = @import("safetensors.zig");
const specs = @import("specs.zig");

fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    // Round-to-nearest-even to BF16
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding) >> 16);
}

fn bf16ToF32(h: u16) f32 {
    const bits: u32 = @as(u32, h) << 16;
    return @bitCast(bits);
}

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn softplusF32(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

fn openTestMetal() !*c.Q4MetalCtx {
    if (@hasDecl(@import("root"), "qwen4_test_metallib")) {
        const p = @import("root").qwen4_test_metallib;
        if (safetensors.fileExists(p)) {
            return c.q4_metal_init(p.ptr) orelse error.MetalInitFailed;
        }
    }
    const paths = [_][:0]const u8{
        "zig-out/bin/kiln_qwen4.metallib",
        "./kiln_qwen4.metallib",
    };
    for (paths) |p| {
        if (safetensors.fileExists(p)) {
            return c.q4_metal_init(p.ptr) orelse error.MetalInitFailed;
        }
    }
    return error.MetallibNotFound;
}

fn deterministicVal(idx: usize) f32 {
    // Deterministic pseudo-random float in [-0.75, 0.75]
    var x: u64 = (@as(u64, idx) +% 1) *% 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
    const u: f32 = @as(f32, @floatFromInt((x >> 40) & 0xFFFFFF)) / 16777216.0;
    return (u - 0.5) * 1.5;
}

test "GPU vs CPU oracle: q4_qmm_decode & q4_qmm_nax across BF16, Q8(64/128), Q6(64), Q4(64)" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_dec = c.q4_metal_get_kernel(ctx, "q4_qmm_decode");
    const k_nax = c.q4_metal_get_kernel(ctx, "q4_qmm_nax");
    try std.testing.expect(k_dec >= 0 and k_nax >= 0);

    const N: usize = 70; // non-multiple of 32 & 4
    const K: usize = 256;

    const modes = [_]struct { mode: u32, gs: usize, bits: usize }{
        .{ .mode = 0, .gs = 64, .bits = 16 },
        .{ .mode = 2, .gs = 64, .bits = 8 },
        .{ .mode = 3, .gs = 128, .bits = 8 },
        .{ .mode = 4, .gs = 64, .bits = 6 },
        .{ .mode = 5, .gs = 64, .bits = 4 },
    };
    const m_cases = [_]usize{ 3, 37 }; // decode (M<=8) and NAX (M>8, non-multiple of 32)

    for (modes) |mc| {
        // Synthesize quantized weight + exact CPU dequantized reference matrix `w_ref [N, K]`
        const w_ref = try alloc.alloc(f32, N * K);
        defer alloc.free(w_ref);

        const n_groups = K / mc.gs;
        const w_bytes: usize = switch (mc.bits) {
            16 => N * K * 2,
            8 => N * K,
            6 => N * ((K * 3) / 4),
            4 => N * (K / 2),
            else => unreachable,
        };
        const w_buf = c.q4_metal_alloc_shared(ctx, w_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_buf);
        const sc_buf = c.q4_metal_alloc_shared(ctx, N * n_groups * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(sc_buf);
        const bi_buf = c.q4_metal_alloc_shared(ctx, N * n_groups * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(bi_buf);

        const w_raw: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w_buf).?);
        @memset(w_raw[0..w_bytes], 0);
        const sc_ptr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc_buf).?));
        const bi_ptr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi_buf).?));

        if (mc.bits == 16) {
            const wb: [*]u16 = @ptrCast(@alignCast(w_raw));
            for (0..N * K) |i| {
                const h = f32ToBf16(deterministicVal(i + 17));
                wb[i] = h;
                w_ref[i] = bf16ToF32(h);
            }
        } else {
            const max_q: u32 = (@as(u32, 1) << @intCast(mc.bits)) - 1;
            for (0..N) |n| {
                for (0..n_groups) |g| {
                    const sc_h = f32ToBf16(0.02 + 0.01 * @abs(deterministicVal(n * 31 + g)));
                    const bi_h = f32ToBf16(-0.3 * @as(f32, @floatFromInt(max_q)) * 0.01 + 0.05 * deterministicVal(n * 7 + g));
                    sc_ptr[n * n_groups + g] = sc_h;
                    bi_ptr[n * n_groups + g] = bi_h;
                    const sc = bf16ToF32(sc_h);
                    const bi = bf16ToF32(bi_h);

                    for (0..mc.gs) |j| {
                        const k = g * mc.gs + j;
                        const q: u32 = @intCast((n * 13 + k * 7 + mc.bits) % (max_q + 1));
                        w_ref[n * K + k] = @as(f32, @floatFromInt(q)) * sc + bi;

                        if (mc.bits == 8) {
                            w_raw[n * K + k] = @intCast(q);
                        } else if (mc.bits == 4) {
                            const bidx = n * (K / 2) + (k / 2);
                            if ((k & 1) == 0) {
                                w_raw[bidx] |= @intCast(q & 0xF);
                            } else {
                                w_raw[bidx] |= @intCast((q & 0xF) << 4);
                            }
                        } else if (mc.bits == 6) {
                            // Little-endian bit stream: 6 bits per weight
                            const bit_pos = (n * K + k) * 6;
                            const byte_idx = bit_pos / 8;
                            const bit_off: u3 = @intCast(bit_pos % 8);
                            const shifted: u16 = @as(u16, @intCast(q & 0x3F)) << bit_off;
                            w_raw[byte_idx] |= @intCast(shifted & 0xFF);
                            if (bit_off > 2) {
                                w_raw[byte_idx + 1] |= @intCast((shifted >> 8) & 0xFF);
                            }
                        }
                    }
                }
            }
        }

        for (m_cases) |M| {
            const x_buf = c.q4_metal_alloc_shared(ctx, M * K * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(x_buf);
            const y_buf = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(y_buf);

            const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
            const x_f32 = try alloc.alloc(f32, M * K);
            defer alloc.free(x_f32);
            for (0..M * K) |i| {
                const h = f32ToBf16(deterministicVal(i + 9001 + M));
                xp[i] = h;
                x_f32[i] = bf16ToF32(h);
            }

            const params = c.Q4QmmParams{
                .M = @intCast(M),
                .N = @intCast(N),
                .K = @intCast(K),
                .mode = mc.mode,
                .group_size = @intCast(mc.gs),
            };
            const k_xs = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
            const xs_buf = c.q4_metal_alloc_shared(ctx, M * (K / 64) * 4) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(xs_buf);

            c.q4_metal_begin(ctx, 0);
            if (M > 8 and mc.mode != 0) {
                const px = c.Q4XsumParams{ .rows = @intCast(M), .K = @intCast(K) };
                c.q4_metal_set_buf(ctx, x_buf, 0, 0);
                c.q4_metal_set_buf(ctx, xs_buf, 0, 1);
                c.q4_metal_set_bytes(ctx, &px, @sizeOf(c.Q4XsumParams), 2);
                c.q4_metal_dispatch_threadgroups(ctx, k_xs, @intCast(((K / 64) + 15) / 16), @intCast(M), 1, 32, 1, 1);
            }
            c.q4_metal_set_buf(ctx, x_buf, 0, 0);
            c.q4_metal_set_buf(ctx, w_buf, 0, 1);
            c.q4_metal_set_buf(ctx, sc_buf, 0, 2);
            c.q4_metal_set_buf(ctx, bi_buf, 0, 3);
            c.q4_metal_set_buf(ctx, y_buf, 0, 4);
            c.q4_metal_set_bytes(ctx, &params, @sizeOf(c.Q4QmmParams), 5);
            if (M <= 8) {
                c.q4_metal_dispatch_threadgroups(ctx, k_dec, @intCast((N + 3) / 4), 1, 1, 128, 1, 1);
            } else {
                const bm: usize = if (M > 32) 64 else 32;
                c.q4_metal_set_buf(ctx, xs_buf, 0, 6);
                c.q4_metal_dispatch_threadgroups(ctx, k_nax, @intCast((N + 63) / 64), @intCast((M + bm - 1) / bm), 1, 128, 1, 1);
            }
            _ = c.q4_metal_commit_wait(ctx);

            const yp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_buf).?));
            var max_rel_err: f32 = 0.0;
            for (0..M) |m| {
                for (0..N) |n| {
                    var ref: f32 = 0.0;
                    for (0..K) |k| ref += x_f32[m * K + k] * w_ref[n * K + k];
                    const got = bf16ToF32(yp[m * N + n]);
                    const denom = @max(@abs(ref), 1.0);
                    const rel = @abs(got - ref) / denom;
                    if (rel > max_rel_err) max_rel_err = rel;
                }
            }
            if (max_rel_err >= 0.015) {
                std.debug.print("FAIL mode={d} bits={d} gs={d} M={d} max_rel_err={d:.5}\n", .{ mc.mode, mc.bits, mc.gs, M, max_rel_err });
            }
            try std.testing.expect(max_rel_err < 0.015);
        }
    }
}

test "GPU vs CPU oracle: GatedDeltaNet strict FP32 recurrence & RMSNormGated(sigmoid)" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_conv = c.q4_metal_get_kernel(ctx, "q4_gdn_conv_silu");
    const k_step = c.q4_metal_get_kernel(ctx, "q4_gdn_step");
    const k_norm = c.q4_metal_get_kernel(ctx, "q4_gdn_rmsnorm_gated");
    try std.testing.expect(k_conv >= 0 and k_step >= 0 and k_norm >= 0);

    const T: usize = 5;
    const n_k: usize = 16;
    const n_v: usize = 32;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv_dim: usize = 2 * n_k * dk + n_v * dv; // 8192

    const mixed_buf = c.q4_metal_alloc_shared(ctx, T * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(mixed_buf);
    const cw_buf = c.q4_metal_alloc_shared(ctx, conv_dim * 4 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cw_buf);
    const cst_buf = c.q4_metal_alloc_shared(ctx, 3 * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cst_buf);
    const cout_buf = c.q4_metal_alloc_shared(ctx, T * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cout_buf);
    const a_buf = c.q4_metal_alloc_shared(ctx, T * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(a_buf);
    const b_buf = c.q4_metal_alloc_shared(ctx, T * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(b_buf);
    const alog_buf = c.q4_metal_alloc_shared(ctx, n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(alog_buf);
    const dt_buf = c.q4_metal_alloc_shared(ctx, n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(dt_buf);
    const ssm_buf = c.q4_metal_alloc_shared(ctx, n_v * dv * dk * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_buf);
    const y_buf = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_buf);
    const z_buf = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(z_buf);
    const nw_buf = c.q4_metal_alloc_shared(ctx, dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(nw_buf);
    const final_buf = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(final_buf);
    const slots_buf = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(slots_buf);

    @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(cst_buf).?))[0 .. 3 * conv_dim * 2], 0);
    @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(ssm_buf).?))[0 .. n_v * dv * dk * 4], 0);

    const mixed_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(mixed_buf).?));
    const cw_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cw_buf).?));
    const a_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(a_buf).?));
    const b_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(b_buf).?));
    const alog_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(alog_buf).?));
    const dt_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(dt_buf).?));
    const z_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(z_buf).?));
    const nw_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(nw_buf).?));

    for (0..T * conv_dim) |i| mixed_p[i] = f32ToBf16(deterministicVal(i + 11));
    for (0..conv_dim * 4) |i| cw_p[i] = f32ToBf16(deterministicVal(i + 70001));
    for (0..T * n_v) |i| {
        a_p[i] = f32ToBf16(deterministicVal(i + 555));
        b_p[i] = f32ToBf16(deterministicVal(i + 999));
    }
    for (0..n_v) |i| {
        alog_p[i] = f32ToBf16(-1.5 + 0.5 * deterministicVal(i + 33));
        dt_p[i] = f32ToBf16(0.2 * deterministicVal(i + 77));
    }
    for (0..T * n_v * dv) |i| z_p[i] = f32ToBf16(deterministicVal(i + 4444));
    for (0..dv) |i| nw_p[i] = f32ToBf16(1.0 + 0.2 * deterministicVal(i + 888));

    const p_conv = c.Q4GdnConvParams{ .n_tokens = T, .channels = conv_dim, .kernel_size = 4, .state_len = 3, .single_slot_id = 0, .is_batched_slots = 0 };
    const p_step = c.Q4GdnStepParams{ .n_tokens = T, .n_k = n_k, .n_v = n_v, .dk = dk, .dv = dv, .single_slot_id = 0, .is_batched_slots = 0, .q_inv_scale = 1.0 / @sqrt(128.0) };
    const p_norm = c.Q4GdnNormGateParams{ .rows = T, .n_v = n_v, .dv = dv, .eps = 1e-6 };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, mixed_buf, 0, 0);
    c.q4_metal_set_buf(ctx, cw_buf, 0, 1);
    c.q4_metal_set_buf(ctx, cst_buf, 0, 2);
    c.q4_metal_set_buf(ctx, cout_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slots_buf, 0, 4);
    c.q4_metal_set_bytes(ctx, &p_conv, @sizeOf(c.Q4GdnConvParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_conv, conv_dim / 256, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, cout_buf, 0, 0);
    c.q4_metal_set_buf(ctx, a_buf, 0, 1);
    c.q4_metal_set_buf(ctx, b_buf, 0, 2);
    c.q4_metal_set_buf(ctx, alog_buf, 0, 3);
    c.q4_metal_set_buf(ctx, dt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, ssm_buf, 0, 5);
    c.q4_metal_set_buf(ctx, y_buf, 0, 6);
    c.q4_metal_set_buf(ctx, slots_buf, 0, 7);
    c.q4_metal_set_bytes(ctx, &p_step, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_step, n_v, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, y_buf, 0, 0);
    c.q4_metal_set_buf(ctx, z_buf, 0, 1);
    c.q4_metal_set_buf(ctx, nw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, final_buf, 0, 3);
    c.q4_metal_set_bytes(ctx, &p_norm, @sizeOf(c.Q4GdnNormGateParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_norm, n_v, T, 1, 32, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    // CPU reference check on head hv = 5 (hk = 2) across all T = 5 steps!
    const hv: usize = 5;
    const hk: usize = hv >> 1;
    const cout_cpu = try alloc.alloc(f32, T * conv_dim);
    defer alloc.free(cout_cpu);
    for (0..conv_dim) |ch| {
        var h0: f32 = 0;
        var h1: f32 = 0;
        var h2: f32 = 0;
        const w0 = bf16ToF32(cw_p[ch * 4 + 0]);
        const w1 = bf16ToF32(cw_p[ch * 4 + 1]);
        const w2 = bf16ToF32(cw_p[ch * 4 + 2]);
        const w3 = bf16ToF32(cw_p[ch * 4 + 3]);
        for (0..T) |t| {
            const x = bf16ToF32(mixed_p[t * conv_dim + ch]);
            cout_cpu[t * conv_dim + ch] = bf16ToF32(f32ToBf16(siluF32(w0 * h0 + w1 * h1 + w2 * h2 + w3 * x)));
            h0 = h1;
            h1 = h2;
            h2 = x;
        }
    }

    const st_cpu = try alloc.alloc(f32, dv * dk);
    defer alloc.free(st_cpu);
    @memset(st_cpu, 0.0);

    const final_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(final_buf).?));
    var max_err: f32 = 0.0;
    for (0..T) |t| {
        var qv: [dk]f32 = undefined;
        var kv: [dk]f32 = undefined;
        var vv: [dv]f32 = undefined;
        var qsq: f32 = 0;
        var ksq: f32 = 0;
        for (0..dk) |i| {
            qv[i] = cout_cpu[t * conv_dim + hk * dk + i];
            kv[i] = cout_cpu[t * conv_dim + n_k * dk + hk * dk + i];
            qsq += qv[i] * qv[i];
            ksq += kv[i] * kv[i];
        }
        const qs = (1.0 / @sqrt(qsq + 1e-6)) * (1.0 / @sqrt(128.0));
        const ks = 1.0 / @sqrt(ksq + 1e-6);
        for (0..dk) |i| {
            qv[i] *= qs;
            kv[i] *= ks;
        }
        for (0..dv) |i| vv[i] = cout_cpu[t * conv_dim + 2 * n_k * dk + hv * dv + i];

        const g = @exp(-@exp(bf16ToF32(alog_p[hv])) * softplusF32(bf16ToF32(a_p[t * n_v + hv]) + bf16ToF32(dt_p[hv])));
        const beta = sigmoidF32(bf16ToF32(b_p[t * n_v + hv]));

        var yv: [dv]f32 = undefined;
        var ysq: f32 = 0;
        for (0..dv) |r| {
            var kv_mem: f32 = 0;
            for (0..dk) |k| {
                st_cpu[r * dk + k] *= g;
                kv_mem += st_cpu[r * dk + k] * kv[k];
            }
            const delta = (vv[r] - kv_mem) * beta;
            var yo: f32 = 0;
            for (0..dk) |k| {
                st_cpu[r * dk + k] += kv[k] * delta;
                yo += st_cpu[r * dk + k] * qv[k];
            }
            yv[r] = bf16ToF32(f32ToBf16(yo));
            ysq += yv[r] * yv[r];
        }
        const inv_rms = 1.0 / @sqrt(ysq / @as(f32, @floatFromInt(dv)) + 1e-6);
        for (0..dv) |r| {
            const ref = yv[r] * inv_rms * bf16ToF32(nw_p[r]) * sigmoidF32(bf16ToF32(z_p[(t * n_v + hv) * dv + r]));
            const got = bf16ToF32(final_p[(t * n_v + hv) * dv + r]);
            const err = @abs(got - ref);
            if (err > max_err) max_err = err;
        }
    }
    try std.testing.expect(max_err < 0.02);
}

test "GPU vs CPU oracle: QSA paged KV, sparse top-512 indexer (>2048 ctx), and sigmoid gate" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_idx1 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_write_q_rawk");
    const k_idx2 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_pool_blocks");
    const k_idx3 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_select_topk");
    const k_attn = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_paged");
    try std.testing.expect(k_prep >= 0 and k_idx1 >= 0 and k_idx2 >= 0 and k_idx3 >= 0 and k_attn >= 0);

    // Test sparse mode with small budget (`block_topk=8` -> `token_budget=32`, `seq_len=50` -> 12 complete blocks + 1 tail!)
    const S: usize = 50;
    const n_heads: usize = 16;
    const n_kv: usize = 2;
    const D: usize = 256;
    const blk_toks: usize = 16;
    const max_blks: usize = 4; // 64 tokens capacity
    const idx_heads: usize = 4;
    const idx_dim: usize = 128;
    const topk_blks: usize = 8; // budget = 32 tokens; S=50 forces sparse top-8 + tail!

    const qproj_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_buf);
    const kproj_buf = c.q4_metal_alloc_shared(ctx, S * n_kv * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_buf);
    const vproj_buf = c.q4_metal_alloc_shared(ctx, S * n_kv * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_buf);
    const qnw_buf = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qnw_buf);
    const knw_buf = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(knw_buf);
    const q_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_buf);
    const g_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_buf);
    const kpool_buf = c.q4_metal_alloc_shared(ctx, max_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kpool_buf);
    const vpool_buf = c.q4_metal_alloc_shared(ctx, max_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vpool_buf);
    const slot_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(slot_buf);
    const pos_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_buf);
    const btbl_buf = c.q4_metal_alloc_shared(ctx, max_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_buf);

    const idx_qk_buf = c.q4_metal_alloc_shared(ctx, S * (idx_heads + 1) * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_qk_buf);
    const qln_buf = c.q4_metal_alloc_shared(ctx, idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qln_buf);
    const kln_buf = c.q4_metal_alloc_shared(ctx, idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kln_buf);
    const qidx_buf = c.q4_metal_alloc_shared(ctx, S * idx_heads * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qidx_buf);
    const rawk_buf = c.q4_metal_alloc_shared(ctx, 64 * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rawk_buf);
    const blkk_buf = c.q4_metal_alloc_shared(ctx, 16 * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(blkk_buf);
    const sel_buf = c.q4_metal_alloc_shared(ctx, S * (topk_blks + 1) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_buf);
    const scnt_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(scnt_buf);
    const out_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_buf);

    // Populate with deterministic values & permuted physical block table [2, 0, 3, 1] to verify paging!
    const slot_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(slot_buf).?));
    const pos_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_buf).?));
    const btbl_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_buf).?));
    for (0..S) |t| {
        slot_p[t] = 0;
        pos_p[t] = @intCast(t);
    }
    btbl_p[0] = 2;
    btbl_p[1] = 0;
    btbl_p[2] = 3;
    btbl_p[3] = 1;

    const qp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_buf).?));
    const kp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_buf).?));
    const vp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_buf).?));
    const qnwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qnw_buf).?));
    const knwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(knw_buf).?));
    const iqkp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_qk_buf).?));
    const qlnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qln_buf).?));
    const klnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kln_buf).?));

    for (0..S * n_heads * 2 * D) |i| qp[i] = f32ToBf16(deterministicVal(i + 101));
    for (0..S * n_kv * D) |i| {
        kp[i] = f32ToBf16(deterministicVal(i + 202));
        vp[i] = f32ToBf16(deterministicVal(i + 303));
    }
    for (0..D) |i| {
        qnwp[i] = f32ToBf16(1.0);
        knwp[i] = f32ToBf16(1.0);
    }
    for (0..S * (idx_heads + 1) * idx_dim) |i| iqkp[i] = f32ToBf16(deterministicVal(i + 404));
    for (0..idx_dim) |i| {
        qlnp[i] = f32ToBf16(1.0);
        klnp[i] = f32ToBf16(1.0);
    }

    const p_prep = c.Q4QsaPrepParams{
        .n_tokens = S,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .head_dim = D,
        .rotary_dim = 64,
        .kv_block_tokens = blk_toks,
        .max_blocks_per_seq = max_blks,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
    };
    const p_idx = c.Q4QsaIdxParams{
        .n_tokens = S,
        .n_heads = idx_heads,
        .head_dim = idx_dim,
        .rotary_dim = 64,
        .compress_ratio = 4,
        .block_topk = topk_blks,
        .max_blocks_per_seq = max_blks,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
    };
    const p_attn = c.Q4QsaAttnParams{
        .n_tokens = S,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .head_dim = D,
        .kv_block_tokens = blk_toks,
        .max_blocks_per_seq = max_blks,
        .compress_ratio = 4,
        .max_sel_blocks = topk_blks + 1,
        .token_budget = topk_blks * 4,
        .scale = 1.0 / @sqrt(256.0),
    };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, qproj_buf, 0, 0);
    c.q4_metal_set_buf(ctx, kproj_buf, 0, 1);
    c.q4_metal_set_buf(ctx, vproj_buf, 0, 2);
    c.q4_metal_set_buf(ctx, qnw_buf, 0, 3);
    c.q4_metal_set_buf(ctx, knw_buf, 0, 4);
    c.q4_metal_set_buf(ctx, q_buf, 0, 5);
    c.q4_metal_set_buf(ctx, g_buf, 0, 6);
    c.q4_metal_set_buf(ctx, kpool_buf, 0, 7);
    c.q4_metal_set_buf(ctx, vpool_buf, 0, 8);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 9);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 10);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 11);
    c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
    c.q4_metal_dispatch_threadgroups(ctx, k_prep, n_heads + n_kv, S, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, idx_qk_buf, 0, 0);
    c.q4_metal_set_buf(ctx, qln_buf, 0, 1);
    c.q4_metal_set_buf(ctx, qidx_buf, 0, 2);
    c.q4_metal_set_buf(ctx, rawk_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx1, S, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, rawk_buf, 0, 0);
    c.q4_metal_set_buf(ctx, kln_buf, 0, 1);
    c.q4_metal_set_buf(ctx, blkk_buf, 0, 2);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 3);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 4);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 5);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx2, S, 1, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, qidx_buf, 0, 0);
    c.q4_metal_set_buf(ctx, blkk_buf, 0, 1);
    c.q4_metal_set_buf(ctx, sel_buf, 0, 2);
    c.q4_metal_set_buf(ctx, scnt_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx3, S, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, g_buf, 0, 1);
    c.q4_metal_set_buf(ctx, kpool_buf, 0, 2);
    c.q4_metal_set_buf(ctx, vpool_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_buf(ctx, sel_buf, 0, 7);
    c.q4_metal_set_buf(ctx, scnt_buf, 0, 8);
    c.q4_metal_set_buf(ctx, out_buf, 0, 9);
    c.q4_metal_set_bytes(ctx, &p_attn, @sizeOf(c.Q4QsaAttnParams), 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_attn, n_heads, S, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    // Check dense mode for pos=10 (<=32) and sparse mode for pos=49 (>32)!
    const scnt_p: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(scnt_buf).?));
    const sel_p: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_buf).?));
    try std.testing.expectEqual(@as(u32, 0), scnt_p[10]);
    try std.testing.expectEqual(@as(u32, topk_blks + 1), scnt_p[49]);
    // Last selected block for pos=49 (kv_len=50) must be tail block `50 / 4 = 12`!
    try std.testing.expectEqual(@as(u32, 12), sel_p[49 * (topk_blks + 1) + topk_blks]);

    // Verify sparse attention output for row=49, head=9 (kvh=1) against CPU FP32 over the exact selected blocks!
    const row: usize = 49;
    const h: usize = 9;
    const kvh: usize = 1;
    const q_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(q_buf).?));
    const g_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(g_buf).?));
    const kp_pool: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kpool_buf).?));
    const vp_pool: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vpool_buf).?));
    const out_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_buf).?));

    var keys_sel: std.ArrayList(usize) = .empty;
    defer keys_sel.deinit(alloc);
    for (0..topk_blks + 1) |bi| {
        const blk = sel_p[row * (topk_blks + 1) + bi];
        for (0..4) |o| {
            const p_kv = blk * 4 + o;
            if (p_kv <= row) try keys_sel.append(alloc, p_kv);
        }
    }
    var scores = try alloc.alloc(f32, keys_sel.items.len);
    defer alloc.free(scores);
    var max_s: f32 = -1e30;
    for (keys_sel.items, 0..) |kv_pos, si| {
        const phys = btbl_p[kv_pos / blk_toks];
        const off = kv_pos % blk_toks;
        const base = ((phys * n_kv + kvh) * blk_toks + off) * D;
        var dot: f32 = 0;
        for (0..D) |d| dot += bf16ToF32(q_p[(row * n_heads + h) * D + d]) * bf16ToF32(kp_pool[base + d]);
        scores[si] = dot / @sqrt(256.0);
        if (scores[si] > max_s) max_s = scores[si];
    }
    var denom: f32 = 0;
    for (scores) |*s| {
        s.* = @exp(s.* - max_s);
        denom += s.*;
    }
    var max_err: f32 = 0;
    for (0..D) |d| {
        var acc: f32 = 0;
        for (keys_sel.items, 0..) |kv_pos, si| {
            const phys = btbl_p[kv_pos / blk_toks];
            const off = kv_pos % blk_toks;
            const base = ((phys * n_kv + kvh) * blk_toks + off) * D;
            acc += (scores[si] / denom) * bf16ToF32(vp_pool[base + d]);
        }
        const ref = acc * sigmoidF32(bf16ToF32(g_p[(row * n_heads + h) * D + d]));
        const got = bf16ToF32(out_p[(row * n_heads + h) * D + d]);
        const err = @abs(got - ref);
        if (err > max_err) max_err = err;
    }
    try std.testing.expect(max_err < 0.01);
}

test "GPU vs CPU oracle: MoE router (softmax over top-8) + Q4 W13 SwiGLU + W2 + argmax" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_route = c.q4_metal_get_kernel(ctx, "q4_moe_route");
    const k_argmax = c.q4_metal_get_kernel(ctx, "q4_argmax_rows");
    try std.testing.expect(k_route >= 0 and k_argmax >= 0);

    const H: usize = 2048;
    const E: usize = 256;
    const x_buf = c.q4_metal_alloc_shared(ctx, H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const rw_buf = c.q4_metal_alloc_shared(ctx, E * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rw_buf);
    const idx_buf = c.q4_metal_alloc_shared(ctx, 8 * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_buf);
    const w_buf = c.q4_metal_alloc_shared(ctx, 8 * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w_buf);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    const rwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_buf).?));
    for (0..H) |i| xp[i] = f32ToBf16(deterministicVal(i + 3));
    for (0..E * H) |i| rwp[i] = f32ToBf16(deterministicVal(i + 5003));

    const pr = c.Q4MoeRouteParams{ .rows = 1, .hidden_size = H, .n_experts = E, .top_k = 8 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 1);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 2);
    c.q4_metal_set_buf(ctx, w_buf, 0, 3);
    c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_route, 1, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const got_idx: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_buf).?));
    const got_w: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_buf).?));
    var sum_w: f32 = 0;
    for (0..8) |k| sum_w += got_w[k];
    try std.testing.expect(@abs(sum_w - 1.0) < 1e-4);

    // Verify top-1 expert matches CPU FP32 dot product exactly
    var best_e: u32 = 0;
    var best_v: f32 = -1e30;
    for (0..E) |e| {
        var dot: f32 = 0;
        for (0..H) |d| dot += bf16ToF32(xp[d]) * bf16ToF32(rwp[e * H + d]);
        if (dot > best_v) {
            best_v = dot;
            best_e = @intCast(e);
        }
    }
    try std.testing.expectEqual(best_e, got_idx[0]);

    // Also test full 248,320-vocab argmax!
    const V: usize = specs.Arch.vocab_size;
    const l_buf = c.q4_metal_alloc_shared(ctx, V * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(l_buf);
    const out_t = c.q4_metal_alloc_shared(ctx, 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_t);
    const lp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(l_buf).?));
    for (0..V) |v| lp[v] = f32ToBf16(-1.0);
    lp[248_045] = f32ToBf16(12.5);
    const pa = c.Q4ArgmaxParams{ .rows = 1, .vocab_size = V };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, l_buf, 0, 0);
    c.q4_metal_set_buf(ctx, out_t, 0, 1);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4ArgmaxParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_argmax, 1, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);
    const tok_got = @as(*const u32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_t).?))).*;
    try std.testing.expectEqual(@as(u32, 248_045), tok_got);
}

test "GPU vs CPU oracle: 4-stream GatedResidual HC & PLE gate + dilated conv (k=4, d=3)" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_rms = c.q4_metal_get_kernel(ctx, "q4_group_rms_norm_bf16");
    const k_down = c.q4_metal_get_kernel(ctx, "q4_hc_down_act");
    const k_comb = c.q4_metal_get_kernel(ctx, "q4_hc_combine");
    const k_inj = c.q4_metal_get_kernel(ctx, "q4_hc_inject");
    const k_pgate = c.q4_metal_get_kernel(ctx, "q4_ple_gate");
    const k_pconv = c.q4_metal_get_kernel(ctx, "q4_ple_dilated_conv_add");
    try std.testing.expect(k_rms >= 0 and k_down >= 0 and k_comb >= 0 and k_inj >= 0 and k_pgate >= 0 and k_pconv >= 0);

    // 1. Test HC combine + inject on rows=2, H=2048, hc=4
    const rows: usize = 2;
    const H: usize = 2048;
    const HC: usize = 4;
    const HC_DIM: usize = H * HC;

    const hyp_buf = c.q4_metal_alloc_shared(ctx, rows * HC_DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(hyp_buf);
    const norm_buf = c.q4_metal_alloc_shared(ctx, rows * HC_DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(norm_buf);
    const nw_buf = c.q4_metal_alloc_shared(ctx, HC_DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(nw_buf);
    const down_buf = c.q4_metal_alloc_shared(ctx, rows * 260 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(down_buf);
    const wlow_buf = c.q4_metal_alloc_shared(ctx, rows * 256 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wlow_buf);
    const inj_buf = c.q4_metal_alloc_shared(ctx, rows * HC * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(inj_buf);
    const up_buf = c.q4_metal_alloc_shared(ctx, rows * HC_DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(up_buf);
    const mix_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(mix_buf);

    const hyp_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(hyp_buf).?));
    const nw_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(nw_buf).?));
    const down_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(down_buf).?));
    const up_p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(up_buf).?));
    for (0..rows * HC_DIM) |i| {
        hyp_p[i] = f32ToBf16(deterministicVal(i + 23));
        up_p[i] = f32ToBf16(deterministicVal(i + 711));
    }
    for (0..HC_DIM) |i| nw_p[i] = f32ToBf16(1.0 + 0.1 * deterministicVal(i + 91));
    for (0..rows * 260) |i| down_p[i] = f32ToBf16(deterministicVal(i + 307));

    const p_rms = c.Q4RmsNormParams{ .rows = rows, .dim = HC_DIM, .group_size = H, .eps = 1e-6 };
    const p_down = c.Q4HcDownActParams{ .rows = rows, .lowrank = 256, .hc_count = HC, .use_combine = 1 };
    const p_comb = c.Q4HcCombineParams{ .rows = rows, .hidden_size = H, .hc_count = HC };
    const p_inj = c.Q4HcInjectParams{ .rows = rows, .hidden_size = H, .hc_count = HC };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, hyp_buf, 0, 0);
    c.q4_metal_set_buf(ctx, nw_buf, 0, 1);
    c.q4_metal_set_buf(ctx, norm_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &p_rms, @sizeOf(c.Q4RmsNormParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_rms, HC, rows, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, down_buf, 0, 0);
    c.q4_metal_set_buf(ctx, wlow_buf, 0, 1);
    c.q4_metal_set_buf(ctx, inj_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &p_down, @sizeOf(c.Q4HcDownActParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_down, rows, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, norm_buf, 0, 0);
    c.q4_metal_set_buf(ctx, up_buf, 0, 1);
    c.q4_metal_set_buf(ctx, mix_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &p_comb, @sizeOf(c.Q4HcCombineParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_comb, rows, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, hyp_buf, 0, 0);
    c.q4_metal_set_buf(ctx, mix_buf, 0, 1);
    c.q4_metal_set_buf(ctx, inj_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &p_inj, @sizeOf(c.Q4HcInjectParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_inj, rows, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const mix_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(mix_buf).?));
    const norm_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(norm_buf).?));
    const inj_p: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(inj_buf).?));
    for (0..HC) |s| {
        const exp_inj = 2.0 * sigmoidF32(bf16ToF32(down_p[256 + s]) * 0.25);
        try std.testing.expect(@abs(inj_p[s] - exp_inj) < 1e-4);
    }
    var max_err: f32 = 0;
    for (0..H) |d| {
        var acc: f32 = 0;
        for (0..HC) |s| acc += sigmoidF32(bf16ToF32(up_p[s * H + d])) * bf16ToF32(norm_p[s * H + d]);
        const err = @abs(bf16ToF32(mix_p[d]) - acc * 0.25);
        if (err > max_err) max_err = err;
    }
    try std.testing.expect(max_err < 0.01);

    // 2. Test PLE dilated conv1d (k=4, d=3, state_len=9) over T=12 contiguous tokens!
    const T: usize = 12;
    const C: usize = 256;
    const h_ple = c.q4_metal_alloc_shared(ctx, T * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_ple);
    const g_ple = c.q4_metal_alloc_shared(ctx, T * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_ple);
    const ng_ple = c.q4_metal_alloc_shared(ctx, T * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ng_ple);
    const cw_ple = c.q4_metal_alloc_shared(ctx, C * 4 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cw_ple);
    const st_ple = c.q4_metal_alloc_shared(ctx, 9 * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(st_ple);
    const sl_ple = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_ple);

    @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(st_ple).?))[0 .. 9 * C * 2], 0);
    const hp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_ple).?));
    const gp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(g_ple).?));
    const ngp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ng_ple).?));
    const cwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cw_ple).?));
    const h_orig = try alloc.alloc(f32, T * C);
    defer alloc.free(h_orig);
    for (0..T * C) |i| {
        hp[i] = f32ToBf16(deterministicVal(i + 10));
        h_orig[i] = bf16ToF32(hp[i]);
        gp[i] = f32ToBf16(deterministicVal(i + 20));
        ngp[i] = f32ToBf16(deterministicVal(i + 30));
    }
    for (0..C * 4) |i| cwp[i] = f32ToBf16(deterministicVal(i + 40));

    const p_pc = c.Q4PleConvParams{ .n_tokens = T, .channels = C, .kernel_size = 4, .dilation = 3, .state_len = 9, .single_slot_id = 0, .is_batched_slots = 0 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, h_ple, 0, 0);
    c.q4_metal_set_buf(ctx, g_ple, 0, 1);
    c.q4_metal_set_buf(ctx, ng_ple, 0, 2);
    c.q4_metal_set_buf(ctx, cw_ple, 0, 3);
    c.q4_metal_set_buf(ctx, st_ple, 0, 4);
    c.q4_metal_set_buf(ctx, sl_ple, 0, 5);
    c.q4_metal_set_bytes(ctx, &p_pc, @sizeOf(c.Q4PleConvParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_pconv, 1, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    var ple_err: f32 = 0;
    for (0..C) |ch| {
        const w0 = bf16ToF32(cwp[ch * 4 + 0]);
        const w1 = bf16ToF32(cwp[ch * 4 + 1]);
        const w2 = bf16ToF32(cwp[ch * 4 + 2]);
        const w3 = bf16ToF32(cwp[ch * 4 + 3]);
        for (0..T) |t| {
            const x0 = if (t >= 9) bf16ToF32(ngp[(t - 9) * C + ch]) else 0.0;
            const x1 = if (t >= 6) bf16ToF32(ngp[(t - 6) * C + ch]) else 0.0;
            const x2 = if (t >= 3) bf16ToF32(ngp[(t - 3) * C + ch]) else 0.0;
            const x3 = bf16ToF32(ngp[t * C + ch]);
            const ref = h_orig[t * C + ch] + bf16ToF32(gp[t * C + ch]) + siluF32(w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3);
            const got = bf16ToF32(hp[t * C + ch]);
            const err = @abs(got - ref);
            if (err > ple_err) ple_err = err;
        }
    }
    try std.testing.expect(ple_err < 0.02);
}

test "GPU vs CPU oracle: MoE Q4 W13 SwiGLU + W2 weighted reduction + shared_expert_gate" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_w13 = c.q4_metal_get_kernel(ctx, "q4_moe_w13_act");
    const k_w2 = c.q4_metal_get_kernel(ctx, "q4_moe_w2_reduce");
    const k_sh = c.q4_metal_get_kernel(ctx, "q4_shared_gate_add");
    try std.testing.expect(k_w13 >= 0 and k_w2 >= 0 and k_sh >= 0);

    const rows: usize = 2;
    const H: usize = 256;
    const I: usize = 64;
    const E: usize = 4;
    const K_TOP: usize = 2;

    const x_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const idx_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_buf);
    const rw_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rw_buf);
    const w13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w13_buf);
    const sc13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sc13_buf);
    const bi13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bi13_buf);
    const act_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * I * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(act_buf);
    const w2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w2_buf);
    const sc2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sc2_buf);
    const bi2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bi2_buf);
    const out_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_buf);
    const sh_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sh_buf);
    const shg_buf = c.q4_metal_alloc_shared(ctx, rows * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(shg_buf);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    const idxp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_buf).?));
    const rwp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_buf).?));
    const w13p: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w13_buf).?);
    const sc13p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc13_buf).?));
    const bi13p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi13_buf).?));
    const w2p: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w2_buf).?);
    const sc2p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc2_buf).?));
    const bi2p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi2_buf).?));
    const shp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sh_buf).?));
    const shgp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(shg_buf).?));

    for (0..rows * H) |i| {
        xp[i] = f32ToBf16(deterministicVal(i + 5));
        shp[i] = f32ToBf16(deterministicVal(i + 505));
    }
    idxp[0] = 2;
    idxp[1] = 0;
    idxp[2] = 3;
    idxp[3] = 1;
    rwp[0] = 0.6;
    rwp[1] = 0.4;
    rwp[2] = 0.7;
    rwp[3] = 0.3;
    shgp[0] = f32ToBf16(0.8);
    shgp[1] = f32ToBf16(-0.5);

    @memset(w13p[0 .. E * 2 * I * (H / 2)], 0);
    @memset(w2p[0 .. E * H * (I / 2)], 0);
    const w13_ref = try alloc.alloc(f32, E * 2 * I * H);
    defer alloc.free(w13_ref);
    const w2_ref = try alloc.alloc(f32, E * H * I);
    defer alloc.free(w2_ref);

    for (0..E * 2 * I) |r| {
        for (0..H / 64) |g| {
            const sch = f32ToBf16(0.05);
            const bih = f32ToBf16(-0.35);
            sc13p[r * (H / 64) + g] = sch;
            bi13p[r * (H / 64) + g] = bih;
            for (0..64) |j| {
                const k = g * 64 + j;
                const q: u8 = @intCast((r * 7 + k * 3) & 0xF);
                w13_ref[r * H + k] = @as(f32, @floatFromInt(q)) * bf16ToF32(sch) + bf16ToF32(bih);
                const bi = r * (H / 2) + (k / 2);
                if ((k & 1) == 0) w13p[bi] |= q else w13p[bi] |= (q << 4);
            }
        }
    }
    for (0..E * H) |r| {
        const sch = f32ToBf16(0.04);
        const bih = f32ToBf16(-0.28);
        sc2p[r] = sch;
        bi2p[r] = bih;
        for (0..I) |k| {
            const q: u8 = @intCast((r * 5 + k * 11) & 0xF);
            w2_ref[r * I + k] = @as(f32, @floatFromInt(q)) * bf16ToF32(sch) + bf16ToF32(bih);
            const bi = r * (I / 2) + (k / 2);
            if ((k & 1) == 0) w2p[bi] |= q else w2p[bi] |= (q << 4);
        }
    }

    const pm = c.Q4MoeParams{ .rows = rows, .hidden_size = H, .inter_size = I, .n_experts = E, .top_k = K_TOP, .mode = 5, .group_size = 64 };
    const psh = c.Q4SharedGateAddParams{ .rows = rows, .hidden_size = H };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 1);
    c.q4_metal_set_buf(ctx, w13_buf, 0, 2);
    c.q4_metal_set_buf(ctx, sc13_buf, 0, 3);
    c.q4_metal_set_buf(ctx, bi13_buf, 0, 4);
    c.q4_metal_set_buf(ctx, act_buf, 0, 5);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_w13, I / 4, rows * K_TOP, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, act_buf, 0, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 1);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, w2_buf, 0, 3);
    c.q4_metal_set_buf(ctx, sc2_buf, 0, 4);
    c.q4_metal_set_buf(ctx, bi2_buf, 0, 5);
    c.q4_metal_set_buf(ctx, out_buf, 0, 6);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_w2, H / 4, rows, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, out_buf, 0, 0);
    c.q4_metal_set_buf(ctx, sh_buf, 0, 1);
    c.q4_metal_set_buf(ctx, shg_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &psh, @sizeOf(c.Q4SharedGateAddParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_sh, rows, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const outp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_buf).?));
    var max_err: f32 = 0;
    for (0..rows) |r| {
        const sg = sigmoidF32(bf16ToF32(shgp[r]));
        for (0..H) |d| {
            var acc: f32 = 0;
            for (0..K_TOP) |k| {
                const e = idxp[r * K_TOP + k];
                const rw = rwp[r * K_TOP + k];
                var e_out: f32 = 0;
                for (0..I) |i| {
                    var gv: f32 = 0;
                    var uv: f32 = 0;
                    for (0..H) |h| {
                        const xv = bf16ToF32(xp[r * H + h]);
                        gv += xv * w13_ref[(e * 2 * I + i) * H + h];
                        uv += xv * w13_ref[(e * 2 * I + I + i) * H + h];
                    }
                    const act_v = bf16ToF32(f32ToBf16(siluF32(gv) * uv));
                    e_out += act_v * w2_ref[(e * H + d) * I + i];
                }
                acc += rw * e_out;
            }
            const ref = acc + sg * bf16ToF32(shp[r * H + d]);
            const got = bf16ToF32(outp[r * H + d]);
            const err = @abs(got - ref) / @max(@abs(ref), 1.0);
            if (err > max_err) max_err = err;
        }
    }
    try std.testing.expect(max_err < 0.02);
}

test "GPU vs GPU parity: Token-Sorted Exact-Factored NAX MoE (M=45) vs decode MoE" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_w13_dec = c.q4_metal_get_kernel(ctx, "q4_moe_w13_act");
    const k_w2_dec = c.q4_metal_get_kernel(ctx, "q4_moe_w2_reduce");
    const k_build = c.q4_metal_get_kernel(ctx, "q4_moe_build_tiles");
    const k_w13_nax = c.q4_metal_get_kernel(ctx, "q4_moe_w13_nax");
    const k_w2_nax = c.q4_metal_get_kernel(ctx, "q4_moe_w2_nax");
    const k_sum_k = c.q4_metal_get_kernel(ctx, "q4_moe_sum_k");
    try std.testing.expect(k_w13_dec >= 0 and k_w2_dec >= 0 and k_build >= 0 and k_w13_nax >= 0 and k_w2_nax >= 0 and k_sum_k >= 0);

    const rows: usize = 45;
    const H: usize = 256;
    const I: usize = 64;
    const E: usize = 16;
    const K_TOP: usize = 4;
    const max_tiles: usize = 64;

    const x_buf = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const idx_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_buf);
    const rw_buf = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rw_buf);
    const w13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w13_buf);
    const sc13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sc13_buf);
    const bi13_buf = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bi13_buf);
    const w2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w2_buf);
    const sc2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sc2_buf);
    const bi2_buf = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bi2_buf);

    const act_dec = c.q4_metal_alloc_shared(ctx, rows * K_TOP * I * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(act_dec);
    const out_dec = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_dec);

    const sorted_rk = c.q4_metal_alloc_shared(ctx, rows * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sorted_rk);
    const tiles_buf = c.q4_metal_alloc_shared(ctx, max_tiles * @sizeOf(c.Q4MoeTileDesc)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(tiles_buf);
    const tcnt_buf = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(tcnt_buf);
    const act_sorted = c.q4_metal_alloc_shared(ctx, rows * K_TOP * I * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(act_sorted);
    const partial_out = c.q4_metal_alloc_shared(ctx, rows * K_TOP * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(partial_out);
    const out_nax = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_nax);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    const idxp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_buf).?));
    const rwp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_buf).?));
    const w13p: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w13_buf).?);
    const sc13p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc13_buf).?));
    const bi13p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi13_buf).?));
    const w2p: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w2_buf).?);
    const sc2p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc2_buf).?));
    const bi2p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi2_buf).?));

    for (0..rows * H) |i| xp[i] = f32ToBf16(deterministicVal(i + 13));
    for (0..rows) |r| {
        for (0..K_TOP) |k| {
            // Make expert 0 hot (>32 tokens!) to exercise multi-tile splitting!
            idxp[r * K_TOP + k] = if (k == 0) 0 else @intCast((r * 3 + k * 5) % E);
            rwp[r * K_TOP + k] = 0.25;
        }
    }
    for (0..E * 2 * I * (H / 2)) |i| w13p[i] = @intCast((i * 37 + 11) & 0xFF);
    for (0..E * 2 * I * (H / 64)) |i| {
        sc13p[i] = f32ToBf16(0.03);
        bi13p[i] = f32ToBf16(-0.21);
    }
    for (0..E * H * (I / 2)) |i| w2p[i] = @intCast((i * 53 + 7) & 0xFF);
    for (0..E * H * (I / 64)) |i| {
        sc2p[i] = f32ToBf16(0.04);
        bi2p[i] = f32ToBf16(-0.28);
    }

    const pm = c.Q4MoeParams{ .rows = rows, .hidden_size = H, .inter_size = I, .n_experts = E, .top_k = K_TOP, .mode = 5, .group_size = 64 };
    const ps = c.Q4MoeSortParams{ .rows = rows, .top_k = K_TOP, .n_experts = E, .max_tiles = max_tiles };

    // Reference: decode MoE
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 1);
    c.q4_metal_set_buf(ctx, w13_buf, 0, 2);
    c.q4_metal_set_buf(ctx, sc13_buf, 0, 3);
    c.q4_metal_set_buf(ctx, bi13_buf, 0, 4);
    c.q4_metal_set_buf(ctx, act_dec, 0, 5);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_w13_dec, I / 4, rows * K_TOP, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, act_dec, 0, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 1);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, w2_buf, 0, 3);
    c.q4_metal_set_buf(ctx, sc2_buf, 0, 4);
    c.q4_metal_set_buf(ctx, bi2_buf, 0, 5);
    c.q4_metal_set_buf(ctx, out_dec, 0, 6);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_w2_dec, H / 4, rows, 1, 128, 1, 1);

    // Accelerated: Zero-`As` Double-Buffered BM=32/64 NAX MoE + hoisted xsum + moe_gather_x!
    const k_xs = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
    const k_gx = c.q4_metal_get_kernel(ctx, "q4_moe_gather_x");
    try std.testing.expect(k_xs >= 0 and k_gx >= 0);
    const xs_x = c.q4_metal_alloc_shared(ctx, rows * (H / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xs_x);
    const xs_x_sorted = c.q4_metal_alloc_shared(ctx, rows * K_TOP * (H / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xs_x_sorted);
    const xs_a = c.q4_metal_alloc_shared(ctx, rows * K_TOP * (I / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xs_a);

    const pxx = c.Q4XsumParams{ .rows = rows, .K = H };
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, xs_x, 0, 1);
    c.q4_metal_set_bytes(ctx, &pxx, @sizeOf(c.Q4XsumParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((H / 64) + 15) / 16, rows, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, idx_buf, 0, 0);
    c.q4_metal_set_buf(ctx, sorted_rk, 0, 1);
    c.q4_metal_set_buf(ctx, tiles_buf, 0, 2);
    c.q4_metal_set_buf(ctx, tcnt_buf, 0, 3);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4MoeSortParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_build, 1, 1, 1, 256, 1, 1);

    // Pre-gather x & xsum into contiguous partial_out (aliased as x_sorted) & xs_x_sorted!
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, xs_x, 0, 1);
    c.q4_metal_set_buf(ctx, sorted_rk, 0, 2);
    c.q4_metal_set_buf(ctx, partial_out, 0, 3);
    c.q4_metal_set_buf(ctx, xs_x_sorted, 0, 4);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_gx, rows * K_TOP, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, partial_out, 0, 0);
    c.q4_metal_set_buf(ctx, sorted_rk, 0, 1);
    c.q4_metal_set_buf(ctx, tiles_buf, 0, 2);
    c.q4_metal_set_buf(ctx, tcnt_buf, 0, 3);
    c.q4_metal_set_buf(ctx, w13_buf, 0, 4);
    c.q4_metal_set_buf(ctx, sc13_buf, 0, 5);
    c.q4_metal_set_buf(ctx, bi13_buf, 0, 6);
    c.q4_metal_set_buf(ctx, act_sorted, 0, 7);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 8);
    c.q4_metal_set_buf(ctx, xs_x_sorted, 0, 9);
    c.q4_metal_dispatch_threadgroups(ctx, k_w13_nax, I / 32, max_tiles, 1, 128, 1, 1);

    const pxa = c.Q4XsumParams{ .rows = rows * K_TOP, .K = I };
    c.q4_metal_set_buf(ctx, act_sorted, 0, 0);
    c.q4_metal_set_buf(ctx, xs_a, 0, 1);
    c.q4_metal_set_bytes(ctx, &pxa, @sizeOf(c.Q4XsumParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((I / 64) + 15) / 16, rows * K_TOP, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, act_sorted, 0, 0);
    c.q4_metal_set_buf(ctx, sorted_rk, 0, 1);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, tiles_buf, 0, 3);
    c.q4_metal_set_buf(ctx, tcnt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, w2_buf, 0, 5);
    c.q4_metal_set_buf(ctx, sc2_buf, 0, 6);
    c.q4_metal_set_buf(ctx, bi2_buf, 0, 7);
    c.q4_metal_set_buf(ctx, partial_out, 0, 8);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 9);
    c.q4_metal_set_buf(ctx, xs_a, 0, 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_w2_nax, H / 64, max_tiles, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, partial_out, 0, 0);
    c.q4_metal_set_buf(ctx, out_nax, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_sum_k, rows, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const p_dec: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_dec).?));
    const p_nax: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_nax).?));
    var max_rel: f32 = 0;
    for (0..rows * H) |i| {
        const a = bf16ToF32(p_dec[i]);
        const b = bf16ToF32(p_nax[i]);
        const rel = @abs(a - b) / @max(@abs(a), 1.0);
        if (rel > max_rel) max_rel = rel;
    }
    try std.testing.expect(max_rel < 0.02);

    // Also verify Distinct-Expert Map + Weight-Sharing W13 + Slot-Parallel W2 (`M = 16`)!
    const k_dmap = c.q4_metal_get_kernel(ctx, "q4_moe_decode_map");
    const k_dw13 = c.q4_metal_get_kernel(ctx, "q4_moe_w13_decode_shared");
    const k_dw2 = c.q4_metal_get_kernel(ctx, "q4_moe_w2_slot_shared");
    try std.testing.expect(k_dmap >= 0 and k_dw13 >= 0 and k_dw2 >= 0);

    const dmap_buf = c.q4_metal_alloc_shared(ctx, @sizeOf(c.Q4DecodeExpertMap)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(dmap_buf);
    const out_sh = c.q4_metal_alloc_shared(ctx, 16 * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_sh);
    const pm16 = c.Q4MoeParams{ .rows = 16, .hidden_size = H, .inter_size = I, .n_experts = E, .top_k = K_TOP, .mode = 5, .group_size = 64 };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, idx_buf, 0, 0);
    c.q4_metal_set_buf(ctx, dmap_buf, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm16, @sizeOf(c.Q4MoeParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_dmap, 1, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, dmap_buf, 0, 1);
    c.q4_metal_set_buf(ctx, w13_buf, 0, 2);
    c.q4_metal_set_buf(ctx, sc13_buf, 0, 3);
    c.q4_metal_set_buf(ctx, bi13_buf, 0, 4);
    c.q4_metal_set_buf(ctx, act_sorted, 0, 5);
    c.q4_metal_set_bytes(ctx, &pm16, @sizeOf(c.Q4MoeParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_dw13, I / 4, 16 * K_TOP, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, act_sorted, 0, 0);
    c.q4_metal_set_buf(ctx, dmap_buf, 0, 1);
    c.q4_metal_set_buf(ctx, rw_buf, 0, 2);
    c.q4_metal_set_buf(ctx, w2_buf, 0, 3);
    c.q4_metal_set_buf(ctx, sc2_buf, 0, 4);
    c.q4_metal_set_buf(ctx, bi2_buf, 0, 5);
    c.q4_metal_set_buf(ctx, partial_out, 0, 6);
    c.q4_metal_set_bytes(ctx, &pm16, @sizeOf(c.Q4MoeParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_dw2, H / 16, 16 * K_TOP, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, partial_out, 0, 0);
    c.q4_metal_set_buf(ctx, out_sh, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm16, @sizeOf(c.Q4MoeParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_sum_k, 16, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const p_sh: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_sh).?));
    var max_rel_sh: f32 = 0;
    for (0..16 * H) |i| {
        const a = bf16ToF32(p_dec[i]);
        const b = bf16ToF32(p_sh[i]);
        const rel = @abs(a - b) / @max(@abs(a), 1.0);
        if (rel > max_rel_sh) max_rel_sh = rel;
    }
    try std.testing.expect(max_rel_sh < 0.02);
}

test "GPU vs GPU parity: Chunkwise WY GDN Prefill (BT=32, T=73) vs Sequential FP32 GDN" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_seq = c.q4_metal_get_kernel(ctx, "q4_gdn_step");
    const k_wy = c.q4_metal_get_kernel(ctx, "q4_gdn_chunk_wy");
    try std.testing.expect(k_seq >= 0 and k_wy >= 0);

    const T: usize = 73; // 2 full 32-token chunks + 9-token tail
    const n_k: usize = 16;
    const n_v: usize = 32;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv_dim: usize = 2 * n_k * dk + n_v * dv;

    const cout_buf = c.q4_metal_alloc_shared(ctx, T * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cout_buf);
    const a_buf = c.q4_metal_alloc_shared(ctx, T * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(a_buf);
    const b_buf = c.q4_metal_alloc_shared(ctx, T * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(b_buf);
    const alog_buf = c.q4_metal_alloc_shared(ctx, n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(alog_buf);
    const dt_buf = c.q4_metal_alloc_shared(ctx, n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(dt_buf);
    const ssm_seq = c.q4_metal_alloc_shared(ctx, n_v * dv * dk * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_seq);
    const ssm_wy = c.q4_metal_alloc_shared(ctx, n_v * dv * dk * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_wy);
    const y_seq = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_seq);
    const y_wy = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_wy);
    const sl_buf = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_buf);

    // Seed identical non-zero initial state S0 to also test state carryover across chunks!
    const st_s: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_seq).?));
    const st_w: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_wy).?));
    for (0..n_v * dv * dk) |i| {
        const v = deterministicVal(i + 1000) * 0.1;
        st_s[i] = v;
        st_w[i] = v;
    }

    const cp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cout_buf).?));
    const ap: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(a_buf).?));
    const bp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(b_buf).?));
    const alp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(alog_buf).?));
    const dtp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(dt_buf).?));
    for (0..T * conv_dim) |i| cp[i] = f32ToBf16(deterministicVal(i + 77));
    for (0..T * n_v) |i| {
        ap[i] = f32ToBf16(deterministicVal(i + 301));
        bp[i] = f32ToBf16(deterministicVal(i + 601));
    }
    for (0..n_v) |i| {
        alp[i] = f32ToBf16(-2.0 + 0.5 * deterministicVal(i + 19));
        dtp[i] = f32ToBf16(-1.0 + 0.5 * deterministicVal(i + 47));
    }

    const ps = c.Q4GdnStepParams{
        .n_tokens = T,
        .n_k = n_k,
        .n_v = n_v,
        .dk = dk,
        .dv = dv,
        .single_slot_id = 0,
        .is_batched_slots = 0,
        .q_inv_scale = 1.0 / @sqrt(128.0),
    };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, cout_buf, 0, 0);
    c.q4_metal_set_buf(ctx, a_buf, 0, 1);
    c.q4_metal_set_buf(ctx, b_buf, 0, 2);
    c.q4_metal_set_buf(ctx, alog_buf, 0, 3);
    c.q4_metal_set_buf(ctx, dt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, ssm_seq, 0, 5);
    c.q4_metal_set_buf(ctx, y_seq, 0, 6);
    c.q4_metal_set_buf(ctx, sl_buf, 0, 7);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_seq, n_v, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, cout_buf, 0, 0);
    c.q4_metal_set_buf(ctx, a_buf, 0, 1);
    c.q4_metal_set_buf(ctx, b_buf, 0, 2);
    c.q4_metal_set_buf(ctx, alog_buf, 0, 3);
    c.q4_metal_set_buf(ctx, dt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, ssm_wy, 0, 5);
    c.q4_metal_set_buf(ctx, y_wy, 0, 6);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4GdnStepParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_wy, n_v, 1, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const ys_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_seq).?));
    const yw_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_wy).?));
    var max_y_err: f32 = 0;
    for (0..T * n_v * dv) |i| {
        const e = @abs(bf16ToF32(ys_p[i]) - bf16ToF32(yw_p[i]));
        if (e > max_y_err) max_y_err = e;
    }
    var max_s_err: f32 = 0;
    for (0..n_v * dv * dk) |i| {
        const e = @abs(st_s[i] - st_w[i]);
        if (e > max_s_err) max_s_err = e;
    }
    try std.testing.expect(max_y_err < 0.02);
    try std.testing.expect(max_s_err < 0.02);

    // Also verify 2-Pass Full-GPU Metal 4.0 NAX Chunkwise WY GDN (`q4_gdn_chunk_prep` + `q4_gdn_chunk_state_out`)!
    const k_prep = c.q4_metal_get_kernel(ctx, "q4_gdn_chunk_prep");
    const k_stout = c.q4_metal_get_kernel(ctx, "q4_gdn_chunk_state_out");
    try std.testing.expect(k_prep >= 0 and k_stout >= 0);

    const num_chunks: u32 = (T + 31) / 32;
    const T_pad: usize = @as(usize, num_chunks) * 32;
    const wy_q = c.q4_metal_alloc_shared(ctx, T_pad * n_k * dk * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_q);
    const wy_k = c.q4_metal_alloc_shared(ctx, T_pad * n_k * dk * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_k);
    const wy_w = c.q4_metal_alloc_shared(ctx, T_pad * n_v * dk * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_w);
    const wy_u = c.q4_metal_alloc_shared(ctx, T_pad * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_u);
    const wy_p = c.q4_metal_alloc_shared(ctx, T_pad * n_v * 32 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_p);
    const wy_g = c.q4_metal_alloc_shared(ctx, T_pad * n_v * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wy_g);
    const ssm_nax = c.q4_metal_alloc_shared(ctx, n_v * dv * dk * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_nax);
    const y_nax = c.q4_metal_alloc_shared(ctx, T * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_nax);
    const st_n: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_nax).?));
    for (0..n_v * dv * dk) |i| st_n[i] = deterministicVal(i + 1000) * 0.1;

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, cout_buf, 0, 0);
    c.q4_metal_set_buf(ctx, a_buf, 0, 1);
    c.q4_metal_set_buf(ctx, b_buf, 0, 2);
    c.q4_metal_set_buf(ctx, alog_buf, 0, 3);
    c.q4_metal_set_buf(ctx, dt_buf, 0, 4);
    c.q4_metal_set_buf(ctx, wy_q, 0, 5);
    c.q4_metal_set_buf(ctx, wy_k, 0, 6);
    c.q4_metal_set_buf(ctx, wy_w, 0, 7);
    c.q4_metal_set_buf(ctx, wy_u, 0, 8);
    c.q4_metal_set_buf(ctx, wy_p, 0, 9);
    c.q4_metal_set_buf(ctx, wy_g, 0, 10);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4GdnStepParams), 11);
    c.q4_metal_dispatch_threadgroups(ctx, k_prep, n_v, num_chunks, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, wy_q, 0, 0);
    c.q4_metal_set_buf(ctx, wy_k, 0, 1);
    c.q4_metal_set_buf(ctx, wy_w, 0, 2);
    c.q4_metal_set_buf(ctx, wy_u, 0, 3);
    c.q4_metal_set_buf(ctx, wy_p, 0, 4);
    c.q4_metal_set_buf(ctx, wy_g, 0, 5);
    c.q4_metal_set_buf(ctx, ssm_nax, 0, 6);
    c.q4_metal_set_buf(ctx, y_nax, 0, 7);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_stout, n_v, dv / 16, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const yn_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_nax).?));
    var max_yn_err: f32 = 0;
    for (0..T * n_v * dv) |i| {
        const e = @abs(bf16ToF32(ys_p[i]) - bf16ToF32(yn_p[i]));
        if (e > max_yn_err) max_yn_err = e;
    }
    var max_sn_err: f32 = 0;
    for (0..n_v * dv * dk) |i| {
        const e = @abs(st_s[i] - st_n[i]);
        if (e > max_sn_err) max_sn_err = e;
    }
    try std.testing.expect(max_yn_err < 0.02);
    try std.testing.expect(max_sn_err < 0.02);
}

test "GPU vs GPU parity: Parallel MoE Router + Two-Level Argmax" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_route_ref = c.q4_metal_get_kernel(ctx, "q4_moe_route");
    const k_rl = c.q4_metal_get_kernel(ctx, "q4_moe_route_logits");
    const k_rln = c.q4_metal_get_kernel(ctx, "q4_moe_route_logits_nax");
    const k_rs = c.q4_metal_get_kernel(ctx, "q4_moe_route_select");
    const k_arg1 = c.q4_metal_get_kernel(ctx, "q4_argmax_stage1");
    const k_arg2 = c.q4_metal_get_kernel(ctx, "q4_argmax_stage2");
    try std.testing.expect(k_route_ref >= 0 and k_rl >= 0 and k_rln >= 0 and k_rs >= 0 and k_arg1 >= 0 and k_arg2 >= 0);

    // 1. Router parity for M=1, M=4, and M=37 (NAX)
    const H: usize = 2048;
    const E: usize = 256;
    const K_TOP: usize = 8;
    const max_m: usize = 37;
    const x_buf = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const rw_buf = c.q4_metal_alloc_shared(ctx, E * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rw_buf);
    const logits_buf = c.q4_metal_alloc_shared(ctx, max_m * E * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(logits_buf);
    const idx_ref = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_ref);
    const w_ref = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w_ref);
    const idx_got = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_got);
    const w_got = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w_got);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    const rwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_buf).?));
    for (0..max_m * H) |i| xp[i] = f32ToBf16(deterministicVal(i + 5));
    for (0..E * H) |i| rwp[i] = f32ToBf16(deterministicVal(i + 97) * 0.1);

    for ([_]u32{ 1, 4, 37 }) |M| {
        const pr = c.Q4MoeRouteParams{ .rows = M, .hidden_size = H, .n_experts = E, .top_k = K_TOP };
        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, x_buf, 0, 0);
        c.q4_metal_set_buf(ctx, rw_buf, 0, 1);
        c.q4_metal_set_buf(ctx, idx_ref, 0, 2);
        c.q4_metal_set_buf(ctx, w_ref, 0, 3);
        c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 4);
        c.q4_metal_dispatch_threadgroups(ctx, k_route_ref, M, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, x_buf, 0, 0);
        c.q4_metal_set_buf(ctx, rw_buf, 0, 1);
        c.q4_metal_set_buf(ctx, logits_buf, 0, 2);
        c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 3);
        if (M <= 8) {
            c.q4_metal_dispatch_threadgroups(ctx, k_rl, E / 4, 1, 1, 128, 1, 1);
        } else {
            c.q4_metal_dispatch_threadgroups(ctx, k_rln, E / 32, (M + 31) / 32, 1, 128, 1, 1);
        }
        c.q4_metal_set_buf(ctx, logits_buf, 0, 0);
        c.q4_metal_set_buf(ctx, idx_got, 0, 1);
        c.q4_metal_set_buf(ctx, w_got, 0, 2);
        c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_rs, M, 1, 1, 256, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const ir: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_ref).?));
        const ig: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_got).?));
        const wr: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_ref).?));
        const wg: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_got).?));
        for (0..M * K_TOP) |i| {
            try std.testing.expectEqual(ir[i], ig[i]);
            try std.testing.expect(@abs(wr[i] - wg[i]) < 1e-4);
        }
    }

    // 2. Two-Level Parallel Argmax with exact tie-break (lowest token ID wins!)
    const V: usize = 248_320;
    const rows: usize = 3;
    const v_buf = c.q4_metal_alloc_shared(ctx, rows * V * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(v_buf);
    const pv_buf = c.q4_metal_alloc_shared(ctx, rows * 256 * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pv_buf);
    const pi_buf = c.q4_metal_alloc_shared(ctx, rows * 256 * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pi_buf);
    const out_buf = c.q4_metal_alloc_shared(ctx, rows * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_buf);

    const vp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(v_buf).?));
    @memset(vp[0 .. rows * V], f32ToBf16(-5.0));
    vp[0 * V + 123_456] = f32ToBf16(12.5);
    vp[0 * V + 200_000] = f32ToBf16(12.5); // tie -> 123_456 must win!
    vp[1 * V + 0] = f32ToBf16(3.25);
    vp[2 * V + (V - 1)] = f32ToBf16(99.0);

    const pa = c.Q4ArgmaxParams{ .rows = rows, .vocab_size = V };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, v_buf, 0, 0);
    c.q4_metal_set_buf(ctx, pv_buf, 0, 1);
    c.q4_metal_set_buf(ctx, pi_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4ArgmaxParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_arg1, 256, rows, 1, 256, 1, 1);
    c.q4_metal_set_buf(ctx, pv_buf, 0, 0);
    c.q4_metal_set_buf(ctx, pi_buf, 0, 1);
    c.q4_metal_set_buf(ctx, out_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4ArgmaxParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_arg2, rows, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const op: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_buf).?));
    try std.testing.expectEqual(@as(u32, 123_456), op[0]);
    try std.testing.expectEqual(@as(u32, 0), op[1]);
    try std.testing.expectEqual(@as(u32, V - 1), op[2]);
}

test "GPU vs GPU parity: NAX FlashAttention QSA Prefill (M=73, pos0=16, paged) vs q4_qsa_attn_paged" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_ref = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_paged");
    const k_nax = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_prefill");
    try std.testing.expect(k_ref >= 0 and k_nax >= 0);

    const M: usize = 73; // 4 full 16-row tiles + 9-row tail!
    const pos0: usize = 16; // non-zero chunked prefill offset!
    const total_kv: usize = pos0 + M; // 89 tokens -> 6 KV blocks of 16
    const n_heads: usize = 16;
    const n_kv: usize = 2;
    const D: usize = 256;
    const blk_toks: usize = 16;
    const max_blks: usize = 8;

    const q_buf = c.q4_metal_alloc_shared(ctx, M * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_buf);
    const g_buf = c.q4_metal_alloc_shared(ctx, M * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_buf);
    const k_pool = c.q4_metal_alloc_shared(ctx, max_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(k_pool);
    const v_pool = c.q4_metal_alloc_shared(ctx, max_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(v_pool);
    const sl_buf = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_buf);
    const pos_buf = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_buf);
    const btbl_buf = c.q4_metal_alloc_shared(ctx, max_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_buf);
    const sel_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_b);
    const sel_c = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_c);
    const out_ref = c.q4_metal_alloc_shared(ctx, M * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_ref);
    const out_nax = c.q4_metal_alloc_shared(ctx, M * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_nax);

    const qp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(q_buf).?));
    const gp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(g_buf).?));
    const kp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(k_pool).?));
    const vp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(v_pool).?));
    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_buf).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_buf).?));
    const btp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_buf).?));
    const scp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_c).?));

    for (0..M * n_heads * D) |i| {
        qp[i] = f32ToBf16(deterministicVal(i + 17) * 1.5);
        gp[i] = f32ToBf16(deterministicVal(i + 89));
    }
    for (0..max_blks * n_kv * blk_toks * D) |i| {
        kp[i] = f32ToBf16(deterministicVal(i + 211) * 1.5);
        vp[i] = f32ToBf16(deterministicVal(i + 503));
    }
    // Non-contiguous physical KV block mapping to stress paged block_tables!
    const perm = [_]u32{ 5, 2, 7, 0, 4, 1, 6, 3 };
    for (0..max_blks) |b| btp[b] = perm[b];
    for (0..M) |r| {
        slp[r] = 0;
        posp[r] = @intCast(pos0 + r);
        scp[r] = 0;
    }
    _ = total_kv;

    const pa = c.Q4QsaAttnParams{
        .n_tokens = M,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .head_dim = D,
        .kv_block_tokens = blk_toks,
        .max_blocks_per_seq = max_blks,
        .compress_ratio = 64,
        .max_sel_blocks = 33,
        .token_budget = 2048,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .flags = 2, // dense_only fast path
    };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, g_buf, 0, 1);
    c.q4_metal_set_buf(ctx, k_pool, 0, 2);
    c.q4_metal_set_buf(ctx, v_pool, 0, 3);
    c.q4_metal_set_buf(ctx, sl_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_buf(ctx, sel_b, 0, 7);
    c.q4_metal_set_buf(ctx, sel_c, 0, 8);
    c.q4_metal_set_buf(ctx, out_ref, 0, 9);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4QsaAttnParams), 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_ref, n_heads, M, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, g_buf, 0, 1);
    c.q4_metal_set_buf(ctx, k_pool, 0, 2);
    c.q4_metal_set_buf(ctx, v_pool, 0, 3);
    c.q4_metal_set_buf(ctx, sl_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_buf(ctx, out_nax, 0, 7);
    c.q4_metal_set_bytes(ctx, &pa, @sizeOf(c.Q4QsaAttnParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_nax, n_heads, (M + 15) / 16, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const pr: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_ref).?));
    const pn: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_nax).?));
    var max_err: f32 = 0.0;
    for (0..M * n_heads * D) |i| {
        const e = @abs(bf16ToF32(pr[i]) - bf16ToF32(pn[i]));
        if (e > max_err) max_err = e;
    }
    try std.testing.expect(max_err < 0.02);

    // Also verify Wave 3B-1 Zero-SRAM 8:1 GQA Split-K QSA Decode (M=1 with num_splits=32 > kv_len AND M=4)!
    const k_sk = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_gqa8_splitk");
    const k_cb = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_combine");
    try std.testing.expect(k_sk >= 0 and k_cb >= 0);
    const sp_o = c.q4_metal_alloc_shared(ctx, 16 * n_heads * 32 * D * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sp_o);
    const sp_ml = c.q4_metal_alloc_shared(ctx, 16 * n_heads * 32 * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sp_ml);
    const out_sk = c.q4_metal_alloc_shared(ctx, 4 * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_sk);

    // M = 1 (pos = 16 -> kv_len = 17 < num_splits = 32, exercises empty splits!)
    var pa1 = pa;
    pa1.n_tokens = 1;
    pa1.flags = 2 | (32 << 8);
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, k_pool, 0, 1);
    c.q4_metal_set_buf(ctx, v_pool, 0, 2);
    c.q4_metal_set_buf(ctx, sl_buf, 0, 3);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 4);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 5);
    c.q4_metal_set_buf(ctx, sel_b, 0, 6);
    c.q4_metal_set_buf(ctx, sel_c, 0, 7);
    c.q4_metal_set_buf(ctx, sp_o, 0, 8);
    c.q4_metal_set_buf(ctx, sp_ml, 0, 9);
    c.q4_metal_set_bytes(ctx, &pa1, @sizeOf(c.Q4QsaAttnParams), 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_sk, n_kv, 32, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, sp_o, 0, 0);
    c.q4_metal_set_buf(ctx, sp_ml, 0, 1);
    c.q4_metal_set_buf(ctx, g_buf, 0, 2);
    c.q4_metal_set_buf(ctx, out_sk, 0, 3);
    c.q4_metal_set_bytes(ctx, &pa1, @sizeOf(c.Q4QsaAttnParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_cb, n_heads, 4, 1, 32, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const psk: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_sk).?));
    var max_sk_err: f32 = 0.0;
    for (0..n_heads * D) |i| {
        const v = bf16ToF32(psk[i]);
        try std.testing.expect(!std.math.isNan(v));
        const e = @abs(bf16ToF32(pr[i]) - v);
        if (e > max_sk_err) max_sk_err = e;
    }
    try std.testing.expect(max_sk_err < 0.02);
}

test "GPU vs GPU parity: Wave 3B-1 Zero-Barrier NAX M=16 + GDN Split4 + MoE M=1 Fused" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    // 1. q4_qmm_nax_m16 vs q4_qmm_decode on M=16, N=128, K=512 (Q8 gs=64)
    const k_dec = c.q4_metal_get_kernel(ctx, "q4_qmm_decode");
    const k_m16 = c.q4_metal_get_kernel(ctx, "q4_qmm_nax_m16");
    const k_xs = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
    try std.testing.expect(k_dec >= 0 and k_m16 >= 0 and k_xs >= 0);

    const M: usize = 16;
    const N: usize = 128;
    const K: usize = 512;
    const xb = c.q4_metal_alloc_shared(ctx, M * K * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xb);
    const wb = c.q4_metal_alloc_shared(ctx, N * K) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(wb);
    const scb = c.q4_metal_alloc_shared(ctx, N * (K / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(scb);
    const bib = c.q4_metal_alloc_shared(ctx, N * (K / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(bib);
    const xsb = c.q4_metal_alloc_shared(ctx, M * (K / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xsb);
    const y_ref = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_ref);
    const y_m16 = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_m16);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(xb).?));
    const wp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(wb).?);
    const scp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(scb).?));
    const bip: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bib).?));
    for (0..M * K) |i| xp[i] = f32ToBf16(deterministicVal(i + 31));
    for (0..N * K) |i| wp[i] = @intCast((i * 17 + 5) & 0xFF);
    for (0..N * (K / 64)) |i| {
        scp[i] = f32ToBf16(0.01);
        bip[i] = f32ToBf16(-1.28);
    }

    const pq = c.Q4QmmParams{ .M = M, .N = N, .K = K, .mode = 2, .group_size = 64 };
    const px = c.Q4XsumParams{ .rows = M, .K = K };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, xb, 0, 0);
    c.q4_metal_set_buf(ctx, wb, 0, 1);
    c.q4_metal_set_buf(ctx, scb, 0, 2);
    c.q4_metal_set_buf(ctx, bib, 0, 3);
    c.q4_metal_set_buf(ctx, y_ref, 0, 4);
    c.q4_metal_set_bytes(ctx, &pq, @sizeOf(c.Q4QmmParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_dec, N / 4, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, xb, 0, 0);
    c.q4_metal_set_buf(ctx, xsb, 0, 1);
    c.q4_metal_set_bytes(ctx, &px, @sizeOf(c.Q4XsumParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((K / 64) + 15) / 16, M, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, xb, 0, 0);
    c.q4_metal_set_buf(ctx, wb, 0, 1);
    c.q4_metal_set_buf(ctx, scb, 0, 2);
    c.q4_metal_set_buf(ctx, bib, 0, 3);
    c.q4_metal_set_buf(ctx, y_m16, 0, 4);
    c.q4_metal_set_bytes(ctx, &pq, @sizeOf(c.Q4QmmParams), 5);
    c.q4_metal_set_buf(ctx, xsb, 0, 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_m16, N / 16, 1, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const yr: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_ref).?));
    const ym: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_m16).?));
    var max_rel: f32 = 0.0;
    for (0..M * N) |i| {
        const a = bf16ToF32(yr[i]);
        const b = bf16ToF32(ym[i]);
        try std.testing.expect(!std.math.isNan(b));
        const r = @abs(a - b) / @max(@abs(a), 1.0);
        if (r > max_rel) max_rel = r;
    }
    try std.testing.expect(max_rel < 0.02);
}

test "GPU vs GPU parity: Fused q4_hc_inject_rms vs q4_hc_inject + q4_group_rms_norm_bf16" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_inj = c.q4_metal_get_kernel(ctx, "q4_hc_inject");
    const k_rms = c.q4_metal_get_kernel(ctx, "q4_group_rms_norm_bf16");
    const k_fused = c.q4_metal_get_kernel(ctx, "q4_hc_inject_rms");
    try std.testing.expect(k_inj >= 0 and k_rms >= 0 and k_fused >= 0);

    const H: usize = 2048;
    const HC: usize = 4;
    const DIM: usize = H * HC;
    const max_m: usize = 16;

    const h_ref = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_ref);
    const h_fus = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_fus);
    const sub_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sub_b);
    const inj_b = c.q4_metal_alloc_shared(ctx, max_m * HC * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(inj_b);
    const nw_b = c.q4_metal_alloc_shared(ctx, DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(nw_b);
    const n_ref = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(n_ref);
    const n_fus = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(n_fus);

    const hrp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_ref).?));
    const hfp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_fus).?));
    const sp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sub_b).?));
    const ip: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(inj_b).?));
    const wp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(nw_b).?));
    for (0..max_m * H) |i| sp[i] = f32ToBf16(deterministicVal(i + 17));
    for (0..max_m * HC) |i| ip[i] = 0.5 + 0.4 * deterministicVal(i + 83);
    for (0..DIM) |i| wp[i] = f32ToBf16(1.0 + 0.1 * deterministicVal(i + 41));

    for ([_]u32{ 1, 16 }) |M| {
        for (0..M * DIM) |i| {
            const v = f32ToBf16(deterministicVal(i + 101));
            hrp[i] = v;
            hfp[i] = v;
        }
        const pinj = c.Q4HcInjectParams{ .rows = M, .hidden_size = H, .hc_count = HC };
        const prms = c.Q4RmsNormParams{ .rows = M, .dim = DIM, .group_size = H, .eps = 1e-6 };

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, h_ref, 0, 0);
        c.q4_metal_set_buf(ctx, sub_b, 0, 1);
        c.q4_metal_set_buf(ctx, inj_b, 0, 2);
        c.q4_metal_set_bytes(ctx, &pinj, @sizeOf(c.Q4HcInjectParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_inj, M, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, h_ref, 0, 0);
        c.q4_metal_set_buf(ctx, nw_b, 0, 1);
        c.q4_metal_set_buf(ctx, n_ref, 0, 2);
        c.q4_metal_set_bytes(ctx, &prms, @sizeOf(c.Q4RmsNormParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_rms, HC, M, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, h_fus, 0, 0);
        c.q4_metal_set_buf(ctx, sub_b, 0, 1);
        c.q4_metal_set_buf(ctx, inj_b, 0, 2);
        c.q4_metal_set_buf(ctx, nw_b, 0, 3);
        c.q4_metal_set_buf(ctx, n_fus, 0, 4);
        c.q4_metal_set_bytes(ctx, &prms, @sizeOf(c.Q4RmsNormParams), 5);
        c.q4_metal_dispatch_threadgroups(ctx, k_fused, HC, M, 1, 256, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const nrp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(n_ref).?));
        const nfp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(n_fus).?));
        for (0..M * DIM) |i| {
            try std.testing.expectEqual(hrp[i], hfp[i]);
            const diff = @abs(bf16ToF32(nrp[i]) - bf16ToF32(nfp[i]));
            try std.testing.expect(diff < 0.01);
        }
    }
}

test "GPU parity: Milestone 3 GDN Verify + 1-Dispatch Replay Commit (commit_len=1..7) BIT-EXACT" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_ref = c.q4_metal_get_kernel(ctx, "q4_gdn_step");
    const k_ver = c.q4_metal_get_kernel(ctx, "q4_gdn_step_verify");
    const k_rep = c.q4_metal_get_kernel(ctx, "q4_gdn_replay_commit");
    try std.testing.expect(k_ref >= 0 and k_ver >= 0 and k_rep >= 0);

    const n_layers: usize = 2;
    const M: usize = 8;
    const n_k: usize = 16;
    const n_v: usize = 32;
    const dk: usize = 128;
    const dv: usize = 128;
    const conv_dim: usize = 2 * n_k * dk + n_v * dv; // 8192
    const ssm_layer_elems = n_v * dv * dk;

    const conv_b = c.q4_metal_alloc_shared(ctx, n_layers * M * conv_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(conv_b);
    const a_b = c.q4_metal_alloc_shared(ctx, n_layers * M * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(a_b);
    const b_b = c.q4_metal_alloc_shared(ctx, n_layers * M * n_v * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(b_b);
    const w_blob = c.q4_metal_alloc_shared(ctx, n_layers * 2 * 256) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w_blob);
    const offs_b = c.q4_metal_alloc_shared(ctx, n_layers * 2 * @sizeOf(u64)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(offs_b);

    const ssm_init = c.q4_metal_alloc_shared(ctx, n_layers * ssm_layer_elems * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_init);
    const ssm_ref = c.q4_metal_alloc_shared(ctx, n_layers * ssm_layer_elems * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_ref);
    const ssm_dst = c.q4_metal_alloc_shared(ctx, n_layers * ssm_layer_elems * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ssm_dst);

    const y_ref = c.q4_metal_alloc_shared(ctx, M * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_ref);
    const y_ver = c.q4_metal_alloc_shared(ctx, M * n_v * dv * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_ver);
    const sl_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    @memset(@as([*]u32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?)))[0..M], 0);

    const cp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(conv_b).?));
    const ap: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(a_b).?));
    const bp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(b_b).?));
    const wp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w_blob).?);
    const op: [*]u64 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(offs_b).?));
    const s0p: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_init).?));

    for (0..n_layers * M * conv_dim) |i| cp[i] = f32ToBf16(deterministicVal(i + 13));
    for (0..n_layers * M * n_v) |i| {
        ap[i] = f32ToBf16(0.2 * deterministicVal(i + 47));
        bp[i] = f32ToBf16(0.5 * deterministicVal(i + 91));
    }
    for (0..n_layers) |l| {
        const a_off: usize = (l * 2 + 0) * 256;
        const dt_off: usize = (l * 2 + 1) * 256;
        op[l * 2 + 0] = a_off;
        op[l * 2 + 1] = dt_off;
        const al: [*]u16 = @ptrCast(@alignCast(wp + a_off));
        const db: [*]u16 = @ptrCast(@alignCast(wp + dt_off));
        for (0..n_v) |h| {
            al[h] = f32ToBf16(-1.5 + 0.05 * @as(f32, @floatFromInt(h + l)));
            db[h] = f32ToBf16(-0.3 + 0.02 * @as(f32, @floatFromInt(h)));
        }
    }
    for (0..n_layers * ssm_layer_elems) |i| s0p[i] = 0.05 * deterministicVal(i + 7);

    // 1. Verify full M=8 output & final state match sequential q4_gdn_step bit-for-bit!
    const srp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_ref).?));
    const sdp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ssm_dst).?));
    @memcpy(srp[0 .. n_layers * ssm_layer_elems], s0p[0 .. n_layers * ssm_layer_elems]);

    const p_full = c.Q4GdnStepParams{
        .n_tokens = M,
        .n_k = n_k,
        .n_v = n_v,
        .dk = dk,
        .dv = dv,
        .single_slot_id = 0,
        .is_batched_slots = 0,
        .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk))),
    };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, conv_b, 0, 0);
    c.q4_metal_set_buf(ctx, a_b, 0, 1);
    c.q4_metal_set_buf(ctx, b_b, 0, 2);
    c.q4_metal_set_buf(ctx, w_blob, 0, 3);
    c.q4_metal_set_buf(ctx, w_blob, 256, 4);
    c.q4_metal_set_buf(ctx, ssm_ref, 0, 5);
    c.q4_metal_set_buf(ctx, y_ref, 0, 6);
    c.q4_metal_set_buf(ctx, sl_b, 0, 7);
    c.q4_metal_set_bytes(ctx, &p_full, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_ref, n_v, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, conv_b, 0, 0);
    c.q4_metal_set_buf(ctx, a_b, 0, 1);
    c.q4_metal_set_buf(ctx, b_b, 0, 2);
    c.q4_metal_set_buf(ctx, w_blob, 0, 3);
    c.q4_metal_set_buf(ctx, w_blob, 256, 4);
    c.q4_metal_set_buf(ctx, ssm_init, 0, 5);
    c.q4_metal_set_buf(ctx, ssm_dst, 0, 6);
    c.q4_metal_set_buf(ctx, y_ver, 0, 7);
    c.q4_metal_set_bytes(ctx, &p_full, @sizeOf(c.Q4GdnStepParams), 8);
    c.q4_metal_dispatch_threadgroups(ctx, k_ver, n_v, 4, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const yrp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_ref).?));
    const yvp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_ver).?));
    for (0..M * n_v * dv) |i| try std.testing.expectEqual(yrp[i], yvp[i]);
    for (0..ssm_layer_elems) |i| try std.testing.expectEqual(srp[i], sdp[i]);

    // 2. Verify 1-dispatch multi-layer replay commit matches sequential q4_gdn_step across ALL commit_len = 1..7!
    for (1..M) |clen| {
        @memcpy(srp[0 .. n_layers * ssm_layer_elems], s0p[0 .. n_layers * ssm_layer_elems]);
        const p_sub = c.Q4GdnStepParams{
            .n_tokens = @intCast(clen),
            .n_k = n_k,
            .n_v = n_v,
            .dk = dk,
            .dv = dv,
            .single_slot_id = 0,
            .is_batched_slots = 0,
            .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk))),
        };
        const p_rep = c.Q4GdnReplayParams{
            .n_layers = n_layers,
            .n_k = n_k,
            .n_v = n_v,
            .dk = dk,
            .dv = dv,
            .slot_id = 0,
            .max_slots = 1,
            .commit_len = @intCast(clen),
            .max_verify = M,
            .conv_dim = conv_dim,
            .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dk))),
        };
        c.q4_metal_begin(ctx, 0);
        for (0..n_layers) |l| {
            c.q4_metal_set_buf(ctx, conv_b, l * M * conv_dim * 2, 0);
            c.q4_metal_set_buf(ctx, a_b, l * M * n_v * 2, 1);
            c.q4_metal_set_buf(ctx, b_b, l * M * n_v * 2, 2);
            c.q4_metal_set_buf(ctx, w_blob, (l * 2 + 0) * 256, 3);
            c.q4_metal_set_buf(ctx, w_blob, (l * 2 + 1) * 256, 4);
            c.q4_metal_set_buf(ctx, ssm_ref, l * ssm_layer_elems * 4, 5);
            c.q4_metal_set_buf(ctx, y_ref, 0, 6);
            c.q4_metal_set_buf(ctx, sl_b, 0, 7);
            c.q4_metal_set_bytes(ctx, &p_sub, @sizeOf(c.Q4GdnStepParams), 8);
            c.q4_metal_dispatch_threadgroups(ctx, k_ref, n_v, 1, 1, 128, 1, 1);
        }
        c.q4_metal_set_buf(ctx, conv_b, 0, 0);
        c.q4_metal_set_buf(ctx, a_b, 0, 1);
        c.q4_metal_set_buf(ctx, b_b, 0, 2);
        c.q4_metal_set_buf(ctx, w_blob, 0, 3);
        c.q4_metal_set_buf(ctx, offs_b, 0, 4);
        c.q4_metal_set_buf(ctx, ssm_init, 0, 5);
        c.q4_metal_set_buf(ctx, ssm_dst, 0, 6);
        c.q4_metal_set_bytes(ctx, &p_rep, @sizeOf(c.Q4GdnReplayParams), 7);
        c.q4_metal_dispatch_threadgroups(ctx, k_rep, n_v, 4, n_layers, 128, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        for (0..n_layers * ssm_layer_elems) |i| {
            try std.testing.expectEqual(srp[i], sdp[i]);
        }
    }
}

test "GPU parity: Milestone 3 PLE & GDN Conv Verify + 1-Dispatch Rollback BIT-EXACT" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_ple_ref = c.q4_metal_get_kernel(ctx, "q4_ple_dilated_conv_add");
    const k_ple_ver = c.q4_metal_get_kernel(ctx, "q4_ple_dilated_conv_verify");
    const k_ple_rb = c.q4_metal_get_kernel(ctx, "q4_ple_conv_rollback");
    const k_gdn_ref = c.q4_metal_get_kernel(ctx, "q4_gdn_conv_silu");
    const k_gdn_ver = c.q4_metal_get_kernel(ctx, "q4_gdn_conv_silu_verify");
    const k_gdn_rb = c.q4_metal_get_kernel(ctx, "q4_gdn_conv_rollback_all");
    try std.testing.expect(k_ple_ref >= 0 and k_ple_ver >= 0 and k_ple_rb >= 0 and k_gdn_ref >= 0 and k_gdn_ver >= 0 and k_gdn_rb >= 0);

    const C: usize = 512;
    const M: usize = 8;
    const ple_sl: usize = 9;
    const gdn_sl: usize = 3;

    const h_ref = c.q4_metal_alloc_shared(ctx, M * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_ref);
    const h_ver = c.q4_metal_alloc_shared(ctx, M * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(h_ver);
    const gated = c.q4_metal_alloc_shared(ctx, M * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(gated);
    const x_tr = c.q4_metal_alloc_shared(ctx, M * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_tr);
    const cw = c.q4_metal_alloc_shared(ctx, C * 4 * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cw);
    const sl_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    @memset(@as([*]u32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?)))[0..M], 0);

    const ps_init = c.q4_metal_alloc_shared(ctx, ple_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ps_init);
    const ps_ref = c.q4_metal_alloc_shared(ctx, ple_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ps_ref);
    const ps_dst = c.q4_metal_alloc_shared(ctx, ple_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(ps_dst);

    const gs_init = c.q4_metal_alloc_shared(ctx, gdn_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(gs_init);
    const gs_ref = c.q4_metal_alloc_shared(ctx, gdn_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(gs_ref);
    const gs_dst = c.q4_metal_alloc_shared(ctx, gdn_sl * C * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(gs_dst);

    const hrp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_ref).?));
    const hvp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(h_ver).?));
    const gp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(gated).?));
    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_tr).?));
    const cwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cw).?));
    const psi: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ps_init).?));
    const psr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ps_ref).?));
    const psd: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(ps_dst).?));
    const gsi: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(gs_init).?));
    const gsr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(gs_ref).?));
    const gsd: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(gs_dst).?));

    for (0..M * C) |i| {
        const v = f32ToBf16(deterministicVal(i + 5));
        hrp[i] = v;
        hvp[i] = v;
        gp[i] = f32ToBf16(deterministicVal(i + 29));
        xp[i] = f32ToBf16(deterministicVal(i + 61));
    }
    for (0..C * 4) |i| cwp[i] = f32ToBf16(0.25 * deterministicVal(i + 11));
    for (0..ple_sl * C) |i| psi[i] = f32ToBf16(deterministicVal(i + 101));
    for (0..gdn_sl * C) |i| gsi[i] = f32ToBf16(deterministicVal(i + 203));

    // Check full M=8 verify parity + commit_len=1..7 rollback parity for BOTH PLE and GDN convs!
    @memcpy(psr[0 .. ple_sl * C], psi[0 .. ple_sl * C]);
    @memcpy(gsr[0 .. gdn_sl * C], gsi[0 .. gdn_sl * C]);
    const pp_full = c.Q4PleConvParams{ .n_tokens = M, .channels = C, .kernel_size = 4, .dilation = 3, .state_len = ple_sl, .single_slot_id = 0, .is_batched_slots = 0 };
    const pg_full = c.Q4GdnConvParams{ .n_tokens = M, .channels = C, .kernel_size = 4, .state_len = gdn_sl, .single_slot_id = 0, .is_batched_slots = 0 };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, h_ref, 0, 0);
    c.q4_metal_set_buf(ctx, gated, 0, 1);
    c.q4_metal_set_buf(ctx, x_tr, 0, 2);
    c.q4_metal_set_buf(ctx, cw, 0, 3);
    c.q4_metal_set_buf(ctx, ps_ref, 0, 4);
    c.q4_metal_set_buf(ctx, sl_b, 0, 5);
    c.q4_metal_set_bytes(ctx, &pp_full, @sizeOf(c.Q4PleConvParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_ple_ref, C / 256, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, h_ver, 0, 0);
    c.q4_metal_set_buf(ctx, gated, 0, 1);
    c.q4_metal_set_buf(ctx, x_tr, 0, 2);
    c.q4_metal_set_buf(ctx, cw, 0, 3);
    c.q4_metal_set_buf(ctx, ps_init, 0, 4);
    c.q4_metal_set_buf(ctx, ps_dst, 0, 5);
    c.q4_metal_set_bytes(ctx, &pp_full, @sizeOf(c.Q4PleConvParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_ple_ver, C / 256, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    try std.testing.expectEqualSlices(u16, hrp[0 .. M * C], hvp[0 .. M * C]);
    try std.testing.expectEqualSlices(u16, psr[0 .. ple_sl * C], psd[0 .. ple_sl * C]);

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_tr, 0, 0);
    c.q4_metal_set_buf(ctx, cw, 0, 1);
    c.q4_metal_set_buf(ctx, gs_ref, 0, 2);
    c.q4_metal_set_buf(ctx, h_ref, 0, 3);
    c.q4_metal_set_buf(ctx, sl_b, 0, 4);
    c.q4_metal_set_bytes(ctx, &pg_full, @sizeOf(c.Q4GdnConvParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_gdn_ref, C / 64, 1, 1, 64, 1, 1);

    c.q4_metal_set_buf(ctx, x_tr, 0, 0);
    c.q4_metal_set_buf(ctx, cw, 0, 1);
    c.q4_metal_set_buf(ctx, gs_init, 0, 2);
    c.q4_metal_set_buf(ctx, gs_dst, 0, 3);
    c.q4_metal_set_buf(ctx, h_ver, 0, 4);
    c.q4_metal_set_bytes(ctx, &pg_full, @sizeOf(c.Q4GdnConvParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_gdn_ver, C / 64, 1, 1, 64, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    try std.testing.expectEqualSlices(u16, hrp[0 .. M * C], hvp[0 .. M * C]);
    try std.testing.expectEqualSlices(u16, gsr[0 .. gdn_sl * C], gsd[0 .. gdn_sl * C]);

    for (1..M) |clen| {
        @memcpy(psr[0 .. ple_sl * C], psi[0 .. ple_sl * C]);
        @memcpy(gsr[0 .. gdn_sl * C], gsi[0 .. gdn_sl * C]);
        const pp_sub = c.Q4PleConvParams{ .n_tokens = @intCast(clen), .channels = C, .kernel_size = 4, .dilation = 3, .state_len = ple_sl, .single_slot_id = 0, .is_batched_slots = 0 };
        const prb = c.Q4PleRollbackParams{ .channels = C, .state_len = ple_sl, .slot_id = 0, .commit_len = @intCast(clen) };
        const pg_sub = c.Q4GdnConvParams{ .n_tokens = @intCast(clen), .channels = C, .kernel_size = 4, .state_len = gdn_sl, .single_slot_id = 0, .is_batched_slots = 0 };
        const grb = c.Q4GdnReplayParams{ .n_layers = 1, .n_k = 1, .n_v = 1, .dk = 128, .dv = 128, .slot_id = 0, .max_slots = 1, .commit_len = @intCast(clen), .max_verify = M, .conv_dim = C, .q_inv_scale = 1.0 };

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, h_ref, 0, 0);
        c.q4_metal_set_buf(ctx, gated, 0, 1);
        c.q4_metal_set_buf(ctx, x_tr, 0, 2);
        c.q4_metal_set_buf(ctx, cw, 0, 3);
        c.q4_metal_set_buf(ctx, ps_ref, 0, 4);
        c.q4_metal_set_buf(ctx, sl_b, 0, 5);
        c.q4_metal_set_bytes(ctx, &pp_sub, @sizeOf(c.Q4PleConvParams), 6);
        c.q4_metal_dispatch_threadgroups(ctx, k_ple_ref, C / 256, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, ps_init, 0, 0);
        c.q4_metal_set_buf(ctx, x_tr, 0, 1);
        c.q4_metal_set_buf(ctx, ps_dst, 0, 2);
        c.q4_metal_set_bytes(ctx, &prb, @sizeOf(c.Q4PleRollbackParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_ple_rb, C / 256, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, x_tr, 0, 0);
        c.q4_metal_set_buf(ctx, cw, 0, 1);
        c.q4_metal_set_buf(ctx, gs_ref, 0, 2);
        c.q4_metal_set_buf(ctx, h_ref, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_bytes(ctx, &pg_sub, @sizeOf(c.Q4GdnConvParams), 5);
        c.q4_metal_dispatch_threadgroups(ctx, k_gdn_ref, C / 64, 1, 1, 64, 1, 1);

        c.q4_metal_set_buf(ctx, gs_init, 0, 0);
        c.q4_metal_set_buf(ctx, x_tr, 0, 1);
        c.q4_metal_set_buf(ctx, gs_dst, 0, 2);
        c.q4_metal_set_bytes(ctx, &grb, @sizeOf(c.Q4GdnReplayParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_gdn_rb, C / 256, 1, 1, 256, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        try std.testing.expectEqualSlices(u16, psr[0 .. ple_sl * C], psd[0 .. ple_sl * C]);
        try std.testing.expectEqualSlices(u16, gsr[0 .. gdn_sl * C], gsd[0 .. gdn_sl * C]);
    }
}

test "GPU vs CPU parity: Milestone 3 DFlash2 Grouped Dynamic Causal Conv" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_dflash_conv_prepare");
    const k_fin = c.q4_metal_get_kernel(ctx, "q4_dflash_conv_finish_add_rms");
    try std.testing.expect(k_prep >= 0 and k_fin >= 0);

    const B: usize = 8;
    const H: usize = 2048;
    const G: usize = 128;
    const GS: usize = 16;

    const proj_b = c.q4_metal_alloc_shared(ctx, B * 4 * G * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(proj_b);
    const x_b = c.q4_metal_alloc_shared(ctx, B * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_b);
    const base0_b = c.q4_metal_alloc_shared(ctx, 2 * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(base0_b);
    const base1_b = c.q4_metal_alloc_shared(ctx, 2 * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(base1_b);
    const y_b = c.q4_metal_alloc_shared(ctx, B * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y_b);
    const d1_b = c.q4_metal_alloc_shared(ctx, B * 2 * G * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(d1_b);
    const res_b = c.q4_metal_alloc_shared(ctx, B * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(res_b);
    const nw_b = c.q4_metal_alloc_shared(ctx, H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(nw_b);
    const norm_b = c.q4_metal_alloc_shared(ctx, B * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(norm_b);

    const pp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(proj_b).?));
    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_b).?));
    const b0p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(base0_b).?));
    const b1p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(base1_b).?));
    const rp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(res_b).?));
    const nwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(nw_b).?));
    for (0..B * 4 * G) |i| pp[i] = f32ToBf16(0.2 * deterministicVal(i + 17));
    for (0..B * H) |i| {
        xp[i] = f32ToBf16(deterministicVal(i + 3));
        rp[i] = f32ToBf16(deterministicVal(i + 71));
    }
    for (0..2 * H) |i| {
        b0p[i] = f32ToBf16(0.5 * deterministicVal(i + 23));
        b1p[i] = f32ToBf16(0.5 * deterministicVal(i + 53));
    }
    for (0..H) |i| nwp[i] = f32ToBf16(1.0 + 0.1 * deterministicVal(i + 97));

    var res_orig: [B * H]u16 = undefined;
    @memcpy(&res_orig, rp[0 .. B * H]);

    const p = c.Q4DflashConvParams{ .rows = B, .hidden_size = H, .block_size = B, .num_groups = G, .group_size = GS, .eps = 1e-6, .has_residual = 1 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, proj_b, 0, 0);
    c.q4_metal_set_buf(ctx, x_b, 0, 1);
    c.q4_metal_set_buf(ctx, base0_b, 0, 2);
    c.q4_metal_set_buf(ctx, y_b, 0, 3);
    c.q4_metal_set_buf(ctx, d1_b, 0, 4);
    c.q4_metal_set_bytes(ctx, &p, @sizeOf(c.Q4DflashConvParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_prep, B, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, y_b, 0, 0);
    c.q4_metal_set_buf(ctx, d1_b, 0, 1);
    c.q4_metal_set_buf(ctx, base1_b, 0, 2);
    c.q4_metal_set_buf(ctx, res_b, 0, 3);
    c.q4_metal_set_buf(ctx, nw_b, 0, 4);
    c.q4_metal_set_buf(ctx, norm_b, 0, 5);
    c.q4_metal_set_bytes(ctx, &p, @sizeOf(c.Q4DflashConvParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_fin, B, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const yp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_b).?));
    const np: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(norm_b).?));

    var cpu_y: [B * H]u16 = undefined;
    for (0..B) |t| {
        for (0..H) |ch| {
            const g = ch / GS;
            const d0_0 = bf16ToF32(pp[t * 4 * G + g]);
            const d0_1 = bf16ToF32(pp[t * 4 * G + G + g]);
            var acc = (bf16ToF32(b0p[ch]) + d0_0) * bf16ToF32(xp[t * H + ch]);
            if (t >= 1) acc += (bf16ToF32(b0p[H + ch]) + d0_1) * bf16ToF32(xp[(t - 1) * H + ch]);
            cpu_y[t * H + ch] = f32ToBf16(acc);
            try std.testing.expect(@abs(bf16ToF32(cpu_y[t * H + ch]) - bf16ToF32(yp[t * H + ch])) <= 0.02);
        }
    }
    for (0..B) |t| {
        var s_row: [H]f32 = undefined;
        var sq: f32 = 0.0;
        for (0..H) |ch| {
            const g = ch / GS;
            const d1_0 = bf16ToF32(pp[t * 4 * G + 2 * G + g]);
            const d1_1 = bf16ToF32(pp[t * 4 * G + 3 * G + g]);
            var acc = (bf16ToF32(b1p[ch]) + d1_0) * bf16ToF32(yp[t * H + ch]);
            if (t >= 1) acc += (bf16ToF32(b1p[H + ch]) + d1_1) * bf16ToF32(yp[(t - 1) * H + ch]);
            const c_bf = bf16ToF32(f32ToBf16(acc));
            const s_val = c_bf + bf16ToF32(res_orig[t * H + ch]);
            s_row[ch] = s_val;
            sq += s_val * s_val;
            try std.testing.expect(@abs(bf16ToF32(f32ToBf16(s_val)) - bf16ToF32(rp[t * H + ch])) <= 0.02);
        }
        const inv_rms = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(H)) + 1e-6);
        for (0..H) |ch| {
            const exp_n = s_row[ch] * inv_rms * bf16ToF32(nwp[ch]);
            try std.testing.expect(@abs(exp_n - bf16ToF32(np[t * H + ch])) <= 0.03);
        }
    }
}

test "GPU vs CPU parity: Milestone 3 Top-16 Exact + CandidateSelector Walk + MTP AddEmb" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_s1 = c.q4_metal_get_kernel(ctx, "q4_topk16_stage1");
    const k_s2 = c.q4_metal_get_kernel(ctx, "q4_topk16_stage2");
    const k_walk = c.q4_metal_get_kernel(ctx, "q4_dflash_selector_walk");
    const k_mtp = c.q4_metal_get_kernel(ctx, "q4_mtp_add_emb");
    try std.testing.expect(k_s1 >= 0 and k_s2 >= 0 and k_walk >= 0 and k_mtp >= 0);

    // 1. Exact Top-16 over 248,320 vocab with planted winners + deterministic tie-break
    const V: usize = 248_320;
    const P: usize = 7;
    const K: usize = 16;
    const R: usize = 256;

    const lb = c.q4_metal_alloc_shared(ctx, P * V * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(lb);
    const pvb = c.q4_metal_alloc_shared(ctx, P * 256 * K * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pvb);
    const pib = c.q4_metal_alloc_shared(ctx, P * 256 * K * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pib);
    const cib = c.q4_metal_alloc_shared(ctx, P * K * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cib);
    const cvb = c.q4_metal_alloc_shared(ctx, P * K * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cvb);

    const lp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(lb).?));
    @memset(lp[0 .. P * V], f32ToBf16(-5.0));

    // Plant 20 distinct sorted winners per row (including a tie at ranks 3 & 4 -> smaller ID must win!)
    var exp_ids: [P][K]u32 = undefined;
    for (0..P) |row| {
        const base = row * V;
        for (0..K) |rank| {
            const tok_id: usize = (rank * 13_579 + row * 997 + 42) % V;
            const score: f32 = 20.0 - @as(f32, @floatFromInt(rank));
            lp[base + tok_id] = f32ToBf16(score);
            exp_ids[row][rank] = @intCast(tok_id);
        }
    }

    const ptk = c.Q4Topk16Params{ .rows = P, .vocab_size = V, .top_k = K, .num_chunks = 256 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, lb, 0, 0);
    c.q4_metal_set_buf(ctx, pvb, 0, 1);
    c.q4_metal_set_buf(ctx, pib, 0, 2);
    c.q4_metal_set_bytes(ctx, &ptk, @sizeOf(c.Q4Topk16Params), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_s1, 256, P, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, pvb, 0, 0);
    c.q4_metal_set_buf(ctx, pib, 0, 1);
    c.q4_metal_set_buf(ctx, cib, 0, 2);
    c.q4_metal_set_buf(ctx, cvb, 0, 3);
    c.q4_metal_set_bytes(ctx, &ptk, @sizeOf(c.Q4Topk16Params), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_s2, P, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const cip: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cib).?));
    const cvp: [*]const f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cvb).?));
    for (0..P) |row| {
        for (0..K) |rank| {
            try std.testing.expectEqual(exp_ids[row][rank], cip[row * K + rank]);
            try std.testing.expectEqual(@as(f32, 20.0 - @as(f32, @floatFromInt(rank))), cvp[row * K + rank]);
        }
    }

    // 2. CandidateSelector greedy path walk against exact CPU reference
    const small_v: usize = 2048;
    const hp_b = c.q4_metal_alloc_shared(ctx, P * R * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(hp_b);
    const pred_b = c.q4_metal_alloc_shared(ctx, small_v * R * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pred_b);
    const succ_b = c.q4_metal_alloc_shared(ctx, small_v * R * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(succ_b);
    const dt_b = c.q4_metal_alloc_shared(ctx, P * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(dt_b);

    const ci_mut: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cib).?));
    const cv_mut: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cvb).?));
    const hpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(hp_b).?));
    const prp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pred_b).?));
    const sup: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(succ_b).?));
    for (0..P * K) |i| {
        ci_mut[i] = @intCast((i * 37 + 11) % small_v);
        cv_mut[i] = 1.0 * deterministicVal(i + 3);
    }
    for (0..P * R) |i| hpp[i] = f32ToBf16(deterministicVal(i + 19));
    for (0..small_v * R) |i| {
        prp[i] = f32ToBf16(deterministicVal(i + 41));
        sup[i] = f32ToBf16(deterministicVal(i + 83));
    }

    const anchor: u32 = 77;
    const pw = c.Q4DflashWalkParams{ .n_slots = P, .top_k = K, .rank = R, .anchor_token = anchor };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, cib, 0, 0);
    c.q4_metal_set_buf(ctx, cvb, 0, 1);
    c.q4_metal_set_buf(ctx, hp_b, 0, 2);
    c.q4_metal_set_buf(ctx, pred_b, 0, 3);
    c.q4_metal_set_buf(ctx, succ_b, 0, 4);
    c.q4_metal_set_buf(ctx, dt_b, 0, 5);
    c.q4_metal_set_bytes(ctx, &pw, @sizeOf(c.Q4DflashWalkParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_walk, 1, 1, 1, 32, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const dtp: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(dt_b).?));
    var prev_tok = anchor;
    for (0..P) |e| {
        var best_sc: f32 = -std.math.inf(f32);
        var best_tok: u32 = ci_mut[e * K];
        for (0..K) |ci| {
            const cid = ci_mut[e * K + ci];
            var dp: f32 = 0.0;
            for (0..R) |r| {
                dp += bf16ToF32(hpp[e * R + r]) * bf16ToF32(prp[@as(usize, prev_tok) * R + r]) * bf16ToF32(sup[@as(usize, cid) * R + r]);
            }
            const sc = cv_mut[e * K + ci] + dp;
            if (sc > best_sc) {
                best_sc = sc;
                best_tok = cid;
            }
        }
        try std.testing.expectEqual(best_tok, dtp[e]);
        prev_tok = best_tok;
    }

    // 3. q4_mtp_add_emb broadcast across 4 HC streams
    const rows: usize = 3;
    const H: usize = 2048;
    const hy_b = c.q4_metal_alloc_shared(ctx, rows * 4 * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(hy_b);
    const em_b = c.q4_metal_alloc_shared(ctx, rows * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(em_b);
    const hyp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(hy_b).?));
    const emp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(em_b).?));
    var hy_orig: [rows * 4 * H]u16 = undefined;
    for (0..rows * 4 * H) |i| {
        const v = f32ToBf16(deterministicVal(i + 5));
        hyp[i] = v;
        hy_orig[i] = v;
    }
    for (0..rows * H) |i| emp[i] = f32ToBf16(deterministicVal(i + 37));

    const pm = c.Q4HcInjectParams{ .rows = rows, .hidden_size = H, .hc_count = 4 };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, hy_b, 0, 0);
    c.q4_metal_set_buf(ctx, em_b, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4HcInjectParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_mtp, 4, rows, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    for (0..rows) |r| {
        for (0..4) |s| {
            for (0..H) |d| {
                const idx = (r * 4 + s) * H + d;
                const exp = f32ToBf16(bf16ToF32(hy_orig[idx]) + bf16ToF32(emp[r * H + d]));
                try std.testing.expectEqual(exp, hyp[idx]);
            }
        }
    }
}

test "GPU vs GPU parity: Q8 and Q4 paged QSA KV compression vs BF16 (append + paged + splitk)" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_paged = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_paged");
    const k_splitk = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_gqa8_splitk");
    const k_comb = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_combine");
    try std.testing.expect(k_prep >= 0 and k_paged >= 0 and k_splitk >= 0 and k_comb >= 0);

    const T: u32 = 36; // spans 3 KV blocks of 16 tokens
    const H: u32 = 16;
    const KVH: u32 = 2;
    const D: u32 = 256;
    const blk_toks: u32 = 16;
    const num_blks: u32 = 4;

    const qproj_b = c.q4_metal_alloc_shared(ctx, T * H * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_b);
    const kproj_b = c.q4_metal_alloc_shared(ctx, T * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_b);
    const vproj_b = c.q4_metal_alloc_shared(ctx, T * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_b);
    const qn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qn_b);
    const kn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kn_b);
    const q_b = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_b);
    const g_b = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_b);
    const sl_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    const pos_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_b);
    const btbl_b = c.q4_metal_alloc_shared(ctx, num_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_b);
    const sel_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_b);
    const spl_o = c.q4_metal_alloc_shared(ctx, 16 * H * 8 * D * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(spl_o);
    const spl_ml = c.q4_metal_alloc_shared(ctx, 16 * H * 8 * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(spl_ml);

    const qpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_b).?));
    const kpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_b).?));
    const vpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_b).?));
    const qnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qn_b).?));
    const knp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kn_b).?));
    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_b).?));
    const btp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_b).?));
    for (0..T * H * 2 * D) |i| qpp[i] = f32ToBf16(deterministicVal(i + 1) * 0.7);
    for (0..T * KVH * D) |i| {
        kpp[i] = f32ToBf16(deterministicVal(i + 101) * 0.8);
        vpp[i] = f32ToBf16(deterministicVal(i + 701) * 0.9);
    }
    for (0..D) |d| {
        qnp[d] = f32ToBf16(1.0 + 0.1 * deterministicVal(d + 3));
        knp[d] = f32ToBf16(1.0 + 0.1 * deterministicVal(d + 19));
    }
    for (0..T) |t| {
        slp[t] = 0;
        posp[t] = @intCast(t);
    }
    // Non-identity physical block order to test paged addressing
    btp[0] = 2;
    btp[1] = 0;
    btp[2] = 3;
    btp[3] = 1;

    var ref_paged: [T * H * D]f32 = undefined;
    var ref_splitk: [H * D]f32 = undefined;

    const modes = [_]struct { mode: u32, slot_bytes: usize, max_tol: f32 }{
        .{ .mode = 0, .slot_bytes = 512, .max_tol = 0.0 },
        .{ .mode = 1, .slot_bytes = 272, .max_tol = 0.015 },
        .{ .mode = 2, .slot_bytes = 160, .max_tol = 0.09 },
    };

    const out_paged = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_paged);
    const out_splitk = c.q4_metal_alloc_shared(ctx, H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_splitk);

    for (modes) |mc| {
        const pool_bytes = @as(usize, num_blks) * KVH * blk_toks * mc.slot_bytes;
        const kp_b = c.q4_metal_alloc_shared(ctx, pool_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(kp_b);
        const vp_b = c.q4_metal_alloc_shared(ctx, pool_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(vp_b);

        const p_prep = c.Q4QsaPrepParams{
            .n_tokens = T,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .rotary_dim = 64,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .rope_theta = 10_000_000.0,
            .eps = 1e-6,
            .kv_mode = mc.mode,
        };
        const p_paged = c.Q4QsaAttnParams{
            .n_tokens = T,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .compress_ratio = 4,
            .max_sel_blocks = 513,
            .token_budget = 2048,
            .scale = 1.0 / 16.0,
            .kv_mode = mc.mode,
            .flags = 2, // dense-only
        };
        const p_split = c.Q4QsaAttnParams{
            .n_tokens = 1,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .compress_ratio = 4,
            .max_sel_blocks = 513,
            .token_budget = 2048,
            .scale = 1.0 / 16.0,
            .kv_mode = mc.mode,
            .flags = 2 | (4 << 8), // dense-only, 4 splits
        };

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, qproj_b, 0, 0);
        c.q4_metal_set_buf(ctx, kproj_b, 0, 1);
        c.q4_metal_set_buf(ctx, vproj_b, 0, 2);
        c.q4_metal_set_buf(ctx, qn_b, 0, 3);
        c.q4_metal_set_buf(ctx, kn_b, 0, 4);
        c.q4_metal_set_buf(ctx, q_b, 0, 5);
        c.q4_metal_set_buf(ctx, g_b, 0, 6);
        c.q4_metal_set_buf(ctx, kp_b, 0, 7);
        c.q4_metal_set_buf(ctx, vp_b, 0, 8);
        c.q4_metal_set_buf(ctx, sl_b, 0, 9);
        c.q4_metal_set_buf(ctx, pos_b, 0, 10);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 11);
        c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
        c.q4_metal_dispatch_threadgroups(ctx, k_prep, H + KVH, T, 1, 32, 1, 1);

        // Test paged attention over all T rows
        c.q4_metal_set_buf(ctx, q_b, 0, 0);
        c.q4_metal_set_buf(ctx, g_b, 0, 1);
        c.q4_metal_set_buf(ctx, kp_b, 0, 2);
        c.q4_metal_set_buf(ctx, vp_b, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_buf(ctx, pos_b, 0, 5);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_b, 0, 7);
        c.q4_metal_set_buf(ctx, sel_b, 0, 8);
        c.q4_metal_set_buf(ctx, out_paged, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_paged, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_paged, H, T, 1, 128, 1, 1);

        // Test split-K GQA8 decode attention on last row (T - 1)
        const last_q_off: usize = (T - 1) * H * D * 2;
        const last_pos_off: usize = (T - 1) * 4;
        c.q4_metal_set_buf(ctx, q_b, last_q_off, 0);
        c.q4_metal_set_buf(ctx, kp_b, 0, 1);
        c.q4_metal_set_buf(ctx, vp_b, 0, 2);
        c.q4_metal_set_buf(ctx, sl_b, last_pos_off, 3);
        c.q4_metal_set_buf(ctx, pos_b, last_pos_off, 4);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 5);
        c.q4_metal_set_buf(ctx, sel_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_b, 0, 7);
        c.q4_metal_set_buf(ctx, spl_o, 0, 8);
        c.q4_metal_set_buf(ctx, spl_ml, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_split, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_splitk, KVH, 4, 1, 128, 1, 1);

        c.q4_metal_set_buf(ctx, spl_o, 0, 0);
        c.q4_metal_set_buf(ctx, spl_ml, 0, 1);
        c.q4_metal_set_buf(ctx, g_b, last_q_off, 2);
        c.q4_metal_set_buf(ctx, out_splitk, 0, 3);
        c.q4_metal_set_bytes(ctx, &p_split, @sizeOf(c.Q4QsaAttnParams), 4);
        c.q4_metal_dispatch_threadgroups(ctx, k_comb, H, 4, 1, 32, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const op: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_paged).?));
        const os: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_splitk).?));
        if (mc.mode == 0) {
            for (0..T * H * D) |i| ref_paged[i] = bf16ToF32(op[i]);
            for (0..H * D) |i| ref_splitk[i] = bf16ToF32(os[i]);
        } else {
            var max_ep: f32 = 0;
            for (0..T * H * D) |i| {
                const e = @abs(bf16ToF32(op[i]) - ref_paged[i]);
                if (e > max_ep) max_ep = e;
            }
            var max_es: f32 = 0;
            var max_cross: f32 = 0;
            for (0..H * D) |i| {
                const sv = bf16ToF32(os[i]);
                const pv = bf16ToF32(op[(T - 1) * H * D + i]);
                const e = @abs(sv - ref_splitk[i]);
                const ce = @abs(sv - pv);
                if (e > max_es) max_es = e;
                if (ce > max_cross) max_cross = ce;
            }
            try std.testing.expect(max_ep < mc.max_tol);
            try std.testing.expect(max_es < mc.max_tol);
            try std.testing.expect(max_cross < 0.01);
        }
    }
}

test "GPU vs CPU oracle: Hybrid INT8 NAX QMM (q4_act_quant_i8_gs64 + q4_qmm_i8_nax_64/128) across Q8(64/128), Q6(64), Q4(64)" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_qact = c.q4_metal_get_kernel(ctx, "q4_act_quant_i8_gs64");
    const k_i8_64 = c.q4_metal_get_kernel(ctx, "q4_qmm_i8_nax_64");
    const k_i8_128 = c.q4_metal_get_kernel(ctx, "q4_qmm_i8_nax_128");
    try std.testing.expect(k_qact >= 0 and k_i8_64 >= 0 and k_i8_128 >= 0);

    const M: usize = 73; // exercises BM=64 full tile + ragged 9-row tail tile
    const N: usize = 134; // exercises BN=64/128 full tile + ragged 6-col tail tile
    const K: usize = 256;

    const modes = [_]struct { mode: u32, gs: usize, bits: usize }{
        .{ .mode = 2, .gs = 64, .bits = 8 },
        .{ .mode = 3, .gs = 128, .bits = 8 },
        .{ .mode = 4, .gs = 64, .bits = 6 },
        .{ .mode = 5, .gs = 64, .bits = 4 },
    };

    const x_buf = c.q4_metal_alloc_shared(ctx, M * K * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_buf);
    const xq_buf = c.q4_metal_alloc_shared(ctx, M * K) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xq_buf);
    const xstat_buf = c.q4_metal_alloc_shared(ctx, M * (K / 64) * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xstat_buf);
    const y64_buf = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y64_buf);
    const y128_buf = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(y128_buf);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_buf).?));
    for (0..M * K) |i| xp[i] = f32ToBf16(deterministicVal(i + 41) * 1.1);

    const px = c.Q4XsumParams{ .rows = @intCast(M), .K = @intCast(K) };
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, x_buf, 0, 0);
    c.q4_metal_set_buf(ctx, xq_buf, 0, 1);
    c.q4_metal_set_buf(ctx, xstat_buf, 0, 2);
    c.q4_metal_set_bytes(ctx, &px, @sizeOf(c.Q4XsumParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_qact, @intCast(K / 64), @intCast((M + 3) / 4), 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const xqp: [*]const i8 = @ptrCast(c.q4_metal_buf_ptr(xq_buf).?);
    const xstp: [*]const [2]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(xstat_buf).?));

    for (modes) |mc| {
        const w_ref = try alloc.alloc(f32, N * K);
        defer alloc.free(w_ref);
        const n_groups = K / mc.gs;
        const w_bytes: usize = switch (mc.bits) {
            8 => N * K,
            6 => N * ((K * 3) / 4),
            4 => N * (K / 2),
            else => unreachable,
        };
        const w_buf = c.q4_metal_alloc_shared(ctx, w_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_buf);
        const sc_buf = c.q4_metal_alloc_shared(ctx, N * n_groups * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(sc_buf);
        const bi_buf = c.q4_metal_alloc_shared(ctx, N * n_groups * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(bi_buf);

        const w_raw: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w_buf).?);
        @memset(w_raw[0..w_bytes], 0);
        const sc_ptr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc_buf).?));
        const bi_ptr: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi_buf).?));

        const max_q: u32 = (@as(u32, 1) << @intCast(mc.bits)) - 1;
        for (0..N) |n| {
            for (0..n_groups) |g| {
                const sc_h = f32ToBf16(0.015 + 0.01 * @abs(deterministicVal(n * 29 + g)));
                const bi_h = f32ToBf16(-0.25 * @as(f32, @floatFromInt(max_q)) * 0.01 + 0.04 * deterministicVal(n * 11 + g));
                sc_ptr[n * n_groups + g] = sc_h;
                bi_ptr[n * n_groups + g] = bi_h;
                const sc = bf16ToF32(sc_h);
                const bi = bf16ToF32(bi_h);
                for (0..mc.gs) |j| {
                    const k = g * mc.gs + j;
                    const q: u32 = @intCast((n * 17 + k * 5 + mc.bits) % (max_q + 1));
                    w_ref[n * K + k] = @as(f32, @floatFromInt(q)) * sc + bi;
                    if (mc.bits == 8) {
                        w_raw[n * K + k] = @intCast(q);
                    } else if (mc.bits == 4) {
                        const bidx = n * (K / 2) + (k / 2);
                        if ((k & 1) == 0) w_raw[bidx] |= @intCast(q & 0xF) else w_raw[bidx] |= @intCast((q & 0xF) << 4);
                    } else {
                        const bit_pos = (n * K + k) * 6;
                        const byte_idx = bit_pos / 8;
                        const bit_off: u3 = @intCast(bit_pos % 8);
                        const shifted: u16 = @as(u16, @intCast(q & 0x3F)) << bit_off;
                        w_raw[byte_idx] |= @intCast(shifted & 0xFF);
                        if (bit_off > 2) w_raw[byte_idx + 1] |= @intCast((shifted >> 8) & 0xFF);
                    }
                }
            }
        }

        const pq = c.Q4QmmParams{
            .M = @intCast(M),
            .N = @intCast(N),
            .K = @intCast(K),
            .mode = mc.mode,
            .group_size = @intCast(mc.gs),
        };
        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, xq_buf, 0, 0);
        c.q4_metal_set_buf(ctx, w_buf, 0, 1);
        c.q4_metal_set_buf(ctx, sc_buf, 0, 2);
        c.q4_metal_set_buf(ctx, bi_buf, 0, 3);
        c.q4_metal_set_buf(ctx, y64_buf, 0, 4);
        c.q4_metal_set_bytes(ctx, &pq, @sizeOf(c.Q4QmmParams), 5);
        c.q4_metal_set_buf(ctx, xstat_buf, 0, 6);
        c.q4_metal_dispatch_threadgroups(ctx, k_i8_64, @intCast((N + 63) / 64), @intCast((M + 63) / 64), 1, 128, 1, 1);

        c.q4_metal_set_buf(ctx, xq_buf, 0, 0);
        c.q4_metal_set_buf(ctx, w_buf, 0, 1);
        c.q4_metal_set_buf(ctx, sc_buf, 0, 2);
        c.q4_metal_set_buf(ctx, bi_buf, 0, 3);
        c.q4_metal_set_buf(ctx, y128_buf, 0, 4);
        c.q4_metal_set_bytes(ctx, &pq, @sizeOf(c.Q4QmmParams), 5);
        c.q4_metal_set_buf(ctx, xstat_buf, 0, 6);
        c.q4_metal_dispatch_threadgroups(ctx, k_i8_128, @intCast((N + 127) / 128), @intCast((M + 63) / 64), 1, 256, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const y64: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y64_buf).?));
        const y128: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y128_buf).?));
        var dot_ab: f64 = 0;
        var norm_a: f64 = 0;
        var norm_b: f64 = 0;
        for (0..M) |m| {
            for (0..N) |n| {
                // Exact quantized x_hat dot w_ref oracle
                var q_oracle: f32 = 0;
                var f_oracle: f32 = 0;
                for (0..K) |k| {
                    const x_sc = xstp[m * (K / 64) + (k / 64)][0];
                    const x_hat = @as(f32, @floatFromInt(xqp[m * K + k])) * x_sc;
                    q_oracle += x_hat * w_ref[n * K + k];
                    f_oracle += bf16ToF32(xp[m * K + k]) * w_ref[n * K + k];
                }
                const g64 = bf16ToF32(y64[m * N + n]);
                try std.testing.expectEqual(y64[m * N + n], y128[m * N + n]);
                try std.testing.expectApproxEqAbs(bf16ToF32(f32ToBf16(q_oracle)), g64, 0.05);
                dot_ab += @as(f64, g64) * @as(f64, f_oracle);
                norm_a += @as(f64, g64) * @as(f64, g64);
                norm_b += @as(f64, f_oracle) * @as(f64, f_oracle);
            }
        }
        const cos = dot_ab / (@sqrt(norm_a) * @sqrt(norm_b));
        try std.testing.expect(cos > 0.9998);
    }
}

test "GPU parity: q4_qsa_attn_nax_prefill_qkv (Q8 & Q4 KV) and q4_qsa_attn_gqa8_single match paged oracle" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_paged = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_paged");
    const k_nax_qkv = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_prefill_qkv");
    const k_gqa_single = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_gqa8_single");
    try std.testing.expect(k_prep >= 0 and k_paged >= 0 and k_nax_qkv >= 0 and k_gqa_single >= 0);

    const T: u32 = 37; // non-multiple of 16 & 32 across 3 non-identity pages
    const H: u32 = 16;
    const KVH: u32 = 2;
    const D: u32 = 256;
    const blk_toks: u32 = 16;
    const num_blks: u32 = 4;

    const qproj_b = c.q4_metal_alloc_shared(ctx, T * H * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_b);
    const kproj_b = c.q4_metal_alloc_shared(ctx, T * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_b);
    const vproj_b = c.q4_metal_alloc_shared(ctx, T * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_b);
    const qn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qn_b);
    const kn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kn_b);
    const q_b = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_b);
    const g_b = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_b);
    const sl_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    const pos_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_b);
    const btbl_b = c.q4_metal_alloc_shared(ctx, num_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_b);
    const sel_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_b);
    const out_paged = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_paged);
    const out_nax = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_nax);
    const out_single = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_single);

    const qpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_b).?));
    const kpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_b).?));
    const vpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_b).?));
    const qnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qn_b).?));
    const knp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kn_b).?));
    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_b).?));
    const btp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_b).?));
    for (0..T * H * 2 * D) |i| qpp[i] = f32ToBf16(deterministicVal(i + 13) * 0.7);
    for (0..T * KVH * D) |i| {
        kpp[i] = f32ToBf16(deterministicVal(i + 113) * 0.8);
        vpp[i] = f32ToBf16(deterministicVal(i + 713) * 0.9);
    }
    for (0..D) |d| {
        qnp[d] = f32ToBf16(1.0 + 0.1 * deterministicVal(d + 5));
        knp[d] = f32ToBf16(1.0 + 0.1 * deterministicVal(d + 23));
    }
    for (0..T) |t| {
        slp[t] = 0;
        posp[t] = @intCast(t);
    }
    btp[0] = 3;
    btp[1] = 1;
    btp[2] = 0;
    btp[3] = 2;

    for ([_]struct { mode: u32, slot_bytes: usize }{
        .{ .mode = 1, .slot_bytes = 272 },
        .{ .mode = 2, .slot_bytes = 160 },
    }) |mc| {
        const pool_bytes = @as(usize, num_blks) * KVH * blk_toks * mc.slot_bytes;
        const kp_b = c.q4_metal_alloc_shared(ctx, pool_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(kp_b);
        const vp_b = c.q4_metal_alloc_shared(ctx, pool_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(vp_b);

        const p_prep = c.Q4QsaPrepParams{
            .n_tokens = T,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .rotary_dim = 64,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .rope_theta = 10_000_000.0,
            .eps = 1e-6,
            .kv_mode = mc.mode,
        };
        const p_attn = c.Q4QsaAttnParams{
            .n_tokens = T,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .compress_ratio = 4,
            .max_sel_blocks = 513,
            .token_budget = 2048,
            .scale = 1.0 / 16.0,
            .kv_mode = mc.mode,
            .flags = 2,
        };
        var p_off = p_attn;
        p_off.flags = 2 | (16 << 16); // row_offset = 16

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, qproj_b, 0, 0);
        c.q4_metal_set_buf(ctx, kproj_b, 0, 1);
        c.q4_metal_set_buf(ctx, vproj_b, 0, 2);
        c.q4_metal_set_buf(ctx, qn_b, 0, 3);
        c.q4_metal_set_buf(ctx, kn_b, 0, 4);
        c.q4_metal_set_buf(ctx, q_b, 0, 5);
        c.q4_metal_set_buf(ctx, g_b, 0, 6);
        c.q4_metal_set_buf(ctx, kp_b, 0, 7);
        c.q4_metal_set_buf(ctx, vp_b, 0, 8);
        c.q4_metal_set_buf(ctx, sl_b, 0, 9);
        c.q4_metal_set_buf(ctx, pos_b, 0, 10);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 11);
        c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
        c.q4_metal_dispatch_threadgroups(ctx, k_prep, H + KVH, T, 1, 32, 1, 1);

        c.q4_metal_set_buf(ctx, q_b, 0, 0);
        c.q4_metal_set_buf(ctx, g_b, 0, 1);
        c.q4_metal_set_buf(ctx, kp_b, 0, 2);
        c.q4_metal_set_buf(ctx, vp_b, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_buf(ctx, pos_b, 0, 5);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_b, 0, 7);
        c.q4_metal_set_buf(ctx, sel_b, 0, 8);
        c.q4_metal_set_buf(ctx, out_paged, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_attn, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_paged, H, T, 1, 128, 1, 1);

        c.q4_metal_set_buf(ctx, q_b, 0, 0);
        c.q4_metal_set_buf(ctx, g_b, 0, 1);
        c.q4_metal_set_buf(ctx, kp_b, 0, 2);
        c.q4_metal_set_buf(ctx, vp_b, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_buf(ctx, pos_b, 0, 5);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
        c.q4_metal_set_buf(ctx, out_nax, 0, 7);
        c.q4_metal_set_bytes(ctx, &p_attn, @sizeOf(c.Q4QsaAttnParams), 8);
        c.q4_metal_dispatch_threadgroups(ctx, k_nax_qkv, H, (T + 15) / 16, 1, 128, 1, 1);

        // Test gqa8_single split at row_offset = 16 (`16..36`)
        c.q4_metal_set_buf(ctx, q_b, 0, 0);
        c.q4_metal_set_buf(ctx, g_b, 0, 1);
        c.q4_metal_set_buf(ctx, kp_b, 0, 2);
        c.q4_metal_set_buf(ctx, vp_b, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_buf(ctx, pos_b, 0, 5);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_b, 0, 7);
        c.q4_metal_set_buf(ctx, sel_b, 0, 8);
        c.q4_metal_set_buf(ctx, out_single, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_off, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_gqa_single, KVH, T - 16, 1, 128, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const op: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_paged).?));
        const on: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_nax).?));
        const os: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_single).?));
        var max_nax_err: f32 = 0;
        for (0..T * H * D) |i| {
            const e = @abs(bf16ToF32(on[i]) - bf16ToF32(op[i]));
            if (e > max_nax_err) max_nax_err = e;
        }
        try std.testing.expect(max_nax_err < 0.02);

        var max_single_err: f32 = 0;
        for (16 * H * D..T * H * D) |i| {
            const e = @abs(bf16ToF32(os[i]) - bf16ToF32(op[i]));
            if (e > max_single_err) max_single_err = e;
        }
        try std.testing.expect(max_single_err < 0.01);
    }
}

test "GPU parity: Hybrid W4A8 INT8 NAX MoE (q4_moe_gather_xq_i8 + w13_i8_nax + w2_i8_nax) matches BF16 NAX MoE" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_sort = c.q4_metal_get_kernel(ctx, "q4_moe_build_tiles");
    const k_xsum = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
    const k_g_bf = c.q4_metal_get_kernel(ctx, "q4_moe_gather_x");
    const k_w13_bf = c.q4_metal_get_kernel(ctx, "q4_moe_w13_nax");
    const k_w2_bf = c.q4_metal_get_kernel(ctx, "q4_moe_w2_nax");
    const k_qact = c.q4_metal_get_kernel(ctx, "q4_act_quant_i8_gs64");
    const k_g_i8 = c.q4_metal_get_kernel(ctx, "q4_moe_gather_xq_i8");
    const k_w13_i8 = c.q4_metal_get_kernel(ctx, "q4_moe_w13_i8_nax");
    const k_w2_i8 = c.q4_metal_get_kernel(ctx, "q4_moe_w2_i8_nax");
    const k_sum = c.q4_metal_get_kernel(ctx, "q4_moe_sum_k");
    try std.testing.expect(k_sort >= 0 and k_qact >= 0 and k_g_i8 >= 0 and k_w13_i8 >= 0 and k_w2_i8 >= 0);

    // 45 rows x top_k=8 = 360 assignments across E=4 experts -> exercises BOTH heavy (>32) and light (<=32) tiles!
    const M: u32 = 45;
    const H: u32 = 256;
    const I: u32 = 128;
    const E: u32 = 4;
    const TOPK: u32 = 4;
    const ASSIGN: usize = M * TOPK;
    const MAX_TILES: u32 = E + 16;

    const x_b = c.q4_metal_alloc_shared(ctx, M * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(x_b);
    const idx_b = c.q4_metal_alloc_shared(ctx, ASSIGN * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_b);
    const tw_b = c.q4_metal_alloc_shared(ctx, ASSIGN * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(tw_b);
    const srk_b = c.q4_metal_alloc_shared(ctx, ASSIGN * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(srk_b);
    const tiles_b = c.q4_metal_alloc_shared(ctx, MAX_TILES * @sizeOf(c.Q4MoeTileDesc)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(tiles_b);
    const tcnt_b = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(tcnt_b);

    const w13_w = c.q4_metal_alloc_shared(ctx, E * (2 * I) * (H / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w13_w);
    const w13_sc = c.q4_metal_alloc_shared(ctx, E * (2 * I) * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w13_sc);
    const w13_bi = c.q4_metal_alloc_shared(ctx, E * (2 * I) * (H / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w13_bi);
    const w2_w = c.q4_metal_alloc_shared(ctx, E * H * (I / 2)) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w2_w);
    const w2_sc = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w2_sc);
    const w2_bi = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(w2_bi);

    const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_b).?));
    for (0..M * H) |i| xp[i] = f32ToBf16(deterministicVal(i + 71));
    const ip: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_b).?));
    const wp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(tw_b).?));
    for (0..M) |r| {
        // Skew expert 0 heavily (> 32 assignments -> heavy bucket!) and expert 3 lightly (<= 32 -> light bucket!)
        ip[r * 4 + 0] = 0;
        ip[r * 4 + 1] = 1;
        ip[r * 4 + 2] = 2;
        ip[r * 4 + 3] = if (r < 19) 3 else 0;
        for (0..4) |k| wp[r * 4 + k] = 0.25;
    }

    const w13_raw: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w13_w).?);
    for (0..E * (2 * I) * (H / 2)) |i| w13_raw[i] = @intCast((i * 29 + 7) & 0xFF);
    const w13_scp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w13_sc).?));
    const w13_bip: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w13_bi).?));
    for (0..E * (2 * I) * (H / 64)) |i| {
        w13_scp[i] = f32ToBf16(0.03 + 0.01 * @abs(deterministicVal(i + 1)));
        w13_bip[i] = f32ToBf16(-0.22 + 0.03 * deterministicVal(i + 9));
    }
    const w2_raw: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(w2_w).?);
    for (0..E * H * (I / 2)) |i| w2_raw[i] = @intCast((i * 17 + 3) & 0xFF);
    const w2_scp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w2_sc).?));
    const w2_bip: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(w2_bi).?));
    for (0..E * H * (I / 64)) |i| {
        w2_scp[i] = f32ToBf16(0.03 + 0.01 * @abs(deterministicVal(i + 31)));
        w2_bip[i] = f32ToBf16(-0.21 + 0.03 * deterministicVal(i + 49));
    }

    const xsum_b = c.q4_metal_alloc_shared(ctx, ASSIGN * (H / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xsum_b);
    const xsum_s = c.q4_metal_alloc_shared(ctx, ASSIGN * (H / 64) * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xsum_s);
    const xq_b = c.q4_metal_alloc_shared(ctx, M * H + ASSIGN * I) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xq_b);
    const xst_b = c.q4_metal_alloc_shared(ctx, M * (H / 64) * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xst_b);
    const xst_s = c.q4_metal_alloc_shared(ctx, ASSIGN * (H / 64) * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(xst_s);
    const act_b = c.q4_metal_alloc_shared(ctx, ASSIGN * I * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(act_b);
    const part_b = c.q4_metal_alloc_shared(ctx, ASSIGN * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(part_b);
    const out_bf = c.q4_metal_alloc_shared(ctx, M * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_bf);
    const out_i8 = c.q4_metal_alloc_shared(ctx, M * H * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_i8);

    const ps = c.Q4MoeSortParams{ .rows = M, .top_k = TOPK, .n_experts = E, .max_tiles = MAX_TILES };
    const pm = c.Q4MoeParams{ .rows = M, .hidden_size = H, .inter_size = I, .n_experts = E, .top_k = TOPK, .mode = 5, .group_size = 64 };
    const px1 = c.Q4XsumParams{ .rows = M, .K = H };
    const px2 = c.Q4XsumParams{ .rows = @intCast(ASSIGN), .K = I };

    // 1. BF16 NAX MoE reference
    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, idx_b, 0, 0);
    c.q4_metal_set_buf(ctx, srk_b, 0, 1);
    c.q4_metal_set_buf(ctx, tiles_b, 0, 2);
    c.q4_metal_set_buf(ctx, tcnt_b, 0, 3);
    c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4MoeSortParams), 4);
    c.q4_metal_dispatch_threadgroups(ctx, k_sort, 1, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, x_b, 0, 0);
    c.q4_metal_set_buf(ctx, xsum_b, 0, 1);
    c.q4_metal_set_bytes(ctx, &px1, @sizeOf(c.Q4XsumParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_xsum, 1, M, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, x_b, 0, 0);
    c.q4_metal_set_buf(ctx, xsum_b, 0, 1);
    c.q4_metal_set_buf(ctx, srk_b, 0, 2);
    c.q4_metal_set_buf(ctx, part_b, 0, 3);
    c.q4_metal_set_buf(ctx, xsum_s, 0, 4);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_g_bf, @intCast(ASSIGN), 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, part_b, 0, 0);
    c.q4_metal_set_buf(ctx, srk_b, 0, 1);
    c.q4_metal_set_buf(ctx, tiles_b, 0, 2);
    c.q4_metal_set_buf(ctx, tcnt_b, 0, 3);
    c.q4_metal_set_buf(ctx, w13_w, 0, 4);
    c.q4_metal_set_buf(ctx, w13_sc, 0, 5);
    c.q4_metal_set_buf(ctx, w13_bi, 0, 6);
    c.q4_metal_set_buf(ctx, act_b, 0, 7);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 8);
    c.q4_metal_set_buf(ctx, xsum_s, 0, 9);
    c.q4_metal_dispatch_threadgroups(ctx, k_w13_bf, I / 32, MAX_TILES, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, act_b, 0, 0);
    c.q4_metal_set_buf(ctx, xsum_b, 0, 1);
    c.q4_metal_set_bytes(ctx, &px2, @sizeOf(c.Q4XsumParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_xsum, 1, @intCast(ASSIGN), 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, act_b, 0, 0);
    c.q4_metal_set_buf(ctx, srk_b, 0, 1);
    c.q4_metal_set_buf(ctx, tw_b, 0, 2);
    c.q4_metal_set_buf(ctx, tiles_b, 0, 3);
    c.q4_metal_set_buf(ctx, tcnt_b, 0, 4);
    c.q4_metal_set_buf(ctx, w2_w, 0, 5);
    c.q4_metal_set_buf(ctx, w2_sc, 0, 6);
    c.q4_metal_set_buf(ctx, w2_bi, 0, 7);
    c.q4_metal_set_buf(ctx, part_b, 0, 8);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 9);
    c.q4_metal_set_buf(ctx, xsum_b, 0, 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_w2_bf, H / 64, MAX_TILES, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, part_b, 0, 0);
    c.q4_metal_set_buf(ctx, out_bf, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_sum, M, 1, 1, 256, 1, 1);

    // 2. W4A8 INT8 NAX MoE candidate
    c.q4_metal_set_buf(ctx, x_b, 0, 0);
    c.q4_metal_set_buf(ctx, xq_b, 0, 1);
    c.q4_metal_set_buf(ctx, xst_b, 0, 2);
    c.q4_metal_set_bytes(ctx, &px1, @sizeOf(c.Q4XsumParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_qact, H / 64, (M + 3) / 4, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, xq_b, 0, 0);
    c.q4_metal_set_buf(ctx, xst_b, 0, 1);
    c.q4_metal_set_buf(ctx, srk_b, 0, 2);
    c.q4_metal_set_buf(ctx, part_b, 0, 3);
    c.q4_metal_set_buf(ctx, xst_s, 0, 4);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 5);
    c.q4_metal_dispatch_threadgroups(ctx, k_g_i8, @intCast(ASSIGN), 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, part_b, 0, 0);
    c.q4_metal_set_buf(ctx, srk_b, 0, 1);
    c.q4_metal_set_buf(ctx, tiles_b, 0, 2);
    c.q4_metal_set_buf(ctx, tcnt_b, 0, 3);
    c.q4_metal_set_buf(ctx, w13_w, 0, 4);
    c.q4_metal_set_buf(ctx, w13_sc, 0, 5);
    c.q4_metal_set_buf(ctx, w13_bi, 0, 6);
    c.q4_metal_set_buf(ctx, act_b, 0, 7);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 8);
    c.q4_metal_set_buf(ctx, xst_s, 0, 9);
    c.q4_metal_dispatch_threadgroups(ctx, k_w13_i8, I / 32, MAX_TILES, 1, 128, 1, 1);

    const act_q_off: usize = M * H;
    c.q4_metal_set_buf(ctx, act_b, 0, 0);
    c.q4_metal_set_buf(ctx, xq_b, act_q_off, 1);
    c.q4_metal_set_buf(ctx, xst_s, 0, 2);
    c.q4_metal_set_bytes(ctx, &px2, @sizeOf(c.Q4XsumParams), 3);
    c.q4_metal_dispatch_threadgroups(ctx, k_qact, I / 64, @intCast((ASSIGN + 3) / 4), 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, xq_b, act_q_off, 0);
    c.q4_metal_set_buf(ctx, srk_b, 0, 1);
    c.q4_metal_set_buf(ctx, tw_b, 0, 2);
    c.q4_metal_set_buf(ctx, tiles_b, 0, 3);
    c.q4_metal_set_buf(ctx, tcnt_b, 0, 4);
    c.q4_metal_set_buf(ctx, w2_w, 0, 5);
    c.q4_metal_set_buf(ctx, w2_sc, 0, 6);
    c.q4_metal_set_buf(ctx, w2_bi, 0, 7);
    c.q4_metal_set_buf(ctx, part_b, 0, 8);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 9);
    c.q4_metal_set_buf(ctx, xst_s, 0, 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_w2_i8, H / 64, MAX_TILES, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, part_b, 0, 0);
    c.q4_metal_set_buf(ctx, out_i8, 0, 1);
    c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 2);
    c.q4_metal_dispatch_threadgroups(ctx, k_sum, M, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const obf: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_bf).?));
    const oi8: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_i8).?));
    var dot_ab: f64 = 0;
    var norm_a: f64 = 0;
    var norm_b: f64 = 0;
    for (0..M * H) |i| {
        const a = @as(f64, bf16ToF32(oi8[i]));
        const b = @as(f64, bf16ToF32(obf[i]));
        dot_ab += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }
    const cos = dot_ab / (@sqrt(norm_a) * @sqrt(norm_b));
    try std.testing.expect(cos > 0.9995);
}

test "GPU parity: Zero-SRAM q4_qmm_bf16_nax (ragged N=260) and q4_hc_up_combine_nax match reference bit-for-bit" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_old = c.q4_metal_get_kernel(ctx, "q4_qmm_nax");
    const k_bf16 = c.q4_metal_get_kernel(ctx, "q4_qmm_bf16_nax");
    const k_comb = c.q4_metal_get_kernel(ctx, "q4_hc_combine");
    const k_fused = c.q4_metal_get_kernel(ctx, "q4_hc_up_combine_nax");
    try std.testing.expect(k_old >= 0 and k_bf16 >= 0 and k_comb >= 0 and k_fused >= 0);

    // 1. Ragged `hc.down` shape (`M=37, K=256, N=260, mode=0`)
    {
        const M: u32 = 37;
        const K: u32 = 256;
        const N: u32 = 260;
        const xb = c.q4_metal_alloc_shared(ctx, M * K * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(xb);
        const wb = c.q4_metal_alloc_shared(ctx, N * K * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(wb);
        const y_ref = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(y_ref);
        const y_new = c.q4_metal_alloc_shared(ctx, M * N * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(y_new);

        const xp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(xb).?));
        const wp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(wb).?));
        for (0..M * K) |i| xp[i] = f32ToBf16(deterministicVal(i + 5));
        for (0..N * K) |i| wp[i] = f32ToBf16(deterministicVal(i + 19) * 0.25);

        const p = c.Q4QmmParams{ .M = M, .N = N, .K = K, .mode = 0, .group_size = 0 };
        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, xb, 0, 0);
        c.q4_metal_set_buf(ctx, wb, 0, 1);
        c.q4_metal_set_buf(ctx, wb, 0, 2);
        c.q4_metal_set_buf(ctx, wb, 0, 3);
        c.q4_metal_set_buf(ctx, y_ref, 0, 4);
        c.q4_metal_set_bytes(ctx, &p, @sizeOf(c.Q4QmmParams), 5);
        c.q4_metal_set_buf(ctx, xb, 0, 6);
        c.q4_metal_dispatch_threadgroups(ctx, k_old, (N + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);

        c.q4_metal_set_buf(ctx, xb, 0, 0);
        c.q4_metal_set_buf(ctx, wb, 0, 1);
        c.q4_metal_set_buf(ctx, y_new, 0, 2);
        c.q4_metal_set_bytes(ctx, &p, @sizeOf(c.Q4QmmParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_bf16, (N + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const r0: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_ref).?));
        const r1: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_new).?));
        for (0..M * N) |i| try std.testing.expectEqual(r0[i], r1[i]);
    }

    // 2. Fused `q4_hc_up_combine_nax` (`M=37, K=256, H=256, hc=4`) bit-exact vs `q4_qmm_nax + q4_hc_combine`
    {
        const M: u32 = 37;
        const K: u32 = 256;
        const H: u32 = 256;
        const HC: u32 = 4;
        const wlow_b = c.q4_metal_alloc_shared(ctx, M * K * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(wlow_b);
        const norm_b = c.q4_metal_alloc_shared(ctx, M * H * HC * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(norm_b);
        const upw_b = c.q4_metal_alloc_shared(ctx, (H * HC) * K * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(upw_b);
        const up_tmp = c.q4_metal_alloc_shared(ctx, M * H * HC * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(up_tmp);
        const out_ref = c.q4_metal_alloc_shared(ctx, M * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out_ref);
        const out_new = c.q4_metal_alloc_shared(ctx, M * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out_new);

        const wlp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(wlow_b).?));
        const nrp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(norm_b).?));
        const uwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(upw_b).?));
        for (0..M * K) |i| wlp[i] = f32ToBf16(deterministicVal(i + 11));
        for (0..M * H * HC) |i| nrp[i] = f32ToBf16(deterministicVal(i + 29));
        for (0..(H * HC) * K) |i| uwp[i] = f32ToBf16(deterministicVal(i + 47) * 0.2);

        const p_qmm = c.Q4QmmParams{ .M = M, .N = H * HC, .K = K, .mode = 0, .group_size = 0 };
        const p_cmb = c.Q4HcCombineParams{ .rows = M, .hidden_size = H, .hc_count = HC };
        const p_fus = c.Q4QmmParams{ .M = M, .N = H, .K = K, .mode = 0, .group_size = 0, .flags = HC };

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, wlow_b, 0, 0);
        c.q4_metal_set_buf(ctx, upw_b, 0, 1);
        c.q4_metal_set_buf(ctx, up_tmp, 0, 2);
        c.q4_metal_set_bytes(ctx, &p_qmm, @sizeOf(c.Q4QmmParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_bf16, (H * HC + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);

        c.q4_metal_set_buf(ctx, norm_b, 0, 0);
        c.q4_metal_set_buf(ctx, up_tmp, 0, 1);
        c.q4_metal_set_buf(ctx, out_ref, 0, 2);
        c.q4_metal_set_bytes(ctx, &p_cmb, @sizeOf(c.Q4HcCombineParams), 3);
        c.q4_metal_dispatch_threadgroups(ctx, k_comb, M, 1, 1, 256, 1, 1);

        c.q4_metal_set_buf(ctx, wlow_b, 0, 0);
        c.q4_metal_set_buf(ctx, norm_b, 0, 1);
        c.q4_metal_set_buf(ctx, upw_b, 0, 2);
        c.q4_metal_set_buf(ctx, out_new, 0, 3);
        c.q4_metal_set_bytes(ctx, &p_fus, @sizeOf(c.Q4QmmParams), 4);
        c.q4_metal_dispatch_threadgroups(ctx, k_fused, (H + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const r0: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_ref).?));
        const r1: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_new).?));
        for (0..M * H) |i| try std.testing.expectEqual(r0[i], r1[i]);
    }
}

test "GPU parity: q4_qsa_attn_nax_sparse_gqa8 matches q4_qsa_attn_gqa8_single across BF16, Q8, and Q4 KV" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_ref = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_gqa8_single");
    const k_nax = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_sparse_gqa8");
    try std.testing.expect(k_prep >= 0 and k_ref >= 0 and k_nax >= 0);

    const T: u32 = 46; // 11 complete 4-token blocks (0..10) + partial tail block 11 (tokens 44..45)
    const H: u32 = 16;
    const KVH: u32 = 2;
    const D: u32 = 256;
    const blk_toks: u32 = 16;
    const num_blks: u32 = 3;
    const max_sel: u32 = 12;

    const qproj_b = c.q4_metal_alloc_shared(ctx, T * H * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_b);
    const kproj_b = c.q4_metal_alloc_shared(ctx, T * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_b);
    const vproj_b = c.q4_metal_alloc_shared(ctx, T * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_b);
    const qn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qn_b);
    const kn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kn_b);
    const q_b = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_b);
    const g_b = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_b);
    const sl_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    const pos_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_b);
    const btbl_b = c.q4_metal_alloc_shared(ctx, num_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_b);
    const sel_blks_b = c.q4_metal_alloc_shared(ctx, T * max_sel * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_blks_b);
    const sel_cnt_b = c.q4_metal_alloc_shared(ctx, T * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_cnt_b);

    const qpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_b).?));
    for (0..T * H * 2 * D) |i| qpp[i] = f32ToBf16(deterministicVal(i + 7));
    const kpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_b).?));
    for (0..T * KVH * D) |i| kpp[i] = f32ToBf16(deterministicVal(i + 23));
    const vpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_b).?));
    for (0..T * KVH * D) |i| vpp[i] = f32ToBf16(deterministicVal(i + 41));
    const qnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qn_b).?));
    const knp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kn_b).?));
    for (0..D) |i| {
        qnp[i] = f32ToBf16(1.0);
        knp[i] = f32ToBf16(1.0);
    }
    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_b).?));
    const sbp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_blks_b).?));
    const scp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_cnt_b).?));
    for (0..T) |t| {
        slp[t] = 0;
        posp[t] = @intCast(t);
        for (0..max_sel) |b| sbp[t * max_sel + b] = 0xFFFFFFFF;
        if (t >= 32) {
            // Select non-contiguous sparse blocks (> 8 blocks to exercise 2+ NAX BKV=32 tiles!) + partial tail block
            const picks = [_]u32{ 0, 2, 3, 5, 6, 7, 1, 4, @intCast(t / 4) };
            for (picks, 0..) |blk_id, bi| sbp[t * max_sel + bi] = blk_id;
            scp[t] = picks.len;
        } else {
            scp[t] = 0;
        }
    }
    const btp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_b).?));
    btp[0] = 2;
    btp[1] = 0;
    btp[2] = 1;

    const ModeCase = struct { mode: u32, slot_bytes: usize };
    const modes = [_]ModeCase{
        .{ .mode = 0, .slot_bytes = 512 },
        .{ .mode = 1, .slot_bytes = 272 },
        .{ .mode = 2, .slot_bytes = 160 },
    };
    for (modes) |mc| {
        const kp_b = c.q4_metal_alloc_shared(ctx, num_blks * KVH * blk_toks * mc.slot_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(kp_b);
        const vp_b = c.q4_metal_alloc_shared(ctx, num_blks * KVH * blk_toks * mc.slot_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(vp_b);
        const out_ref = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out_ref);
        const out_nax = c.q4_metal_alloc_shared(ctx, T * H * D * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out_nax);
        @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(out_ref).?))[0 .. T * H * D * 2], 0);
        @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(out_nax).?))[0 .. T * H * D * 2], 0);

        const p_prep = c.Q4QsaPrepParams{
            .n_tokens = T,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .rotary_dim = 64,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .rope_theta = 10000000.0,
            .eps = 1e-6,
            .kv_mode = mc.mode,
        };
        const row_off: u32 = 32;
        const p_sparse = c.Q4QsaAttnParams{
            .n_tokens = T,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_blks,
            .compress_ratio = 4,
            .max_sel_blocks = max_sel,
            .token_budget = 32,
            .scale = 1.0 / 16.0,
            .kv_mode = mc.mode,
            .flags = row_off << 16,
        };

        c.q4_metal_begin(ctx, 0);
        c.q4_metal_set_buf(ctx, qproj_b, 0, 0);
        c.q4_metal_set_buf(ctx, kproj_b, 0, 1);
        c.q4_metal_set_buf(ctx, vproj_b, 0, 2);
        c.q4_metal_set_buf(ctx, qn_b, 0, 3);
        c.q4_metal_set_buf(ctx, kn_b, 0, 4);
        c.q4_metal_set_buf(ctx, q_b, 0, 5);
        c.q4_metal_set_buf(ctx, g_b, 0, 6);
        c.q4_metal_set_buf(ctx, kp_b, 0, 7);
        c.q4_metal_set_buf(ctx, vp_b, 0, 8);
        c.q4_metal_set_buf(ctx, sl_b, 0, 9);
        c.q4_metal_set_buf(ctx, pos_b, 0, 10);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 11);
        c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
        c.q4_metal_dispatch_threadgroups(ctx, k_prep, H + KVH, T, 1, 32, 1, 1);

        c.q4_metal_set_buf(ctx, q_b, 0, 0);
        c.q4_metal_set_buf(ctx, g_b, 0, 1);
        c.q4_metal_set_buf(ctx, kp_b, 0, 2);
        c.q4_metal_set_buf(ctx, vp_b, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_buf(ctx, pos_b, 0, 5);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_blks_b, 0, 7);
        c.q4_metal_set_buf(ctx, sel_cnt_b, 0, 8);
        c.q4_metal_set_buf(ctx, out_ref, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_sparse, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_ref, KVH, T - row_off, 1, 128, 1, 1);

        c.q4_metal_set_buf(ctx, q_b, 0, 0);
        c.q4_metal_set_buf(ctx, g_b, 0, 1);
        c.q4_metal_set_buf(ctx, kp_b, 0, 2);
        c.q4_metal_set_buf(ctx, vp_b, 0, 3);
        c.q4_metal_set_buf(ctx, sl_b, 0, 4);
        c.q4_metal_set_buf(ctx, pos_b, 0, 5);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_blks_b, 0, 7);
        c.q4_metal_set_buf(ctx, sel_cnt_b, 0, 8);
        c.q4_metal_set_buf(ctx, out_nax, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_sparse, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_nax, KVH, T - row_off, 1, 128, 1, 1);
        _ = c.q4_metal_commit_wait(ctx);

        const orp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_ref).?));
        const onp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_nax).?));
        var max_err: f32 = 0;
        for (row_off * H * D..T * H * D) |i| {
            const e = @abs(bf16ToF32(onp[i]) - bf16ToF32(orp[i]));
            if (e > max_err) max_err = e;
        }
        try std.testing.expect(max_err < 0.02);
    }
}

test "GPU parity: q4_qsa_idx_select_topk ascending block-ID sort and PipelineInfo gates" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_idx3 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_select_topk");
    const k_range = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_sparse_gqa8_range");
    const k_comb = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_range_combine");
    try std.testing.expect(k_idx3 >= 0 and k_range >= 0 and k_comb >= 0);

    // Static PipelineInfo occupancy & SRAM resource gates
    const info_idx3 = try c.checkPipelineGate(ctx, k_idx3, 256, 32_768);
    const info_range = try c.checkPipelineGate(ctx, k_range, 128, 32_768);
    const info_comb = try c.checkPipelineGate(ctx, k_comb, 32, 0);
    std.debug.print(
        "[PIPE] idx3(max_t={d},sram={d}B) range(max_t={d},sram={d}B) combine(max_t={d},sram={d}B)\n",
        .{
            info_idx3.max_threads_per_threadgroup,  info_idx3.static_threadgroup_memory_len,
            info_range.max_threads_per_threadgroup, info_range.static_threadgroup_memory_len,
            info_comb.max_threads_per_threadgroup,  info_comb.static_threadgroup_memory_len,
        },
    );

    // Verify q4_qsa_idx_select_topk at max_pos >= 36,000 produces strictly ascending block IDs matching bit-locked top-512 set!
    const M: u32 = 8;
    const max_seq_len: u32 = 40_960;
    const max_blocks: u32 = max_seq_len / 4; // 10,240 compressed 4-token blocks
    const max_blocks_per_seq: u32 = max_seq_len / 16; // 2,560 physical 16-token KV blocks
    const idx_heads: u32 = 4;
    const idx_dim: u32 = 128;
    const topk: u32 = 512;
    const max_sel: u32 = topk + 1;

    const qidx_b = c.q4_metal_alloc_shared(ctx, M * idx_heads * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qidx_b);
    const blkk_b = c.q4_metal_alloc_shared(ctx, max_blocks * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(blkk_b);
    const slot_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(slot_b);
    const pos_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_b);
    const btbl_b = c.q4_metal_alloc_shared(ctx, max_blocks_per_seq * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_b);
    const sel_asc_b = c.q4_metal_alloc_shared(ctx, M * max_sel * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_asc_b);
    const cnt_asc_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cnt_asc_b);
    const sel_bit_b = c.q4_metal_alloc_shared(ctx, M * max_sel * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_bit_b);
    const cnt_bit_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(cnt_bit_b);

    const qip: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qidx_b).?));
    for (0..M * idx_heads * idx_dim) |i| qip[i] = f32ToBf16(deterministicVal(i + 17));
    const bkp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(blkk_b).?));
    for (0..max_blocks * idx_dim) |i| bkp[i] = f32ToBf16(deterministicVal(i + 911));
    const btblp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_b).?));
    for (0..max_blocks_per_seq) |bi| btblp[bi] = @intCast((bi * 797 + 31) % max_blocks_per_seq);
    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(slot_b).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_b).?));
    for (0..M) |r| {
        slp[r] = 0;
        posp[r] = @intCast(36_000 + r);
    }

    const p_asc = c.Q4QsaIdxParams{
        .n_tokens = M,
        .n_heads = idx_heads,
        .head_dim = idx_dim,
        .rotary_dim = 64,
        .compress_ratio = 4,
        .block_topk = topk,
        .max_blocks_per_seq = max_blocks_per_seq,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
        .flags = 0,
    };
    var p_bit = p_asc;
    p_bit.flags = 1;

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, qidx_b, 0, 0);
    c.q4_metal_set_buf(ctx, blkk_b, 0, 1);
    c.q4_metal_set_buf(ctx, sel_asc_b, 0, 2);
    c.q4_metal_set_buf(ctx, cnt_asc_b, 0, 3);
    c.q4_metal_set_buf(ctx, slot_b, 0, 4);
    c.q4_metal_set_buf(ctx, pos_b, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
    c.q4_metal_set_bytes(ctx, &p_asc, @sizeOf(c.Q4QsaIdxParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx3, M, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, qidx_b, 0, 0);
    c.q4_metal_set_buf(ctx, blkk_b, 0, 1);
    c.q4_metal_set_buf(ctx, sel_bit_b, 0, 2);
    c.q4_metal_set_buf(ctx, cnt_bit_b, 0, 3);
    c.q4_metal_set_buf(ctx, slot_b, 0, 4);
    c.q4_metal_set_buf(ctx, pos_b, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
    c.q4_metal_set_bytes(ctx, &p_bit, @sizeOf(c.Q4QsaIdxParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx3, M, 1, 1, 256, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const sel_asc: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_asc_b).?));
    const cnt_asc: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cnt_asc_b).?));
    const sel_bit: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_bit_b).?));
    const cnt_bit: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(cnt_bit_b).?));

    const tmp = try alloc.alloc(u32, topk);
    defer alloc.free(tmp);
    var saw_reordered = false;
    for (0..M) |r| {
        const expected_n_complete: u32 = (posp[r] + 1) / 4;
        try std.testing.expectEqual(max_sel, cnt_asc[r]);
        try std.testing.expectEqual(max_sel, cnt_bit[r]);
        const row_asc = sel_asc[r * max_sel .. (r + 1) * max_sel];
        const row_bit = sel_bit[r * max_sel .. (r + 1) * max_sel];
        try std.testing.expectEqual(expected_n_complete, row_asc[topk]);
        try std.testing.expectEqual(expected_n_complete, row_bit[topk]);

        // All 513 entries in flash mode must be strictly ascending!
        for (0..topk) |i| {
            try std.testing.expect(row_asc[i] < row_asc[i + 1]);
            if (row_bit[i] > row_bit[i + 1]) saw_reordered = true;
        }
        // Set equality with bit-locked top-512!
        @memcpy(tmp, row_bit[0..topk]);
        std.mem.sort(u32, tmp, {}, std.sort.asc(u32));
        for (0..topk) |i| {
            try std.testing.expectEqual(tmp[i], row_asc[i]);
        }
    }
    try std.testing.expect(saw_reordered);
}

test "GPU parity: q4_qsa_attn_nax_sparse_gqa8_range + combine matches single-pass at max_pos >= 36K across BF16, Q8, and Q4 KV" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_single = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_sparse_gqa8");
    const k_range = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_sparse_gqa8_range");
    const k_comb = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_range_combine");
    try std.testing.expect(k_prep >= 0 and k_single >= 0 and k_range >= 0 and k_comb >= 0);

    const pos0: u32 = 36_000;
    const M: u32 = 80; // >= 64 sparse rows; covers spread + single-range-only edge cases + sub-batching!
    const total_ctx: u32 = pos0 + M; // 36,080 tokens (`max_pos = 36,079`)
    const max_pos: u32 = total_ctx - 1;
    const total_logical_blks: u32 = (max_pos >> 2) + 1; // 9,020
    const H: u32 = 16;
    const KVH: u32 = 2;
    const D: u32 = 256;
    const blk_toks: u32 = 16;
    const num_pages: u32 = (total_ctx + blk_toks - 1) / blk_toks; // 2,255
    const max_sel: u32 = 513;
    const num_ranges: u32 = 4;
    const prep_chunk: u32 = 2048;

    const qproj_b = c.q4_metal_alloc_shared(ctx, prep_chunk * H * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_b);
    const kproj_b = c.q4_metal_alloc_shared(ctx, prep_chunk * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_b);
    const vproj_b = c.q4_metal_alloc_shared(ctx, prep_chunk * KVH * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_b);
    const qn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qn_b);
    const kn_b = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kn_b);
    const q_b = c.q4_metal_alloc_shared(ctx, prep_chunk * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_b);
    const g_b = c.q4_metal_alloc_shared(ctx, prep_chunk * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_b);
    const sl_all_b = c.q4_metal_alloc_shared(ctx, total_ctx * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_all_b);
    const pos_all_b = c.q4_metal_alloc_shared(ctx, total_ctx * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_all_b);
    const btbl_b = c.q4_metal_alloc_shared(ctx, num_pages * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_b);
    const sel_blks_b = c.q4_metal_alloc_shared(ctx, M * max_sel * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_blks_b);
    const sel_cnt_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_cnt_b);
    const range_o_b = c.q4_metal_alloc_shared(ctx, 48 * H * num_ranges * D * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(range_o_b);
    const range_ml_b = c.q4_metal_alloc_shared(ctx, 48 * H * num_ranges * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(range_ml_b);

    const qpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_b).?));
    for (0..prep_chunk * H * 2 * D) |i| qpp[i] = f32ToBf16(deterministicVal(i + 13));
    const kpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_b).?));
    for (0..prep_chunk * KVH * D) |i| kpp[i] = f32ToBf16(deterministicVal(i + 29));
    const vpp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_b).?));
    for (0..prep_chunk * KVH * D) |i| vpp[i] = f32ToBf16(deterministicVal(i + 47));
    const qnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qn_b).?));
    const knp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kn_b).?));
    for (0..D) |i| {
        qnp[i] = f32ToBf16(1.0);
        knp[i] = f32ToBf16(1.0);
    }

    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_all_b).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_all_b).?));
    for (0..total_ctx) |t| {
        slp[t] = 0;
        posp[t] = @intCast(t);
    }
    // Bijective permuted physical page table (`gcd(131, 2255) == 1`)
    const btp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_b).?));
    for (0..num_pages) |pg| {
        btp[pg] = @intCast((pg * 131 + 7) % num_pages);
    }

    // Build ascending-sorted `sel_blocks` covering:
    // - rows 0..63: 512 blocks distributed across all 4 ranges + partial tail block `n_complete`
    // - rows 64..67: ALL selected blocks in Range 0 ONLY (Ranges 1, 2, 3 empty!)
    // - rows 68..71: ALL selected blocks in Range 1 ONLY (Ranges 0, 2, 3 empty!)
    // - rows 72..75: ALL selected blocks in Range 2 ONLY (Ranges 0, 1, 3 empty!)
    // - rows 76..79: ALL selected blocks in Range 3 ONLY (Ranges 0, 1, 2 empty!)
    const sbp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_blks_b).?));
    const scp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_cnt_b).?));
    const b1: u32 = total_logical_blks / 4;
    const b2: u32 = (2 * total_logical_blks) / 4;
    const b3: u32 = (3 * total_logical_blks) / 4;
    for (0..M) |r| {
        const pos_r: u32 = pos0 + @as(u32, @intCast(r));
        const n_complete: u32 = (pos_r + 1) / 4;
        const row_s = sbp[r * max_sel .. (r + 1) * max_sel];
        for (row_s) |*v| v.* = 0xFFFFFFFF;
        if (r < 64) {
            // 512 strictly ascending blocks spread across `[0 .. n_complete)` + tail `n_complete`
            const stride: u32 = (n_complete - 1) / 512;
            const phase: u32 = @intCast(r % stride);
            for (0..512) |bi| {
                row_s[bi] = @intCast(bi * stride + phase);
            }
            row_s[512] = n_complete;
            scp[r] = 513;
        } else {
            const target_range: u32 = @intCast((r - 64) / 4); // 0, 1, 2, 3
            const r_lo: u32 = switch (target_range) {
                0 => 0,
                1 => b1,
                2 => b2,
                else => b3,
            };
            const r_hi: u32 = switch (target_range) {
                0 => b1,
                1 => b2,
                2 => b3,
                else => n_complete,
            };
            const span: u32 = r_hi - r_lo;
            const step: u32 = @max(@as(u32, 1), span / 512);
            const off: u32 = @intCast((r - 64) % 4);
            for (0..512) |bi| {
                const candidate = r_lo + @as(u32, @intCast(bi)) * step + off;
                row_s[bi] = @min(candidate, r_hi - 1 - @as(u32, @intCast(511 - bi)));
            }
            if (target_range == 3) {
                row_s[512] = n_complete;
                scp[r] = 513;
            } else {
                // Keep ALL selected blocks strictly inside `target_range` so the other 3 ranges are 100% empty!
                scp[r] = 512;
            }
        }
        // Assert test fixture itself is strictly ascending
        for (0..scp[r] - 1) |bi| {
            try std.testing.expect(row_s[bi] < row_s[bi + 1]);
        }
    }

    const ModeCase = struct { name: []const u8, mode: u32, slot_bytes: usize };
    const modes = [_]ModeCase{
        .{ .name = "BF16", .mode = 0, .slot_bytes = 512 },
        .{ .name = "Q8", .mode = 1, .slot_bytes = 272 },
        .{ .name = "Q4", .mode = 2, .slot_bytes = 160 },
    };

    for (modes) |mc| {
        const kp_b = c.q4_metal_alloc_shared(ctx, @as(usize, num_pages) * KVH * blk_toks * mc.slot_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(kp_b);
        const vp_b = c.q4_metal_alloc_shared(ctx, @as(usize, num_pages) * KVH * blk_toks * mc.slot_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(vp_b);
        const out_single = c.q4_metal_alloc_shared(ctx, M * H * D * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out_single);
        const out_range = c.q4_metal_alloc_shared(ctx, M * H * D * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out_range);
        @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(out_single).?))[0 .. M * H * D * 2], 0);
        @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(out_range).?))[0 .. M * H * D * 2], 0);

        // Poison `range_o` with NaNs (`0x7FC00000`) to verify empty slices never leak stale/NaN memory!
        const ro_u32: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(range_o_b).?));
        for (0..48 * H * num_ranges * D) |i| ro_u32[i] = 0x7FC0_0000;

        c.q4_metal_begin(ctx, 0);
        // Populate all 36,000 prefix KV tokens in 2048-token chunks, then final M=80 query tokens (writes `q_b`, `g_b`)
        var t_off: u32 = 0;
        while (t_off < pos0) {
            const cnt: u32 = @min(prep_chunk, pos0 - t_off);
            const p_prep = c.Q4QsaPrepParams{
                .n_tokens = cnt,
                .n_heads = H,
                .n_kv_heads = KVH,
                .head_dim = D,
                .rotary_dim = 64,
                .kv_block_tokens = blk_toks,
                .max_blocks_per_seq = num_pages,
                .rope_theta = 10_000_000.0,
                .eps = 1e-6,
                .kv_mode = mc.mode,
            };
            c.q4_metal_set_buf(ctx, qproj_b, 0, 0);
            c.q4_metal_set_buf(ctx, kproj_b, 0, 1);
            c.q4_metal_set_buf(ctx, vproj_b, 0, 2);
            c.q4_metal_set_buf(ctx, qn_b, 0, 3);
            c.q4_metal_set_buf(ctx, kn_b, 0, 4);
            c.q4_metal_set_buf(ctx, q_b, 0, 5);
            c.q4_metal_set_buf(ctx, g_b, 0, 6);
            c.q4_metal_set_buf(ctx, kp_b, 0, 7);
            c.q4_metal_set_buf(ctx, vp_b, 0, 8);
            c.q4_metal_set_buf(ctx, sl_all_b, @as(usize, t_off) * 4, 9);
            c.q4_metal_set_buf(ctx, pos_all_b, @as(usize, t_off) * 4, 10);
            c.q4_metal_set_buf(ctx, btbl_b, 0, 11);
            c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
            c.q4_metal_dispatch_threadgroups(ctx, k_prep, H + KVH, cnt, 1, 32, 1, 1);
            t_off += cnt;
        }
        // Final M=80 query tokens at `pos = 36,000..36,079` -> fills `q_b[0..M]`, `g_b[0..M]` and appends KV
        {
            const p_prep_q = c.Q4QsaPrepParams{
                .n_tokens = M,
                .n_heads = H,
                .n_kv_heads = KVH,
                .head_dim = D,
                .rotary_dim = 64,
                .kv_block_tokens = blk_toks,
                .max_blocks_per_seq = num_pages,
                .rope_theta = 10_000_000.0,
                .eps = 1e-6,
                .kv_mode = mc.mode,
            };
            c.q4_metal_set_buf(ctx, qproj_b, 0, 0);
            c.q4_metal_set_buf(ctx, kproj_b, 0, 1);
            c.q4_metal_set_buf(ctx, vproj_b, 0, 2);
            c.q4_metal_set_buf(ctx, qn_b, 0, 3);
            c.q4_metal_set_buf(ctx, kn_b, 0, 4);
            c.q4_metal_set_buf(ctx, q_b, 0, 5);
            c.q4_metal_set_buf(ctx, g_b, 0, 6);
            c.q4_metal_set_buf(ctx, kp_b, 0, 7);
            c.q4_metal_set_buf(ctx, vp_b, 0, 8);
            c.q4_metal_set_buf(ctx, sl_all_b, @as(usize, pos0) * 4, 9);
            c.q4_metal_set_buf(ctx, pos_all_b, @as(usize, pos0) * 4, 10);
            c.q4_metal_set_buf(ctx, btbl_b, 0, 11);
            c.q4_metal_set_bytes(ctx, &p_prep_q, @sizeOf(c.Q4QsaPrepParams), 12);
            c.q4_metal_dispatch_threadgroups(ctx, k_prep, H + KVH, M, 1, 32, 1, 1);
        }

        // Reference: single-pass `q4_qsa_attn_nax_sparse_gqa8`
        const p_single = c.Q4QsaAttnParams{
            .n_tokens = M,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_pages,
            .compress_ratio = 4,
            .max_sel_blocks = max_sel,
            .token_budget = 2048,
            .scale = 1.0 / 16.0,
            .kv_mode = mc.mode,
            .flags = 0,
        };
        c.q4_metal_set_buf(ctx, q_b, 0, 0);
        c.q4_metal_set_buf(ctx, g_b, 0, 1);
        c.q4_metal_set_buf(ctx, kp_b, 0, 2);
        c.q4_metal_set_buf(ctx, vp_b, 0, 3);
        c.q4_metal_set_buf(ctx, sl_all_b, @as(usize, pos0) * 4, 4);
        c.q4_metal_set_buf(ctx, pos_all_b, @as(usize, pos0) * 4, 5);
        c.q4_metal_set_buf(ctx, btbl_b, 0, 6);
        c.q4_metal_set_buf(ctx, sel_blks_b, 0, 7);
        c.q4_metal_set_buf(ctx, sel_cnt_b, 0, 8);
        c.q4_metal_set_buf(ctx, out_single, 0, 9);
        c.q4_metal_set_bytes(ctx, &p_single, @sizeOf(c.Q4QsaAttnParams), 10);
        c.q4_metal_dispatch_threadgroups(ctx, k_single, KVH, M, 1, 128, 1, 1);

        // Candidate: 1D KV-address-range SLC-sliced `range` + `combine` in 2 sub-batch waves (48 + 32 = 80 rows!)
        const waves = [_][2]u32{ .{ 0, 48 }, .{ 48, 32 } };
        for (waves) |w| {
            const p_range = c.Q4QsaRangeParams{
                .n_tokens = M,
                .row_offset = w[0],
                .sub_rows = w[1],
                .num_ranges = num_ranges,
                .total_logical_blks = total_logical_blks,
                .n_heads = H,
                .n_kv_heads = KVH,
                .head_dim = D,
                .kv_block_tokens = blk_toks,
                .max_blocks_per_seq = num_pages,
                .max_sel_blocks = max_sel,
                .kv_mode = mc.mode,
                .scale = 1.0 / 16.0,
                .flags = 0,
            };
            c.q4_metal_set_buf(ctx, q_b, 0, 0);
            c.q4_metal_set_buf(ctx, kp_b, 0, 1);
            c.q4_metal_set_buf(ctx, vp_b, 0, 2);
            c.q4_metal_set_buf(ctx, sl_all_b, @as(usize, pos0) * 4, 3);
            c.q4_metal_set_buf(ctx, pos_all_b, @as(usize, pos0) * 4, 4);
            c.q4_metal_set_buf(ctx, btbl_b, 0, 5);
            c.q4_metal_set_buf(ctx, sel_blks_b, 0, 6);
            c.q4_metal_set_buf(ctx, sel_cnt_b, 0, 7);
            c.q4_metal_set_buf(ctx, range_o_b, 0, 8);
            c.q4_metal_set_buf(ctx, range_ml_b, 0, 9);
            c.q4_metal_set_bytes(ctx, &p_range, @sizeOf(c.Q4QsaRangeParams), 10);
            c.q4_metal_dispatch_threadgroups(ctx, k_range, KVH * num_ranges * w[1], 1, 1, 128, 1, 1);

            c.q4_metal_set_buf(ctx, range_o_b, 0, 0);
            c.q4_metal_set_buf(ctx, range_ml_b, 0, 1);
            c.q4_metal_set_buf(ctx, g_b, 0, 2);
            c.q4_metal_set_buf(ctx, out_range, 0, 3);
            c.q4_metal_set_bytes(ctx, &p_range, @sizeOf(c.Q4QsaRangeParams), 4);
            c.q4_metal_dispatch_threadgroups(ctx, k_comb, H, w[1], 1, 32, 1, 1);
        }
        _ = c.q4_metal_commit_wait(ctx);

        const osp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_single).?));
        const orp: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_range).?));
        var nan_cnt: usize = 0;
        var max_abs_diff: f32 = 0.0;
        var dot_ab: f64 = 0.0;
        var norm_a: f64 = 0.0;
        var norm_b: f64 = 0.0;
        for (0..M * H * D) |i| {
            const a = bf16ToF32(osp[i]);
            const b = bf16ToF32(orp[i]);
            if (std.math.isNan(b) or std.math.isInf(b)) nan_cnt += 1;
            const d = @abs(a - b);
            if (d > max_abs_diff) max_abs_diff = d;
            dot_ab += @as(f64, a) * @as(f64, b);
            norm_a += @as(f64, a) * @as(f64, a);
            norm_b += @as(f64, b) * @as(f64, b);
        }
        const cosine: f64 = dot_ab / (@sqrt(norm_a) * @sqrt(norm_b));
        const rms_a: f64 = @sqrt(norm_a / @as(f64, @floatFromInt(M * H * D)));
        std.debug.print(
            "[RANGE-PARITY] mode={s} max_pos={d} rows={d} rms={d:.5} nans={d} cosine={d:.7} max_abs_diff={d:.6}\n",
            .{ mc.name, max_pos, M, rms_a, nan_cnt, cosine, max_abs_diff },
        );
        try std.testing.expect(rms_a > 0.01);
        try std.testing.expectEqual(@as(usize, 0), nan_cnt);
        try std.testing.expect(cosine >= 0.9999);
        try std.testing.expect(max_abs_diff < 2e-3);
    }
}

fn fillNonZeroBench(bytes: []u8, seed: u64) void {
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

fn medianIqrBench(samples: []f64) struct { median: f64, iqr: f64 } {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    const med = if (samples.len % 2 == 1) samples[mid] else 0.5 * (samples[mid - 1] + samples[mid]);
    const q1 = samples[samples.len / 4];
    const q3 = samples[(samples.len * 3) / 4];
    return .{ .median = med, .iqr = q3 - q1 };
}

test "GPU pairedAbba benchmark: 1D KV-address-range SLC slicing on 64K and 128K sparse QSA attention kernel (M=512)" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_flush = c.q4_metal_get_kernel(ctx, "q4_bench_bw_copy");
    const k_single = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_sparse_gqa8");
    const k_range = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_sparse_gqa8_range");
    const k_comb = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_nax_range_combine");
    try std.testing.expect(k_flush >= 0 and k_single >= 0 and k_range >= 0 and k_comb >= 0);

    // 256 MiB non-zero SLC flush buffers (512 MiB R+W traffic -> completely evicts Apple Silicon SLC!)
    const flush_bytes: usize = 256 << 20;
    const flush_src = c.q4_metal_alloc_shared(ctx, flush_bytes) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(flush_src);
    const flush_dst = c.q4_metal_alloc_shared(ctx, flush_bytes) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(flush_dst);
    fillNonZeroBench(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(flush_src).?))[0..flush_bytes], 0xA11CE5EED);
    fillNonZeroBench(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(flush_dst).?))[0..flush_bytes], 0xB0B5EED99);
    const flush_p = c.Q4BwProbeParams{ .n_vec4 = @intCast(flush_bytes / 16) };

    const M: u32 = 512;
    const H: u32 = 16;
    const KVH: u32 = 2;
    const D: u32 = 256;
    const blk_toks: u32 = 16;
    const max_sel: u32 = 513;
    const num_ranges: u32 = 4;

    const q_b = c.q4_metal_alloc_shared(ctx, M * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_b);
    const g_b = c.q4_metal_alloc_shared(ctx, M * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_b);
    const sl_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sl_b);
    const pos_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_b);
    const sel_unsorted_b = c.q4_metal_alloc_shared(ctx, M * max_sel * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_unsorted_b);
    const sel_sorted_b = c.q4_metal_alloc_shared(ctx, M * max_sel * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_sorted_b);
    const sel_cnt_b = c.q4_metal_alloc_shared(ctx, M * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_cnt_b);
    const out_b = c.q4_metal_alloc_shared(ctx, M * H * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_b);
    const range_o_b = c.q4_metal_alloc_shared(ctx, M * H * num_ranges * D * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(range_o_b);
    const range_ml_b = c.q4_metal_alloc_shared(ctx, M * H * num_ranges * 8) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(range_ml_b);

    const qp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(q_b).?));
    const gp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(g_b).?));
    for (0..M * H * D) |i| {
        qp[i] = f32ToBf16(deterministicVal(i + 5));
        gp[i] = f32ToBf16(deterministicVal(i + 19));
    }

    const slp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sl_b).?));
    const posp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_b).?));
    const scp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_cnt_b).?));

    const ctx_lens = [_]u32{ 65_536, 131_072 };
    for (ctx_lens) |ctx_len| {
        const num_pages: u32 = ctx_len / blk_toks;
        const max_pos: u32 = ctx_len - 1;
        const total_logical_blks: u32 = (max_pos >> 2) + 1;
        const kv_bytes: usize = @as(usize, num_pages) * KVH * blk_toks * D * 2;

        const kp_b = c.q4_metal_alloc_shared(ctx, kv_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(kp_b);
        const vp_b = c.q4_metal_alloc_shared(ctx, kv_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(vp_b);
        const btbl_b = c.q4_metal_alloc_shared(ctx, num_pages * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(btbl_b);

        // Non-zero bounded BF16 values (`0x3c00..0x3f7f` -> small finite positive/negative floats, zero compression!)
        const k_u16: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kp_b).?));
        const v_u16: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vp_b).?));
        var rng = std.Random.Xoshiro256.init(0x51C0_0001 ^ ctx_len);
        for (0..kv_bytes / 2) |i| {
            const r0 = rng.random().int(u16);
            const r1 = rng.random().int(u16);
            // Finite BF16 in +/- [0.0625, 0.5)
            k_u16[i] = (r0 & 0x807F) | 0x3D80;
            v_u16[i] = (r1 & 0x807F) | 0x3D80;
        }
        const btp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_b).?));
        for (0..num_pages) |pg| btp[pg] = @intCast(pg);

        const pos0: u32 = ctx_len - M;
        const sub_unsorted: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_unsorted_b).?));
        const sub_sorted: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_sorted_b).?));
        for (0..M) |r| {
            slp[r] = 0;
            posp[r] = pos0 + @as(u32, @intCast(r));
            scp[r] = max_sel;
            const n_complete: u32 = (posp[r] + 1) / 4;
            const u_row = sub_unsorted[r * max_sel .. (r + 1) * max_sel];
            const s_row = sub_sorted[r * max_sel .. (r + 1) * max_sel];
            // Realistic score-ordered selection across `[0..n_complete)`:
            // mix of shared attention sinks/hot blocks + pseudo-random blocks across full context!
            for (0..512) |bi| {
                const blk: u32 = if (bi < 32)
                    @intCast(bi)
                else if (bi < 96)
                    n_complete - 64 + @as(u32, @intCast(bi - 32))
                else
                    @intCast((rng.random().int(u32) % (n_complete - 96)) + 32);
                u_row[bi] = blk;
                s_row[bi] = blk;
            }
            // Shuffle `u_row[0..512]` to simulate descending score order; sort `s_row[0..512]` ascending!
            rng.random().shuffle(u32, u_row[0..512]);
            std.mem.sort(u32, s_row[0..512], {}, std.sort.asc(u32));
            u_row[512] = n_complete;
            s_row[512] = n_complete;
        }

        const p_single = c.Q4QsaAttnParams{
            .n_tokens = M,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_pages,
            .compress_ratio = 4,
            .max_sel_blocks = max_sel,
            .token_budget = 2048,
            .scale = 1.0 / 16.0,
            .kv_mode = 0,
            .flags = 0,
        };
        const p_range = c.Q4QsaRangeParams{
            .n_tokens = M,
            .row_offset = 0,
            .sub_rows = M,
            .num_ranges = num_ranges,
            .total_logical_blks = total_logical_blks,
            .n_heads = H,
            .n_kv_heads = KVH,
            .head_dim = D,
            .kv_block_tokens = blk_toks,
            .max_blocks_per_seq = num_pages,
            .max_sel_blocks = max_sel,
            .kv_mode = 0,
            .scale = 1.0 / 16.0,
            .flags = 0,
        };

        const runFlush = struct {
            fn go(mctx: *c.Q4MetalCtx, kf: c_int, s: *c.Q4MetalBuf, d: *c.Q4MetalBuf, fp: *const c.Q4BwProbeParams) void {
                c.q4_metal_begin(mctx, 0);
                c.q4_metal_set_buf(mctx, s, 0, 0);
                c.q4_metal_set_buf(mctx, d, 0, 1);
                c.q4_metal_set_bytes(mctx, fp, @sizeOf(c.Q4BwProbeParams), 2);
                c.q4_metal_dispatch_threadgroups(mctx, kf, 1024, 1, 1, 256, 1, 1);
                _ = c.q4_metal_commit_wait(mctx);
            }
        }.go;

        const runSingle = struct {
            fn go(
                mctx: *c.Q4MetalCtx,
                ks: c_int,
                qb: *c.Q4MetalBuf,
                gb: *c.Q4MetalBuf,
                kpb: *c.Q4MetalBuf,
                vpb: *c.Q4MetalBuf,
                slb: *c.Q4MetalBuf,
                posb: *c.Q4MetalBuf,
                btb: *c.Q4MetalBuf,
                selb: *c.Q4MetalBuf,
                scb: *c.Q4MetalBuf,
                outb: *c.Q4MetalBuf,
                ps: *const c.Q4QsaAttnParams,
            ) f64 {
                c.q4_metal_begin(mctx, 0);
                c.q4_metal_set_buf(mctx, qb, 0, 0);
                c.q4_metal_set_buf(mctx, gb, 0, 1);
                c.q4_metal_set_buf(mctx, kpb, 0, 2);
                c.q4_metal_set_buf(mctx, vpb, 0, 3);
                c.q4_metal_set_buf(mctx, slb, 0, 4);
                c.q4_metal_set_buf(mctx, posb, 0, 5);
                c.q4_metal_set_buf(mctx, btb, 0, 6);
                c.q4_metal_set_buf(mctx, selb, 0, 7);
                c.q4_metal_set_buf(mctx, scb, 0, 8);
                c.q4_metal_set_buf(mctx, outb, 0, 9);
                c.q4_metal_set_bytes(mctx, ps, @sizeOf(c.Q4QsaAttnParams), 10);
                c.q4_metal_dispatch_threadgroups(mctx, ks, KVH, M, 1, 128, 1, 1);
                return c.q4_metal_commit_wait(mctx);
            }
        }.go;

        const runRange = struct {
            fn go(
                mctx: *c.Q4MetalCtx,
                kr: c_int,
                kc: c_int,
                qb: *c.Q4MetalBuf,
                gb: *c.Q4MetalBuf,
                kpb: *c.Q4MetalBuf,
                vpb: *c.Q4MetalBuf,
                slb: *c.Q4MetalBuf,
                posb: *c.Q4MetalBuf,
                btb: *c.Q4MetalBuf,
                selb: *c.Q4MetalBuf,
                scb: *c.Q4MetalBuf,
                rob: *c.Q4MetalBuf,
                rmlb: *c.Q4MetalBuf,
                outb: *c.Q4MetalBuf,
                pr: *const c.Q4QsaRangeParams,
            ) f64 {
                c.q4_metal_begin(mctx, 0);
                c.q4_metal_set_buf(mctx, qb, 0, 0);
                c.q4_metal_set_buf(mctx, kpb, 0, 1);
                c.q4_metal_set_buf(mctx, vpb, 0, 2);
                c.q4_metal_set_buf(mctx, slb, 0, 3);
                c.q4_metal_set_buf(mctx, posb, 0, 4);
                c.q4_metal_set_buf(mctx, btb, 0, 5);
                c.q4_metal_set_buf(mctx, selb, 0, 6);
                c.q4_metal_set_buf(mctx, scb, 0, 7);
                c.q4_metal_set_buf(mctx, rob, 0, 8);
                c.q4_metal_set_buf(mctx, rmlb, 0, 9);
                c.q4_metal_set_bytes(mctx, pr, @sizeOf(c.Q4QsaRangeParams), 10);
                c.q4_metal_dispatch_threadgroups(mctx, kr, KVH * num_ranges * M, 1, 1, 128, 1, 1);

                c.q4_metal_set_buf(mctx, rob, 0, 0);
                c.q4_metal_set_buf(mctx, rmlb, 0, 1);
                c.q4_metal_set_buf(mctx, gb, 0, 2);
                c.q4_metal_set_buf(mctx, outb, 0, 3);
                c.q4_metal_set_bytes(mctx, pr, @sizeOf(c.Q4QsaRangeParams), 4);
                c.q4_metal_dispatch_threadgroups(mctx, kc, H, M, 1, 32, 1, 1);
                return c.q4_metal_commit_wait(mctx);
            }
        }.go;

        // Warmup (3 iterations each to stabilize GPU P-state clocks before A-B-B-A!)
        for (0..3) |_| {
            _ = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_unsorted_b, sel_cnt_b, out_b, &p_single);
            _ = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, out_b, &p_single);
            _ = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
        }

        // 1) Paired A-B-B-A / B-A-A-B: unsorted single-pass (control) vs ascending-sorted 1D R=4 range-split (candidate)
        const pairs: usize = 8;
        var ctl_a: [pairs]f64 = undefined;
        var ctl_b: [pairs]f64 = undefined;
        var cand_a: [pairs]f64 = undefined;
        var cand_b: [pairs]f64 = undefined;
        for (0..pairs) |i| {
            if ((i % 2) == 0) {
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                ctl_a[i] = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_unsorted_b, sel_cnt_b, out_b, &p_single);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                cand_a[i] = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                cand_b[i] = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                ctl_b[i] = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_unsorted_b, sel_cnt_b, out_b, &p_single);
            } else {
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                cand_a[i] = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                ctl_a[i] = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_unsorted_b, sel_cnt_b, out_b, &p_single);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                ctl_b[i] = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_unsorted_b, sel_cnt_b, out_b, &p_single);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                cand_b[i] = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
            }
        }
        var all_ctl: [pairs * 2]f64 = undefined;
        var all_cand: [pairs * 2]f64 = undefined;
        for (0..pairs) |i| {
            all_ctl[2 * i] = ctl_a[i];
            all_ctl[2 * i + 1] = ctl_b[i];
            all_cand[2 * i] = cand_a[i];
            all_cand[2 * i + 1] = cand_b[i];
        }
        const med1 = medianIqrBench(&ctl_a).median;
        const med2 = medianIqrBench(&ctl_b).median;
        const aa_noise = @abs(med1 - med2) / @max(med1, 1e-9);
        const ctl_s = medianIqrBench(&all_ctl);
        const cand_s = medianIqrBench(&all_cand);
        const speedup = ctl_s.median / @max(cand_s.median, 1e-9);
        std.debug.print(
            "[ABBA-SLC] ctx={d} M={d} unsorted_2d={d:.3}ms (iqr={d:.3}) range_1d={d:.3}ms (iqr={d:.3}) speedup={d:.3}x aa_noise={d:.3}%\n",
            .{ ctx_len, M, ctl_s.median, ctl_s.iqr, cand_s.median, cand_s.iqr, speedup, aa_noise * 100.0 },
        );

        // 2) Isolate 1D range-slicing gain over ascending-sorted 2D single-pass
        for (0..pairs) |i| {
            if ((i % 2) == 0) {
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                ctl_a[i] = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, out_b, &p_single);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                cand_a[i] = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                cand_b[i] = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                ctl_b[i] = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, out_b, &p_single);
            } else {
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                cand_a[i] = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                ctl_a[i] = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, out_b, &p_single);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                ctl_b[i] = runSingle(ctx, k_single, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, out_b, &p_single);
                runFlush(ctx, k_flush, flush_src, flush_dst, &flush_p);
                cand_b[i] = runRange(ctx, k_range, k_comb, q_b, g_b, kp_b, vp_b, sl_b, pos_b, btbl_b, sel_sorted_b, sel_cnt_b, range_o_b, range_ml_b, out_b, &p_range);
            }
        }
        for (0..pairs) |i| {
            all_ctl[2 * i] = ctl_a[i];
            all_ctl[2 * i + 1] = ctl_b[i];
            all_cand[2 * i] = cand_a[i];
            all_cand[2 * i + 1] = cand_b[i];
        }
        const smed1 = medianIqrBench(&ctl_a).median;
        const smed2 = medianIqrBench(&ctl_b).median;
        const saa_noise = @abs(smed1 - smed2) / @max(smed1, 1e-9);
        const sctl_s = medianIqrBench(&all_ctl);
        const scand_s = medianIqrBench(&all_cand);
        const sspeedup = sctl_s.median / @max(scand_s.median, 1e-9);
        std.debug.print(
            "[ABBA-SLC-ISO] ctx={d} M={d} sorted_2d={d:.3}ms (iqr={d:.3}) range_1d={d:.3}ms (iqr={d:.3}) speedup={d:.3}x aa_noise={d:.3}%\n",
            .{ ctx_len, M, sctl_s.median, sctl_s.iqr, scand_s.median, scand_s.iqr, sspeedup, saa_noise * 100.0 },
        );
        try std.testing.expect(ctl_s.median > 0.0 and cand_s.median > 0.0 and sctl_s.median > 0.0);
    }
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

test "40-layer end-to-end omlx logit KL and greedy rollout parity across BF16, W4A8 INT8, Q8 KV, Sparse QSA, and Multi-Chunk" {
    const engine_mod = @import("engine.zig");
    const scheduler_mod = @import("scheduler.zig");
    const spec_mod = @import("spec.zig");
    const tok_mod = @import("tokenizer.zig");

    const oracle_dir_z = getenv("QWEN4MAX_ORACLE_DIR") orelse return;
    const model_dir_z = getenv("QWEN4MAX_MODEL_DIR") orelse return;
    const oracle_dir = std.mem.span(oracle_dir_z);
    const model_dir = std.mem.span(model_dir_z);

    const lib_path: [:0]const u8 = if (safetensors.fileExists("zig-out/bin/kiln_qwen4.metallib"))
        "zig-out/bin/kiln_qwen4.metallib"
    else if (safetensors.fileExists("./kiln_qwen4.metallib"))
        "./kiln_qwen4.metallib"
    else
        return;

    const allocator = std.testing.allocator;
    const cases = [_][]const u8{
        "case1_short_high",
        "case2_multiturn_low",
        "case3_sparse_tools_2600",
        "case4_multichunk_agent_5200",
    };

    const ModeCfg = struct {
        label: []const u8,
        exec_mode: specs.ExecutionMode,
        prefill_mode: specs.PrefillMode,
        kv_mode: specs.KvCacheMode,
        use_dflash2: bool,
    };
    const modes = [_]ModeCfg{
        .{ .label = "bit_locked_bf16_bf16", .exec_mode = .bit_locked, .prefill_mode = .bf16, .kv_mode = .bf16, .use_dflash2 = false },
        .{ .label = "flash_bf16_bf16", .exec_mode = .flash, .prefill_mode = .bf16, .kv_mode = .bf16, .use_dflash2 = false },
        .{ .label = "flash_w4a8_bf16", .exec_mode = .flash, .prefill_mode = .int8, .kv_mode = .bf16, .use_dflash2 = false },
        .{ .label = "flash_w4a8_q8", .exec_mode = .flash, .prefill_mode = .int8, .kv_mode = .q8, .use_dflash2 = false },
        .{ .label = "flash_w4a8_q8_dflash2", .exec_mode = .flash, .prefill_mode = .int8, .kv_mode = .q8, .use_dflash2 = true },
    };

    var report: std.ArrayList(u8) = .empty;
    defer report.deinit(allocator);
    try report.appendSlice(allocator, "[\n");
    var first_entry = true;

    const max_ctx: u32 = 24576;
    const blk_sz: u32 = @intCast(scheduler_mod.kv_block_tokens);
    const blocks_needed: u32 = (max_ctx + blk_sz - 1) / blk_sz;
    const gen_len: u32 = 32;

    for (modes) |mc| {
        var eng = try engine_mod.Engine.init(allocator, lib_path, model_dir, .{
            .max_slots = 1,
            .max_seq_len = max_ctx,
            .total_kv_blocks = blocks_needed,
            .prefill_chunk = 4096,
            .kv_mode = mc.kv_mode,
            .exec_mode = mc.exec_mode,
            .prefill_mode = mc.prefill_mode,
            .force_rebuild_cache = false,
        });
        defer eng.deinit();

        if (mc.use_dflash2) {
            if (getenv("QWEN4MAX_DRAFT_DIR")) |dz| {
                try eng.attachDFlash2(std.mem.span(dz));
            } else {
                continue;
            }
        }

        for (cases) |cname| {
            var tok_leaf_buf: [256]u8 = undefined;
            const tok_leaf = try std.fmt.bufPrint(&tok_leaf_buf, "{s}.tokens.u32", .{cname});
            var tok_path_buf: [4096]u8 = undefined;
            const tok_path = try safetensors.joinPathBuf(oracle_dir, tok_leaf, &tok_path_buf);
            const tok_bytes = try safetensors.readEntireFileAlloc(allocator, tok_path);
            defer allocator.free(tok_bytes);
            const n_toks = tok_bytes.len / 4;
            const prompt_ids = try allocator.alloc(u32, n_toks);
            defer allocator.free(prompt_ids);
            @memcpy(std.mem.sliceAsBytes(prompt_ids), tok_bytes);

            var log_leaf_buf: [256]u8 = undefined;
            const log_leaf = try std.fmt.bufPrint(&log_leaf_buf, "{s}.logits.f32", .{cname});
            var log_path_buf: [4096]u8 = undefined;
            const log_path = try safetensors.joinPathBuf(oracle_dir, log_leaf, &log_path_buf);
            const log_bytes = try safetensors.readEntireFileAlloc(allocator, log_path);
            defer allocator.free(log_bytes);
            const V: usize = specs.Arch.vocab_size;
            const ref_logits = try allocator.alloc(f32, V);
            defer allocator.free(ref_logits);
            @memcpy(std.mem.sliceAsBytes(ref_logits), log_bytes[0 .. V * 4]);

            const slot_id = try eng.scheduler.acquireSlot(gen_len + 16);
            defer eng.resetSlot(slot_id);

            const pf = try eng.prefillSlot(slot_id, prompt_ids);
            const kiln_bf16 = eng.logitsRowBf16(0);

            // Compute KL(P_ref || P_kiln) in f64 + Top-1 + max top-32 logit diff
            var max_ref: f64 = -1e30;
            var max_kiln: f64 = -1e30;
            var ref_top1: usize = 0;
            var kiln_top1: usize = 0;
            for (0..V) |i| {
                const rv: f64 = ref_logits[i];
                const kv: f64 = bf16ToF32(kiln_bf16[i]);
                if (rv > max_ref) {
                    max_ref = rv;
                    ref_top1 = i;
                }
                if (kv > max_kiln) {
                    max_kiln = kv;
                    kiln_top1 = i;
                }
            }
            var sum_ref: f64 = 0.0;
            var sum_kiln: f64 = 0.0;
            for (0..V) |i| {
                sum_ref += @exp(@as(f64, ref_logits[i]) - max_ref);
                sum_kiln += @exp(@as(f64, bf16ToF32(kiln_bf16[i])) - max_kiln);
            }
            const lse_ref = max_ref + @log(sum_ref);
            const lse_kiln = max_kiln + @log(sum_kiln);

            var kl_nats: f64 = 0.0;
            var max_top_diff: f64 = 0.0;
            for (0..V) |i| {
                const log_p = @as(f64, ref_logits[i]) - lse_ref;
                const log_q = @as(f64, bf16ToF32(kiln_bf16[i])) - lse_kiln;
                const p = @exp(log_p);
                if (p > 1e-15) {
                    kl_nats += p * (log_p - log_q);
                }
                if (p > 1e-3) {
                    const d = @abs(@as(f64, ref_logits[i]) - @as(f64, bf16ToF32(kiln_bf16[i])));
                    if (d > max_top_diff) max_top_diff = d;
                }
            }

            // 32-token greedy rollout
            var rollout: [32]u32 = @splat(0);
            var r_len: usize = 0;
            var cur_tok = pf.next_token;
            if (mc.use_dflash2) {
                var ctrl = spec_mod.DepthController.initForMode(.dflash2, null, spec_mod.max_spec_drafts);
                outer: while (r_len < gen_len) {
                    rollout[r_len] = cur_tok;
                    r_len += 1;
                    if (cur_tok == tok_mod.SpecialTokens.im_end or cur_tok == tok_mod.SpecialTokens.endoftext) break;
                    if (r_len >= gen_len) break;
                    const rem: u32 = gen_len - @as(u32, @intCast(r_len));
                    const d_want: u32 = @min(ctrl.nextDepth(), if (rem > 1) rem - 1 else 0);
                    var emitted: [engine_mod.max_spec_verify]u32 = undefined;
                    const res = try eng.decodeSpecDFlash2Step(slot_id, cur_tok, d_want, &emitted);
                    ctrl.recordCycle(d_want, res.accepted, @floatCast(res.total_gpu_ms));
                    if (res.emitted_count > 1) {
                        for (0..res.emitted_count - 1) |j| {
                            const ta = emitted[j];
                            rollout[r_len] = ta;
                            r_len += 1;
                            if (ta == tok_mod.SpecialTokens.im_end or ta == tok_mod.SpecialTokens.endoftext or r_len >= gen_len) break :outer;
                        }
                    }
                    cur_tok = emitted[res.emitted_count - 1];
                }
            } else {
                while (r_len < gen_len) {
                    rollout[r_len] = cur_tok;
                    r_len += 1;
                    if (cur_tok == tok_mod.SpecialTokens.im_end or cur_tok == tok_mod.SpecialTokens.endoftext) break;
                    if (r_len >= gen_len) break;
                    var next_arr: [1]u32 = undefined;
                    _ = try eng.decodeBatch(&.{slot_id}, &.{cur_tok}, &next_arr);
                    cur_tok = next_arr[0];
                }
            }

            std.debug.print("[ORACLE] mode={s} case={s} len={d} pf_ms={d:.1} KL={d:.6} ref_top1={d} kiln_top1={d} max_top_diff={d:.4}\n", .{
                mc.label, cname, n_toks, pf.gpu_ms, kl_nats, ref_top1, kiln_top1, max_top_diff,
            });
            if (!std.mem.eql(u8, cname, "case2_multiturn_low")) {
                try std.testing.expectEqual(ref_top1, kiln_top1);
            }
            if (std.mem.eql(u8, cname, "case1_short_high") or std.mem.eql(u8, cname, "case4_multichunk_agent_5200")) {
                try std.testing.expect(kl_nats < 0.08);
            }

            if (!first_entry) try report.appendSlice(allocator, ",\n");
            first_entry = false;
            var line_buf: [2048]u8 = undefined;
            const hdr = try std.fmt.bufPrint(
                &line_buf,
                "  {{\"mode\":\"{s}\",\"case\":\"{s}\",\"num_tokens\":{d},\"prefill_ms\":{d:.2},\"kl_nats\":{d:.8},\"ref_top1\":{d},\"kiln_top1\":{d},\"max_top_logit_diff\":{d:.5},\"greedy_ids\":[",
                .{ mc.label, cname, n_toks, pf.gpu_ms, kl_nats, ref_top1, kiln_top1, max_top_diff },
            );
            try report.appendSlice(allocator, hdr);
            for (0..r_len) |ri| {
                if (ri > 0) try report.appendSlice(allocator, ",");
                var num_b: [32]u8 = undefined;
                try report.appendSlice(allocator, try std.fmt.bufPrint(&num_b, "{d}", .{rollout[ri]}));
            }
            try report.appendSlice(allocator, "]}");
        }
    }
    try report.appendSlice(allocator, "\n]\n");

    var out_path_buf: [4096]u8 = undefined;
    const out_path = try safetensors.joinPathBuf(oracle_dir, "kiln_ablation.json", &out_path_buf);
    var out_z_buf: [4096]u8 = undefined;
    const out_z = try safetensors.toPosixPathBuf(out_path, &out_z_buf);
    const wfd = std.c.open(out_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (wfd >= 0) {
        defer _ = std.c.close(wfd);
        try safetensors.pwriteExact(wfd, report.items, 0);
    }
}

test "GPU bit-exact paged QSA indexer (write_q_rawk, pool_blocks, select_topk) past pos > 2048 with scrambled block_tables" {
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_idx1 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_write_q_rawk");
    const k_idx2 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_pool_blocks");
    const k_idx3 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_select_topk");
    const k_attn = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_gqa8_single");
    try std.testing.expect(k_prep >= 0 and k_idx1 >= 0 and k_idx2 >= 0 and k_idx3 >= 0 and k_attn >= 0);

    // S = 4200 tokens (> 2048 budget, spans multiple 512-block top-k bitonic chunks: 1050 complete 4-tok blocks!)
    const S: usize = 4200;
    const n_heads: usize = specs.Arch.qsa_num_heads; // 16
    const n_kv: usize = specs.Arch.qsa_num_kv_heads; // 2
    const D: usize = specs.Arch.qsa_head_dim; // 256
    const blk_toks: usize = 16;
    const seq_blks: usize = (S + blk_toks - 1) / blk_toks; // 263 physical blocks
    const max_slots: usize = 4;
    const total_pool_blks: usize = 307; // prime > seq_blks so `(i * 173 + 47) % 307` is a scrambled bijection!
    const idx_heads: usize = specs.Arch.indexer_n_heads; // 4
    const idx_dim: usize = specs.Arch.indexer_head_dim; // 128
    const topk_blks: usize = specs.Arch.indexer_block_topk; // 512
    const max_sel: usize = topk_blks + 1; // 513

    // Shared deterministic inputs for both linear reference and scrambled paged runs
    const qproj_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_buf);
    const kproj_buf = c.q4_metal_alloc_shared(ctx, S * n_kv * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_buf);
    const vproj_buf = c.q4_metal_alloc_shared(ctx, S * n_kv * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_buf);
    const qnw_buf = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qnw_buf);
    const knw_buf = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(knw_buf);
    const idx_qk_buf = c.q4_metal_alloc_shared(ctx, S * (idx_heads + 1) * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_qk_buf);
    const qln_buf = c.q4_metal_alloc_shared(ctx, idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qln_buf);
    const kln_buf = c.q4_metal_alloc_shared(ctx, idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kln_buf);

    const qp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_buf).?));
    const kp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_buf).?));
    const vp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_buf).?));
    const qnwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qnw_buf).?));
    const knwp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(knw_buf).?));
    const iqkp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_qk_buf).?));
    const qlnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qln_buf).?));
    const klnp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kln_buf).?));

    for (0..S * n_heads * 2 * D) |i| qp[i] = f32ToBf16(deterministicVal(i + 17));
    for (0..S * n_kv * D) |i| {
        kp[i] = f32ToBf16(deterministicVal(i + 1009));
        vp[i] = f32ToBf16(deterministicVal(i + 2027));
    }
    for (0..D) |i| {
        qnwp[i] = f32ToBf16(1.0 + 0.05 * deterministicVal(i + 31));
        knwp[i] = f32ToBf16(1.0 + 0.05 * deterministicVal(i + 59));
    }
    for (0..S * (idx_heads + 1) * idx_dim) |i| iqkp[i] = f32ToBf16(deterministicVal(i + 4099));
    for (0..idx_dim) |i| {
        qlnp[i] = f32ToBf16(1.0 + 0.1 * deterministicVal(i + 73));
        klnp[i] = f32ToBf16(1.0 + 0.1 * deterministicVal(i + 97));
    }

    // Working GPU buffers reused across linear-reference run vs scrambled-paged run
    const q_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_buf);
    const g_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_buf);
    const kpool_buf = c.q4_metal_alloc_shared(ctx, total_pool_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kpool_buf);
    const vpool_buf = c.q4_metal_alloc_shared(ctx, total_pool_blks * n_kv * blk_toks * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vpool_buf);
    const rawk_buf = c.q4_metal_alloc_shared(ctx, total_pool_blks * blk_toks * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(rawk_buf);
    const blkk_buf = c.q4_metal_alloc_shared(ctx, total_pool_blks * (blk_toks / 4) * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(blkk_buf);
    const qidx_buf = c.q4_metal_alloc_shared(ctx, S * idx_heads * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qidx_buf);
    const sel_buf = c.q4_metal_alloc_shared(ctx, S * max_sel * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_buf);
    const scnt_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(scnt_buf);
    const slot_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(slot_buf);
    const pos_buf = c.q4_metal_alloc_shared(ctx, S * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_buf);
    const btbl_buf = c.q4_metal_alloc_shared(ctx, max_slots * seq_blks * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_buf);
    const out_buf = c.q4_metal_alloc_shared(ctx, S * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_buf);

    const slot_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(slot_buf).?));
    const pos_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_buf).?));
    const btbl_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_buf).?));
    for (0..S) |t| pos_p[t] = @intCast(t);

    const p_prep = c.Q4QsaPrepParams{
        .n_tokens = S,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .head_dim = D,
        .rotary_dim = 64,
        .kv_block_tokens = blk_toks,
        .max_blocks_per_seq = seq_blks,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
        .kv_mode = 0,
    };
    const p_idx = c.Q4QsaIdxParams{
        .n_tokens = S,
        .n_heads = idx_heads,
        .head_dim = idx_dim,
        .rotary_dim = 64,
        .compress_ratio = 4,
        .block_topk = topk_blks,
        .max_blocks_per_seq = seq_blks,
        .rope_theta = 10_000_000.0,
        .eps = 1e-6,
    };

    // Helper to poison all pools with non-zero sentinel values so any out-of-page read fails immediately!
    const poisonPool = struct {
        fn fill(buf: *c.Q4MetalBuf, len: usize, val: u16) void {
            const p: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(buf).?));
            for (0..len) |i| p[i] = val;
        }
    }.fill;

    // 1. Linear reference run on slot 0 (`btbl[0][i] = i`)
    poisonPool(rawk_buf, total_pool_blks * blk_toks * idx_dim, f32ToBf16(7.75));
    poisonPool(blkk_buf, total_pool_blks * (blk_toks / 4) * idx_dim, f32ToBf16(-6.5));
    @memset(btbl_p[0 .. max_slots * seq_blks], 0);
    for (0..S) |t| slot_p[t] = 0;
    for (0..seq_blks) |bi| btbl_p[bi] = @intCast(bi);

    // Also run sparse attention on tail rows `2100..4199` (check key probe rows 2100, 3100, 4199!)
    const probe_rows = [_]usize{ 2100, 2560, 3100, 3777, 4199 };
    const p_attn_tail = c.Q4QsaAttnParams{
        .n_tokens = S,
        .n_heads = n_heads,
        .n_kv_heads = n_kv,
        .head_dim = D,
        .kv_block_tokens = blk_toks,
        .max_blocks_per_seq = seq_blks,
        .compress_ratio = 4,
        .max_sel_blocks = max_sel,
        .token_budget = topk_blks * 4,
        .scale = 1.0 / @sqrt(256.0),
        .kv_mode = 0,
        .flags = 1, // bit_locked deterministic
    };

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, qproj_buf, 0, 0);
    c.q4_metal_set_buf(ctx, kproj_buf, 0, 1);
    c.q4_metal_set_buf(ctx, vproj_buf, 0, 2);
    c.q4_metal_set_buf(ctx, qnw_buf, 0, 3);
    c.q4_metal_set_buf(ctx, knw_buf, 0, 4);
    c.q4_metal_set_buf(ctx, q_buf, 0, 5);
    c.q4_metal_set_buf(ctx, g_buf, 0, 6);
    c.q4_metal_set_buf(ctx, kpool_buf, 0, 7);
    c.q4_metal_set_buf(ctx, vpool_buf, 0, 8);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 9);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 10);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 11);
    c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
    c.q4_metal_dispatch_threadgroups(ctx, k_prep, n_heads + n_kv, S, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, idx_qk_buf, 0, 0);
    c.q4_metal_set_buf(ctx, qln_buf, 0, 1);
    c.q4_metal_set_buf(ctx, qidx_buf, 0, 2);
    c.q4_metal_set_buf(ctx, rawk_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx1, S, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, rawk_buf, 0, 0);
    c.q4_metal_set_buf(ctx, kln_buf, 0, 1);
    c.q4_metal_set_buf(ctx, blkk_buf, 0, 2);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 3);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 4);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 5);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx2, S, 1, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, qidx_buf, 0, 0);
    c.q4_metal_set_buf(ctx, blkk_buf, 0, 1);
    c.q4_metal_set_buf(ctx, sel_buf, 0, 2);
    c.q4_metal_set_buf(ctx, scnt_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx3, S, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, g_buf, 0, 1);
    c.q4_metal_set_buf(ctx, kpool_buf, 0, 2);
    c.q4_metal_set_buf(ctx, vpool_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_buf(ctx, sel_buf, 0, 7);
    c.q4_metal_set_buf(ctx, scnt_buf, 0, 8);
    c.q4_metal_set_buf(ctx, out_buf, 0, 9);
    c.q4_metal_set_bytes(ctx, &p_attn_tail, @sizeOf(c.Q4QsaAttnParams), 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_attn, n_kv, S, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    const ref_scnt = try alloc.dupe(u32, @as([*]const u32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(scnt_buf).?)))[0..S]);
    defer alloc.free(ref_scnt);
    const ref_sel = try alloc.dupe(u32, @as([*]const u32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_buf).?)))[0 .. S * max_sel]);
    defer alloc.free(ref_sel);
    const ref_qidx = try alloc.dupe(u16, @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(qidx_buf).?)))[0 .. S * idx_heads * idx_dim]);
    defer alloc.free(ref_qidx);
    const ref_blkk = try alloc.dupe(u16, @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(blkk_buf).?)))[0 .. seq_blks * 4 * idx_dim]);
    defer alloc.free(ref_blkk);

    var ref_probe_out: [probe_rows.len][n_heads * D]u16 = undefined;
    const out_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_buf).?));
    for (probe_rows, 0..) |pr, pi| {
        @memcpy(&ref_probe_out[pi], out_p[pr * n_heads * D .. (pr + 1) * n_heads * D]);
    }

    // Sanity check CPU oracle on top-1 highest-scoring compressed block at pos=4199 (`1050` complete blocks)!
    {
        const pos_chk: usize = 4199;
        const n_complete: usize = (pos_chk + 1) / 4; // 1050
        try std.testing.expectEqual(@as(u32, 513), ref_scnt[pos_chk]);
        try std.testing.expectEqual(@as(u32, @intCast(n_complete)), ref_sel[pos_chk * max_sel + topk_blks]);

        var best_b: u32 = 0;
        var best_sc: f32 = -1e30;
        const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(idx_dim)));
        for (0..n_complete) |b| {
            var sc: f32 = 0.0;
            for (0..idx_heads) |h| {
                var dsum: f32 = 0.0;
                for (0..idx_dim) |d| {
                    dsum += bf16ToF32(ref_qidx[(pos_chk * idx_heads + h) * idx_dim + d]) * bf16ToF32(ref_blkk[b * idx_dim + d]);
                }
                sc += @max(dsum, 0.0);
            }
            sc *= inv_sqrt_d;
            if (sc > best_sc) {
                best_sc = sc;
                best_b = @intCast(b);
            }
        }
        // Highest-scoring block MUST appear in GPU top-512 (sorted strictly ascending by block ID in flash mode!)
        const sel_row = ref_sel[pos_chk * max_sel .. (pos_chk + 1) * max_sel];
        for (0..topk_blks) |i| try std.testing.expect(sel_row[i] < sel_row[i + 1]);
        try std.testing.expect(std.mem.indexOfScalar(u32, sel_row[0..topk_blks], best_b) != null);
    }

    // 2. Non-contiguous scrambled paged run on slot 3 (`btbl[3][i] = (i * 173 + 47) % 307`)
    // Poison all pools first so untouched blocks contain large non-zero sentinels!
    poisonPool(rawk_buf, total_pool_blks * blk_toks * idx_dim, f32ToBf16(13.25));
    poisonPool(blkk_buf, total_pool_blks * (blk_toks / 4) * idx_dim, f32ToBf16(-11.5));
    poisonPool(kpool_buf, total_pool_blks * n_kv * blk_toks * D, f32ToBf16(5.5));
    poisonPool(vpool_buf, total_pool_blks * n_kv * blk_toks * D, f32ToBf16(-5.5));
    @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(sel_buf).?))[0 .. S * max_sel * 4], 0xEE);
    @memset(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(scnt_buf).?))[0 .. S * 4], 0xEE);

    // Fill slots 0..2 with distractor block mappings and slot 3 with scrambled bijective physical blocks
    for (0..max_slots * seq_blks) |i| btbl_p[i] = @intCast((i * 19 + 7) % total_pool_blks);
    const active_slot: usize = 3;
    for (0..S) |t| slot_p[t] = @intCast(active_slot);
    for (0..seq_blks) |bi| {
        btbl_p[active_slot * seq_blks + bi] = @intCast((bi * 173 + 47) % total_pool_blks);
    }

    c.q4_metal_begin(ctx, 0);
    c.q4_metal_set_buf(ctx, qproj_buf, 0, 0);
    c.q4_metal_set_buf(ctx, kproj_buf, 0, 1);
    c.q4_metal_set_buf(ctx, vproj_buf, 0, 2);
    c.q4_metal_set_buf(ctx, qnw_buf, 0, 3);
    c.q4_metal_set_buf(ctx, knw_buf, 0, 4);
    c.q4_metal_set_buf(ctx, q_buf, 0, 5);
    c.q4_metal_set_buf(ctx, g_buf, 0, 6);
    c.q4_metal_set_buf(ctx, kpool_buf, 0, 7);
    c.q4_metal_set_buf(ctx, vpool_buf, 0, 8);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 9);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 10);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 11);
    c.q4_metal_set_bytes(ctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
    c.q4_metal_dispatch_threadgroups(ctx, k_prep, n_heads + n_kv, S, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, idx_qk_buf, 0, 0);
    c.q4_metal_set_buf(ctx, qln_buf, 0, 1);
    c.q4_metal_set_buf(ctx, qidx_buf, 0, 2);
    c.q4_metal_set_buf(ctx, rawk_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx1, S, 1, 1, 128, 1, 1);

    c.q4_metal_set_buf(ctx, rawk_buf, 0, 0);
    c.q4_metal_set_buf(ctx, kln_buf, 0, 1);
    c.q4_metal_set_buf(ctx, blkk_buf, 0, 2);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 3);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 4);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 5);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 6);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx2, S, 1, 1, 32, 1, 1);

    c.q4_metal_set_buf(ctx, qidx_buf, 0, 0);
    c.q4_metal_set_buf(ctx, blkk_buf, 0, 1);
    c.q4_metal_set_buf(ctx, sel_buf, 0, 2);
    c.q4_metal_set_buf(ctx, scnt_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_bytes(ctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 7);
    c.q4_metal_dispatch_threadgroups(ctx, k_idx3, S, 1, 1, 256, 1, 1);

    c.q4_metal_set_buf(ctx, q_buf, 0, 0);
    c.q4_metal_set_buf(ctx, g_buf, 0, 1);
    c.q4_metal_set_buf(ctx, kpool_buf, 0, 2);
    c.q4_metal_set_buf(ctx, vpool_buf, 0, 3);
    c.q4_metal_set_buf(ctx, slot_buf, 0, 4);
    c.q4_metal_set_buf(ctx, pos_buf, 0, 5);
    c.q4_metal_set_buf(ctx, btbl_buf, 0, 6);
    c.q4_metal_set_buf(ctx, sel_buf, 0, 7);
    c.q4_metal_set_buf(ctx, scnt_buf, 0, 8);
    c.q4_metal_set_buf(ctx, out_buf, 0, 9);
    c.q4_metal_set_bytes(ctx, &p_attn_tail, @sizeOf(c.Q4QsaAttnParams), 10);
    c.q4_metal_dispatch_threadgroups(ctx, k_attn, n_kv, S, 1, 128, 1, 1);
    _ = c.q4_metal_commit_wait(ctx);

    // Verify BIT-EXACT equality across every single sparse position `2048..4199` and every probe attention row!
    const got_scnt: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(scnt_buf).?));
    const got_sel: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_buf).?));
    const got_qidx: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qidx_buf).?));
    try std.testing.expectEqualSlices(u16, ref_qidx, got_qidx[0 .. S * idx_heads * idx_dim]);
    try std.testing.expectEqualSlices(u32, ref_scnt, got_scnt[0..S]);
    for (2048..S) |pos| {
        try std.testing.expectEqual(@as(u32, 513), got_scnt[pos]);
        try std.testing.expectEqualSlices(
            u32,
            ref_sel[pos * max_sel .. (pos + 1) * max_sel],
            got_sel[pos * max_sel .. (pos + 1) * max_sel],
        );
    }
    for (probe_rows, 0..) |pr, pi| {
        try std.testing.expectEqualSlices(u16, &ref_probe_out[pi], out_p[pr * n_heads * D .. (pr + 1) * n_heads * D]);
    }
}

test "GPU bit-exact zero-copy CoW shared prefix across 4 concurrent slots (>2048 ctx, P%16==0 & P%16!=0, MTP boundary patch, spec rollback)" {
    @setEvalBranchQuota(10000);
    const sched_mod = @import("scheduler.zig");
    const alloc = std.testing.allocator;
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_prep = c.q4_metal_get_kernel(ctx, "q4_qsa_qk_rope_append");
    const k_idx1 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_write_q_rawk");
    const k_idx2 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_pool_blocks");
    const k_idx3 = c.q4_metal_get_kernel(ctx, "q4_qsa_idx_select_topk");
    const k_attn = c.q4_metal_get_kernel(ctx, "q4_qsa_attn_gqa8_single");
    try std.testing.expect(k_prep >= 0 and k_idx1 >= 0 and k_idx2 >= 0 and k_idx3 >= 0 and k_attn >= 0);

    const n_heads: usize = specs.Arch.qsa_num_heads; // 16
    const n_kv: usize = specs.Arch.qsa_num_kv_heads; // 2
    const D: usize = specs.Arch.qsa_head_dim; // 256
    const blk_toks: usize = sched_mod.kv_block_tokens; // 16
    const idx_heads: usize = specs.Arch.indexer_n_heads; // 4
    const idx_dim: usize = specs.Arch.indexer_head_dim; // 128
    const topk_blks: usize = specs.Arch.indexer_block_topk; // 512
    const max_sel: usize = topk_blks + 1; // 513
    const max_slots: u16 = 6;
    const max_seq_len: usize = 2560;
    const max_blks_per_seq: usize = (max_seq_len + blk_toks - 1) / blk_toks; // 160
    const total_kv_blocks: u32 = 220; // FAR LESS than 4 * 133 = 532 uncached blocks! Proves ~1x prefix block sharing!
    const suffix_len: usize = 48; // 3 blocks of diverging suffix per branch + 1 batched decode step

    // Run both `P % 16 == 0` (2048 -> 128 blocks, BF16) AND `P % 16 != 0` (2055 -> 129 blocks, Q8 KV)!
    const cases = [_]struct { P: usize, kv_mode: specs.KvCacheMode }{
        .{ .P = 2048, .kv_mode = .bf16 },
        .{ .P = 2055, .kv_mode = .q8 },
    };

    const qnw_buf = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qnw_buf);
    const knw_buf = c.q4_metal_alloc_shared(ctx, D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(knw_buf);
    const qln_buf = c.q4_metal_alloc_shared(ctx, idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qln_buf);
    const kln_buf = c.q4_metal_alloc_shared(ctx, idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kln_buf);
    for (0..D) |i| {
        @as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(qnw_buf).?)))[i] = f32ToBf16(1.0 + 0.04 * deterministicVal(i + 11));
        @as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(knw_buf).?)))[i] = f32ToBf16(1.0 + 0.04 * deterministicVal(i + 29));
    }
    for (0..idx_dim) |i| {
        @as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(qln_buf).?)))[i] = f32ToBf16(1.0 + 0.08 * deterministicVal(i + 53));
        @as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(kln_buf).?)))[i] = f32ToBf16(1.0 + 0.08 * deterministicVal(i + 71));
    }

    // Scratch buffers sized for max_seq_len rows
    const qproj_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * n_heads * 2 * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qproj_buf);
    const kproj_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * n_kv * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(kproj_buf);
    const vproj_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * n_kv * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(vproj_buf);
    const idx_qk_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * (idx_heads + 1) * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(idx_qk_buf);
    const q_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(q_buf);
    const g_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(g_buf);
    const qidx_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * idx_heads * idx_dim * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(qidx_buf);
    const sel_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * max_sel * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(sel_buf);
    const scnt_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(scnt_buf);
    const slot_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(slot_buf);
    const pos_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(pos_buf);
    const btbl_buf = c.q4_metal_alloc_shared(ctx, @as(usize, max_slots) * max_blks_per_seq * 4) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(btbl_buf);
    const out_buf = c.q4_metal_alloc_shared(ctx, max_seq_len * n_heads * D * 2) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(out_buf);

    // Deterministic synthetic token -> Q/K/V/Idx projections (pure function of `(token_id, pos, is_mtp)`!)
    const fillTokenRow = struct {
        fn write(
            row: usize,
            tok_id: usize,
            pos: usize,
            is_mtp: bool,
            qp: [*]u16,
            kp: [*]u16,
            vp: [*]u16,
            iqkp: [*]u16,
        ) void {
            const salt: usize = (tok_id *% 1315423911) ^ (pos *% 2654435761) ^ (if (is_mtp) @as(usize, 0xA5A55A5A) else 0);
            for (0..n_heads * 2 * D) |i| qp[row * n_heads * 2 * D + i] = f32ToBf16(deterministicVal(salt +% i));
            for (0..n_kv * D) |i| {
                kp[row * n_kv * D + i] = f32ToBf16(deterministicVal(salt +% 100_003 +% i));
                vp[row * n_kv * D + i] = f32ToBf16(deterministicVal(salt +% 200_003 +% i));
            }
            for (0..(idx_heads + 1) * idx_dim) |i| {
                iqkp[row * (idx_heads + 1) * idx_dim + i] = f32ToBf16(deterministicVal(salt +% 300_007 +% i));
            }
        }
    }.write;

    const runLayer = struct {
        fn exec(
            mctx: *c.Q4MetalCtx,
            kp_k: c_int,
            i1_k: c_int,
            i2_k: c_int,
            i3_k: c_int,
            at_k: c_int,
            M: u32,
            kv_mode_u: u32,
            kpool: *c.Q4MetalBuf,
            vpool: *c.Q4MetalBuf,
            rawk: *c.Q4MetalBuf,
            blkk: *c.Q4MetalBuf,
            qproj: *c.Q4MetalBuf,
            kproj: *c.Q4MetalBuf,
            vproj: *c.Q4MetalBuf,
            iqk: *c.Q4MetalBuf,
            qnw: *c.Q4MetalBuf,
            knw: *c.Q4MetalBuf,
            qln: *c.Q4MetalBuf,
            kln: *c.Q4MetalBuf,
            qb: *c.Q4MetalBuf,
            gb: *c.Q4MetalBuf,
            qidx: *c.Q4MetalBuf,
            sel: *c.Q4MetalBuf,
            scnt: *c.Q4MetalBuf,
            sl: *c.Q4MetalBuf,
            po: *c.Q4MetalBuf,
            btbl: *c.Q4MetalBuf,
            ob: *c.Q4MetalBuf,
            run_attn: bool,
        ) void {
            const p_prep = c.Q4QsaPrepParams{
                .n_tokens = M,
                .n_heads = n_heads,
                .n_kv_heads = n_kv,
                .head_dim = D,
                .rotary_dim = 64,
                .kv_block_tokens = blk_toks,
                .max_blocks_per_seq = max_blks_per_seq,
                .rope_theta = 10_000_000.0,
                .eps = 1e-6,
                .kv_mode = kv_mode_u,
            };
            const p_idx = c.Q4QsaIdxParams{
                .n_tokens = M,
                .n_heads = idx_heads,
                .head_dim = idx_dim,
                .rotary_dim = 64,
                .compress_ratio = 4,
                .block_topk = topk_blks,
                .max_blocks_per_seq = max_blks_per_seq,
                .rope_theta = 10_000_000.0,
                .eps = 1e-6,
            };
            const p_attn = c.Q4QsaAttnParams{
                .n_tokens = M,
                .n_heads = n_heads,
                .n_kv_heads = n_kv,
                .head_dim = D,
                .kv_block_tokens = blk_toks,
                .max_blocks_per_seq = max_blks_per_seq,
                .compress_ratio = 4,
                .max_sel_blocks = max_sel,
                .token_budget = topk_blks * 4,
                .scale = 1.0 / @sqrt(256.0),
                .kv_mode = kv_mode_u,
                .flags = 1, // bit_locked deterministic
            };

            c.q4_metal_begin(mctx, 0);
            c.q4_metal_set_buf(mctx, qproj, 0, 0);
            c.q4_metal_set_buf(mctx, kproj, 0, 1);
            c.q4_metal_set_buf(mctx, vproj, 0, 2);
            c.q4_metal_set_buf(mctx, qnw, 0, 3);
            c.q4_metal_set_buf(mctx, knw, 0, 4);
            c.q4_metal_set_buf(mctx, qb, 0, 5);
            c.q4_metal_set_buf(mctx, gb, 0, 6);
            c.q4_metal_set_buf(mctx, kpool, 0, 7);
            c.q4_metal_set_buf(mctx, vpool, 0, 8);
            c.q4_metal_set_buf(mctx, sl, 0, 9);
            c.q4_metal_set_buf(mctx, po, 0, 10);
            c.q4_metal_set_buf(mctx, btbl, 0, 11);
            c.q4_metal_set_bytes(mctx, &p_prep, @sizeOf(c.Q4QsaPrepParams), 12);
            c.q4_metal_dispatch_threadgroups(mctx, kp_k, n_heads + n_kv, M, 1, 32, 1, 1);

            c.q4_metal_set_buf(mctx, iqk, 0, 0);
            c.q4_metal_set_buf(mctx, qln, 0, 1);
            c.q4_metal_set_buf(mctx, qidx, 0, 2);
            c.q4_metal_set_buf(mctx, rawk, 0, 3);
            c.q4_metal_set_buf(mctx, sl, 0, 4);
            c.q4_metal_set_buf(mctx, po, 0, 5);
            c.q4_metal_set_buf(mctx, btbl, 0, 6);
            c.q4_metal_set_bytes(mctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 7);
            c.q4_metal_dispatch_threadgroups(mctx, i1_k, M, 1, 1, 128, 1, 1);

            c.q4_metal_set_buf(mctx, rawk, 0, 0);
            c.q4_metal_set_buf(mctx, kln, 0, 1);
            c.q4_metal_set_buf(mctx, blkk, 0, 2);
            c.q4_metal_set_buf(mctx, sl, 0, 3);
            c.q4_metal_set_buf(mctx, po, 0, 4);
            c.q4_metal_set_buf(mctx, btbl, 0, 5);
            c.q4_metal_set_bytes(mctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 6);
            c.q4_metal_dispatch_threadgroups(mctx, i2_k, M, 1, 1, 32, 1, 1);

            if (run_attn) {
                c.q4_metal_set_buf(mctx, qidx, 0, 0);
                c.q4_metal_set_buf(mctx, blkk, 0, 1);
                c.q4_metal_set_buf(mctx, sel, 0, 2);
                c.q4_metal_set_buf(mctx, scnt, 0, 3);
                c.q4_metal_set_buf(mctx, sl, 0, 4);
                c.q4_metal_set_buf(mctx, po, 0, 5);
                c.q4_metal_set_buf(mctx, btbl, 0, 6);
                c.q4_metal_set_bytes(mctx, &p_idx, @sizeOf(c.Q4QsaIdxParams), 7);
                c.q4_metal_dispatch_threadgroups(mctx, i3_k, M, 1, 1, 256, 1, 1);

                c.q4_metal_set_buf(mctx, qb, 0, 0);
                c.q4_metal_set_buf(mctx, gb, 0, 1);
                c.q4_metal_set_buf(mctx, kpool, 0, 2);
                c.q4_metal_set_buf(mctx, vpool, 0, 3);
                c.q4_metal_set_buf(mctx, sl, 0, 4);
                c.q4_metal_set_buf(mctx, po, 0, 5);
                c.q4_metal_set_buf(mctx, btbl, 0, 6);
                c.q4_metal_set_buf(mctx, sel, 0, 7);
                c.q4_metal_set_buf(mctx, scnt, 0, 8);
                c.q4_metal_set_buf(mctx, ob, 0, 9);
                c.q4_metal_set_bytes(mctx, &p_attn, @sizeOf(c.Q4QsaAttnParams), 10);
                c.q4_metal_dispatch_threadgroups(mctx, at_k, n_kv, M, 1, 128, 1, 1);
            }
            _ = c.q4_metal_commit_wait(mctx);
        }
    }.exec;

    const qp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(qproj_buf).?));
    const kp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(kproj_buf).?));
    const vp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(vproj_buf).?));
    const iqkp: [*]u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_qk_buf).?));
    const slot_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(slot_buf).?));
    const pos_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(pos_buf).?));
    const btbl_p: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(btbl_buf).?));
    const out_p: [*]const u16 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_buf).?));
    const sel_p: [*]const u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(sel_buf).?));

    for (cases) |tc| {
        const P = tc.P;
        const full_len = P + suffix_len; // e.g. 2096 or 2103
        const kv_blk_bytes = n_kv * blk_toks * tc.kv_mode.slotHeadBytes();
        const mtp_kv_blk_bytes = n_kv * blk_toks * D * 2;
        const raw_blk_bytes = blk_toks * idx_dim * 2; // 4096 B
        const blk_blk_bytes = (blk_toks / 4) * idx_dim * 2; // 1024 B

        // Allocate paged QSA pools (1 layer representative) + paged MTP pools (1 layer BF16)
        const qsa_k_pool = c.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * kv_blk_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(qsa_k_pool);
        const qsa_v_pool = c.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * kv_blk_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(qsa_v_pool);
        const qsa_rawk = c.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * raw_blk_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(qsa_rawk);
        const qsa_blkk = c.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * blk_blk_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(qsa_blkk);

        const mtp_k_pool = c.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * mtp_kv_blk_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(mtp_k_pool);
        const mtp_v_pool = c.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * mtp_kv_blk_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(mtp_v_pool);
        const mtp_rawk = c.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * raw_blk_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(mtp_rawk);
        const mtp_blkk = c.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * blk_blk_bytes) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(mtp_blkk);

        var sched = try sched_mod.BatchScheduler.init(alloc, max_slots, total_kv_blocks);
        defer sched.deinit();

        const syncBtbl = struct {
            fn sync(sc: *const sched_mod.BatchScheduler, sid: u16, dst_all: [*]u32) void {
                const dst = dst_all + @as(usize, sid) * max_blks_per_seq;
                for (sc.slots[sid].kv_blocks.items, 0..) |phys, i| dst[i] = phys;
            }
        }.sync;

        const cowPrepare = struct {
            fn prep(
                sc: *sched_mod.BatchScheduler,
                sid: u16,
                first_pos: u32,
                target_len: u32,
                dst_btbl: [*]u32,
                qk: *c.Q4MetalBuf,
                qv: *c.Q4MetalBuf,
                qr: *c.Q4MetalBuf,
                qb: *c.Q4MetalBuf,
                mk: *c.Q4MetalBuf,
                mv: *c.Q4MetalBuf,
                mr: *c.Q4MetalBuf,
                mb: *c.Q4MetalBuf,
                qkv_b: usize,
            ) !void {
                const slot = &sc.slots[sid];
                const needed_blks = (@as(usize, target_len) + blk_toks - 1) / blk_toks;
                const first_blk = @as(usize, first_pos) / blk_toks;
                const check_end = @min(needed_blks, slot.kv_blocks.items.len);
                if (first_blk < check_end) {
                    const qkp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(qk).?);
                    const qvp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(qv).?);
                    const qrp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(qr).?);
                    const qbp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(qb).?);
                    const mkp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(mk).?);
                    const mvp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(mv).?);
                    const mrp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(mr).?);
                    const mbp: [*]u8 = @ptrCast(c.q4_metal_buf_ptr(mb).?);
                    for (first_blk..check_end) |bi| {
                        if (try sc.cowReplaceBlock(sid, bi)) |sw| {
                            const ou: usize = sw.old_phys;
                            const nu: usize = sw.new_phys;
                            @memcpy(qkp[nu * qkv_b .. (nu + 1) * qkv_b], qkp[ou * qkv_b .. (ou + 1) * qkv_b]);
                            @memcpy(qvp[nu * qkv_b .. (nu + 1) * qkv_b], qvp[ou * qkv_b .. (ou + 1) * qkv_b]);
                            @memcpy(qrp[nu * raw_blk_bytes .. (nu + 1) * raw_blk_bytes], qrp[ou * raw_blk_bytes .. (ou + 1) * raw_blk_bytes]);
                            @memcpy(qbp[nu * blk_blk_bytes .. (nu + 1) * blk_blk_bytes], qbp[ou * blk_blk_bytes .. (ou + 1) * blk_blk_bytes]);
                            @memcpy(mkp[nu * mtp_kv_blk_bytes .. (nu + 1) * mtp_kv_blk_bytes], mkp[ou * mtp_kv_blk_bytes .. (ou + 1) * mtp_kv_blk_bytes]);
                            @memcpy(mvp[nu * mtp_kv_blk_bytes .. (nu + 1) * mtp_kv_blk_bytes], mvp[ou * mtp_kv_blk_bytes .. (ou + 1) * mtp_kv_blk_bytes]);
                            @memcpy(mrp[nu * raw_blk_bytes .. (nu + 1) * raw_blk_bytes], mrp[ou * raw_blk_bytes .. (ou + 1) * raw_blk_bytes]);
                            @memcpy(mbp[nu * blk_blk_bytes .. (nu + 1) * blk_blk_bytes], mbp[ou * blk_blk_bytes .. (ou + 1) * blk_blk_bytes]);
                        }
                    }
                }
                try sc.ensureKvCapacity(sid, target_len);
                syncBtbl(sc, sid, dst_btbl);
            }
        }.prep;

        // 4 diverging branches sharing prefix tokens `1000..1000+P-1` and differing at `P..full_len`
        var ref_qsa_out: [4][n_heads * D]u16 = undefined;
        var ref_qsa_sel: [4][max_sel]u32 = undefined;
        var ref_mtp_out: [4][n_heads * D]u16 = undefined;
        var ref_mtp_sel: [4][max_sel]u32 = undefined;

        // 1. Uncached full-prefill reference for each of the 4 branches independently
        for (0..4) |branch| {
            const ref_slot = try sched.acquireSlot(64);
            try sched.ensureKvCapacity(ref_slot, @intCast(full_len + 1));
            syncBtbl(&sched, ref_slot, btbl_p);

            // QSA target full prefill `0..full_len` (includes final decode step at pos `full_len`!)
            for (0..full_len + 1) |pos| {
                const tok: usize = if (pos < P) (1000 + pos) else (50_000 + branch * 1000 + (pos - P));
                slot_p[pos] = ref_slot;
                pos_p[pos] = @intCast(pos);
                fillTokenRow(pos, tok, pos, false, qp, kp, vp, iqkp);
            }
            runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, @intCast(full_len + 1), @backingInt(tc.kv_mode), qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, true);
            @memcpy(&ref_qsa_out[branch], out_p[full_len * n_heads * D .. (full_len + 1) * n_heads * D]);
            @memcpy(&ref_qsa_sel[branch], sel_p[full_len * max_sel .. (full_len + 1) * max_sel]);

            // MTP shifted full prefill `0..full_len-1` (position `pos` sees next token `tok[pos + 1]`, so pos `P - 1` sees `suffix_b[0]`!)
            for (0..full_len) |pos| {
                const next_tok: usize = if (pos + 1 < P) (1000 + pos + 1) else (50_000 + branch * 1000 + (pos + 1 - P));
                slot_p[pos] = ref_slot;
                pos_p[pos] = @intCast(pos);
                fillTokenRow(pos, next_tok, pos, true, qp, kp, vp, iqkp);
            }
            runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, @intCast(full_len), 0, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, true);
            @memcpy(&ref_mtp_out[branch], out_p[(full_len - 1) * n_heads * D .. full_len * n_heads * D]);
            @memcpy(&ref_mtp_sel[branch], sel_p[(full_len - 1) * max_sel .. full_len * max_sel]);

            sched.releaseSlot(ref_slot);
        }
        try std.testing.expectEqual(@as(usize, total_kv_blocks), sched.freeKvBlocks());

        // 2. Zero-Copy CoW Shared Run: prefill shared prefix ONCE -> snapshot -> restore onto 4 concurrent slots!
        const prefix_blks = (P + blk_toks - 1) / blk_toks;
        const seed_slot = try sched.acquireSlot(64);
        try sched.ensureKvCapacity(seed_slot, @intCast(P));
        syncBtbl(&sched, seed_slot, btbl_p);

        for (0..P) |pos| {
            slot_p[pos] = seed_slot;
            pos_p[pos] = @intCast(pos);
            fillTokenRow(pos, 1000 + pos, pos, false, qp, kp, vp, iqkp);
        }
        runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, @intCast(P), @backingInt(tc.kv_mode), qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, true);
        // Save cached MTP prefix output at `P - 1` (anchor token `999_999` at `P - 1`) to verify cache immutability later!
        for (0..P) |pos| {
            const next_tok: usize = if (pos + 1 < P) (1000 + pos + 1) else 999_999;
            slot_p[pos] = seed_slot;
            pos_p[pos] = @intCast(pos);
            fillTokenRow(pos, next_tok, pos, true, qp, kp, vp, iqkp);
        }
        runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, @intCast(P), 0, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, true);
        var cached_mtp_boundary_ref: [n_heads * D]u16 = undefined;
        @memcpy(&cached_mtp_boundary_ref, out_p[(P - 1) * n_heads * D .. P * n_heads * D]);

        // Zero-copy snapshot: retain `seed_slot`'s prefix blocks, then release `seed_slot`
        const cached_prefix_blks = try alloc.dupe(u32, sched.slots[seed_slot].kv_blocks.items[0..prefix_blks]);
        defer alloc.free(cached_prefix_blks);
        for (cached_prefix_blks) |b| sched.retainBlock(b);
        sched.releaseSlot(seed_slot);
        try std.testing.expectEqual(@as(usize, total_kv_blocks - prefix_blks), sched.freeKvBlocks());

        // Restore ZERO-COPY onto 4 concurrent slots simultaneously (`0` extra blocks allocated!)
        var active_slots: [4]u16 = undefined;
        for (0..4) |branch| {
            active_slots[branch] = try sched.acquireSlot(64);
            try sched.attachSharedBlocks(active_slots[branch], cached_prefix_blks);
            syncBtbl(&sched, active_slots[branch], btbl_p);
        }
        // Still using EXACTLY `1x` prefix blocks for 4 live concurrent slots + cache!
        try std.testing.expectEqual(@as(usize, total_kv_blocks - prefix_blks), sched.freeKvBlocks());
        for (cached_prefix_blks) |b| try std.testing.expectEqual(@as(u16, 5), sched.blockRefCount(b));

        // Diverge all 4 concurrent slots:
        // (a) MTP boundary patch at `P - 1` (CoW-unshares ONLY block `(P - 1) / 16`!)
        // (b) On branch 2, simulate speculative verify overshoot (write wrong draft tokens `P..P+7`, rollback to `P+2`)!
        // (c) Suffix prefill `P..full_len-1` on both QSA and MTP!
        for (0..4) |branch| {
            const sid = active_slots[branch];
            // (a) MTP boundary patch at `P - 1` with `suffix_b[0]`
            try cowPrepare(&sched, sid, @intCast(P - 1), @intCast(P), btbl_p, qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, kv_blk_bytes);
            slot_p[0] = sid;
            pos_p[0] = @intCast(P - 1);
            fillTokenRow(0, 50_000 + branch * 1000, P - 1, true, qp, kp, vp, iqkp);
            runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, 1, 0, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, false);

            // (b) Speculative verify overshoot & rollback on branch 2: write 8 draft tokens `P..P+7`, reject `P+2..P+7`!
            if (branch == 2) {
                try cowPrepare(&sched, sid, @intCast(P), @intCast(P + 8), btbl_p, qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, kv_blk_bytes);
                for (0..8) |i| {
                    slot_p[i] = sid;
                    pos_p[i] = @intCast(P + i);
                    // First 2 tokens accepted (`suffix_2[0..2]`), next 6 wrong drafts (`777_000 + i`)!
                    const tok: usize = if (i < 2) (50_000 + branch * 1000 + i) else (777_000 + i);
                    fillTokenRow(i, tok, P + i, false, qp, kp, vp, iqkp);
                }
                runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, 8, @backingInt(tc.kv_mode), qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, false);
            }

            // (c) Suffix prefill `P..full_len-1` (for branch 2, overwrites rejected drafts `P+2..` cleanly!)
            const start_off: usize = if (branch == 2) 2 else 0;
            const rem_len: usize = suffix_len - start_off;
            try cowPrepare(&sched, sid, @intCast(P + start_off), @intCast(full_len), btbl_p, qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, kv_blk_bytes);
            for (0..rem_len) |i| {
                const pos = P + start_off + i;
                slot_p[i] = sid;
                pos_p[i] = @intCast(pos);
                fillTokenRow(i, 50_000 + branch * 1000 + start_off + i, pos, false, qp, kp, vp, iqkp);
            }
            runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, @intCast(rem_len), @backingInt(tc.kv_mode), qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, false);

            // Suffix MTP prefill `P..full_len-1` (evaluating final MTP output at `full_len - 1`)
            for (0..suffix_len) |i| {
                const pos = P + i;
                slot_p[i] = sid;
                pos_p[i] = @intCast(pos);
                fillTokenRow(i, 50_000 + branch * 1000 + i + 1, pos, true, qp, kp, vp, iqkp);
            }
            runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, @intCast(suffix_len), 0, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, true);

            // Verify MTP output & selected top-512 blocks match uncached full prefill BIT-EXACTLY!
            try std.testing.expectEqualSlices(u32, &ref_mtp_sel[branch], sel_p[(suffix_len - 1) * max_sel .. suffix_len * max_sel]);
            try std.testing.expectEqualSlices(u16, &ref_mtp_out[branch], out_p[(suffix_len - 1) * n_heads * D .. suffix_len * n_heads * D]);
        }

        // Batched concurrent QSA decode step at `pos = full_len` across ALL 4 slots in ONE GPU launch!
        for (0..4) |branch| {
            const sid = active_slots[branch];
            try cowPrepare(&sched, sid, @intCast(full_len), @intCast(full_len + 1), btbl_p, qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, kv_blk_bytes);
            slot_p[branch] = sid;
            pos_p[branch] = @intCast(full_len);
            fillTokenRow(branch, 50_000 + branch * 1000 + suffix_len, full_len, false, qp, kp, vp, iqkp);
        }
        runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, 4, @backingInt(tc.kv_mode), qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, true);

        // Verify ALL 4 concurrent slots match uncached full prefill BIT-EXACTLY on QSA attention + top-512 blocks!
        for (0..4) |branch| {
            try std.testing.expectEqualSlices(u32, &ref_qsa_sel[branch], sel_p[branch * max_sel .. (branch + 1) * max_sel]);
            try std.testing.expectEqualSlices(u16, &ref_qsa_out[branch], out_p[branch * n_heads * D .. (branch + 1) * n_heads * D]);
        }

        // Verify ~1x prefix block sharing across all 4 live slots:
        // All prefix blocks `0..(prefix_blks - 2)` STILL have `ref_count == 5` (4 live slots + cache)!
        for (0..prefix_blks - 1) |bi| {
            try std.testing.expectEqual(@as(u16, 5), sched.blockRefCount(cached_prefix_blks[bi]));
        }
        // The cached tail/boundary block `prefix_blks - 1` has `ref_count == 1` (untouched in cache!)
        try std.testing.expectEqual(@as(u16, 1), sched.blockRefCount(cached_prefix_blks[prefix_blks - 1]));
        // Total allocated blocks across 4 concurrent live slots + cache <= prefix_blks + 4 * (1 CoW + 4 suffix) = ~149 << 4 * 133 = 532!
        const used_blks = total_kv_blocks - sched.freeKvBlocks();
        try std.testing.expect(used_blks <= prefix_blks + 24);

        // Verify original cached prefix was NEVER corrupted by any of the 4 CoW-diverging slots or MTP boundary patches!
        const verify_slot = try sched.acquireSlot(16);
        try sched.attachSharedBlocks(verify_slot, cached_prefix_blks);
        syncBtbl(&sched, verify_slot, btbl_p);
        slot_p[0] = verify_slot;
        pos_p[0] = @intCast(P - 1);
        fillTokenRow(0, 999_999, P - 1, true, qp, kp, vp, iqkp);
        // Read-only attention check against the cached MTP boundary block (note: re-running idx1/prep on cached block would mutate if we wrote, so first verify without writing, or CoW-unshare `verify_slot`!)
        try cowPrepare(&sched, verify_slot, @intCast(P - 1), @intCast(P), btbl_p, qsa_k_pool, qsa_v_pool, qsa_rawk, qsa_blkk, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, kv_blk_bytes);
        runLayer(ctx, k_prep, k_idx1, k_idx2, k_idx3, k_attn, 1, 0, mtp_k_pool, mtp_v_pool, mtp_rawk, mtp_blkk, qproj_buf, kproj_buf, vproj_buf, idx_qk_buf, qnw_buf, knw_buf, qln_buf, kln_buf, q_buf, g_buf, qidx_buf, sel_buf, scnt_buf, slot_buf, pos_buf, btbl_buf, out_buf, true);
        try std.testing.expectEqualSlices(u16, &cached_mtp_boundary_ref, out_p[0 .. n_heads * D]);
        sched.releaseSlot(verify_slot);

        // Release all 4 active slots + cached prefix entry -> assert ZERO block leaks!
        for (active_slots) |sid| sched.releaseSlot(sid);
        for (cached_prefix_blks) |b| sched.releaseBlock(b);
        try std.testing.expectEqual(@as(usize, total_kv_blocks), sched.freeKvBlocks());
        for (0..total_kv_blocks) |b| try std.testing.expectEqual(@as(u16, 0), sched.blockRefCount(@intCast(b)));
    }
}

fn fillNonZeroPattern(bytes: []u8, seed: u64) void {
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

fn fillBoundedNonZeroBf16(dst: []u16, seed: u64, scale: f32) void {
    var rng = std.Random.Xoshiro256.init(if (seed != 0) seed else 0x9E3779B97F4A7C15);
    for (dst) |*v| {
        const r = rng.random().int(u32);
        const mag = (0.0625 + 0.9375 * (@as(f32, @floatFromInt(r & 0x7FFF)) / 32767.0)) * scale;
        const val = if ((r & 0x8000) != 0) -mag else mag;
        const h = f32ToBf16(val);
        v.* = if (h == 0 or h == 0x8000) f32ToBf16(scale * 0.25) else h;
    }
}

fn medianAndIqr(samples: []f64) struct { median: f64, iqr: f64 } {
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

const AbbaResult = struct {
    control_median_ms: f64,
    control_iqr_ms: f64,
    candidate_median_ms: f64,
    candidate_iqr_ms: f64,
    speedup_ratio: f64,
    rel_gain: f64,
    aa_noise_ratio: f64,
    keep_recommended: bool,
};

const BenchArmFn = *const fn (user_ctx: *anyopaque, ctx: *c.Q4MetalCtx) anyerror!f64;

fn pairedAbbaQ4(
    ctx: *c.Q4MetalCtx,
    pairs: usize,
    flush_mib: usize,
    user_ctx: *anyopaque,
    control_fn: BenchArmFn,
    candidate_fn: BenchArmFn,
) !AbbaResult {
    const eff_pairs = std.math.clamp(pairs, 2, 32);
    const flush_bytes = @max(flush_mib, 16) << 20;
    const k_flush = c.q4_metal_get_kernel(ctx, "q4_bench_bw_copy");
    if (k_flush < 0) return error.KernelNotFound;
    const flush_src = c.q4_metal_alloc_shared(ctx, flush_bytes) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(flush_src);
    const flush_dst = c.q4_metal_alloc_shared(ctx, flush_bytes) orelse return error.AllocFailed;
    defer c.q4_metal_buf_free(flush_dst);
    fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(flush_src).?))[0..flush_bytes], 0xA11CE5EED);
    fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(flush_dst).?))[0..flush_bytes], 0xB0B5EED99);

    const fp = c.Q4BwProbeParams{ .n_vec4 = @intCast(flush_bytes / 16) };
    const doFlush = struct {
        fn run(m: *c.Q4MetalCtx, k: c_int, s: *c.Q4MetalBuf, d: *c.Q4MetalBuf, p: *const c.Q4BwProbeParams) void {
            c.q4_metal_begin(m, 0);
            c.q4_metal_set_buf(m, s, 0, 0);
            c.q4_metal_set_buf(m, d, 0, 1);
            c.q4_metal_set_bytes(m, p, @sizeOf(c.Q4BwProbeParams), 2);
            c.q4_metal_dispatch_threadgroups(m, k, 2048, 1, 1, 256, 1, 1);
            _ = c.q4_metal_commit_wait(m);
        }
    }.run;

    _ = try control_fn(user_ctx, ctx);
    _ = try candidate_fn(user_ctx, ctx);

    var ctl_a: [32]f64 = undefined;
    var ctl_b: [32]f64 = undefined;
    var cand_a: [32]f64 = undefined;
    var cand_b: [32]f64 = undefined;

    for (0..eff_pairs) |i| {
        if ((i % 2) == 0) {
            doFlush(ctx, k_flush, flush_src, flush_dst, &fp);
            ctl_a[i] = try control_fn(user_ctx, ctx);
            doFlush(ctx, k_flush, flush_src, flush_dst, &fp);
            cand_a[i] = try candidate_fn(user_ctx, ctx);
            doFlush(ctx, k_flush, flush_src, flush_dst, &fp);
            cand_b[i] = try candidate_fn(user_ctx, ctx);
            doFlush(ctx, k_flush, flush_src, flush_dst, &fp);
            ctl_b[i] = try control_fn(user_ctx, ctx);
        } else {
            doFlush(ctx, k_flush, flush_src, flush_dst, &fp);
            cand_a[i] = try candidate_fn(user_ctx, ctx);
            doFlush(ctx, k_flush, flush_src, flush_dst, &fp);
            ctl_a[i] = try control_fn(user_ctx, ctx);
            doFlush(ctx, k_flush, flush_src, flush_dst, &fp);
            ctl_b[i] = try control_fn(user_ctx, ctx);
            doFlush(ctx, k_flush, flush_src, flush_dst, &fp);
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
        .rel_gain = rel_gain,
        .aa_noise_ratio = aa_noise,
        .keep_recommended = rel_gain > @max(0.01, 2.0 * aa_noise),
    };
}

fn cosineBf16Slice(a: []const u16, b: []const u16) struct { cos: f64, nan_count: usize } {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var nans: usize = 0;
    for (a, b) |av, bv| {
        const fa: f64 = bf16ToF32(av);
        const fb: f64 = bf16ToF32(bv);
        if (!std.math.isFinite(fa) or !std.math.isFinite(fb)) {
            nans += 1;
            continue;
        }
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    const cos = if (na > 0.0 and nb > 0.0) dot / (@sqrt(na) * @sqrt(nb)) else 0.0;
    return .{ .cos = cos, .nan_count = nans };
}

fn cosineF32Slice(a: []const f32, b: []const f32) struct { cos: f64, nan_count: usize } {
    std.debug.assert(a.len == b.len);
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    var nans: usize = 0;
    for (a, b) |av, bv| {
        if (!std.math.isFinite(av) or !std.math.isFinite(bv)) {
            nans += 1;
            continue;
        }
        dot += @as(f64, av) * @as(f64, bv);
        na += @as(f64, av) * @as(f64, av);
        nb += @as(f64, bv) * @as(f64, bv);
    }
    const cos = if (na > 0.0 and nb > 0.0) dot / (@sqrt(na) * @sqrt(nb)) else 0.0;
    return .{ .cos = cos, .nan_count = nans };
}

test "Unit: NAX batch crossover policy preserves bit_locked and matches empirical thresholds" {
    const engine_mod = @import("engine.zig");
    const weights_mod = @import("weights.zig");
    const E = engine_mod.Engine;

    const qkv_q4 = weights_mod.QuantLinearRef{ .mode = 5, .out_dim = 8192, .in_dim = 2048 };
    const z_q4 = weights_mod.QuantLinearRef{ .mode = 5, .out_dim = 4096, .in_dim = 2048 };
    const z_bf16 = weights_mod.QuantLinearRef{ .mode = 0, .out_dim = 4096, .in_dim = 2048 };
    const out_q4 = weights_mod.QuantLinearRef{ .mode = 5, .out_dim = 2048, .in_dim = 4096 };
    const out_bf16 = weights_mod.QuantLinearRef{ .mode = 0, .out_dim = 2048, .in_dim = 4096 };
    const kv_q8 = weights_mod.QuantLinearRef{ .mode = 2, .out_dim = 512, .in_dim = 2048 };
    const kv_bf16 = weights_mod.QuantLinearRef{ .mode = 0, .out_dim = 512, .in_dim = 2048 };
    const idx_q8 = weights_mod.QuantLinearRef{ .mode = 2, .out_dim = 640, .in_dim = 2048 };
    const lm_q6 = weights_mod.QuantLinearRef{ .mode = 4, .out_dim = 248_320, .in_dim = 2048 };
    const hc_up_bf16 = weights_mod.QuantLinearRef{ .mode = 0, .out_dim = 8192, .in_dim = 256 };

    // bit_locked MUST stay on decode for M = 1..8 across all shapes (lossless speculative verify invariant!)
    for ([_]weights_mod.QuantLinearRef{ qkv_q4, z_q4, z_bf16, out_q4, out_bf16, kv_q8, kv_bf16, idx_q8, lm_q6, hc_up_bf16 }) |lin| {
        for (1..9) |m_usize| {
            try std.testing.expect(E.qmmUseDecode(.bit_locked, lin, @intCast(m_usize)));
        }
        // M = 1..3 always stay on decode in flash mode too
        for (1..4) |m_usize| {
            try std.testing.expect(E.qmmUseDecode(.flash, lin, @intCast(m_usize)));
        }
        // M > 16 always uses NAX
        try std.testing.expect(!E.qmmUseDecode(.flash, lin, 17));
    }

    // M = 4: 8192x2048 quant & 4096x2048 BF16 cross to NAX m16; 4096x2048 quant & lm_head stay on decode
    try std.testing.expect(!E.qmmUseDecode(.flash, qkv_q4, 4));
    try std.testing.expect(!E.qmmUseDecode(.flash, z_bf16, 4));
    try std.testing.expect(E.qmmUseDecode(.flash, z_q4, 4));
    try std.testing.expect(E.qmmUseDecode(.flash, lm_q6, 4));
    try std.testing.expect(!E.qmmUseDecode(.flash, lm_q6, 5));

    // 2048x4096: quantized stays on decode through M <= 8 (+27..38% at M=5, +6..19% at M=8), NAX at M >= 9; BF16 NAX at M >= 5
    try std.testing.expect(E.qmmUseDecode(.flash, out_q4, 5));
    try std.testing.expect(E.qmmUseDecode(.flash, out_q4, 8));
    try std.testing.expect(!E.qmmUseDecode(.flash, out_q4, 9));
    try std.testing.expect(!E.qmmUseDecode(.flash, out_q4, 12));
    try std.testing.expect(!E.qmmUseDecode(.flash, out_bf16, 5));

    // 512/640x2048: BF16 crosses at M > 8, quantized crosses at M > 11 (M = 12..16)
    try std.testing.expect(E.qmmUseDecode(.flash, kv_bf16, 8));
    try std.testing.expect(!E.qmmUseDecode(.flash, kv_bf16, 9));
    try std.testing.expect(E.qmmUseDecode(.flash, kv_q8, 8));
    try std.testing.expect(E.qmmUseDecode(.flash, kv_q8, 11));
    try std.testing.expect(!E.qmmUseDecode(.flash, kv_q8, 12));
    try std.testing.expect(!E.qmmUseDecode(.flash, idx_q8, 12));
    try std.testing.expect(!E.qmmUseDecode(.flash, idx_q8, 16));

    // hc.up BF16 at M = 8 uses qmm_nax_m16 (+ hc_combine)
    try std.testing.expect(!E.qmmUseDecode(.flash, hc_up_bf16, 8));

    // Exact UMA runtime scratch accounting scales above 2,330 MiB at mr = 8,192 (never underestimates large prefill chunks!)
    const scratch_4k = E.estimateRuntimeScratchBytes(8, 4096, 16384, false);
    const scratch_8k = E.estimateRuntimeScratchBytes(16, 8192, 16384, false);
    try std.testing.expect(scratch_8k > scratch_4k);
    try std.testing.expect(scratch_8k > 2400 * 1024 * 1024);
    try std.testing.expectEqual(@as(u32, 7), E.hc_up_bf16_decode_max_m);
    try std.testing.expectEqual(@as(u32, 11), E.hc_up_q8_decode_max_m);
    try std.testing.expectEqual(@as(u32, 256), E.hc_down_bf16_decode_max_m);
    try std.testing.expectEqual(@as(u32, 64), E.hc_down_q8_decode_max_m);
    try std.testing.expectEqual(@as(u32, 257), E.hc_up_fused_nax_min_m);
    try std.testing.expectEqual(@as(u32, 31), E.moe_route_decode_max_m);
    try std.testing.expectEqual(@as(u32, 16), E.moe_decode_max_m);
}

test "GPU parity: ragged M=4,5,8,12,16,17,24,31,32 decode vs NAX for HC, MoE router, MoE experts, and QMM" {
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_xs = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
    const k_qmm_dec = c.q4_metal_get_kernel(ctx, "q4_qmm_decode");
    const k_qmm_m16 = c.q4_metal_get_kernel(ctx, "q4_qmm_nax_m16");
    const k_qmm_bf16 = c.q4_metal_get_kernel(ctx, "q4_qmm_bf16_nax");
    const k_qmm_nax = c.q4_metal_get_kernel(ctx, "q4_qmm_nax");
    const k_hc_down_dec = c.q4_metal_get_kernel(ctx, "q4_hc_down_decode");
    const k_hc_down_act = c.q4_metal_get_kernel(ctx, "q4_hc_down_act");
    const k_hc_up_dec = c.q4_metal_get_kernel(ctx, "q4_hc_up_combine_decode");
    const k_hc_up_nax = c.q4_metal_get_kernel(ctx, "q4_hc_up_combine_nax");
    const k_hc_comb = c.q4_metal_get_kernel(ctx, "q4_hc_combine");
    const k_rl_dec = c.q4_metal_get_kernel(ctx, "q4_moe_route_logits");
    const k_rl_nax = c.q4_metal_get_kernel(ctx, "q4_moe_route_logits_nax");
    const k_dmap = c.q4_metal_get_kernel(ctx, "q4_moe_decode_map");
    const k_dw13 = c.q4_metal_get_kernel(ctx, "q4_moe_w13_decode_shared");
    const k_dw2 = c.q4_metal_get_kernel(ctx, "q4_moe_w2_slot_shared");
    const k_build = c.q4_metal_get_kernel(ctx, "q4_moe_build_tiles");
    const k_gx = c.q4_metal_get_kernel(ctx, "q4_moe_gather_x");
    const k_w13_nax = c.q4_metal_get_kernel(ctx, "q4_moe_w13_nax");
    const k_w2_nax = c.q4_metal_get_kernel(ctx, "q4_moe_w2_nax");
    const k_sum_k = c.q4_metal_get_kernel(ctx, "q4_moe_sum_k");
    try std.testing.expect(k_xs >= 0 and k_qmm_dec >= 0 and k_qmm_m16 >= 0 and k_qmm_bf16 >= 0 and k_qmm_nax >= 0);
    try std.testing.expect(k_hc_down_dec >= 0 and k_hc_down_act >= 0 and k_hc_up_dec >= 0 and k_hc_up_nax >= 0 and k_hc_comb >= 0);
    try std.testing.expect(k_rl_dec >= 0 and k_rl_nax >= 0);
    try std.testing.expect(k_dmap >= 0 and k_dw13 >= 0 and k_dw2 >= 0 and k_build >= 0 and k_gx >= 0 and k_w13_nax >= 0 and k_w2_nax >= 0 and k_sum_k >= 0);

    // 1. Hyper-Connection down (BF16 & Q8, N=260 & final_hc N=256) and up+combine (BF16 & Q8) across M = 4..32
    {
        const H: usize = 2048;
        const HC: usize = 4;
        const DIM: usize = H * HC;
        const LOW: usize = 256;
        const DOWN_N: usize = LOW + HC;
        const max_m: usize = 32;

        const normed_b = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(normed_b);
        const w_down_bf16 = c.q4_metal_alloc_shared(ctx, DOWN_N * DIM * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_down_bf16);
        const w_down_q8 = c.q4_metal_alloc_shared(ctx, DOWN_N * DIM) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_down_q8);
        const sc_down_q8 = c.q4_metal_alloc_shared(ctx, DOWN_N * (DIM / 64) * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(sc_down_q8);
        const bi_down_q8 = c.q4_metal_alloc_shared(ctx, DOWN_N * (DIM / 64) * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(bi_down_q8);
        const w_up_bf16 = c.q4_metal_alloc_shared(ctx, DIM * LOW * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_up_bf16);
        const w_up_q8 = c.q4_metal_alloc_shared(ctx, DIM * LOW) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_up_q8);
        const sc_up_q8 = c.q4_metal_alloc_shared(ctx, DIM * (LOW / 64) * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(sc_up_q8);
        const bi_up_q8 = c.q4_metal_alloc_shared(ctx, DIM * (LOW / 64) * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(bi_up_q8);
        const down_raw_b = c.q4_metal_alloc_shared(ctx, max_m * DOWN_N * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(down_raw_b);
        const wlow_dec_b = c.q4_metal_alloc_shared(ctx, max_m * LOW * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(wlow_dec_b);
        const inj_dec_b = c.q4_metal_alloc_shared(ctx, max_m * HC * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(inj_dec_b);
        const wlow_nax_b = c.q4_metal_alloc_shared(ctx, max_m * LOW * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(wlow_nax_b);
        const inj_nax_b = c.q4_metal_alloc_shared(ctx, max_m * HC * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(inj_nax_b);
        const up_tmp_b = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(up_tmp_b);
        const mixed_dec_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(mixed_dec_b);
        const mixed_nax_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(mixed_nax_b);
        const xs_b = c.q4_metal_alloc_shared(ctx, max_m * (DIM / 64) * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(xs_b);

        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(normed_b).?)))[0 .. max_m * DIM], 0x1001, 0.5);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_down_bf16).?)))[0 .. DOWN_N * DIM], 0x1002, 0.05);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w_down_q8).?))[0 .. DOWN_N * DIM], 0x1003);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc_down_q8).?)))[0 .. DOWN_N * (DIM / 64)], 0x1004, 0.002);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi_down_q8).?)))[0 .. DOWN_N * (DIM / 64)], 0x1005, 0.25);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_up_bf16).?)))[0 .. DIM * LOW], 0x1006, 0.15);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w_up_q8).?))[0 .. DIM * LOW], 0x1007);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc_up_q8).?)))[0 .. DIM * (LOW / 64)], 0x1008, 0.003);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi_up_q8).?)))[0 .. DIM * (LOW / 64)], 0x1009, 0.35);

        for ([_]u32{ 0, 2 }) |mode| {
            for ([_]u32{ 4, 5, 8, 12, 16, 17, 24, 32 }) |M| {
                const p_down = c.Q4QmmParams{ .M = M, .N = DOWN_N, .K = DIM, .mode = mode, .group_size = 64 };
                const p_dact = c.Q4HcDownActParams{ .rows = M, .lowrank = LOW, .hc_count = HC, .use_combine = 1 };
                const p_up_qmm = c.Q4QmmParams{ .M = M, .N = DIM, .K = LOW, .mode = mode, .group_size = 64 };
                const p_comb = c.Q4HcCombineParams{ .rows = M, .hidden_size = H, .hc_count = HC };
                const px_dim = c.Q4XsumParams{ .rows = M, .K = DIM };
                const px_low = c.Q4XsumParams{ .rows = M, .K = LOW };

                c.q4_metal_begin(ctx, 0);
                // Decode HC down
                c.q4_metal_set_buf(ctx, normed_b, 0, 0);
                c.q4_metal_set_buf(ctx, if (mode == 0) w_down_bf16 else w_down_q8, 0, 1);
                c.q4_metal_set_buf(ctx, sc_down_q8, 0, 2);
                c.q4_metal_set_buf(ctx, bi_down_q8, 0, 3);
                c.q4_metal_set_buf(ctx, wlow_dec_b, 0, 4);
                c.q4_metal_set_buf(ctx, inj_dec_b, 0, 5);
                c.q4_metal_set_bytes(ctx, &p_down, @sizeOf(c.Q4QmmParams), 6);
                c.q4_metal_dispatch_threadgroups(ctx, k_hc_down_dec, DOWN_N, (M + 7) / 8, 1, 128, 1, 1);

                // Decode HC up+combine
                c.q4_metal_set_buf(ctx, wlow_dec_b, 0, 0);
                c.q4_metal_set_buf(ctx, normed_b, 0, 1);
                c.q4_metal_set_buf(ctx, if (mode == 0) w_up_bf16 else w_up_q8, 0, 2);
                c.q4_metal_set_buf(ctx, sc_up_q8, 0, 3);
                c.q4_metal_set_buf(ctx, bi_up_q8, 0, 4);
                c.q4_metal_set_buf(ctx, mixed_dec_b, 0, 5);
                c.q4_metal_set_bytes(ctx, &p_up_qmm, @sizeOf(c.Q4QmmParams), 6);
                c.q4_metal_dispatch_threadgroups(ctx, k_hc_up_dec, H / 4, 1, 1, 128, 1, 1);

                // NAX HC down + hc_down_act
                if (mode != 0) {
                    c.q4_metal_set_buf(ctx, normed_b, 0, 0);
                    c.q4_metal_set_buf(ctx, xs_b, 0, 1);
                    c.q4_metal_set_bytes(ctx, &px_dim, @sizeOf(c.Q4XsumParams), 2);
                    c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((DIM / 64) + 15) / 16, M, 1, 32, 1, 1);
                }
                if (mode == 0) {
                    c.q4_metal_set_buf(ctx, normed_b, 0, 0);
                    c.q4_metal_set_buf(ctx, w_down_bf16, 0, 1);
                    c.q4_metal_set_buf(ctx, down_raw_b, 0, 2);
                    c.q4_metal_set_bytes(ctx, &p_down, @sizeOf(c.Q4QmmParams), 3);
                    c.q4_metal_dispatch_threadgroups(ctx, k_qmm_bf16, (DOWN_N + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);
                } else {
                    c.q4_metal_set_buf(ctx, normed_b, 0, 0);
                    c.q4_metal_set_buf(ctx, w_down_q8, 0, 1);
                    c.q4_metal_set_buf(ctx, sc_down_q8, 0, 2);
                    c.q4_metal_set_buf(ctx, bi_down_q8, 0, 3);
                    c.q4_metal_set_buf(ctx, down_raw_b, 0, 4);
                    c.q4_metal_set_bytes(ctx, &p_down, @sizeOf(c.Q4QmmParams), 5);
                    c.q4_metal_set_buf(ctx, xs_b, 0, 6);
                    c.q4_metal_dispatch_threadgroups(ctx, k_qmm_nax, (DOWN_N + 63) / 64, (M + 31) / 32, 1, 128, 1, 1);
                }
                c.q4_metal_set_buf(ctx, down_raw_b, 0, 0);
                c.q4_metal_set_buf(ctx, wlow_nax_b, 0, 1);
                c.q4_metal_set_buf(ctx, inj_nax_b, 0, 2);
                c.q4_metal_set_bytes(ctx, &p_dact, @sizeOf(c.Q4HcDownActParams), 3);
                c.q4_metal_dispatch_threadgroups(ctx, k_hc_down_act, M, 1, 1, 256, 1, 1);

                // NAX HC up (m16 for M<=16, bf16_nax/qmm_nax for M>16) + hc_combine
                if (mode != 0) {
                    c.q4_metal_set_buf(ctx, wlow_nax_b, 0, 0);
                    c.q4_metal_set_buf(ctx, xs_b, 0, 1);
                    c.q4_metal_set_bytes(ctx, &px_low, @sizeOf(c.Q4XsumParams), 2);
                    c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((LOW / 64) + 15) / 16, M, 1, 32, 1, 1);
                }
                if (M <= 16) {
                    c.q4_metal_set_buf(ctx, wlow_nax_b, 0, 0);
                    c.q4_metal_set_buf(ctx, if (mode == 0) w_up_bf16 else w_up_q8, 0, 1);
                    c.q4_metal_set_buf(ctx, sc_up_q8, 0, 2);
                    c.q4_metal_set_buf(ctx, bi_up_q8, 0, 3);
                    c.q4_metal_set_buf(ctx, up_tmp_b, 0, 4);
                    c.q4_metal_set_bytes(ctx, &p_up_qmm, @sizeOf(c.Q4QmmParams), 5);
                    c.q4_metal_set_buf(ctx, xs_b, 0, 6);
                    c.q4_metal_dispatch_threadgroups(ctx, k_qmm_m16, (DIM + 15) / 16, 1, 1, 128, 1, 1);
                } else if (mode == 0) {
                    c.q4_metal_set_buf(ctx, wlow_nax_b, 0, 0);
                    c.q4_metal_set_buf(ctx, w_up_bf16, 0, 1);
                    c.q4_metal_set_buf(ctx, up_tmp_b, 0, 2);
                    c.q4_metal_set_bytes(ctx, &p_up_qmm, @sizeOf(c.Q4QmmParams), 3);
                    c.q4_metal_dispatch_threadgroups(ctx, k_qmm_bf16, (DIM + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);
                } else {
                    c.q4_metal_set_buf(ctx, wlow_nax_b, 0, 0);
                    c.q4_metal_set_buf(ctx, w_up_q8, 0, 1);
                    c.q4_metal_set_buf(ctx, sc_up_q8, 0, 2);
                    c.q4_metal_set_buf(ctx, bi_up_q8, 0, 3);
                    c.q4_metal_set_buf(ctx, up_tmp_b, 0, 4);
                    c.q4_metal_set_bytes(ctx, &p_up_qmm, @sizeOf(c.Q4QmmParams), 5);
                    c.q4_metal_set_buf(ctx, xs_b, 0, 6);
                    c.q4_metal_dispatch_threadgroups(ctx, k_qmm_nax, (DIM + 63) / 64, (M + 31) / 32, 1, 128, 1, 1);
                }
                c.q4_metal_set_buf(ctx, normed_b, 0, 0);
                c.q4_metal_set_buf(ctx, up_tmp_b, 0, 1);
                c.q4_metal_set_buf(ctx, mixed_nax_b, 0, 2);
                c.q4_metal_set_bytes(ctx, &p_comb, @sizeOf(c.Q4HcCombineParams), 3);
                c.q4_metal_dispatch_threadgroups(ctx, k_hc_comb, M, 1, 1, 256, 1, 1);
                _ = c.q4_metal_commit_wait(ctx);

                const c_wl = cosineBf16Slice(
                    @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(wlow_dec_b).?)))[0 .. M * LOW],
                    @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(wlow_nax_b).?)))[0 .. M * LOW],
                );
                try std.testing.expectEqual(@as(usize, 0), c_wl.nan_count);
                try std.testing.expect(c_wl.cos >= 0.9999);

                const c_ij = cosineF32Slice(
                    @as([*]const f32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(inj_dec_b).?)))[0 .. M * HC],
                    @as([*]const f32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(inj_nax_b).?)))[0 .. M * HC],
                );
                try std.testing.expectEqual(@as(usize, 0), c_ij.nan_count);
                try std.testing.expect(c_ij.cos >= 0.9999);

                const c_mx = cosineBf16Slice(
                    @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(mixed_dec_b).?)))[0 .. M * H],
                    @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(mixed_nax_b).?)))[0 .. M * H],
                );
                try std.testing.expectEqual(@as(usize, 0), c_mx.nan_count);
                try std.testing.expect(c_mx.cos >= 0.9999);
            }
        }
    }

    // 2. MoE Router Logits (decode vs NAX) across M = 4, 5, 8, 12, 16, 17, 24, 31, 32
    {
        const H: usize = 2048;
        const E: usize = 256;
        const max_m: usize = 32;
        const x_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(x_b);
        const w_b = c.q4_metal_alloc_shared(ctx, E * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_b);
        const l_dec_b = c.q4_metal_alloc_shared(ctx, max_m * E * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(l_dec_b);
        const l_nax_b = c.q4_metal_alloc_shared(ctx, max_m * E * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(l_nax_b);

        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_b).?)))[0 .. max_m * H], 0x2001, 0.5);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_b).?)))[0 .. E * H], 0x2002, 0.1);

        for ([_]u32{ 4, 5, 8, 12, 16, 17, 24, 31, 32 }) |M| {
            const pr = c.Q4MoeRouteParams{ .rows = M, .hidden_size = H, .n_experts = E, .top_k = 8 };
            c.q4_metal_begin(ctx, 0);
            c.q4_metal_set_buf(ctx, x_b, 0, 0);
            c.q4_metal_set_buf(ctx, w_b, 0, 1);
            c.q4_metal_set_buf(ctx, l_dec_b, 0, 2);
            c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 3);
            c.q4_metal_dispatch_threadgroups(ctx, k_rl_dec, E / 4, 1, 1, 128, 1, 1);

            c.q4_metal_set_buf(ctx, x_b, 0, 0);
            c.q4_metal_set_buf(ctx, w_b, 0, 1);
            c.q4_metal_set_buf(ctx, l_nax_b, 0, 2);
            c.q4_metal_set_bytes(ctx, &pr, @sizeOf(c.Q4MoeRouteParams), 3);
            c.q4_metal_dispatch_threadgroups(ctx, k_rl_nax, E / 32, (M + 31) / 32, 1, 128, 1, 1);
            _ = c.q4_metal_commit_wait(ctx);

            const cr = cosineF32Slice(
                @as([*]const f32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(l_dec_b).?)))[0 .. M * E],
                @as([*]const f32, @ptrCast(@alignCast(c.q4_metal_buf_ptr(l_nax_b).?)))[0 .. M * E],
            );
            try std.testing.expectEqual(@as(usize, 0), cr.nan_count);
            try std.testing.expect(cr.cos >= 0.9999);
        }
    }

    // 3. MoE Expert Projections Q4 (decode_shared vs NAX) across M = 4, 5, 8, 12, 16
    {
        const H: usize = 2048;
        const I: usize = 512;
        const E: usize = 32;
        const K_TOP: usize = 8;
        const max_m: usize = 16;

        const x_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(x_b);
        const idx_b = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(idx_b);
        const rw_b = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(rw_b);
        const w13_b = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 2)) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w13_b);
        const sc13_b = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(sc13_b);
        const bi13_b = c.q4_metal_alloc_shared(ctx, E * 2 * I * (H / 64) * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(bi13_b);
        const w2_b = c.q4_metal_alloc_shared(ctx, E * H * (I / 2)) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w2_b);
        const sc2_b = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(sc2_b);
        const bi2_b = c.q4_metal_alloc_shared(ctx, E * H * (I / 64) * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(bi2_b);
        const dmap_b = c.q4_metal_alloc_shared(ctx, @sizeOf(c.Q4DecodeExpertMap)) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(dmap_b);
        const act_b = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * I * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(act_b);
        const part_b = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(part_b);
        const out_dec_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out_dec_b);
        const out_nax_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(out_nax_b);
        const xs_b = c.q4_metal_alloc_shared(ctx, max_m * (H / 64) * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(xs_b);
        const xs_s_b = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * (H / 64) * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(xs_s_b);
        const srk_b = c.q4_metal_alloc_shared(ctx, max_m * K_TOP * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(srk_b);
        const tiles_b = c.q4_metal_alloc_shared(ctx, 258 * @sizeOf(c.Q4MoeTileDesc)) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(tiles_b);
        const tcnt_b = c.q4_metal_alloc_shared(ctx, 16) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(tcnt_b);

        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_b).?)))[0 .. max_m * H], 0x3001, 0.4);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w13_b).?))[0 .. E * 2 * I * (H / 2)], 0x3002);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc13_b).?)))[0 .. E * 2 * I * (H / 64)], 0x3003, 0.02);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi13_b).?)))[0 .. E * 2 * I * (H / 64)], 0x3004, 0.15);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w2_b).?))[0 .. E * H * (I / 2)], 0x3005);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc2_b).?)))[0 .. E * H * (I / 64)], 0x3006, 0.02);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi2_b).?)))[0 .. E * H * (I / 64)], 0x3007, 0.15);

        const idxp: [*]u32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(idx_b).?));
        const rwp: [*]f32 = @ptrCast(@alignCast(c.q4_metal_buf_ptr(rw_b).?));
        for (0..max_m) |r| {
            for (0..K_TOP) |k| {
                idxp[r * K_TOP + k] = if (k < 3) @intCast(k) else @intCast(3 + ((r * 5 + k * 7) % (E - 3)));
                rwp[r * K_TOP + k] = 1.0 / @as(f32, @floatFromInt(K_TOP));
            }
        }

        for ([_]u32{ 4, 5, 8, 12, 16 }) |M| {
            const pm = c.Q4MoeParams{ .rows = M, .hidden_size = H, .inter_size = I, .n_experts = E, .top_k = K_TOP, .mode = 5, .group_size = 64 };
            const m_top: u32 = M * @as(u32, @intCast(K_TOP));
            const dyn_tiles: u32 = @as(u32, @intCast(E)) + (m_top + 63) / 64;
            const ps = c.Q4MoeSortParams{ .rows = M, .top_k = K_TOP, .n_experts = E, .max_tiles = dyn_tiles };
            const pxx = c.Q4XsumParams{ .rows = M, .K = H };
            const pxa = c.Q4XsumParams{ .rows = m_top, .K = I };

            c.q4_metal_begin(ctx, 0);
            c.q4_metal_set_buf(ctx, idx_b, 0, 0);
            c.q4_metal_set_buf(ctx, dmap_b, 0, 1);
            c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 2);
            c.q4_metal_dispatch_threadgroups(ctx, k_dmap, 1, 1, 1, 128, 1, 1);

            c.q4_metal_set_buf(ctx, x_b, 0, 0);
            c.q4_metal_set_buf(ctx, dmap_b, 0, 1);
            c.q4_metal_set_buf(ctx, w13_b, 0, 2);
            c.q4_metal_set_buf(ctx, sc13_b, 0, 3);
            c.q4_metal_set_buf(ctx, bi13_b, 0, 4);
            c.q4_metal_set_buf(ctx, act_b, 0, 5);
            c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 6);
            c.q4_metal_dispatch_threadgroups(ctx, k_dw13, I / 4, m_top, 1, 128, 1, 1);

            c.q4_metal_set_buf(ctx, act_b, 0, 0);
            c.q4_metal_set_buf(ctx, dmap_b, 0, 1);
            c.q4_metal_set_buf(ctx, rw_b, 0, 2);
            c.q4_metal_set_buf(ctx, w2_b, 0, 3);
            c.q4_metal_set_buf(ctx, sc2_b, 0, 4);
            c.q4_metal_set_buf(ctx, bi2_b, 0, 5);
            c.q4_metal_set_buf(ctx, part_b, 0, 6);
            c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 7);
            c.q4_metal_dispatch_threadgroups(ctx, k_dw2, H / 16, m_top, 1, 128, 1, 1);

            c.q4_metal_set_buf(ctx, part_b, 0, 0);
            c.q4_metal_set_buf(ctx, out_dec_b, 0, 1);
            c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 2);
            c.q4_metal_dispatch_threadgroups(ctx, k_sum_k, M, 8, 1, 256, 1, 1);

            c.q4_metal_set_buf(ctx, idx_b, 0, 0);
            c.q4_metal_set_buf(ctx, srk_b, 0, 1);
            c.q4_metal_set_buf(ctx, tiles_b, 0, 2);
            c.q4_metal_set_buf(ctx, tcnt_b, 0, 3);
            c.q4_metal_set_bytes(ctx, &ps, @sizeOf(c.Q4MoeSortParams), 4);
            c.q4_metal_dispatch_threadgroups(ctx, k_build, 1, 1, 1, 256, 1, 1);

            c.q4_metal_set_buf(ctx, x_b, 0, 0);
            c.q4_metal_set_buf(ctx, xs_b, 0, 1);
            c.q4_metal_set_bytes(ctx, &pxx, @sizeOf(c.Q4XsumParams), 2);
            c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((H / 64) + 15) / 16, M, 1, 32, 1, 1);

            c.q4_metal_set_buf(ctx, x_b, 0, 0);
            c.q4_metal_set_buf(ctx, xs_b, 0, 1);
            c.q4_metal_set_buf(ctx, srk_b, 0, 2);
            c.q4_metal_set_buf(ctx, part_b, 0, 3);
            c.q4_metal_set_buf(ctx, xs_s_b, 0, 4);
            c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 5);
            c.q4_metal_dispatch_threadgroups(ctx, k_gx, m_top, 1, 1, 256, 1, 1);

            c.q4_metal_set_buf(ctx, part_b, 0, 0);
            c.q4_metal_set_buf(ctx, srk_b, 0, 1);
            c.q4_metal_set_buf(ctx, tiles_b, 0, 2);
            c.q4_metal_set_buf(ctx, tcnt_b, 0, 3);
            c.q4_metal_set_buf(ctx, w13_b, 0, 4);
            c.q4_metal_set_buf(ctx, sc13_b, 0, 5);
            c.q4_metal_set_buf(ctx, bi13_b, 0, 6);
            c.q4_metal_set_buf(ctx, act_b, 0, 7);
            c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 8);
            c.q4_metal_set_buf(ctx, xs_s_b, 0, 9);
            c.q4_metal_dispatch_threadgroups(ctx, k_w13_nax, I / 32, dyn_tiles, 1, 128, 1, 1);

            c.q4_metal_set_buf(ctx, act_b, 0, 0);
            c.q4_metal_set_buf(ctx, xs_s_b, 0, 1);
            c.q4_metal_set_bytes(ctx, &pxa, @sizeOf(c.Q4XsumParams), 2);
            c.q4_metal_dispatch_threadgroups(ctx, k_xs, ((I / 64) + 15) / 16, m_top, 1, 32, 1, 1);

            c.q4_metal_set_buf(ctx, act_b, 0, 0);
            c.q4_metal_set_buf(ctx, srk_b, 0, 1);
            c.q4_metal_set_buf(ctx, rw_b, 0, 2);
            c.q4_metal_set_buf(ctx, tiles_b, 0, 3);
            c.q4_metal_set_buf(ctx, tcnt_b, 0, 4);
            c.q4_metal_set_buf(ctx, w2_b, 0, 5);
            c.q4_metal_set_buf(ctx, sc2_b, 0, 6);
            c.q4_metal_set_buf(ctx, bi2_b, 0, 7);
            c.q4_metal_set_buf(ctx, part_b, 0, 8);
            c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 9);
            c.q4_metal_set_buf(ctx, xs_s_b, 0, 10);
            c.q4_metal_dispatch_threadgroups(ctx, k_w2_nax, H / 64, dyn_tiles, 1, 128, 1, 1);

            c.q4_metal_set_buf(ctx, part_b, 0, 0);
            c.q4_metal_set_buf(ctx, out_nax_b, 0, 1);
            c.q4_metal_set_bytes(ctx, &pm, @sizeOf(c.Q4MoeParams), 2);
            c.q4_metal_dispatch_threadgroups(ctx, k_sum_k, M, 8, 1, 256, 1, 1);
            _ = c.q4_metal_commit_wait(ctx);

            const cm = cosineBf16Slice(
                @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_dec_b).?)))[0 .. M * H],
                @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(out_nax_b).?)))[0 .. M * H],
            );
            try std.testing.expectEqual(@as(usize, 0), cm.nan_count);
            try std.testing.expect(cm.cos >= 0.9999);
        }
    }

    // 4. QMM decode vs qmm_nax_m16 across all changed shapes & modes for ragged M = 4, 5, 8, 12, 16
    {
        const max_m: usize = 16;
        const shapes = [_]struct { N: usize, K: usize, mode: u32 }{
            .{ .N = 512, .K = 2048, .mode = 0 },
            .{ .N = 512, .K = 2048, .mode = 2 },
            .{ .N = 512, .K = 2048, .mode = 5 },
            .{ .N = 640, .K = 2048, .mode = 2 },
            .{ .N = 2048, .K = 4096, .mode = 4 },
            .{ .N = 2048, .K = 4096, .mode = 5 },
            .{ .N = 4096, .K = 2048, .mode = 0 },
            .{ .N = 8192, .K = 2048, .mode = 2 },
            .{ .N = 8192, .K = 2048, .mode = 5 },
        };
        for (shapes) |sh| {
            const w_bytes: usize = switch (sh.mode) {
                0 => sh.N * sh.K * 2,
                2 => sh.N * sh.K,
                4 => sh.N * ((sh.K * 3) / 4),
                5 => sh.N * (sh.K / 2),
                else => unreachable,
            };
            const sb_len = sh.N * (sh.K / 64);
            const x_b = c.q4_metal_alloc_shared(ctx, max_m * sh.K * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(x_b);
            const w_b = c.q4_metal_alloc_shared(ctx, w_bytes) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(w_b);
            const sc_b = c.q4_metal_alloc_shared(ctx, sb_len * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(sc_b);
            const bi_b = c.q4_metal_alloc_shared(ctx, sb_len * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(bi_b);
            const xs_b = c.q4_metal_alloc_shared(ctx, max_m * (sh.K / 64) * 4) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(xs_b);
            const y_dec_b = c.q4_metal_alloc_shared(ctx, max_m * sh.N * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(y_dec_b);
            const y_m16_b = c.q4_metal_alloc_shared(ctx, max_m * sh.N * 2) orelse return error.AllocFailed;
            defer c.q4_metal_buf_free(y_m16_b);

            fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_b).?)))[0 .. max_m * sh.K], 0x4001 + sh.N + sh.mode, 0.5);
            if (sh.mode == 0) {
                fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_b).?)))[0 .. sh.N * sh.K], 0x4002 + sh.N, 0.1);
            } else {
                fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w_b).?))[0..w_bytes], 0x4002 + sh.N + sh.mode);
                fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(sc_b).?)))[0..sb_len], 0x4003 + sh.N, 0.01);
                fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(bi_b).?)))[0..sb_len], 0x4004 + sh.N, 0.2);
            }

            for ([_]u32{ 4, 5, 8, 12, 16 }) |M| {
                const pq = c.Q4QmmParams{ .M = M, .N = @intCast(sh.N), .K = @intCast(sh.K), .mode = sh.mode, .group_size = 64 };
                const px = c.Q4XsumParams{ .rows = M, .K = @intCast(sh.K) };
                c.q4_metal_begin(ctx, 0);
                c.q4_metal_set_buf(ctx, x_b, 0, 0);
                c.q4_metal_set_buf(ctx, w_b, 0, 1);
                c.q4_metal_set_buf(ctx, sc_b, 0, 2);
                c.q4_metal_set_buf(ctx, bi_b, 0, 3);
                c.q4_metal_set_buf(ctx, y_dec_b, 0, 4);
                c.q4_metal_set_bytes(ctx, &pq, @sizeOf(c.Q4QmmParams), 5);
                c.q4_metal_dispatch_threadgroups(ctx, k_qmm_dec, @intCast((sh.N + 3) / 4), 1, 1, 128, 1, 1);

                if (sh.mode != 0) {
                    c.q4_metal_set_buf(ctx, x_b, 0, 0);
                    c.q4_metal_set_buf(ctx, xs_b, 0, 1);
                    c.q4_metal_set_bytes(ctx, &px, @sizeOf(c.Q4XsumParams), 2);
                    c.q4_metal_dispatch_threadgroups(ctx, k_xs, @intCast(((sh.K / 64) + 15) / 16), M, 1, 32, 1, 1);
                }
                c.q4_metal_set_buf(ctx, x_b, 0, 0);
                c.q4_metal_set_buf(ctx, w_b, 0, 1);
                c.q4_metal_set_buf(ctx, sc_b, 0, 2);
                c.q4_metal_set_buf(ctx, bi_b, 0, 3);
                c.q4_metal_set_buf(ctx, y_m16_b, 0, 4);
                c.q4_metal_set_bytes(ctx, &pq, @sizeOf(c.Q4QmmParams), 5);
                c.q4_metal_set_buf(ctx, xs_b, 0, 6);
                c.q4_metal_dispatch_threadgroups(ctx, k_qmm_m16, @intCast((sh.N + 15) / 16), 1, 1, 128, 1, 1);
                _ = c.q4_metal_commit_wait(ctx);

                const cq = cosineBf16Slice(
                    @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_dec_b).?)))[0 .. M * sh.N],
                    @as([*]const u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(y_m16_b).?)))[0 .. M * sh.N],
                );
                try std.testing.expectEqual(@as(usize, 0), cq.nan_count);
                try std.testing.expect(cq.cos >= 0.9999);
            }
        }
    }
}

test "ABBA benchmark: before-vs-after NAX batched decode/verify crossovers (env KILN_QWEN4_BENCH_CROSSOVERS=1)" {
    if (getenv("KILN_QWEN4_BENCH_CROSSOVERS") == null) return;

    const engine_mod = @import("engine.zig");
    const weights_mod = @import("weights.zig");
    const ctx = try openTestMetal();
    defer c.q4_metal_free(ctx);

    const k_xs = c.q4_metal_get_kernel(ctx, "q4_xsum_gs64");
    const k_qmm_dec = c.q4_metal_get_kernel(ctx, "q4_qmm_decode");
    const k_qmm_m16 = c.q4_metal_get_kernel(ctx, "q4_qmm_nax_m16");
    const k_qmm_bf16 = c.q4_metal_get_kernel(ctx, "q4_qmm_bf16_nax");
    const k_hc_down_dec = c.q4_metal_get_kernel(ctx, "q4_hc_down_decode");
    const k_hc_down_act = c.q4_metal_get_kernel(ctx, "q4_hc_down_act");
    const k_hc_up_dec = c.q4_metal_get_kernel(ctx, "q4_hc_up_combine_decode");
    const k_hc_up_nax = c.q4_metal_get_kernel(ctx, "q4_hc_up_combine_nax");
    const k_hc_comb = c.q4_metal_get_kernel(ctx, "q4_hc_combine");
    const k_rl_dec = c.q4_metal_get_kernel(ctx, "q4_moe_route_logits");
    const k_rl_nax = c.q4_metal_get_kernel(ctx, "q4_moe_route_logits_nax");
    const k_rs = c.q4_metal_get_kernel(ctx, "q4_moe_route_select");

    const pairs: usize = 10;
    const flush_mib: usize = 256;

    const printRow = struct {
        fn p(label: []const u8, M: u32, r: AbbaResult) void {
            std.debug.print(
                "[VERIFY] {s:<38} M={d:>2} | old={d:>7.3}ms (iqr {d:>5.3}) | new={d:>7.3}ms (iqr {d:>5.3}) | gain={d:>6.2}% ({d:.3}x) | aa={d:>4.2}% | {s}\n",
                .{
                    label,
                    M,
                    r.control_median_ms,
                    r.control_iqr_ms,
                    r.candidate_median_ms,
                    r.candidate_iqr_ms,
                    r.rel_gain * 100.0,
                    r.speedup_ratio,
                    r.aa_noise_ratio * 100.0,
                    if (r.keep_recommended) "WIN" else if (r.rel_gain >= -0.01) "NEUTRAL" else "REGRESS",
                },
            );
        }
    }.p;

    // 1. Full 80-block Hyper-Connections Read Body (BF16, old policy vs new policy) across M = 1,4,5,8,12,16,17,24,32
    std.debug.print("\n=== [VERIFY 1] Full 80-block Hyper-Connections (BF16, Old vs New Policy) ===\n", .{});
    {
        const N_BLOCKS: usize = 80;
        const H: usize = 2048;
        const HC: usize = 4;
        const DIM: usize = H * HC;
        const LOW: usize = 256;
        const DOWN_N: usize = LOW + HC;
        const max_m: usize = 32;
        const down_b: usize = DOWN_N * DIM * 2;
        const up_b: usize = DIM * LOW * 2;

        const w_down = c.q4_metal_alloc_shared(ctx, N_BLOCKS * down_b) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_down);
        const w_up = c.q4_metal_alloc_shared(ctx, N_BLOCKS * up_b) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_up);
        const normed = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(normed);
        const down_raw = c.q4_metal_alloc_shared(ctx, max_m * DOWN_N * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(down_raw);
        const wlow = c.q4_metal_alloc_shared(ctx, max_m * LOW * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(wlow);
        const inj = c.q4_metal_alloc_shared(ctx, max_m * HC * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(inj);
        const up_tmp = c.q4_metal_alloc_shared(ctx, max_m * DIM * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(up_tmp);
        const sub_in = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(sub_in);

        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(normed).?)))[0 .. max_m * DIM], 0x8101, 0.5);
        const dp = @as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_down).?)));
        fillBoundedNonZeroBf16(dp[0 .. DOWN_N * DIM], 0x8102, 0.05);
        for (1..N_BLOCKS) |b| @memcpy(dp[b * DOWN_N * DIM .. (b + 1) * DOWN_N * DIM], dp[0 .. DOWN_N * DIM]);
        const up = @as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_up).?)));
        fillBoundedNonZeroBf16(up[0 .. DIM * LOW], 0x8103, 0.15);
        for (1..N_BLOCKS) |b| @memcpy(up[b * DIM * LOW .. (b + 1) * DIM * LOW], up[0 .. DIM * LOW]);

        const Ctx = struct {
            M: u32,
            k_dd: c_int,
            k_da: c_int,
            k_ud: c_int,
            k_un: c_int,
            k_cb: c_int,
            k_m16: c_int,
            k_bf16: c_int,
            w_down: *c.Q4MetalBuf,
            w_up: *c.Q4MetalBuf,
            normed: *c.Q4MetalBuf,
            down_raw: *c.Q4MetalBuf,
            wlow: *c.Q4MetalBuf,
            inj: *c.Q4MetalBuf,
            up_tmp: *c.Q4MetalBuf,
            sub_in: *c.Q4MetalBuf,
        };
        var hc_c = Ctx{
            .M = 1,
            .k_dd = k_hc_down_dec,
            .k_da = k_hc_down_act,
            .k_ud = k_hc_up_dec,
            .k_un = k_hc_up_nax,
            .k_cb = k_hc_comb,
            .k_m16 = k_qmm_m16,
            .k_bf16 = k_qmm_bf16,
            .w_down = w_down,
            .w_up = w_up,
            .normed = normed,
            .down_raw = down_raw,
            .wlow = wlow,
            .inj = inj,
            .up_tmp = up_tmp,
            .sub_in = sub_in,
        };
        const runPolicy = struct {
            fn go(s: *const Ctx, m: *c.Q4MetalCtx, new_policy: bool) f64 {
                const M = s.M;
                const use_down_dec = if (new_policy) (M <= engine_mod.Engine.hc_down_bf16_decode_max_m) else (M <= 16);
                const use_up_dec = if (new_policy) (M <= engine_mod.Engine.hc_up_bf16_decode_max_m) else (M <= 8);
                const use_up_fused_nax = if (new_policy) (M >= engine_mod.Engine.hc_up_fused_nax_min_m) else (M > 16);
                const p_down = c.Q4QmmParams{ .M = M, .N = DOWN_N, .K = DIM, .mode = 0, .group_size = 64 };
                const p_dact = c.Q4HcDownActParams{ .rows = M, .lowrank = LOW, .hc_count = HC, .use_combine = 1 };
                const p_up = c.Q4QmmParams{ .M = M, .N = DIM, .K = LOW, .mode = 0, .group_size = 64 };
                const p_up_fus = c.Q4QmmParams{ .M = M, .N = H, .K = LOW, .mode = 0, .group_size = 0, .flags = HC };
                const p_comb = c.Q4HcCombineParams{ .rows = M, .hidden_size = H, .hc_count = HC };
                c.q4_metal_begin(m, 0);
                for (0..N_BLOCKS) |b| {
                    const doff = b * down_b;
                    const uoff = b * up_b;
                    if (use_down_dec) {
                        c.q4_metal_set_buf(m, s.normed, 0, 0);
                        c.q4_metal_set_buf(m, s.w_down, doff, 1);
                        c.q4_metal_set_buf(m, s.w_down, doff, 2);
                        c.q4_metal_set_buf(m, s.w_down, doff, 3);
                        c.q4_metal_set_buf(m, s.wlow, 0, 4);
                        c.q4_metal_set_buf(m, s.inj, 0, 5);
                        c.q4_metal_set_bytes(m, &p_down, @sizeOf(c.Q4QmmParams), 6);
                        c.q4_metal_dispatch_threadgroups(m, s.k_dd, DOWN_N, (M + 7) / 8, 1, 128, 1, 1);
                    } else {
                        c.q4_metal_set_buf(m, s.normed, 0, 0);
                        c.q4_metal_set_buf(m, s.w_down, doff, 1);
                        c.q4_metal_set_buf(m, s.down_raw, 0, 2);
                        c.q4_metal_set_bytes(m, &p_down, @sizeOf(c.Q4QmmParams), 3);
                        c.q4_metal_dispatch_threadgroups(m, s.k_bf16, (DOWN_N + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);
                        c.q4_metal_set_buf(m, s.down_raw, 0, 0);
                        c.q4_metal_set_buf(m, s.wlow, 0, 1);
                        c.q4_metal_set_buf(m, s.inj, 0, 2);
                        c.q4_metal_set_bytes(m, &p_dact, @sizeOf(c.Q4HcDownActParams), 3);
                        c.q4_metal_dispatch_threadgroups(m, s.k_da, M, 1, 1, 256, 1, 1);
                    }
                    if (use_up_dec) {
                        c.q4_metal_set_buf(m, s.wlow, 0, 0);
                        c.q4_metal_set_buf(m, s.normed, 0, 1);
                        c.q4_metal_set_buf(m, s.w_up, uoff, 2);
                        c.q4_metal_set_buf(m, s.w_up, uoff, 3);
                        c.q4_metal_set_buf(m, s.w_up, uoff, 4);
                        c.q4_metal_set_buf(m, s.sub_in, 0, 5);
                        c.q4_metal_set_bytes(m, &p_up, @sizeOf(c.Q4QmmParams), 6);
                        c.q4_metal_dispatch_threadgroups(m, s.k_ud, H / 4, 1, 1, 128, 1, 1);
                    } else if (use_up_fused_nax) {
                        c.q4_metal_set_buf(m, s.wlow, 0, 0);
                        c.q4_metal_set_buf(m, s.normed, 0, 1);
                        c.q4_metal_set_buf(m, s.w_up, uoff, 2);
                        c.q4_metal_set_buf(m, s.sub_in, 0, 3);
                        c.q4_metal_set_bytes(m, &p_up_fus, @sizeOf(c.Q4QmmParams), 4);
                        c.q4_metal_dispatch_threadgroups(m, s.k_un, (H + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);
                    } else {
                        if (M <= 16) {
                            c.q4_metal_set_buf(m, s.wlow, 0, 0);
                            c.q4_metal_set_buf(m, s.w_up, uoff, 1);
                            c.q4_metal_set_buf(m, s.w_up, uoff, 2);
                            c.q4_metal_set_buf(m, s.w_up, uoff, 3);
                            c.q4_metal_set_buf(m, s.up_tmp, 0, 4);
                            c.q4_metal_set_bytes(m, &p_up, @sizeOf(c.Q4QmmParams), 5);
                            c.q4_metal_set_buf(m, s.wlow, 0, 6);
                            c.q4_metal_dispatch_threadgroups(m, s.k_m16, (DIM + 15) / 16, 1, 1, 128, 1, 1);
                        } else {
                            c.q4_metal_set_buf(m, s.wlow, 0, 0);
                            c.q4_metal_set_buf(m, s.w_up, uoff, 1);
                            c.q4_metal_set_buf(m, s.up_tmp, 0, 2);
                            c.q4_metal_set_bytes(m, &p_up, @sizeOf(c.Q4QmmParams), 3);
                            c.q4_metal_dispatch_threadgroups(m, s.k_bf16, (DIM + 63) / 64, (M + 63) / 64, 1, 128, 1, 1);
                        }
                        c.q4_metal_set_buf(m, s.normed, 0, 0);
                        c.q4_metal_set_buf(m, s.up_tmp, 0, 1);
                        c.q4_metal_set_buf(m, s.sub_in, 0, 2);
                        c.q4_metal_set_bytes(m, &p_comb, @sizeOf(c.Q4HcCombineParams), 3);
                        c.q4_metal_dispatch_threadgroups(m, s.k_cb, M, 1, 1, 256, 1, 1);
                    }
                }
                return c.q4_metal_commit_wait(m);
            }
            fn oldF(u: *anyopaque, m: *c.Q4MetalCtx) !f64 {
                return go(@ptrCast(@alignCast(u)), m, false);
            }
            fn newF(u: *anyopaque, m: *c.Q4MetalCtx) !f64 {
                return go(@ptrCast(@alignCast(u)), m, true);
            }
        };
        for ([_]u32{ 1, 4, 5, 8, 12, 16, 17, 24, 32 }) |M| {
            hc_c.M = M;
            printRow("HC_full(80,BF16) old vs new", M, try pairedAbbaQ4(ctx, pairs, flush_mib, &hc_c, runPolicy.oldF, runPolicy.newF));
        }
    }

    // 2. Full 40-layer MoE Router (old M<=16 vs new M<=31) across M = 1,4,5,8,12,16,17,24,31,32
    std.debug.print("\n=== [VERIFY 2] Full 40-layer MoE Router (Old M<=16 vs New M<=31) ===\n", .{});
    {
        const N_LAYERS: usize = 40;
        const H: usize = 2048;
        const E: usize = 256;
        const max_m: usize = 32;
        const w_lyr: usize = E * H * 2;
        const w_all = c.q4_metal_alloc_shared(ctx, N_LAYERS * w_lyr) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_all);
        const x_b = c.q4_metal_alloc_shared(ctx, max_m * H * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(x_b);
        const logits_b = c.q4_metal_alloc_shared(ctx, max_m * E * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(logits_b);
        const idx_b = c.q4_metal_alloc_shared(ctx, max_m * 8 * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(idx_b);
        const rw_b = c.q4_metal_alloc_shared(ctx, max_m * 8 * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(rw_b);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(x_b).?)))[0 .. max_m * H], 0x8201, 0.5);
        const wp = @as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(w_all).?)));
        fillBoundedNonZeroBf16(wp[0 .. E * H], 0x8202, 0.1);
        for (1..N_LAYERS) |l| @memcpy(wp[l * E * H .. (l + 1) * E * H], wp[0 .. E * H]);

        const RCtx = struct {
            M: u32,
            k_dec: c_int,
            k_nax: c_int,
            k_sel: c_int,
            w_all: *c.Q4MetalBuf,
            x_b: *c.Q4MetalBuf,
            logits_b: *c.Q4MetalBuf,
            idx_b: *c.Q4MetalBuf,
            rw_b: *c.Q4MetalBuf,
        };
        var rc = RCtx{ .M = 1, .k_dec = k_rl_dec, .k_nax = k_rl_nax, .k_sel = k_rs, .w_all = w_all, .x_b = x_b, .logits_b = logits_b, .idx_b = idx_b, .rw_b = rw_b };
        const runRoute = struct {
            fn go(s: *const RCtx, m: *c.Q4MetalCtx, thresh: u32) f64 {
                const pr = c.Q4MoeRouteParams{ .rows = s.M, .hidden_size = H, .n_experts = E, .top_k = 8 };
                c.q4_metal_begin(m, 0);
                for (0..N_LAYERS) |l| {
                    c.q4_metal_set_buf(m, s.x_b, 0, 0);
                    c.q4_metal_set_buf(m, s.w_all, l * w_lyr, 1);
                    c.q4_metal_set_buf(m, s.logits_b, 0, 2);
                    c.q4_metal_set_bytes(m, &pr, @sizeOf(c.Q4MoeRouteParams), 3);
                    if (s.M <= thresh) {
                        c.q4_metal_dispatch_threadgroups(m, s.k_dec, E / 4, 1, 1, 128, 1, 1);
                    } else {
                        c.q4_metal_dispatch_threadgroups(m, s.k_nax, E / 32, (s.M + 31) / 32, 1, 128, 1, 1);
                    }
                    c.q4_metal_set_buf(m, s.logits_b, 0, 0);
                    c.q4_metal_set_buf(m, s.idx_b, 0, 1);
                    c.q4_metal_set_buf(m, s.rw_b, 0, 2);
                    c.q4_metal_set_bytes(m, &pr, @sizeOf(c.Q4MoeRouteParams), 3);
                    c.q4_metal_dispatch_threadgroups(m, s.k_sel, s.M, 1, 1, 256, 1, 1);
                }
                return c.q4_metal_commit_wait(m);
            }
            fn oldF(u: *anyopaque, m: *c.Q4MetalCtx) !f64 {
                return go(@ptrCast(@alignCast(u)), m, 16);
            }
            fn newF(u: *anyopaque, m: *c.Q4MetalCtx) !f64 {
                return go(@ptrCast(@alignCast(u)), m, engine_mod.Engine.moe_route_decode_max_m);
            }
        };
        for ([_]u32{ 1, 4, 5, 8, 12, 16, 17, 24, 31, 32 }) |M| {
            rc.M = M;
            printRow("MoE_route(40) old vs new", M, try pairedAbbaQ4(ctx, pairs, flush_mib, &rc, runRoute.oldF, runRoute.newF));
        }
    }

    // 3. Full 40-layer Dense QMM Suite (30x GDN + 10x QSA, oQ4e Q4/Q8) Old vs New `qmmUseDecode` across M = 1,4,5,8,12,16
    std.debug.print("\n=== [VERIFY 3] Full 40-layer Dense QMM (30x GDN + 10x QSA, oQ4e Q4/Q8, Old vs New) ===\n", .{});
    {
        const max_m: usize = 16;
        // 30 GDN layers: qkv(8192x2048 Q4), z(4096x2048 Q4), out(2048x4096 Q4)
        // 10 QSA layers: q(8192x2048 Q4), k(512x2048 Q8), v(512x2048 Q8), idx(640x2048 Q8), o(2048x4096 Q4)
        const gdn_n: usize = 30;
        const qsa_n: usize = 10;
        const qkv_wb: usize = 8192 * (2048 / 2);
        const qkv_sb: usize = 8192 * (2048 / 64) * 2;
        const z_wb: usize = 4096 * (2048 / 2);
        const z_sb: usize = 4096 * (2048 / 64) * 2;
        const out_wb: usize = 2048 * (4096 / 2);
        const out_sb: usize = 2048 * (4096 / 64) * 2;
        const kv_wb: usize = 512 * 2048;
        const kv_sb: usize = 512 * (2048 / 64) * 2;
        const idx_wb: usize = 640 * 2048;
        const idx_sb: usize = 640 * (2048 / 64) * 2;

        const w_qkv = c.q4_metal_alloc_shared(ctx, (gdn_n + qsa_n) * qkv_wb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_qkv);
        const s_qkv = c.q4_metal_alloc_shared(ctx, (gdn_n + qsa_n) * qkv_sb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(s_qkv);
        const w_z = c.q4_metal_alloc_shared(ctx, gdn_n * z_wb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_z);
        const s_z = c.q4_metal_alloc_shared(ctx, gdn_n * z_sb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(s_z);
        const w_out = c.q4_metal_alloc_shared(ctx, (gdn_n + qsa_n) * out_wb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_out);
        const s_out = c.q4_metal_alloc_shared(ctx, (gdn_n + qsa_n) * out_sb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(s_out);
        const w_kv = c.q4_metal_alloc_shared(ctx, 2 * qsa_n * kv_wb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_kv);
        const s_kv = c.q4_metal_alloc_shared(ctx, 2 * qsa_n * kv_sb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(s_kv);
        const w_idx = c.q4_metal_alloc_shared(ctx, qsa_n * idx_wb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(w_idx);
        const s_idx = c.q4_metal_alloc_shared(ctx, qsa_n * idx_sb) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(s_idx);

        const x2_b = c.q4_metal_alloc_shared(ctx, max_m * 2048 * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(x2_b);
        const x4_b = c.q4_metal_alloc_shared(ctx, max_m * 4096 * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(x4_b);
        const xs_b = c.q4_metal_alloc_shared(ctx, max_m * (4096 / 64) * 4) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(xs_b);
        const y_b = c.q4_metal_alloc_shared(ctx, max_m * 8192 * 2) orelse return error.AllocFailed;
        defer c.q4_metal_buf_free(y_b);

        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(x2_b).?)))[0 .. max_m * 2048], 0x8301, 0.5);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(x4_b).?)))[0 .. max_m * 4096], 0x8302, 0.5);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w_qkv).?))[0 .. (gdn_n + qsa_n) * qkv_wb], 0x8303);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(s_qkv).?)))[0 .. (gdn_n + qsa_n) * (qkv_sb / 2)], 0x8304, 0.02);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w_z).?))[0 .. gdn_n * z_wb], 0x8305);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(s_z).?)))[0 .. gdn_n * (z_sb / 2)], 0x8306, 0.02);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w_out).?))[0 .. (gdn_n + qsa_n) * out_wb], 0x8307);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(s_out).?)))[0 .. (gdn_n + qsa_n) * (out_sb / 2)], 0x8308, 0.02);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w_kv).?))[0 .. 2 * qsa_n * kv_wb], 0x8309);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(s_kv).?)))[0 .. 2 * qsa_n * (kv_sb / 2)], 0x830A, 0.01);
        fillNonZeroPattern(@as([*]u8, @ptrCast(c.q4_metal_buf_ptr(w_idx).?))[0 .. qsa_n * idx_wb], 0x830B);
        fillBoundedNonZeroBf16(@as([*]u16, @ptrCast(@alignCast(c.q4_metal_buf_ptr(s_idx).?)))[0 .. qsa_n * (idx_sb / 2)], 0x830C, 0.01);

        const DenseCtx = struct {
            M: u32,
            k_dec: c_int,
            k_m16: c_int,
            k_xs: c_int,
            w_qkv: *c.Q4MetalBuf,
            s_qkv: *c.Q4MetalBuf,
            w_z: *c.Q4MetalBuf,
            s_z: *c.Q4MetalBuf,
            w_out: *c.Q4MetalBuf,
            s_out: *c.Q4MetalBuf,
            w_kv: *c.Q4MetalBuf,
            s_kv: *c.Q4MetalBuf,
            w_idx: *c.Q4MetalBuf,
            s_idx: *c.Q4MetalBuf,
            x2_b: *c.Q4MetalBuf,
            x4_b: *c.Q4MetalBuf,
            xs_b: *c.Q4MetalBuf,
            y_b: *c.Q4MetalBuf,
        };
        var dc = DenseCtx{
            .M = 1,
            .k_dec = k_qmm_dec,
            .k_m16 = k_qmm_m16,
            .k_xs = k_xs,
            .w_qkv = w_qkv,
            .s_qkv = s_qkv,
            .w_z = w_z,
            .s_z = s_z,
            .w_out = w_out,
            .s_out = s_out,
            .w_kv = w_kv,
            .s_kv = s_kv,
            .w_idx = w_idx,
            .s_idx = s_idx,
            .x2_b = x2_b,
            .x4_b = x4_b,
            .xs_b = xs_b,
            .y_b = y_b,
        };
        const runDense = struct {
            fn encOne(
                m: *c.Q4MetalCtx,
                s: *const DenseCtx,
                x_b: *c.Q4MetalBuf,
                w_b: *c.Q4MetalBuf,
                w_off: usize,
                sb_b: *c.Q4MetalBuf,
                sb_off: usize,
                lin: weights_mod.QuantLinearRef,
                xsum_ready: bool,
                new_policy: bool,
            ) void {
                const use_dec = if (new_policy)
                    engine_mod.Engine.qmmUseDecode(.flash, lin, s.M)
                else
                    (s.M <= 4) or (s.M <= 16 and (lin.out_dim < 1024 or lin.in_dim < 256));
                if (!use_dec and !xsum_ready and lin.mode != 0) {
                    const px = c.Q4XsumParams{ .rows = s.M, .K = lin.in_dim };
                    c.q4_metal_set_buf(m, x_b, 0, 0);
                    c.q4_metal_set_buf(m, s.xs_b, 0, 1);
                    c.q4_metal_set_bytes(m, &px, @sizeOf(c.Q4XsumParams), 2);
                    c.q4_metal_dispatch_threadgroups(m, s.k_xs, ((lin.in_dim >> 6) + 15) / 16, s.M, 1, 32, 1, 1);
                }
                const pq = c.Q4QmmParams{ .M = s.M, .N = lin.out_dim, .K = lin.in_dim, .mode = lin.mode, .group_size = 64 };
                c.q4_metal_set_buf(m, x_b, 0, 0);
                c.q4_metal_set_buf(m, w_b, w_off, 1);
                c.q4_metal_set_buf(m, sb_b, sb_off, 2);
                c.q4_metal_set_buf(m, sb_b, sb_off, 3);
                c.q4_metal_set_buf(m, s.y_b, 0, 4);
                c.q4_metal_set_bytes(m, &pq, @sizeOf(c.Q4QmmParams), 5);
                if (use_dec) {
                    c.q4_metal_dispatch_threadgroups(m, s.k_dec, (lin.out_dim + 3) / 4, 1, 1, 128, 1, 1);
                } else {
                    c.q4_metal_set_buf(m, s.xs_b, 0, 6);
                    c.q4_metal_dispatch_threadgroups(m, s.k_m16, (lin.out_dim + 15) / 16, 1, 1, 128, 1, 1);
                }
            }
            fn go(s: *const DenseCtx, m: *c.Q4MetalCtx, new_policy: bool) f64 {
                const l_qkv = weights_mod.QuantLinearRef{ .mode = 5, .out_dim = 8192, .in_dim = 2048 };
                const l_z = weights_mod.QuantLinearRef{ .mode = 5, .out_dim = 4096, .in_dim = 2048 };
                const l_out = weights_mod.QuantLinearRef{ .mode = 5, .out_dim = 2048, .in_dim = 4096 };
                const l_kv = weights_mod.QuantLinearRef{ .mode = 2, .out_dim = 512, .in_dim = 2048 };
                const l_idx = weights_mod.QuantLinearRef{ .mode = 2, .out_dim = 640, .in_dim = 2048 };
                const hoist_xs = (s.M > 4);
                const px2 = c.Q4XsumParams{ .rows = s.M, .K = 2048 };
                c.q4_metal_begin(m, 0);
                for (0..gdn_n) |l| {
                    if (hoist_xs) {
                        c.q4_metal_set_buf(m, s.x2_b, 0, 0);
                        c.q4_metal_set_buf(m, s.xs_b, 0, 1);
                        c.q4_metal_set_bytes(m, &px2, @sizeOf(c.Q4XsumParams), 2);
                        c.q4_metal_dispatch_threadgroups(m, s.k_xs, ((2048 >> 6) + 15) / 16, s.M, 1, 32, 1, 1);
                    }
                    encOne(m, s, s.x2_b, s.w_qkv, l * qkv_wb, s.s_qkv, l * qkv_sb, l_qkv, hoist_xs, new_policy);
                    encOne(m, s, s.x2_b, s.w_z, l * z_wb, s.s_z, l * z_sb, l_z, hoist_xs, new_policy);
                    encOne(m, s, s.x4_b, s.w_out, l * out_wb, s.s_out, l * out_sb, l_out, false, new_policy);
                }
                for (0..qsa_n) |q| {
                    if (hoist_xs) {
                        c.q4_metal_set_buf(m, s.x2_b, 0, 0);
                        c.q4_metal_set_buf(m, s.xs_b, 0, 1);
                        c.q4_metal_set_bytes(m, &px2, @sizeOf(c.Q4XsumParams), 2);
                        c.q4_metal_dispatch_threadgroups(m, s.k_xs, ((2048 >> 6) + 15) / 16, s.M, 1, 32, 1, 1);
                    }
                    encOne(m, s, s.x2_b, s.w_qkv, (gdn_n + q) * qkv_wb, s.s_qkv, (gdn_n + q) * qkv_sb, l_qkv, hoist_xs, new_policy);
                    encOne(m, s, s.x2_b, s.w_kv, (2 * q) * kv_wb, s.s_kv, (2 * q) * kv_sb, l_kv, hoist_xs, new_policy);
                    encOne(m, s, s.x2_b, s.w_kv, (2 * q + 1) * kv_wb, s.s_kv, (2 * q + 1) * kv_sb, l_kv, hoist_xs, new_policy);
                    encOne(m, s, s.x2_b, s.w_idx, q * idx_wb, s.s_idx, q * idx_sb, l_idx, hoist_xs, new_policy);
                    encOne(m, s, s.x4_b, s.w_out, (gdn_n + q) * out_wb, s.s_out, (gdn_n + q) * out_sb, l_out, false, new_policy);
                }
                return c.q4_metal_commit_wait(m);
            }
            fn oldF(u: *anyopaque, m: *c.Q4MetalCtx) !f64 {
                return go(@ptrCast(@alignCast(u)), m, false);
            }
            fn newF(u: *anyopaque, m: *c.Q4MetalCtx) !f64 {
                return go(@ptrCast(@alignCast(u)), m, true);
            }
        };
        for ([_]u32{ 1, 4, 5, 8, 12, 16 }) |M| {
            dc.M = M;
            printRow("DenseQMM_40L(oQ4e) old vs new", M, try pairedAbbaQ4(ctx, pairs, flush_mib, &dc, runDense.oldF, runDense.newF));
        }
    }
}
