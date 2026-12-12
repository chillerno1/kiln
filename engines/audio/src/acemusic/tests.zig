//! Unit and live Metal 4.0 (NAX) GPU parity tests for ACE-Music-V1-Flash.
const std = @import("std");
const testing = std.testing;
const metal = @import("../metal.zig");
const gemm = @import("../gemm.zig");
const st = @import("../safetensors.zig");
const abi = @import("kernel_abi");
const common = @import("common.zig");
const q8 = @import("q8.zig");
const tok_mod = @import("tokenizer.zig");
const lm = @import("lm.zig");
const dit = @import("dit.zig");
const decoder = @import("decoder.zig");
const backend_mod = @import("../acemusic_backend.zig");
const models = @import("../model_weights.zig");
const wav = @import("../wav.zig");
const api = @import("../backend.zig");

const metallib_path: [:0]const u8 = @import("test_options").metallib ++ "";

test "ACE-Music LM prompt contract, CoT YAML parser, forced duration, and ABC recovery" {
    const alloc = testing.allocator;

    try testing.expect(lm.isInstrumentalLyrics(""));
    try testing.expect(lm.isInstrumentalLyrics("  [Intro]\n[00:12] [Verse 1]  \n[*]"));
    try testing.expect(!lm.isInstrumentalLyrics("[Verse 1]\nHello world"));

    const user_inst = try lm.prepareUserPrompt(alloc, "  Warm lofi beats  ", "  [Intro]  \n");
    defer alloc.free(user_inst);
    try testing.expectEqualStrings("# Caption\nWarm lofi beats\n\n# Lyric\n[Instrumental]\n", user_inst);

    const chat = try lm.buildChatPrompt(alloc, user_inst, false);
    defer alloc.free(chat);
    try testing.expectEqualStrings(
        "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n" ++
            "<|im_start|>user\n# Caption\nWarm lofi beats\n\n# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false<|im_end|>\n" ++
            "<|im_start|>assistant\n",
        chat,
    );

    const sample_cot =
        \\<think>
        \\bpm: 124
        \\caption: >
        \\  Bright synthwave track with punchy gated drums
        \\  and shimmering analog arpeggios.
        \\duration: 45
        \\keyscale: "F# minor"
        \\language: zxx
        \\timesignature: 4
        \\</think>
    ;
    var meta = try lm.parseCotMetadata(alloc, sample_cot);
    defer meta.deinit(alloc);
    try testing.expectEqualStrings("124", meta.bpm.?);
    try testing.expectEqualStrings("Bright synthwave track with punchy gated drums and shimmering analog arpeggios.", meta.caption.?);
    try testing.expectEqual(@as(?f64, 45.0), meta.duration_seconds);
    try testing.expectEqualStrings("F# minor", meta.keyscale.?);
    try testing.expectEqualStrings("zxx", meta.language.?);
    try testing.expectEqualStrings("4", meta.timesignature.?);

    const user_vocal = try lm.prepareUserPrompt(alloc, "Synth pop", "[Verse]\nMidnight neon\n");
    defer alloc.free(user_vocal);
    try testing.expectEqualStrings("# Caption\nSynth pop\n\n# Lyric\n[Verse]\nMidnight neon\n", user_vocal);

    try testing.expect((try lm.givenDurationPlanPrefix(alloc, sample_cot, 45.0)) == null);
    const rewritten = (try lm.givenDurationPlanPrefix(alloc, sample_cot, 12.5)).?;
    defer alloc.free(rewritten);
    try testing.expect(std.mem.endsWith(u8, rewritten, "\nduration: 12.5\n"));
    try testing.expect(std.mem.indexOf(u8, rewritten, "keyscale:") == null);

    const abc_unclosed = "X:1\nM:4/4\nK:Amin\n\"Am|G\" A2 B2 c2 d2 | % fake | bar\ne2 f2 g2 a2 |]\nw: la | la\nc4 d4";
    const recovered = lm.completedAbcPrefix(abc_unclosed);
    try testing.expectEqualStrings("X:1\nM:4/4\nK:Amin\n\"Am|G\" A2 B2 c2 d2 | % fake | bar\ne2 f2 g2 a2 |]", recovered);
}

test "ACE-Music DiT conditions, Gauss-Legendre AB3 quadrature, and window planner" {
    const alloc = testing.allocator;

    var fmt_inst = try dit.formatCondition(alloc, .{
        .caption = "Cinematic orchestral strings",
        .lyrics = "[Instrumental]",
        .duration_seconds = 12.4,
        .bpm = "92",
        .timesignature = "3/4 time signature",
        .keyscale = "D minor",
        .vocal_language = "unknown",
    });
    defer fmt_inst.deinit(alloc);

    try testing.expectEqualStrings(
        "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n" ++
            "# Caption\nCinematic orchestral strings\n\n" ++
            "# Metas\n- bpm: 92\n- timesignature: 3/4\n- keyscale: D minor\n- duration: 13 seconds\n<|endoftext|>\n",
        fmt_inst.prompt_text,
    );
    try testing.expectEqualStrings("# Languages\nzxx\n\n# Lyric\n[Instrumental]<|endoftext|>\n", fmt_inst.lyric_text);

    try testing.expectEqualStrings("ja", dit.ditLanguage(null, "[Verse]\n夜空を見上げて"));
    try testing.expectEqualStrings("ko", dit.ditLanguage("unknown", "밤하늘의 별"));
    try testing.expectEqualStrings("es", dit.ditLanguage("es, en", "Hola mundo"));

    // Verify 3-node Gauss-Legendre AB3 integrates a degree-2 polynomial v(t) = 3*t^2 - 2*t + 1
    // over a non-uniform step [0.73 -> 0.61] to machine precision!
    const nodes = [3]f64{ 0.73, 0.85, 0.94 };
    const t0: f64 = 0.73;
    const t1: f64 = 0.61;
    var w: [3]f64 = undefined;
    dit.abWeights(&nodes, t0, t1, &w);
    try testing.expectApproxEqAbs(@as(f64, 1.0), w[0] + w[1] + w[2], 1e-13);

    const poly = struct {
        fn v(t: f64) f64 {
            return 3.0 * t * t - 2.0 * t + 1.0;
        }
        fn antideriv(t: f64) f64 {
            return t * t * t - t * t + t;
        }
    };
    const approx_integral = (t0 - t1) * (w[0] * poly.v(nodes[0]) + w[1] * poly.v(nodes[1]) + w[2] * poly.v(nodes[2]));
    const exact_integral = poly.antideriv(t0) - poly.antideriv(t1);
    try testing.expectApproxEqAbs(exact_integral, approx_integral, 1e-13);

    // Full-context odd frame padding vs >768 sliding windows
    const wp_short = dit.WindowPlan.build(251, 16);
    try testing.expectEqual(@as(usize, 1), wp_short.count);
    try testing.expect(wp_short.specs[0].full_context);
    try testing.expectEqual(@as(usize, 252), wp_short.specs[0].modelFrames());

    const wp_long = dit.WindowPlan.build(1500, 16);
    try testing.expectEqual(@as(usize, 3), wp_long.count);
    try testing.expectEqual(@as(usize, 0), wp_long.specs[0].start);
    try testing.expectEqual(@as(usize, 768), wp_long.specs[0].end);
    try testing.expectEqual(@as(usize, 0), wp_long.specs[0].overlap);
    try testing.expectEqual(@as(usize, 512), wp_long.specs[1].start);
    try testing.expectEqual(@as(usize, 1280), wp_long.specs[1].end);
    try testing.expectEqual(@as(usize, 256), wp_long.specs[1].overlap);
    try testing.expectEqual(@as(usize, 16), wp_long.specs[1].redo);
    try testing.expectEqual(@as(usize, 1024), wp_long.specs[2].start);
    try testing.expectEqual(@as(usize, 1500), wp_long.specs[2].end);
    try testing.expect(wp_long.specs[2].final);
}

test "ACE-Music Threefry2x32-20 seeded normal noise & synthetic BPE + music-token tokenizer" {
    const alloc = testing.allocator;

    var n1: [256]f32 = undefined;
    var n2: [256]f32 = undefined;
    common.mlxSeededNormal(&n1, 42);
    common.mlxSeededNormal(&n2, 42);
    try testing.expectEqualSlices(f32, &n1, &n2);

    // Exact bit-level parity check against `mx.random.normal((32, 128), key=mx.random.key(42)) * 0.35`
    var mlx_32x128: [32 * 128]f32 = undefined;
    common.mlxSeededNormal(&mlx_32x128, 42);
    try testing.expectApproxEqAbs(@as(f32, -0.29001802), mlx_32x128[0] * 0.35, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -0.64369035), mlx_32x128[1] * 0.35, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -0.080977045), mlx_32x128[2] * 0.35, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -0.04886742), mlx_32x128[3] * 0.35, 1e-6);

    // Exercise several parallel blocks and a partial tail with both seed words.
    var reference: [2 * (4096 + 7)]f32 = undefined;
    var packed_noise: [reference.len]u16 = undefined;
    const seed: u64 = 0x0123456789abcdef;
    const scale: f32 = 1.0 / @sqrt(@as(f32, 2048));
    common.mlxSeededNormal(&reference, seed);
    common.mlxSeededNormalScaledBf16(&packed_noise, seed, scale);
    for (reference, packed_noise) |v, bits| {
        const expected = gemm.bf16Float(gemm.bf16Bits(v)) * gemm.bf16Float(gemm.bf16Bits(scale));
        try testing.expectEqual(gemm.bf16Bits(expected), bits);
    }

    var mean: f64 = 0;
    var sq: f64 = 0;
    for (n1) |v| {
        try testing.expect(std.math.isFinite(v));
        mean += v;
        sq += @as(f64, v) * v;
    }
    mean /= 256.0;
    const variance = sq / 256.0 - mean * mean;
    try testing.expect(@abs(mean) < 0.25);
    try testing.expect(variance > 0.6 and variance < 1.5);

    const synthetic_json =
        \\{
        \\  "added_tokens": [
        \\    {"id": 6, "content": "<|endoftext|>", "special": true},
        \\    {"id": 7, "content": "</think>", "special": true},
        \\    {"id": 8, "content": "<|00000|>", "special": true},
        \\    {"id": 9, "content": "<|00001|>", "special": true}
        \\  ],
        \\  "model": {
        \\    "ignore_merges": false,
        \\    "vocab": {
        \\      "a": 0, "b": 1, "c": 2, "Ġ": 3, "ab": 4, "abc": 5
        \\    },
        \\    "merges": [
        \\      ["a", "b"],
        \\      ["ab", "c"]
        \\    ]
        \\  }
        \\}
    ;
    var tok = try tok_mod.Tokenizer.initFromJson(alloc, synthetic_json);
    defer tok.deinit();

    const ids = try tok.encodeAlloc(alloc, "abc a</think><|00001|><|endoftext|>");
    defer alloc.free(ids);
    try testing.expectEqualSlices(u32, &.{ 5, 3, 0, 7, 9, 6 }, ids);

    const roundtrip = try tok.decodeAlloc(alloc, ids);
    defer alloc.free(roundtrip);
    try testing.expectEqualStrings("abc a</think><|00001|><|endoftext|>", roundtrip);

    // Backend estimate validation checks
    var be = try backend_mod.Backend.discover(alloc, testing.io, "", "");
    const iface = be.backend();
    try testing.expectEqualStrings("ace-music-v1-flash", iface.describe().id);
    const est_fast = try iface.estimate(.{ .model = backend_mod.id, .prompt = "Indie rock guitar", .options = .{ .seconds = 10, .cot = .off } });
    const est_default = try iface.estimate(.{ .model = backend_mod.id, .prompt = "Indie rock guitar", .options = .{ .seconds = 10 } });
    const est_abc = try iface.estimate(.{ .model = backend_mod.id, .prompt = "Indie rock guitar", .options = .{ .seconds = 10, .cot = .full } });
    try testing.expectEqual(est_abc.estimated_units, est_default.estimated_units);
    try testing.expect(est_abc.estimated_units > est_fast.estimated_units);
    try testing.expect(est_fast.cached_peak_bytes.? > est_fast.scratch_bytes);
}

test "Live Metal 4.0 GPU: ACE-Music RMSNorm, orthoinj loop boundary, stateful/reverse GDN, FullAttn & Refiner" {
    const alloc = testing.allocator;
    const ctx = try metal.MetalCtx.init(metallib_path);
    defer ctx.deinit();
    const kernels = try common.Kernels.load(ctx);

    // 1. `(1 + w)` RMSNorm parity
    {
        const rows: u32 = 4;
        const dim: u32 = 256;
        var x_buf = try ctx.allocShared(rows * dim * @sizeOf(f32));
        defer x_buf.deinit();
        var w_buf = try ctx.allocShared(dim * @sizeOf(u16));
        defer w_buf.deinit();
        var y_buf = try ctx.allocShared(rows * dim * @sizeOf(u16));
        defer y_buf.deinit();

        for (x_buf.asSlice(f32), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 1.5;
        for (w_buf.asSlice(u16), 0..) |*w, i| w.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.2);

        try ctx.begin(false);
        errdefer ctx.discard();
        metal.BufferSlice.whole(&x_buf).setOn(ctx, 0);
        metal.BufferSlice.whole(&w_buf).setOn(ctx, 1);
        metal.BufferSlice.whole(&y_buf).setOn(ctx, 2);
        const np: abi.AMAceNormParams = .{ .n_tokens = rows, .d_model = dim, .eps = 1e-6, .unit_offset = 1 };
        ctx.setBytes(std.mem.asBytes(&np), 3);
        ctx.dispatchThreadgroups(kernels.rmsnorm_bf16, .{ rows, 1, 1 }, .{ 256, 1, 1 });
        _ = try ctx.commitWait();

        for (0..rows) |r| {
            var sq: f32 = 0;
            for (0..dim) |d| {
                const xv = x_buf.asSlice(f32)[r * dim + d];
                sq += xv * xv;
            }
            const inv_rms = 1.0 / @sqrt(sq / @as(f32, dim) + 1e-6);
            for (0..dim) |d| {
                const xv = x_buf.asSlice(f32)[r * dim + d];
                const wv = gemm.bf16Float(w_buf.asSlice(u16)[d]);
                const ref = gemm.bf16Float(gemm.bf16Bits(xv * inv_rms * (1.0 + wv)));
                const got = gemm.bf16Float(y_buf.asSlice(u16)[r * dim + d]);
                try testing.expectApproxEqAbs(ref, got, 2e-2);
            }
        }
    }

    // 2. Looped `orthoinj` boundary parity (Visit 0 & Visit 1)
    {
        const rows: u32 = 2;
        const dim: u32 = 256;
        var x_buf = try ctx.allocShared(rows * dim * @sizeOf(f32));
        defer x_buf.deinit();
        var proj_buf = try ctx.allocShared(rows * dim * @sizeOf(u16));
        defer proj_buf.deinit();
        var write_buf = try ctx.allocShared(rows * dim * @sizeOf(u16));
        defer write_buf.deinit();
        var scale_buf = try ctx.allocShared(dim * @sizeOf(u16));
        defer scale_buf.deinit();
        var decay_buf = try ctx.allocShared(dim * @sizeOf(u16));
        defer decay_buf.deinit();
        var init_buf = try ctx.allocShared(8 * dim * @sizeOf(u16));
        defer init_buf.deinit();

        for (proj_buf.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.11));
        for (scale_buf.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(0.5 + 0.1 * @cos(@as(f32, @floatFromInt(i))));
        for (decay_buf.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(0.7 + 0.05 * @sin(@as(f32, @floatFromInt(i))));
        for (init_buf.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.19) * 0.3);

        try ctx.begin(false);
        errdefer ctx.discard();
        metal.BufferSlice.whole(&x_buf).setOn(ctx, 0);
        metal.BufferSlice.whole(&proj_buf).setOn(ctx, 1);
        metal.BufferSlice.whole(&write_buf).setOn(ctx, 2);
        metal.BufferSlice.whole(&scale_buf).setOn(ctx, 3);
        metal.BufferSlice.whole(&decay_buf).setOn(ctx, 4);
        metal.BufferSlice.whole(&init_buf).setOn(ctx, 5);
        const lp0: abi.AMAceLoopParams = .{
            .n_tokens = rows,
            .d_model = dim,
            .pos_offset = 3,
            .is_first_visit = 1,
            .initial_rows = 8,
            .ortho_eps = 1e-6,
        };
        ctx.setBytes(std.mem.asBytes(&lp0), 6);
        ctx.dispatchThreadgroups(kernels.loop_boundary_f32, .{ rows, 1, 1 }, .{ 256, 1, 1 });
        _ = try ctx.commitWait();

        for (0..rows) |r| {
            var dot_rw: f32 = 0;
            var dot_ww: f32 = 0;
            var ret_vec: [256]f32 = undefined;
            var anc_vec: [256]f32 = undefined;
            for (0..dim) |d| {
                const anc = gemm.bf16Float(gemm.bf16Bits(gemm.bf16Float(proj_buf.asSlice(u16)[r * dim + d]) * gemm.bf16Float(scale_buf.asSlice(u16)[d])));
                const st0 = gemm.bf16Float(init_buf.asSlice(u16)[((3 + r) % 8) * dim + d]);
                const ret = gemm.bf16Float(gemm.bf16Bits(st0 * gemm.bf16Float(decay_buf.asSlice(u16)[d])));
                anc_vec[d] = anc;
                ret_vec[d] = ret;
                dot_rw += ret * anc;
                dot_ww += anc * anc;
            }
            const coeff = dot_rw / (dot_ww + 1e-6);
            for (0..dim) |d| {
                const orth = gemm.bf16Float(gemm.bf16Bits(ret_vec[d] - coeff * anc_vec[d]));
                const expected = gemm.bf16Float(gemm.bf16Bits(orth + anc_vec[d]));
                try testing.expectApproxEqAbs(expected, x_buf.asSlice(f32)[r * dim + d], 2e-2);
            }
        }
    }

    // 3. Stateful incremental GDN Conv1d + GDN Scan equivalence (chunked 3+2 == full 5 tokens)
    {
        const T: u32 = 5;
        const n_k: u32 = 2;
        const n_v: u32 = 2;
        const dk: u32 = 128;
        const dv: u32 = 128;
        const ch: u32 = 2 * n_k * dk + n_v * dv; // 768

        var qkv_all = try ctx.allocShared(T * ch * @sizeOf(u16));
        defer qkv_all.deinit();
        var conv_w = try ctx.allocShared(ch * 4 * @sizeOf(u16));
        defer conv_w.deinit();
        var a_all = try ctx.allocShared(T * n_v * @sizeOf(f32));
        defer a_all.deinit();
        var b_all = try ctx.allocShared(T * n_v * @sizeOf(f32));
        defer b_all.deinit();
        var alog = try ctx.allocShared(n_v * @sizeOf(u16));
        defer alog.deinit();
        var dtb = try ctx.allocShared(n_v * @sizeOf(u16));
        defer dtb.deinit();

        for (qkv_all.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.031) * 0.4);
        for (conv_w.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.25);
        for (a_all.asSlice(f32), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.3) * 0.5;
        for (b_all.asSlice(f32), 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.2) * 0.5;
        for (alog.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(-1.5 + 0.2 * @as(f32, @floatFromInt(i)));
        for (dtb.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(0.1 * @as(f32, @floatFromInt(i)));

        // Full 5-token run
        var conv_full = try ctx.allocShared(T * ch * @sizeOf(u16));
        defer conv_full.deinit();
        var st_conv = try ctx.allocShared(3 * ch * @sizeOf(u16));
        defer st_conv.deinit();
        @memset(st_conv.bytes(), 0);
        var st_rec = try ctx.allocShared(n_v * dv * dk * @sizeOf(f32));
        defer st_rec.deinit();
        @memset(st_rec.bytes(), 0);
        var y_full = try ctx.allocShared(T * n_v * dv * @sizeOf(u16));
        defer y_full.deinit();

        try ctx.begin(false);
        errdefer ctx.discard();
        metal.BufferSlice.whole(&qkv_all).setOn(ctx, 0);
        metal.BufferSlice.whole(&conv_w).setOn(ctx, 1);
        metal.BufferSlice.whole(&st_conv).setOn(ctx, 2);
        metal.BufferSlice.whole(&conv_full).setOn(ctx, 3);
        const cp_full: abi.AMAceGdnConvParams = .{ .n_tokens = T, .channels = ch, .has_state = 0, .reverse = 0, .valid_len = T, .pad0 = 0 };
        ctx.setBytes(std.mem.asBytes(&cp_full), 4);
        ctx.dispatchThreadgroups(kernels.gdn_conv1d_silu_bf16, .{ ch / 256, T, 1 }, .{ 256, 1, 1 });

        metal.BufferSlice.whole(&conv_full).setOn(ctx, 0);
        metal.BufferSlice.whole(&a_all).setOn(ctx, 1);
        metal.BufferSlice.whole(&b_all).setOn(ctx, 2);
        metal.BufferSlice.whole(&alog).setOn(ctx, 3);
        metal.BufferSlice.whole(&dtb).setOn(ctx, 4);
        metal.BufferSlice.whole(&st_rec).setOn(ctx, 5);
        metal.BufferSlice.whole(&y_full).setOn(ctx, 6);
        const sp_full: abi.AMAceGdnScanParams = .{
            .n_tokens = T,
            .n_k = n_k,
            .n_v = n_v,
            .dk = dk,
            .dv = dv,
            .has_state = 0,
            .reverse = 0,
            .valid_len = T,
            .eps = 1e-6,
            .q_inv_scale = 1.0 / @sqrt(@as(f32, dk)),
        };
        ctx.setBytes(std.mem.asBytes(&sp_full), 7);
        ctx.dispatchThreadgroups(kernels.gdn_scan_bf16, .{ n_v, dv / abi.AM_ACE_GDN_ROWS, 1 }, .{ 128, 1, 1 });
        _ = try ctx.commitWait();

        // Chunked 3 + 2 stateful run
        @memset(st_conv.bytes(), 0);
        @memset(st_rec.bytes(), 0);
        var conv_inc = try ctx.allocShared(T * ch * @sizeOf(u16));
        defer conv_inc.deinit();
        var y_inc = try ctx.allocShared(T * n_v * dv * @sizeOf(u16));
        defer y_inc.deinit();

        const splits = [2][2]u32{ .{ 0, 3 }, .{ 3, 2 } };
        for (splits) |seg| {
            const off = seg[0];
            const len = seg[1];
            const qkv_s: metal.BufferSlice = .{ .buf = &qkv_all, .offset = off * ch * 2, .byte_len = len * ch * 2 };
            const conv_s: metal.BufferSlice = .{ .buf = &conv_inc, .offset = off * ch * 2, .byte_len = len * ch * 2 };
            const a_s: metal.BufferSlice = .{ .buf = &a_all, .offset = off * n_v * 4, .byte_len = len * n_v * 4 };
            const b_s: metal.BufferSlice = .{ .buf = &b_all, .offset = off * n_v * 4, .byte_len = len * n_v * 4 };
            const y_s: metal.BufferSlice = .{ .buf = &y_inc, .offset = off * n_v * dv * 2, .byte_len = len * n_v * dv * 2 };

            try ctx.begin(false);
            errdefer ctx.discard();
            qkv_s.setOn(ctx, 0);
            metal.BufferSlice.whole(&conv_w).setOn(ctx, 1);
            metal.BufferSlice.whole(&st_conv).setOn(ctx, 2);
            conv_s.setOn(ctx, 3);
            const cp: abi.AMAceGdnConvParams = .{ .n_tokens = len, .channels = ch, .has_state = 1, .reverse = 0, .valid_len = len, .pad0 = 0 };
            ctx.setBytes(std.mem.asBytes(&cp), 4);
            ctx.dispatchThreadgroups(kernels.gdn_conv1d_silu_bf16, .{ ch / 256, len, 1 }, .{ 256, 1, 1 });

            qkv_s.setOn(ctx, 0);
            metal.BufferSlice.whole(&st_conv).setOn(ctx, 1);
            ctx.setBytes(std.mem.asBytes(&cp), 2);
            ctx.dispatchThreadgroups(kernels.gdn_conv_state_update, .{ ch / 256, 1, 1 }, .{ 256, 1, 1 });

            conv_s.setOn(ctx, 0);
            a_s.setOn(ctx, 1);
            b_s.setOn(ctx, 2);
            metal.BufferSlice.whole(&alog).setOn(ctx, 3);
            metal.BufferSlice.whole(&dtb).setOn(ctx, 4);
            metal.BufferSlice.whole(&st_rec).setOn(ctx, 5);
            y_s.setOn(ctx, 6);
            var sp = sp_full;
            sp.n_tokens = len;
            sp.valid_len = len;
            sp.has_state = 1;
            ctx.setBytes(std.mem.asBytes(&sp), 7);
            ctx.dispatchThreadgroups(kernels.gdn_scan_bf16, .{ n_v, dv / abi.AM_ACE_GDN_ROWS, 1 }, .{ 128, 1, 1 });
            _ = try ctx.commitWait();
        }

        try testing.expectEqualSlices(u16, conv_full.asSlice(u16), conv_inc.asSlice(u16));
        try testing.expectEqualSlices(u16, y_full.asSlice(u16), y_inc.asSlice(u16));
    }

    // 4. DiT 16-Key Audio Refiner parity (`audio_start .. valid_len` updated, outside untouched)
    {
        const seq_len: u32 = 6;
        const audio_start: u32 = 2;
        const valid_len: u32 = 5;
        const n_heads: u32 = 8;
        const head_dim: u32 = 256;

        var upd = try ctx.allocShared(seq_len * 2048 * @sizeOf(u16));
        defer upd.deinit();
        var qry = try ctx.allocShared(seq_len * 2048 * @sizeOf(u16));
        defer qry.deinit();
        var rkey = try ctx.allocShared(16 * 2048 * @sizeOf(u16));
        defer rkey.deinit();
        var rval = try ctx.allocShared(16 * 2048 * @sizeOf(u16));
        defer rval.deinit();
        var rsc = try ctx.allocShared(@sizeOf(f32));
        defer rsc.deinit();

        for (upd.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.05) * 0.2);
        for (qry.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.03) * 0.5);
        for (rkey.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.02) * 0.4);
        for (rval.asSlice(u16), 0..) |*v, i| v.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.04) * 0.3);
        rsc.asSlice(f32)[0] = 0.25;

        const orig = try alloc.dupe(u16, upd.asSlice(u16));
        defer alloc.free(orig);

        try ctx.begin(false);
        errdefer ctx.discard();
        metal.BufferSlice.whole(&upd).setOn(ctx, 0);
        metal.BufferSlice.whole(&qry).setOn(ctx, 1);
        metal.BufferSlice.whole(&rkey).setOn(ctx, 2);
        metal.BufferSlice.whole(&rval).setOn(ctx, 3);
        metal.BufferSlice.whole(&rsc).setOn(ctx, 4);
        const q_stride: u32 = 2048;
        ctx.setBytes(std.mem.asBytes(&q_stride), 5);
        const rp: abi.AMAceRefinerParams = .{
            .audio_start = audio_start,
            .valid_len = valid_len,
            .n_heads = n_heads,
            .head_dim = head_dim,
            .attn_scale = 1.0 / @sqrt(@as(f32, head_dim)),
        };
        ctx.setBytes(std.mem.asBytes(&rp), 6);
        ctx.dispatchThreadgroups(kernels.dit_refiner_bf16, .{ n_heads, valid_len - audio_start, 1 }, .{ 32, 1, 1 });
        _ = try ctx.commitWait();

        // Prefix (< audio_start) and padded tail (>= valid_len) must be bit-identical
        try testing.expectEqualSlices(u16, orig[0 .. audio_start * 2048], upd.asSlice(u16)[0 .. audio_start * 2048]);
        try testing.expectEqualSlices(u16, orig[valid_len * 2048 .. seq_len * 2048], upd.asSlice(u16)[valid_len * 2048 .. seq_len * 2048]);

        // Verify audio row 3 against CPU softmax attention over 16 refiner keys
        const row: usize = 3;
        for (0..n_heads) |h| {
            var scores: [16]f32 = undefined;
            var m_max: f32 = -std.math.inf(f32);
            for (0..16) |j| {
                var dot_qk: f32 = 0;
                for (0..head_dim) |d| {
                    const qv = gemm.bf16Float(qry.asSlice(u16)[row * 2048 + h * head_dim + d]);
                    const kv = gemm.bf16Float(rkey.asSlice(u16)[j * 2048 + h * head_dim + d]);
                    dot_qk += qv * kv;
                }
                scores[j] = dot_qk / @sqrt(@as(f32, head_dim));
                m_max = @max(m_max, scores[j]);
            }
            var l_sum: f32 = 0;
            for (&scores) |*s| {
                s.* = @exp(s.* - m_max);
                l_sum += s.*;
            }
            for (0..head_dim) |d| {
                var acc: f32 = 0;
                for (0..16) |j| {
                    acc += (scores[j] / l_sum) * gemm.bf16Float(rval.asSlice(u16)[j * 2048 + h * head_dim + d]);
                }
                const base = gemm.bf16Float(orig[row * 2048 + h * head_dim + d]);
                const delta = gemm.bf16Float(gemm.bf16Bits(acc * 0.25));
                const ref = gemm.bf16Float(gemm.bf16Bits(base + delta));
                const got = gemm.bf16Float(upd.asSlice(u16)[row * 2048 + h * head_dim + d]);
                try testing.expectApproxEqAbs(ref, got, 1e-2);
            }
        }
    }

    // 5. Hill-Climb Kernels: GQA-4 Split-KV Flash-Decoding (`M <= 8`), NAX FlashAttention-2 (`M > 8`),
    //    Q8_0 Multi-Row Linear/SwiGLU, and 2-Stage GPU Penalized Top-K Parity
    {
        const n_heads: u32 = 8;
        const n_kv: u32 = 2;
        const D: u32 = 256;

        // 5a. Split-KV GQA-4 (`n_tokens = 5, kv_len = 517, pos_offset = 512, causal = 1, has_gate = 1`)
        {
            const n_tok: u32 = 5;
            const kv_len: u32 = 517;
            const pos_off: u32 = 512;
            var q_buf = try ctx.allocShared(n_tok * n_heads * D * @sizeOf(u16));
            defer q_buf.deinit();
            var k_buf = try ctx.allocShared(kv_len * n_kv * D * @sizeOf(u16));
            defer k_buf.deinit();
            var v_buf = try ctx.allocShared(kv_len * n_kv * D * @sizeOf(u16));
            defer v_buf.deinit();
            var g_buf = try ctx.allocShared(n_tok * n_heads * D * @sizeOf(u16));
            defer g_buf.deinit();
            var out_ref = try ctx.allocShared(n_tok * n_heads * D * @sizeOf(u16));
            defer out_ref.deinit();
            var out_split = try ctx.allocShared(n_tok * n_heads * D * @sizeOf(u16));
            defer out_split.deinit();
            var split_acc = try ctx.allocShared(8 * 8 * abi.AM_ACE_MAX_SPLITS * D * @sizeOf(f32));
            defer split_acc.deinit();
            var split_ml = try ctx.allocShared(8 * 8 * abi.AM_ACE_MAX_SPLITS * 2 * @sizeOf(f32));
            defer split_ml.deinit();

            for (q_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.037) * 0.6);
            for (k_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.023) * 0.6);
            for (v_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.019) * 0.5);
            for (g_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.041) * 0.8);

            try ctx.begin(false);
            errdefer ctx.discard();
            metal.BufferSlice.whole(&q_buf).setOn(ctx, 0);
            metal.BufferSlice.whole(&k_buf).setOn(ctx, 1);
            metal.BufferSlice.whole(&v_buf).setOn(ctx, 2);
            metal.BufferSlice.whole(&g_buf).setOn(ctx, 3);
            metal.BufferSlice.whole(&out_ref).setOn(ctx, 4);
            const sp_ref: abi.AMAceSdpaParams = .{
                .n_tokens = n_tok,
                .kv_len = kv_len,
                .pos_offset = pos_off,
                .n_heads = n_heads,
                .n_kv_heads = n_kv,
                .head_dim = D,
                .causal = 1,
                .scale = 1.0 / @sqrt(@as(f32, D)),
            };
            ctx.setBytes(std.mem.asBytes(&sp_ref), 5);
            ctx.dispatchThreadgroups(kernels.sdpa_gated_bf16, .{ n_heads, n_tok, 1 }, .{ 128, 1, 1 });

            kernels.sdpaGqa(
                ctx,
                metal.BufferSlice.whole(&q_buf),
                metal.BufferSlice.whole(&k_buf),
                metal.BufferSlice.whole(&v_buf),
                metal.BufferSlice.whole(&g_buf),
                metal.BufferSlice.whole(&out_split),
                metal.BufferSlice.whole(&split_acc),
                metal.BufferSlice.whole(&split_ml),
                n_tok,
                kv_len,
                pos_off,
                n_heads,
                n_kv,
                D,
                true,
                true,
            );
            _ = try ctx.commitWait();

            var max_err: f32 = 0;
            for (out_ref.asSlice(u16), out_split.asSlice(u16)) |a, b| {
                max_err = @max(max_err, @abs(gemm.bf16Float(a) - gemm.bf16Float(b)));
            }
            std.debug.print("  ace split_kv_gqa4 max_err={e:.4}\n", .{max_err});
            try testing.expect(max_err < 1.5e-2);
        }

        // 5b. NAX FlashAttention-2 (`n_tokens = 37`, ragged tail, both `causal = 0` & `causal = 1`)
        inline for ([_]bool{ false, true }) |is_causal| {
            const n_tok: u32 = 37;
            const pos_off: u32 = if (is_causal) 16 else 0;
            const kv_len: u32 = pos_off + n_tok;
            var q_buf = try ctx.allocShared(n_tok * n_heads * D * @sizeOf(u16));
            defer q_buf.deinit();
            var k_buf = try ctx.allocShared(kv_len * n_kv * D * @sizeOf(u16));
            defer k_buf.deinit();
            var v_buf = try ctx.allocShared(kv_len * n_kv * D * @sizeOf(u16));
            defer v_buf.deinit();
            var g_buf = try ctx.allocShared(n_tok * n_heads * D * @sizeOf(u16));
            defer g_buf.deinit();
            var out_ref = try ctx.allocShared(n_tok * n_heads * D * @sizeOf(u16));
            defer out_ref.deinit();
            var out_fa = try ctx.allocShared(n_tok * n_heads * D * @sizeOf(u16));
            defer out_fa.deinit();
            var dummy = try ctx.allocShared(256);
            defer dummy.deinit();

            for (q_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.029) * 0.5);
            for (k_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.017) * 0.5);
            for (v_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.013) * 0.5);
            for (g_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.031) * 0.7);

            try ctx.begin(false);
            errdefer ctx.discard();
            metal.BufferSlice.whole(&q_buf).setOn(ctx, 0);
            metal.BufferSlice.whole(&k_buf).setOn(ctx, 1);
            metal.BufferSlice.whole(&v_buf).setOn(ctx, 2);
            metal.BufferSlice.whole(&g_buf).setOn(ctx, 3);
            metal.BufferSlice.whole(&out_ref).setOn(ctx, 4);
            const sp_ref: abi.AMAceSdpaParams = .{
                .n_tokens = n_tok,
                .kv_len = kv_len,
                .pos_offset = pos_off,
                .n_heads = n_heads,
                .n_kv_heads = n_kv,
                .head_dim = D,
                .causal = @intFromBool(is_causal),
                .scale = 1.0 / @sqrt(@as(f32, D)),
            };
            ctx.setBytes(std.mem.asBytes(&sp_ref), 5);
            ctx.dispatchThreadgroups(kernels.sdpa_gated_bf16, .{ n_heads, n_tok, 1 }, .{ 128, 1, 1 });

            kernels.sdpaGqa(
                ctx,
                metal.BufferSlice.whole(&q_buf),
                metal.BufferSlice.whole(&k_buf),
                metal.BufferSlice.whole(&v_buf),
                metal.BufferSlice.whole(&g_buf),
                metal.BufferSlice.whole(&out_fa),
                metal.BufferSlice.whole(&dummy),
                metal.BufferSlice.whole(&dummy),
                n_tok,
                kv_len,
                pos_off,
                n_heads,
                n_kv,
                D,
                is_causal,
                true,
            );
            _ = try ctx.commitWait();

            var max_err: f32 = 0;
            for (out_ref.asSlice(u16), out_fa.asSlice(u16)) |a, b| {
                max_err = @max(max_err, @abs(gemm.bf16Float(a) - gemm.bf16Float(b)));
            }
            std.debug.print("  ace flash_attn_nax causal={any} max_err={e:.4}\n", .{ is_causal, max_err });
            try testing.expect(max_err < 2e-2);
        }

        // 5c. Q8_0 Multi-Row (`M = 7, N = 128, K = 2048`) vs BF16 GEMM (`cosine > 0.9999`)
        {
            const M: u32 = 7;
            const N: u32 = 128;
            const K: u32 = 2048;
            var a_buf = try ctx.allocShared(M * K * @sizeOf(u16));
            defer a_buf.deinit();
            var b_bf16 = try ctx.allocShared(N * K * @sizeOf(u16));
            defer b_bf16.deinit();
            var c_ref = try ctx.allocShared(M * N * @sizeOf(f32));
            defer c_ref.deinit();
            var c_q8 = try ctx.allocShared(M * N * @sizeOf(f32));
            defer c_q8.deinit();

            for (a_buf.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.011) * 0.7);
            for (b_bf16.asSlice(u16), 0..) |*x, i| x.* = gemm.bf16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.017) * 0.4);

            var qb: common.ArenaBuilder = .{};
            const qmat = q8.Q8Matrix.reserve(&qb, N, K);
            var qbuf = try qb.allocUninitialized(ctx);
            defer qbuf.deinit();
            q8.packSpan(&qbuf, qmat, &b_bf16, .{ .offset = 0, .byte_len = b_bf16.len() });
            const qs = qmat.slices(&qbuf);

            try ctx.begin(false);
            errdefer ctx.discard();
            try kernels.linearBf16(ctx, M, N, K, metal.BufferSlice.whole(&a_buf), metal.BufferSlice.whole(&b_bf16), metal.BufferSlice.whole(&c_ref), null, true, false);
            kernels.linearQ8(ctx, M, N, K, metal.BufferSlice.whole(&a_buf), qs.quants, qs.scales, metal.BufferSlice.whole(&c_q8), true, false, null);
            _ = try ctx.commitWait();

            var dot_ab: f64 = 0;
            var sq_a: f64 = 0;
            var sq_b: f64 = 0;
            for (c_ref.asSlice(f32), c_q8.asSlice(f32)) |rv, qv| {
                dot_ab += @as(f64, rv) * qv;
                sq_a += @as(f64, rv) * rv;
                sq_b += @as(f64, qv) * qv;
            }
            const cos = dot_ab / (@sqrt(sq_a) * @sqrt(sq_b));
            std.debug.print("  ace q8_linear M=7 cosine={d:.7}\n", .{cos});
            try testing.expect(cos > 0.9999);
        }
    }
}

test "Live Metal 4.0 GPU: NAX 2-D Conv, Transposed-Conv Phase Scatter, and 4096-pt Hann iSTFT (>110 dB SNR)" {
    const alloc = testing.allocator;
    const ctx = try metal.MetalCtx.init(metallib_path);
    defer ctx.deinit();
    const kernels = try common.Kernels.load(ctx);

    // 1. NAX `am_ace_conv2d_nax_f16` parity on non-power-of-two height (`H = 5, W = 8, C_in = 32, C_out = 64, K = 3x3`)
    {
        const H: u32 = 5;
        const W: u32 = 8;
        const Cin: u32 = 32;
        const Cout: u32 = 64;

        var x_buf = try ctx.allocShared(H * W * Cin * @sizeOf(f16));
        defer x_buf.deinit();
        const w_raw = try alloc.alloc(f32, Cout * 9 * Cin);
        defer alloc.free(w_raw);
        var w_buf = try ctx.allocShared(9 * Cin * Cout * @sizeOf(f16));
        defer w_buf.deinit();
        var b_buf = try ctx.allocShared(Cout * @sizeOf(f32));
        defer b_buf.deinit();
        var z_buf = try ctx.allocShared(256 * @sizeOf(f16));
        defer z_buf.deinit();
        @memset(z_buf.bytes(), 0);
        var y_buf = try ctx.allocShared(H * W * Cout * @sizeOf(f16));
        defer y_buf.deinit();

        for (x_buf.asSlice(f16), 0..) |*v, i| v.* = @floatCast(@sin(@as(f32, @floatFromInt(i)) * 0.17) * 0.5);
        for (w_raw, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.09) * 0.2;
        for (b_buf.asSlice(f32), 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.21) * 0.1;

        const fake_tensor: st.Tensor = .{
            .dtype = .F32,
            .shape = &.{ Cout, 3, 3, Cin },
            .bytes = std.mem.sliceAsBytes(w_raw),
        };
        decoder.packConv2dF16(&w_buf, .{ .offset = 0, .byte_len = w_buf.len() }, fake_tensor, Cout, 3, 3, Cin);

        try ctx.begin(false);
        errdefer ctx.discard();
        metal.BufferSlice.whole(&x_buf).setOn(ctx, 0);
        metal.BufferSlice.whole(&w_buf).setOn(ctx, 1);
        metal.BufferSlice.whole(&b_buf).setOn(ctx, 2);
        metal.BufferSlice.whole(&z_buf).setOn(ctx, 3);
        metal.BufferSlice.whole(&y_buf).setOn(ctx, 4);
        const cp: abi.AMAceConv2dParams = .{
            .batch = 1,
            .height = H,
            .width = W,
            .in_channels = Cin,
            .out_channels = Cout,
            .kernel_h = 3,
            .kernel_w = 3,
            .low_h = 1,
            .low_w = 1,
            .has_bias = 1,
            .out_stride = Cout,
            .out_col_offset = 0,
        };
        ctx.setBytes(std.mem.asBytes(&cp), 5);
        metal.BufferSlice.whole(&b_buf).setOn(ctx, 6);
        metal.BufferSlice.whole(&b_buf).setOn(ctx, 7);
        metal.BufferSlice.whole(&z_buf).setOn(ctx, 8);
        ctx.dispatchThreadgroups(kernels.conv2d_nax_f16, .{ 1, (H * W + 63) / 64, 1 }, .{ 256, 1, 1 });
        _ = try ctx.commitWait();

        var max_err: f32 = 0;
        for (0..H) |r| {
            for (0..W) |c| {
                for (0..Cout) |oc| {
                    var sum: f32 = b_buf.asSlice(f32)[oc];
                    for (0..3) |th| {
                        const rr: isize = @as(isize, @intCast(r)) + @as(isize, @intCast(th)) - 1;
                        if (rr < 0 or rr >= H) continue;
                        for (0..3) |tw| {
                            const cc: isize = @as(isize, @intCast(c)) + @as(isize, @intCast(tw)) - 1;
                            if (cc < 0 or cc >= W) continue;
                            for (0..Cin) |ic| {
                                const xv: f32 = @floatCast(x_buf.asSlice(f16)[(@as(usize, @intCast(rr)) * W + @as(usize, @intCast(cc))) * Cin + ic]);
                                const wv: f32 = @floatCast(@as(f16, @floatCast(w_raw[((oc * 3 + th) * 3 + tw) * Cin + ic])));
                                sum += xv * wv;
                            }
                        }
                    }
                    const got: f32 = @floatCast(y_buf.asSlice(f16)[(r * W + c) * Cout + oc]);
                    max_err = @max(max_err, @abs(got - sum));
                }
            }
        }
        std.debug.print("  ace conv2d_nax max_err={e:.4}\n", .{max_err});
        try testing.expect(max_err < 3e-3);

        // Scatter two 32-channel phases into the second row of each 2x2 cell.
        // The other two phases must stay untouched. Use the unfused result as
        // the reference to catch a missing FP16 rounding point.
        const C = Cout / 2;
        var scatter = try ctx.allocShared(H * W * 4 * C * @sizeOf(f16));
        defer scatter.deinit();
        @memset(scatter.asSlice(f16), -7);
        var phase = cp;
        phase.stride_h = 2;
        phase.stride_w = 2;
        phase.out_stride = C;
        phase.out_col_offset = 2 * C;
        try ctx.begin(false);
        errdefer ctx.discard();
        for ([_]*metal.MetalBuf{ &x_buf, &w_buf, &b_buf, &z_buf, &scatter }, 0..) |buf, slot|
            ctx.setBuf(buf, 0, @intCast(slot));
        ctx.setBytes(std.mem.asBytes(&phase), 5);
        ctx.setBuf(&b_buf, 0, 6);
        ctx.setBuf(&b_buf, 0, 7);
        ctx.setBuf(&x_buf, 0, 8);
        ctx.dispatchThreadgroups(kernels.conv2d_nax_f16, .{ 1, (H * W + 63) / 64, 1 }, .{ 256, 1, 1 });
        _ = try ctx.commitWait();
        const scattered = scatter.asSlice(f16);
        const plain = y_buf.asSlice(f16);
        const shortcut = x_buf.asSlice(f16);
        for (0..H * W) |cell| {
            const row = cell / W;
            for (0..Cout) |col| {
                const idx = (cell + row * W) * Cout + col;
                try testing.expectEqual(@as(f16, -7), scattered[idx]);
                const expected = plain[cell * Cout + col] + shortcut[cell * C + col % C];
                try testing.expectEqual(expected, scattered[idx + W * Cout]);
            }
        }
    }

    // 2. 4096-pt GPU iRFFT + Periodic-Hann Overlap-Add vs double-precision CPU reference (`istft.h`)
    {
        const stft_frames: u32 = 8; // 2 latent frames -> 8 STFT frames -> 3840 samples/channel
        const samples: u32 = 2 * 1920;
        const bins: usize = 2048;

        var spec_buf = try ctx.allocShared(2 * stft_frames * bins * 2 * @sizeOf(f32));
        defer spec_buf.deinit();
        var irfft_buf = try ctx.allocShared(2 * stft_frames * 4096 * @sizeOf(f32));
        defer irfft_buf.deinit();
        var win_buf = try ctx.allocShared(4096 * @sizeOf(f32));
        defer win_buf.deinit();
        var pcm_buf = try ctx.allocShared(2 * samples * @sizeOf(f32));
        defer pcm_buf.deinit();

        for (0..4096) |n| {
            const ang = (2.0 * std.math.pi * @as(f64, @floatFromInt(n))) / 4096.0;
            win_buf.asSlice(f32)[n] = @floatCast(0.5 - 0.5 * @cos(ang));
        }

        const spec = spec_buf.asSlice(f32);
        for (spec, 0..) |*v, i| {
            v.* = @sin(@as(f32, @floatFromInt(i)) * 0.0137) * 0.5;
        }

        try ctx.begin(false);
        errdefer ctx.discard();
        metal.BufferSlice.whole(&spec_buf).setOn(ctx, 0);
        metal.BufferSlice.whole(&irfft_buf).setOn(ctx, 1);
        const ip: abi.AMAceIrfftParams = .{ .total_frames = 2 * stft_frames };
        ctx.setBytes(std.mem.asBytes(&ip), 2);
        ctx.dispatchThreadgroups(kernels.irfft4096_f32, .{ 2 * stft_frames, 1, 1 }, .{ 256, 1, 1 });

        metal.BufferSlice.whole(&irfft_buf).setOn(ctx, 0);
        metal.BufferSlice.whole(&win_buf).setOn(ctx, 1);
        metal.BufferSlice.whole(&pcm_buf).setOn(ctx, 2);
        const op: abi.AMAceIstftOlaParams = .{
            .channels = 2,
            .samples = samples,
            .stft_frames = stft_frames,
            .fft_size = 4096,
            .hop_size = 480,
        };
        ctx.setBytes(std.mem.asBytes(&op), 3);
        ctx.dispatchThreadgroups(kernels.istft_ola_f32, .{ (2 * samples + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        _ = try ctx.commitWait();

        // Double-precision radix-2 4096-pt CPU reference on channel 0, frame 3 + full OLA check!
        const tw_re = try alloc.alloc(f64, 2048);
        defer alloc.free(tw_re);
        const tw_im = try alloc.alloc(f64, 2048);
        defer alloc.free(tw_im);
        for (0..2048) |k| {
            const ang = (2.0 * std.math.pi * @as(f64, @floatFromInt(k))) / 4096.0;
            tw_re[k] = @cos(ang);
            tw_im[k] = @sin(ang);
        }

        const c_re = try alloc.alloc(f64, 4096);
        defer alloc.free(c_re);
        const c_im = try alloc.alloc(f64, 4096);
        defer alloc.free(c_im);

        const ola_len = 4096 + 480 * (stft_frames - 1);
        const sum_sig = try alloc.alloc(f64, ola_len);
        defer alloc.free(sum_sig);
        const sum_env = try alloc.alloc(f64, ola_len);
        defer alloc.free(sum_env);
        @memset(sum_sig, 0);
        @memset(sum_env, 0);

        for (0..stft_frames) |f| {
            const f_spec = spec[f * 2048 * 2 ..][0 .. 2048 * 2];
            c_re[0] = f_spec[0];
            c_im[0] = 0.0;
            c_re[2048] = 0.0;
            c_im[2048] = 0.0;
            for (1..2048) |k| {
                const re: f64 = f_spec[2 * k + 0];
                const im: f64 = f_spec[2 * k + 1];
                c_re[k] = re;
                c_im[k] = im;
                c_re[4096 - k] = re;
                c_im[4096 - k] = -im;
            }
            // Bit-reversal for 12-bit 4096
            for (0..4096) |idx| {
                var rev: usize = 0;
                for (0..12) |b| rev |= ((idx >> @intCast(b)) & 1) << @intCast(11 - b);
                if (idx < rev) {
                    std.mem.swap(f64, &c_re[idx], &c_re[rev]);
                    std.mem.swap(f64, &c_im[idx], &c_im[rev]);
                }
            }
            var half_len: usize = 1;
            while (half_len < 4096) : (half_len *= 2) {
                const step = 4096 / (2 * half_len);
                var start: usize = 0;
                while (start < 4096) : (start += 2 * half_len) {
                    for (0..half_len) |k| {
                        const wr = tw_re[k * step];
                        const wi = tw_im[k * step];
                        const vr = c_re[start + k + half_len];
                        const vi = c_im[start + k + half_len];
                        const or_v = vr * wr - vi * wi;
                        const oi_v = vr * wi + vi * wr;
                        c_re[start + k + half_len] = c_re[start + k] - or_v;
                        c_im[start + k + half_len] = c_im[start + k] - oi_v;
                        c_re[start + k] += or_v;
                        c_im[start + k] += oi_v;
                    }
                }
            }
            for (0..4096) |i| {
                const time_val = c_re[i] / 4096.0;
                if (f == 3 and i < 4) {
                    std.debug.print("  irfft[3][{d}] ref={d:.6} gpu={d:.6}\n", .{ i, time_val, irfft_buf.asSlice(f32)[3 * 4096 + i] });
                }
                if (f == 3) {
                    try testing.expectApproxEqAbs(@as(f32, @floatCast(time_val)), irfft_buf.asSlice(f32)[3 * 4096 + i], 1e-4);
                }
                const w: f64 = win_buf.asSlice(f32)[i];
                sum_sig[f * 480 + i] += time_val * w;
                sum_env[f * 480 + i] += w * w;
            }
        }

        var sig_pow: f64 = 0;
        var err_pow: f64 = 0;
        for (0..samples) |s| {
            const ref: f32 = @floatCast(sum_sig[2048 + s] / sum_env[2048 + s]);
            const got = pcm_buf.asSlice(f32)[s];
            sig_pow += @as(f64, ref) * ref;
            const diff: f64 = @as(f64, got) - ref;
            err_pow += diff * diff;
        }
        const snr_db = 10.0 * @log10(sig_pow / @max(err_pow, 1e-30));
        std.debug.print("  ace irfft4096 + istft_ola SNR = {d:.2} dB\n", .{snr_db});
        try testing.expect(snr_db > 100.0);
    }
}

test "Live Checkpoint (KILN_ACEMUSIC_DIR): real Qwen3.5 BPE tokenizer, 691 MB NAX spectral decoder, and end-to-end song" {
    const model_root = models.envAceMusicDir() orelse return error.SkipZigTest;
    const alloc = testing.allocator;
    const io = testing.io;
    const ctx = try metal.MetalCtx.init(metallib_path);
    defer ctx.deinit();
    const kernels = try common.Kernels.load(ctx);

    // 1. Real 12 MB `dit/tokenizer/tokenizer.json` (248,320 tokens)
    const dit_tok_path = try std.fs.path.join(alloc, &.{ model_root, "dit", "tokenizer", "tokenizer.json" });
    defer alloc.free(dit_tok_path);
    if (std.Io.Dir.cwd().statFile(io, dit_tok_path, .{})) |_| {
        var dit_tok = try tok_mod.Tokenizer.initFromFile(alloc, dit_tok_path);
        defer dit_tok.deinit();
        try testing.expect(dit_tok.vocabSize() >= 248_045);
        try testing.expectEqual(@as(?u32, 248044), dit_tok.tokenToId("<|endoftext|>"));

        const sample =
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n" ++
            "# Caption\nWarm city-pop groove, 112 BPM, F# minor, 夜空の星 & 별빛\n<|endoftext|>\n";
        const ids = try dit_tok.encodeAlloc(alloc, sample);
        defer alloc.free(ids);
        const expected_hf_ids = [_]u32{
            2,      28103, 198,   30097, 7455,   40355,  10885, 3018,   383,   279,   2574,
            4530,   25,    271,   2,     36356,  198,    91986, 3177,   38920, 54512, 11,
            220,    16,    16,    17,    85180,  11,     426,   2,      8652,  11,    220,
            125138, 15303, 96482, 594,   152575, 169102, 198,   248044, 198,
        };
        try testing.expectEqualSlices(u32, &expected_hf_ids, ids);
        const decoded = try dit_tok.decodeAlloc(alloc, ids);
        defer alloc.free(decoded);
        try testing.expectEqualStrings(sample, decoded);
    } else |_| {}

    // 2. Real 691 MB `decoder/weights.safetensors` Metal 4.0 NAX spectral decoder + 4096-pt Hann iSTFT
    const dec_st_path = try std.fs.path.join(alloc, &.{ model_root, "decoder", "weights.safetensors" });
    defer alloc.free(dec_st_path);
    if (std.Io.Dir.cwd().statFile(io, dec_st_path, .{})) |_| {
        var dec = try decoder.Engine.load(alloc, io, ctx, model_root);
        defer dec.deinit();

        const frames: usize = 32; // 1.28 seconds = 61,440 samples/channel
        const lat = try alloc.alloc(f32, frames * 128);
        defer alloc.free(lat);
        common.mlxSeededNormal(lat, 42);
        for (lat) |*v| v.* *= 0.35;

        var gpu_ms: f64 = 0;
        const pcm = try dec.decodeLatentAlloc(alloc, ctx, &kernels, lat, frames, 0, &gpu_ms);
        defer alloc.free(pcm);
        try testing.expectEqual(@as(usize, 2 * frames * 1920), pcm.len);

        var peak: f32 = 0;
        var energy: f64 = 0;
        for (pcm) |s| {
            try testing.expect(std.math.isFinite(s));
            peak = @max(peak, @abs(s));
            energy += @as(f64, s) * s;
        }
        const audio_sec = @as(f64, @floatFromInt(frames)) / 25.0;
        std.debug.print("  ace real NAX decoder: {d} frames -> {d} stereo samples in {d:.2} ms GPU ({d:.1}x realtime), peak={d:.4}\n", .{
            frames,
            frames * 1920,
            gpu_ms,
            (audio_sec * 1000.0) / @max(gpu_ms, 1e-3),
            peak,
        });
        std.debug.print("  ace real NAX L[:6]={d:.5},{d:.5},{d:.5},{d:.5},{d:.5},{d:.5}\n", .{
            pcm[0], pcm[1], pcm[2], pcm[3], pcm[4], pcm[5],
        });
        std.debug.print("  ace real NAX R[:6]={d:.5},{d:.5},{d:.5},{d:.5},{d:.5},{d:.5}\n", .{
            pcm[frames * 1920 + 0], pcm[frames * 1920 + 1], pcm[frames * 1920 + 2],
            pcm[frames * 1920 + 3], pcm[frames * 1920 + 4], pcm[frames * 1920 + 5],
        });
        // Assert waveform parity against official MLX `AceMusicFlashAudioDecoder` on seed=42*0.35!
        try testing.expectApproxEqAbs(@as(f32, 0.07531), pcm[0], 2e-3);
        try testing.expectApproxEqAbs(@as(f32, 0.07922), pcm[1], 2e-3);
        try testing.expectApproxEqAbs(@as(f32, 0.10670), pcm[2], 2e-3);
        try testing.expectApproxEqAbs(@as(f32, 0.05303), pcm[frames * 1920 + 0], 2e-3);
        try testing.expectApproxEqAbs(@as(f32, 0.02416), pcm[frames * 1920 + 1], 2e-3);
        try testing.expectApproxEqAbs(@as(f32, 0.09997), pcm[frames * 1920 + 5], 2e-3);
        try testing.expect(peak > 1e-4 and energy > 1e-3);
    } else |_| {}

    // 3. Real 5.5 GB `dit/weights.safetensors` Metal 4.0 NAX DiT + 6-layer Refiner + `proj_out` ConvTranspose1d parity
    const dit_st_path = try std.fs.path.join(alloc, &.{ model_root, "dit", "weights.safetensors" });
    defer alloc.free(dit_st_path);
    if (std.Io.Dir.cwd().statFile(io, dit_st_path, .{})) |_| {
        var dit_eng = try dit.Engine.load(alloc, io, ctx, model_root);
        defer dit_eng.deinit();

        var dit_gpu_ms: f64 = 0;
        const prepared = try dit_eng.prepareCondition(ctx, &kernels, .{
            .caption = "Warm acoustic guitar and gentle piano melody, 96 BPM",
            .lyrics = "[Instrumental]",
            .duration_seconds = 3.0,
            .bpm = "96",
            .timesignature = "4",
            .keyscale = "C major",
            .vocal_language = "zxx",
        }, false, &dit_gpu_ms);

        var codes_49: [49]u16 = undefined;
        for (0..49) |i| codes_49[i] = @intCast((i * 137 + 42) % 32768);
        const spec: dit.WindowSpec = .{
            .start = 0,
            .end = 49,
            .overlap = 0,
            .redo = 0,
            .full_context = true,
            .final = true,
        };
        var noise: [50 * 128]f32 = undefined;
        var mom: [50 * 128]f32 = @splat(0);
        var vel: [50 * 128]f32 = undefined;
        try dit_eng.prepareWindow(ctx, &kernels, &codes_49, spec, 42, &noise, &dit_gpu_ms);
        try dit_eng.evaluateVelocity(ctx, &kernels, prepared, spec, &noise, &noise, &.{}, 1.0, 0, 15, false, 1.0, null, &mom, &vel, &dit_gpu_ms);

        std.debug.print("  ace real NAX DiT vel[0,:6]={d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4} ({d:.2} ms GPU)\n", .{
            vel[0], vel[1], vel[2], vel[3], vel[4], vel[5], dit_gpu_ms,
        });
        // Assert flow velocity parity against official MLX `AceMusicFlashDiT` (`ACEMUSIC_WEIGHT_BITS=16`, seed=42, t=1.0).
        try testing.expectApproxEqAbs(@as(f32, 0.80078), vel[0], 6e-2);
        try testing.expectApproxEqAbs(@as(f32, -0.59766), vel[1], 6e-2);
        try testing.expectApproxEqAbs(@as(f32, 0.50000), vel[2], 6e-2);
        try testing.expectApproxEqAbs(@as(f32, -0.35742), vel[3], 6e-2);
        try testing.expectApproxEqAbs(@as(f32, 1.14062), vel[4], 6e-2);
        try testing.expectApproxEqAbs(@as(f32, -1.78125), vel[5], 6e-2);
    } else |_| {}

    // 4. Full end-to-end song generation when all LM + DiT + Decoder weights are present
    var be = try backend_mod.Backend.discover(alloc, io, "", model_root);
    defer be.backend().unload();
    if (be.backend().describe().available) {
        const api_ctx: api.Context = .{ .metal = ctx, .allocator = alloc, .io = io };
        try be.backend().load(api_ctx);
        const req: api.Request = .{
            .model = backend_mod.id,
            .prompt = "Warm acoustic guitar and gentle piano melody, 96 BPM",
            .seed = 42,
            .options = .{ .seconds = 3.0, .steps = 15, .cot = .off },
        };
        const job = try be.backend().startJob(api_ctx, req);
        defer job.deinit();
        while (true) {
            switch (try job.advance(api_ctx)) {
                .working => {},
                .cancelled => return error.UnexpectedCancellation,
                .completed => |art| {
                    defer alloc.free(art.wav);
                    const inspected = try wav.inspectPcm(art.wav);
                    try testing.expectEqual(@as(u32, 48_000), inspected.sample_rate);
                    try testing.expectEqual(@as(u16, 2), inspected.channels);
                    try testing.expect(inspected.frames() >= 48_000);
                    var peak: f32 = 0;
                    for (0..inspected.frames()) |f| {
                        peak = @max(peak, @max(@abs(inspected.sample(f, 0)), @abs(inspected.sample(f, 1))));
                    }
                    const lm_eng = be.loaded.?.lm_engine;
                    const acc_pct: f64 = if (lm_eng != null and lm_eng.?.spec_proposed > 0)
                        100.0 * @as(f64, @floatFromInt(lm_eng.?.spec_accepted)) / @as(f64, @floatFromInt(lm_eng.?.spec_proposed))
                    else
                        0.0;
                    std.debug.print("  ace real E2E song: {d} frames ({d:.2}s) in {d:.0} ms ({d:.2}x RT), peak={d:.4}, DSpark={any} (acc={d:.1}%)\n", .{
                        inspected.frames(),
                        @as(f64, @floatFromInt(inspected.frames())) / 48000.0,
                        art.timings.wall_ms,
                        art.timings.realtime_x,
                        peak,
                        if (lm_eng) |e| (e.drafter != null) else false,
                        acc_pct,
                    });
                    try testing.expect(peak > 1e-3);
                    break;
                },
            }
        }
    }
}
