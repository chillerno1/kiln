//! Automated Unit, Live Metal 4.0 GPU Kernel Parity, Hardware AAC Media Demux,
//! Eigen-Gap Spectral Diarization, and HTTP/SSE Endpoint Test Suite for `engines/speech`.
const std = @import("std");
const test_options = @import("test_options");
const core = @import("../../../core/root.zig");
const speech = @import("main.zig");

test "speech Gate 1: fused in-SRAM 512-pt Radix-2 FFT + sparse Slaney 128-Mel matches f64 reference" {
    const alloc = std.testing.allocator;
    const ctx = try core.metal.MetalCtx.init(test_options.metallib ++ "");
    defer ctx.deinit();

    const gate = try speech.eval.verifyMelGate(alloc, ctx, 128);
    try std.testing.expect(gate.passed);
    try std.testing.expect(gate.f32_cosine >= 0.999999);
    try std.testing.expect(gate.bf16_cosine >= 0.99995);
}

test "speech Gate 2 & 3: normalized Levenshtein WER and word-timestamp drift evaluators" {
    const alloc = std.testing.allocator;
    const w0 = try speech.eval.computeWer(alloc, "The quick, brown fox!", "the quick brown fox");
    try std.testing.expectEqual(@as(usize, 4), w0.ref_words);
    try std.testing.expectEqual(@as(f64, 0.0), w0.wer);

    const w1 = try speech.eval.computeWer(alloc, "alpha beta gamma delta", "alpha beta zeta");
    try std.testing.expectEqual(@as(usize, 1), w1.substitutions);
    try std.testing.expectEqual(@as(usize, 1), w1.deletions);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), w1.wer, 1e-9);

    const ref_t = [_]speech.diarize.WordTiming{
        .{ .word = "hello", .start_s = 1.000, .end_s = 1.320 },
        .{ .word = "world", .start_s = 1.350, .end_s = 1.800 },
    };
    const hyp_t = [_]speech.diarize.WordTiming{
        .{ .word = "hello", .start_s = 1.015, .end_s = 1.300 },
        .{ .word = "world", .start_s = 1.360, .end_s = 1.825 },
    };
    const drift = try speech.eval.computeTimestampDrift(alloc, &ref_t, &hyp_t);
    try std.testing.expect(drift.passed);
    try std.testing.expect(drift.median_ms <= 25.0);
}

test "speech Gate 4: GPU Eigen-Gap Spectral Diarizer auto-detects 0, 1, 2, and 3 speakers with low DER" {
    const alloc = std.testing.allocator;
    const ctx = try core.metal.MetalCtx.init(test_options.metallib ++ "");
    defer ctx.deinit();

    const suite = try speech.eval.verifyDiarizerGateSuite(alloc, ctx);
    try std.testing.expectEqual(@as(u32, 0), suite.silent_speakers);
    try std.testing.expectEqual(@as(u32, 1), suite.one_spk_detected);
    try std.testing.expectEqual(@as(u32, 2), suite.two_spk_detected);
    try std.testing.expectEqual(@as(u32, 3), suite.three_spk_detected);
    try std.testing.expect(suite.three_spk_der <= 0.12);
    try std.testing.expect(suite.passed);
}

test "speech hardware AVAssetReader AAC container decode + zero-copy Metal wrapNoCopy + pipeline formats" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const ctx = try core.metal.MetalCtx.init(test_options.metallib ++ "");
    defer ctx.deinit();

    // Synthesize a 2-speaker 6.5-second AAC `.m4a` recording via AVAssetWriter.
    const n_samp: usize = 16_000 * 6 + 8_000;
    const pcm = try alloc.alloc(f32, n_samp);
    defer alloc.free(pcm);
    @memset(pcm, 0.0);

    for (4_000..44_000) |i| {
        const t = @as(f64, @floatFromInt(i)) / 16000.0;
        pcm[i] = @floatCast(0.35 * @sin(2.0 * std.math.pi * 125.0 * t) + 0.25 * @sin(2.0 * std.math.pi * 520.0 * t));
    }
    for (56_000..96_000) |i| {
        const t = @as(f64, @floatFromInt(i)) / 16000.0;
        pcm[i] = @floatCast(0.35 * @sin(2.0 * std.math.pi * 225.0 * t) + 0.25 * @sin(2.0 * std.math.pi * 2100.0 * t));
    }

    const tmp_dir = if (std.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
    const m4a_path = try std.fmt.allocPrint(alloc, "{s}/kiln-test-two-spk.m4a", .{std.mem.trimEnd(u8, tmp_dir, "/")});
    defer alloc.free(m4a_path);

    try speech.media.writeAacM4aFile(alloc, m4a_path, pcm);
    defer std.Io.Dir.cwd().deleteFile(io, m4a_path) catch {};

    var pipe = try speech.pipeline.SpeechPipeline.init(alloc, io, ctx, .{ .allow_probe = true });
    defer pipe.deinit();

    var art = try pipe.transcribe(.{
        .model = .kiln_speech_probe,
        .file_path = m4a_path,
        .diarize_enabled = true,
        .num_speakers = null, // auto
    });
    defer art.deinit(alloc);

    try std.testing.expect(art.duration_seconds >= 6.0);
    try std.testing.expectEqual(@as(u32, 2), art.num_speakers);
    try std.testing.expect(art.turns.len >= 2);
    try std.testing.expect(art.source_sha256 != null);

    const spk_txt = try art.formatResponse(alloc, .speakers_txt);
    defer alloc.free(spk_txt);
    try std.testing.expect(std.mem.indexOf(u8, spk_txt, "SPEAKER_00:") != null);
    try std.testing.expect(std.mem.indexOf(u8, spk_txt, "SPEAKER_01:") != null);

    const srt = try art.formatResponse(alloc, .srt);
    defer alloc.free(srt);
    try std.testing.expect(std.mem.indexOf(u8, srt, " --> ") != null);
}

test "speech Batched NAX Encoder (Parakeet-TDT & Whisper-Turbo) executes BF16 and W8A8 INT8 single-CB cleanly" {
    const ctx = try core.metal.MetalCtx.init(test_options.metallib ++ "");
    defer ctx.deinit();

    const kernels = try speech.models.SpeechKernels.load(ctx);
    inline for (.{ speech.models.ModelKind.parakeet_tdt_0_6b_v3, speech.models.ModelKind.whisper_large_v3_turbo }) |kind| {
        const spec = speech.models.ModelSpec.forKind(kind);
        var trunk = try speech.models.EncoderTrunkBuffers.allocInitialized(ctx, spec);
        defer trunk.deinit();
        var scratch = try speech.models.EncoderScratch.init(ctx, spec, 4, 320);
        defer scratch.deinit();

        const mel_in = try ctx.allocShared(4 * 320 * 128 * 2);
        defer mel_in.deinit();
        for (mel_in.asSlice(u16), 0..) |*v, i| v.* = core.gemm.f32ToBf16((@as(f32, @floatFromInt(i % 19)) - 9.0) * 0.05);

        const ms_scalar = try speech.models.runBatchedEncoderSingleCb(ctx, &kernels, &trunk, &scratch, &mel_in, 4, 320, 2, .bf16_scalar_mha, true);
        const logits_ref = try std.testing.allocator.alloc(f32, 256);
        defer std.testing.allocator.free(logits_ref);
        @memcpy(logits_ref, scratch.logits_f32.asSlice(f32)[0..256]);

        const ms_flash = try speech.models.runBatchedEncoderSingleCb(ctx, &kernels, &trunk, &scratch, &mel_in, 4, 320, 2, .bf16_flash_nax, true);
        const cos_flash = speech.mel.cosineSimilarityF32(logits_ref, scratch.logits_f32.asSlice(f32)[0..256]);
        try std.testing.expect(cos_flash >= 0.9999);

        const ms_i8 = try speech.models.runBatchedEncoderSingleCb(ctx, &kernels, &trunk, &scratch, &mel_in, 4, 320, 2, .w8a8_flash_nax, true);
        try std.testing.expect(ms_scalar > 0.0);
        try std.testing.expect(ms_flash > 0.0);
        try std.testing.expect(ms_i8 > 0.0);

        // Verify finite FP32 logits out of head
        const logits = scratch.logits_f32.asSlice(f32)[0..64];
        for (logits) |lv| try std.testing.expect(std.math.isFinite(lv));
    }
}

test "speech Tokenizer: Metaspace (Parakeet) and ByteLevel (Whisper) subword timestamp coalescing" {
    const alloc = std.testing.allocator;

    const metaspace_json =
        \\{
        \\  "decoder": { "type": "Metaspace" },
        \\  "model": {
        \\    "vocab": {
        \\      "<unk>": 0,
        \\      "\u2581hello": 1,
        \\      "\u2581lat": 2,
        \\      "ency": 3,
        \\      ".": 4,
        \\      "<|pnc|>": 5
        \\    }
        \\  },
        \\  "added_tokens": []
        \\}
    ;
    var p_tok = try speech.tokenizer.SpeechTokenizer.parseJson(alloc, metaspace_json);
    defer p_tok.deinit();
    try std.testing.expectEqual(speech.tokenizer.DecoderKind.metaspace, p_tok.kind);

    var p_words: std.ArrayList(speech.diarize.WordTiming) = .empty;
    defer {
        for (p_words.items) |w| alloc.free(w.word);
        p_words.deinit(alloc);
    }
    const p_timed = [_]speech.tokenizer.TimedToken{
        .{ .id = 5, .start_s = 0.00, .end_s = 0.08 },
        .{ .id = 1, .start_s = 0.08, .end_s = 0.40 },
        .{ .id = 2, .start_s = 0.48, .end_s = 0.64 },
        .{ .id = 3, .start_s = 0.64, .end_s = 0.88 },
        .{ .id = 4, .start_s = 0.88, .end_s = 0.96 },
    };
    try p_tok.decodeTimedWords(alloc, &p_timed, &p_words);
    try std.testing.expectEqual(@as(usize, 2), p_words.items.len);
    try std.testing.expectEqualStrings("hello", p_words.items[0].word);
    try std.testing.expectEqualStrings("latency.", p_words.items[1].word);
    try std.testing.expectApproxEqAbs(@as(f64, 0.48), p_words.items[1].start_s, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.96), p_words.items[1].end_s, 1e-6);

    const bytelevel_json =
        \\{
        \\  "decoder": { "type": "ByteLevel" },
        \\  "model": {
        \\    "vocab": {
        \\      "\u0120Good": 0,
        \\      "\u0120morn": 1,
        \\      "ing": 2
        \\    }
        \\  },
        \\  "added_tokens": [
        \\    { "id": 3, "content": "<|endoftext|>", "special": true }
        \\  ]
        \\}
    ;
    var w_tok = try speech.tokenizer.SpeechTokenizer.parseJson(alloc, bytelevel_json);
    defer w_tok.deinit();
    try std.testing.expectEqual(speech.tokenizer.DecoderKind.byte_level, w_tok.kind);

    var w_words: std.ArrayList(speech.diarize.WordTiming) = .empty;
    defer {
        for (w_words.items) |w| alloc.free(w.word);
        w_words.deinit(alloc);
    }
    const w_timed = [_]speech.tokenizer.TimedToken{
        .{ .id = 0, .start_s = 0.10, .end_s = 0.35 },
        .{ .id = 1, .start_s = 0.35, .end_s = 0.55 },
        .{ .id = 2, .start_s = 0.55, .end_s = 0.75 },
        .{ .id = 3, .start_s = 0.75, .end_s = 0.75 },
    };
    try w_tok.decodeTimedWords(alloc, &w_timed, &w_words);
    try std.testing.expectEqual(@as(usize, 2), w_words.items.len);
    try std.testing.expectEqualStrings("Good", w_words.items[0].word);
    try std.testing.expectEqualStrings("morning", w_words.items[1].word);
    try std.testing.expectApproxEqAbs(@as(f64, 0.35), w_words.items[1].start_s, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), w_words.items[1].end_s, 1e-6);
}
