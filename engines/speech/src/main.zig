//! `kiln speech` Dedicated Engine CLI & Module Entrypoint (`engines/speech`).
//! Supports both `parakeet-tdt-0.6b-v3` and `whisper-large-v3-turbo` behind a shared
//! `AVAssetReader` + Metal 4.0 Fused STFT/Log-Mel + GPU VAD + GPU Spectral Diarizer pipeline.
const std = @import("std");
const core = @import("../../../core/root.zig");

pub const media = @import("media.zig");
pub const mel = @import("mel.zig");
pub const vad = @import("vad.zig");
pub const diarize = @import("diarize.zig");
pub const models = @import("models.zig");
pub const eval = @import("eval.zig");
pub const bench = @import("bench.zig");
pub const tokenizer = @import("tokenizer.zig");
pub const whisper = @import("whisper.zig");
pub const parakeet = @import("parakeet.zig");
pub const titanet = @import("titanet.zig");
pub const pipeline = @import("pipeline.zig");
pub const server = @import("server.zig");

const Subcommand = enum {
    info,
    transcribe,
    verify,
    bench,
    serve,
};

const help_text =
    \\Usage: kiln speech <info|transcribe|verify|bench|serve> [options]
    \\
    \\Subcommands:
    \\  info        Inspect speech Metal 4.0 PSO gates and discovered Parakeet / Whisper checkpoints
    \\              [--models-dir DIR] [--parakeet-dir DIR] [--whisper-dir DIR]
    \\  transcribe  Transcribe & diarize a local video or audio file (.mp4, .mov, .m4a, .wav, .mp3)
    \\              <FILE> [--model parakeet-tdt-0.6b-v3|whisper-large-v3-turbo|kiln-speech-probe]
    \\              [--speakers auto|N] [--no-diarize] [--compute w8a8|bf16]
    \\              [--format diarized_json|speakers_txt|srt|text|json] [-o OUT_FILE]
    \\              [--models-dir DIR] [--parakeet-dir DIR] [--whisper-dir DIR]
    \\  verify      Run the 4 mandatory speech & diarization verification gates on live Metal 4.0 GPU
    \\  bench       Run paired A-B-B-A non-zero-flush hill-climb benchmarks & 90-min video projections
    \\              [--pairs 4]
    \\  serve       Start dedicated HTTP/1.1 + SSE speech server (/v1/speech/jobs & /v1/audio/transcriptions)
    \\              [--host 127.0.0.1] [--port 8083] [--models-dir DIR] [--parakeet-dir DIR] [--whisper-dir DIR]
    \\
;

pub fn resolveMetallibPath(io: std.Io, arena: std.mem.Allocator) ![:0]u8 {
    const exe_dir = try std.process.executableDirPathAlloc(io, arena);
    return std.fs.path.joinZ(arena, &.{ exe_dir, "kiln_speech.metallib" });
}

fn envStr(name: [*:0]const u8) []const u8 {
    const raw = std.c.getenv(name) orelse return "";
    return std.mem.span(raw);
}

pub fn runWithArgs(init: std.process.Init, args: []const [:0]const u8) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena = init.arena.allocator();

    var stdout_buf: [8192]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout.interface;

    if (args.len < 2 or std.mem.eql(u8, args[1], "--help") or std.mem.eql(u8, args[1], "-h")) {
        try out.writeAll(help_text);
        return out.flush();
    }

    const sub = std.meta.stringToEnum(Subcommand, args[1]) orelse return error.UnknownSpeechSubcommand;
    const tail = args[2..];

    const mlib = try resolveMetallibPath(io, arena);
    const ctx = try core.metal.MetalCtx.init(mlib);
    defer ctx.deinit();

    var cfg: pipeline.SpeechEngineConfig = .{
        .models_dir = envStr("KILN_SPEECH_MODELS_DIR"),
        .parakeet_dir = envStr("KILN_PARAKEET_DIR"),
        .whisper_dir = envStr("KILN_WHISPER_DIR"),
        .titanet_gguf = envStr("KILN_TITANET_GGUF"),
    };

    switch (sub) {
        .info => {
            var i: usize = 0;
            while (i < tail.len) : (i += 2) {
                if (i + 1 >= tail.len) return error.MissingFlagValue;
                if (std.mem.eql(u8, tail[i], "--models-dir")) cfg.models_dir = tail[i + 1] else if (std.mem.eql(u8, tail[i], "--parakeet-dir")) cfg.parakeet_dir = tail[i + 1] else if (std.mem.eql(u8, tail[i], "--whisper-dir")) cfg.whisper_dir = tail[i + 1] else if (std.mem.eql(u8, tail[i], "--titanet-gguf")) cfg.titanet_gguf = tail[i + 1] else return error.UnknownFlag;
            }
            var pipe = try pipeline.SpeechPipeline.init(gpa, io, ctx, cfg);
            defer pipe.deinit();
            const srv = server.SpeechServer.init(gpa, io, pipe);
            try srv.writeStatusJson(out);
            return out.flush();
        },
        .verify => {
            const mel_gate = try eval.verifyMelGate(gpa, ctx, 128);
            const diar_gate = try eval.verifyDiarizerGateSuite(gpa, ctx);
            const wer_self = try eval.computeWer(gpa, "Hello team, welcome to today's sprint review!", "hello team welcome to today's sprint review");

            // Hardware AAC `.m4a` round-trip verification (`AVAssetWriter` -> `AVAssetReader` -> zero-copy Metal `wrapNoCopy`).
            const n_samp: usize = 16_000 * 2;
            const pcm_in = try gpa.alloc(f32, n_samp);
            defer gpa.free(pcm_in);
            for (pcm_in, 0..) |*s, idx| {
                const t = @as(f64, @floatFromInt(idx)) / 16000.0;
                s.* = @floatCast(0.4 * @sin(2.0 * std.math.pi * 440.0 * t));
            }
            const tmp_dir = if (std.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
            const tmp_path = try std.fmt.allocPrint(arena, "{s}/kiln-verify-aac.m4a", .{std.mem.trimEnd(u8, tmp_dir, "/")});
            try media.writeAacM4aFile(gpa, tmp_path, pcm_in);
            defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};

            var dec = try media.decodeMediaFile(gpa, tmp_path);
            defer dec.deinit();
            const wrapped = try dec.wrapMetalNoCopy(ctx);
            defer wrapped.deinit();

            const all_ok = mel_gate.passed and diar_gate.passed and (wer_self.wer == 0.0) and (dec.num_samples >= 30_000);
            try std.json.Stringify.value(.{
                .passed = all_ok,
                .device = ctx.deviceName(),
                .gate1_mel = mel_gate,
                .gate2_wer_norm_selfcheck = wer_self.wer,
                .gate4_diarizer = diar_gate,
                .aac_zero_copy_demux_samples = dec.num_samples,
            }, .{ .whitespace = .indent_2 }, out);
            try out.writeByte('\n');
            try out.flush();
            if (!all_ok) return error.VerificationGateFailed;
        },
        .bench => {
            var pairs: usize = 4;
            var i: usize = 0;
            while (i < tail.len) : (i += 2) {
                if (i + 1 >= tail.len) return error.MissingFlagValue;
                if (std.mem.eql(u8, tail[i], "--pairs")) {
                    pairs = try std.fmt.parseInt(usize, tail[i + 1], 10);
                } else return error.UnknownFlag;
            }
            const rep = try bench.runHillClimbBench(gpa, io, ctx, pairs);
            try std.json.Stringify.value(rep, .{ .whitespace = .indent_2 }, out);
            try out.writeByte('\n');
            return out.flush();
        },
        .transcribe => {
            var req: pipeline.TranscribeRequest = .{};
            var model_explicit = false;
            var out_path: ?[]const u8 = null;

            var i: usize = 0;
            while (i < tail.len) : (i += 1) {
                const arg = tail[i];
                if (!std.mem.startsWith(u8, arg, "-")) {
                    req.file_path = arg;
                    continue;
                }
                if (std.mem.eql(u8, arg, "--no-diarize")) {
                    req.diarize_enabled = false;
                    continue;
                }
                if (i + 1 >= tail.len) return error.MissingFlagValue;
                const val = tail[i + 1];
                i += 1;
                if (std.mem.eql(u8, arg, "--model")) {
                    req.model = models.ModelKind.fromString(val) orelse return error.UnknownSpeechModel;
                    model_explicit = true;
                } else if (std.mem.eql(u8, arg, "--speakers")) {
                    if (std.ascii.eqlIgnoreCase(val, "auto")) {
                        req.num_speakers = null;
                    } else {
                        const n = try std.fmt.parseInt(u32, val, 10);
                        req.num_speakers = if (n > 0) n else null;
                    }
                } else if (std.mem.eql(u8, arg, "--compute")) {
                    if (std.ascii.eqlIgnoreCase(val, "bf16")) req.compute_mode = .bf16_flash_nax else req.compute_mode = .w8a8_flash_nax;
                } else if (std.mem.eql(u8, arg, "--format")) {
                    req.response_format = pipeline.ResponseFormat.fromString(val) orelse return error.UnknownResponseFormat;
                } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--output")) {
                    out_path = val;
                } else if (std.mem.eql(u8, arg, "--models-dir")) {
                    cfg.models_dir = val;
                } else if (std.mem.eql(u8, arg, "--parakeet-dir")) {
                    cfg.parakeet_dir = val;
                } else if (std.mem.eql(u8, arg, "--whisper-dir")) {
                    cfg.whisper_dir = val;
                } else if (std.mem.eql(u8, arg, "--titanet-gguf")) {
                    cfg.titanet_gguf = val;
                } else return error.UnknownFlag;
            }
            if (req.file_path == null) return error.MissingInputMediaPath;

            var pipe = try pipeline.SpeechPipeline.init(gpa, io, ctx, cfg);
            defer pipe.deinit();

            if (!model_explicit) {
                if (pipe.isModelAvailable(.parakeet_tdt_0_6b_v3)) {
                    req.model = .parakeet_tdt_0_6b_v3;
                } else if (pipe.isModelAvailable(.whisper_large_v3_turbo)) {
                    req.model = .whisper_large_v3_turbo;
                } else {
                    req.model = .kiln_speech_probe;
                }
            }

            var art = try pipe.transcribe(req);
            defer art.deinit(gpa);
            const payload = try art.formatResponse(gpa, req.response_format);
            defer gpa.free(payload);

            if (out_path) |op| {
                try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = op, .data = payload });
            } else {
                try out.writeAll(payload);
                try out.flush();
            }
        },
        .serve => {
            var host: []const u8 = "127.0.0.1";
            var port: u16 = 8083;
            var i: usize = 0;
            while (i < tail.len) : (i += 2) {
                if (i + 1 >= tail.len) return error.MissingFlagValue;
                const flag = tail[i];
                const val = tail[i + 1];
                if (std.mem.eql(u8, flag, "--host")) host = val else if (std.mem.eql(u8, flag, "--port")) port = try std.fmt.parseInt(u16, val, 10) else if (std.mem.eql(u8, flag, "--models-dir")) cfg.models_dir = val else if (std.mem.eql(u8, flag, "--parakeet-dir")) cfg.parakeet_dir = val else if (std.mem.eql(u8, flag, "--whisper-dir")) cfg.whisper_dir = val else if (std.mem.eql(u8, flag, "--titanet-gguf")) cfg.titanet_gguf = val else return error.UnknownFlag;
            }
            var pipe = try pipeline.SpeechPipeline.init(gpa, io, ctx, cfg);
            defer pipe.deinit();
            var srv = server.SpeechServer.init(gpa, io, pipe);
            defer srv.deinit();
            try srv.serveDedicated(host, port);
        },
    }
}
