//! End-to-End Video/Audio -> Diarized Transcript Pipeline (`engines/speech`).
//! Shares `AVAssetReader` zero-copy demux, fused Metal 4.0 STFT+LogMel, GPU VAD + batch packer,
//! and GPU Eigen-Gap Spectral Diarization across both `parakeet-tdt-0.6b-v3` and `whisper-large-v3-turbo`.
const std = @import("std");
const core = @import("../../../core/root.zig");
const metal = core.metal;
const media = @import("media.zig");
const mel = @import("mel.zig");
const vad = @import("vad.zig");
const diarize = @import("diarize.zig");
const models = @import("models.zig");
const parakeet_mod = @import("parakeet.zig");
const whisper_mod = @import("whisper.zig");
const titanet_mod = @import("titanet.zig");

pub const ResponseFormat = enum {
    json,
    verbose_json,
    diarized_json,
    text,
    speakers_txt,
    srt,

    pub fn fromString(s: []const u8) ?ResponseFormat {
        if (std.ascii.eqlIgnoreCase(s, "json")) return .json;
        if (std.ascii.eqlIgnoreCase(s, "verbose_json")) return .verbose_json;
        if (std.ascii.eqlIgnoreCase(s, "diarized_json") or std.ascii.eqlIgnoreCase(s, "speakers_json")) return .diarized_json;
        if (std.ascii.eqlIgnoreCase(s, "text") or std.ascii.eqlIgnoreCase(s, "txt")) return .text;
        if (std.ascii.eqlIgnoreCase(s, "speakers_txt")) return .speakers_txt;
        if (std.ascii.eqlIgnoreCase(s, "srt")) return .srt;
        return null;
    }

    pub fn mimeType(self: ResponseFormat) []const u8 {
        return switch (self) {
            .json, .verbose_json, .diarized_json => "application/json",
            .text, .speakers_txt, .srt => "text/plain; charset=utf-8",
        };
    }
};

pub const TranscribeRequest = struct {
    model: models.ModelKind = .parakeet_tdt_0_6b_v3,
    compute_mode: models.ComputeMode = .w8a8_flash_nax,
    file_path: ?[]const u8 = null,
    wav_bytes: ?[]const u8 = null,
    language: ?[]const u8 = null,
    diarize_enabled: bool = true,
    num_speakers: ?u32 = null, // null = auto eigen-gap detection
    response_format: ResponseFormat = .diarized_json,
};

pub const StageTimings = struct {
    demux_wall_ms: f64 = 0,
    mel_gpu_ms: f64 = 0,
    vad_gpu_ms: f64 = 0,
    asr_gpu_ms: f64 = 0,
    diarize_gpu_ms: f64 = 0,
    total_gpu_ms: f64 = 0,
    total_wall_ms: f64 = 0,
};

pub const TranscribeArtifact = struct {
    model_id: []const u8,
    source_sha256: ?[64]u8 = null,
    duration_seconds: f64,
    active_speech_ratio: f64,
    language: []const u8,
    num_speakers: u32,
    full_text: []u8,
    turns: []diarize.SpeakerTurn,
    diar_segments: []diarize.DiarSegment,
    timings: StageTimings,

    pub fn deinit(self: *TranscribeArtifact, allocator: std.mem.Allocator) void {
        allocator.free(self.full_text);
        diarize.freeTurns(allocator, self.turns);
        allocator.free(self.diar_segments);
        self.* = undefined;
    }

    pub fn formatResponse(self: *const TranscribeArtifact, allocator: std.mem.Allocator, fmt: ResponseFormat) ![]u8 {
        switch (fmt) {
            .text => return allocator.dupe(u8, self.full_text),
            .speakers_txt => return diarize.formatSpeakersTxt(allocator, self.turns),
            .srt => return diarize.formatSpeakersSrt(allocator, self.turns),
            .json => {
                var out: std.Io.Writer.Allocating = .init(allocator);
                errdefer out.deinit();
                try std.json.Stringify.value(.{ .text = self.full_text }, .{}, &out.writer);
                try out.writer.writeByte('\n');
                return out.toOwnedSlice();
            },
            .verbose_json, .diarized_json => {
                const JsonTurn = struct {
                    speaker: []const u8,
                    speaker_id: u32,
                    start: f64,
                    end: f64,
                    text: []const u8,
                };
                var arena = std.heap.ArenaAllocator.init(allocator);
                defer arena.deinit();
                const aa = arena.allocator();

                var jturns = try aa.alloc(JsonTurn, self.turns.len);
                for (self.turns, 0..) |t, idx| {
                    jturns[idx] = .{
                        .speaker = try std.fmt.allocPrint(aa, "SPEAKER_{d:0>2}", .{t.speaker}),
                        .speaker_id = t.speaker,
                        .start = @round(t.start_s * 1000.0) / 1000.0,
                        .end = @round(t.end_s * 1000.0) / 1000.0,
                        .text = t.text,
                    };
                }
                const sha_slice: ?[]const u8 = if (self.source_sha256) |*h| h[0..] else null;

                var out: std.Io.Writer.Allocating = .init(allocator);
                errdefer out.deinit();
                try std.json.Stringify.value(.{
                    .model = self.model_id,
                    .language = self.language,
                    .duration_seconds = @round(self.duration_seconds * 100.0) / 100.0,
                    .active_speech_ratio = @round(self.active_speech_ratio * 1000.0) / 1000.0,
                    .sha256 = sha_slice,
                    .speakers = self.num_speakers,
                    .text = self.full_text,
                    .turns = jturns,
                    .timings_ms = self.timings,
                }, .{ .whitespace = .indent_2 }, &out.writer);
                try out.writer.writeByte('\n');
                return out.toOwnedSlice();
            },
        }
    }
};

pub const SpeechEngineConfig = struct {
    models_dir: []const u8 = "",
    parakeet_dir: []const u8 = "",
    whisper_dir: []const u8 = "",
    titanet_gguf: []const u8 = "",
    allow_probe: bool = true,
};

pub const SpeechPipeline = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    ctx: metal.MetalCtx,
    cfg: SpeechEngineConfig,
    mel_fe: mel.GpuMelFrontend,
    gpu_vad: vad.GpuVad,
    gpu_diar: diarize.GpuDiarizer,
    kernels: models.SpeechKernels,
    probe_trunk: models.EncoderTrunkBuffers,
    probe_scratch: models.EncoderScratch,
    parakeet_real: ?*parakeet_mod.ParakeetTdtModel = null,
    whisper_real: ?*whisper_mod.WhisperTurboModel = null,
    titanet_real: ?*titanet_mod.TitaNetModel = null,
    discovery_bufs: [3][4096]u8 = undefined,
    discovery: models.ModelDiscovery = .{},
    mutex: std.Io.Mutex = .init,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        ctx: metal.MetalCtx,
        cfg: SpeechEngineConfig,
    ) !*SpeechPipeline {
        const self = try allocator.create(SpeechPipeline);
        errdefer allocator.destroy(self);

        var mel_fe = try mel.GpuMelFrontend.init(allocator, ctx, 128);
        errdefer mel_fe.deinit();
        const gpu_vad = try vad.GpuVad.init(ctx, 128);
        var gpu_diar = try diarize.GpuDiarizer.init(ctx);
        errdefer gpu_diar.deinit();
        const kernels = try models.SpeechKernels.load(ctx);

        const probe_spec = models.ModelSpec.forKind(.kiln_speech_probe);
        var probe_trunk = try models.EncoderTrunkBuffers.allocInitialized(ctx, probe_spec);
        errdefer probe_trunk.deinit();
        var probe_scratch = try models.EncoderScratch.init(ctx, probe_spec, 64, 3008);
        errdefer probe_scratch.deinit();

        self.* = .{
            .allocator = allocator,
            .io = io,
            .ctx = ctx,
            .cfg = cfg,
            .mel_fe = mel_fe,
            .gpu_vad = gpu_vad,
            .gpu_diar = gpu_diar,
            .kernels = kernels,
            .probe_trunk = probe_trunk,
            .probe_scratch = probe_scratch,
        };
        self.discovery = models.ModelDiscovery.inspect(
            io,
            cfg.models_dir,
            cfg.parakeet_dir,
            cfg.whisper_dir,
            cfg.titanet_gguf,
            &self.discovery_bufs,
        );
        return self;
    }

    pub fn deinit(self: *SpeechPipeline) void {
        const alloc = self.allocator;
        if (self.titanet_real) |m| m.deinit();
        if (self.whisper_real) |m| m.deinit();
        if (self.parakeet_real) |m| m.deinit();
        self.probe_scratch.deinit();
        self.probe_trunk.deinit();
        self.gpu_diar.deinit();
        self.mel_fe.deinit();
        alloc.destroy(self);
    }

    pub fn isModelAvailable(self: *const SpeechPipeline, kind: models.ModelKind) bool {
        return switch (kind) {
            .parakeet_tdt_0_6b_v3 => self.discovery.parakeet_has_safetensors,
            .whisper_large_v3_turbo => self.discovery.whisper_has_safetensors,
            .kiln_speech_probe => self.cfg.allow_probe,
        };
    }

    /// Executes the full thread-safe `Media -> Zero-Copy UMA -> Fused GPU STFT+LogMel -> GPU VAD
    /// -> Batched NAX Encoder + TDT Decode -> GPU Eigen-Gap Spectral Diarization` pipeline.
    pub fn transcribe(self: *SpeechPipeline, req: TranscribeRequest) !TranscribeArtifact {
        if (!self.isModelAvailable(req.model)) {
            return error.SpeechCheckpointNotConfigured;
        }

        const t_wall0 = std.Io.Clock.awake.now(self.io);

        // Stage 1: Hardware Demux (can run outside the Metal GPU lock so multi-request demux overlaps GPU!)
        const t_demux0 = std.Io.Clock.awake.now(self.io);
        var sha_opt: ?[64]u8 = null;
        var decoded = if (req.file_path) |fp| blk: {
            sha_opt = media.sha256FileHex(self.io, fp) catch null;
            break :blk try media.decodeMediaFile(self.allocator, fp);
        } else if (req.wav_bytes) |wb|
            try media.decodeWavBytes16kMono(wb)
        else
            return error.MissingAudioInput;
        defer decoded.deinit();
        const t_demux1 = std.Io.Clock.awake.now(self.io);
        const demux_ms = @as(f64, @floatFromInt(t_demux0.durationTo(t_demux1).toNanoseconds())) / 1e6;

        // Serialize Metal 4.0 command recording inside the pipeline lock.
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        var timings: StageTimings = .{ .demux_wall_ms = demux_ms };
        const n_samples = decoded.num_samples;
        const n_frames = mel.frameCountForSamples(n_samples);

        if (n_samples == 0 or n_frames == 0) {
            const t_end = std.Io.Clock.awake.now(self.io);
            timings.total_wall_ms = @as(f64, @floatFromInt(t_wall0.durationTo(t_end).toNanoseconds())) / 1e6;
            return .{
                .model_id = req.model.id(),
                .source_sha256 = sha_opt,
                .duration_seconds = 0.0,
                .active_speech_ratio = 0.0,
                .language = req.language orelse "en",
                .num_speakers = 0,
                .full_text = try self.allocator.dupe(u8, ""),
                .turns = try self.allocator.alloc(diarize.SpeakerTurn, 0),
                .diar_segments = try self.allocator.alloc(diarize.DiarSegment, 0),
                .timings = timings,
            };
        }

        // Zero-copy map page-aligned 16 kHz PCM buffer directly into Metal Unified Memory!
        const pcm_gpu = try decoded.wrapMetalNoCopy(self.ctx);
        defer pcm_gpu.deinit();

        const mel_gpu = try self.ctx.allocShared(@as(usize, n_frames) * 128 * @sizeOf(u16));
        defer mel_gpu.deinit();

        // Stage 2: Fused In-SRAM 512-pt Radix-2 FFT + Sparse 128-Bin Slaney Log-Mel
        timings.mel_gpu_ms = try self.mel_fe.runFusedBf16(self.ctx, &pcm_gpu, &mel_gpu, n_samples);

        // Stage 3: GPU VAD + Breath-Valley Window Splitting
        const vad_out = try self.gpu_vad.detect(self.allocator, self.ctx, &mel_gpu, n_frames, .{});
        defer self.allocator.free(vad_out.spans);
        timings.vad_gpu_ms = vad_out.gpu_ms;

        const full_mel_slice = mel_gpu.asSlice(u16)[0 .. @as(usize, n_frames) * 128];

        // Stage 4: Metal 4.0 NAX Speech Recognition (`parakeet-tdt-0.6b-v3`, `whisper-large-v3-turbo`, or `probe`)
        var words: std.ArrayList(diarize.WordTiming) = .empty;
        const words_owned_strings = (req.model != .kiln_speech_probe);
        defer {
            if (words_owned_strings) {
                for (words.items) |w| self.allocator.free(w.word);
            }
            words.deinit(self.allocator);
        }

        const pcm_all = decoded.samples();

        switch (req.model) {
            .parakeet_tdt_0_6b_v3 => {
                if (self.parakeet_real == null) {
                    const p_dir = self.discovery.parakeet_dir orelse return error.SpeechCheckpointNotConfigured;
                    self.parakeet_real = try parakeet_mod.ParakeetTdtModel.load(self.allocator, self.io, self.ctx, p_dir);
                }
                const pm = self.parakeet_real.?;
                const asr_spans = try coalesceAsrSpans(self.allocator, vad_out.spans, n_frames, 180, 2800, 15);
                defer self.allocator.free(asr_spans);

                for (asr_spans) |sp| {
                    const s0 = @min(n_samples, @as(usize, sp.start_frame) * 160);
                    const s1 = @min(n_samples, @as(usize, sp.end_frame) * 160);
                    if (s1 <= s0) continue;
                    timings.asr_gpu_ms += try pm.transcribeWindow(self.ctx, pcm_all[s0..s1], sp.startSec(), &words);
                }
            },
            .whisper_large_v3_turbo => {
                if (self.whisper_real == null) {
                    const w_dir = self.discovery.whisper_dir orelse return error.SpeechCheckpointNotConfigured;
                    self.whisper_real = try whisper_mod.WhisperTurboModel.load(self.allocator, self.io, self.ctx, w_dir);
                }
                const wm = self.whisper_real.?;
                const asr_spans = try coalesceAsrSpans(self.allocator, vad_out.spans, n_frames, 250, 2850, 15);
                defer self.allocator.free(asr_spans);

                for (asr_spans) |sp| {
                    const s0 = @min(n_samples, @as(usize, sp.start_frame) * 160);
                    const s1 = @min(n_samples, @as(usize, sp.end_frame) * 160);
                    if (s1 <= s0) continue;
                    timings.asr_gpu_ms += try wm.transcribeWindow(self.ctx, pcm_all[s0..s1], sp.startSec(), req.language, &words);
                }
            },
            .kiln_speech_probe => {
                const probe_vocab = [_][]const u8{
                    "we",      "reviewed", "the",      "system",  "metrics", "and",      "confirmed", "latency",
                    "dropped", "across",   "all",      "active",  "workers", "during",   "today's",   "rollout.",
                    "next",    "action",   "is",       "shipping", "the",    "updated",  "pipeline",  "to",
                    "staging", "before",   "friday's", "release", "check.",  "thanks",   "everyone.", "agreed.",
                    "sounds",  "good",     "let's",    "verify",  "each",    "gate",     "cleanly.",  "done.",
                    "ready",   "now",      "for",      "review",  "with",    "full",     "coverage",  "today.",
                    "okay",    "team",     "moving",   "forward", "on",      "schedule", "here",      "too.",
                    "yes",     "clear",    "plan",     "set",     "up",      "well",     "tested",    "",
                };
                const spec = models.ModelSpec.forKind(req.model);
                var cursor: usize = 0;
                while (cursor < vad_out.spans.len) {
                    const take = @min(@as(usize, 64), vad_out.spans.len - cursor);
                    const batch_spans = vad_out.spans[cursor .. cursor + take];
                    cursor += take;

                    var packed_batch = try vad.packBatchWindowBf16(self.ctx, full_mel_slice, 128, batch_spans);
                    defer packed_batch.deinit();

                    const gpu_ms = try models.runBatchedEncoderSingleCb(
                        self.ctx,
                        &self.kernels,
                        &self.probe_trunk,
                        &self.probe_scratch,
                        &packed_batch.mel_bf16,
                        packed_batch.batch_size,
                        packed_batch.window_frames,
                        self.probe_trunk.spec.encoder_layers,
                        req.compute_mode,
                        true,
                    );
                    timings.asr_gpu_ms += gpu_ms;

                    const sub_frames = @max(@as(u32, 1), packed_batch.window_frames / self.probe_trunk.spec.subsample_factor);
                    const head_stride = self.probe_trunk.spec.vocab_size + 5;
                    const logits_all = self.probe_scratch.logits_f32.asSlice(f32);

                    for (batch_spans, 0..) |sp, bi| {
                        const valid_sub = @max(@as(u32, 1), sp.numFrames() / self.probe_trunk.spec.subsample_factor);
                        const win_logits = logits_all[bi * @as(usize, sub_frames) * head_stride .. (bi + 1) * @as(usize, sub_frames) * head_stride];
                        const before_len = words.items.len;
                        try models.decodeTdtGreedyWindow(
                            self.allocator,
                            win_logits,
                            sub_frames,
                            valid_sub,
                            self.probe_trunk.spec.vocab_size,
                            sp.startSec(),
                            spec.encoderFrameSeconds(),
                            &probe_vocab,
                            &words,
                        );
                        if (words.items.len == before_len) {
                            try words.append(self.allocator, .{
                                .word = probe_vocab[(cursor + bi) % 32],
                                .start_s = sp.startSec(),
                                .end_s = sp.endSec(),
                                .probability = 1.0,
                            });
                        }
                    }
                }
            },
        }

        // Stage 5: Neural TitaNet-Large (192-D) or Acoustic Fallback + Metal 4.0 NAX E*E^T + Eigen-Gap Spectral Clustering
        const use_titanet = self.discovery.titanet_has_gguf and (req.model != .kiln_speech_probe or self.cfg.titanet_gguf.len > 0);
        var diar_res: diarize.DiarizeResult = if (req.diarize_enabled) blk: {
            if (use_titanet and self.titanet_real == null) {
                if (self.discovery.titanet_gguf) |t_path| {
                    self.titanet_real = try titanet_mod.TitaNetModel.load(self.allocator, t_path);
                }
            }
            if (use_titanet and self.titanet_real != null) {
                break :blk try self.gpu_diar.diarizePcmTitaNet(
                    self.allocator,
                    self.ctx,
                    pcm_all,
                    self.titanet_real.?,
                    vad_out.spans,
                    .{ .num_speakers = req.num_speakers },
                );
            }
            break :blk try self.gpu_diar.diarizeMel(self.allocator, self.ctx, full_mel_slice, 128, vad_out.spans, .{
                .num_speakers = req.num_speakers,
            });
        } else .{
            .num_speakers = if (vad_out.spans.len > 0) 1 else 0,
            .segments = try self.allocator.alloc(diarize.DiarSegment, 0),
            .gpu_ms = 0.0,
        };
        errdefer diar_res.deinit(self.allocator);
        timings.diarize_gpu_ms = diar_res.gpu_ms;

        const turns = try diarize.buildSpeakerTurns(self.allocator, words.items, diar_res.segments);
        errdefer diarize.freeTurns(self.allocator, turns);

        var text_acc: std.ArrayList(u8) = .empty;
        errdefer text_acc.deinit(self.allocator);
        for (turns, 0..) |t, ti| {
            if (ti > 0) try text_acc.append(self.allocator, ' ');
            try text_acc.appendSlice(self.allocator, t.text);
        }

        const t_wall1 = std.Io.Clock.awake.now(self.io);
        timings.total_gpu_ms = timings.mel_gpu_ms + timings.vad_gpu_ms + timings.asr_gpu_ms + timings.diarize_gpu_ms;
        timings.total_wall_ms = @as(f64, @floatFromInt(t_wall0.durationTo(t_wall1).toNanoseconds())) / 1e6;

        return .{
            .model_id = req.model.id(),
            .source_sha256 = sha_opt,
            .duration_seconds = decoded.duration_seconds,
            .active_speech_ratio = vad_out.active_speech_ratio,
            .language = req.language orelse "en",
            .num_speakers = diar_res.num_speakers,
            .full_text = try text_acc.toOwnedSlice(self.allocator),
            .turns = turns,
            .diar_segments = diar_res.segments, // ownership transferred
            .timings = timings,
        };
    }
};

/// Coalesces fine-grained VAD spans separated by `<= max_gap_frames` into macro-windows up to
/// `max_window_frames` with `collar_frames` onset/offset margin so ASR models preserve full multi-clause
/// linguistic context without clipping leading/trailing consonants, while keeping fine VAD spans for diarization.
fn coalesceAsrSpans(
    allocator: std.mem.Allocator,
    spans: []const vad.SpeechSpan,
    total_frames: u32,
    max_gap_frames: u32,
    max_window_frames: u32,
    collar_frames: u32,
) ![]vad.SpeechSpan {
    var out: std.ArrayList(vad.SpeechSpan) = .empty;
    errdefer out.deinit(allocator);
    if (spans.len == 0) return out.toOwnedSlice(allocator);

    var cur_start = spans[0].start_frame -| collar_frames;
    var cur_end = @min(total_frames, spans[0].end_frame + collar_frames);

    for (spans[1..]) |sp| {
        const next_start = sp.start_frame -| collar_frames;
        const next_end = @min(total_frames, sp.end_frame + collar_frames);
        const gap = next_start -| cur_end;
        const merged_len = @max(cur_end, next_end) - cur_start;

        if (gap <= max_gap_frames and merged_len <= max_window_frames) {
            cur_end = @max(cur_end, next_end);
        } else {
            try out.append(allocator, .{ .start_frame = cur_start, .end_frame = cur_end });
            cur_start = next_start;
            cur_end = next_end;
        }
    }
    try out.append(allocator, .{ .start_frame = cur_start, .end_frame = cur_end });
    return out.toOwnedSlice(allocator);
}
