//! ACE-Music-V1-Flash Streaming & Full-Context Diffusion Transformer (DiT):
//!   - Two causal Qwen3.5-0.8B text encoders (`prompt_encoder`, `lyrics_encoder`)
//!   - Bidirectional Qwen3.5-2B DiT backbone with odd-layer reverse GDN + 6-layer 16-key Refiner
//!   - Variable-step 2-point Gauss-Legendre AB3 (`15` steps = `16` NFEs) & Euler flow solvers
//!   - APG / CFG guidance and sliding 768-frame windowing (`context=256, hop=512, redo=16`)
const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("../metal.zig");
const gemm = @import("../gemm.zig");
const st = @import("../safetensors.zig");
const abi = @import("kernel_abi");
const common = @import("common.zig");
const qwen35 = @import("qwen35.zig");
const tok_mod = @import("tokenizer.zig");

const Span = common.ArenaBuilder.Span;

pub const max_prompt_tokens: u32 = 512;
pub const max_lyric_tokens: u32 = 2048;
pub const max_text_rows: u32 = max_prompt_tokens + max_lyric_tokens + 1;
pub const max_model_frames: u32 = @intCast(common.window_frames); // 768
pub const max_seq_rows: u32 = max_text_rows + 1 + max_model_frames; // 3330
pub const silence_latent_rows: usize = 10_000;

pub const Sampler = enum { ab3, euler };

pub const SamplerSettings = struct {
    num_steps: u32 = 15,
    cfg_scale: f32 = 1.0,
    guidance_mode_cfg: bool = false, // false = "apg"
    shift: f32 = 1.0,
    apg_momentum: f32 = -0.75,
    apg_eta: f32 = 0.0,
    apg_norm_threshold: f32 = 2.5,
    cfg_interval_start: f32 = 0.0,
    cfg_interval_end: f32 = 1.0,
};

pub const Condition = struct {
    caption: []const u8,
    lyrics: []const u8,
    duration_seconds: f64,
    bpm: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    vocal_language: ?[]const u8 = null,
};

const task_instruction = "Generate audio semantic tokens based on the given conditions:";

fn metaText(opt: ?[]const u8) []const u8 {
    const raw = opt orelse return "N/A";
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0 or
        std.mem.eql(u8, t, "-1") or
        std.ascii.eqlIgnoreCase(t, "none") or
        std.ascii.eqlIgnoreCase(t, "null") or
        std.ascii.eqlIgnoreCase(t, "n/a"))
    {
        return "N/A";
    }
    return t;
}

fn hasLyricsOutsideBrackets(lyrics: []const u8) bool {
    var in_bracket = false;
    for (lyrics) |ch| {
        if (ch == '[') {
            in_bracket = true;
            continue;
        }
        if (ch == ']' and in_bracket) {
            in_bracket = false;
            continue;
        }
        if (!in_bracket and ch != ' ' and ch != '\t' and ch != '\r' and ch != '\n') return true;
    }
    return false;
}

fn detectLanguageFromScript(lyrics: []const u8) []const u8 {
    var has_cjk = false;
    var view = std.unicode.Utf8View.init(lyrics) catch return "en";
    var it = view.iterator();
    var in_bracket = false;
    while (it.nextCodepoint()) |cp| {
        if (cp == '[') {
            in_bracket = true;
            continue;
        }
        if (cp == ']' and in_bracket) {
            in_bracket = false;
            continue;
        }
        if (in_bracket) continue;
        if ((cp >= 0x3040 and cp <= 0x309F) or (cp >= 0x30A0 and cp <= 0x30FF)) return "ja";
        if ((cp >= 0xAC00 and cp <= 0xD7AF) or (cp >= 0x1100 and cp <= 0x11FF) or (cp >= 0x3130 and cp <= 0x318F)) return "ko";
        if (cp >= 0x4E00 and cp <= 0x9FFF) has_cjk = true;
        if (cp >= 0x0400 and cp <= 0x04FF) return "ru";
        if (cp >= 0x0600 and cp <= 0x06FF) return "ar";
        if (cp >= 0x0590 and cp <= 0x05FF) return "he";
        if (cp >= 0x0E00 and cp <= 0x0E7F) return "th";
        if (cp >= 0x0900 and cp <= 0x097F) return "hi";
        if (cp >= 0x0980 and cp <= 0x09FF) return "bn";
        if (cp >= 0x0A00 and cp <= 0x0A7F) return "pa";
        if (cp >= 0x0B80 and cp <= 0x0BFF) return "ta";
        if (cp >= 0x0C00 and cp <= 0x0C7F) return "te";
        if (cp >= 0x0370 and cp <= 0x03FF) return "el";
    }
    return if (has_cjk) "zh" else "en";
}

/// Exact Zig equivalent of `acemusic.lm.conditions.dit_language`.
pub fn ditLanguage(planned: ?[]const u8, lyrics: []const u8) []const u8 {
    if (!hasLyricsOutsideBrackets(lyrics)) return "zxx";
    if (planned) |p| {
        const comma = std.mem.indexOfScalar(u8, p, ',') orelse p.len;
        const first = std.mem.trim(u8, p[0..comma], " \t\r\n");
        if (first.len > 0 and
            !std.ascii.eqlIgnoreCase(first, "unknown") and
            !std.ascii.eqlIgnoreCase(first, "und") and
            !std.ascii.eqlIgnoreCase(first, "zxx") and
            !std.ascii.eqlIgnoreCase(first, "none") and
            !std.ascii.eqlIgnoreCase(first, "null") and
            !std.ascii.eqlIgnoreCase(first, "n/a"))
        {
            return first;
        }
    }
    return detectLanguageFromScript(lyrics);
}

pub const FormattedCondition = struct {
    prompt_text: []u8,
    lyric_text: []u8,

    pub fn deinit(self: *FormattedCondition, allocator: Allocator) void {
        allocator.free(self.prompt_text);
        allocator.free(self.lyric_text);
        self.* = undefined;
    }
};

/// Exact byte-for-byte port of `acemusic.lm.conditions.format_condition`.
pub fn formatCondition(allocator: Allocator, cond: Condition) !FormattedCondition {
    const bpm_txt = metaText(cond.bpm);
    const key_txt = metaText(cond.keyscale);

    var ts_owned: ?[]u8 = null;
    defer if (ts_owned) |s| allocator.free(s);

    var ts_txt = metaText(cond.timesignature);
    if (!std.mem.eql(u8, ts_txt, "N/A")) {
        if (std.mem.indexOf(u8, ts_txt, "time signature") != null) {
            const replaced = try std.mem.replaceOwned(u8, allocator, ts_txt, "time signature", "");
            ts_owned = replaced;
            const trimmed = std.mem.trim(u8, replaced, " \t\r\n");
            ts_txt = if (trimmed.len == 0) "N/A" else trimmed;
        }
    }

    const dur_ceil: u64 = @intFromFloat(@max(1.0, @ceil(cond.duration_seconds)));
    const lang = ditLanguage(cond.vocal_language, cond.lyrics);

    const prompt_text = try std.fmt.allocPrint(
        allocator,
        "# Instruction\n{s}\n\n# Caption\n{s}\n\n# Metas\n- bpm: {s}\n- timesignature: {s}\n- keyscale: {s}\n- duration: {d} seconds\n<|endoftext|>\n",
        .{ task_instruction, cond.caption, bpm_txt, ts_txt, key_txt, dur_ceil },
    );
    errdefer allocator.free(prompt_text);

    const lyric_text = try std.fmt.allocPrint(
        allocator,
        "# Languages\n{s}\n\n# Lyric\n{s}<|endoftext|>\n",
        .{ lang, cond.lyrics },
    );

    return .{ .prompt_text = prompt_text, .lyric_text = lyric_text };
}

/// Variable-step 2-point Gauss-Legendre Adams-Bashforth quadrature weights (`acemusic/solver.py`).
pub fn abWeights(nodes: []const f64, start: f64, end: f64, out: *[3]f64) void {
    std.debug.assert(nodes.len >= 2 and nodes.len <= 3);
    const middle = (start + end) * 0.5;
    const half = (start - end) * 0.5;
    const inv_sqrt3 = 1.0 / @sqrt(3.0);
    const quad = [2]f64{ middle - half * inv_sqrt3, middle + half * inv_sqrt3 };

    for (0..nodes.len) |idx| {
        var sum: f64 = 0.0;
        for (quad) |pt| {
            var prod: f64 = 1.0;
            for (nodes, 0..) |other, j| {
                if (j != idx) prod *= (pt - other) / (nodes[idx] - other);
            }
            sum += prod;
        }
        out[idx] = sum * 0.5;
    }
}

pub fn buildTimeGrid(steps: u32, shift: f32, out: []f32) void {
    std.debug.assert(out.len == steps + 1);
    const denom: f32 = @floatFromInt(steps);
    for (0..steps + 1) |i| {
        const g: f32 = 1.0 - (@as(f32, @floatFromInt(i)) / denom);
        out[i] = (shift * g) / (1.0 + (shift - 1.0) * g);
    }
}

const ExtraWeights = struct {
    prompt_proj_w: Span, // [2048, 1024]
    prompt_proj_b: Span, // [2048]
    lyric_proj_w: Span, // [2048, 1024]
    lyric_proj_b: Span, // [2048]
    null_vocal: Span, // [1, 1, 2048]
    prompt_null: Span, // [1, 1024]
    lyrics_null: Span, // [1, 1024]
    t_mlp0_w: Span, // [2048, 256]
    t_mlp0_b: Span, // [2048]
    t_mlp2_w: Span, // [2048, 2048]
    t_mlp2_b: Span, // [2048]
    target_proj_w: Span, // [2048, 128]
    target_proj_b: Span, // [2048]
    src_proj_w: Span, // [2048, 128]
    src_proj_b: Span, // [2048]
    proj_in_w: Span, // [2048, 8192]
    proj_in_b: Span, // [2048]
    proj_out_w: Span, // [2048, 2048]
    proj_out_b: Span, // [2048]
    flow_head_w: Span, // [128, 2048]
    flow_head_b: Span, // [128]
    mask_embed: Span, // [2, 2048]
    time_embed: Span, // [4096, 2048]
    music_embed: Span, // [32768, 512]
    music_proj_w: Span, // [2048, 512]
    silence_f32: Span, // [10000, 128] FP32
};

const SamplerJson = struct {
    cfg_scale: f32 = 1.0,
    guidance_mode: []const u8 = "apg",
    shift: f32 = 1.0,
    apg_momentum: f32 = -0.75,
    apg_eta: f32 = 0.0,
    apg_norm_threshold: f32 = 2.5,
    cfg_interval_start: f32 = 0.0,
    cfg_interval_end: f32 = 1.0,
};

const DitConfigJson = struct {
    patch_size: u32 = 1,
    sampler: SamplerJson = .{},
};

pub const PreparedCondition = struct {
    prompt_len: u32,
    lyric_len: u32,
    text_len: u32, // prompt_len + lyric_len + 1
};

pub const WindowSpec = struct {
    start: usize,
    end: usize,
    overlap: usize,
    redo: usize,
    full_context: bool,
    final: bool,

    pub fn frames(self: WindowSpec) usize {
        return self.end - self.start;
    }

    pub fn locked(self: WindowSpec) usize {
        return self.overlap - self.redo;
    }

    pub fn modelFrames(self: WindowSpec) usize {
        const f = self.frames();
        return if (self.full_context) (f + (f % 2)) else common.window_frames;
    }
};

pub const WindowPlan = struct {
    specs: [64]WindowSpec = undefined,
    count: usize = 0,

    pub fn build(total_frames: usize, redo_frames: usize) WindowPlan {
        var out: WindowPlan = .{};
        if (total_frames == 0) return out;
        if (total_frames <= common.window_frames) {
            out.specs[0] = .{
                .start = 0,
                .end = total_frames,
                .overlap = 0,
                .redo = 0,
                .full_context = true,
                .final = true,
            };
            out.count = 1;
            return out;
        }

        // Fixed 768-frame sliding windows (`context = 256`, `hop = 512`).
        var previous: usize = 0;
        while (previous < total_frames) {
            const overlap = @min(previous, common.window_context_frames);
            const start = previous - overlap;
            const end = @min(total_frames, start + common.window_frames);
            const redo = @min(overlap, redo_frames);
            const is_final = (end == total_frames);
            out.specs[out.count] = .{
                .start = start,
                .end = end,
                .overlap = overlap,
                .redo = redo,
                .full_context = false,
                .final = is_final,
            };
            out.count += 1;
            previous = end;
        }
        return out;
    }
};

pub const Engine = struct {
    allocator: Allocator,
    tokenizer: tok_mod.Tokenizer,
    settings: SamplerSettings,

    prompt_plan: qwen35.TowerPlan,
    lyrics_plan: qwen35.TowerPlan,
    backbone_plan: qwen35.TowerPlan,
    extra: ExtraWeights,
    weights_file: st.File,
    weights_buf: metal.MetalBuf,

    scratch: qwen35.TowerScratch,
    io_buf: metal.MetalBuf,

    // Offsets in `io_buf`
    text_cond: Span, // [max_text_rows, 2048] BF16
    text_null: Span, // [max_text_rows, 2048] BF16
    null_in: Span, // [max_lyric_tokens, 1024] BF16
    source_bf16: Span, // [max_model_frames, 128] BF16
    src_feat: Span, // [max_model_frames, 2048] BF16
    music_raw: Span, // [max_model_frames, 512] BF16
    music_feat: Span, // [max_model_frames, 2048] BF16
    patches: Span, // [max_model_frames, 8192] BF16 (cols 2048..8192 hold static features)
    latent_bf16: Span, // [max_model_frames, 128] BF16
    target_feat: Span, // [max_model_frames, 2048] BF16
    proj_in_out: Span, // [max_model_frames, 2048] BF16
    time_in: Span, // [1, 256] BF16
    time_mid: Span, // [1, 2048] BF16
    time_act: Span, // [1, 2048] BF16
    ones_bf16: Span, // [1, 2048] BF16 (1.0f)
    time_emb: Span, // [1, 2048] BF16
    proj_out_w_t: Span, // [2048, 2048] BF16 (`model.proj_out.weight` transposed from ConvTranspose1d `[in, out, 1]` to `[out, in]`)
    proj_out: Span, // [max_model_frames, 2048] BF16
    vel_cond: Span, // [max_model_frames, 128] BF16
    vel_uncond: Span, // [max_model_frames, 128] BF16

    pub fn load(allocator: Allocator, io: std.Io, ctx: metal.MetalCtx, model_root: []const u8) !*Engine {
        const dit_dir = try std.fs.path.join(allocator, &.{ model_root, "dit" });
        defer allocator.free(dit_dir);

        const cfg_path = try std.fs.path.join(allocator, &.{ dit_dir, "config.json" });
        defer allocator.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(256 << 10));
        defer allocator.free(cfg_bytes);
        const parsed = try std.json.parseFromSlice(DitConfigJson, allocator, cfg_bytes, .{ .ignore_unknown_fields = true });
        defer parsed.deinit();
        if (parsed.value.patch_size != 1) return error.UnsupportedDitPatchSize;

        const s_json = parsed.value.sampler;
        const settings: SamplerSettings = .{
            .num_steps = 15,
            .cfg_scale = s_json.cfg_scale,
            .guidance_mode_cfg = std.mem.eql(u8, s_json.guidance_mode, "cfg"),
            .shift = s_json.shift,
            .apg_momentum = s_json.apg_momentum,
            .apg_eta = s_json.apg_eta,
            .apg_norm_threshold = s_json.apg_norm_threshold,
            .cfg_interval_start = s_json.cfg_interval_start,
            .cfg_interval_end = s_json.cfg_interval_end,
        };

        const tok_path = try std.fs.path.join(allocator, &.{ dit_dir, "tokenizer", "tokenizer.json" });
        defer allocator.free(tok_path);
        var tokenizer = try tok_mod.Tokenizer.initFromFile(allocator, tok_path);
        errdefer tokenizer.deinit();

        const st_path = try std.fs.path.join(allocator, &.{ dit_dir, "weights.safetensors" });
        defer allocator.free(st_path);
        var file = try st.File.open(allocator, st_path);
        errdefer file.deinit();

        const prompt_plan = try qwen35.TowerPlan.fromFile(
            &file,
            qwen35.TowerConfig.text_0_8b,
            "prompt_encoder.transformer.layers.",
            "prompt_encoder.norm.weight",
            "prompt_encoder.embed_tokens.weight",
        );
        const lyrics_plan = try qwen35.TowerPlan.fromFile(
            &file,
            qwen35.TowerConfig.text_0_8b,
            "lyrics_encoder.transformer.layers.",
            "lyrics_encoder.norm.weight",
            "lyrics_encoder.embed_tokens.weight",
        );
        const backbone_plan = try qwen35.TowerPlan.fromFile(
            &file,
            qwen35.TowerConfig.dit_2b,
            "model.transformer.layers.",
            "model.final_norm.weight",
            null,
        );

        const extra: ExtraWeights = .{
            .prompt_proj_w = common.weightSpan(&file, try common.checkTensor(&file, "model.prompt_proj.weight", .BF16, &.{ 2048, 1024 })),
            .prompt_proj_b = common.weightSpan(&file, try common.checkTensor(&file, "model.prompt_proj.bias", .BF16, &.{2048})),
            .lyric_proj_w = common.weightSpan(&file, try common.checkTensor(&file, "model.lyric_proj.weight", .BF16, &.{ 2048, 1024 })),
            .lyric_proj_b = common.weightSpan(&file, try common.checkTensor(&file, "model.lyric_proj.bias", .BF16, &.{2048})),
            .null_vocal = common.weightSpan(&file, try common.checkTensor(&file, "model.vocal_ref_encoder.null_token", .BF16, &.{ 1, 1, 2048 })),
            .prompt_null = common.weightSpan(&file, try common.checkTensor(&file, "prompt_null_emb", .BF16, &.{ 1, 1024 })),
            .lyrics_null = common.weightSpan(&file, try common.checkTensor(&file, "lyrics_null_emb", .BF16, &.{ 1, 1024 })),
            .t_mlp0_w = common.weightSpan(&file, try common.checkTensor(&file, "model.t_embed.mlp.0.weight", .BF16, &.{ 2048, 256 })),
            .t_mlp0_b = common.weightSpan(&file, try common.checkTensor(&file, "model.t_embed.mlp.0.bias", .BF16, &.{2048})),
            .t_mlp2_w = common.weightSpan(&file, try common.checkTensor(&file, "model.t_embed.mlp.2.weight", .BF16, &.{ 2048, 2048 })),
            .t_mlp2_b = common.weightSpan(&file, try common.checkTensor(&file, "model.t_embed.mlp.2.bias", .BF16, &.{2048})),
            .target_proj_w = common.weightSpan(&file, try common.checkTensor(&file, "model.target_proj.weight", .BF16, &.{ 2048, 128 })),
            .target_proj_b = common.weightSpan(&file, try common.checkTensor(&file, "model.target_proj.bias", .BF16, &.{2048})),
            .src_proj_w = common.weightSpan(&file, try common.checkTensor(&file, "model.src_proj.weight", .BF16, &.{ 2048, 128 })),
            .src_proj_b = common.weightSpan(&file, try common.checkTensor(&file, "model.src_proj.bias", .BF16, &.{2048})),
            .proj_in_w = common.weightSpan(&file, try common.checkTensor(&file, "model.proj_in.weight", .BF16, &.{ 2048, 8192, 1 })),
            .proj_in_b = common.weightSpan(&file, try common.checkTensor(&file, "model.proj_in.bias", .BF16, &.{2048})),
            .proj_out_w = common.weightSpan(&file, try common.checkTensor(&file, "model.proj_out.weight", .BF16, &.{ 2048, 2048, 1 })),
            .proj_out_b = common.weightSpan(&file, try common.checkTensor(&file, "model.proj_out.bias", .BF16, &.{2048})),
            .flow_head_w = common.weightSpan(&file, try common.checkTensor(&file, "model.flow_head.weight", .BF16, &.{ 128, 2048 })),
            .flow_head_b = common.weightSpan(&file, try common.checkTensor(&file, "model.flow_head.bias", .BF16, &.{128})),
            .mask_embed = common.weightSpan(&file, try common.checkTensor(&file, "model.embeddings.mask_embed.weight", .BF16, &.{ 2, 2048 })),
            .time_embed = common.weightSpan(&file, try common.checkTensor(&file, "model.embeddings.time_embed.weight", .BF16, &.{ 4096, 2048 })),
            .music_embed = common.weightSpan(&file, try common.checkTensor(&file, "model.embeddings.ace_music_token_embed.weight", .BF16, &.{ 32768, 512 })),
            .music_proj_w = common.weightSpan(&file, try common.checkTensor(&file, "model.embeddings.ace_music_token_proj.weight", .BF16, &.{ 2048, 512 })),
            .silence_f32 = common.weightSpan(&file, try common.checkTensor(&file, "silence_latents", .F32, &.{ 1, silence_latent_rows, 128 })),
        };

        var weights_buf = try common.wrapWeights(ctx, &file);
        errdefer weights_buf.deinit();

        var scratch = try qwen35.TowerScratch.init(ctx, max_seq_rows, 2048, 6144);
        errdefer scratch.deinit();

        var ib: common.ArenaBuilder = .{};
        const text_cond = ib.reserveTyped(u16, @as(usize, max_text_rows) * 2048);
        const text_null = ib.reserveTyped(u16, @as(usize, max_text_rows) * 2048);
        const null_in = ib.reserveTyped(u16, @as(usize, max_lyric_tokens) * 1024);
        const source_bf16 = ib.reserveTyped(u16, @as(usize, max_model_frames) * 128);
        const src_feat = ib.reserveTyped(u16, @as(usize, max_model_frames) * 2048);
        const music_raw = ib.reserveTyped(u16, @as(usize, max_model_frames) * 512);
        const music_feat = ib.reserveTyped(u16, @as(usize, max_model_frames) * 2048);
        const patches = ib.reserveTyped(u16, @as(usize, max_model_frames) * 8192);
        const latent_bf16 = ib.reserveTyped(u16, @as(usize, max_model_frames) * 128);
        const target_feat = ib.reserveTyped(u16, @as(usize, max_model_frames) * 2048);
        const proj_in_out = ib.reserveTyped(u16, @as(usize, max_model_frames) * 2048);
        const time_in = ib.reserveTyped(u16, 256);
        const time_mid = ib.reserveTyped(u16, 2048);
        const time_act = ib.reserveTyped(u16, 2048);
        const ones_bf16 = ib.reserveTyped(u16, 2048);
        const time_emb = ib.reserveTyped(u16, 2048);
        const proj_out_w_t = ib.reserveTyped(u16, 2048 * 2048);
        const proj_out = ib.reserveTyped(u16, @as(usize, max_model_frames) * 2048);
        const vel_cond = ib.reserveTyped(u16, @as(usize, max_model_frames) * 128);
        const vel_uncond = ib.reserveTyped(u16, @as(usize, max_model_frames) * 128);

        var io_buf = try ib.alloc(ctx);
        errdefer io_buf.deinit();

        const ones_slice = std.mem.bytesAsSlice(u16, io_buf.bytes()[ones_bf16.offset..][0 .. 2048 * 2]);
        @memset(ones_slice, gemm.bf16Bits(1.0));

        // `model.proj_out` is a PyTorch `nn.ConvTranspose1d(2048, 2048, 1)` stored as `[in=2048, out=2048, 1]`
        // (`mx.addmm(bias, hidden, weight[..., 0])` without `.T` in `dit.py:302`), whereas `kernels.linearBf16`
        // computes `A @ B^T + bias`. Transpose `[in, out]` -> `[out, in]` once at load time.
        {
            const raw_bytes = weights_buf.bytes()[extra.proj_out_w.offset..][0 .. 2048 * 2048 * @sizeOf(u16)];
            const dst_slice = std.mem.bytesAsSlice(u16, io_buf.bytes()[proj_out_w_t.offset..][0 .. 2048 * 2048 * @sizeOf(u16)]);
            const tile: usize = 32;
            var in_tile: usize = 0;
            while (in_tile < 2048) : (in_tile += tile) {
                var out_tile: usize = 0;
                while (out_tile < 2048) : (out_tile += tile) {
                    for (in_tile..in_tile + tile) |in_c| {
                        const row_off = (in_c * 2048 + out_tile) * 2;
                        for (0..tile) |do| {
                            const out_c = out_tile + do;
                            dst_slice[out_c * 2048 + in_c] = std.mem.readInt(u16, raw_bytes[row_off + do * 2 ..][0..2], .little);
                        }
                    }
                }
            }
        }

        const self = try allocator.create(Engine);
        self.* = .{
            .allocator = allocator,
            .tokenizer = tokenizer,
            .settings = settings,
            .prompt_plan = prompt_plan,
            .lyrics_plan = lyrics_plan,
            .backbone_plan = backbone_plan,
            .extra = extra,
            .weights_file = file,
            .weights_buf = weights_buf,
            .scratch = scratch,
            .io_buf = io_buf,
            .text_cond = text_cond,
            .text_null = text_null,
            .null_in = null_in,
            .source_bf16 = source_bf16,
            .src_feat = src_feat,
            .music_raw = music_raw,
            .music_feat = music_feat,
            .patches = patches,
            .latent_bf16 = latent_bf16,
            .target_feat = target_feat,
            .proj_in_out = proj_in_out,
            .time_in = time_in,
            .time_mid = time_mid,
            .time_act = time_act,
            .ones_bf16 = ones_bf16,
            .time_emb = time_emb,
            .proj_out_w_t = proj_out_w_t,
            .proj_out = proj_out,
            .vel_cond = vel_cond,
            .vel_uncond = vel_uncond,
        };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const alloc = self.allocator;
        self.io_buf.deinit();
        self.scratch.deinit();
        self.weights_buf.deinit();
        self.weights_file.deinit();
        self.tokenizer.deinit();
        alloc.destroy(self);
    }

    pub fn residentBytes(self: *const Engine) u64 {
        return self.weights_buf.len() + self.scratch.buf.len() + self.io_buf.len() + self.tokenizer.raw_pool.len;
    }

    /// Encodes `cond` through `prompt_encoder` and `lyrics_encoder`, projecting both + `null_token`
    /// into `text_cond` (and `text_null` when `need_null` is true).
    pub fn prepareCondition(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        cond: Condition,
        need_null: bool,
        gpu_ms_out: *f64,
    ) !PreparedCondition {
        var fmt_cond = try formatCondition(self.allocator, cond);
        defer fmt_cond.deinit(self.allocator);

        const prompt_ids_full = try self.tokenizer.encodeAlloc(self.allocator, fmt_cond.prompt_text);
        defer self.allocator.free(prompt_ids_full);
        const lyric_ids_full = try self.tokenizer.encodeAlloc(self.allocator, fmt_cond.lyric_text);
        defer self.allocator.free(lyric_ids_full);

        const p_len: u32 = @intCast(@min(prompt_ids_full.len, max_prompt_tokens));
        const l_len: u32 = @intCast(@min(lyric_ids_full.len, max_lyric_tokens));
        if (p_len == 0 or l_len == 0) return error.EmptyDitCondition;

        // 1. Prompt encoder -> `text_cond[0 .. p_len]`
        {
            const ids_dst = std.mem.bytesAsSlice(u32, self.scratch.buf.bytes()[self.scratch.ids.offset..][0 .. p_len * @sizeOf(u32)]);
            @memcpy(ids_dst, prompt_ids_full[0..p_len]);

            try ctx.begin(false);
            errdefer ctx.discard();
            try qwen35.encodeForward(ctx, kernels, &self.weights_buf, &self.prompt_plan, &self.scratch, .{
                .n_tokens = p_len,
                .embed_ids = true,
            });
            try kernels.linearBf16(
                ctx,
                p_len,
                2048,
                1024,
                self.scratch.norm_bf16.slice(&self.scratch.buf),
                self.extra.prompt_proj_w.slice(&self.weights_buf),
                .{
                    .buf = &self.io_buf,
                    .offset = self.text_cond.offset,
                    .byte_len = @as(usize, p_len) * 2048 * @sizeOf(u16),
                },
                self.extra.prompt_proj_b.slice(&self.weights_buf),
                false,
                false,
            );
            gpu_ms_out.* += try ctx.commitWait();
        }

        // 2. Lyrics encoder -> `text_cond[p_len .. p_len + l_len]`
        const l_byte_off = @as(usize, p_len) * 2048 * @sizeOf(u16);
        {
            const ids_dst = std.mem.bytesAsSlice(u32, self.scratch.buf.bytes()[self.scratch.ids.offset..][0 .. l_len * @sizeOf(u32)]);
            @memcpy(ids_dst, lyric_ids_full[0..l_len]);

            try ctx.begin(false);
            errdefer ctx.discard();
            try qwen35.encodeForward(ctx, kernels, &self.weights_buf, &self.lyrics_plan, &self.scratch, .{
                .n_tokens = l_len,
                .embed_ids = true,
            });
            try kernels.linearBf16(
                ctx,
                l_len,
                2048,
                1024,
                self.scratch.norm_bf16.slice(&self.scratch.buf),
                self.extra.lyric_proj_w.slice(&self.weights_buf),
                .{
                    .buf = &self.io_buf,
                    .offset = self.text_cond.offset + l_byte_off,
                    .byte_len = @as(usize, l_len) * 2048 * @sizeOf(u16),
                },
                self.extra.lyric_proj_b.slice(&self.weights_buf),
                false,
                false,
            );
            gpu_ms_out.* += try ctx.commitWait();
        }

        // 3. Append `vocal_ref_encoder.null_token` at row `p_len + l_len`.
        const vocal_off = @as(usize, p_len + l_len) * 2048 * @sizeOf(u16);
        const null_vocal_bytes = self.weights_buf.bytes()[self.extra.null_vocal.offset..][0 .. 2048 * @sizeOf(u16)];
        @memcpy(self.io_buf.bytes()[self.text_cond.offset + vocal_off ..][0 .. 2048 * @sizeOf(u16)], null_vocal_bytes);

        if (need_null) {
            const p_null_row = self.weights_buf.bytes()[self.extra.prompt_null.offset..][0 .. 1024 * @sizeOf(u16)];
            for (0..p_len) |r| {
                @memcpy(self.io_buf.bytes()[self.null_in.offset + r * 1024 * 2 ..][0 .. 1024 * 2], p_null_row);
            }
            try ctx.begin(false);
            errdefer ctx.discard();
            try kernels.linearBf16(
                ctx,
                p_len,
                2048,
                1024,
                .{ .buf = &self.io_buf, .offset = self.null_in.offset, .byte_len = @as(usize, p_len) * 1024 * 2 },
                self.extra.prompt_proj_w.slice(&self.weights_buf),
                .{ .buf = &self.io_buf, .offset = self.text_null.offset, .byte_len = @as(usize, p_len) * 2048 * 2 },
                self.extra.prompt_proj_b.slice(&self.weights_buf),
                false,
                false,
            );
            gpu_ms_out.* += try ctx.commitWait();

            const l_null_row = self.weights_buf.bytes()[self.extra.lyrics_null.offset..][0 .. 1024 * @sizeOf(u16)];
            for (0..l_len) |r| {
                @memcpy(self.io_buf.bytes()[self.null_in.offset + r * 1024 * 2 ..][0 .. 1024 * 2], l_null_row);
            }
            try ctx.begin(false);
            errdefer ctx.discard();
            try kernels.linearBf16(
                ctx,
                l_len,
                2048,
                1024,
                .{ .buf = &self.io_buf, .offset = self.null_in.offset, .byte_len = @as(usize, l_len) * 1024 * 2 },
                self.extra.lyric_proj_w.slice(&self.weights_buf),
                .{ .buf = &self.io_buf, .offset = self.text_null.offset + l_byte_off, .byte_len = @as(usize, l_len) * 2048 * 2 },
                self.extra.lyric_proj_b.slice(&self.weights_buf),
                false,
                false,
            );
            gpu_ms_out.* += try ctx.commitWait();

            @memcpy(self.io_buf.bytes()[self.text_null.offset + vocal_off ..][0 .. 2048 * 2], null_vocal_bytes);
        }

        return .{
            .prompt_len = p_len,
            .lyric_len = l_len,
            .text_len = p_len + l_len + 1,
        };
    }

    /// Prepares window-invariant `patches[:, 2048..8192]` (static source/mask/time features),
    /// `music_feat [model_frames, 2048]`, and initial `noise [model_frames, 128]` FP32.
    pub fn prepareWindow(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        window_codes: []const u16,
        spec: WindowSpec,
        seed: u64,
        noise_out: []f32,
        gpu_ms_out: *f64,
    ) !void {
        const frames = spec.frames();
        const model_frames = spec.modelFrames();
        std.debug.assert(window_codes.len == frames);
        std.debug.assert(frames > 0 and model_frames <= max_model_frames);
        std.debug.assert(noise_out.len == model_frames * 128);

        const silence = std.mem.bytesAsSlice(f32, self.weights_buf.bytes()[self.extra.silence_f32.offset..][0..self.extra.silence_f32.byte_len]);
        const src_bf16 = std.mem.bytesAsSlice(u16, self.io_buf.bytes()[self.source_bf16.offset..][0 .. model_frames * 128 * 2]);
        for (0..model_frames) |r| {
            const sil_row = silence[(r % silence_latent_rows) * 128 ..][0..128];
            for (0..128) |c| {
                src_bf16[r * 128 + c] = gemm.bf16Bits(sil_row[c]);
            }
        }

        // Gather raw 512-dim music token embeddings (`codes` repeats last token on padded rows).
        const mus_table = std.mem.bytesAsSlice(u16, self.weights_buf.bytes()[self.extra.music_embed.offset..][0..self.extra.music_embed.byte_len]);
        const mus_raw = std.mem.bytesAsSlice(u16, self.io_buf.bytes()[self.music_raw.offset..][0 .. model_frames * 512 * 2]);
        for (0..model_frames) |r| {
            const code: usize = if (r < frames) window_codes[r] else window_codes[frames - 1];
            @memcpy(mus_raw[r * 512 ..][0..512], mus_table[code * 512 ..][0..512]);
        }

        const mf_u32: u32 = @intCast(model_frames);
        try ctx.begin(false);
        errdefer ctx.discard();
        try kernels.linearBf16(
            ctx,
            mf_u32,
            2048,
            128,
            self.source_bf16.slice(&self.io_buf),
            self.extra.src_proj_w.slice(&self.weights_buf),
            self.src_feat.slice(&self.io_buf),
            self.extra.src_proj_b.slice(&self.weights_buf),
            false,
            false,
        );
        try kernels.linearBf16(
            ctx,
            mf_u32,
            2048,
            512,
            self.music_raw.slice(&self.io_buf),
            self.extra.music_proj_w.slice(&self.weights_buf),
            self.music_feat.slice(&self.io_buf),
            null,
            false,
            false,
        );
        gpu_ms_out.* += try ctx.commitWait();

        // Populate `patches[r, 2048..8192] = concat(src_feat[r], mask_embed[mask_id], time_embed[mark])`.
        const src_f = std.mem.bytesAsSlice(u16, self.io_buf.bytes()[self.src_feat.offset..][0 .. model_frames * 2048 * 2]);
        const mask_t = std.mem.bytesAsSlice(u16, self.weights_buf.bytes()[self.extra.mask_embed.offset..][0 .. 2 * 2048 * 2]);
        const time_t = std.mem.bytesAsSlice(u16, self.weights_buf.bytes()[self.extra.time_embed.offset..][0 .. 4096 * 2048 * 2]);
        const patches_dst = std.mem.bytesAsSlice(u16, self.io_buf.bytes()[self.patches.offset..][0 .. model_frames * 8192 * 2]);

        for (0..model_frames) |r| {
            const mask_id: usize = if (spec.full_context) @intFromBool(r < frames) else 1;
            const mark_id: usize = if (r % 5 == 0) @min(r / 5 + 1, 4095) else 0;
            const dst_row = patches_dst[r * 8192 ..][0..8192];
            @memcpy(dst_row[2048..4096], src_f[r * 2048 ..][0..2048]);
            @memcpy(dst_row[4096..6144], mask_t[mask_id * 2048 ..][0..2048]);
            @memcpy(dst_row[6144..8192], time_t[mark_id * 2048 ..][0..2048]);
        }

        // Seeded Threefry2x32-20 noise matching `dit.py` lines 360-369.
        if (spec.full_context) {
            common.mlxSeededNormal(noise_out[0 .. frames * 128], seed);
            if (model_frames > frames) {
                const sil_pad = silence[(frames % silence_latent_rows) * 128 ..][0..128];
                @memcpy(noise_out[frames * 128 .. model_frames * 128], sil_pad);
            }
        } else {
            common.mlxSeededNormal(noise_out[0 .. model_frames * 128], seed);
        }
    }

    /// Evaluates one DiT NFE step (`velocity(x, time, step, midpoint)`) into `vel_out [model_frames * 128]`.
    pub fn evaluateVelocity(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        prepared: PreparedCondition,
        spec: WindowSpec,
        state_in: []const f32,
        noise: []const f32,
        reference: []const f32,
        time_val: f32,
        step_idx: u32,
        total_steps: u32,
        is_midpoint: bool,
        cfg_scale: f32,
        apg_threshold_override: ?f32,
        momentum_inout: []f32, // [model_frames * 128]
        vel_out: []f32, // [model_frames * 128]
        gpu_ms_out: *f64,
    ) !void {
        const frames = spec.frames();
        const model_frames = spec.modelFrames();
        const locked = spec.locked();

        // Write `latent_bf16` with locked prefix `(1 - t) * reference[:locked] + t * noise[:locked]`.
        const lat_bf16 = std.mem.bytesAsSlice(u16, self.io_buf.bytes()[self.latent_bf16.offset..][0 .. model_frames * 128 * 2]);
        const one_minus_t = 1.0 - time_val;
        for (0..locked * 128) |i| {
            lat_bf16[i] = gemm.bf16Bits(one_minus_t * reference[i] + time_val * noise[i]);
        }
        for (locked * 128..model_frames * 128) |i| {
            lat_bf16[i] = gemm.bf16Bits(state_in[i]);
        }

        // Sinusoidal time embedding input `[cos(theta), sin(theta)]` in BF16.
        const t_in = std.mem.bytesAsSlice(u16, self.io_buf.bytes()[self.time_in.offset..][0 .. 256 * 2]);
        const log_10000: f32 = @log(@as(f32, 10_000.0));
        for (0..128) |i| {
            const freq = @exp(-log_10000 * @as(f32, @floatFromInt(i)) / 128.0);
            const theta = time_val * freq;
            t_in[i] = gemm.bf16Bits(@cos(theta));
            t_in[128 + i] = gemm.bf16Bits(@sin(theta));
        }

        try self.runBackbonePass(ctx, kernels, prepared, spec, false, self.vel_cond, gpu_ms_out);

        const step_frac: f32 = @as(f32, @floatFromInt(step_idx)) / @as(f32, @floatFromInt(@max(total_steps, 1)));
        const use_cfg = cfg_scale > 1.0 and
            step_frac >= self.settings.cfg_interval_start and
            step_frac < self.settings.cfg_interval_end;

        const cond_bf16 = std.mem.bytesAsSlice(u16, self.io_buf.bytes()[self.vel_cond.offset..][0 .. model_frames * 128 * 2]);
        if (!use_cfg) {
            for (0..frames * 128) |i| vel_out[i] = gemm.bf16Float(cond_bf16[i]);
            @memset(vel_out[frames * 128 .. model_frames * 128], 0);
            return;
        }

        try self.runBackbonePass(ctx, kernels, prepared, spec, true, self.vel_uncond, gpu_ms_out);
        const uncond_bf16 = std.mem.bytesAsSlice(u16, self.io_buf.bytes()[self.vel_uncond.offset..][0 .. model_frames * 128 * 2]);

        if (self.settings.guidance_mode_cfg) {
            for (0..frames * 128) |i| {
                const c = gemm.bf16Float(cond_bf16[i]);
                const u = gemm.bf16Float(uncond_bf16[i]);
                vel_out[i] = gemm.bf16Float(gemm.bf16Bits(u + cfg_scale * (c - u)));
            }
            @memset(vel_out[frames * 128 .. model_frames * 128], 0);
            return;
        }

        // APG (`_apg` in `dit.py` lines 187-199): column-wise norms across valid time frames `0..frames`.
        const mom_factor = self.settings.apg_momentum;
        const eta = self.settings.apg_eta;
        const threshold = apg_threshold_override orelse self.settings.apg_norm_threshold;

        // First compute `delta[r, c] = bf16((cond - uncond) + mom_factor * previous)` for `r < frames`.
        for (0..frames) |r| {
            for (0..128) |c| {
                const idx = r * 128 + c;
                const cv = gemm.bf16Float(cond_bf16[idx]);
                const uv = gemm.bf16Float(uncond_bf16[idx]);
                const pv = momentum_inout[idx];
                const d_bf = gemm.bf16Float(gemm.bf16Bits((cv - uv) + mom_factor * pv));
                vel_out[idx] = d_bf; // temporarily holds `delta`
            }
        }
        @memset(vel_out[frames * 128 .. model_frames * 128], 0);

        for (0..128) |c| {
            var delta_sq: f32 = 0.0;
            var dir_sq: f32 = 0.0;
            for (0..frames) |r| {
                const idx = r * 128 + c;
                const dv = vel_out[idx];
                const cv = gemm.bf16Float(cond_bf16[idx]);
                delta_sq = @mulAdd(f32, dv, dv, delta_sq);
                dir_sq = @mulAdd(f32, cv, cv, dir_sq);
            }
            var factor: f32 = 1.0;
            if (threshold > 0.0) {
                const norm_bf = gemm.bf16Float(gemm.bf16Bits(@sqrt(delta_sq)));
                const thr_bf = gemm.bf16Float(gemm.bf16Bits(threshold));
                factor = gemm.bf16Float(gemm.bf16Bits(@min(@as(f32, 1.0), thr_bf / @max(norm_bf, 1e-12))));
            }
            const inv_dir = 1.0 / @max(@sqrt(dir_sq), 1e-12);

            var dot_vu: f32 = 0.0;
            for (0..frames) |r| {
                const idx = r * 128 + c;
                const val = gemm.bf16Float(gemm.bf16Bits(vel_out[idx] * factor));
                const unit = gemm.bf16Float(cond_bf16[idx]) * inv_dir;
                dot_vu = @mulAdd(f32, val, unit, dot_vu);
            }

            for (0..frames) |r| {
                const idx = r * 128 + c;
                const delta_val = vel_out[idx];
                if (!is_midpoint) momentum_inout[idx] = delta_val;

                const val = gemm.bf16Float(gemm.bf16Bits(delta_val * factor));
                const cv = gemm.bf16Float(cond_bf16[idx]);
                const parallel = dot_vu * (cv * inv_dir);
                const orth = gemm.bf16Float(gemm.bf16Bits(val - parallel));
                const par_bf = gemm.bf16Float(gemm.bf16Bits(parallel));
                const guided = gemm.bf16Float(gemm.bf16Bits(cv + (cfg_scale - 1.0) * (orth + eta * par_bf)));
                vel_out[idx] = guided;
            }
        }
    }

    fn runBackbonePass(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        prepared: PreparedCondition,
        spec: WindowSpec,
        use_null: bool,
        vel_dst_span: Span,
        gpu_ms_out: *f64,
    ) !void {
        const mf: u32 = @intCast(spec.modelFrames());
        const valid_audio: u32 = @intCast(if (spec.full_context) spec.modelFrames() else spec.frames());
        const text_len = prepared.text_len;
        const audio_start = text_len + 1;
        const total_seq = audio_start + mf;
        const valid_len = audio_start + valid_audio;

        try ctx.begin(false);
        errdefer ctx.discard();

        // 1. Time MLP: `[1, 256] -> Linear(2048) -> SiLU -> Linear(2048)`
        try kernels.linearBf16(
            ctx,
            1,
            2048,
            256,
            self.time_in.slice(&self.io_buf),
            self.extra.t_mlp0_w.slice(&self.weights_buf),
            self.time_mid.slice(&self.io_buf),
            self.extra.t_mlp0_b.slice(&self.weights_buf),
            false,
            false,
        );
        self.time_mid.slice(&self.io_buf).setOn(ctx, 0);
        self.ones_bf16.slice(&self.io_buf).setOn(ctx, 1);
        self.time_act.slice(&self.io_buf).setOn(ctx, 2);
        const ep: abi.AMAceElemParams = .{ .count = 2048 };
        ctx.setBytes(std.mem.asBytes(&ep), 3);
        ctx.dispatchThreadgroups(kernels.swiglu_bf16, .{ 2048 / 256, 1, 1 }, .{ 256, 1, 1 });

        try kernels.linearBf16(
            ctx,
            1,
            2048,
            2048,
            self.time_act.slice(&self.io_buf),
            self.extra.t_mlp2_w.slice(&self.weights_buf),
            self.time_emb.slice(&self.io_buf),
            self.extra.t_mlp2_b.slice(&self.weights_buf),
            false,
            false,
        );

        // 2. `target_proj(latent_bf16)` -> copy into `patches[:, 0..2048]` -> `proj_in(patches)`
        try kernels.linearBf16(
            ctx,
            mf,
            2048,
            128,
            self.latent_bf16.slice(&self.io_buf),
            self.extra.target_proj_w.slice(&self.weights_buf),
            self.target_feat.slice(&self.io_buf),
            self.extra.target_proj_b.slice(&self.weights_buf),
            false,
            false,
        );

        const seq_p: abi.AMAceDitSeqParams = .{
            .model_frames = mf,
            .text_len = text_len,
            .d_model = 2048,
            .patch_stride = 8192,
        };
        self.target_feat.slice(&self.io_buf).setOn(ctx, 0);
        self.patches.slice(&self.io_buf).setOn(ctx, 1);
        ctx.setBytes(std.mem.asBytes(&seq_p), 2);
        const copy_total = mf * 2048;
        ctx.dispatchThreadgroups(kernels.dit_copy_target_bf16, .{ (copy_total + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try kernels.linearBf16(
            ctx,
            mf,
            2048,
            8192,
            self.patches.slice(&self.io_buf),
            self.extra.proj_in_w.slice(&self.weights_buf),
            self.proj_in_out.slice(&self.io_buf),
            self.extra.proj_in_b.slice(&self.weights_buf),
            false,
            false,
        );

        // 3. Assemble `[text, time_emb, proj_in + music]` into `scratch.x_f32 [total_seq, 2048]`
        const text_span = if (use_null) self.text_null else self.text_cond;
        text_span.slice(&self.io_buf).setOn(ctx, 0);
        self.time_emb.slice(&self.io_buf).setOn(ctx, 1);
        self.proj_in_out.slice(&self.io_buf).setOn(ctx, 2);
        self.music_feat.slice(&self.io_buf).setOn(ctx, 3);
        self.scratch.x_f32.slice(&self.scratch.buf).setOn(ctx, 4);
        ctx.setBytes(std.mem.asBytes(&seq_p), 5);
        const seq_total = total_seq * 2048;
        ctx.dispatchThreadgroups(kernels.dit_assemble_seq_f32, .{ (seq_total + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        // 4. Bidirectional 24-layer Qwen3.5 DiT backbone + 6-layer Refiner
        try qwen35.encodeForward(ctx, kernels, &self.weights_buf, &self.backbone_plan, &self.scratch, .{
            .n_tokens = total_seq,
            .valid_len = valid_len,
            .audio_start = audio_start,
            .embed_ids = false,
            .cache = null,
        });

        // 5. `proj_out(hidden[audio_start..])` -> `flow_head` -> `vel_dst_span`
        const audio_hidden: metal.BufferSlice = .{
            .buf = &self.scratch.buf,
            .offset = self.scratch.norm_bf16.offset + @as(usize, audio_start) * 2048 * @sizeOf(u16),
            .byte_len = @as(usize, mf) * 2048 * @sizeOf(u16),
        };
        try kernels.linearBf16(
            ctx,
            mf,
            2048,
            2048,
            audio_hidden,
            self.proj_out_w_t.slice(&self.io_buf),
            self.proj_out.slice(&self.io_buf),
            self.extra.proj_out_b.slice(&self.weights_buf),
            false,
            false,
        );
        try kernels.linearBf16(
            ctx,
            mf,
            128,
            2048,
            self.proj_out.slice(&self.io_buf),
            self.extra.flow_head_w.slice(&self.weights_buf),
            vel_dst_span.slice(&self.io_buf),
            self.extra.flow_head_b.slice(&self.weights_buf),
            false,
            false,
        );

        gpu_ms_out.* += try ctx.commitWait();
    }

    /// Applies `dit.py` lines 407-417 locked/redo latent splice into `window_out [spec.frames() * 128]`.
    pub fn finalizeWindowLatent(
        spec: WindowSpec,
        solved_state: []const f32,
        reference: []const f32,
        window_out: []f32,
    ) void {
        const frames = spec.frames();
        const overlap = spec.overlap;
        const redo = spec.redo;
        const locked = spec.locked();
        std.debug.assert(reference.len == overlap * 128);
        std.debug.assert(window_out.len == frames * 128);

        if (locked > 0) {
            @memcpy(window_out[0 .. locked * 128], reference[0 .. locked * 128]);
        }
        if (redo > 0) {
            const denom: f32 = if (redo > 1) @floatFromInt(redo - 1) else 1.0;
            for (0..redo) |r| {
                const w: f32 = if (redo > 1) @as(f32, @floatFromInt(r)) / denom else 1.0;
                const one_minus_w = 1.0 - w;
                const row = locked + r;
                for (0..128) |c| {
                    const idx = row * 128 + c;
                    window_out[idx] = reference[idx] * one_minus_w + solved_state[idx] * w;
                }
            }
        }
        if (overlap < frames) {
            @memcpy(window_out[overlap * 128 .. frames * 128], solved_state[overlap * 128 .. frames * 128]);
        }
    }
};
