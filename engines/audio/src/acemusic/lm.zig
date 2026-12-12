//! ACE-Music-V1-Flash Looped Qwen3.5-2B Language Model, 3-Stage Protocol
//! (`plan` -> optional `abc` -> `music` @ 25 Hz), CoT YAML Parser, and Stage-Restricted Sampler.
const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("../metal.zig");
const st = @import("../safetensors.zig");
const common = @import("common.zig");
const qwen35 = @import("qwen35.zig");
const tok_mod = @import("tokenizer.zig");

pub const Stage = enum { plan, abc, music };

pub const StageSampling = struct {
    temperature: f32,
    top_k: u32,
    top_p: f32,
    penalty: f32,
    window: u32,
    max_tokens: u32,

    pub fn defaults(stage: Stage, music_limit: u32) StageSampling {
        return switch (stage) {
            .plan => .{ .temperature = 1.0, .top_k = 30, .top_p = 0.90, .penalty = 1.0, .window = 0, .max_tokens = 1024 },
            .abc => .{ .temperature = 0.7, .top_k = 30, .top_p = 0.90, .penalty = 1.005, .window = 100, .max_tokens = 8192 },
            .music => .{ .temperature = 1.0, .top_k = 100, .top_p = 0.95, .penalty = 1.2, .window = 50, .max_tokens = music_limit },
        };
    }
};

pub const PlanMetadata = struct {
    caption: ?[]u8 = null,
    bpm: ?[]u8 = null,
    keyscale: ?[]u8 = null,
    timesignature: ?[]u8 = null,
    duration_seconds: ?f64 = null,
    language: ?[]u8 = null,

    pub fn deinit(self: *PlanMetadata, allocator: Allocator) void {
        if (self.caption) |s| allocator.free(s);
        if (self.bpm) |s| allocator.free(s);
        if (self.keyscale) |s| allocator.free(s);
        if (self.timesignature) |s| allocator.free(s);
        if (self.language) |s| allocator.free(s);
        self.* = .{};
    }
};

pub const system_prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
pub const cot_retry_seed_stride: u64 = 1_000_003;
pub const prefill_chunk_rows: u32 = 256;
pub const max_lm_ctx: u32 = 24_576;

/// True when `lyrics` is empty or contains only whitespace, `[*]`, and `[Section]` / `[00:12]` tags.
pub fn isInstrumentalLyrics(lyrics: []const u8) bool {
    var lines = std.mem.splitScalar(u8, lyrics, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        if (!isBracketOnlyLine(line)) return false;
    }
    return true;
}

fn isBracketOnlyLine(line: []const u8) bool {
    var i: usize = 0;
    var saw_tag = false;
    while (i < line.len) {
        while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
        if (i >= line.len) break;
        if (line[i] != '[') return false;
        const close = std.mem.indexOfScalarPos(u8, line, i + 1, ']') orelse return false;
        if (close == i + 1) return false;
        saw_tag = true;
        i = close + 1;
    }
    return saw_tag;
}

fn normalizeLyricsAlloc(allocator: Allocator, raw_lyrics: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var first = true;
    var i: usize = 0;
    while (i < raw_lyrics.len) {
        const start = i;
        while (i < raw_lyrics.len and raw_lyrics[i] != '\n' and raw_lyrics[i] != '\r') : (i += 1) {}
        const trimmed = std.mem.trim(u8, raw_lyrics[start..i], " \t");
        if (!first) try out.append(allocator, '\n');
        first = false;
        try out.appendSlice(allocator, trimmed);
        if (i >= raw_lyrics.len) break;
        if (raw_lyrics[i] == '\r' and i + 1 < raw_lyrics.len and raw_lyrics[i + 1] == '\n') {
            i += 2;
        } else {
            i += 1;
        }
    }
    const normalized = try out.toOwnedSlice(allocator);
    if (isInstrumentalLyrics(normalized)) {
        allocator.free(normalized);
        return allocator.dupe(u8, "[Instrumental]");
    }
    return normalized;
}

fn truncateCodepoints(s: []const u8, max_cps: usize) []const u8 {
    var count: usize = 0;
    var i: usize = 0;
    while (i < s.len and count < max_cps) : (count += 1) {
        const seq_len = std.unicode.utf8ByteSequenceLength(s[i]) catch 1;
        if (i + seq_len > s.len) break;
        i += seq_len;
    }
    return s[0..i];
}

pub fn prepareUserPrompt(allocator: Allocator, caption_raw: []const u8, lyrics_raw: []const u8) ![]u8 {
    const caption = std.mem.trim(u8, caption_raw, " \t\r\n");
    if (caption.len == 0) return error.EmptyPrompt;
    const norm_lyrics = try normalizeLyricsAlloc(allocator, lyrics_raw);
    defer allocator.free(norm_lyrics);

    const full = try std.fmt.allocPrint(allocator, "# Caption\n{s}\n\n# Lyric\n{s}\n", .{ caption, norm_lyrics });
    errdefer allocator.free(full);
    const sliced = truncateCodepoints(full, 4096);
    if (sliced.len == full.len) return full;
    const short = try allocator.dupe(u8, sliced);
    allocator.free(full);
    return short;
}

pub fn buildChatPrompt(allocator: Allocator, user_prompt: []const u8, use_abc: bool) ![]u8 {
    return std.fmt.allocPrint(
        allocator,
        "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{s}\n\n# Reference\nnone\nuse_abc: {s}<|im_end|>\n<|im_start|>assistant\n",
        .{ system_prompt, user_prompt, if (use_abc) "true" else "false" },
    );
}

fn stripQuotes(val: []const u8) []const u8 {
    const t = std.mem.trim(u8, val, " \t\r");
    if (t.len >= 2 and ((t[0] == '"' and t[t.len - 1] == '"') or (t[0] == '\'' and t[t.len - 1] == '\''))) {
        return t[1 .. t.len - 1];
    }
    return t;
}

fn isNullish(val: []const u8) bool {
    return val.len == 0 or
        std.ascii.eqlIgnoreCase(val, "n/a") or
        std.ascii.eqlIgnoreCase(val, "none") or
        std.ascii.eqlIgnoreCase(val, "null");
}

/// Parses `<think>...</think>` YAML key-value metadata (`bpm`, `caption`, `duration`, `keyscale`, `language`, `timesignature`).
pub fn parseCotMetadata(allocator: Allocator, cot_text: []const u8) !PlanMetadata {
    const open_tag = "<think>";
    const close_tag = "</think>";
    const start_idx = if (std.mem.indexOf(u8, cot_text, open_tag)) |i| i + open_tag.len else 0;
    const end_idx = std.mem.indexOfPos(u8, cot_text, start_idx, close_tag) orelse return error.UnclosedCotPlan;
    const body = std.mem.trim(u8, cot_text[start_idx..end_idx], " \t\r\n");

    var meta: PlanMetadata = .{};
    errdefer meta.deinit(allocator);

    var cur_key: ?[]const u8 = null;
    var cur_val: std.ArrayList(u8) = .empty;
    defer cur_val.deinit(allocator);

    const commit = struct {
        fn apply(alloc: Allocator, m: *PlanMetadata, key: []const u8, raw_val: []const u8) !void {
            const clean = stripQuotes(raw_val);
            if (isNullish(clean)) return;
            if (std.mem.eql(u8, key, "caption")) {
                if (m.caption) |old| alloc.free(old);
                m.caption = try alloc.dupe(u8, clean);
            } else if (std.mem.eql(u8, key, "bpm")) {
                if (m.bpm) |old| alloc.free(old);
                m.bpm = try alloc.dupe(u8, clean);
            } else if (std.mem.eql(u8, key, "keyscale")) {
                if (m.keyscale) |old| alloc.free(old);
                m.keyscale = try alloc.dupe(u8, clean);
            } else if (std.mem.eql(u8, key, "timesignature")) {
                if (m.timesignature) |old| alloc.free(old);
                m.timesignature = try alloc.dupe(u8, clean);
            } else if (std.mem.eql(u8, key, "language")) {
                if (m.language) |old| alloc.free(old);
                m.language = try alloc.dupe(u8, clean);
            } else if (std.mem.eql(u8, key, "duration")) {
                const d = std.fmt.parseFloat(f64, clean) catch return error.InvalidCotDuration;
                if (!std.math.isFinite(d) or d <= 0) return error.InvalidCotDuration;
                m.duration_seconds = d;
            }
        }
    }.apply;

    var lines = std.mem.splitScalar(u8, body, '\n');
    while (lines.next()) |raw_line| {
        const line_no_cr = std.mem.trimEnd(u8, raw_line, "\r");
        if (std.mem.trim(u8, line_no_cr, " \t").len == 0) continue;

        // Indented continuation line (e.g. wrapped YAML caption)
        if ((line_no_cr[0] == ' ' or line_no_cr[0] == '\t') and cur_key != null) {
            if (cur_val.items.len > 0) try cur_val.append(allocator, ' ');
            try cur_val.appendSlice(allocator, std.mem.trim(u8, line_no_cr, " \t"));
            continue;
        }

        if (cur_key) |k| {
            try commit(allocator, &meta, k, cur_val.items);
            cur_key = null;
            cur_val.clearRetainingCapacity();
        }

        const colon = std.mem.indexOfScalar(u8, line_no_cr, ':') orelse continue;
        const key = std.mem.trim(u8, line_no_cr[0..colon], " \t");
        const val = std.mem.trim(u8, line_no_cr[colon + 1 ..], " \t");
        cur_key = key;
        if (!std.mem.eql(u8, val, ">") and !std.mem.eql(u8, val, "|")) {
            try cur_val.appendSlice(allocator, val);
        }
    }
    if (cur_key) |k| {
        try commit(allocator, &meta, k, cur_val.items);
    }
    return meta;
}

/// Implements `stages.given_plan_prefix`: when the user requested an explicit `duration`,
/// checks whether the generated `<think>...</think>` plan matches `given_duration`, and if
/// missing or different, returns a truncated prefix ending with `duration: <given>\n` for the
/// LM to continue writing `keyscale`, `language`, and `timesignature`.
pub fn givenDurationPlanPrefix(allocator: Allocator, plan_text: []const u8, given_seconds: f64) !?[]u8 {
    var dur_buf: [32]u8 = undefined;
    const given_str = if (@floor(given_seconds) == given_seconds)
        try std.fmt.bufPrint(&dur_buf, "{d}", .{@as(u64, @intFromFloat(given_seconds))})
    else blk: {
        const raw = try std.fmt.bufPrint(&dur_buf, "{d:.4}", .{given_seconds});
        const no_zeros = std.mem.trimEnd(u8, raw, "0");
        break :blk std.mem.trimEnd(u8, no_zeros, ".");
    };

    const close_pos = std.mem.indexOf(u8, plan_text, "</think>") orelse return null;
    const later_keys = [_][]const u8{ "\nkeyscale:", "\nlanguage:", "\ntimesignature:" };

    if (std.mem.indexOf(u8, plan_text[0..close_pos], "\nduration:")) |idx| {
        const line_start = idx + 1;
        const val_start = line_start + "duration:".len;
        const line_end = std.mem.indexOfScalarPos(u8, plan_text[0..close_pos], val_start, '\n') orelse close_pos;
        const written = std.mem.trim(u8, plan_text[val_start..line_end], " \t\r");
        if (std.mem.eql(u8, written, given_str)) return null;
        return try std.fmt.allocPrint(allocator, "{s}duration: {s}\n", .{ plan_text[0..line_start], given_str });
    }

    var cut = close_pos;
    for (later_keys) |lk| {
        if (std.mem.indexOf(u8, plan_text[0..close_pos], lk)) |p| {
            cut = @min(cut, p + 1);
        }
    }
    return try std.fmt.allocPrint(allocator, "{s}duration: {s}\n", .{ plan_text[0..cut], given_str });
}

/// Recovers completed ABC notation up to the last barline after the `K:` header (`completed_abc_prefix`).
pub fn completedAbcPrefix(text: []const u8) []const u8 {
    const k_idx = if (std.mem.startsWith(u8, text, "K:"))
        @as(usize, 0)
    else if (std.mem.indexOf(u8, text, "\nK:")) |p|
        p + 1
    else
        return "";
    const header_nl = std.mem.indexOfScalarPos(u8, text, k_idx, '\n') orelse return "";
    const body_start = header_nl + 1;
    const body = text[body_start..];

    var last_bar_end: ?usize = null;
    var has_note = false;
    var in_quote = false;
    var in_comment = false;
    var at_line_start = true;
    var i: usize = 0;
    while (i < body.len) : (i += 1) {
        const ch = body[i];
        if (ch == '\n') {
            in_comment = false;
            in_quote = false;
            at_line_start = true;
            continue;
        }
        if (in_comment) continue;
        if (at_line_start) {
            if (ch == ' ' or ch == '\t' or ch == '\r') continue;
            at_line_start = false;
            if (((ch >= 'A' and ch <= 'Z') or (ch >= 'a' and ch <= 'z')) and i + 1 < body.len and body[i + 1] == ':') {
                in_comment = true;
                continue;
            }
        }
        if (ch == '%' and !in_quote) {
            in_comment = true;
            continue;
        }
        if (ch == '"') {
            in_quote = !in_quote;
            continue;
        }
        if (in_quote) continue;
        if ((ch >= 'A' and ch <= 'G') or (ch >= 'a' and ch <= 'g') or ch == 'z' or ch == 'Z') {
            has_note = true;
        }
        if (ch == '|') {
            var end = i + 1;
            if (end < body.len and (body[end] == '|' or body[end] == ']' or body[end] == ':')) end += 1;
            if (has_note) last_bar_end = end;
        }
    }
    const bar_end = last_bar_end orelse return "";
    return text[0 .. body_start + bar_end];
}

const LoopConfigJson = struct {
    depth: u32 = 2,
    injection: []const u8 = "orthoinj",
    ortho_eps: f32 = 1e-6,
};

const Candidate = struct {
    id: u32,
    logit: f32,
    prob: f64 = 0,
};

/// A worst-first heap. The repetition penalty can only lower logits, so a
/// block whose raw maximum is below the cutoff can be discarded as a unit.
const TopK = struct {
    items: [1024]Candidate = undefined,
    len: usize = 0,
    limit: usize,
    window: []const u32,
    penalty: f32,

    fn better(a: Candidate, b: Candidate) bool {
        if (a.logit != b.logit) return a.logit > b.logit;
        return a.id < b.id;
    }

    fn sorted(self: *TopK) []Candidate {
        const top = self.items[0..self.len];
        std.mem.sort(Candidate, top, {}, struct {
            fn lessThan(_: void, a: Candidate, b: Candidate) bool {
                return better(a, b);
            }
        }.lessThan);
        return top;
    }

    fn scan(self: *TopK, logits: []const f32, first: u32) !void {
        const lanes = 16;
        var i: usize = 0;
        while (i + lanes <= logits.len) : (i += lanes) {
            const v: @Vector(lanes, f32) = logits[i..][0..lanes].*;
            const bits: @Vector(lanes, u32) = @bitCast(v);
            if (@reduce(.Max, bits & @as(@Vector(lanes, u32), @splat(0x7fffffff))) >= 0x7f800000)
                return error.NonFiniteLmLogit;
            if (self.len == self.limit and @reduce(.Max, v) < self.items[0].logit) continue;
            for (logits[i..][0..lanes], i..) |raw, id| try self.consider(first + @as(u32, @intCast(id)), raw);
        }
        for (logits[i..], i..) |raw, id| try self.consider(first + @as(u32, @intCast(id)), raw);
    }

    fn consider(self: *TopK, id: u32, raw: f32) !void {
        if (!std.math.isFinite(raw)) return error.NonFiniteLmLogit;
        var item = Candidate{ .id = id, .logit = raw };
        if (self.len == self.limit and !better(item, self.items[0])) return;

        if (self.window.len != 0) {
            const n = std.mem.countScalar(u32, self.window, id);
            if (n != 0) {
                const alpha = std.math.pow(f32, self.penalty, @floatFromInt(n));
                item.logit = if (raw < 0) raw * alpha else raw / alpha;
                if (self.len == self.limit and !better(item, self.items[0])) return;
            }
        }

        if (self.len < self.limit) {
            var idx = self.len;
            self.len += 1;
            while (idx > 0) {
                const parent = (idx - 1) / 2;
                if (!better(self.items[parent], item)) break;
                self.items[idx] = self.items[parent];
                idx = parent;
            }
            self.items[idx] = item;
        } else {
            var idx: usize = 0;
            while (2 * idx + 1 < self.len) {
                var child = 2 * idx + 1;
                if (child + 1 < self.len and better(self.items[child], self.items[child + 1])) child += 1;
                if (!better(item, self.items[child])) break;
                self.items[idx] = self.items[child];
                idx = child;
            }
            self.items[idx] = item;
        }
    }
};

fn splitMix64(x_in: u64) f64 {
    var z = x_in +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z = z ^ (z >> 31);
    return @as(f64, @floatFromInt(z >> 11)) * (1.0 / 9007199254740992.0);
}

pub const Engine = struct {
    allocator: Allocator,
    tokenizer: tok_mod.Tokenizer,
    plan: qwen35.TowerPlan,
    weights_file: st.File,
    weights_buf: metal.MetalBuf,
    loop_buf: metal.MetalBuf,
    cache: qwen35.VisitCache,
    scratch: qwen35.TowerScratch,
    logits_buf: metal.MetalBuf, // [vocab_size] FP32

    music_first: u32,
    music_last: u32,
    endoftext_id: u32,
    im_end_id: u32,
    think_end_id: u32,

    pub fn load(allocator: Allocator, io: std.Io, ctx: metal.MetalCtx, model_root: []const u8) !*Engine {
        const lm_dir = try std.fs.path.join(allocator, &.{ model_root, "lm" });
        defer allocator.free(lm_dir);

        const tok_path = try std.fs.path.join(allocator, &.{ lm_dir, "tokenizer.json" });
        defer allocator.free(tok_path);
        var tokenizer = try tok_mod.Tokenizer.initFromFile(allocator, tok_path);
        errdefer tokenizer.deinit();

        const music_first = tokenizer.tokenToId("<|00000|>") orelse return error.MissingMusicTokens;
        const music_last = tokenizer.tokenToId("<|32767|>") orelse return error.MissingMusicTokens;
        if (music_last < music_first or music_last - music_first + 1 != common.music_vocab)
            return error.DiscontiguousMusicTokens;
        const endoftext_id = tokenizer.tokenToId("<|endoftext|>") orelse return error.MissingSpecialToken;
        const im_end_id = tokenizer.tokenToId("<|im_end|>") orelse return error.MissingSpecialToken;
        const think_end_id = tokenizer.tokenToId("</think>") orelse return error.MissingSpecialToken;

        const loop_cfg_path = try std.fs.path.join(allocator, &.{ lm_dir, "loop", "config.json" });
        defer allocator.free(loop_cfg_path);
        const loop_cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, loop_cfg_path, allocator, .limited(64 << 10));
        defer allocator.free(loop_cfg_bytes);
        const parsed_loop = try std.json.parseFromSlice(LoopConfigJson, allocator, loop_cfg_bytes, .{ .ignore_unknown_fields = true });
        defer parsed_loop.deinit();
        const depth = parsed_loop.value.depth;
        if (depth < 1 or depth > 3) return error.UnsupportedLoopDepth;
        const ortho_eps: f32 = if (std.mem.eql(u8, parsed_loop.value.injection, "orthoinj")) parsed_loop.value.ortho_eps else 0.0;

        const st_path = try std.fs.path.join(allocator, &.{ lm_dir, "model.safetensors" });
        defer allocator.free(st_path);
        var lm_file = try st.File.open(allocator, st_path);
        errdefer lm_file.deinit();

        const loop_w_path = try std.fs.path.join(allocator, &.{ lm_dir, "loop", "weights.safetensors" });
        defer allocator.free(loop_w_path);
        var loop_file = try st.File.open(allocator, loop_w_path);
        defer loop_file.deinit();

        const init_st_path = try std.fs.path.join(allocator, &.{ lm_dir, "loop", "initial_state.safetensors" });
        defer allocator.free(init_st_path);
        var opt_init_file: ?st.File = st.File.open(allocator, init_st_path) catch null;
        defer if (opt_init_file) |*f| f.deinit();

        var builder: common.ArenaBuilder = .{};
        var plan = try qwen35.TowerPlan.fromFile(
            &lm_file,
            qwen35.TowerConfig.lm_2b,
            "model.language_model.layers.",
            "model.language_model.norm.weight",
            "model.language_model.embed_tokens.weight",
        );
        plan.reserveLoop(&builder, depth, ortho_eps);

        var weights_buf = try common.wrapWeights(ctx, &lm_file);
        errdefer weights_buf.deinit();
        var loop_buf = try builder.allocUninitialized(ctx);
        errdefer loop_buf.deinit();
        try plan.copyLoopWeights(&loop_buf, &loop_file, if (opt_init_file) |*f| f else null);

        var cache = try qwen35.VisitCache.init(ctx, plan.cfg, depth, max_lm_ctx);
        errdefer cache.deinit();

        var scratch = try qwen35.TowerScratch.init(ctx, prefill_chunk_rows, plan.cfg.d_model, plan.cfg.ff_dim);
        errdefer scratch.deinit();

        var logits_buf = try ctx.allocShared(@as(usize, plan.cfg.vocab_size) * @sizeOf(f32));
        errdefer logits_buf.deinit();

        const self = try allocator.create(Engine);
        self.* = .{
            .allocator = allocator,
            .tokenizer = tokenizer,
            .plan = plan,
            .weights_file = lm_file,
            .weights_buf = weights_buf,
            .loop_buf = loop_buf,
            .cache = cache,
            .scratch = scratch,
            .logits_buf = logits_buf,
            .music_first = music_first,
            .music_last = music_last,
            .endoftext_id = endoftext_id,
            .im_end_id = im_end_id,
            .think_end_id = think_end_id,
        };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const alloc = self.allocator;
        self.logits_buf.deinit();
        self.scratch.deinit();
        self.cache.deinit();
        self.loop_buf.deinit();
        self.weights_buf.deinit();
        self.weights_file.deinit();
        self.tokenizer.deinit();
        alloc.destroy(self);
    }

    pub fn residentBytes(self: *const Engine) u64 {
        return self.weights_buf.len() + self.loop_buf.len() + self.cache.buf.len() + self.scratch.buf.len() +
            self.logits_buf.len() + self.tokenizer.raw_pool.len;
    }

    /// Prefills `tokens[0 .. tokens.len - 1]` through the looped cache, then evaluates the
    /// last token `tokens[tokens.len - 1]` and projects the stage's restricted output head into `logits_buf`.
    pub fn prefillAndScore(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        tokens: []const u32,
        stage: Stage,
        gpu_ms_out: *f64,
    ) !void {
        if (tokens.len == 0) return error.EmptyPromptTokens;
        self.cache.reset();

        var idx: usize = 0;
        const prefix_len = tokens.len - 1;
        while (idx < prefix_len) {
            const chunk: u32 = @intCast(@min(@as(usize, prefill_chunk_rows), prefix_len - idx));
            const dst_ids = std.mem.bytesAsSlice(u32, self.scratch.buf.bytes()[self.scratch.ids.offset..][0 .. chunk * @sizeOf(u32)]);
            @memcpy(dst_ids, tokens[idx .. idx + chunk]);

            try ctx.begin(false);
            errdefer ctx.discard();
            try qwen35.encodeForward(ctx, kernels, &self.weights_buf, &self.plan, &self.scratch, .{
                .n_tokens = chunk,
                .embed_ids = true,
                .cache = &self.cache,
                .loop_buf = &self.loop_buf,
            });
            gpu_ms_out.* += try ctx.commitWait();
            idx += chunk;
        }

        try self.stepAndScore(ctx, kernels, tokens[tokens.len - 1], stage, gpu_ms_out);
    }

    /// Runs one token through all 32 looped visits and computes ONLY the stage-allowed rows
    /// of the tied `embed_tokens` head in a single `MTLCommandBuffer`.
    pub fn stepAndScore(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        token: u32,
        stage: Stage,
        gpu_ms_out: *f64,
    ) !void {
        const dst_ids = std.mem.bytesAsSlice(u32, self.scratch.buf.bytes()[self.scratch.ids.offset..][0..@sizeOf(u32)]);
        dst_ids[0] = token;

        const range = self.headRange(stage);
        const d_model = self.plan.cfg.d_model;
        const emb_span = self.plan.embed_tokens.?;
        const head_slice: metal.BufferSlice = .{
            .buf = &self.weights_buf,
            .offset = emb_span.offset + @as(usize, range.first) * d_model * @sizeOf(u16),
            .byte_len = @as(usize, range.count) * d_model * @sizeOf(u16),
        };
        const out_slice: metal.BufferSlice = .{
            .buf = &self.logits_buf,
            .offset = @as(usize, range.first) * @sizeOf(f32),
            .byte_len = @as(usize, range.count) * @sizeOf(f32),
        };

        try ctx.begin(false);
        errdefer ctx.discard();
        try qwen35.encodeForward(ctx, kernels, &self.weights_buf, &self.plan, &self.scratch, .{
            .n_tokens = 1,
            .embed_ids = true,
            .cache = &self.cache,
            .loop_buf = &self.loop_buf,
        });
        try kernels.linearBf16(
            ctx,
            1,
            range.count,
            d_model,
            self.scratch.norm_bf16.slice(&self.scratch.buf),
            head_slice,
            out_slice,
            null,
            true,
            false,
        );
        gpu_ms_out.* += try ctx.commitWait();
    }

    const HeadRange = struct { first: u32, count: u32 };

    fn headRange(self: *const Engine, stage: Stage) HeadRange {
        // A 4096-byte embedding row preserves the checkpoint tensor alignment.
        return switch (stage) {
            .plan => .{ .first = 0, .count = self.music_first },
            .abc => .{ .first = 0, .count = self.endoftext_id },
            .music => blk: {
                const lo = @min(self.endoftext_id, self.im_end_id);
                break :blk .{ .first = lo, .count = self.music_last + 1 - lo };
            },
        };
    }

    /// Samples next token from `logits_buf` using ACE-Music-V1-Flash's exact stage vocabulary,
    /// window repetition penalty, top-k (lowest-id tie-break), renormalized top-p, and seeded RNG.
    pub fn sampleNext(
        self: *Engine,
        stage: Stage,
        settings: StageSampling,
        stage_history: []const u32,
        seed: u64,
        step: u64,
    ) !u32 {
        const logits = self.logits_buf.asSlice(f32);
        const win = if (settings.penalty > 1.0)
            stage_history[stage_history.len -| settings.window..]
        else
            &.{};
        var heap = TopK{
            .limit = if (settings.temperature <= 0) 1 else @max(settings.top_k, 1),
            .window = win,
            .penalty = settings.penalty,
        };
        if (heap.limit > heap.items.len) return error.InvalidTopK;
        if (stage == .music) {
            // Skip the gap of disallowed special tokens between stops and music.
            const lo = @min(self.endoftext_id, self.im_end_id);
            const hi = @max(self.endoftext_id, self.im_end_id);
            try heap.consider(lo, logits[lo]);
            try heap.consider(hi, logits[hi]);
            try heap.scan(logits[self.music_first .. self.music_last + 1], self.music_first);
        } else {
            try heap.scan(logits[0..self.headRange(stage).count], 0);
        }

        if (heap.len == 0) return error.EmptyVocabulary;
        if (settings.temperature <= 0) return heap.items[0].id;
        const top = heap.sorted();

        const inv_t: f64 = 1.0 / @as(f64, settings.temperature);
        const max_scaled: f64 = @as(f64, top[0].logit) * inv_t;
        var sum_exp: f64 = 0.0;
        for (top) |*c| {
            const p = @exp(@as(f64, c.logit) * inv_t - max_scaled);
            c.prob = p;
            sum_exp += p;
        }

        // Renormalized top-p (`before < top_p * sum_exp`, including crossing token).
        var kept_len: usize = top.len;
        var kept_mass: f64 = sum_exp;
        if (settings.top_p < 1.0) {
            const threshold = @as(f64, settings.top_p) * sum_exp;
            var running: f64 = 0.0;
            for (top, 0..) |c, i| {
                running += c.prob;
                if (running >= threshold) {
                    kept_len = i + 1;
                    kept_mass = running;
                    break;
                }
            }
        }

        const u = splitMix64(seed ^ (step *% 0x9e3779b97f4a7c15)) * kept_mass;
        var acc: f64 = 0.0;
        for (top[0..kept_len]) |c| {
            acc += c.prob;
            if (u <= acc) return c.id;
        }
        return top[kept_len - 1].id;
    }

    pub fn isMusicStop(self: *const Engine, tok: u32) bool {
        return tok == self.endoftext_id or tok == self.im_end_id;
    }
};

test "ACE-Music block top-k preserves penalties, ties and finite checks" {
    const testing = std.testing;
    var logits: [67]f32 = @splat(-10);
    logits[1] = 12;
    logits[2] = -1;
    logits[5] = 3;
    logits[32] = 3;
    logits[33] = 3;
    logits[66] = 6;
    var heap = TopK{ .limit = 3, .window = &.{ 101, 102, 101 }, .penalty = 2 };
    try heap.scan(&logits, 100);
    // The repeated 12 becomes 3. Only the lowest two IDs tied at 3 fit.
    const top = heap.sorted();
    try testing.expectEqual(@as(usize, 3), heap.len);
    try testing.expectEqual(@as(u32, 166), top[0].id);
    try testing.expectEqual(@as(u32, 101), top[1].id);
    try testing.expectEqual(@as(f32, 3), top[1].logit);
    try testing.expectEqual(@as(u32, 105), top[2].id);

    heap.len = 0;
    heap.limit = 1;
    try heap.scan(&.{ -1, -1.5 }, 102);
    try testing.expectEqual(@as(u32, 103), heap.items[0].id);
    logits[26] = std.math.nan(f32);
    try testing.expectError(error.NonFiniteLmLogit, heap.scan(&logits, 100));
    try testing.expectError(error.NonFiniteLmLogit, heap.scan(&.{-std.math.inf(f32)}, 200));
}
