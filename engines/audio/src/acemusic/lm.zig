//! ACE-Music-V1-Flash Looped Qwen3.5-2B Language Model, 3-Stage Protocol
//! (`plan` -> optional `abc` -> `music` @ 25 Hz), CoT YAML Parser, and Stage-Restricted Sampler.
const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("../metal.zig");
const st = @import("../safetensors.zig");
const abi = @import("kernel_abi");
const common = @import("common.zig");
const qwen35 = @import("qwen35.zig");
const drafter_mod = @import("drafter.zig");
const tok_mod = @import("tokenizer.zig");

const Span = common.ArenaBuilder.Span;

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
    pub const default_draft_text: u32 = 7;
    pub const default_draft_music: u32 = 4;

    pub const RoundResult = struct {
        len: usize,
        proposed: u32,
        accepted: u32,
        already_committed_anchor: bool,
    };

    const PendingCommit = struct {
        accepted_step: u32,
        committed_rows: u32,
    };

    const Distribution = struct {
        items: [abi.AM_ACE_TOPK_MAX_K]Candidate = undefined,
        len: usize = 0,

        fn fromSortedLogits(
            vals: []align(1) const f32,
            ids: []align(1) const u32,
            k_len: usize,
            temperature: f32,
            top_p: f32,
        ) Distribution {
            var d: Distribution = .{};
            if (k_len == 0) return d;
            if (temperature <= 0.0 or k_len == 1) {
                d.items[0] = .{ .id = ids[0], .logit = vals[0], .prob = 1.0 };
                d.len = 1;
                return d;
            }

            const inv_t: f64 = 1.0 / @as(f64, temperature);
            const max_scaled: f64 = @as(f64, vals[0]) * inv_t;
            var sum_exp: f64 = 0.0;
            for (0..k_len) |i| {
                const p = @exp(@as(f64, vals[i]) * inv_t - max_scaled);
                d.items[i] = .{ .id = ids[i], .logit = vals[i], .prob = p };
                sum_exp += p;
            }

            var kept_len: usize = k_len;
            var kept_mass: f64 = sum_exp;
            if (top_p < 1.0) {
                const threshold = @as(f64, top_p) * sum_exp;
                var running: f64 = 0.0;
                for (0..k_len) |i| {
                    running += d.items[i].prob;
                    if (running >= threshold) {
                        kept_len = i + 1;
                        kept_mass = running;
                        break;
                    }
                }
            }

            const inv_mass: f64 = if (kept_mass > 0.0) (1.0 / kept_mass) else 0.0;
            for (0..kept_len) |i| {
                d.items[i].prob *= inv_mass;
            }
            d.len = kept_len;
            return d;
        }

        fn probOf(self: *const Distribution, token_id: u32) f64 {
            for (self.items[0..self.len]) |c| {
                if (c.id == token_id) return c.prob;
            }
            return 0.0;
        }

        fn pick(self: *const Distribution, u_unit: f64) u32 {
            var acc: f64 = 0.0;
            for (self.items[0..self.len]) |c| {
                acc += c.prob;
                if (u_unit <= acc) return c.id;
            }
            return self.items[self.len - 1].id;
        }
    };

    allocator: Allocator,
    tokenizer: tok_mod.Tokenizer,
    plan: qwen35.TowerPlan,
    weights_file: st.File,
    weights_buf: metal.MetalBuf,
    loop_buf: metal.MetalBuf,
    q8_weights: qwen35.Q8TowerWeights,
    drafter: ?*drafter_mod.Engine,
    cache: qwen35.VisitCache,
    scratch: qwen35.TowerScratch,
    logits_buf: metal.MetalBuf, // [vocab_size] FP32 (for legacy `stepAndScore`/`sampleNext`)

    // Speculative verify + zero-recompute GDN history + GPU Top-K buffers
    spec_buf: metal.MetalBuf,
    taps_span: Span, // [prefill_chunk_rows, 10240] BF16
    rec_hist_span: Span, // [AM_ACE_MAX_VERIFY, num_gdn_visits, 262144] FP32
    qkv_hist_span: Span, // [num_gdn_visits, AM_ACE_MAX_VERIFY, 6144] BF16
    verify_logits_span: Span, // [AM_ACE_MAX_VERIFY, vocab_size] FP32
    hist_ids_span: Span, // [128] U32
    s1_vals_span: Span, // [AM_ACE_MAX_VERIFY, AM_ACE_TOPK_GROUPS, AM_ACE_TOPK_MAX_K] FP32
    s1_ids_span: Span, // [AM_ACE_MAX_VERIFY, AM_ACE_TOPK_GROUPS, AM_ACE_TOPK_MAX_K] U32
    u_unused_span: Span, // [AM_ACE_MAX_VERIFY] FP32
    p_vals_span: Span, // [AM_ACE_MAX_VERIFY, AM_ACE_TOPK_MAX_K] FP32
    p_ids_span: Span, // [AM_ACE_MAX_VERIFY, AM_ACE_TOPK_MAX_K] U32
    p_kept_span: Span, // [AM_ACE_MAX_VERIFY] U32
    nonfinite_span: Span, // [1] U32

    committed_tokens: std.ArrayList(u32) = .empty,
    pending_commit: ?PendingCommit = null,

    draft_text: u32 = default_draft_text,
    draft_music: u32 = default_draft_music,
    spec_rounds: u64 = 0,
    spec_proposed: u64 = 0,
    spec_accepted: u64 = 0,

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

        var q8_weights = try qwen35.Q8TowerWeights.packFromPlan(ctx, &plan, &weights_buf, &loop_buf, prefill_chunk_rows);
        errdefer q8_weights.deinit();

        const drafter = try drafter_mod.Engine.tryLoad(
            allocator,
            io,
            ctx,
            model_root,
            depth,
            plan.cfg.vocab_size,
            max_lm_ctx,
            prefill_chunk_rows,
        );
        errdefer if (drafter) |d| d.deinit();

        var cache = try qwen35.VisitCache.init(ctx, plan.cfg, depth, max_lm_ctx);
        errdefer cache.deinit();

        var scratch = try qwen35.TowerScratch.init(ctx, prefill_chunk_rows, plan.cfg.d_model, plan.cfg.ff_dim);
        errdefer scratch.deinit();

        var logits_buf = try ctx.allocShared(@as(usize, plan.cfg.vocab_size) * @sizeOf(f32));
        errdefer logits_buf.deinit();

        var sb: common.ArenaBuilder = .{};
        const gdn_visits: usize = cache.num_gdn_visits;
        const gdn_state_elems: usize = @as(usize, plan.cfg.n_v) * plan.cfg.dv * plan.cfg.dk;
        const max_v: usize = abi.AM_ACE_MAX_VERIFY;

        const taps_span = sb.reserveTyped(u16, @as(usize, prefill_chunk_rows) * abi.AM_ACE_NUM_TAPS * plan.cfg.d_model);
        const rec_hist_span = sb.reserveTyped(f32, max_v * gdn_visits * gdn_state_elems);
        const qkv_hist_span = sb.reserveTyped(u16, gdn_visits * max_v * plan.cfg.gdnQkvDim());
        const verify_logits_span = sb.reserveTyped(f32, max_v * plan.cfg.vocab_size);
        const hist_ids_span = sb.reserveTyped(u32, 128);
        const s1_vals_span = sb.reserveTyped(f32, max_v * abi.AM_ACE_TOPK_GROUPS * abi.AM_ACE_TOPK_MAX_K);
        const s1_ids_span = sb.reserveTyped(u32, max_v * abi.AM_ACE_TOPK_GROUPS * abi.AM_ACE_TOPK_MAX_K);
        const u_unused_span = sb.reserveTyped(f32, max_v);
        const p_vals_span = sb.reserveTyped(f32, max_v * abi.AM_ACE_TOPK_MAX_K);
        const p_ids_span = sb.reserveTyped(u32, max_v * abi.AM_ACE_TOPK_MAX_K);
        const p_kept_span = sb.reserveTyped(u32, max_v);
        const nonfinite_span = sb.reserveTyped(u32, 1);

        var spec_buf = try sb.alloc(ctx);
        errdefer spec_buf.deinit();

        const self = try allocator.create(Engine);
        self.* = .{
            .allocator = allocator,
            .tokenizer = tokenizer,
            .plan = plan,
            .weights_file = lm_file,
            .weights_buf = weights_buf,
            .loop_buf = loop_buf,
            .q8_weights = q8_weights,
            .drafter = drafter,
            .cache = cache,
            .scratch = scratch,
            .logits_buf = logits_buf,
            .spec_buf = spec_buf,
            .taps_span = taps_span,
            .rec_hist_span = rec_hist_span,
            .qkv_hist_span = qkv_hist_span,
            .verify_logits_span = verify_logits_span,
            .hist_ids_span = hist_ids_span,
            .s1_vals_span = s1_vals_span,
            .s1_ids_span = s1_ids_span,
            .u_unused_span = u_unused_span,
            .p_vals_span = p_vals_span,
            .p_ids_span = p_ids_span,
            .p_kept_span = p_kept_span,
            .nonfinite_span = nonfinite_span,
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
        self.committed_tokens.deinit(alloc);
        self.spec_buf.deinit();
        self.logits_buf.deinit();
        self.scratch.deinit();
        self.cache.deinit();
        if (self.drafter) |d| d.deinit();
        self.q8_weights.deinit();
        self.loop_buf.deinit();
        self.weights_buf.deinit();
        self.weights_file.deinit();
        self.tokenizer.deinit();
        alloc.destroy(self);
    }

    pub fn residentBytes(self: *const Engine) u64 {
        const dr_bytes: u64 = if (self.drafter) |d| d.residentBytes() else 0;
        return self.weights_buf.len() + self.loop_buf.len() + self.q8_weights.buf.len() + dr_bytes +
            self.cache.buf.len() + self.scratch.buf.len() + self.logits_buf.len() + self.spec_buf.len() +
            self.tokenizer.raw_pool.len;
    }

    pub fn resetCaches(self: *Engine) void {
        self.pending_commit = null;
        self.cache.reset();
        if (self.drafter) |d| d.reset();
        self.committed_tokens.clearRetainingCapacity();
    }

    fn tapsSlice(self: *Engine, rows: u32) metal.BufferSlice {
        const d_model = self.plan.cfg.d_model;
        return .{
            .buf = &self.spec_buf,
            .offset = self.taps_span.offset,
            .byte_len = @as(usize, rows) * abi.AM_ACE_NUM_TAPS * d_model * @sizeOf(u16),
        };
    }

    fn encodeFlushPendingCommit(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
    ) !void {
        const pc = self.pending_commit orelse return;
        self.pending_commit = null;

        const cfg = self.plan.cfg;
        const state_elems: u32 = cfg.n_v * cfg.dv * cfg.dk;
        const gdn_visits: u32 = self.cache.num_gdn_visits;

        metal.BufferSlice.whole(&self.cache.buf).setOn(ctx, 0);
        self.rec_hist_span.slice(&self.spec_buf).setOn(ctx, 1);
        self.qkv_hist_span.slice(&self.spec_buf).setOn(ctx, 2);
        ctx.setBytes(std.mem.sliceAsBytes(self.cache.gdn_byte_offs[0..gdn_visits]), 3);
        const cp: abi.AMAceGdnCommitParams = .{
            .num_gdn_visits = gdn_visits,
            .accepted_step = pc.accepted_step,
            .committed_rows = pc.committed_rows,
            .channels = cfg.gdnQkvDim(),
            .state_elems = state_elems,
            .max_verify_rows = abi.AM_ACE_MAX_VERIFY,
        };
        ctx.setBytes(std.mem.asBytes(&cp), 4);
        ctx.dispatchThreadgroups(kernels.gdn_commit_verify, .{ (state_elems + 255) / 256, gdn_visits, 1 }, .{ 256, 1, 1 });

        if (self.drafter) |d| {
            try d.encodeAppendTaps(
                ctx,
                kernels,
                self.tapsSlice(pc.committed_rows),
                pc.committed_rows,
                self.q8_weights.f16_temp.slice(&self.q8_weights.buf),
            );
        }
    }

    /// Prefills `tokens[0 .. tokens.len - 1]` into both Target and Drafter caches (reusing any matching
    /// prefix already resident from an earlier stage!) and returns the initial anchor `tokens[tokens.len - 1]`.
    pub fn prepareStagePrefix(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        tokens: []const u32,
        allow_prefix_reuse: bool,
        gpu_ms_out: *f64,
    ) !u32 {
        if (tokens.len == 0) return error.EmptyPromptTokens;
        const body = tokens[0 .. tokens.len - 1];
        const anchor = tokens[tokens.len - 1];

        const can_extend = allow_prefix_reuse and
            self.committed_tokens.items.len <= body.len and
            std.mem.startsWith(u32, body, self.committed_tokens.items);

        if (!can_extend) {
            self.resetCaches();
        }

        var idx: usize = self.committed_tokens.items.len;
        if (idx == body.len and self.pending_commit != null) {
            try ctx.begin(false);
            errdefer ctx.discard();
            try self.encodeFlushPendingCommit(ctx, kernels);
            gpu_ms_out.* += try ctx.commitWait();
        }

        while (idx < body.len) {
            const chunk: u32 = @intCast(@min(@as(usize, prefill_chunk_rows), body.len - idx));
            const dst_ids = std.mem.bytesAsSlice(u32, self.scratch.buf.bytes()[self.scratch.ids.offset..][0 .. chunk * @sizeOf(u32)]);
            @memcpy(dst_ids, body[idx .. idx + chunk]);

            try ctx.begin(false);
            errdefer ctx.discard();
            try self.encodeFlushPendingCommit(ctx, kernels);
            try qwen35.encodeForward(ctx, kernels, &self.weights_buf, &self.plan, &self.scratch, .{
                .n_tokens = chunk,
                .embed_ids = true,
                .cache = &self.cache,
                .loop_buf = &self.loop_buf,
                .q8_weights = &self.q8_weights,
                .tap_visits = if (self.drafter) |d| d.tap_visits else null,
                .taps_out = if (self.drafter != null) self.tapsSlice(chunk) else null,
            });
            if (self.drafter) |d| {
                try d.encodeAppendTaps(
                    ctx,
                    kernels,
                    self.tapsSlice(chunk),
                    chunk,
                    self.q8_weights.f16_temp.slice(&self.q8_weights.buf),
                );
            }
            gpu_ms_out.* += try ctx.commitWait();
            try self.committed_tokens.appendSlice(self.allocator, body[idx .. idx + chunk]);
            idx += chunk;
        }

        return anchor;
    }

    /// Executes one DSpark speculative round (`draft_k = 1..7`, or `0` single-token Q8 fallback) in a
    /// SINGLE `MTLCommandBuffer` (flushing previous commit + 5-layer Q8 Drafter + Markov chain +
    /// 32-visit Q8 Target verify + GPU Top-K extraction), followed by exact FP64 rejection sampling!
    pub fn stepRound(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        stage: Stage,
        settings: StageSampling,
        anchor: u32,
        stage_history: []const u32,
        max_new_tokens: u32,
        seed: u64,
        step: u64,
        out_drawn: *[abi.AM_ACE_MAX_VERIFY]u32,
        gpu_ms_out: *f64,
    ) !RoundResult {
        std.debug.assert(max_new_tokens >= 1);
        const range = self.headRange(stage);
        const d_model = self.plan.cfg.d_model;
        const limit: u32 = if (settings.temperature <= 0.0) 1 else @min(@max(settings.top_k, 1), abi.AM_ACE_TOPK_MAX_K);

        const win_slice: []const u32 = if (settings.penalty > 1.0 and settings.window > 0)
            stage_history[stage_history.len -| @min(settings.window, 128)..]
        else
            &.{};
        const hist_len: u32 = @intCast(win_slice.len);
        if (hist_len > 0) {
            const h_dst = std.mem.bytesAsSlice(u32, self.spec_buf.bytes()[self.hist_ids_span.offset..][0 .. hist_len * @sizeOf(u32)]);
            @memcpy(h_dst, win_slice);
        }

        const stage_cap: u32 = switch (stage) {
            .plan, .abc => self.draft_text,
            .music => self.draft_music,
        };
        const draft_k: u32 = if (self.drafter != null and max_new_tokens > 1 and settings.temperature > 0.0 and stage_cap > 0)
            @min(stage_cap, @min(self.drafter.?.block_size - 1, @min(abi.AM_ACE_MAX_VERIFY - 1, max_new_tokens - 1)))
        else
            0;
        const verify_rows: u32 = 1 + draft_k;

        const ids_dst = std.mem.bytesAsSlice(u32, self.scratch.buf.bytes()[self.scratch.ids.offset..][0 .. verify_rows * @sizeOf(u32)]);
        ids_dst[0] = anchor;

        const nf_dst = std.mem.bytesAsSlice(u32, self.spec_buf.bytes()[self.nonfinite_span.offset..][0..@sizeOf(u32)]);
        nf_dst[0] = 0;

        const stop_lo = @min(self.endoftext_id, self.im_end_id);
        const stop_hi = @max(self.endoftext_id, self.im_end_id);
        const head_mat = self.q8_weights.lm_head_q8.?;
        const head_s = head_mat.rowSlices(&self.q8_weights.buf, range.first, range.count);

        var u_draws: [abi.AM_ACE_MAX_VERIFY]f32 = @splat(0.0);
        for (0..draft_k) |s| {
            u_draws[s] = @floatCast(splitMix64(seed ^ ((step +% s) *% 0x9e3779b97f4a7c15) ^ 0xd1b54a32d192ed03));
        }

        try ctx.begin(false);
        errdefer ctx.discard();

        try self.encodeFlushPendingCommit(ctx, kernels);

        if (draft_k > 0) {
            const dr = self.drafter.?;
            try dr.encodeDraftAndSample(
                ctx,
                kernels,
                anchor,
                draft_k,
                u_draws[0..draft_k],
                self.plan.embed_tokens.?.slice(&self.weights_buf),
                head_mat,
                &self.q8_weights.buf,
                self.scratch.ids.slice(&self.scratch.buf),
                self.hist_ids_span.slice(&self.spec_buf),
                .{
                    .head_first = range.first,
                    .head_count = range.count,
                    .is_music_stage = (stage == .music),
                    .stop_lo = stop_lo,
                    .stop_hi = stop_hi,
                    .music_first = self.music_first,
                    .music_last = self.music_last,
                    .limit = limit,
                    .hist_len = hist_len,
                    .window = @min(settings.window, 128),
                    .penalty = settings.penalty,
                    .temperature = settings.temperature,
                    .top_p = settings.top_p,
                },
            );

            try qwen35.encodeForward(ctx, kernels, &self.weights_buf, &self.plan, &self.scratch, .{
                .n_tokens = verify_rows,
                .embed_ids = true,
                .cache = &self.cache,
                .loop_buf = &self.loop_buf,
                .q8_weights = &self.q8_weights,
                .tap_visits = dr.tap_visits,
                .taps_out = self.tapsSlice(verify_rows),
                .verify_mode = true,
                .rec_hist = self.rec_hist_span.slice(&self.spec_buf),
                .qkv_hist = self.qkv_hist_span.slice(&self.spec_buf),
            });
        } else {
            try qwen35.encodeForward(ctx, kernels, &self.weights_buf, &self.plan, &self.scratch, .{
                .n_tokens = 1,
                .embed_ids = true,
                .cache = &self.cache,
                .loop_buf = &self.loop_buf,
                .q8_weights = &self.q8_weights,
                .tap_visits = if (self.drafter) |d| d.tap_visits else null,
                .taps_out = if (self.drafter != null) self.tapsSlice(1) else null,
                .verify_mode = false,
            });
            if (self.drafter) |d| {
                try d.encodeAppendTaps(ctx, kernels, self.tapsSlice(1), 1, null);
            }
        }

        // Target restricted Q8 `lm_head` across all `verify_rows` (`1 .. 8`) -> `verify_logits`
        kernels.linearQ8(
            ctx,
            verify_rows,
            range.count,
            d_model,
            self.scratch.norm_bf16.slice(&self.scratch.buf),
            head_s.quants,
            head_s.scales,
            self.verify_logits_span.slice(&self.spec_buf),
            true,
            false,
            null,
        );

        // GPU 2-Stage exact penalized Top-K across all `verify_rows` simultaneously!
        const tp: abi.AMAceTopkParams = .{
            .n_rows = verify_rows,
            .row_offset = 0,
            .vocab_stride = range.count,
            .vocab_first = range.first,
            .vocab_count = range.count,
            .is_music_stage = @intFromBool(stage == .music),
            .stop_lo = stop_lo,
            .stop_hi = stop_hi,
            .music_first = self.music_first,
            .music_last = self.music_last,
            .limit = limit,
            .hist_len = hist_len,
            .window = @min(settings.window, 128),
            .do_sample = 0,
            .penalty = settings.penalty,
            .inv_temp = if (settings.temperature > 0.0) (1.0 / settings.temperature) else 0.0,
            .top_p = settings.top_p,
            .pad0 = 0,
        };
        self.verify_logits_span.slice(&self.spec_buf).setOn(ctx, 0);
        self.hist_ids_span.slice(&self.spec_buf).setOn(ctx, 1);
        self.scratch.ids.slice(&self.scratch.buf).setOn(ctx, 2);
        self.s1_vals_span.slice(&self.spec_buf).setOn(ctx, 3);
        self.s1_ids_span.slice(&self.spec_buf).setOn(ctx, 4);
        self.nonfinite_span.slice(&self.spec_buf).setOn(ctx, 5);
        ctx.setBytes(std.mem.asBytes(&tp), 6);
        ctx.dispatchThreadgroups(kernels.topk_stage1, .{ abi.AM_ACE_TOPK_GROUPS, verify_rows, 1 }, .{ 256, 1, 1 });

        self.s1_vals_span.slice(&self.spec_buf).setOn(ctx, 0);
        self.s1_ids_span.slice(&self.spec_buf).setOn(ctx, 1);
        self.u_unused_span.slice(&self.spec_buf).setOn(ctx, 2);
        self.p_vals_span.slice(&self.spec_buf).setOn(ctx, 3);
        self.p_ids_span.slice(&self.spec_buf).setOn(ctx, 4);
        self.p_kept_span.slice(&self.spec_buf).setOn(ctx, 5);
        self.scratch.ids.slice(&self.scratch.buf).setOn(ctx, 6);
        ctx.setBytes(std.mem.asBytes(&tp), 7);
        ctx.dispatchThreadgroups(kernels.topk_stage2, .{ 1, verify_rows, 1 }, .{ 256, 1, 1 });

        gpu_ms_out.* += try ctx.commitWait();

        if (nf_dst[0] != 0) return error.NonFiniteLmLogit;
        if (draft_k > 0 and self.drafter.?.hasNonFiniteLogit()) return error.NonFiniteLmLogit;

        const p_vals_all = std.mem.bytesAsSlice(f32, self.spec_buf.bytes()[self.p_vals_span.offset..][0 .. @as(usize, verify_rows) * abi.AM_ACE_TOPK_MAX_K * @sizeOf(f32)]);
        const p_ids_all = std.mem.bytesAsSlice(u32, self.spec_buf.bytes()[self.p_ids_span.offset..][0 .. @as(usize, verify_rows) * abi.AM_ACE_TOPK_MAX_K * @sizeOf(u32)]);
        const p_kept_all = std.mem.bytesAsSlice(u32, self.spec_buf.bytes()[self.p_kept_span.offset..][0 .. verify_rows * @sizeOf(u32)]);

        if (draft_k == 0) {
            try self.committed_tokens.append(self.allocator, anchor);
            const k0: usize = p_kept_all[0];
            if (k0 == 0) return error.EmptyVocabulary;
            const dist0 = Distribution.fromSortedLogits(p_vals_all[0..k0], p_ids_all[0..k0], k0, settings.temperature, settings.top_p);
            const u_draw0 = splitMix64(seed ^ (step *% 0x9e3779b97f4a7c15));
            out_drawn[0] = dist0.pick(u_draw0);
            return .{ .len = 1, .proposed = 0, .accepted = 0, .already_committed_anchor = true };
        }

        // Speculative rejection sampling (`min(1, p / q)` + `norm(max(0, p - q))`)
        const dr = self.drafter.?;
        const proposed = ids_dst[1 .. 1 + draft_k];
        var drawn_len: usize = 0;
        var accepted: u32 = 0;

        for (0..verify_rows) |j| {
            const kj: usize = p_kept_all[j];
            if (kj == 0) return error.EmptyVocabulary;
            const base = j * abi.AM_ACE_TOPK_MAX_K;
            const dist_p = Distribution.fromSortedLogits(
                p_vals_all[base .. base + kj],
                p_ids_all[base .. base + kj],
                kj,
                settings.temperature,
                settings.top_p,
            );

            if (j == draft_k) {
                const u_bonus = splitMix64(seed ^ ((step +% j) *% 0x9e3779b97f4a7c15));
                out_drawn[drawn_len] = dist_p.pick(u_bonus);
                drawn_len += 1;
                break;
            }

            const prop_tok = proposed[j];
            const p_prob = dist_p.probOf(prop_tok);
            const q_prob = dr.draftProbOf(j, prop_tok);
            const u_acc = splitMix64(seed ^ ((step +% j) *% 0x9e3779b97f4a7c15) ^ 0x94d049bb133111eb);
            if (u_acc * q_prob < p_prob) {
                out_drawn[drawn_len] = prop_tok;
                drawn_len += 1;
                accepted += 1;
                continue;
            }

            // Rejected: draw replacement from `norm(max(0, p - q))` over `dist_p`'s support (`<= 100` items!).
            var rest: Distribution = .{};
            var total_extra: f64 = 0.0;
            for (dist_p.items[0..dist_p.len]) |choice| {
                const extra = choice.prob - dr.draftProbOf(j, choice.id);
                if (extra > 0.0) {
                    rest.items[rest.len] = .{ .id = choice.id, .logit = choice.logit, .prob = extra };
                    rest.len += 1;
                    total_extra += extra;
                }
            }
            const u_rep = splitMix64(seed ^ ((step +% j) *% 0x9e3779b97f4a7c15));
            if (rest.len > 0 and total_extra > 0.0) {
                const inv_tot = 1.0 / total_extra;
                for (0..rest.len) |ri| rest.items[ri].prob *= inv_tot;
                out_drawn[drawn_len] = rest.pick(u_rep);
            } else {
                out_drawn[drawn_len] = dist_p.pick(u_rep);
            }
            drawn_len += 1;
            break;
        }

        self.spec_rounds += 1;
        self.spec_proposed += draft_k;
        self.spec_accepted += accepted;

        return .{
            .len = drawn_len,
            .proposed = draft_k,
            .accepted = accepted,
            .already_committed_anchor = false,
        };
    }

    /// Commits `used` emitted tokens (`0 .. round.len`) from `stepRound`, queueing zero-recompute GDN
    /// state + Drafter tap commit for `[old_anchor, drawn[0 .. used - 1]]` (`used` tokens) and leaving
    /// `drawn[used - 1]` as the caller's new `anchor`!
    pub fn commitRoundUsage(
        self: *Engine,
        old_anchor: u32,
        drawn: []const u32,
        used: usize,
        already_committed_anchor: bool,
    ) !void {
        if (already_committed_anchor or used == 0) return;
        std.debug.assert(used <= drawn.len);
        self.cache.pos += @intCast(used);
        try self.committed_tokens.append(self.allocator, old_anchor);
        if (used > 1) {
            try self.committed_tokens.appendSlice(self.allocator, drawn[0 .. used - 1]);
        }
        self.pending_commit = .{
            .accepted_step = @intCast(used - 1),
            .committed_rows = @intCast(used),
        };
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
        self.resetCaches();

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
                .q8_weights = &self.q8_weights,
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
        const head_s = self.q8_weights.lm_head_q8.?.rowSlices(&self.q8_weights.buf, range.first, range.count);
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
            .q8_weights = &self.q8_weights,
        });
        kernels.linearQ8(
            ctx,
            1,
            range.count,
            d_model,
            self.scratch.norm_bf16.slice(&self.scratch.buf),
            head_s.quants,
            head_s.scales,
            out_slice,
            true,
            false,
            null,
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
