//! Jevos (`jev.prompt_version = binary`) prompt templates, structured JSON rendering,
//! calibrated `choice` / `score` (PAVA isotonic) math, `PromptTree` prefix deduplication,
//! `planCalls` chunking, and `SnapshotIndex` LRU state KV cache.
const std = @import("std");
const Allocator = std.mem.Allocator;
const tokenizer_mod = @import("tokenizer.zig");

pub const default_noul_instruction = "Does the evidence support a yes?";
pub const default_choice_instruction = "Which option fits the evidence best?";
pub const default_score_instruction = "Which level fits the evidence best?";

pub const choice_phrasings = [_][]const u8{
    "Among the candidates, is it this one?",
};

pub const score_phrasings = [_][]const u8{
    "Is the answer at the following level or higher?",
};

const unicode_spaces = [_][]const u8{
    "\xC2\x85",     "\xC2\xA0",     "\xE1\x9A\x80", "\xE2\x80\x80", "\xE2\x80\x81",
    "\xE2\x80\x82", "\xE2\x80\x83", "\xE2\x80\x84", "\xE2\x80\x85", "\xE2\x80\x86",
    "\xE2\x80\x87", "\xE2\x80\x88", "\xE2\x80\x89", "\xE2\x80\x8A", "\xE2\x80\xA8",
    "\xE2\x80\xA9", "\xE2\x80\xAF", "\xE2\x81\x9F", "\xE3\x80\x80",
};

fn spaceWidthAt(s: []const u8, idx: usize) ?usize {
    const c = s[idx];
    if (c == ' ' or (c >= 0x09 and c <= 0x0D) or (c >= 0x1C and c <= 0x1F)) return 1;
    for (unicode_spaces) |sp| {
        if (idx + sp.len <= s.len and std.mem.eql(u8, s[idx .. idx + sp.len], sp)) return sp.len;
    }
    return null;
}

/// Python `str.strip()` semantics across ASCII and Unicode whitespace.
pub fn pyStrip(s: []const u8) []const u8 {
    var b: usize = 0;
    while (b < s.len) {
        const w = spaceWidthAt(s, b) orelse break;
        b += w;
    }
    var e: usize = s.len;
    while (e > b) {
        var start = e - 1;
        while (start > b and (s[start] & 0xC0) == 0x80) : (start -= 1) {}
        if (spaceWidthAt(s, start)) |w| {
            if (start + w == e) {
                e = start;
                continue;
            }
        }
        break;
    }
    return s[b..e];
}

pub fn utf8CodepointLen(s: []const u8) usize {
    var n: usize = 0;
    for (s) |c| {
        if ((c & 0xC0) != 0x80) n += 1;
    }
    return n;
}

pub fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub const JsonDumpOptions = struct {
    indent: ?usize = null,
    sort_keys: bool = false,
    item_sep: []const u8 = ", ",
    key_sep: []const u8 = ": ",
    allow_nan: bool = true,
};

pub fn writeJsonQuoted(out: *std.ArrayList(u8), allocator: Allocator, s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c}) catch unreachable;
                    try out.appendSlice(allocator, esc);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

/// Formats `f64` matching Python's `repr(float)` (`0.0` instead of `0`, fixed decimal on `-4 <= exp10 < 16`).
pub fn writePyFloatRepr(out: *std.ArrayList(u8), allocator: Allocator, x: f64) !void {
    if (std.math.isNan(x)) {
        try out.appendSlice(allocator, "nan");
        return;
    }
    if (std.math.isInf(x)) {
        try out.appendSlice(allocator, if (x > 0) "inf" else "-inf");
        return;
    }
    var raw_buf: [64]u8 = undefined;
    var s = std.fmt.bufPrint(&raw_buf, "{d}", .{x}) catch unreachable;
    // If Zig emitted an integer-looking float without '.' or 'e' (e.g. `0`, `1`, `-2`), append `.0`.
    if (std.mem.indexOfAny(u8, s, ".eE") == null) {
        try out.appendSlice(allocator, s);
        try out.appendSlice(allocator, ".0");
        return;
    }
    // Check exponent range: Python uses fixed notation for `1e-4 <= |x| < 1e16`.
    if (std.mem.indexOfAny(u8, s, "eE")) |epos| {
        const exp10 = std.fmt.parseInt(i32, s[epos + 1 ..], 10) catch 0;
        if (exp10 < -4 or exp10 >= 16) {
            try out.appendSlice(allocator, s[0..epos]);
            var ebuf: [16]u8 = undefined;
            const sign_ch: u8 = if (exp10 < 0) '-' else '+';
            const abs_e: u32 = @intCast(if (exp10 < 0) -exp10 else exp10);
            const es = std.fmt.bufPrint(&ebuf, "e{c}{d:0>2}", .{ sign_ch, abs_e }) catch unreachable;
            try out.appendSlice(allocator, es);
            return;
        }
        // Re-render in fixed notation inside `[-4, 15]`.
        var neg = false;
        var mant = s[0..epos];
        if (mant.len > 0 and mant[0] == '-') {
            neg = true;
            mant = mant[1..];
        }
        var digits_buf: [32]u8 = undefined;
        var dlen: usize = 0;
        for (mant) |ch| {
            if (ch != '.') {
                digits_buf[dlen] = ch;
                dlen += 1;
            }
        }
        while (dlen > 1 and digits_buf[dlen - 1] == '0') : (dlen -= 1) {}
        const digits = digits_buf[0..dlen];
        if (neg) try out.append(allocator, '-');
        if (exp10 < 0) {
            try out.appendSlice(allocator, "0.");
            try out.appendNTimes(allocator, '0', @intCast(-exp10 - 1));
            try out.appendSlice(allocator, digits);
        } else {
            const int_digits: usize = @intCast(exp10 + 1);
            if (int_digits >= digits.len) {
                try out.appendSlice(allocator, digits);
                try out.appendNTimes(allocator, '0', int_digits - digits.len);
                try out.appendSlice(allocator, ".0");
            } else {
                try out.appendSlice(allocator, digits[0..int_digits]);
                try out.append(allocator, '.');
                try out.appendSlice(allocator, digits[int_digits..]);
            }
        }
        return;
    }
    // Zig emitted fixed notation; switch to scientific if `|x| > 0` and `< 1e-4` or `>= 1e16`.
    const ax = @abs(x);
    if (ax != 0.0 and (ax < 1e-4 or ax >= 1e16)) {
        var sci_buf: [64]u8 = undefined;
        s = std.fmt.bufPrint(&sci_buf, "{e}", .{x}) catch unreachable;
        if (std.mem.indexOfAny(u8, s, "eE")) |epos| {
            const exp10 = std.fmt.parseInt(i32, s[epos + 1 ..], 10) catch 0;
            try out.appendSlice(allocator, s[0..epos]);
            var ebuf: [16]u8 = undefined;
            const sign_ch: u8 = if (exp10 < 0) '-' else '+';
            const abs_e: u32 = @intCast(if (exp10 < 0) -exp10 else exp10);
            const es = std.fmt.bufPrint(&ebuf, "e{c}{d:0>2}", .{ sign_ch, abs_e }) catch unreachable;
            try out.appendSlice(allocator, es);
            return;
        }
    }
    try out.appendSlice(allocator, s);
}

pub fn pyJsonDumps(allocator: Allocator, val: std.json.Value, opts: JsonDumpOptions) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try dumpValue(&out, allocator, val, opts, 0);
    return out.toOwnedSlice(allocator);
}

fn dumpValue(
    out: *std.ArrayList(u8),
    allocator: Allocator,
    val: std.json.Value,
    opts: JsonDumpOptions,
    level: usize,
) !void {
    switch (val) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |i| {
            var ibuf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&ibuf, "{d}", .{i}) catch unreachable;
            try out.appendSlice(allocator, s);
        },
        .number_string => |ns| try out.appendSlice(allocator, ns),
        .float => |f| {
            if (std.math.isNan(f) or std.math.isInf(f)) {
                if (!opts.allow_nan) return error.OutOfRangeFloat;
                try out.appendSlice(allocator, if (std.math.isNan(f)) "NaN" else if (f > 0) "Infinity" else "-Infinity");
            } else {
                try writePyFloatRepr(out, allocator, f);
            }
        },
        .string => |s| try writeJsonQuoted(out, allocator, s),
        .array => |arr| {
            if (arr.items.len == 0) {
                try out.appendSlice(allocator, "[]");
                return;
            }
            try out.append(allocator, '[');
            if (opts.indent) |ind| {
                try out.append(allocator, '\n');
                try out.appendNTimes(allocator, ' ', ind * (level + 1));
            }
            for (arr.items, 0..) |item, i| {
                if (i > 0) {
                    if (opts.indent) |ind| {
                        try out.appendSlice(allocator, ",\n");
                        try out.appendNTimes(allocator, ' ', ind * (level + 1));
                    } else {
                        try out.appendSlice(allocator, opts.item_sep);
                    }
                }
                try dumpValue(out, allocator, item, opts, level + 1);
            }
            if (opts.indent) |ind| {
                try out.append(allocator, '\n');
                try out.appendNTimes(allocator, ' ', ind * level);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            const count = obj.count();
            if (count == 0) {
                try out.appendSlice(allocator, "{}");
                return;
            }
            const keys = obj.keys();
            const vals = obj.values();
            var order = try allocator.alloc(usize, count);
            defer allocator.free(order);
            for (0..count) |i| order[i] = i;

            if (opts.sort_keys) {
                const Ctx = struct { ks: []const []const u8 };
                std.mem.sort(usize, order, Ctx{ .ks = keys }, struct {
                    fn less(ctx: Ctx, a: usize, b: usize) bool {
                        return std.mem.lessThan(u8, ctx.ks[a], ctx.ks[b]);
                    }
                }.less);
            }

            try out.append(allocator, '{');
            if (opts.indent) |ind| {
                try out.append(allocator, '\n');
                try out.appendNTimes(allocator, ' ', ind * (level + 1));
            }
            for (order, 0..) |idx, i| {
                if (i > 0) {
                    if (opts.indent) |ind| {
                        try out.appendSlice(allocator, ",\n");
                        try out.appendNTimes(allocator, ' ', ind * (level + 1));
                    } else {
                        try out.appendSlice(allocator, opts.item_sep);
                    }
                }
                try writeJsonQuoted(out, allocator, keys[idx]);
                try out.appendSlice(allocator, opts.key_sep);
                try dumpValue(out, allocator, vals[idx], opts, level + 1);
            }
            if (opts.indent) |ind| {
                try out.append(allocator, '\n');
                try out.appendNTimes(allocator, ' ', ind * level);
            }
            try out.append(allocator, '}');
        },
    }
}

/// `prompts.render_state`: wraps plain text (without `</evidence>`) or `indent=1` JSON inside `<evidence>...</evidence>`.
pub fn renderState(allocator: Allocator, state: std.json.Value) ![]u8 {
    var body_owned: ?[]u8 = null;
    defer if (body_owned) |b| allocator.free(b);

    const body: []const u8 = switch (state) {
        .string => |s| blk: {
            if (!containsAsciiIgnoreCase(s, "</evidence>")) {
                break :blk pyStrip(s);
            }
            body_owned = try pyJsonDumps(allocator, state, .{ .indent = 1, .sort_keys = false, .item_sep = ", ", .key_sep = ": " });
            break :blk body_owned.?;
        },
        else => blk: {
            body_owned = try pyJsonDumps(allocator, state, .{ .indent = 1, .sort_keys = false, .item_sep = ", ", .key_sep = ": " });
            break :blk body_owned.?;
        },
    };

    return std.fmt.allocPrint(allocator, "<evidence>\n{s}\n</evidence>", .{body});
}

/// `translate.text`: stripped string, or canonical sorted compact JSON (`sort_keys=true`, `","`, `":"`, `allow_nan=false`).
pub fn textOf(allocator: Allocator, v: std.json.Value) ![]u8 {
    return switch (v) {
        .string => |s| allocator.dupe(u8, pyStrip(s)),
        else => pyJsonDumps(allocator, v, .{
            .indent = null,
            .sort_keys = true,
            .item_sep = ",",
            .key_sep = ":",
            .allow_nan = false,
        }),
    };
}

pub fn binaryPrompt(allocator: Allocator, bos: []const u8, state_text: []const u8, instruction: []const u8) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}{s}\n\nQuestion: {s}\nAnswer:", .{ bos, state_text, instruction });
}

pub fn choiceInstructions(
    allocator: Allocator,
    instructions: []const u8,
    options: []const []const u8,
    idx: usize,
    phrasing: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, instructions);
    try out.appendSlice(allocator, "\nCandidates:");
    for (options) |opt| {
        try out.appendSlice(allocator, "\n- ");
        try out.appendSlice(allocator, opt);
    }
    try out.append(allocator, '\n');
    try out.appendSlice(allocator, phrasing);
    try out.appendSlice(allocator, "\nCandidate: ");
    try out.appendSlice(allocator, options[idx]);
    return out.toOwnedSlice(allocator);
}

pub fn scoreInstructions(
    allocator: Allocator,
    instructions: []const u8,
    levels: []const []const u8,
    k: usize,
    phrasing: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, instructions);
    try out.appendSlice(allocator, "\nScale from lowest to highest: ");
    for (levels, 0..) |lvl, i| {
        if (i > 0) try out.appendSlice(allocator, " < ");
        try out.appendSlice(allocator, lvl);
    }
    try out.append(allocator, '\n');
    try out.appendSlice(allocator, phrasing);
    try out.appendSlice(allocator, "\nLevel: ");
    try out.appendSlice(allocator, levels[k]);
    return out.toOwnedSlice(allocator);
}

pub const ChoiceAnswer = struct {
    best: usize,
    probabilities: []f64,
    confidence: f64,

    pub fn deinit(self: *ChoiceAnswer, allocator: Allocator) void {
        allocator.free(self.probabilities);
        self.* = undefined;
    }
};

pub fn choose(allocator: Allocator, ps: []const f64, n: usize) !ChoiceAnswer {
    std.debug.assert(n >= 2 and ps.len % n == 0 and ps.len >= n);
    const phrasings = ps.len / n;
    const p = try allocator.alloc(f64, n);
    @memset(p, 0.0);

    const inv_phr = 1.0 / @as(f64, @floatFromInt(phrasings));
    for (0..phrasings) |f| {
        for (0..n) |i| {
            p[i] += ps[f * n + i] * inv_phr;
        }
    }
    var sum: f64 = 0.0;
    for (p) |x| sum += x;
    const uniform = 1.0 / @as(f64, @floatFromInt(n));
    for (p) |*x| {
        x.* = if (sum > 0.0) x.* / sum else uniform;
    }
    var best: usize = 0;
    for (1..n) |i| {
        if (p[i] > p[best]) best = i;
    }
    const confidence = std.math.clamp((p[best] - uniform) / (1.0 - uniform), 0.0, 1.0);
    return .{
        .best = best,
        .probabilities = p,
        .confidence = confidence,
    };
}

pub const ScoreAnswer = struct {
    score: f64,
    probabilities: []f64,
    confidence: f64,

    pub fn deinit(self: *ScoreAnswer, allocator: Allocator) void {
        allocator.free(self.probabilities);
        self.* = undefined;
    }
};

/// Pool-Adjacent-Violators (PAVA) isotonic threshold calibration for ordinal `score` questions.
pub fn rate(allocator: Allocator, ps: []const f64, n: usize) !ScoreAnswer {
    std.debug.assert(n >= 2);
    const t = n - 1;
    std.debug.assert(ps.len % t == 0 and ps.len >= t);
    const phrasings = ps.len / t;

    var ge = try allocator.alloc(f64, t);
    defer allocator.free(ge);
    @memset(ge, 0.0);

    const inv_phr = 1.0 / @as(f64, @floatFromInt(phrasings));
    for (0..phrasings) |f| {
        for (0..t) |k| {
            ge[k] += ps[f * t + k] * inv_phr;
        }
    }

    const Pool = struct { sum: f64, count: usize };
    var pools = try allocator.alloc(Pool, t);
    defer allocator.free(pools);
    var npools: usize = 0;

    for (ge) |v| {
        pools[npools] = .{ .sum = v, .count = 1 };
        npools += 1;
        while (npools > 1) {
            const prev = pools[npools - 2];
            const last = pools[npools - 1];
            if (prev.sum * @as(f64, @floatFromInt(last.count)) < last.sum * @as(f64, @floatFromInt(prev.count))) {
                pools[npools - 2].sum += last.sum;
                pools[npools - 2].count += last.count;
                npools -= 1;
            } else break;
        }
    }

    var cursor: usize = 0;
    for (pools[0..npools]) |pl| {
        const val = std.math.clamp(pl.sum / @as(f64, @floatFromInt(pl.count)), 0.0, 1.0);
        for (0..pl.count) |_| {
            ge[cursor] = val;
            cursor += 1;
        }
    }
    std.debug.assert(cursor == t);

    const p = try allocator.alloc(f64, n);
    for (0..n) |i| {
        const left: f64 = if (i == 0) 1.0 else ge[i - 1];
        const right: f64 = if (i == t) 0.0 else ge[i];
        p[i] = @max(0.0, left - right);
    }

    var expected: f64 = 0.0;
    var mode: usize = 0;
    for (0..n) |i| {
        expected += @as(f64, @floatFromInt(i)) * p[i];
        if (p[i] > p[mode]) mode = i;
    }

    var spread: f64 = 0.0;
    var uniform: f64 = 0.0;
    const middle = @as(f64, @floatFromInt(t)) / 2.0;
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    for (0..n) |i| {
        const dist_mode: f64 = if (i > mode) @floatFromInt(i - mode) else @floatFromInt(mode - i);
        spread += p[i] * dist_mode;
        const fi: f64 = @floatFromInt(i);
        uniform += @abs(fi - middle) * inv_n;
    }
    const confidence = std.math.clamp(1.0 - spread / uniform, 0.0, 1.0);
    return .{
        .score = expected,
        .probabilities = p,
        .confidence = confidence,
    };
}

// ============================================================================
// Request Tokenization, Prefix Tree, Call Planner, and State Snapshot Cache
// ============================================================================

pub const RequestTokens = struct {
    prefix: []u32,
    prompts: [][]u32,
    state_len: usize,

    pub fn deinit(self: *RequestTokens, allocator: Allocator) void {
        allocator.free(self.prefix);
        for (self.prompts) |p| allocator.free(p);
        allocator.free(self.prompts);
        self.* = undefined;
    }
};

pub fn tokenizeRequest(
    allocator: Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    state_text: []const u8,
    instructions: []const []const u8,
) !RequestTokens {
    const n = instructions.len;
    const bos = tok.bosText();

    var prompts = try allocator.alloc([]u32, n);
    var initialized: usize = 0;
    errdefer {
        for (prompts[0..initialized]) |p| allocator.free(p);
        allocator.free(prompts);
    }

    for (instructions, 0..) |inst, i| {
        const full = try binaryPrompt(allocator, bos, state_text, inst);
        defer allocator.free(full);
        prompts[i] = try tok.encode(allocator, full);
        initialized += 1;
    }

    const state_with_bos = try std.fmt.allocPrint(allocator, "{s}{s}", .{ bos, state_text });
    defer allocator.free(state_with_bos);
    const state_toks = try tok.encode(allocator, state_with_bos);
    defer allocator.free(state_toks);

    var s_len = if (state_toks.len > 0) state_toks.len - 1 else 0;
    for (prompts) |p| {
        var k: usize = 0;
        while (k < s_len and k < p.len and state_toks[k] == p[k]) : (k += 1) {}
        s_len = k;
    }
    for (prompts) |p| {
        if (p.len <= s_len) s_len = 0;
    }

    var common_len = s_len;
    if (prompts.len > 1 and s_len > 0) {
        common_len = prompts[0].len - 1;
        for (prompts[1..]) |p| {
            var k = s_len;
            const m = @min(common_len, p.len - 1);
            while (k < m and p[k] == prompts[0][k]) : (k += 1) {}
            common_len = k;
        }
    }

    const prefix = if (common_len > 0)
        try allocator.dupe(u32, prompts[0][0..common_len])
    else
        try allocator.alloc(u32, 0);

    return .{
        .prefix = prefix,
        .prompts = prompts,
        .state_len = s_len,
    };
}

pub const TreeNode = struct {
    pub const no_parent: usize = std.math.maxInt(usize);
    parent: usize,
    prompt: usize,
    from: usize,
    to: usize,
};

pub const PromptTree = struct {
    nodes: []TreeNode,
    leaf: []usize,
    tokens: usize,

    pub fn deinit(self: *PromptTree, allocator: Allocator) void {
        allocator.free(self.nodes);
        allocator.free(self.leaf);
        self.* = undefined;
    }
};

pub fn buildPromptTree(
    allocator: Allocator,
    prompts: []const []const u32,
    skip: usize,
) !PromptTree {
    var nodes: std.ArrayList(TreeNode) = .empty;
    errdefer nodes.deinit(allocator);
    const leaf = try allocator.alloc(usize, prompts.len);
    errdefer allocator.free(leaf);
    var total_tokens: usize = 0;

    const Builder = struct {
        alloc: Allocator,
        prompts: []const []const u32,
        nodes: *std.ArrayList(TreeNode),
        leaf: []usize,
        tokens: *usize,

        fn addNode(self: *@This(), parent: usize, prompt: usize, from: usize, to: usize) !usize {
            const idx = self.nodes.items.len;
            try self.nodes.append(self.alloc, .{
                .parent = parent,
                .prompt = prompt,
                .from = from,
                .to = to,
            });
            self.tokens.* += to - from;
            return idx;
        }

        fn grow(self: *@This(), members: []const usize, d: usize, parent: usize) !void {
            const Group = struct {
                list: std.ArrayList(usize) = .empty,
                is_leaf: bool,
            };
            var groups: std.ArrayList(Group) = .empty;
            defer {
                for (groups.items) |*g| g.list.deinit(self.alloc);
                groups.deinit(self.alloc);
            }
            var by_tok: std.AutoHashMapUnmanaged(u32, usize) = .empty;
            defer by_tok.deinit(self.alloc);

            for (members) |m| {
                const p = self.prompts[m];
                if (p.len - 1 <= d) {
                    var g: Group = .{ .is_leaf = true };
                    try g.list.append(self.alloc, m);
                    try groups.append(self.alloc, g);
                    continue;
                }
                const gop = try by_tok.getOrPut(self.alloc, p[d]);
                if (!gop.found_existing) {
                    gop.value_ptr.* = groups.items.len;
                    try groups.append(self.alloc, .{ .is_leaf = false });
                }
                try groups.items[gop.value_ptr.*].list.append(self.alloc, m);
            }

            for (groups.items) |g| {
                const grp = g.list.items;
                const a = self.prompts[grp[0]];
                if (g.is_leaf) {
                    self.leaf[grp[0]] = try self.addNode(parent, grp[0], a.len - 1, a.len);
                    continue;
                }
                var end = a.len - 1;
                for (grp) |m| end = @min(end, self.prompts[m].len - 1);
                var e = d + 1;
                while (e < end) : (e += 1) {
                    var all_match = true;
                    for (grp[1..]) |m| {
                        if (self.prompts[m][e] != a[e]) {
                            all_match = false;
                            break;
                        }
                    }
                    if (!all_match) break;
                }
                const nid = try self.addNode(parent, grp[0], d, e);
                try self.grow(grp, e, nid);
            }
        }
    };

    if (prompts.len > 0) {
        const all = try allocator.alloc(usize, prompts.len);
        defer allocator.free(all);
        for (0..prompts.len) |i| all[i] = i;

        var builder: Builder = .{
            .alloc = allocator,
            .prompts = prompts,
            .nodes = &nodes,
            .leaf = leaf,
            .tokens = &total_tokens,
        };
        try builder.grow(all, skip, TreeNode.no_parent);
    }

    return .{
        .nodes = try nodes.toOwnedSlice(allocator),
        .leaf = leaf,
        .tokens = total_tokens,
    };
}

pub fn addedTokens(
    prompts: []const []const u32,
    members: []const usize,
    p_idx: usize,
    skip: usize,
) usize {
    const a = prompts[p_idx];
    const body = a.len - 1;
    var shared = skip;
    for (members) |m| {
        const b = prompts[m];
        var k = skip;
        const n = @min(body, b.len - 1);
        while (k < n and a[k] == b[k]) : (k += 1) {}
        shared = @max(shared, k);
    }
    return a.len - shared;
}

pub const PlannedCall = struct {
    state_from: usize,
    state_to: usize,
    questions: []usize,
};

pub fn freePlannedCalls(allocator: Allocator, calls: []PlannedCall) void {
    for (calls) |c| allocator.free(c.questions);
    allocator.free(calls);
}

pub fn planCalls(
    allocator: Allocator,
    from: usize,
    prefix_len: usize,
    prompts: []const []const u32,
    piece_budget: usize,
    call_budget: usize,
    max_count: usize,
) ![]PlannedCall {
    var calls: std.ArrayList(PlannedCall) = .empty;
    errdefer {
        for (calls.items) |c| allocator.free(c.questions);
        calls.deinit(allocator);
    }

    var pos = from;
    var cheapest: usize = if (prompts.len == 0) 0 else std.math.maxInt(usize);
    for (prompts) |p| cheapest = @min(cheapest, p.len - prefix_len);

    while (pos < prefix_len and (prefix_len - pos) + cheapest > call_budget) {
        const n = @min(piece_budget, prefix_len - pos);
        try calls.append(allocator, .{
            .state_from = pos,
            .state_to = pos + n,
            .questions = try allocator.alloc(usize, 0),
        });
        pos += n;
    }

    var k: usize = 0;
    while (k < prompts.len) {
        var qs: std.ArrayList(usize) = .empty;
        errdefer qs.deinit(allocator);
        var used = prefix_len - pos;
        while (k < prompts.len) {
            const cost = addedTokens(prompts, qs.items, k, prefix_len);
            if (qs.items.len > 0 and (qs.items.len >= max_count or used + cost > call_budget)) break;
            used += cost;
            try qs.append(allocator, k);
            k += 1;
        }
        try calls.append(allocator, .{
            .state_from = pos,
            .state_to = prefix_len,
            .questions = try qs.toOwnedSlice(allocator),
        });
        pos = prefix_len;
    }

    if (prompts.len == 0 and pos < prefix_len) {
        try calls.append(allocator, .{
            .state_from = pos,
            .state_to = prefix_len,
            .questions = try allocator.alloc(usize, 0),
        });
    }

    return calls.toOwnedSlice(allocator);
}

pub const SnapshotStats = struct {
    kept: usize,
    max: usize,
    tokens: usize,
    max_tokens: usize,
    hits: u64,
    misses: u64,
    reused_tokens: u64,
    bytes: usize,
};

pub fn SnapshotIndex(comptime Payload: type, comptime freePayload: fn (Allocator, *Payload) void) type {
    return struct {
        pub const min_tokens: usize = 32;

        pub const Entry = struct {
            tokens: []u32,
            payload: Payload,
            used: u64,
        };

        allocator: Allocator,
        max_count: usize,
        max_tokens: usize,
        kept_tokens: usize = 0,
        tick: u64 = 0,
        entries: std.ArrayList(*Entry) = .empty,
        hits: u64 = 0,
        misses: u64 = 0,
        reused_tokens: u64 = 0,

        pub fn init(allocator: Allocator, max_count: usize, max_tokens: usize) @This() {
            return .{
                .allocator = allocator,
                .max_count = max_count,
                .max_tokens = if (max_count > 0) max_tokens else 0,
            };
        }

        pub fn deinit(self: *@This()) void {
            for (self.entries.items) |e| {
                freePayload(self.allocator, &e.payload);
                self.allocator.free(e.tokens);
                self.allocator.destroy(e);
            }
            self.entries.deinit(self.allocator);
            self.* = undefined;
        }

        pub fn find(self: *@This(), prefix: []const u32) struct { entry: ?*Entry, common: usize } {
            var best: ?*Entry = null;
            var common: usize = 0;
            for (self.entries.items) |e| {
                const m = @min(e.tokens.len, prefix.len);
                var n: usize = 0;
                while (n < m and e.tokens[n] == prefix[n]) : (n += 1) {}
                if (n > common) {
                    common = n;
                    best = e;
                }
            }
            if (common < min_tokens) {
                self.misses += 1;
                return .{ .entry = null, .common = 0 };
            }
            self.tick += 1;
            best.?.used = self.tick;
            self.hits += 1;
            self.reused_tokens += common;
            return .{ .entry = best, .common = common };
        }

        pub fn wants(self: *@This(), state_tokens: []const u32) bool {
            if (self.max_count == 0 or state_tokens.len < min_tokens or state_tokens.len > self.max_tokens) {
                return false;
            }
            for (self.entries.items) |e| {
                if (std.mem.eql(u32, e.tokens, state_tokens)) {
                    self.tick += 1;
                    e.used = self.tick;
                    return false;
                }
            }
            return true;
        }

        pub fn add(self: *@This(), state_tokens: []const u32, payload: Payload) !void {
            if (self.max_count == 0 or state_tokens.len < min_tokens or state_tokens.len > self.max_tokens) {
                var p = payload;
                freePayload(self.allocator, &p);
                return;
            }
            while (self.entries.items.len > 0 and
                (self.entries.items.len >= self.max_count or self.kept_tokens + state_tokens.len > self.max_tokens))
            {
                var lru_idx: usize = 0;
                for (self.entries.items[1..], 1..) |e, idx| {
                    if (e.used < self.entries.items[lru_idx].used) lru_idx = idx;
                }
                const victim = self.entries.orderedRemove(lru_idx);
                self.kept_tokens -= victim.tokens.len;
                freePayload(self.allocator, &victim.payload);
                self.allocator.free(victim.tokens);
                self.allocator.destroy(victim);
            }

            const owned_toks = try self.allocator.dupe(u32, state_tokens);
            errdefer self.allocator.free(owned_toks);
            const entry = try self.allocator.create(Entry);
            errdefer self.allocator.destroy(entry);

            self.tick += 1;
            entry.* = .{
                .tokens = owned_toks,
                .payload = payload,
                .used = self.tick,
            };
            try self.entries.append(self.allocator, entry);
            self.kept_tokens += owned_toks.len;
        }

        pub fn stats(self: *const @This(), bytes_per_token: usize) SnapshotStats {
            return .{
                .kept = self.entries.items.len,
                .max = self.max_count,
                .tokens = self.kept_tokens,
                .max_tokens = self.max_tokens,
                .hits = self.hits,
                .misses = self.misses,
                .reused_tokens = self.reused_tokens,
                .bytes = self.kept_tokens * bytes_per_token,
            };
        }
    };
}
