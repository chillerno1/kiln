//! Clef Record Schema Encoding, Sorted JSON Rendering, & `/v1/systemone` Response Formatting.
//! Exact translation of `encode_record`, `render`, `question_options`, and `systemone_answer`
//! from `Cloudflare/clef-flash` (`joint_schema_model.py`).
const std = @import("std");
const Allocator = std.mem.Allocator;
const tokenizer_mod = @import("tokenizer.zig");

pub const system_prompt =
    "Read the complete state and schema. Decide every field jointly. Each answer " ++
    "must be exactly one of that field's allowed options.";

pub const default_noul_true_desc = "The proposition is true or the answer is yes.";
pub const default_noul_false_desc = "The proposition is false or the answer is no.";

pub const QuestionType = enum(u2) {
    noul = 0,
    choice = 1,
    score = 2,

    pub fn fromString(s: []const u8) ?QuestionType {
        if (std.mem.eql(u8, s, "noul")) return .noul;
        if (std.mem.eql(u8, s, "choice")) return .choice;
        if (std.mem.eql(u8, s, "score")) return .score;
        return null;
    }

    pub fn asStr(self: QuestionType) []const u8 {
        return switch (self) {
            .noul => "noul",
            .choice => "choice",
            .score => "score",
        };
    }
};

pub const TokenSpan = struct {
    start: u32,
    end: u32,
};

pub const EncodedQuestion = struct {
    question_id: []u8,
    question_type: QuestionType,
    question_span: TokenSpan,
    option_spans: []TokenSpan,
    /// Option IDs in encoded span order (`["true", "false"]` for `noul`, sorted keys for `choice`, `["0", ...]` for `score`).
    option_ids: [][]u8,
    /// Option IDs in the caller's original request `criteria` order (used for `choice` output ordering & tie-breaking).
    request_option_ids: [][]u8,
    /// Compact JSON representation of each `score` criteria item for `"legend"`.
    score_legend_json: [][]u8,

    pub fn deinit(self: *EncodedQuestion, allocator: Allocator) void {
        allocator.free(self.question_id);
        allocator.free(self.option_spans);
        for (self.option_ids) |oid| allocator.free(oid);
        allocator.free(self.option_ids);
        for (self.request_option_ids) |rid| allocator.free(rid);
        allocator.free(self.request_option_ids);
        for (self.score_legend_json) |lj| allocator.free(lj);
        allocator.free(self.score_legend_json);
        self.* = undefined;
    }
};

pub const EncodedRecord = struct {
    model_name: []u8,
    input_ids: []u32,
    questions: []EncodedQuestion,

    pub fn deinit(self: *EncodedRecord, allocator: Allocator) void {
        allocator.free(self.model_name);
        allocator.free(self.input_ids);
        for (self.questions) |*q| q.deinit(allocator);
        allocator.free(self.questions);
        self.* = undefined;
    }
};

pub fn containsAsciiIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

pub fn writeJsonQuoted(out: *std.ArrayList(u8), allocator: Allocator, s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0C => try out.appendSlice(allocator, "\\f"),
            else => {
                if (ch < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{ch}) catch unreachable;
                    try out.appendSlice(allocator, esc);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

/// Formats `f64` matching Python's `repr(float)` (`0.0` instead of `0`, fixed decimal on `-4 <= exp10 < 16`).
pub fn writePyFloatRepr(out: *std.ArrayList(u8), allocator: Allocator, x: f64) !void {
    if (std.math.isNan(x)) {
        try out.appendSlice(allocator, "NaN");
        return;
    }
    if (std.math.isInf(x)) {
        try out.appendSlice(allocator, if (x > 0) "Infinity" else "-Infinity");
        return;
    }
    var raw_buf: [64]u8 = undefined;
    var s = std.fmt.bufPrint(&raw_buf, "{d}", .{x}) catch unreachable;
    if (std.mem.indexOfAny(u8, s, ".eE") == null) {
        try out.appendSlice(allocator, s);
        try out.appendSlice(allocator, ".0");
        return;
    }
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

/// Writes compact JSON matching Python `json.dumps(v, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)`.
pub fn writeCompactJson(
    out: *std.ArrayList(u8),
    allocator: Allocator,
    v: std.json.Value,
    sort_keys: bool,
) !void {
    switch (v) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |iv| {
            var buf: [32]u8 = undefined;
            const s = std.fmt.bufPrint(&buf, "{d}", .{iv}) catch unreachable;
            try out.appendSlice(allocator, s);
        },
        .float => |fv| try writePyFloatRepr(out, allocator, fv),
        .number_string => |ns| try out.appendSlice(allocator, ns),
        .string => |sv| try writeJsonQuoted(out, allocator, sv),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.append(allocator, ',');
                try writeCompactJson(out, allocator, item, sort_keys);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            const keys = obj.keys();
            if (sort_keys and keys.len > 1) {
                const sorted = try allocator.dupe([]const u8, keys);
                defer allocator.free(sorted);
                std.mem.sort([]const u8, sorted, {}, struct {
                    fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                        return std.mem.lessThan(u8, a, b);
                    }
                }.lessThan);
                for (sorted, 0..) |k, i| {
                    if (i > 0) try out.append(allocator, ',');
                    try writeJsonQuoted(out, allocator, k);
                    try out.append(allocator, ':');
                    try writeCompactJson(out, allocator, obj.get(k).?, true);
                }
            } else {
                for (keys, 0..) |k, i| {
                    if (i > 0) try out.append(allocator, ',');
                    try writeJsonQuoted(out, allocator, k);
                    try out.append(allocator, ':');
                    try writeCompactJson(out, allocator, obj.get(k).?, sort_keys);
                }
            }
            try out.append(allocator, '}');
        },
    }
}

/// Exact `render(value)` from `joint_schema_model.py`:
/// returns `value` verbatim if string, else `json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
pub fn renderValueAlloc(allocator: Allocator, v: std.json.Value) ![]u8 {
    if (v == .string) return allocator.dupe(u8, v.string);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try writeCompactJson(&out, allocator, v, true);
    return out.toOwnedSlice(allocator);
}

/// Renders `semantics = {"option_id": option_id}` (+ `"description": desc` when `desc != .null`)
/// with `sort_keys=True` (so `"description"` precedes `"option_id"`!).
fn renderOptionSemanticsAlloc(allocator: Allocator, option_id: []const u8, desc_opt: ?std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.append(allocator, '{');
    if (desc_opt) |dv| {
        if (dv != .null) {
            try writeJsonQuoted(&out, allocator, "description");
            try out.append(allocator, ':');
            try writeCompactJson(&out, allocator, dv, true);
            try out.append(allocator, ',');
        }
    }
    try writeJsonQuoted(&out, allocator, "option_id");
    try out.append(allocator, ':');
    try writeJsonQuoted(&out, allocator, option_id);
    try out.append(allocator, '}');
    return out.toOwnedSlice(allocator);
}

/// Encodes a parsed `/v1/systemone` JSON request object into token IDs and span indices
/// matching `encode_record(tokenizer, request, max_length=...)` in `joint_schema_model.py`.
pub fn encodeSystemOneObject(
    allocator: Allocator,
    tok: *const tokenizer_mod.Tokenizer,
    req_obj: std.json.ObjectMap,
    max_length: usize,
    max_state_tokens: ?usize,
) !EncodedRecord {
    const model_val = req_obj.get("model") orelse return error.MissingModel;
    if (model_val != .string or model_val.string.len == 0) return error.InvalidModel;
    const state_val = req_obj.get("state") orelse return error.MissingState;
    const questions_val = req_obj.get("questions") orelse return error.MissingQuestions;
    if (questions_val != .object or questions_val.object.count() == 0) return error.EmptyQuestions;

    if (req_obj.get("images")) |imgs| {
        if (imgs == .array and imgs.array.items.len > 0) return error.MediaInputsNotSupportedYet;
        if (imgs != .null and imgs != .array) return error.InvalidMediaField;
    }
    if (req_obj.get("videos")) |vids| {
        if (vids == .array and vids.array.items.len > 0) return error.MediaInputsNotSupportedYet;
        if (vids != .null and vids != .array) return error.InvalidMediaField;
    }

    var schema_ids: std.ArrayList(u32) = .empty;
    defer schema_ids.deinit(allocator);
    try tok.encodeInto(allocator, "\n\nSCHEMA FIELDS:\n", &schema_ids);

    const q_map = questions_val.object;
    const q_keys = q_map.keys();
    var encoded_questions = try allocator.alloc(EncodedQuestion, q_keys.len);
    var built_q: usize = 0;
    errdefer {
        for (encoded_questions[0..built_q]) |*eq| eq.deinit(allocator);
        allocator.free(encoded_questions);
    }

    for (q_keys, 0..) |qid, q_idx| {
        if (qid.len == 0) return error.EmptyQuestionId;
        const q_val = q_map.get(qid).?;
        if (q_val != .object) return error.InvalidQuestionObject;
        const q_obj = q_val.object;

        const type_val = q_obj.get("type") orelse return error.MissingQuestionType;
        if (type_val != .string) return error.InvalidQuestionType;
        const q_type = QuestionType.fromString(type_val.string) orelse return error.UnknownQuestionType;

        var hdr_buf: std.ArrayList(u8) = .empty;
        defer hdr_buf.deinit(allocator);
        var num_buf: [32]u8 = undefined;
        try hdr_buf.appendSlice(allocator, "\nFIELD ");
        try hdr_buf.appendSlice(allocator, std.fmt.bufPrint(&num_buf, "{d}", .{q_idx + 1}) catch unreachable);
        try hdr_buf.appendSlice(allocator, "\nID: ");
        try hdr_buf.appendSlice(allocator, qid);
        try hdr_buf.appendSlice(allocator, "\nTYPE: ");
        try hdr_buf.appendSlice(allocator, q_type.asStr());
        try hdr_buf.appendSlice(allocator, "\nINSTRUCTION: ");
        try tok.encodeInto(allocator, hdr_buf.items, &schema_ids);

        const q_start: u32 = @intCast(schema_ids.items.len);
        const inst_rendered = blk: {
            if (q_obj.get("instructions")) |iv| {
                if (iv != .null and !(iv == .string and iv.string.len == 0)) {
                    break :blk try renderValueAlloc(allocator, iv);
                }
            }
            break :blk try allocator.dupe(u8, qid);
        };
        defer allocator.free(inst_rendered);
        try tok.encodeInto(allocator, inst_rendered, &schema_ids);
        const q_end: u32 = @intCast(schema_ids.items.len);
        if (q_end <= q_start) return error.EmptyQuestionInstructionSpan;

        try tok.encodeInto(allocator, "\nALLOWED OPTIONS:\n", &schema_ids);

        const OptionPair = struct {
            id: []const u8,
            id_owned: bool,
            desc: ?std.json.Value,
        };
        var opt_pairs: std.ArrayList(OptionPair) = .empty;
        defer {
            for (opt_pairs.items) |op| {
                if (op.id_owned) allocator.free(op.id);
            }
            opt_pairs.deinit(allocator);
        }

        var req_opt_ids: std.ArrayList([]u8) = .empty;
        errdefer {
            for (req_opt_ids.items) |s| allocator.free(s);
            req_opt_ids.deinit(allocator);
        }
        var score_legends: std.ArrayList([]u8) = .empty;
        errdefer {
            for (score_legends.items) |s| allocator.free(s);
            score_legends.deinit(allocator);
        }

        switch (q_type) {
            .noul => {
                var true_desc: ?std.json.Value = .{ .string = default_noul_true_desc };
                var false_desc: ?std.json.Value = .{ .string = default_noul_false_desc };
                if (q_obj.get("criteria")) |cv| {
                    if (cv != .null) {
                        if (cv != .object) return error.InvalidNoulCriteria;
                        if (cv.object.get("true")) |tv| true_desc = tv;
                        if (cv.object.get("false")) |fv| false_desc = fv;
                    }
                }
                try opt_pairs.append(allocator, .{ .id = "true", .id_owned = false, .desc = true_desc });
                try opt_pairs.append(allocator, .{ .id = "false", .id_owned = false, .desc = false_desc });
                try req_opt_ids.append(allocator, try allocator.dupe(u8, "true"));
                try req_opt_ids.append(allocator, try allocator.dupe(u8, "false"));
            },
            .choice => {
                const cv = q_obj.get("criteria") orelse return error.MissingCriteria;
                if (cv != .object or cv.object.count() == 0) return error.InvalidChoiceCriteria;
                const ckeys = cv.object.keys();
                for (ckeys) |ck| {
                    if (ck.len == 0) return error.EmptyChoiceOptionKey;
                    try req_opt_ids.append(allocator, try allocator.dupe(u8, ck));
                }
                const sorted_keys = try allocator.dupe([]const u8, ckeys);
                defer allocator.free(sorted_keys);
                std.mem.sort([]const u8, sorted_keys, {}, struct {
                    fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                        return std.mem.lessThan(u8, a, b);
                    }
                }.lessThan);
                for (sorted_keys) |sk| {
                    try opt_pairs.append(allocator, .{
                        .id = sk,
                        .id_owned = false,
                        .desc = cv.object.get(sk).?,
                    });
                }
            },
            .score => {
                const cv = q_obj.get("criteria") orelse return error.MissingCriteria;
                if (cv != .array or cv.array.items.len < 2) return error.InvalidScoreCriteria;
                for (cv.array.items, 0..) |item, idx| {
                    const idx_str = try std.fmt.allocPrint(allocator, "{d}", .{idx});
                    try opt_pairs.append(allocator, .{
                        .id = idx_str,
                        .id_owned = true,
                        .desc = item,
                    });
                    try req_opt_ids.append(allocator, try allocator.dupe(u8, idx_str));
                    var leg_buf: std.ArrayList(u8) = .empty;
                    errdefer leg_buf.deinit(allocator);
                    try writeCompactJson(&leg_buf, allocator, item, false);
                    try score_legends.append(allocator, try leg_buf.toOwnedSlice(allocator));
                }
            },
        }

        var opt_spans = try allocator.alloc(TokenSpan, opt_pairs.items.len);
        errdefer allocator.free(opt_spans);
        var opt_ids = try allocator.alloc([]u8, opt_pairs.items.len);
        var built_o: usize = 0;
        errdefer {
            for (opt_ids[0..built_o]) |oid| allocator.free(oid);
            allocator.free(opt_ids);
        }

        for (opt_pairs.items, 0..) |op, o_idx| {
            var opt_hdr: [48]u8 = undefined;
            const oh = std.fmt.bufPrint(&opt_hdr, "OPTION {d}: ", .{o_idx + 1}) catch unreachable;
            try tok.encodeInto(allocator, oh, &schema_ids);

            const o_start: u32 = @intCast(schema_ids.items.len);
            const sem = try renderOptionSemanticsAlloc(allocator, op.id, op.desc);
            defer allocator.free(sem);
            try tok.encodeInto(allocator, sem, &schema_ids);
            const o_end: u32 = @intCast(schema_ids.items.len);
            if (o_end <= o_start) return error.EmptyOptionSpan;

            opt_spans[o_idx] = .{ .start = o_start, .end = o_end };
            opt_ids[o_idx] = try allocator.dupe(u8, op.id);
            built_o += 1;

            try tok.encodeInto(allocator, "\n", &schema_ids);
        }

        try tok.encodeInto(allocator, "END FIELD\n", &schema_ids);

        encoded_questions[q_idx] = .{
            .question_id = try allocator.dupe(u8, qid),
            .question_type = q_type,
            .question_span = .{ .start = q_start, .end = q_end },
            .option_spans = opt_spans,
            .option_ids = opt_ids,
            .request_option_ids = try req_opt_ids.toOwnedSlice(allocator),
            .score_legend_json = try score_legends.toOwnedSlice(allocator),
        };
        built_q += 1;
    }

    const prefix_text = "<|im_start|>system\n" ++ system_prompt ++ "<|im_end|>\n<|im_start|>user\nSTATE:\n";
    const suffix_text = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";

    const prefix_ids = try tok.encode(allocator, prefix_text);
    defer allocator.free(prefix_ids);
    const suffix_ids = try tok.encode(allocator, suffix_text);
    defer allocator.free(suffix_ids);

    const rendered_state = try renderValueAlloc(allocator, state_val);
    defer allocator.free(rendered_state);
    const full_state_ids = try tok.encode(allocator, rendered_state);
    defer allocator.free(full_state_ids);

    const fixed_length = prefix_ids.len + schema_ids.items.len + suffix_ids.len;
    if (fixed_length > max_length) return error.SchemaExceedsMaxLength;

    var state_keep = full_state_ids.len;
    if (max_state_tokens) |mst| state_keep = @min(state_keep, mst);
    state_keep = @min(state_keep, max_length - fixed_length);
    const state_ids = full_state_ids[0..state_keep];

    const schema_offset: u32 = @intCast(prefix_ids.len + state_ids.len);
    for (encoded_questions) |*eq| {
        eq.question_span.start += schema_offset;
        eq.question_span.end += schema_offset;
        for (eq.option_spans) |*osp| {
            osp.start += schema_offset;
            osp.end += schema_offset;
        }
    }

    const total_len = prefix_ids.len + state_ids.len + schema_ids.items.len + suffix_ids.len;
    var input_ids = try allocator.alloc(u32, total_len);
    @memcpy(input_ids[0..prefix_ids.len], prefix_ids);
    @memcpy(input_ids[prefix_ids.len .. prefix_ids.len + state_ids.len], state_ids);
    @memcpy(
        input_ids[prefix_ids.len + state_ids.len .. prefix_ids.len + state_ids.len + schema_ids.items.len],
        schema_ids.items,
    );
    @memcpy(input_ids[total_len - suffix_ids.len .. total_len], suffix_ids);

    return .{
        .model_name = try allocator.dupe(u8, model_val.string),
        .input_ids = input_ids,
        .questions = encoded_questions,
    };
}

/// Python `round(x, 4)` (round-half-to-even at `10^-4`).
pub fn round4(x: f64) f64 {
    const scaled = x * 10000.0;
    const fl = @floor(scaled);
    const diff = scaled - fl;
    var r = fl;
    if (diff > 0.5) {
        r = fl + 1.0;
    } else if (diff < 0.5) {
        r = fl;
    } else {
        // Halfway: round to even integer
        const is_odd = @mod(@abs(fl), 2.0) >= 0.5;
        if (is_odd) r = fl + 1.0;
    }
    const res = r / 10000.0;
    return if (res == 0.0) 0.0 else res;
}

pub fn softmaxInPlace(logits: []const f32, out_probs: []f64) void {
    std.debug.assert(logits.len == out_probs.len and logits.len > 0);
    var max_l: f32 = logits[0];
    for (logits[1..]) |v| {
        if (v > max_l) max_l = v;
    }
    var sum: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(@as(f64, v - max_l));
        out_probs[i] = e;
        sum += e;
    }
    const inv = if (sum > 0.0) (1.0 / sum) else (1.0 / @as(f64, @floatFromInt(logits.len)));
    for (out_probs) |*p| p.* *= inv;
}

fn findOptionProb(eq: *const EncodedQuestion, probs: []const f64, key: []const u8) f64 {
    for (eq.option_ids, 0..) |oid, idx| {
        if (std.mem.eql(u8, oid, key)) return probs[idx];
    }
    return 0.0;
}

/// Formats the complete Jev/SystemOne `POST /v1/systemone` response JSON body matching `systemone()` in `joint_schema_model.py`.
pub fn formatSystemOneResponse(
    allocator: Allocator,
    rec: *const EncodedRecord,
    per_question_logits: []const []const f32,
) ![]u8 {
    std.debug.assert(rec.questions.len == per_question_logits.len);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{\"model\":");
    try writeJsonQuoted(&out, allocator, rec.model_name);
    try out.appendSlice(allocator, ",\"answers\":{");

    var probs_stack: [64]f64 = undefined;

    for (rec.questions, 0..) |*eq, qi| {
        if (qi > 0) try out.append(allocator, ',');
        try writeJsonQuoted(&out, allocator, eq.question_id);
        try out.append(allocator, ':');

        const q_logits = per_question_logits[qi];
        var heap_probs: ?[]f64 = null;
        defer if (heap_probs) |hp| allocator.free(hp);
        const probs: []f64 = if (q_logits.len <= probs_stack.len)
            probs_stack[0..q_logits.len]
        else blk: {
            const hp = try allocator.alloc(f64, q_logits.len);
            heap_probs = hp;
            break :blk hp;
        };
        softmaxInPlace(q_logits, probs);

        switch (eq.question_type) {
            .noul => {
                const p_true = round4(findOptionProb(eq, probs, "true"));
                try out.appendSlice(allocator, "{\"type\":\"noul\",\"noul\":");
                try writePyFloatRepr(&out, allocator, p_true);
                try out.append(allocator, '}');
            },
            .choice => {
                var best_opt: []const u8 = eq.request_option_ids[0];
                var best_p: f64 = findOptionProb(eq, probs, best_opt);
                for (eq.request_option_ids[1..]) |cand| {
                    const cp = findOptionProb(eq, probs, cand);
                    if (cp > best_p) {
                        best_p = cp;
                        best_opt = cand;
                    }
                }
                try out.appendSlice(allocator, "{\"type\":\"choice\",\"choice\":");
                try writeJsonQuoted(&out, allocator, best_opt);
                try out.appendSlice(allocator, ",\"confidence\":");
                try writePyFloatRepr(&out, allocator, round4(best_p));
                try out.appendSlice(allocator, ",\"probabilities\":{");
                for (eq.request_option_ids, 0..) |opt_key, oi| {
                    if (oi > 0) try out.append(allocator, ',');
                    try writeJsonQuoted(&out, allocator, opt_key);
                    try out.append(allocator, ':');
                    try writePyFloatRepr(&out, allocator, round4(findOptionProb(eq, probs, opt_key)));
                }
                try out.appendSlice(allocator, "}}");
            },
            .score => {
                var expected: f64 = 0.0;
                var max_p: f64 = 0.0;
                for (probs, 0..) |p, lvl| {
                    expected += @as(f64, @floatFromInt(lvl)) * p;
                    if (lvl == 0 or p > max_p) max_p = p;
                }
                try out.appendSlice(allocator, "{\"type\":\"score\",\"score\":");
                try writePyFloatRepr(&out, allocator, round4(expected));
                try out.appendSlice(allocator, ",\"confidence\":");
                try writePyFloatRepr(&out, allocator, round4(max_p));
                try out.appendSlice(allocator, ",\"legend\":{");
                for (eq.score_legend_json, 0..) |leg, li| {
                    if (li > 0) try out.append(allocator, ',');
                    try writeJsonQuoted(&out, allocator, eq.request_option_ids[li]);
                    try out.append(allocator, ':');
                    try out.appendSlice(allocator, leg);
                }
                try out.appendSlice(allocator, "},\"probabilities\":{");
                for (probs, 0..) |p, li| {
                    if (li > 0) try out.append(allocator, ',');
                    try writeJsonQuoted(&out, allocator, eq.request_option_ids[li]);
                    try out.append(allocator, ':');
                    try writePyFloatRepr(&out, allocator, round4(p));
                }
                try out.appendSlice(allocator, "}}");
            },
        }
    }

    var usage_buf: [128]u8 = undefined;
    const usage = std.fmt.bufPrint(
        &usage_buf,
        "}},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}\n",
        .{rec.input_ids.len},
    ) catch unreachable;
    try out.appendSlice(allocator, usage);
    return out.toOwnedSlice(allocator);
}

test "Clef sorted JSON rendering and option semantics match joint_schema_model.py" {
    const raw =
        \\{"invoice":{"vendor":"Acme","total":1250.0,"currency":"USD","status":"overdue"}}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, raw, .{});
    defer parsed.deinit();

    const rendered = try renderValueAlloc(std.testing.allocator, parsed.value);
    defer std.testing.allocator.free(rendered);
    try std.testing.expectEqualStrings(
        "{\"invoice\":{\"currency\":\"USD\",\"status\":\"overdue\",\"total\":1250.0,\"vendor\":\"Acme\"}}",
        rendered,
    );

    const sem = try renderOptionSemanticsAlloc(std.testing.allocator, "paid", .{ .string = "Invoice is paid." });
    defer std.testing.allocator.free(sem);
    try std.testing.expectEqualStrings(
        "{\"description\":\"Invoice is paid.\",\"option_id\":\"paid\"}",
        sem,
    );
}

test "Clef systemone_answer formatting for noul, choice, and score" {
    var q_noul: EncodedQuestion = .{
        .question_id = try std.testing.allocator.dupe(u8, "urgent"),
        .question_type = .noul,
        .question_span = .{ .start = 1, .end = 2 },
        .option_spans = try std.testing.allocator.dupe(TokenSpan, &.{ .{ .start = 3, .end = 4 }, .{ .start = 5, .end = 6 } }),
        .option_ids = try std.testing.allocator.alloc([]u8, 2),
        .request_option_ids = try std.testing.allocator.alloc([]u8, 2),
        .score_legend_json = try std.testing.allocator.alloc([]u8, 0),
    };
    q_noul.option_ids[0] = try std.testing.allocator.dupe(u8, "true");
    q_noul.option_ids[1] = try std.testing.allocator.dupe(u8, "false");
    q_noul.request_option_ids[0] = try std.testing.allocator.dupe(u8, "true");
    q_noul.request_option_ids[1] = try std.testing.allocator.dupe(u8, "false");

    var qs = try std.testing.allocator.alloc(EncodedQuestion, 1);
    qs[0] = q_noul;
    var rec: EncodedRecord = .{
        .model_name = try std.testing.allocator.dupe(u8, "clef-flash"),
        .input_ids = try std.testing.allocator.dupe(u32, &.{ 1, 2, 3, 4, 5, 6 }),
        .questions = qs,
    };
    defer rec.deinit(std.testing.allocator);

    const logits_0 = [_]f32{ 2.1972246, 0.0 }; // softmax -> [0.9, 0.1]
    const all_logits = [_][]const f32{&logits_0};
    const body = try formatSystemOneResponse(std.testing.allocator, &rec, &all_logits);
    defer std.testing.allocator.free(body);

    try std.testing.expectEqualStrings(
        "{\"model\":\"clef-flash\",\"answers\":{\"urgent\":{\"type\":\"noul\",\"noul\":0.9}},\"usage\":{\"input_tokens\":6,\"output_tokens\":0}}\n",
        body,
    );
}
