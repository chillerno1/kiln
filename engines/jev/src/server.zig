//! HTTP/1.1 Server & `/v1/systemone` Wire Protocol for Jevos (`engines/jev/`).
//! Implements 100% TypeSafe Jev / `feder-cr/jev` wire compatibility:
//!   - `POST /v1/systemone` (`noul`, `choice`, `score`, `jev-*` aliases, `Server-Timing`, optional `Bearer` auth)
//!   - `GET  /v1/models`
//!   - `GET  /health` (with Metal 4.0 NAX runtime telemetry & LRU state snapshot metrics)
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;
const engine_mod = @import("engine.zig");
const decision = @import("decision.zig");

pub const max_state_bytes: usize = 256_000;
pub const max_questions: usize = 1024;
pub const max_text_chars: usize = 8000;
pub const max_choice_options: usize = 26;
pub const min_score_levels: usize = 2;
pub const max_score_levels: usize = 10;

pub const ServerConfig = struct {
    host: []const u8 = "127.0.0.1",
    port: u16 = 8017,
    max_ctx: ?u32 = null,
    api_key: []const u8 = "",
};

pub const Timing = struct {
    parse_ms: f64 = 0.0,
    validate_ms: f64 = 0.0,
    tokenize_ms: f64 = 0.0,
    queue_ms: f64 = 0.0,
    inference_ms: f64 = 0.0,
    respond_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
};

pub const EvalOutput = struct {
    status: u16,
    json_body: []u8,
    timing: Timing = .{},

    pub fn deinit(self: *EvalOutput, allocator: Allocator) void {
        allocator.free(self.json_body);
        self.* = undefined;
    }
};

const QuestionKind = enum {
    boolean,
    choice,
    score,
};

const NativeQuestion = struct {
    id: []const u8,
    kind: QuestionKind,
    instructions: []u8,
    described: [][]u8, // choice: described options; score: described levels; boolean: validation texts
    options: [][]const u8, // choice: raw option keys in insertion order
    legend_json: [][]u8, // score: raw JSON representation of each level
};

fn isJsonTruthful(v: std.json.Value) bool {
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |i| i != 0,
        .float => |f| f != 0.0,
        .number_string => |ns| !std.mem.eql(u8, ns, "0") and !std.mem.eql(u8, ns, "-0"),
        .string => |s| s.len > 0,
        .array => |a| a.items.len > 0,
        .object => |o| o.count() > 0,
    };
}

fn isStructuredValue(v: std.json.Value, allow_null: bool, depth: usize) bool {
    if (depth >= 100) return false;
    return switch (v) {
        .null => allow_null,
        .string => true,
        .array => |arr| blk: {
            for (arr.items) |item| {
                if (!checkJsonDepth(item, depth + 1)) break :blk false;
            }
            break :blk true;
        },
        .object => |obj| blk: {
            for (obj.values()) |item| {
                if (!checkJsonDepth(item, depth + 1)) break :blk false;
            }
            break :blk true;
        },
        else => false,
    };
}

fn checkJsonDepth(v: std.json.Value, depth: usize) bool {
    if (depth >= 100) return false;
    return switch (v) {
        .array => |arr| blk: {
            for (arr.items) |item| {
                if (!checkJsonDepth(item, depth + 1)) break :blk false;
            }
            break :blk true;
        },
        .object => |obj| blk: {
            for (obj.values()) |item| {
                if (!checkJsonDepth(item, depth + 1)) break :blk false;
            }
            break :blk true;
        },
        else => true,
    };
}

fn hasOnlyAllowedKeys(obj: std.json.ObjectMap, allowed: []const []const u8) bool {
    for (obj.keys()) |k| {
        var ok = false;
        for (allowed) |a| {
            if (std.mem.eql(u8, k, a)) {
                ok = true;
                break;
            }
        }
        if (!ok) return false;
    }
    return true;
}

fn makeErrorJson(
    allocator: Allocator,
    err_type: []const u8,
    loc: []const []const u8,
    msg: []const u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"detail\":[{\"type\":");
    try decision.writeJsonQuoted(&out, allocator, err_type);
    try out.appendSlice(allocator, ",\"loc\":[");
    for (loc, 0..) |part, i| {
        if (i > 0) try out.append(allocator, ',');
        try decision.writeJsonQuoted(&out, allocator, part);
    }
    try out.appendSlice(allocator, "],\"msg\":");
    try decision.writeJsonQuoted(&out, allocator, msg);
    try out.appendSlice(allocator, "}]}");
    return out.toOwnedSlice(allocator);
}

fn checkTextFieldLen(text: []const u8) ?[]const u8 {
    const stripped = decision.pyStrip(text);
    const n = decision.utf8CodepointLen(stripped);
    if (n < 1) return "String should have at least 1 character";
    if (n > max_text_chars) return "String should have at most 8000 characters";
    return null;
}

/// Evaluates a raw JSON `/v1/systemone` request body against `eng`, returning HTTP status + JSON body + timing.
pub fn evaluateSystemOneBytes(
    allocator: Allocator,
    eng: *engine_mod.Engine,
    raw_body: []const u8,
    max_ctx_override: ?u32,
) !EvalOutput {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const t0 = engine_mod.monotonicMs();
    if (raw_body.len == 0) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "missing", &.{"body"}, "Field required"),
        };
    }
    if (!std.unicode.utf8ValidateSlice(raw_body)) {
        return .{
            .status = 400,
            .json_body = try allocator.dupe(u8, "{\"detail\":\"There was an error parsing the body\"}"),
        };
    }

    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, raw_body, .{
        .duplicate_field_behavior = .use_last,
    }) catch {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "json_invalid", &.{"body"}, "JSON decode error"),
        };
    };
    const t_parse = engine_mod.monotonicMs();

    if (parsed != .object) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "model_attributes_type", &.{"body"}, "Input should be a valid dictionary or object to extract fields from"),
        };
    }
    const root_obj = parsed.object;
    if (!hasOnlyAllowedKeys(root_obj, &.{ "state", "model", "questions" })) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "extra_forbidden", &.{"body"}, "Extra inputs are not permitted"),
        };
    }

    const state_val = root_obj.get("state") orelse {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "missing", &.{ "body", "state" }, "Field required"),
        };
    };
    if (!isStructuredValue(state_val, false, 1)) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "state" }, "State must be a string, list, or dictionary"),
        };
    }

    const model_val = root_obj.get("model") orelse {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "missing", &.{ "body", "model" }, "Field required"),
        };
    };
    if (model_val != .string or model_val.string.len == 0) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "string_type", &.{ "body", "model" }, "Input should be a valid non-empty string"),
        };
    }
    const requested_model = model_val.string;
    if (!std.mem.eql(u8, requested_model, eng.served_name) and !std.mem.startsWith(u8, requested_model, "jev-")) {
        const msg = try std.fmt.allocPrint(
            arena,
            "Unknown model '{s}': this server answers as '{s}' and accepts any 'jev-*' alias",
            .{ requested_model, eng.served_name },
        );
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "model" }, msg),
        };
    }

    const qs_val = root_obj.get("questions") orelse {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "missing", &.{ "body", "questions" }, "Field required"),
        };
    };
    if (qs_val != .object or qs_val.object.count() == 0) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "too_short", &.{ "body", "questions" }, "Dictionary should have at least 1 item"),
        };
    }
    if (qs_val.object.count() > max_questions) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "too_long", &.{ "body", "questions" }, "Dictionary should have at most 1024 items"),
        };
    }

    var native_qs = try arena.alloc(NativeQuestion, qs_val.object.count());
    for (qs_val.object.keys(), qs_val.object.values(), 0..) |qid, qv, qi| {
        if (decision.pyStrip(qid).len == 0 or decision.utf8CodepointLen(qid) > 128) {
            return .{
                .status = 422,
                .json_body = try makeErrorJson(allocator, "value_error", &.{"body"}, "Value error, Question IDs must have 1-128 nonblank characters"),
            };
        }
        if (qv != .object) {
            return .{
                .status = 422,
                .json_body = try makeErrorJson(allocator, "model_attributes_type", &.{ "body", "questions", qid }, "Input should be a valid dictionary"),
            };
        }
        const qobj = qv.object;
        if (!hasOnlyAllowedKeys(qobj, &.{ "type", "instructions", "criteria" })) {
            return .{
                .status = 422,
                .json_body = try makeErrorJson(allocator, "extra_forbidden", &.{ "body", "questions", qid }, "Extra inputs are not permitted"),
            };
        }
        const tval = qobj.get("type") orelse {
            return .{
                .status = 422,
                .json_body = try makeErrorJson(allocator, "union_tag_not_found", &.{ "body", "questions", qid }, "Unable to extract tag using discriminator 'type'"),
            };
        };
        if (tval != .string) {
            return .{
                .status = 422,
                .json_body = try makeErrorJson(allocator, "union_tag_invalid", &.{ "body", "questions", qid }, "Invalid question type"),
            };
        }
        const tag = tval.string;

        var inst_str: []u8 = &.{};
        if (qobj.get("instructions")) |ins| {
            if (!isStructuredValue(ins, true, 1)) {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "instructions" }, "Invalid instructions"),
                };
            }
            if (isJsonTruthful(ins)) {
                inst_str = decision.textOf(arena, ins) catch {
                    return .{
                        .status = 422,
                        .json_body = try makeErrorJson(allocator, "value_error", &.{"body"}, "Out of range float values are not JSON compliant"),
                    };
                };
            }
        }

        const crit_opt = qobj.get("criteria");
        if (std.mem.eql(u8, tag, "noul")) {
            if (inst_str.len == 0) inst_str = try arena.dupe(u8, decision.default_noul_instruction);
            if (checkTextFieldLen(inst_str)) |msg| {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "boolean", "instructions" }, msg),
                };
            }
            var desc_list: std.ArrayList([]u8) = .empty;
            if (crit_opt) |crit| {
                if (crit != .null) {
                    if (crit != .object or !hasOnlyAllowedKeys(crit.object, &.{ "true", "false" })) {
                        return .{
                            .status = 422,
                            .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "noul", "criteria" }, "Invalid noul criteria"),
                        };
                    }
                    for ([_][]const u8{ "true", "false" }) |ck| {
                        if (crit.object.get(ck)) |cv| {
                            if (!isStructuredValue(cv, true, 1)) {
                                return .{
                                    .status = 422,
                                    .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "noul", "criteria", ck }, "Invalid criteria value"),
                                };
                            }
                            const is_blank = (cv == .null) or (cv == .string and cv.string.len == 0);
                            if (!is_blank) {
                                const txt = try decision.textOf(arena, cv);
                                const pref = if (std.mem.eql(u8, ck, "true")) "Yes. " else "No. ";
                                const full = try std.fmt.allocPrint(arena, "{s}{s}", .{ pref, txt });
                                if (checkTextFieldLen(full)) |msg| {
                                    return .{
                                        .status = 422,
                                        .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "boolean", ck }, msg),
                                    };
                                }
                                try desc_list.append(arena, full);
                            }
                        }
                    }
                }
            }
            native_qs[qi] = .{
                .id = qid,
                .kind = .boolean,
                .instructions = inst_str,
                .described = try desc_list.toOwnedSlice(arena),
                .options = &.{},
                .legend_json = &.{},
            };
        } else if (std.mem.eql(u8, tag, "choice")) {
            if (inst_str.len == 0) inst_str = try arena.dupe(u8, decision.default_choice_instruction);
            if (checkTextFieldLen(inst_str)) |msg| {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "choice", "instructions" }, msg),
                };
            }
            const crit = crit_opt orelse {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "missing", &.{ "body", "questions", qid, "choice", "criteria" }, "Field required"),
                };
            };
            if (crit != .object) {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "dict_type", &.{ "body", "questions", qid, "choice", "criteria" }, "Input should be a valid dictionary"),
                };
            }
            const count = crit.object.count();
            if (count < 2 or count > max_choice_options) {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "choice" }, "Choice requires 2 to 26 options"),
                };
            }
            var opts = try arena.alloc([]const u8, count);
            var descs = try arena.alloc([]u8, count);
            for (crit.object.keys(), crit.object.values(), 0..) |okey, oval, oi| {
                if (decision.pyStrip(okey).len == 0) {
                    return .{
                        .status = 422,
                        .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "choice" }, "Choice option names must not be blank"),
                    };
                }
                if (!isStructuredValue(oval, true, 1)) {
                    return .{
                        .status = 422,
                        .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "choice", "criteria", okey }, "Invalid choice option description"),
                    };
                }
                opts[oi] = okey;
                const is_blank = (oval == .null) or (oval == .string and oval.string.len == 0);
                descs[oi] = if (is_blank)
                    try arena.dupe(u8, okey)
                else
                    try std.fmt.allocPrint(arena, "{s}: {s}", .{ okey, try decision.textOf(arena, oval) });
                if (checkTextFieldLen(descs[oi])) |msg| {
                    return .{
                        .status = 422,
                        .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "choice", "options" }, msg),
                    };
                }
            }
            native_qs[qi] = .{
                .id = qid,
                .kind = .choice,
                .instructions = inst_str,
                .described = descs,
                .options = opts,
                .legend_json = &.{},
            };
        } else if (std.mem.eql(u8, tag, "score")) {
            if (inst_str.len == 0) inst_str = try arena.dupe(u8, decision.default_score_instruction);
            if (checkTextFieldLen(inst_str)) |msg| {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "score", "instructions" }, msg),
                };
            }
            const crit = crit_opt orelse {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "missing", &.{ "body", "questions", qid, "score", "criteria" }, "Field required"),
                };
            };
            if (crit != .array) {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "list_type", &.{ "body", "questions", qid, "score", "criteria" }, "Input should be a valid list"),
                };
            }
            const count = crit.array.items.len;
            if (count < min_score_levels or count > max_score_levels) {
                return .{
                    .status = 422,
                    .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "score" }, "Score requires 2 to 10 ordered levels"),
                };
            }
            var descs = try arena.alloc([]u8, count);
            var legends = try arena.alloc([]u8, count);
            for (crit.array.items, 0..) |lvl, li| {
                if (!isStructuredValue(lvl, false, 1)) {
                    return .{
                        .status = 422,
                        .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "score", "criteria" }, "Invalid score level"),
                    };
                }
                descs[li] = try decision.textOf(arena, lvl);
                if (checkTextFieldLen(descs[li])) |msg| {
                    return .{
                        .status = 422,
                        .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "score", "levels" }, msg),
                    };
                }
                const stripped_i = decision.pyStrip(descs[li]);
                for (descs[0..li]) |prev| {
                    if (std.mem.eql(u8, decision.pyStrip(prev), stripped_i)) {
                        return .{
                            .status = 422,
                            .json_body = try makeErrorJson(allocator, "value_error", &.{ "body", "questions", qid, "score" }, "Value error, Levels must have distinct descriptions"),
                        };
                    }
                }
                legends[li] = try decision.pyJsonDumps(arena, lvl, .{
                    .indent = null,
                    .sort_keys = false,
                    .item_sep = ",",
                    .key_sep = ":",
                    .allow_nan = true,
                });
            }
            native_qs[qi] = .{
                .id = qid,
                .kind = .score,
                .instructions = inst_str,
                .described = descs,
                .options = &.{},
                .legend_json = legends,
            };
        } else {
            return .{
                .status = 422,
                .json_body = try makeErrorJson(allocator, "union_tag_invalid", &.{ "body", "questions", qid }, "Expected 'noul', 'choice', or 'score'"),
            };
        }
    }

    // Validate state non-emptiness and 256 KB limit.
    if (!isJsonTruthful(state_val) or (state_val == .string and decision.pyStrip(state_val.string).len == 0)) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "value_error", &.{"body"}, "Value error, State must not be empty"),
        };
    }
    const state_wire_rendered = decision.pyJsonDumps(arena, state_val, .{
        .indent = null,
        .sort_keys = false,
        .item_sep = ", ",
        .key_sep = ": ",
        .allow_nan = false,
    }) catch {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "value_error", &.{"body"}, "Value error, Out of range float values are not JSON compliant"),
        };
    };
    if (state_wire_rendered.len > max_state_bytes) {
        return .{
            .status = 422,
            .json_body = try makeErrorJson(allocator, "value_error", &.{"body"}, "Value error, State exceeds 256 KB; no silent truncation"),
        };
    }

    const t_validate = engine_mod.monotonicMs();

    // Expand all questions into binary instructions (`noul` = 1, `choice` = N, `score` = L - 1).
    const PromptMap = struct {
        q_idx: usize,
        instruction: []const u8,
    };
    var prompt_maps: std.ArrayList(PromptMap) = .empty;
    for (native_qs, 0..) |nq, k| {
        switch (nq.kind) {
            .boolean => try prompt_maps.append(arena, .{ .q_idx = k, .instruction = nq.instructions }),
            .choice => {
                for (decision.choice_phrasings) |phr| {
                    for (0..nq.described.len) |oi| {
                        const inst = try decision.choiceInstructions(arena, nq.instructions, nq.described, oi, phr);
                        try prompt_maps.append(arena, .{ .q_idx = k, .instruction = inst });
                    }
                }
            },
            .score => {
                for (decision.score_phrasings) |phr| {
                    for (1..nq.described.len) |li| {
                        const inst = try decision.scoreInstructions(arena, nq.instructions, nq.described, li, phr);
                        try prompt_maps.append(arena, .{ .q_idx = k, .instruction = inst });
                    }
                }
            },
        }
    }

    const state_text = try decision.renderState(arena, state_val);
    const inst_list = try arena.alloc([]const u8, prompt_maps.items.len);
    for (prompt_maps.items, 0..) |pm, i| inst_list[i] = pm.instruction;

    var rt = try decision.tokenizeRequest(arena, &eng.tok, state_text, inst_list);
    defer rt.deinit(arena);

    const ctx_limit: usize = max_ctx_override orelse eng.max_ctx;
    for (rt.prompts, 0..) |ptoks, i| {
        if (ptoks.len == 0 or ptoks.len > ctx_limit) {
            const qid = native_qs[prompt_maps.items[i].q_idx].id;
            const msg = try std.fmt.allocPrint(
                arena,
                "Question {s}: {d} tokens exceeds the context limit {d} (--ctx); no truncation",
                .{ qid, ptoks.len, ctx_limit },
            );
            return .{
                .status = 422,
                .json_body = try makeErrorJson(allocator, "value_error", &.{"body"}, msg),
            };
        }
    }
    const t_tok = engine_mod.monotonicMs();

    var compiled_tokens: usize = 0;
    for (rt.prompts) |ptoks| compiled_tokens += ptoks.len;
    const shared_state = if (rt.prompts.len > 1) rt.state_len else 0;
    const input_tokens = compiled_tokens - shared_state * (rt.prompts.len - 1);

    const scored = try eng.scoreRequest(arena, &rt);
    const t_infer = engine_mod.monotonicMs();

    var per_q = try arena.alloc(std.ArrayList(f64), native_qs.len);
    for (per_q) |*lst| lst.* = .empty;
    for (prompt_maps.items, 0..) |pm, i| {
        try per_q[pm.q_idx].append(arena, scored.ps[i]);
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);

    try out.appendSlice(allocator, "{\"model\":");
    try decision.writeJsonQuoted(&out, allocator, eng.served_name);
    try out.appendSlice(allocator, ",\"answers\":{");

    for (native_qs, 0..) |nq, k| {
        if (k > 0) try out.append(allocator, ',');
        try decision.writeJsonQuoted(&out, allocator, nq.id);
        switch (nq.kind) {
            .boolean => {
                try out.appendSlice(allocator, ":{\"type\":\"noul\",\"noul\":");
                try decision.writePyFloatRepr(&out, allocator, per_q[k].items[0]);
                try out.append(allocator, '}');
            },
            .choice => {
                var ca = try decision.choose(arena, per_q[k].items, nq.options.len);
                defer ca.deinit(arena);
                try out.appendSlice(allocator, ":{\"type\":\"choice\",\"choice\":");
                try decision.writeJsonQuoted(&out, allocator, nq.options[ca.best]);
                try out.appendSlice(allocator, ",\"probabilities\":{");
                for (nq.options, 0..) |opt_name, oi| {
                    if (oi > 0) try out.append(allocator, ',');
                    try decision.writeJsonQuoted(&out, allocator, opt_name);
                    try out.append(allocator, ':');
                    try decision.writePyFloatRepr(&out, allocator, ca.probabilities[oi]);
                }
                try out.appendSlice(allocator, "},\"confidence\":");
                try decision.writePyFloatRepr(&out, allocator, ca.confidence);
                try out.append(allocator, '}');
            },
            .score => {
                var sa = try decision.rate(arena, per_q[k].items, nq.legend_json.len);
                defer sa.deinit(arena);
                try out.appendSlice(allocator, ":{\"type\":\"score\",\"score\":");
                try decision.writePyFloatRepr(&out, allocator, sa.score);
                try out.appendSlice(allocator, ",\"legend\":{");
                for (nq.legend_json, 0..) |leg, li| {
                    var idx_buf: [16]u8 = undefined;
                    const idx_s = std.fmt.bufPrint(&idx_buf, "{s}\"{d}\":", .{ if (li > 0) "," else "", li }) catch unreachable;
                    try out.appendSlice(allocator, idx_s);
                    try out.appendSlice(allocator, leg);
                }
                try out.appendSlice(allocator, "},\"probabilities\":{");
                for (sa.probabilities, 0..) |prob, li| {
                    var idx_buf: [16]u8 = undefined;
                    const idx_s = std.fmt.bufPrint(&idx_buf, "{s}\"{d}\":", .{ if (li > 0) "," else "", li }) catch unreachable;
                    try out.appendSlice(allocator, idx_s);
                    try decision.writePyFloatRepr(&out, allocator, prob);
                }
                try out.appendSlice(allocator, "},\"confidence\":");
                try decision.writePyFloatRepr(&out, allocator, sa.confidence);
                try out.append(allocator, '}');
            },
        }
    }

    var usage_buf: [96]u8 = undefined;
    const usage_s = std.fmt.bufPrint(
        &usage_buf,
        "}},\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}",
        .{input_tokens},
    ) catch unreachable;
    try out.appendSlice(allocator, usage_s);

    const t_end = engine_mod.monotonicMs();
    return .{
        .status = 200,
        .json_body = try out.toOwnedSlice(allocator),
        .timing = .{
            .parse_ms = t_parse - t0,
            .validate_ms = t_validate - t_parse,
            .tokenize_ms = t_tok - t_validate,
            .queue_ms = scored.queue_ms,
            .inference_ms = scored.gpu_ms,
            .respond_ms = t_end - t_infer,
            .total_ms = t_end - t0,
        },
    };
}

pub const Server = struct {
    allocator: Allocator,
    cfg: ServerConfig,
    eng: *engine_mod.Engine,

    pub fn init(allocator: Allocator, cfg: ServerConfig, eng: *engine_mod.Engine) Server {
        return .{
            .allocator = allocator,
            .cfg = cfg,
            .eng = eng,
        };
    }

    pub fn serve(self: *Server, io: std.Io) !void {
        const addr = try std.Io.net.IpAddress.parse(self.cfg.host, self.cfg.port);
        var listener = try addr.listen(io, .{ .reuse_address = true });
        defer listener.deinit(io);

        std.debug.print(
            "kiln jev: serving {s} on {f} (device={s}, ctx={d}, state_cache={d})\n",
            .{
                self.eng.served_name,
                listener.socket.address,
                self.eng.ctx.deviceName(),
                self.cfg.max_ctx orelse self.eng.max_ctx,
                self.eng.snaps.max_count,
            },
        );

        const ConnCtx = struct {
            srv: *Server,
            io: std.Io,
        };
        var cctx: ConnCtx = .{ .srv = self, .io = io };

        while (true) {
            const stream = listener.accept(io) catch |err| switch (err) {
                error.ConnectionAborted => continue,
                else => return err,
            };
            const t = std.Thread.spawn(.{}, handleStream, .{ &cctx, stream }) catch {
                stream.close(io);
                continue;
            };
            t.detach();
        }
    }

    fn handleStream(cctx: anytype, stream: std.Io.net.Stream) void {
        defer stream.close(cctx.io);
        const fd = stream.socket.handle;

        var arena_state = std.heap.ArenaAllocator.init(cctx.srv.allocator);
        defer arena_state.deinit();
        const alloc = arena_state.allocator();

        var raw: std.ArrayList(u8) = .empty;
        var tmp: [16384]u8 = undefined;
        var header_end: ?usize = null;
        var content_len: usize = 0;

        while (true) {
            const n = c.recv(fd, &tmp, tmp.len, 0);
            if (n <= 0) return;
            raw.appendSlice(alloc, tmp[0..@intCast(n)]) catch return;
            if (raw.items.len > (4 << 20)) return;
            if (header_end == null) {
                if (std.mem.indexOf(u8, raw.items, "\r\n\r\n")) |pos| {
                    header_end = pos + 4;
                    content_len = parseContentLength(raw.items[0..pos]);
                }
            }
            if (header_end) |he| {
                if (raw.items.len >= he + content_len) break;
            }
        }

        const he = header_end orelse return;
        const head = raw.items[0 .. he - 4];
        const body = raw.items[he .. he + content_len];

        const line_end = std.mem.indexOf(u8, head, "\r\n") orelse head.len;
        var parts = std.mem.tokenizeScalar(u8, head[0..line_end], ' ');
        const method = parts.next() orelse return;
        const target = parts.next() orelse return;
        const path = if (std.mem.indexOfScalar(u8, target, '?')) |q| target[0..q] else target;

        cctx.srv.dispatchPreRead(fd, method, path, head, body);
    }

    /// Dispatches a pre-read HTTP/1.1 request (used by both `kiln jev serve` and the unified `kiln serve` gateway).
    pub fn dispatchPreRead(
        self: *Server,
        fd: c.fd_t,
        method: []const u8,
        path: []const u8,
        raw_headers: []const u8,
        body: []const u8,
    ) void {
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const alloc = arena_state.allocator();

        if (std.mem.eql(u8, path, "/health")) {
            if (!std.mem.eql(u8, method, "GET")) {
                writeMethodNotAllowed(fd, "GET");
                return;
            }
            var out: std.Io.Writer.Allocating = .init(alloc);
            std.json.Stringify.value(.{
                .status = "ready",
                .model = self.eng.served_name,
                .engine = .{
                    .runtime = "kiln-metal4-nax",
                    .device = self.eng.ctx.deviceName(),
                    .layers = self.eng.n_layers,
                    .d_model = self.eng.d_model,
                    .state_snapshots = self.eng.snapshotStats(),
                },
            }, .{}, &out.writer) catch return;
            writeHttpJson(fd, 200, "OK", null, out.written());
            return;
        }

        if (std.mem.eql(u8, path, "/v1/models")) {
            if (!std.mem.eql(u8, method, "GET")) {
                writeMethodNotAllowed(fd, "GET");
                return;
            }
            if (!self.checkAuthorized(raw_headers, fd)) return;
            var out: std.Io.Writer.Allocating = .init(alloc);
            const alias_desc = std.fmt.allocPrint(
                alloc,
                "Compatibility alias: answered by {s} on this server.",
                .{self.eng.served_name},
            ) catch return;
            const ModelEntry = struct {
                name: []const u8,
                id: []const u8,
                object: []const u8 = "model",
                modality: []const u8 = "decision",
                description: []const u8,
            };
            const list = [_]ModelEntry{
                .{
                    .name = self.eng.served_name,
                    .id = self.eng.served_name,
                    .description = "Typed decisions read from the option logits of a local model; no text is generated.",
                },
                .{
                    .name = "jev-latest",
                    .id = "jev-latest",
                    .description = alias_desc,
                },
            };
            std.json.Stringify.value(.{
                .object = "list",
                .models = list,
                .data = list,
            }, .{}, &out.writer) catch return;
            writeHttpJson(fd, 200, "OK", null, out.written());
            return;
        }

        if (std.mem.eql(u8, path, "/v1/systemone")) {
            if (!std.mem.eql(u8, method, "POST")) {
                writeMethodNotAllowed(fd, "POST");
                return;
            }
            if (body.len > 0 and !hasJsonContentType(raw_headers)) {
                if (!self.checkAuthorized(raw_headers, fd)) return;
                const err_body = makeErrorJson(alloc, "model_attributes_type", &.{"body"}, "Content-Type must be application/json") catch return;
                writeHttpJson(fd, 422, "Unprocessable Entity", null, err_body);
                return;
            }
            if (!self.checkAuthorized(raw_headers, fd)) return;

            var res = evaluateSystemOneBytes(self.allocator, self.eng, body, self.cfg.max_ctx) catch {
                const msg = "Internal Server Error";
                writeHttpRaw(fd, 500, "Internal Server Error", "text/plain; charset=utf-8", null, msg);
                return;
            };
            defer res.deinit(self.allocator);

            var st_buf: [256]u8 = undefined;
            const st_hdr: ?[]const u8 = if (res.status == 200)
                std.fmt.bufPrint(
                    &st_buf,
                    "Server-Timing: parse;dur={d:.2}, validate;dur={d:.2}, tokenize;dur={d:.2}, queue;dur={d:.2}, inference;dur={d:.2}, respond;dur={d:.2}, total;dur={d:.2}\r\n",
                    .{
                        res.timing.parse_ms,
                        res.timing.validate_ms,
                        res.timing.tokenize_ms,
                        res.timing.queue_ms,
                        res.timing.inference_ms,
                        res.timing.respond_ms,
                        res.timing.total_ms,
                    },
                ) catch null
            else
                null;

            const status_text = switch (res.status) {
                200 => "OK",
                400 => "Bad Request",
                422 => "Unprocessable Entity",
                else => "Error",
            };
            writeHttpJson(fd, res.status, status_text, st_hdr, res.json_body);
            return;
        }

        writeHttpJson(fd, 404, "Not Found", null, "{\"detail\":\"Not Found\"}");
    }

    fn checkAuthorized(self: *const Server, raw_headers: []const u8, fd: c.fd_t) bool {
        if (self.cfg.api_key.len == 0) return true;
        if (findHeaderValue(raw_headers, "Authorization")) |auth| {
            if (std.mem.startsWith(u8, auth, "Bearer ") and std.mem.eql(u8, auth["Bearer ".len..], self.cfg.api_key)) {
                return true;
            }
        }
        writeHttpRaw(
            fd,
            401,
            "Unauthorized",
            "application/json",
            "WWW-Authenticate: Bearer\r\n",
            "{\"detail\":\"Missing or invalid API key\"}",
        );
        return false;
    }
};

fn findHeaderValue(headers: []const u8, target_name: []const u8) ?[]const u8 {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, target_name)) {
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
        }
    }
    return null;
}

fn hasJsonContentType(headers: []const u8) bool {
    const ct_raw = findHeaderValue(headers, "Content-Type") orelse return false;
    const semi = std.mem.indexOfScalar(u8, ct_raw, ';') orelse ct_raw.len;
    const ct = std.mem.trim(u8, ct_raw[0..semi], " \t");
    const slash = std.mem.indexOfScalar(u8, ct, '/') orelse return false;
    if (std.mem.indexOfScalar(u8, ct[slash + 1 ..], '/') != null) return false;
    const main_t = ct[0..slash];
    const sub_t = ct[slash + 1 ..];
    if (!std.ascii.eqlIgnoreCase(main_t, "application")) return false;
    if (std.ascii.eqlIgnoreCase(sub_t, "json")) return true;
    return sub_t.len >= 5 and std.ascii.eqlIgnoreCase(sub_t[sub_t.len - 5 ..], "+json");
}

fn parseContentLength(headers: []const u8) usize {
    const val = findHeaderValue(headers, "Content-Length") orelse return 0;
    return std.fmt.parseInt(usize, val, 10) catch 0;
}

fn writeMethodNotAllowed(fd: c.fd_t, allow: []const u8) void {
    var extra_buf: [64]u8 = undefined;
    const extra = std.fmt.bufPrint(&extra_buf, "Allow: {s}\r\n", .{allow}) catch null;
    writeHttpJson(fd, 405, "Method Not Allowed", extra, "{\"detail\":\"Method Not Allowed\"}");
}

fn writeHttpJson(fd: c.fd_t, code: u16, status_text: []const u8, extra_hdr: ?[]const u8, body: []const u8) void {
    writeHttpRaw(fd, code, status_text, "application/json", extra_hdr, body);
}

fn writeHttpRaw(
    fd: c.fd_t,
    code: u16,
    status_text: []const u8,
    content_type: []const u8,
    extra_hdr: ?[]const u8,
    body: []const u8,
) void {
    var hdr_buf: [512]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\n{s}Content-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ code, status_text, content_type, extra_hdr orelse "", body.len },
    ) catch return;
    _ = c.write(fd, hdr.ptr, hdr.len);
    _ = c.write(fd, body.ptr, body.len);
}
