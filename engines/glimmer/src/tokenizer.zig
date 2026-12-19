//! Native HuggingFace `tokenizer.json` o200k_base ByteLevel BPE Tokenizer +
//! Exact Muse Glimmer 1.5 `chat_template.jinja` Renderer & `<atem:function_calls>` Tool Parser.
const std = @import("std");
const Allocator = std.mem.Allocator;
const c = std.c;
const specs = @import("specs.zig");
const vp = @import("vision_preproc.zig");

const Arch = specs.Arch;

pub const ReasoningEffort = enum {
    low,
    medium,
    high,
    xhigh,

    pub fn strengthInt(self: ReasoningEffort) u32 {
        return switch (self) {
            .low => 8,
            .medium => 32,
            .high => 256,
            .xhigh => 512,
        };
    }

    pub fn label(self: ReasoningEffort) []const u8 {
        return switch (self) {
            .low => "low",
            .medium => "medium",
            .high => "high",
            .xhigh => "xhigh",
        };
    }

    pub fn fromString(s_raw: []const u8) ?ReasoningEffort {
        const s = std.mem.trim(u8, s_raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "low") or std.ascii.eqlIgnoreCase(s, "minimal") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "none")) return .low;
        if (std.ascii.eqlIgnoreCase(s, "medium") or std.ascii.eqlIgnoreCase(s, "med")) return .medium;
        if (std.ascii.eqlIgnoreCase(s, "high")) return .high;
        if (std.ascii.eqlIgnoreCase(s, "xhigh") or std.ascii.eqlIgnoreCase(s, "max")) return .xhigh;
        return null;
    }
};

pub const ToolCall = struct {
    id: []const u8 = "",
    name: []const u8,
    arguments_json: []const u8 = "{}",
};

pub const ContentPart = union(enum) {
    text: []const u8,
    image: struct {
        index: u32,
        n_tokens: u32,
        digest: [32]u8,
    },
};

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8 = "",
    reasoning_content: ?[]const u8 = null,
    name: ?[]const u8 = null,
    tool_call_id: ?[]const u8 = null,
    tool_calls: []const ToolCall = &.{},
    parts: ?[]const ContentPart = null,
};

pub const ChatTemplateOptions = struct {
    reasoning_effort: ReasoningEffort = .xhigh,
    cutoff_date: []const u8 = "2026-02-28",
    current_date: ?[]const u8 = null,
    tools_json: ?[]const u8 = null,
    response_schema_json: ?[]const u8 = null,
    add_generation_prompt: bool = true,
};

pub const FormattedPrompt = struct {
    tokens: []u32,
    cache_keys: []u32,
    image_placements: []specs.ImagePlacement,

    pub fn deinit(self: *FormattedPrompt, allocator: Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.cache_keys);
        allocator.free(self.image_placements);
        self.* = undefined;
    }
};

// ============================================================================
// GPT-2 / GPT-4o ByteLevel Bijective Tables & Unicode o200k_base Pre-Tokenizer
// ============================================================================

pub const ByteLevelTables = struct {
    byte_to_unicode: [256]u21,
    unicode_to_byte: [512]u16,
};

pub const byte_level_tables: ByteLevelTables = blk: {
    @setEvalBranchQuota(10_000);
    var b2u: [256]u21 = undefined;
    var is_direct: [256]bool = @splat(false);
    for ('!'..('~' + 1)) |b| {
        is_direct[b] = true;
        b2u[b] = @intCast(b);
    }
    for (0xA1..(0xAC + 1)) |b| {
        is_direct[b] = true;
        b2u[b] = @intCast(b);
    }
    for (0xAE..(0xFF + 1)) |b| {
        is_direct[b] = true;
        b2u[b] = @intCast(b);
    }
    var n: u21 = 0;
    for (0..256) |b| {
        if (!is_direct[b]) {
            b2u[b] = 256 + n;
            n += 1;
        }
    }
    var u2b: [512]u16 = @splat(0xFFFF);
    for (0..256) |b| u2b[b2u[b]] = @intCast(b);
    break :blk .{ .byte_to_unicode = b2u, .unicode_to_byte = u2b };
};

pub fn decodeByteLevel(encoded: []const u8, out: []u8) !usize {
    var i: usize = 0;
    var w: usize = 0;
    while (i < encoded.len) {
        const b0 = encoded[i];
        var cp: u21 = undefined;
        if (b0 < 0x80) {
            cp = b0;
            i += 1;
        } else if ((b0 & 0xE0) == 0xC0 and i + 1 < encoded.len) {
            cp = (@as(u21, b0 & 0x1F) << 6) | @as(u21, encoded[i + 1] & 0x3F);
            i += 2;
        } else {
            return error.InvalidByteLevelToken;
        }
        if (cp >= byte_level_tables.unicode_to_byte.len) return error.InvalidByteLevelToken;
        const mapped = byte_level_tables.unicode_to_byte[cp];
        if (mapped == 0xFFFF) return error.InvalidByteLevelToken;
        if (w >= out.len) return error.BufferTooSmall;
        out[w] = @intCast(mapped);
        w += 1;
    }
    return w;
}

const CharClass = enum(u3) {
    other = 0,
    lu = 1,
    ll = 2,
    lo = 3,
    mark = 4,
    num = 5,
    ws = 6,
};

const ascii_classes: [128]CharClass = blk: {
    var tbl: [128]CharClass = @splat(.other);
    tbl['\t'] = .ws;
    tbl['\n'] = .ws;
    tbl[0x0B] = .ws;
    tbl[0x0C] = .ws;
    tbl['\r'] = .ws;
    tbl[' '] = .ws;
    for ('0'..('9' + 1)) |ch| tbl[ch] = .num;
    for ('A'..('Z' + 1)) |ch| tbl[ch] = .lu;
    for ('a'..('z' + 1)) |ch| tbl[ch] = .ll;
    break :blk tbl;
};

const unicode_runs_b64 =
    "AC4I1gEISwg9EAoIHQsIDRgJuAEJOsABCkEKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkK" ++
    "CQoJCgkKEQoJCgkKCQoJCgkKCQoJChEKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJEgkKCQoZ" ++
    "EgkKCRIJGhEiCRIJGhkSCRIJCgkKCRIJChEKCRIJGgkKCRITCQobIRIJEgkSCQoJCgkKCQoJCgkKCQoJChEKCQoJCgkKCQoJCgkK" ++
    "CQoJChESCQoJGgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQo5EgkSEQoJ" ++
    "IgkKCQoJCgkKqwQK2wGQASNgcyg7CAsIjAGBBwoJCgsICQoIEwoYCQgxCAkYCQgJEgmIAQlKmQIKERoZCgkKCQoJCgkKCQoJCgkK" ++
    "CQoJCgkKCQopCggJCgkSEZoDgQMKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoIDDkKCQoJCgkKCQoJCgkKCQoJCgkK" ++
    "CQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJEgkKCQoJCgkKCgkKEQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkK" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCAmwAhMI" ++
    "MsgCROgCDAgMEAwQDAhD2AEjIOwBWCvcAq0BUCMUC5gGCww4FDMUEAwjFVMYEwiDAQwL9AHYARPMBVsIdVOMAksQIwgUCBO0ASMM" ++
    "SwwbDCiTAcwBGCNYK8ABCzBMQ9QCwAEMiwK0AxsMkwEMO1QQFVALhAEYC0ATEBOwAQs4CwgbIBQLDDgUEBQbCEQIIxALHBAVUxAV" ++
    "MBMIDAgUGAswIxATsAELOAsQCxALEBQIDCgkEBQYHAg7IAsIPVQTHAhcGAtICxgLsAELOAsQCygUCwxADBgMGBMIexQQFVBLDDAM" ++
    "GAtAExATsAELOAsQCygUCww4FBAUGDwYIxALHBAVUAsNMFQLCAswGxgLIBsQCwgLEBsQGxgbYCQoHBgMIBMINAh1aGwrQAsYC7gB" ++
    "C4ABFAsMOAwYDCA8EAsYEwgTFBAVUEU4CwwYC0ALGAu4AQtQCygUCww4DBgMIDwQMxALFBAVUAsQbCNICxgLzAITDDgMGAwjCCsc" ++
    "DTscEBWYAQswDBgLkAEbwAELSAsIEzgcCCQwDAgMQDVQFBBrhAMLFDgrPEANULsCEAsICygLwAELCAtUCxRLCBMoCwgMMBVQEyCD" ++
    "Agi8ARA1oAEMCAwIDAgkE0ALoAIkoAEMEyxYDKACTAjLA9wCowENUDM0IyQbDBsUOxwjbGMMDVQgEbACCQgpCBLYAgsKG8gUCyAT" ++
    "OAsICyATyAILIBOIAgsgEzgLCAsgE3gLyAMLIBOYBBQYTaABG4ABgQGwBRIwG+AmE44BC9ABK9gEHRtAO5QBIEucARhblAEQY2gL" ++
    "GAwQY6QDgAIbCCMMCBVQNVCMARgMDVAzyAU7LBOUAgsIK7AEU/gBDGAkYFVT8AETKFvgAiPQATVYqwK8ASgjrANQDOgBFA1QNVBr" ++
    "CET4AYwDK/wCiwFAHVCMAUhkG/QBaxVT5AJwY6QCoAFFUBsdU6ACEkg52AIRGIQBGAyrASQLNAsUGwgq4wL6A2sKkwKsAoEECgkK" ++
    "CQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJ" ++
    "CQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCQpJCgkK" ++
    "CQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJ" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCklCMBEwEkFCQUIwETASQAkICQgJCAkKQUJwEkFCQUJBQigKESgKCBoYChEoGiASESAiQSgqGAoR" ++
    "KB5Y7gEQLgj+AgiFAQsIFTArDVAzaJwDiAKJAQghCBIJGhEaCAkIGSgxCAkICQgJIAoJIgsiCBIRECkKICIIDZkDCg0otS3gA/UE" ++
    "sAG1J/AB4UaCA4EDCgkaEQoJCgkKCSIJChEKMxEaCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJ" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoQMQoJCgwZCghNCBKwAgoIKggTwAM7" ++
    "CHwLuAFLOAs4CzgLOAs4CzgLOAs4DIAC+wIIhh0IIxUIzQFMMAsoFRsQI7AFFBATGAvQBQsgK9gCC/AFHSBTgAKDA4ABhQJQ9QFA" ++
    "DXiFAlC9AniDFICcA4ME6OgKmwTwAhPoEBuFAVMQoQEKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkK" ++
    "CQoLDCAMUAsJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCxQTtQRUEKsCSBEKCQoJCgkKCQoJCgkKGQoJCgkKCQoJCgkKCQoJ" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoLCkEKCQoJEgkKCQoJCgkKCwgRCgkKCwkKCQoZ" ++
    "CgkKCQoJCgkKCQoJCgkKCQoJCgkqCSoJCgkKCQoJCgkKCQoJCgkiCQoIKQoICggKCQoJCgjDARkKCxoLPAscCyQLvAEoJAgdMFOg" ++
    "A2QTlAOQAVVQNJMBMBsICxQNU+QBQBO8AWhj6AEcI/wCcHMNUDMsC1VTKAvMAnBLHAtEEBVQM7gBGwwblAMLDBsUEywTDAsIwwEY" ++
    "E1woExwQUzATMBMwSzgLOArYAgsiSwgygwWcAkAMEBVQM6C6BWO4ASOIA6OQBPAWE9AGsgI4YigrDAtQC2gLKAsICxALEAvgBosC" ++
    "2BaTAYAEE7ADwwJgJIABhAGAAYMEKAu4CJ0BUDnQATLQAVvIBRswEzATMBMYmwJgC9ABC5gBCxALeBNwkwLYB2XoAmXIA40BEIwH" ++
    "CJMI6AEbiAN8DdgBI4UCIEulAQtFCCu0Aigr8AEToAIjQA0o0QLCAsMC8AQVUDGgAiKgAiPAAkOgA2FYCXgJOAkQClgKeAo4ChCb" ++
    "BLgTS7ABU0DDATAL0AILSKsEMBMIC+ACCxAbCBO4ARVDuAEVO/gBRUiDA5gBCxAtK7UBMCPQAbMEwAMlExWAARXzAgwYDBAsIyAL" ++
    "GAvoARQYJA1IuwHtARAL7QEYgwJAC+QBECUogwGwA1OwARVDmAEtQ5ABvQE4gwXIBLkDmANqmAM9M6QCIEVQtRL4AQvQAgwQGxDz" ++
    "BO0BUwhDtAFdINsBlAEg0wKtATijAbgBTBusA3hd9AELFBMITCPsAlg8CGvIAT1QNBukAnANUCMMEwhDnAIIEwhMG4QDcyAkIAwV" ++
    "UwgLCCWgAVuQAQvMAWA0CIsEOAsICyALeAtQO/wCYC1QNCALQBMQE7ABCzgLEAsoDBMMOBQQFBgTCDQIKywQFDgcKNsIrAOTASAt" ++
    "UCQLGPMBhAOjARALCEVQswr8AjgUSLsBJBCTAoQDiAEbCF1QswLcAmsIPVCzA9gBFHglYCM4ywvkAnipBoIChQKYAWNAEwgTQAsQ" ++
    "C8QBMAwQFCMMCwwQZVCzBEATvAI4FDsICwwI2wEMU8QCOwwgRAhDDFv0AoABGwiTAcgEuxBIC6wCQAxDCH3oASvwARSwAQxwywQ4" ++
    "CxALtAIwHAgMEAw7DAhFUDMwCxALhAIoDBAMKwg9ULMTnAEgywsIfagB2wLQObUG+AaLAaAM46QBiAZ7+EKL/QG4JMubBMgjO/gB" ++
    "DVAz+AQNUDPwARQoW4QDOEsgZVANOAuoASuYAYErggKFArgBywbYBCQLDLgDPCNogwQQCwwIXBBzwP8CQ7BN0wJIu64EIAs4CxAL" ++
    "mBLrAhiLASBD4BijkAHYBitoG0g7UBwQjKYC8AIUuAH0ISgcMERAFDj0ASCkCRjdCaAB5QbIAbkI0gHRAdIBOAqRAdIB0QEICRAR" ++
    "CBEQESAJQiAKCAo4ClnSAdEBEAkgEUAJOArRARAJIAkoCQgZOArRAdIB0QHSAdEB0gHRAdIB0QHSAdEB0gHgARHIAQrIAQoxyAEK" ++
    "yAEKMcgBCsgBCjHIAQrIAQoxyAEKyAEKMQoIFZADhCC4AySQA0QIdAi0ASgMeIJFUwqgAYwOOAyIARQ4DBAMKKsN6AIcOzgVUCMI" ++
    "ixT0AQiLAeQCJVCzTjgLIAsQC3gLqAwVTDjJApIClAI7CCVQvTHYAw0YDSDlBOgCDXiTDCAL2AELEAsIEwgLUAsgCwgLCDMIIwgL" ++
    "CAsICxgLEAsIEwgLCAsICwgLCAsQCwgTIAs4CyALIAsIC1ALiAErGAsoC4gBpSRona4BULNAgO4UgwLIgwI78A0TkOgCc4jTA/vB" ++
    "AfAhk17YtAKs290CgA8=";

const unicode_runs_count = 3073;

const unicode_runs: [unicode_runs_count]u32 = blk: {
    @setEvalBranchQuota(100_000);
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(unicode_runs_b64) catch unreachable;
    var raw: [dec_len]u8 = undefined;
    std.base64.standard.Decoder.decode(&raw, unicode_runs_b64) catch unreachable;

    var table: [unicode_runs_count]u32 = undefined;
    var idx: usize = 0;
    var r: usize = 0;
    var cp: u32 = 0x80;
    while (idx < raw.len) {
        var val: u32 = 0;
        var shift: u5 = 0;
        while (true) {
            const b = raw[idx];
            idx += 1;
            val |= @as(u32, b & 0x7F) << shift;
            if ((b & 0x80) == 0) break;
            shift += 7;
        }
        cp += val >> 3;
        table[r] = (cp << 3) | (val & 0x7);
        r += 1;
    }
    std.debug.assert(r == unicode_runs_count);
    break :blk table;
};

inline fn classifyCodepoint(cp: u21) CharClass {
    if (cp < 0x80) return ascii_classes[cp];
    var lo: usize = 0;
    var hi: usize = unicode_runs.len;
    while (lo + 1 < hi) {
        const mid = lo + (hi - lo) / 2;
        if ((unicode_runs[mid] >> 3) <= @as(u32, cp)) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return @fromBackingInt(@intCast(@as(u3, @intCast(unicode_runs[lo] & 0x7))));
}

inline fn isLetter(cls: CharClass) bool {
    return cls == .lu or cls == .ll or cls == .lo;
}
inline fn isUpperEtc(cls: CharClass) bool {
    return cls == .lu or cls == .lo or cls == .mark;
}
inline fn isLowerEtc(cls: CharClass) bool {
    return cls == .ll or cls == .lo or cls == .mark;
}

const DecodedCp = struct { cp: u21, len: u3, cls: CharClass };

inline fn decodeUtf8At(bytes: []const u8, pos: usize) DecodedCp {
    const b0 = bytes[pos];
    if (b0 < 0x80) return .{ .cp = b0, .len = 1, .cls = ascii_classes[b0] };
    if ((b0 & 0xE0) == 0xC0 and pos + 1 < bytes.len) {
        const b1 = bytes[pos + 1];
        if ((b1 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x1F) << 6) | @as(u21, b1 & 0x3F);
            if (cp >= 0x80) return .{ .cp = cp, .len = 2, .cls = classifyCodepoint(cp) };
        }
    } else if ((b0 & 0xF0) == 0xE0 and pos + 2 < bytes.len) {
        const b1 = bytes[pos + 1];
        const b2 = bytes[pos + 2];
        if ((b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x0F) << 12) | (@as(u21, b1 & 0x3F) << 6) | @as(u21, b2 & 0x3F);
            if (cp >= 0x800 and (cp < 0xD800 or cp > 0xDFFF)) return .{ .cp = cp, .len = 3, .cls = classifyCodepoint(cp) };
        }
    } else if ((b0 & 0xF8) == 0xF0 and pos + 3 < bytes.len) {
        const b1 = bytes[pos + 1];
        const b2 = bytes[pos + 2];
        const b3 = bytes[pos + 3];
        if ((b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80 and (b3 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x07) << 18) | (@as(u21, b1 & 0x3F) << 12) | (@as(u21, b2 & 0x3F) << 6) | @as(u21, b3 & 0x3F);
            if (cp >= 0x10000 and cp <= 0x10FFFF) return .{ .cp = cp, .len = 4, .cls = classifyCodepoint(cp) };
        }
    }
    return .{ .cp = 0xFFFD, .len = 1, .cls = .other };
}

inline fn matchContraction(bytes: []const u8, pos: usize) usize {
    if (pos + 2 <= bytes.len and bytes[pos] == '\'') {
        const b1 = bytes[pos + 1];
        if (b1 < 0x80) {
            const l1 = b1 | 0x20;
            if (l1 == 's' or l1 == 't' or l1 == 'm' or l1 == 'd') return pos + 2;
            if (pos + 3 <= bytes.len) {
                const b2 = bytes[pos + 2];
                if (b2 < 0x80) {
                    const l2 = b2 | 0x20;
                    if ((l1 == 'r' and l2 == 'e') or (l1 == 'v' and l2 == 'e') or (l1 == 'l' and l2 == 'l')) return pos + 3;
                }
            }
        } else if (pos + 3 <= bytes.len and b1 == 0xC5 and bytes[pos + 2] == 0xBF) {
            return pos + 3;
        }
    }
    return pos;
}

/// Exact Muse Glimmer 1.5 (`o200k_base`) pre-tokenizer regex split.
pub fn nextPretokenChunkEnd(bytes: []const u8, pos: usize) usize {
    const n = bytes.len;
    const d0 = decodeUtf8At(bytes, pos);

    // Branch 1: [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]* [\p{Ll}\p{Lm}\p{Lo}\p{M}]+ (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    {
        var starts: [2]usize = undefined;
        var n_starts: usize = 0;
        if (d0.cp != '\r' and d0.cp != '\n' and !isLetter(d0.cls) and d0.cls != .num) {
            starts[n_starts] = pos + d0.len;
            n_starts += 1;
        }
        if (isUpperEtc(d0.cls) or isLowerEtc(d0.cls)) {
            starts[n_starts] = pos;
            n_starts += 1;
        }
        for (starts[0..n_starts]) |st| {
            var i = st;
            var last_lo_end: ?usize = null;
            while (i < n) {
                const d = decodeUtf8At(bytes, i);
                if (!isUpperEtc(d.cls)) break;
                if (isLowerEtc(d.cls)) last_lo_end = i + d.len;
                i += d.len;
            }
            if (i < n) {
                const dn = decodeUtf8At(bytes, i);
                if (isLowerEtc(dn.cls)) {
                    i += dn.len;
                    while (i < n) {
                        const d2 = decodeUtf8At(bytes, i);
                        if (!isLowerEtc(d2.cls)) break;
                        i += d2.len;
                    }
                    return matchContraction(bytes, i);
                }
            }
            if (last_lo_end) |lo_end| return matchContraction(bytes, lo_end);
        }
    }

    // Branch 2: [^\r\n\p{L}\p{N}]? [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+ [\p{Ll}\p{Lm}\p{Lo}\p{M}]* (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    {
        var starts: [2]usize = undefined;
        var n_starts: usize = 0;
        if (d0.cp != '\r' and d0.cp != '\n' and !isLetter(d0.cls) and d0.cls != .num) {
            starts[n_starts] = pos + d0.len;
            n_starts += 1;
        }
        if (isUpperEtc(d0.cls)) {
            starts[n_starts] = pos;
            n_starts += 1;
        }
        for (starts[0..n_starts]) |st| {
            if (st < n) {
                const ds = decodeUtf8At(bytes, st);
                if (isUpperEtc(ds.cls)) {
                    var i = st + ds.len;
                    while (i < n) {
                        const d = decodeUtf8At(bytes, i);
                        if (!isUpperEtc(d.cls)) break;
                        i += d.len;
                    }
                    while (i < n) {
                        const d = decodeUtf8At(bytes, i);
                        if (!isLowerEtc(d.cls)) break;
                        i += d.len;
                    }
                    return matchContraction(bytes, i);
                }
            }
        }
    }

    // Branch 3: \p{N}{1,3}
    if (d0.cls == .num) {
        var i = pos + d0.len;
        var count: usize = 1;
        while (i < n and count < 3) {
            const d = decodeUtf8At(bytes, i);
            if (d.cls != .num) break;
            i += d.len;
            count += 1;
        }
        return i;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        const st = if (d0.cp == ' ' and pos + 1 < n) pos + 1 else pos;
        if (st < n) {
            const ds = decodeUtf8At(bytes, st);
            if (ds.cls != .ws and !isLetter(ds.cls) and ds.cls != .num) {
                var i = st + ds.len;
                while (i < n) {
                    const d = decodeUtf8At(bytes, i);
                    if (d.cls == .ws or isLetter(d.cls) or d.cls == .num) break;
                    i += d.len;
                }
                while (i < n and (bytes[i] == '\r' or bytes[i] == '\n' or bytes[i] == '/')) i += 1;
                return i;
            }
        }
    }

    // Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+
    var ws_end = pos + d0.len;
    var prev_ws_start = pos;
    var ws_count: usize = 1;
    var last_crlf_end: ?usize = if (d0.cp == '\r' or d0.cp == '\n') pos + d0.len else null;
    while (ws_end < n) {
        const d = decodeUtf8At(bytes, ws_end);
        if (d.cls != .ws) break;
        prev_ws_start = ws_end;
        ws_end += d.len;
        ws_count += 1;
        if (d.cp == '\r' or d.cp == '\n') last_crlf_end = ws_end;
    }
    if (last_crlf_end) |crlf_end| return crlf_end;
    if (ws_end == n) return ws_end;
    if (ws_count >= 2) return prev_ws_start;
    return ws_end;
}

// ============================================================================
// Streaming Zero-DOM `tokenizer.json` Parser + BPE Encoder/Decoder
// ============================================================================

const JsonCursor = struct {
    src: []const u8,
    pos: usize = 0,

    fn skipWs(self: *JsonCursor) void {
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\r', '\n' => self.pos += 1,
                else => break,
            }
        }
    }

    fn peek(self: *JsonCursor) !u8 {
        self.skipWs();
        if (self.pos >= self.src.len) return error.UnexpectedEndOfJson;
        return self.src[self.pos];
    }

    fn expectByte(self: *JsonCursor, expected: u8) !void {
        if (try self.peek() != expected) return error.InvalidJsonSyntax;
        self.pos += 1;
    }

    fn parseHex4(slice: []const u8) !u16 {
        if (slice.len < 4) return error.InvalidJsonEscape;
        var val: u16 = 0;
        for (slice[0..4]) |ch| {
            const digit: u16 = switch (ch) {
                '0'...'9' => ch - '0',
                'a'...'f' => ch - 'a' + 10,
                'A'...'F' => ch - 'A' + 10,
                else => return error.InvalidJsonEscape,
            };
            val = (val << 4) | digit;
        }
        return val;
    }

    fn readString(self: *JsonCursor, scratch: []u8) ![]const u8 {
        try self.expectByte('"');
        const start = self.pos;
        var p = start;
        while (p < self.src.len) {
            const ch = self.src[p];
            if (ch == '"') {
                self.pos = p + 1;
                return self.src[start..p];
            }
            if (ch == '\\') break;
            p += 1;
        }
        if (p >= self.src.len) return error.UnexpectedEndOfJson;

        const prefix_len = p - start;
        if (prefix_len > scratch.len) return error.TokenTooLong;
        @memcpy(scratch[0..prefix_len], self.src[start..p]);
        var w: usize = prefix_len;

        while (p < self.src.len) {
            const ch = self.src[p];
            if (ch == '"') {
                self.pos = p + 1;
                return scratch[0..w];
            }
            if (ch != '\\') {
                if (w >= scratch.len) return error.TokenTooLong;
                scratch[w] = ch;
                w += 1;
                p += 1;
                continue;
            }
            p += 1;
            if (p >= self.src.len) return error.UnexpectedEndOfJson;
            const esc = self.src[p];
            p += 1;
            switch (esc) {
                '"', '\\', '/' => {
                    if (w >= scratch.len) return error.TokenTooLong;
                    scratch[w] = esc;
                    w += 1;
                },
                'b' => {
                    if (w >= scratch.len) return error.TokenTooLong;
                    scratch[w] = 0x08;
                    w += 1;
                },
                'f' => {
                    if (w >= scratch.len) return error.TokenTooLong;
                    scratch[w] = 0x0C;
                    w += 1;
                },
                'n' => {
                    if (w >= scratch.len) return error.TokenTooLong;
                    scratch[w] = '\n';
                    w += 1;
                },
                'r' => {
                    if (w >= scratch.len) return error.TokenTooLong;
                    scratch[w] = '\r';
                    w += 1;
                },
                't' => {
                    if (w >= scratch.len) return error.TokenTooLong;
                    scratch[w] = '\t';
                    w += 1;
                },
                'u' => {
                    if (p + 4 > self.src.len) return error.InvalidJsonEscape;
                    const u1_val = try parseHex4(self.src[p .. p + 4]);
                    p += 4;
                    var cp: u21 = u1_val;
                    if (u1_val >= 0xD800 and u1_val <= 0xDBFF) {
                        if (p + 6 > self.src.len or self.src[p] != '\\' or self.src[p + 1] != 'u') return error.InvalidJsonEscape;
                        const u2_val = try parseHex4(self.src[p + 2 .. p + 6]);
                        if (u2_val < 0xDC00 or u2_val > 0xDFFF) return error.InvalidJsonEscape;
                        p += 6;
                        cp = 0x10000 + ((@as(u21, u1_val - 0xD800) << 10) | @as(u21, u2_val - 0xDC00));
                    }
                    if (w + 4 > scratch.len) return error.TokenTooLong;
                    w += std.unicode.utf8Encode(cp, scratch[w .. w + 4]) catch return error.InvalidJsonEscape;
                },
                else => return error.InvalidJsonEscape,
            }
        }
        return error.UnexpectedEndOfJson;
    }

    fn readU32(self: *JsonCursor) !u32 {
        self.skipWs();
        if (self.pos >= self.src.len) return error.UnexpectedEndOfJson;
        var val: u32 = 0;
        var digits: usize = 0;
        while (self.pos < self.src.len) {
            const ch = self.src[self.pos];
            if (ch < '0' or ch > '9') break;
            val = val * 10 + (ch - '0');
            self.pos += 1;
            digits += 1;
        }
        if (digits == 0) return error.InvalidJsonNumber;
        return val;
    }

    fn readBool(self: *JsonCursor) !bool {
        self.skipWs();
        if (self.pos + 4 <= self.src.len and std.mem.eql(u8, self.src[self.pos .. self.pos + 4], "true")) {
            self.pos += 4;
            return true;
        }
        if (self.pos + 5 <= self.src.len and std.mem.eql(u8, self.src[self.pos .. self.pos + 5], "false")) {
            self.pos += 5;
            return false;
        }
        return error.InvalidJsonBool;
    }

    fn skipString(self: *JsonCursor) !void {
        try self.expectByte('"');
        var p = self.pos;
        while (p < self.src.len) {
            const ch = self.src[p];
            if (ch == '"') {
                self.pos = p + 1;
                return;
            }
            p += if (ch == '\\') 2 else 1;
        }
        return error.UnexpectedEndOfJson;
    }

    fn skipValue(self: *JsonCursor) !void {
        const b = try self.peek();
        switch (b) {
            '"' => try self.skipString(),
            '{' => {
                self.pos += 1;
                if (try self.peek() == '}') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipString();
                    try self.expectByte(':');
                    try self.skipValue();
                    const sep = try self.peek();
                    self.pos += 1;
                    if (sep == '}') break;
                    if (sep != ',') return error.InvalidJsonSyntax;
                }
            },
            '[' => {
                self.pos += 1;
                if (try self.peek() == ']') {
                    self.pos += 1;
                    return;
                }
                while (true) {
                    try self.skipValue();
                    const sep = try self.peek();
                    self.pos += 1;
                    if (sep == ']') break;
                    if (sep != ',') return error.InvalidJsonSyntax;
                }
            },
            else => {
                while (self.pos < self.src.len) {
                    switch (self.src[self.pos]) {
                        ' ', '\t', '\r', '\n', ',', '}', ']' => break,
                        else => self.pos += 1,
                    }
                }
            },
        }
    }
};

pub const Tokenizer = struct {
    pub const TokenSpan = packed struct(u64) {
        offset: u32 = 0,
        len: u24 = 0,
        is_special: bool = false,
        present: bool = false,
        _pad: u6 = 0,
    };

    pub const MergeVal = packed struct(u64) {
        rank: u32,
        new_id: u32,
    };

    allocator: Allocator,
    raw_pool: []u8,
    token_spans: []TokenSpan,
    raw_vocab: std.StringHashMapUnmanaged(u32),
    added_map: std.StringHashMapUnmanaged(u32),
    merges: std.AutoHashMapUnmanaged(u64, MergeVal),
    byte_tokens: [256]u32,
    max_added_len: usize,
    ignore_merges: bool,

    pub fn loadFromModelDir(allocator: Allocator, model_dir: []const u8) !Tokenizer {
        const path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
        defer allocator.free(path);
        return initFromFile(allocator, path);
    }

    pub fn initFromFile(allocator: Allocator, path: []const u8) !Tokenizer {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        if (path.len == 0 or path.len >= path_buf.len) return error.NameTooLong;
        @memcpy(path_buf[0..path.len], path);
        path_buf[path.len] = 0;

        const fd = c.open(path_buf[0..path.len :0], .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.FileNotFound;
        defer _ = c.close(fd);

        var st: c.Stat = undefined;
        if (c.fstat(fd, &st) != 0 or st.size <= 0) return error.FileStatFailed;
        const file_len: usize = @intCast(st.size);

        const raw = c.mmap(null, file_len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (raw == c.MAP_FAILED) return error.MmapFailed;
        const aligned: *align(std.heap.page_size_min) const anyopaque = @ptrCast(@alignCast(raw));
        defer _ = c.munmap(aligned, file_len);
        const bytes: [*]const u8 = @ptrCast(raw);
        return initFromJson(allocator, bytes[0..file_len]);
    }

    pub fn initFromJson(allocator: Allocator, json_bytes: []const u8) !Tokenizer {
        var raw_pool: std.ArrayList(u8) = .empty;
        errdefer raw_pool.deinit(allocator);
        try raw_pool.ensureTotalCapacity(allocator, 2_000_000);

        var spans: std.ArrayList(TokenSpan) = .empty;
        errdefer spans.deinit(allocator);
        try spans.ensureTotalCapacity(allocator, 202_100);

        const AddedRec = struct { id: u32, off: u32, len: u32 };
        var added_recs: std.ArrayList(AddedRec) = .empty;
        defer added_recs.deinit(allocator);

        var raw_vocab: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer raw_vocab.deinit(allocator);
        var added_map: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer added_map.deinit(allocator);
        var merges_map: std.AutoHashMapUnmanaged(u64, MergeVal) = .empty;
        errdefer merges_map.deinit(allocator);

        var ignore_merges: bool = true;
        var deferred_merges_pos: ?usize = null;
        var vocab_populated = false;

        var cur = JsonCursor{ .src = json_bytes, .pos = 0 };
        var key_scratch: [512]u8 = undefined;
        var val_scratch: [1024]u8 = undefined;
        var raw_scratch: [1024]u8 = undefined;

        try cur.expectByte('{');
        if (try cur.peek() != '}') {
            while (true) {
                const top_key = try cur.readString(&key_scratch);
                try cur.expectByte(':');

                if (std.mem.eql(u8, top_key, "added_tokens")) {
                    try cur.expectByte('[');
                    if (try cur.peek() != ']') {
                        while (true) {
                            try cur.expectByte('{');
                            var tok_id: ?u32 = null;
                            var content_off: u32 = 0;
                            var content_len: u32 = 0;
                            var is_special = true;

                            if (try cur.peek() != '}') {
                                while (true) {
                                    const ak = try cur.readString(&key_scratch);
                                    try cur.expectByte(':');
                                    if (std.mem.eql(u8, ak, "id")) {
                                        tok_id = try cur.readU32();
                                    } else if (std.mem.eql(u8, ak, "content")) {
                                        const cs = try cur.readString(&val_scratch);
                                        content_off = @intCast(raw_pool.items.len);
                                        content_len = @intCast(cs.len);
                                        try raw_pool.appendSlice(allocator, cs);
                                    } else if (std.mem.eql(u8, ak, "special")) {
                                        is_special = try cur.readBool();
                                    } else {
                                        try cur.skipValue();
                                    }
                                    const sep_in = try cur.peek();
                                    cur.pos += 1;
                                    if (sep_in == '}') break;
                                    if (sep_in != ',') return error.InvalidJsonSyntax;
                                }
                            } else cur.pos += 1;

                            if (tok_id) |id| {
                                try ensureSpanIndex(allocator, &spans, id);
                                spans.items[id] = .{
                                    .offset = content_off,
                                    .len = @intCast(content_len),
                                    .is_special = is_special,
                                    .present = true,
                                };
                                try added_recs.append(allocator, .{ .id = id, .off = content_off, .len = content_len });
                            }

                            const sep_arr = try cur.peek();
                            cur.pos += 1;
                            if (sep_arr == ']') break;
                            if (sep_arr != ',') return error.InvalidJsonSyntax;
                        }
                    } else cur.pos += 1;
                } else if (std.mem.eql(u8, top_key, "model")) {
                    try cur.expectByte('{');
                    if (try cur.peek() != '}') {
                        while (true) {
                            const mk = try cur.readString(&key_scratch);
                            try cur.expectByte(':');
                            if (std.mem.eql(u8, mk, "ignore_merges")) {
                                ignore_merges = try cur.readBool();
                            } else if (std.mem.eql(u8, mk, "vocab")) {
                                try cur.expectByte('{');
                                if (try cur.peek() != '}') {
                                    while (true) {
                                        const vk = try cur.readString(&val_scratch);
                                        try cur.expectByte(':');
                                        const vid = try cur.readU32();
                                        const dec_len = try decodeByteLevel(vk, &raw_scratch);
                                        const off: u32 = @intCast(raw_pool.items.len);
                                        try raw_pool.appendSlice(allocator, raw_scratch[0..dec_len]);
                                        try ensureSpanIndex(allocator, &spans, vid);
                                        spans.items[vid] = .{
                                            .offset = off,
                                            .len = @intCast(dec_len),
                                            .is_special = false,
                                            .present = true,
                                        };
                                        const sep_v = try cur.peek();
                                        cur.pos += 1;
                                        if (sep_v == '}') break;
                                        if (sep_v != ',') return error.InvalidJsonSyntax;
                                    }
                                } else cur.pos += 1;
                            } else if (std.mem.eql(u8, mk, "merges")) {
                                deferred_merges_pos = cur.pos;
                                try cur.skipValue();
                            } else {
                                try cur.skipValue();
                            }
                            const sep_m = try cur.peek();
                            cur.pos += 1;
                            if (sep_m == '}') break;
                            if (sep_m != ',') return error.InvalidJsonSyntax;
                        }
                    } else cur.pos += 1;
                } else {
                    try cur.skipValue();
                }

                const sep_top = try cur.peek();
                cur.pos += 1;
                if (sep_top == '}') break;
                if (sep_top != ',') return error.InvalidJsonSyntax;
            }
        }

        const owned_pool = try raw_pool.toOwnedSlice(allocator);
        errdefer allocator.free(owned_pool);
        const owned_spans = try spans.toOwnedSlice(allocator);
        errdefer allocator.free(owned_spans);

        try raw_vocab.ensureTotalCapacity(allocator, @intCast(owned_spans.len + owned_spans.len / 3 + 64));
        var byte_tokens: [256]u32 = @splat(0);
        for (owned_spans, 0..) |sp, id| {
            if (sp.present and !sp.is_special) {
                const bytes = owned_pool[sp.offset .. sp.offset + sp.len];
                raw_vocab.putAssumeCapacity(bytes, @intCast(id));
                if (bytes.len == 1) byte_tokens[bytes[0]] = @intCast(id);
                vocab_populated = true;
            }
        }
        if (!vocab_populated) return error.EmptyVocab;

        var max_added_len: usize = 0;
        try added_map.ensureTotalCapacity(allocator, @intCast(added_recs.items.len * 2 + 16));
        for (added_recs.items) |r| {
            const s = owned_pool[r.off .. r.off + r.len];
            added_map.putAssumeCapacity(s, r.id);
            if (r.len > max_added_len) max_added_len = r.len;
        }

        if (deferred_merges_pos) |mpos| {
            try merges_map.ensureTotalCapacity(allocator, 560_000);
            var mcur = JsonCursor{ .src = json_bytes, .pos = mpos };
            try mcur.expectByte('[');
            var rank: u32 = 0;
            var scratch_a: [512]u8 = undefined;
            var scratch_b: [512]u8 = undefined;
            var ab_raw: [1024]u8 = undefined;

            if (try mcur.peek() != ']') {
                while (true) {
                    const elem_first = try mcur.peek();
                    var len_a: usize = 0;
                    var len_b: usize = 0;
                    if (elem_first == '[') {
                        mcur.pos += 1;
                        const sa = try mcur.readString(&scratch_a);
                        try mcur.expectByte(',');
                        const sb = try mcur.readString(&scratch_b);
                        try mcur.expectByte(']');
                        len_a = try decodeByteLevel(sa, ab_raw[0..512]);
                        len_b = try decodeByteLevel(sb, ab_raw[len_a..]);
                    } else {
                        const pair_str = try mcur.readString(&scratch_a);
                        const sp_idx = std.mem.indexOfScalar(u8, pair_str, ' ') orelse return error.InvalidMergeEntry;
                        len_a = try decodeByteLevel(pair_str[0..sp_idx], ab_raw[0..512]);
                        len_b = try decodeByteLevel(pair_str[sp_idx + 1 ..], ab_raw[len_a..]);
                    }
                    const id_a = raw_vocab.get(ab_raw[0..len_a]) orelse return error.UnknownMergeToken;
                    const id_b = raw_vocab.get(ab_raw[len_a .. len_a + len_b]) orelse return error.UnknownMergeToken;
                    const id_ab = raw_vocab.get(ab_raw[0 .. len_a + len_b]) orelse return error.UnknownMergeToken;
                    const pair_key: u64 = (@as(u64, id_a) << 32) | @as(u64, id_b);
                    const gop = try merges_map.getOrPut(allocator, pair_key);
                    if (!gop.found_existing) gop.value_ptr.* = .{ .rank = rank, .new_id = id_ab };
                    rank += 1;

                    const sep = try mcur.peek();
                    mcur.pos += 1;
                    if (sep == ']') break;
                    if (sep != ',') return error.InvalidJsonSyntax;
                }
            }
        }

        return .{
            .allocator = allocator,
            .raw_pool = owned_pool,
            .token_spans = owned_spans,
            .raw_vocab = raw_vocab,
            .added_map = added_map,
            .merges = merges_map,
            .byte_tokens = byte_tokens,
            .max_added_len = max_added_len,
            .ignore_merges = ignore_merges,
        };
    }

    fn ensureSpanIndex(allocator: Allocator, spans: *std.ArrayList(TokenSpan), id: u32) !void {
        const needed = @as(usize, id) + 1;
        if (spans.items.len < needed) {
            const old_len = spans.items.len;
            try spans.resize(allocator, needed);
            @memset(spans.items[old_len..needed], TokenSpan{});
        }
    }

    pub fn deinit(self: *Tokenizer) void {
        self.allocator.free(self.raw_pool);
        self.allocator.free(self.token_spans);
        self.raw_vocab.deinit(self.allocator);
        self.added_map.deinit(self.allocator);
        self.merges.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn decodeTokenBytes(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.token_spans.len) return "";
        const sp = self.token_spans[id];
        if (!sp.present) return "";
        return self.raw_pool[sp.offset .. sp.offset + sp.len];
    }

    pub fn isSpecialToken(self: *const Tokenizer, id: u32) bool {
        if (id >= self.token_spans.len) return false;
        return self.token_spans[id].is_special;
    }

    pub fn decode(self: *const Tokenizer, allocator: Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (ids) |id| {
            if (id >= self.token_spans.len) continue;
            const sp = self.token_spans[id];
            if (!sp.present or (skip_special and sp.is_special)) continue;
            try out.appendSlice(allocator, self.raw_pool[sp.offset .. sp.offset + sp.len]);
        }
        return out.toOwnedSlice(allocator);
    }

    /// Encode text recognizing `<|...|>` added special tokens in O(1) per `<|` occurrence.
    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8, add_bos: bool) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, text.len / 3 + 8);
        if (add_bos) try out.append(allocator, Arch.bos_token_id);
        try self.encodeInto(allocator, text, true, &out);
        return out.toOwnedSlice(allocator);
    }

    pub fn encodeInto(self: *const Tokenizer, allocator: Allocator, text: []const u8, allow_special: bool, out: *std.ArrayList(u32)) !void {
        if (!allow_special or self.max_added_len == 0) {
            try self.encodeNonSpecialSpan(allocator, text, out);
            return;
        }
        var span_start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            const rel = std.mem.indexOfPos(u8, text, i, "<|") orelse break;
            i = rel;
            const search_end = @min(text.len, i + self.max_added_len);
            if (std.mem.indexOfPos(u8, text[0..search_end], i + 2, "|>")) |end_idx| {
                const cand = text[i .. end_idx + 2];
                if (self.added_map.get(cand)) |tok_id| {
                    if (i > span_start) try self.encodeNonSpecialSpan(allocator, text[span_start..i], out);
                    try out.append(allocator, tok_id);
                    i = end_idx + 2;
                    span_start = i;
                    continue;
                }
            }
            i += 2;
        }
        if (span_start < text.len) try self.encodeNonSpecialSpan(allocator, text[span_start..], out);
    }

    fn encodeNonSpecialSpan(self: *const Tokenizer, allocator: Allocator, span: []const u8, out: *std.ArrayList(u32)) !void {
        var pos: usize = 0;
        while (pos < span.len) {
            const end = nextPretokenChunkEnd(span, pos);
            try self.encodeBpeChunk(allocator, span[pos..end], out);
            pos = end;
        }
    }

    fn encodeBpeChunk(self: *const Tokenizer, allocator: Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        if (chunk.len == 0) return;
        if (chunk.len == 1) {
            try out.append(allocator, self.byte_tokens[chunk[0]]);
            return;
        }
        if (self.ignore_merges) {
            if (self.raw_vocab.get(chunk)) |direct_id| {
                try out.append(allocator, direct_id);
                return;
            }
        }
        if (chunk.len <= 128) {
            var parts: [128]u32 = undefined;
            var len = chunk.len;
            for (chunk, 0..) |b, idx| parts[idx] = self.byte_tokens[b];
            while (len >= 2) {
                var best_rank: u32 = std.math.maxInt(u32);
                var best_idx: usize = 0;
                var best_new_id: u32 = 0;
                for (0..(len - 1)) |idx| {
                    if (self.merges.get((@as(u64, parts[idx]) << 32) | @as(u64, parts[idx + 1]))) |mv| {
                        if (mv.rank < best_rank) {
                            best_rank = mv.rank;
                            best_idx = idx;
                            best_new_id = mv.new_id;
                        }
                    }
                }
                if (best_rank == std.math.maxInt(u32)) break;
                parts[best_idx] = best_new_id;
                var shift_idx = best_idx + 1;
                while (shift_idx + 1 < len) : (shift_idx += 1) parts[shift_idx] = parts[shift_idx + 1];
                len -= 1;
            }
            try out.appendSlice(allocator, parts[0..len]);
            return;
        }
        try self.encodeBpeChunkHeap(allocator, chunk, out);
    }

    const BpeNode = struct { id: u32, prev: u32, next: u32, alive: bool };
    const HeapItem = struct {
        rank: u32,
        left: u32,
        id_a: u32,
        id_b: u32,
        new_id: u32,
        fn lessThan(a: HeapItem, b: HeapItem) bool {
            return if (a.rank != b.rank) a.rank < b.rank else a.left < b.left;
        }
    };

    fn heapPush(allocator: Allocator, heap: *std.ArrayList(HeapItem), item: HeapItem) !void {
        try heap.append(allocator, item);
        var idx = heap.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) / 2;
            if (!HeapItem.lessThan(heap.items[idx], heap.items[parent])) break;
            const tmp = heap.items[parent];
            heap.items[parent] = heap.items[idx];
            heap.items[idx] = tmp;
            idx = parent;
        }
    }

    fn heapPop(heap: *std.ArrayList(HeapItem)) ?HeapItem {
        if (heap.items.len == 0) return null;
        const top = heap.items[0];
        const last = heap.pop().?;
        if (heap.items.len > 0) {
            heap.items[0] = last;
            var idx: usize = 0;
            const len = heap.items.len;
            while (true) {
                const l = idx * 2 + 1;
                const r = l + 1;
                var smallest = idx;
                if (l < len and HeapItem.lessThan(heap.items[l], heap.items[smallest])) smallest = l;
                if (r < len and HeapItem.lessThan(heap.items[r], heap.items[smallest])) smallest = r;
                if (smallest == idx) break;
                const tmp = heap.items[idx];
                heap.items[idx] = heap.items[smallest];
                heap.items[smallest] = tmp;
                idx = smallest;
            }
        }
        return top;
    }

    fn encodeBpeChunkHeap(self: *const Tokenizer, allocator: Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        const none = std.math.maxInt(u32);
        const nodes = try allocator.alloc(BpeNode, chunk.len);
        defer allocator.free(nodes);
        for (chunk, 0..) |b, idx| {
            nodes[idx] = .{
                .id = self.byte_tokens[b],
                .prev = if (idx == 0) none else @intCast(idx - 1),
                .next = if (idx + 1 == chunk.len) none else @intCast(idx + 1),
                .alive = true,
            };
        }
        var heap: std.ArrayList(HeapItem) = .empty;
        defer heap.deinit(allocator);
        try heap.ensureTotalCapacity(allocator, chunk.len);

        for (0..(chunk.len - 1)) |idx| {
            const a = nodes[idx].id;
            const b = nodes[idx + 1].id;
            if (self.merges.get((@as(u64, a) << 32) | @as(u64, b))) |mv| {
                try heapPush(allocator, &heap, .{ .rank = mv.rank, .left = @intCast(idx), .id_a = a, .id_b = b, .new_id = mv.new_id });
            }
        }
        while (heapPop(&heap)) |item| {
            const l = item.left;
            if (!nodes[l].alive or nodes[l].id != item.id_a) continue;
            const r = nodes[l].next;
            if (r == none or !nodes[r].alive or nodes[r].id != item.id_b) continue;
            nodes[l].id = item.new_id;
            nodes[r].alive = false;
            const nr = nodes[r].next;
            nodes[l].next = nr;
            if (nr != none) nodes[nr].prev = l;
            if (nodes[l].prev != none) {
                const pl = nodes[l].prev;
                if (self.merges.get((@as(u64, nodes[pl].id) << 32) | @as(u64, nodes[l].id))) |mv| {
                    try heapPush(allocator, &heap, .{ .rank = mv.rank, .left = pl, .id_a = nodes[pl].id, .id_b = nodes[l].id, .new_id = mv.new_id });
                }
            }
            if (nr != none) {
                if (self.merges.get((@as(u64, nodes[l].id) << 32) | @as(u64, nodes[nr].id))) |mv| {
                    try heapPush(allocator, &heap, .{ .rank = mv.rank, .left = l, .id_a = nodes[l].id, .id_b = nodes[nr].id, .new_id = mv.new_id });
                }
            }
        }
        var cur_idx: u32 = 0;
        while (cur_idx != none) : (cur_idx = nodes[cur_idx].next) {
            if (nodes[cur_idx].alive) try out.append(allocator, nodes[cur_idx].id);
        }
    }

    // ========================================================================
    // Exact Muse Glimmer 1.5 `chat_template.jinja` Prompt Formatter
    // ========================================================================

    pub fn formatChatPrompt(
        self: *const Tokenizer,
        allocator: Allocator,
        messages: []const ChatMessage,
        opts: ChatTemplateOptions,
    ) !FormattedPrompt {
        var toks: std.ArrayList(u32) = .empty;
        errdefer toks.deinit(allocator);
        var keys: std.ArrayList(u32) = .empty;
        errdefer keys.deinit(allocator);
        var placements: std.ArrayList(specs.ImagePlacement) = .empty;
        errdefer placements.deinit(allocator);

        var vis_row_cursor: u32 = 0;

        // Helper: append plain text encoded without special tokens (both toks & keys identical)
        const emitText = struct {
            fn go(tok: *const Tokenizer, alloc: Allocator, t_out: *std.ArrayList(u32), k_out: *std.ArrayList(u32), txt: []const u8) !void {
                const before = t_out.items.len;
                try tok.encodeNonSpecialSpan(alloc, txt, t_out);
                try k_out.appendSlice(alloc, t_out.items[before..]);
            }
        }.go;

        const emitSpecial = struct {
            fn go(alloc: Allocator, t_out: *std.ArrayList(u32), k_out: *std.ArrayList(u32), id: u32) !void {
                try t_out.append(alloc, id);
                try k_out.append(alloc, id);
            }
        }.go;

        // 1. `<|begin_of_text|>`
        try emitSpecial(allocator, &toks, &keys, Arch.bos_token_id);

        // 2. Leading system / developer instructions (if messages[0] is system/developer)
        var rest = messages;
        var instructions: ?[]u8 = null;
        defer if (instructions) |ins| allocator.free(ins);
        if (messages.len > 0 and (std.mem.eql(u8, messages[0].role, "system") or std.mem.eql(u8, messages[0].role, "developer"))) {
            const raw_sys = try escapeText(allocator, messages[0].content);
            defer allocator.free(raw_sys);
            instructions = try replaceReasoningEffortWords(allocator, raw_sys);
            rest = messages[1..];
        }

        // 3. System block (`<|start|>system<|message|>...<|eot|>`)
        var sys_buf: std.ArrayList(u8) = .empty;
        defer sys_buf.deinit(allocator);
        try sys_buf.appendSlice(allocator, "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: ");
        try sys_buf.appendSlice(allocator, opts.cutoff_date);
        try sys_buf.appendSlice(allocator, ".");

        if (opts.current_date) |cd| {
            if (cd.len > 0) {
                try sys_buf.appendSlice(allocator, "\n\nCurrent date: ");
                try sys_buf.appendSlice(allocator, cd);
                try sys_buf.appendSlice(allocator, ".");
            }
        }
        if (instructions) |ins| {
            if (ins.len > 0) {
                try sys_buf.appendSlice(allocator, "\n\n");
                try sys_buf.appendSlice(allocator, ins);
            }
        }

        // Parse optional `tools_json` once for both tool_defs and valid_recipients
        var parsed_tools: ?std.json.Parsed(std.json.Value) = null;
        defer if (parsed_tools) |*pt| pt.deinit();
        var tool_items: []const std.json.Value = &.{};
        if (opts.tools_json) |tj| {
            if (tj.len > 0) {
                if (std.json.parseFromSlice(std.json.Value, allocator, tj, .{})) |pt| {
                    parsed_tools = pt;
                    if (pt.value == .array and pt.value.array.items.len > 0) {
                        tool_items = pt.value.array.items;
                    }
                } else |_| {}
            }
        }

        if (tool_items.len > 0) {
            try sys_buf.appendSlice(allocator, "\n\n");
            try appendToolDefs(allocator, &sys_buf, tool_items);
        }

        if (opts.response_schema_json) |rs| {
            if (rs.len > 0) {
                try sys_buf.appendSlice(allocator, "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: ");
                const esc_rs = try escapeText(allocator, rs);
                defer allocator.free(esc_rs);
                try sys_buf.appendSlice(allocator, esc_rs);
            }
        }

        const has_explicit_strength = if (instructions) |ins| containsIgnoreCase(ins, "reasoning strength:") else false;
        if (!has_explicit_strength) {
            var rs_buf: [64]u8 = undefined;
            const rs_line = try std.fmt.bufPrint(&rs_buf, "\n\nReasoning strength: {d}.", .{opts.reasoning_effort.strengthInt()});
            try sys_buf.appendSlice(allocator, rs_line);
        }

        try sys_buf.appendSlice(allocator, "\n\n");
        try appendValidRecipients(allocator, &sys_buf, tool_items);

        try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
        try emitText(self, allocator, &toks, &keys, "system");
        try emitSpecial(allocator, &toks, &keys, Arch.message_token_id);
        try emitText(self, allocator, &toks, &keys, sys_buf.items);
        try emitSpecial(allocator, &toks, &keys, Arch.eot_token_id);

        // 4. Conversation messages
        for (rest, 0..) |msg, idx| {
            const role = msg.role;
            const same_next = (idx + 1 < rest.len and std.mem.eql(u8, rest[idx + 1].role, role));
            const end_tok: u32 = if (same_next) Arch.eom_token_id else Arch.eot_token_id;

            if (std.mem.eql(u8, role, "system") or std.mem.eql(u8, role, "developer")) {
                try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
                try emitText(self, allocator, &toks, &keys, role);
                try emitSpecial(allocator, &toks, &keys, Arch.message_token_id);
                try self.emitMessageContent(allocator, msg, &toks, &keys, &placements, &vis_row_cursor);
                try emitSpecial(allocator, &toks, &keys, Arch.eot_token_id);
            } else if (std.mem.eql(u8, role, "user")) {
                try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
                try emitText(self, allocator, &toks, &keys, "user");
                try emitSpecial(allocator, &toks, &keys, Arch.message_token_id);
                try self.emitMessageContent(allocator, msg, &toks, &keys, &placements, &vis_row_cursor);
                try emitSpecial(allocator, &toks, &keys, Arch.eot_token_id);
            } else if (std.mem.eql(u8, role, "tool")) {
                const tname = resolveToolName(messages, msg);
                const hdr_name = try escapeHeader(allocator, tname);
                defer allocator.free(hdr_name);
                const attr_name = try escapeAttr(allocator, tname);
                defer allocator.free(attr_name);

                try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
                var t_hdr: std.ArrayList(u8) = .empty;
                defer t_hdr.deinit(allocator);
                try t_hdr.appendSlice(allocator, "tool ");
                try t_hdr.appendSlice(allocator, hdr_name);
                try emitText(self, allocator, &toks, &keys, t_hdr.items);
                try emitSpecial(allocator, &toks, &keys, Arch.message_token_id);

                var open_tag: std.ArrayList(u8) = .empty;
                defer open_tag.deinit(allocator);
                try open_tag.appendSlice(allocator, "<tool_output name=\"");
                try open_tag.appendSlice(allocator, attr_name);
                try open_tag.appendSlice(allocator, "\">\n");
                try emitText(self, allocator, &toks, &keys, open_tag.items);
                try self.emitMessageContent(allocator, msg, &toks, &keys, &placements, &vis_row_cursor);
                try emitText(self, allocator, &toks, &keys, "\n</tool_output>");
                try emitSpecial(allocator, &toks, &keys, Arch.eot_token_id);
            } else if (std.mem.eql(u8, role, "assistant")) {
                if (msg.reasoning_content) |rc| {
                    if (rc.len > 0) {
                        const esc_rc = try escapeText(allocator, rc);
                        defer allocator.free(esc_rc);
                        try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
                        try emitText(self, allocator, &toks, &keys, "assistant to=self");
                        try emitSpecial(allocator, &toks, &keys, Arch.message_token_id);
                        try emitText(self, allocator, &toks, &keys, esc_rc);
                        try emitSpecial(allocator, &toks, &keys, Arch.eom_token_id);
                    }
                }
                if (msg.tool_calls.len > 0) {
                    if (msg.content.len > 0) {
                        const esc_c = try escapeText(allocator, msg.content);
                        defer allocator.free(esc_c);
                        try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
                        try emitText(self, allocator, &toks, &keys, "assistant to=commentary");
                        try emitSpecial(allocator, &toks, &keys, Arch.message_token_id);
                        try emitText(self, allocator, &toks, &keys, esc_c);
                        try emitSpecial(allocator, &toks, &keys, Arch.eom_token_id);
                    }
                    for (msg.tool_calls, 0..) |tc, ti| {
                        const tc_hdr = try escapeHeader(allocator, tc.name);
                        defer allocator.free(tc_hdr);
                        const atem_body = try renderAtemCall(allocator, tc);
                        defer allocator.free(atem_body);

                        try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
                        var ahdr: std.ArrayList(u8) = .empty;
                        defer ahdr.deinit(allocator);
                        try ahdr.appendSlice(allocator, "assistant to=");
                        try ahdr.appendSlice(allocator, tc_hdr);
                        try emitText(self, allocator, &toks, &keys, ahdr.items);
                        try emitSpecial(allocator, &toks, &keys, Arch.message_token_id);
                        try emitText(self, allocator, &toks, &keys, atem_body);
                        try emitSpecial(allocator, &toks, &keys, if (ti + 1 == msg.tool_calls.len) end_tok else Arch.eom_token_id);
                    }
                } else if (msg.content.len > 0 or msg.reasoning_content == null or msg.reasoning_content.?.len == 0) {
                    const esc_c = try escapeText(allocator, msg.content);
                    defer allocator.free(esc_c);
                    try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
                    try emitText(self, allocator, &toks, &keys, "assistant to=user");
                    try emitSpecial(allocator, &toks, &keys, Arch.message_token_id);
                    try emitText(self, allocator, &toks, &keys, esc_c);
                    try emitSpecial(allocator, &toks, &keys, Arch.eot_token_id);
                }
            }
        }

        // 5. Generation prompt: `<|start|>assistant`
        if (opts.add_generation_prompt) {
            try emitSpecial(allocator, &toks, &keys, Arch.start_token_id);
            try emitText(self, allocator, &toks, &keys, "assistant");
        }

        return .{
            .tokens = try toks.toOwnedSlice(allocator),
            .cache_keys = try keys.toOwnedSlice(allocator),
            .image_placements = try placements.toOwnedSlice(allocator),
        };
    }

    fn emitMessageContent(
        self: *const Tokenizer,
        allocator: Allocator,
        msg: ChatMessage,
        toks: *std.ArrayList(u32),
        keys: *std.ArrayList(u32),
        placements: *std.ArrayList(specs.ImagePlacement),
        vis_row_cursor: *u32,
    ) !void {
        if (msg.parts) |parts| {
            for (parts) |part| {
                switch (part) {
                    .text => |txt| {
                        const esc_t = try escapeText(allocator, txt);
                        defer allocator.free(esc_t);
                        const before = toks.items.len;
                        try self.encodeNonSpecialSpan(allocator, esc_t, toks);
                        try keys.appendSlice(allocator, toks.items[before..]);
                    },
                    .image => |im| {
                        // Exact `MuseGlimmerProcessor.replace_image_token`:
                        // `<|image_start|>` + `n_tokens * <|patch|>` + `<|image_end|>`
                        try toks.append(allocator, Arch.image_start_token_id);
                        try keys.append(allocator, Arch.image_start_token_id);
                        const token_start: u32 = @intCast(toks.items.len);
                        try placements.append(allocator, .{
                            .token_start = token_start,
                            .vis_row_start = vis_row_cursor.*,
                            .n_tokens = im.n_tokens,
                        });
                        vis_row_cursor.* += im.n_tokens;
                        for (0..im.n_tokens) |k_idx| {
                            try toks.append(allocator, Arch.patch_token_id);
                            try keys.append(allocator, vp.imageKeyToken(im.digest, @intCast(k_idx)));
                        }
                        try toks.append(allocator, Arch.image_end_token_id);
                        try keys.append(allocator, Arch.image_end_token_id);
                    },
                }
            }
        } else {
            const esc_c = try escapeText(allocator, msg.content);
            defer allocator.free(esc_c);
            const before = toks.items.len;
            try self.encodeNonSpecialSpan(allocator, esc_c, toks);
            try keys.appendSlice(allocator, toks.items[before..]);
        }
    }
};

fn resolveToolName(messages: []const ChatMessage, msg: ChatMessage) []const u8 {
    if (msg.name) |n| if (n.len > 0) return n;
    if (msg.tool_call_id) |tcid| {
        for (messages) |m| {
            for (m.tool_calls) |tc| {
                if (std.mem.eql(u8, tc.id, tcid)) return tc.name;
            }
        }
        return tcid;
    }
    return "tool";
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// Jinja `esc(value)`: neutralizes `<|`, `<image>`, `<video>`.
fn escapeText(allocator: Allocator, input: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, input.len + 16);
    var i: usize = 0;
    while (i < input.len) {
        if (input[i] == '<') {
            if (i + 1 < input.len and input[i + 1] == '|') {
                try out.appendSlice(allocator, "< |");
                i += 2;
                continue;
            }
            if (std.mem.startsWith(u8, input[i..], "<image>")) {
                try out.appendSlice(allocator, "< image>");
                i += 7;
                continue;
            }
            if (std.mem.startsWith(u8, input[i..], "<video>")) {
                try out.appendSlice(allocator, "< video>");
                i += 7;
                continue;
            }
        }
        try out.append(allocator, input[i]);
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

fn escapeHeader(allocator: Allocator, input: []const u8) ![]u8 {
    const base = try escapeText(allocator, input);
    for (base) |*ch| {
        if (ch.* == '\r' or ch.* == '\n') ch.* = ' ';
    }
    return base;
}

fn escapeAttr(allocator: Allocator, input: []const u8) ![]u8 {
    const hdr = try escapeHeader(allocator, input);
    defer allocator.free(hdr);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (hdr) |ch| {
        switch (ch) {
            '&' => try out.appendSlice(allocator, "&amp;"),
            '"' => try out.appendSlice(allocator, "&quot;"),
            '\'' => try out.appendSlice(allocator, "&#39;"),
            '<' => try out.appendSlice(allocator, "&lt;"),
            '>' => try out.appendSlice(allocator, "&gt;"),
            else => try out.append(allocator, ch),
        }
    }
    return out.toOwnedSlice(allocator);
}

fn replaceReasoningEffortWords(allocator: Allocator, input: []const u8) ![]u8 {
    const pairs = [_][2][]const u8{
        .{ "Reasoning effort", "Reasoning strength" },
        .{ "Reasoning Effort", "Reasoning Strength" },
        .{ "reasoning effort", "reasoning strength" },
        .{ "REASONING EFFORT", "REASONING STRENGTH" },
    };
    var cur = try allocator.dupe(u8, input);
    for (pairs) |pair| {
        if (std.mem.indexOf(u8, cur, pair[0]) == null) continue;
        var next: std.ArrayList(u8) = .empty;
        errdefer next.deinit(allocator);
        var i: usize = 0;
        while (i < cur.len) {
            if (std.mem.startsWith(u8, cur[i..], pair[0])) {
                try next.appendSlice(allocator, pair[1]);
                i += pair[0].len;
            } else {
                try next.append(allocator, cur[i]);
                i += 1;
            }
        }
        allocator.free(cur);
        cur = try next.toOwnedSlice(allocator);
    }
    return cur;
}

fn appendJsonEscapedString(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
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
                    var b: [6]u8 = undefined;
                    const hex = try std.fmt.bufPrint(&b, "\\u{x:0>4}", .{ch});
                    try out.appendSlice(allocator, hex);
                } else {
                    try out.append(allocator, ch);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

fn appendPyJsonValue(allocator: Allocator, out: *std.ArrayList(u8), v: std.json.Value) !void {
    switch (v) {
        .null => try out.appendSlice(allocator, "null"),
        .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
        .integer => |n| {
            var b: [32]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&b, "{d}", .{n}));
        },
        .float => |f| {
            var b: [64]u8 = undefined;
            try out.appendSlice(allocator, try std.fmt.bufPrint(&b, "{d}", .{f}));
        },
        .number_string => |s| try out.appendSlice(allocator, s),
        .string => |s| try appendJsonEscapedString(allocator, out, s),
        .array => |arr| {
            try out.append(allocator, '[');
            for (arr.items, 0..) |item, i| {
                if (i > 0) try out.appendSlice(allocator, ", ");
                try appendPyJsonValue(allocator, out, item);
            }
            try out.append(allocator, ']');
        },
        .object => |obj| {
            try out.append(allocator, '{');
            var it = obj.iterator();
            var first = true;
            while (it.next()) |e| {
                if (!first) try out.appendSlice(allocator, ", ");
                first = false;
                try appendJsonEscapedString(allocator, out, e.key_ptr.*);
                try out.appendSlice(allocator, ": ");
                try appendPyJsonValue(allocator, out, e.value_ptr.*);
            }
            try out.append(allocator, '}');
        },
    }
}

fn appendFnLine(allocator: Allocator, out: *std.ArrayList(u8), name: []const u8, fn_obj: std.json.ObjectMap) !void {
    const desc = if (fn_obj.get("description")) |d| (if (d == .string) d.string else "") else "";
    var params_buf: std.ArrayList(u8) = .empty;
    defer params_buf.deinit(allocator);
    if (fn_obj.get("parameters")) |pv| {
        if (pv == .object) {
            if (pv.object.count() == 0) {
                try params_buf.appendSlice(allocator, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
            } else {
                try appendPyJsonValue(allocator, &params_buf, pv);
                if (!pv.object.contains("additionalProperties") and params_buf.items.len > 0 and params_buf.items[params_buf.items.len - 1] == '}') {
                    params_buf.items.len -= 1;
                    try params_buf.appendSlice(allocator, ", \"additionalProperties\": false}");
                }
            }
        } else {
            try appendPyJsonValue(allocator, &params_buf, pv);
        }
    } else {
        try params_buf.appendSlice(allocator, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    }

    var name_j: std.ArrayList(u8) = .empty;
    defer name_j.deinit(allocator);
    try appendJsonEscapedString(allocator, &name_j, name);
    const esc_name = try escapeText(allocator, name_j.items);
    defer allocator.free(esc_name);

    var desc_j: std.ArrayList(u8) = .empty;
    defer desc_j.deinit(allocator);
    try appendJsonEscapedString(allocator, &desc_j, desc);
    const esc_desc = try escapeText(allocator, desc_j.items);
    defer allocator.free(esc_desc);

    const esc_p = try escapeText(allocator, params_buf.items);
    defer allocator.free(esc_p);

    try out.appendSlice(allocator, "\n{\"name\": ");
    try out.appendSlice(allocator, esc_name);
    try out.appendSlice(allocator, ", \"description\": ");
    try out.appendSlice(allocator, esc_desc);
    try out.appendSlice(allocator, ", \"parameters\": ");
    try out.appendSlice(allocator, esc_p);
    try out.append(allocator, '}');
}

fn appendToolDefs(allocator: Allocator, out: *std.ArrayList(u8), tools: []const std.json.Value) !void {
    try out.appendSlice(
        allocator,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n" ++
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n" ++
            "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n" ++
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n" ++
            "Here are the functions available in JSONSchema format:\n// Tool metadata",
    );

    var meta: std.ArrayList(u8) = .empty;
    defer meta.deinit(allocator);
    var fns: std.ArrayList(u8) = .empty;
    defer fns.deinit(allocator);
    var loose = false;

    for (tools) |tool| {
        if (tool != .object) continue;
        const fn_val = tool.object.get("function") orelse tool;
        if (fn_val != .object) continue;
        const fn_obj = fn_val.object;
        const name_v = fn_obj.get("name") orelse continue;
        if (name_v != .string) continue;
        if (!loose) {
            try meta.appendSlice(allocator, "\n{\"name\": \"\", \"description\": \"\"}");
            loose = true;
        }
        try appendFnLine(allocator, &fns, name_v.string, fn_obj);
    }

    try out.appendSlice(allocator, meta.items);
    try out.appendSlice(allocator, "\n// Function schemas");
    try out.appendSlice(allocator, fns.items);
    try out.appendSlice(
        allocator,
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n" ++
            "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n" ++
            "to=example_tool_name_1.example_function_name_1\n\n" ++
            "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n" ++
            "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n" ++
            "</atem:invoke>\n</atem:function_calls>\n\n" ++
            "to=example_tool_name_2.example_function_name_2\n\n" ++
            "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n" ++
            "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n" ++
            "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n" ++
            "</atem:invoke>\n</atem:function_calls>\n\n" ++
            "Tool Use Constraints:\n" ++
            "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.",
    );
}

fn appendValidRecipients(allocator: Allocator, out: *std.ArrayList(u8), tools: []const std.json.Value) !void {
    try out.appendSlice(
        allocator,
        "Use the appropriate recipient for each message:\n\n" ++
            "- \"self\": private reasoning and tool planning.\n" ++
            "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n",
    );
    var first_tool: ?[]const u8 = null;
    for (tools) |tool| {
        if (tool != .object) continue;
        const fn_val = tool.object.get("function") orelse tool;
        if (fn_val != .object) continue;
        if (fn_val.object.get("name")) |nv| {
            if (nv == .string) {
                first_tool = nv.string;
                break;
            }
        }
    }
    if (first_tool != null) {
        try out.appendSlice(allocator, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    try out.appendSlice(
        allocator,
        "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n" ++
            "# Valid recipients: \"self\", \"commentary\", ",
    );
    if (first_tool) |ft| {
        const esc_ft = try escapeHeader(allocator, ft);
        defer allocator.free(esc_ft);
        try out.appendSlice(allocator, "\"[func_name] (e.g., ");
        try out.appendSlice(allocator, esc_ft);
        try out.appendSlice(allocator, ")\", ");
    }
    try out.appendSlice(allocator, "\"user\".");
}

fn renderAtemCall(allocator: Allocator, tc: ToolCall) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    const attr_name = try escapeAttr(allocator, tc.name);
    defer allocator.free(attr_name);
    try out.appendSlice(allocator, "<atem:function_calls>\n<atem:invoke name=\"");
    try out.appendSlice(allocator, attr_name);
    try out.appendSlice(allocator, "\">\n");

    if (std.json.parseFromSlice(std.json.Value, allocator, tc.arguments_json, .{})) |parsed| {
        defer parsed.deinit();
        if (parsed.value == .object) {
            var it = parsed.value.object.iterator();
            while (it.next()) |entry| {
                const k_attr = try escapeAttr(allocator, entry.key_ptr.*);
                defer allocator.free(k_attr);
                try out.appendSlice(allocator, "<atem:parameter name=\"");
                try out.appendSlice(allocator, k_attr);
                try out.appendSlice(allocator, "\">");
                switch (entry.value_ptr.*) {
                    .bool => |b| try out.appendSlice(allocator, if (b) "true" else "false"),
                    .null => try out.appendSlice(allocator, "null"),
                    .string => |s| {
                        const es = try escapeText(allocator, s);
                        defer allocator.free(es);
                        try out.appendSlice(allocator, es);
                    },
                    else => |other| {
                        var jbuf: std.ArrayList(u8) = .empty;
                        defer jbuf.deinit(allocator);
                        try appendPyJsonValue(allocator, &jbuf, other);
                        const ej = try escapeText(allocator, jbuf.items);
                        defer allocator.free(ej);
                        try out.appendSlice(allocator, ej);
                    },
                }
                try out.appendSlice(allocator, "</atem:parameter>\n");
            }
        }
    } else |_| {}

    try out.appendSlice(allocator, "</atem:invoke>\n</atem:function_calls>");
    return out.toOwnedSlice(allocator);
}

// ============================================================================
// `<atem:function_calls>` Parser (for assistant tool-call messages)
// ============================================================================

pub const ParsedAtemCall = struct {
    name: []u8,
    arguments_json: []u8,

    pub fn deinit(self: *ParsedAtemCall, allocator: Allocator) void {
        allocator.free(self.name);
        allocator.free(self.arguments_json);
    }
};

fn unescapeXmlAttr(allocator: Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '&') {
            if (std.mem.startsWith(u8, raw[i..], "&quot;")) {
                try out.append(allocator, '"');
                i += 6;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], "&apos;") or std.mem.startsWith(u8, raw[i..], "&#39;")) {
                try out.append(allocator, '\'');
                i += if (raw[i + 1] == '#') 5 else 6;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], "&lt;")) {
                try out.append(allocator, '<');
                i += 4;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], "&gt;")) {
                try out.append(allocator, '>');
                i += 4;
                continue;
            }
            if (std.mem.startsWith(u8, raw[i..], "&amp;")) {
                try out.append(allocator, '&');
                i += 5;
                continue;
            }
        }
        try out.append(allocator, raw[i]);
        i += 1;
    }
    return out.toOwnedSlice(allocator);
}

/// Parses `<atem:invoke name="..."><atem:parameter name="k">v</atem:parameter>...</atem:invoke>` into
/// `(name, compact_arguments_json)`. Falls back to `fallback_name` if `<atem:invoke>` is omitted.
pub fn parseAtemCall(allocator: Allocator, body: []const u8, fallback_name: []const u8) !ParsedAtemCall {
    var fn_name: []u8 = undefined;
    var scan_pos: usize = 0;

    if (std.mem.indexOf(u8, body, "<atem:invoke")) |inv_start| {
        if (std.mem.indexOfPos(u8, body, inv_start, "name=\"")) |n_attr| {
            const val_s = n_attr + 6;
            if (std.mem.indexOfScalarPos(u8, body, val_s, '"')) |val_e| {
                fn_name = try unescapeXmlAttr(allocator, body[val_s..val_e]);
                scan_pos = val_e + 1;
            } else {
                fn_name = try allocator.dupe(u8, fallback_name);
            }
        } else {
            fn_name = try allocator.dupe(u8, fallback_name);
        }
    } else {
        fn_name = try allocator.dupe(u8, fallback_name);
    }
    errdefer allocator.free(fn_name);

    var args_json: std.ArrayList(u8) = .empty;
    errdefer args_json.deinit(allocator);
    try args_json.append(allocator, '{');
    var first = true;

    while (std.mem.indexOfPos(u8, body, scan_pos, "<atem:parameter")) |p_start| {
        const name_attr = std.mem.indexOfPos(u8, body, p_start, "name=\"") orelse break;
        const k_s = name_attr + 6;
        const k_e = std.mem.indexOfScalarPos(u8, body, k_s, '"') orelse break;
        const tag_gt = std.mem.indexOfScalarPos(u8, body, k_e, '>') orelse break;
        const val_start = tag_gt + 1;
        const val_end = std.mem.indexOfPos(u8, body, val_start, "</atem:parameter>") orelse break;

        const key = try unescapeXmlAttr(allocator, body[k_s..k_e]);
        defer allocator.free(key);
        const val_raw = body[val_start..val_end];

        if (!first) try args_json.append(allocator, ',');
        first = false;
        try appendJsonEscapedString(allocator, &args_json, key);
        try args_json.append(allocator, ':');

        // Preserve JSON literals (objects, arrays, booleans, numbers, null) when valid JSON; otherwise quote as string.
        const trimmed = std.mem.trim(u8, val_raw, " \t\r\n");
        const looks_json = trimmed.len > 0 and (trimmed[0] == '{' or trimmed[0] == '[' or
            std.mem.eql(u8, trimmed, "true") or std.mem.eql(u8, trimmed, "false") or
            std.mem.eql(u8, trimmed, "null") or
            (trimmed[0] == '-' or (trimmed[0] >= '0' and trimmed[0] <= '9')));
        var emitted_json = false;
        if (looks_json) {
            if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{})) |pv| {
                pv.deinit();
                try args_json.appendSlice(allocator, trimmed);
                emitted_json = true;
            } else |_| {}
        }
        if (!emitted_json) {
            try appendJsonEscapedString(allocator, &args_json, val_raw);
        }

        scan_pos = val_end + "</atem:parameter>".len;
    }

    try args_json.append(allocator, '}');
    return .{
        .name = fn_name,
        .arguments_json = try args_json.toOwnedSlice(allocator),
    };
}

test "parseAtemCall extracts function name and typed parameters" {
    const alloc = std.testing.allocator;
    const sample =
        "<atem:function_calls>\n" ++
        "<atem:invoke name=\"get_weather\">\n" ++
        "<atem:parameter name=\"city\">Melbourne</atem:parameter>\n" ++
        "<atem:parameter name=\"days\">3</atem:parameter>\n" ++
        "<atem:parameter name=\"metric\">true</atem:parameter>\n" ++
        "<atem:parameter name=\"tags\">[\"rain\", \"wind\"]</atem:parameter>\n" ++
        "</atem:invoke>\n" ++
        "</atem:function_calls>";
    var parsed = try parseAtemCall(alloc, sample, "fallback");
    defer parsed.deinit(alloc);
    try std.testing.expectEqualStrings("get_weather", parsed.name);
    try std.testing.expectEqualStrings("{\"city\":\"Melbourne\",\"days\":3,\"metric\":true,\"tags\":[\"rain\", \"wind\"]}", parsed.arguments_json);
}
