const std = @import("std");
const Allocator = std.mem.Allocator;

const posix = struct {
    const O_RDONLY: c_int = 0;
    const SEEK_SET: c_int = 0;
    const SEEK_END: c_int = 2;
    const PROT_READ: c_int = 0x01;
    const MAP_PRIVATE: c_int = 0x0002;
    const MAP_FAILED_ADDR: usize = std.math.maxInt(usize);

    extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn read(fd: c_int, buf: [*]u8, nbyte: usize) isize;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
    extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;
};

/// Inkling 2 special / control token IDs (`added_tokens` 199998..200057).
pub const SpecialTokens = struct {
    pub const unused: u32 = 199998;
    pub const endoftext: u32 = 199999;
    pub const message_user: u32 = 200000;
    pub const message_model: u32 = 200001;
    pub const message_system: u32 = 200002;
    pub const message_tool: u32 = 200003;
    pub const content_text: u32 = 200004;
    pub const content_image: u32 = 200005;
    pub const content_model_end_sampling: u32 = 200006;
    pub const content_thinking: u32 = 200008;
    pub const end_message: u32 = 200010;
    pub const content_tool_error: u32 = 200022;
    pub const content_xml: u32 = 200024;
    pub const begin_of_text: u32 = 200028;
    pub const content_invoke_tool_json: u32 = 200049;
    pub const content_invoke_tool_text: u32 = 200057;
};

pub const ToolCall = struct {
    id: []const u8 = "call_0",
    name: []const u8,
    /// Canonical compact JSON object string (keys sorted lexicographically, e.g. `{"city":"Paris"}`).
    arguments_json: []const u8 = "{}",
};

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8 = "",
    reasoning_content: ?[]const u8 = null,
    name: ?[]const u8 = null,
    tool_call_id: ?[]const u8 = null,
    tool_calls: []const ToolCall = &.{},
};

pub const ChatFormatOptions = struct {
    reasoning_effort: []const u8 = "high",
    enable_thinking: bool = true,
    prefill_assistant_text: bool = false,
    tools_declare_json: ?[]const u8 = null,
};

// ============================================================================
// GPT-2 / GPT-4 / GPT-4o ByteLevel Bijective Tables
// ============================================================================

pub const ByteLevelTables = struct {
    byte_to_unicode: [256]u21,
    unicode_to_byte: [512]u16, // 0..255 valid byte, 0xFFFF invalid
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
    for (0..256) |b| {
        u2b[b2u[b]] = @intCast(b);
    }

    break :blk .{
        .byte_to_unicode = b2u,
        .unicode_to_byte = u2b,
    };
};

/// Encodes raw bytes into GPT-2/GPT-4 ByteLevel UTF-8 representation.
pub fn encodeByteLevel(raw: []const u8, out: []u8) usize {
    var w: usize = 0;
    for (raw) |b| {
        const cp = byte_level_tables.byte_to_unicode[b];
        if (cp < 0x80) {
            out[w] = @intCast(cp);
            w += 1;
        } else {
            out[w] = @intCast(0xC0 | (cp >> 6));
            out[w + 1] = @intCast(0x80 | (cp & 0x3F));
            w += 2;
        }
    }
    return w;
}

/// Decodes a GPT-2/GPT-4 ByteLevel UTF-8 string back into raw bytes.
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

// ============================================================================
// Exact Unicode General Category Tables for GPT-4o (`o200k_base`) Pre-Tokenizer
// ============================================================================

const CharClass = enum(u3) {
    other = 0, // [^\s\p{L}\p{N}] and not \p{M}
    lu = 1, // \p{Lu} | \p{Lt}
    ll = 2, // \p{Ll}
    lo = 3, // \p{Lm} | \p{Lo}
    mark = 4, // \p{Mn} | \p{Mc} | \p{Me}
    num = 5, // \p{Nd} | \p{Nl} | \p{No}
    ws = 6, // Unicode White_Space (\s)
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
    return @enumFromInt(@as(u3, @intCast(unicode_runs[lo] & 0x7)));
}

inline fn isLetter(cls: CharClass) bool {
    return switch (cls) {
        .lu, .ll, .lo => true,
        else => false,
    };
}

inline fn isUpperEtc(cls: CharClass) bool {
    return switch (cls) {
        .lu, .lo, .mark => true,
        else => false,
    };
}

inline fn isLowerEtc(cls: CharClass) bool {
    return switch (cls) {
        .ll, .lo, .mark => true,
        else => false,
    };
}

const DecodedCp = struct {
    cp: u21,
    len: u3,
    cls: CharClass,
};

inline fn decodeUtf8At(bytes: []const u8, pos: usize) DecodedCp {
    const b0 = bytes[pos];
    if (b0 < 0x80) {
        return .{ .cp = b0, .len = 1, .cls = ascii_classes[b0] };
    }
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
            if (cp >= 0x800 and (cp < 0xD800 or cp > 0xDFFF)) {
                return .{ .cp = cp, .len = 3, .cls = classifyCodepoint(cp) };
            }
        }
    } else if ((b0 & 0xF8) == 0xF0 and pos + 3 < bytes.len) {
        const b1 = bytes[pos + 1];
        const b2 = bytes[pos + 2];
        const b3 = bytes[pos + 3];
        if ((b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80 and (b3 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x07) << 18) | (@as(u21, b1 & 0x3F) << 12) | (@as(u21, b2 & 0x3F) << 6) | @as(u21, b3 & 0x3F);
            if (cp >= 0x10000 and cp <= 0x10FFFF) {
                return .{ .cp = cp, .len = 4, .cls = classifyCodepoint(cp) };
            }
        }
    }
    return .{ .cp = 0xFFFD, .len = 1, .cls = .other };
}

inline fn matchContraction(bytes: []const u8, pos: usize) usize {
    // (?i:'s|'t|'re|'ve|'m|'ll|'d) — note Unicode case-fold of 's' includes U+017F (0xC5 0xBF)
    if (pos + 2 <= bytes.len and bytes[pos] == '\'') {
        const b1 = bytes[pos + 1];
        if (b1 < 0x80) {
            const lower1 = b1 | 0x20;
            if (lower1 == 's' or lower1 == 't' or lower1 == 'm' or lower1 == 'd') {
                return pos + 2;
            }
            if (pos + 3 <= bytes.len) {
                const b2 = bytes[pos + 2];
                if (b2 < 0x80) {
                    const lower2 = b2 | 0x20;
                    if ((lower1 == 'r' and lower2 == 'e') or
                        (lower1 == 'v' and lower2 == 'e') or
                        (lower1 == 'l' and lower2 == 'l'))
                    {
                        return pos + 3;
                    }
                }
            }
        } else if (pos + 3 <= bytes.len and b1 == 0xC5 and bytes[pos + 2] == 0xBF) {
            return pos + 3;
        }
    }
    return pos;
}

/// Returns the byte end index of the next GPT-4o (`o200k_base`) pre-tokenization chunk starting at `pos`.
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
                const d_next = decodeUtf8At(bytes, i);
                if (isLowerEtc(d_next.cls)) {
                    i += d_next.len;
                    while (i < n) {
                        const d2 = decodeUtf8At(bytes, i);
                        if (!isLowerEtc(d2.cls)) break;
                        i += d2.len;
                    }
                    return matchContraction(bytes, i);
                }
            }
            if (last_lo_end) |lo_end| {
                return matchContraction(bytes, lo_end);
            }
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
                while (i < n and (bytes[i] == '\r' or bytes[i] == '\n' or bytes[i] == '/')) {
                    i += 1;
                }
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
        if (d.cp == '\r' or d.cp == '\n') {
            last_crlf_end = ws_end;
        }
    }
    if (last_crlf_end) |crlf_end| return crlf_end;
    if (ws_end == n) return ws_end;
    if (ws_count >= 2) return prev_ws_start;
    return ws_end;
}

// ============================================================================
// Fast Zero-Allocation RFC-8259 JSON Cursor for `tokenizer.json`
// ============================================================================

const JsonCursor = struct {
    src: []const u8,
    pos: usize = 0,

    fn skipWs(self: *JsonCursor) void {
        var p = self.pos;
        const s = self.src;
        while (p < s.len) {
            switch (s[p]) {
                ' ', '\t', '\r', '\n' => p += 1,
                else => break,
            }
        }
        self.pos = p;
    }

    fn peek(self: *JsonCursor) !u8 {
        self.skipWs();
        if (self.pos >= self.src.len) return error.UnexpectedEndOfJson;
        return self.src[self.pos];
    }

    fn expectByte(self: *JsonCursor, expected: u8) !void {
        const b = try self.peek();
        if (b != expected) return error.InvalidJsonSyntax;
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

    /// Reads a JSON string; returns a direct slice of `src` when unescaped, or writes into `scratch`.
    fn readString(self: *JsonCursor, scratch: []u8) ![]const u8 {
        try self.expectByte('"');
        const start = self.pos;
        var p = start;
        const s = self.src;
        while (p < s.len) {
            const ch = s[p];
            if (ch == '"') {
                self.pos = p + 1;
                return s[start..p];
            }
            if (ch == '\\') break;
            p += 1;
        }
        if (p >= s.len) return error.UnexpectedEndOfJson;

        const prefix_len = p - start;
        if (prefix_len > scratch.len) return error.TokenTooLong;
        @memcpy(scratch[0..prefix_len], s[start..p]);
        var w: usize = prefix_len;

        while (p < s.len) {
            const ch = s[p];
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
            if (p >= s.len) return error.UnexpectedEndOfJson;
            const esc = s[p];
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
                    if (p + 4 > s.len) return error.InvalidJsonEscape;
                    const u1_val = try parseHex4(s[p .. p + 4]);
                    p += 4;
                    var codepoint: u21 = u1_val;
                    if (u1_val >= 0xD800 and u1_val <= 0xDBFF) {
                        if (p + 6 > s.len or s[p] != '\\' or s[p + 1] != 'u') return error.InvalidJsonEscape;
                        const u2_val = try parseHex4(s[p + 2 .. p + 6]);
                        if (u2_val < 0xDC00 or u2_val > 0xDFFF) return error.InvalidJsonEscape;
                        p += 6;
                        codepoint = 0x10000 + ((@as(u21, u1_val - 0xD800) << 10) | @as(u21, u2_val - 0xDC00));
                    }
                    if (w + 4 > scratch.len) return error.TokenTooLong;
                    const enc_len = std.unicode.utf8Encode(codepoint, scratch[w .. w + 4]) catch return error.InvalidJsonEscape;
                    w += enc_len;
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
        const s = self.src;
        while (p < s.len) {
            const ch = s[p];
            if (ch == '"') {
                self.pos = p + 1;
                return;
            }
            if (ch == '\\') {
                p += 2;
            } else {
                p += 1;
            }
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

// ============================================================================
// GPT-4o ByteLevel BPE Tokenizer + Inkling 2 Chat Template
// ============================================================================

pub const Tokenizer = struct {
    pub const Special = SpecialTokens;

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

    pub const AddedToken = struct {
        id: u32,
        offset: u32,
        len: u32,
        special: bool,
    };

    allocator: Allocator,
    raw_pool: []u8,
    token_spans: []TokenSpan,
    raw_vocab: std.StringHashMapUnmanaged(u32),
    merges: std.AutoHashMapUnmanaged(u64, MergeVal),
    byte_tokens: [256]u32,
    added_tokens: []AddedToken,
    added_first_byte: [256]bool,
    only_lt_added_prefix: bool,
    ignore_merges: bool,

    pub const load = initFromFile;
    pub const init = initFromFile;

    pub fn initFromFile(allocator: Allocator, path: []const u8) !Tokenizer {
        var path_buf: [4096]u8 = undefined;
        if (path.len >= path_buf.len) return error.NameTooLong;
        @memcpy(path_buf[0..path.len], path);
        path_buf[path.len] = 0;

        const fd = posix.open(@ptrCast(&path_buf), posix.O_RDONLY);
        if (fd < 0) return error.FileNotFound;
        defer _ = posix.close(fd);

        const end_off = posix.lseek(fd, 0, posix.SEEK_END);
        if (end_off <= 0) return error.FileStatFailed;
        _ = posix.lseek(fd, 0, posix.SEEK_SET);
        const file_len: usize = @intCast(end_off);

        const mapped = posix.mmap(null, file_len, posix.PROT_READ, posix.MAP_PRIVATE, fd, 0);
        if (mapped) |ptr| {
            if (@intFromPtr(ptr) != posix.MAP_FAILED_ADDR) {
                defer _ = posix.munmap(ptr, file_len);
                const slice: [*]const u8 = @ptrCast(ptr);
                return initFromJson(allocator, slice[0..file_len]);
            }
        }

        const buf = try allocator.alloc(u8, file_len);
        defer allocator.free(buf);
        var read_total: usize = 0;
        while (read_total < file_len) {
            const rc = posix.read(fd, buf[read_total..].ptr, file_len - read_total);
            if (rc <= 0) return error.FileReadFailed;
            read_total += @intCast(rc);
        }
        return initFromJson(allocator, buf);
    }

    pub fn initFromJson(allocator: Allocator, json_bytes: []const u8) !Tokenizer {
        var raw_pool: std.ArrayList(u8) = .empty;
        errdefer raw_pool.deinit(allocator);
        try raw_pool.ensureTotalCapacity(allocator, 1_600_000);

        var spans: std.ArrayList(TokenSpan) = .empty;
        errdefer spans.deinit(allocator);
        try spans.ensureTotalCapacity(allocator, 200_100);

        var added_list: std.ArrayList(AddedToken) = .empty;
        errdefer added_list.deinit(allocator);

        var raw_vocab: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer raw_vocab.deinit(allocator);

        var merges_map: std.AutoHashMapUnmanaged(u64, MergeVal) = .empty;
        errdefer merges_map.deinit(allocator);

        var ignore_merges: bool = true;
        var deferred_merges_pos: ?usize = null;
        var vocab_populated: bool = false;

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
                            var is_special: bool = true;

                            if (try cur.peek() != '}') {
                                while (true) {
                                    const ak = try cur.readString(&key_scratch);
                                    try cur.expectByte(':');
                                    if (std.mem.eql(u8, ak, "id")) {
                                        tok_id = try cur.readU32();
                                    } else if (std.mem.eql(u8, ak, "content")) {
                                        const content_str = try cur.readString(&val_scratch);
                                        content_off = @intCast(raw_pool.items.len);
                                        content_len = @intCast(content_str.len);
                                        try raw_pool.appendSlice(allocator, content_str);
                                    } else if (std.mem.eql(u8, ak, "special")) {
                                        is_special = try cur.readBool();
                                    } else {
                                        try cur.skipValue();
                                    }
                                    const sep_inner = try cur.peek();
                                    cur.pos += 1;
                                    if (sep_inner == '}') break;
                                    if (sep_inner != ',') return error.InvalidJsonSyntax;
                                }
                            } else {
                                cur.pos += 1;
                            }

                            if (tok_id) |id| {
                                try ensureSpanIndex(allocator, &spans, id);
                                spans.items[id] = .{
                                    .offset = content_off,
                                    .len = @intCast(content_len),
                                    .is_special = is_special,
                                    .present = true,
                                };
                                try added_list.append(allocator, .{
                                    .id = id,
                                    .offset = content_off,
                                    .len = content_len,
                                    .special = is_special,
                                });
                            }

                            const sep_arr = try cur.peek();
                            cur.pos += 1;
                            if (sep_arr == ']') break;
                            if (sep_arr != ',') return error.InvalidJsonSyntax;
                        }
                    } else {
                        cur.pos += 1;
                    }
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
                                } else {
                                    cur.pos += 1;
                                }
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
                    } else {
                        cur.pos += 1;
                    }
                } else {
                    try cur.skipValue();
                }

                const sep_top = try cur.peek();
                cur.pos += 1;
                if (sep_top == '}') break;
                if (sep_top != ',') return error.InvalidJsonSyntax;
            }
        }

        // Finalize `raw_pool` before taking slice references into it for `raw_vocab`!
        const owned_pool = try raw_pool.toOwnedSlice(allocator);
        errdefer allocator.free(owned_pool);

        const owned_spans = try spans.toOwnedSlice(allocator);
        errdefer allocator.free(owned_spans);

        try raw_vocab.ensureTotalCapacity(allocator, @intCast(owned_spans.len + (owned_spans.len / 3) + 64));
        var byte_tokens: [256]u32 = @splat(0);
        for (owned_spans, 0..) |sp, id| {
            if (sp.present and !sp.is_special) {
                const bytes = owned_pool[sp.offset .. sp.offset + sp.len];
                raw_vocab.putAssumeCapacity(bytes, @intCast(id));
                if (bytes.len == 1) {
                    byte_tokens[bytes[0]] = @intCast(id);
                }
                vocab_populated = true;
            }
        }
        if (!vocab_populated) return error.EmptyVocab;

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
                    if (!gop.found_existing) {
                        gop.value_ptr.* = .{ .rank = rank, .new_id = id_ab };
                    }
                    rank += 1;

                    const sep = try mcur.peek();
                    mcur.pos += 1;
                    if (sep == ']') break;
                    if (sep != ',') return error.InvalidJsonSyntax;
                }
            }
        }

        // Sort added_tokens by descending length so longest match wins at any byte offset.
        const owned_added = try added_list.toOwnedSlice(allocator);
        errdefer allocator.free(owned_added);
        std.mem.sort(AddedToken, owned_added, {}, struct {
            fn lessThan(_: void, a: AddedToken, b: AddedToken) bool {
                return a.len > b.len;
            }
        }.lessThan);

        var first_byte: [256]bool = @splat(false);
        var only_lt = true;
        for (owned_added) |at| {
            if (at.len > 0) {
                const fb = owned_pool[at.offset];
                first_byte[fb] = true;
                if (fb != '<') only_lt = false;
            }
        }

        return .{
            .allocator = allocator,
            .raw_pool = owned_pool,
            .token_spans = owned_spans,
            .raw_vocab = raw_vocab,
            .merges = merges_map,
            .byte_tokens = byte_tokens,
            .added_tokens = owned_added,
            .added_first_byte = first_byte,
            .only_lt_added_prefix = only_lt,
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
        self.allocator.free(self.added_tokens);
        self.raw_vocab.deinit(self.allocator);
        self.merges.deinit(self.allocator);
    }

    pub fn vocabSize(self: *const Tokenizer) usize {
        return self.token_spans.len;
    }

    pub fn isSpecialToken(self: *const Tokenizer, id: u32) bool {
        if (id >= self.token_spans.len) return false;
        return self.token_spans[id].is_special;
    }

    pub fn tokenToId(self: *const Tokenizer, token_bytes: []const u8) ?u32 {
        for (self.added_tokens) |at| {
            const s = self.raw_pool[at.offset .. at.offset + at.len];
            if (std.mem.eql(u8, s, token_bytes)) return at.id;
        }
        return self.raw_vocab.get(token_bytes);
    }

    /// Zero-allocation streaming token decode. Copies the decoded bytes of `id` into `buf`
    /// (or returns the immutable pool slice directly if `buf` is smaller than the token).
    pub fn decodeTokenBytes(self: *const Tokenizer, id: u32, buf: []u8) []const u8 {
        if (id >= self.token_spans.len) return "";
        const sp = self.token_spans[id];
        if (!sp.present) return "";
        const src = self.raw_pool[sp.offset .. sp.offset + sp.len];
        if (src.len <= buf.len) {
            @memcpy(buf[0..src.len], src);
            return buf[0..src.len];
        }
        return src;
    }

    /// Decodes a sequence of token IDs into UTF-8 bytes, optionally skipping special tokens.
    pub fn decode(self: *const Tokenizer, allocator: Allocator, ids: []const u32, skip_special: bool) ![]u8 {
        var total_len: usize = 0;
        for (ids) |id| {
            if (id >= self.token_spans.len) continue;
            const sp = self.token_spans[id];
            if (!sp.present) continue;
            if (skip_special and sp.is_special) continue;
            total_len += sp.len;
        }
        const out = try allocator.alloc(u8, total_len);
        var w: usize = 0;
        for (ids) |id| {
            if (id >= self.token_spans.len) continue;
            const sp = self.token_spans[id];
            if (!sp.present) continue;
            if (skip_special and sp.is_special) continue;
            const src = self.raw_pool[sp.offset .. sp.offset + sp.len];
            @memcpy(out[w .. w + src.len], src);
            w += src.len;
        }
        return out;
    }

    /// Encodes UTF-8 text into BPE token IDs (splitting added special tokens first).
    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, (text.len / 3) + 8);
        try self.encodeInto(allocator, text, &out);
        return out.toOwnedSlice(allocator);
    }

    pub fn encodeOrdinary(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, text.len / 3 + 8);
        try self.encodeNonSpecialSpan(allocator, text, &out);
        return out.toOwnedSlice(allocator);
    }

    pub fn encodeInto(self: *const Tokenizer, allocator: Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var span_start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.added_tokens.len == 0) {
                i = text.len;
                break;
            }
            if (self.only_lt_added_prefix) {
                const rel = std.mem.indexOfScalar(u8, text[i..], '<') orelse {
                    i = text.len;
                    break;
                };
                i += rel;
            } else if (!self.added_first_byte[text[i]]) {
                i += 1;
                continue;
            }

            if (self.matchAddedTokenAt(text[i..])) |at| {
                if (i > span_start) {
                    try self.encodeNonSpecialSpan(allocator, text[span_start..i], out);
                }
                try out.append(allocator, at.id);
                i += at.len;
                span_start = i;
            } else {
                i += 1;
            }
        }
        if (span_start < text.len) {
            try self.encodeNonSpecialSpan(allocator, text[span_start..], out);
        }
    }

    fn matchAddedTokenAt(self: *const Tokenizer, rem: []const u8) ?AddedToken {
        // Common Inkling-2 fast-path: all added tokens start with "<|"
        if (self.only_lt_added_prefix) {
            if (rem.len < 4 or rem[1] != '|') return null;
        }
        for (self.added_tokens) |at| {
            if (rem.len >= at.len) {
                const pat = self.raw_pool[at.offset .. at.offset + at.len];
                if (std.mem.eql(u8, rem[0..at.len], pat)) return at;
            }
        }
        return null;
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

        // Fast zero-alloc stack BPE loop for typical pre-tokenized words (<= 128 bytes)
        if (chunk.len <= 128) {
            var parts: [128]u32 = undefined;
            var len = chunk.len;
            for (chunk, 0..) |b, idx| {
                parts[idx] = self.byte_tokens[b];
            }

            while (len >= 2) {
                var best_rank: u32 = std.math.maxInt(u32);
                var best_idx: usize = 0;
                var best_new_id: u32 = 0;

                for (0..(len - 1)) |idx| {
                    const pair_key = (@as(u64, parts[idx]) << 32) | @as(u64, parts[idx + 1]);
                    if (self.merges.get(pair_key)) |mv| {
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
                while (shift_idx + 1 < len) : (shift_idx += 1) {
                    parts[shift_idx] = parts[shift_idx + 1];
                }
                len -= 1;
            }
            try out.appendSlice(allocator, parts[0..len]);
            return;
        }

        // O(N log N) doubly-linked list + binary min-heap for arbitrarily large chunks
        try self.encodeBpeChunkHeap(allocator, chunk, out);
    }

    const BpeNode = struct {
        id: u32,
        prev: u32, // std.math.maxInt(u32) = none
        next: u32, // std.math.maxInt(u32) = none
        alive: bool,
    };

    const HeapItem = struct {
        rank: u32,
        left: u32,
        id_a: u32,
        id_b: u32,
        new_id: u32,

        fn lessThan(a: HeapItem, b: HeapItem) bool {
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.left < b.left;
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
            const id_a = nodes[idx].id;
            const id_b = nodes[idx + 1].id;
            if (self.merges.get((@as(u64, id_a) << 32) | @as(u64, id_b))) |mv| {
                try heapPush(allocator, &heap, .{
                    .rank = mv.rank,
                    .left = @intCast(idx),
                    .id_a = id_a,
                    .id_b = id_b,
                    .new_id = mv.new_id,
                });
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

            const pl = nodes[l].prev;
            if (pl != none) {
                const a = nodes[pl].id;
                const b = nodes[l].id;
                if (self.merges.get((@as(u64, a) << 32) | @as(u64, b))) |mv| {
                    try heapPush(allocator, &heap, .{
                        .rank = mv.rank,
                        .left = pl,
                        .id_a = a,
                        .id_b = b,
                        .new_id = mv.new_id,
                    });
                }
            }
            if (nr != none) {
                const a = nodes[l].id;
                const b = nodes[nr].id;
                if (self.merges.get((@as(u64, a) << 32) | @as(u64, b))) |mv| {
                    try heapPush(allocator, &heap, .{
                        .rank = mv.rank,
                        .left = l,
                        .id_a = a,
                        .id_b = b,
                        .new_id = mv.new_id,
                    });
                }
            }
        }

        var cur: u32 = 0;
        while (cur != none) : (cur = nodes[cur].next) {
            try out.append(allocator, nodes[cur].id);
        }
    }

    pub fn formatChatPrompt(
        self: *const Tokenizer,
        allocator: Allocator,
        messages: []const ChatMessage,
        reasoning_effort: []const u8,
        enable_thinking: bool,
    ) ![]u8 {
        _ = self;
        return renderChatPrompt(allocator, messages, .{
            .reasoning_effort = reasoning_effort,
            .enable_thinking = enable_thinking,
            .prefill_assistant_text = false,
        });
    }

    pub fn formatChatPromptEx(
        self: *const Tokenizer,
        allocator: Allocator,
        messages: []const ChatMessage,
        reasoning_effort: []const u8,
        enable_thinking: bool,
        prefill_assistant_text: bool,
    ) ![]u8 {
        _ = self;
        return renderChatPrompt(allocator, messages, .{
            .reasoning_effort = reasoning_effort,
            .enable_thinking = enable_thinking,
            .prefill_assistant_text = prefill_assistant_text,
        });
    }

    pub fn formatChatPromptWithOptions(
        self: *const Tokenizer,
        allocator: Allocator,
        messages: []const ChatMessage,
        opts: ChatFormatOptions,
    ) ![]u8 {
        _ = self;
        return renderChatPrompt(allocator, messages, opts);
    }
};

// ============================================================================
// Standalone Inkling 2 `chat_template.jinja` Formatter
// ============================================================================

pub fn formatChatPrompt(
    allocator: Allocator,
    messages: []const ChatMessage,
    reasoning_effort: []const u8,
    enable_thinking: bool,
) ![]u8 {
    return renderChatPrompt(allocator, messages, .{
        .reasoning_effort = reasoning_effort,
        .enable_thinking = enable_thinking,
        .prefill_assistant_text = false,
    });
}

pub fn formatChatPromptEx(
    allocator: Allocator,
    messages: []const ChatMessage,
    reasoning_effort: []const u8,
    enable_thinking: bool,
    prefill_assistant_text: bool,
) ![]u8 {
    return renderChatPrompt(allocator, messages, .{
        .reasoning_effort = reasoning_effort,
        .enable_thinking = enable_thinking,
        .prefill_assistant_text = prefill_assistant_text,
    });
}

pub fn renderChatPrompt(
    allocator: Allocator,
    messages: []const ChatMessage,
    opts: ChatFormatOptions,
) ![]u8 {
    var eff_buf: [32]u8 = undefined;
    const eff_str = try resolveEffortString(opts.reasoning_effort, opts.enable_thinking, &eff_buf);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 256);

    if (opts.tools_declare_json) |td| {
        if (td.len > 0) {
            try out.appendSlice(allocator, "<|message_system|>tool_declare<|content_xml|>");
            try out.appendSlice(allocator, td);
            try out.appendSlice(allocator, "<|end_message|>");
        }
    }

    var effort_emitted = false;

    for (messages) |msg| {
        const role_tok = if (std.mem.eql(u8, msg.role, "user"))
            "<|message_user|>"
        else if (std.mem.eql(u8, msg.role, "assistant"))
            "<|message_model|>"
        else if (std.mem.eql(u8, msg.role, "system"))
            "<|message_system|>"
        else if (std.mem.eql(u8, msg.role, "tool"))
            "<|message_tool|>"
        else
            return error.InvalidRole;

        if (!effort_emitted and !std.mem.eql(u8, msg.role, "system")) {
            try emitThinkingEffort(allocator, &out, eff_str);
            effort_emitted = true;
        }

        var header_name: []const u8 = "";
        if (std.mem.eql(u8, msg.role, "tool")) {
            if (msg.name) |nm| {
                if (nm.len > 0) header_name = nm;
            }
            if (header_name.len == 0) {
                if (msg.tool_call_id) |tc_id| {
                    if (tc_id.len > 0) {
                        outer: for (messages) |prev| {
                            if (std.mem.eql(u8, prev.role, "assistant")) {
                                for (prev.tool_calls) |tc| {
                                    if (std.mem.eql(u8, tc.id, tc_id) and tc.name.len > 0) {
                                        header_name = tc.name;
                                        break :outer;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        } else if (std.mem.eql(u8, msg.role, "assistant")) {
            if (msg.name) |nm| {
                if (nm.len > 0) header_name = nm;
            }
        }

        const is_assistant = std.mem.eql(u8, msg.role, "assistant");
        const has_reasoning = is_assistant and msg.reasoning_content != null and msg.reasoning_content.?.len > 0;
        const has_tool_calls = is_assistant and msg.tool_calls.len > 0;

        if (has_reasoning) {
            try out.appendSlice(allocator, role_tok);
            if (header_name.len > 0) try out.appendSlice(allocator, header_name);
            try out.appendSlice(allocator, "<|content_thinking|>");
            try out.appendSlice(allocator, msg.reasoning_content.?);
            try out.appendSlice(allocator, "<|end_message|>");
        }

        if (msg.content.len > 0 or !(is_assistant and (has_reasoning or has_tool_calls))) {
            try out.appendSlice(allocator, role_tok);
            if (header_name.len > 0) try out.appendSlice(allocator, header_name);
            try out.appendSlice(allocator, "<|content_text|>");
            try out.appendSlice(allocator, msg.content);
            try out.appendSlice(allocator, "<|end_message|>");
        }

        if (has_tool_calls) {
            for (msg.tool_calls) |tc| {
                try out.appendSlice(allocator, "<|message_model|>");
                try out.appendSlice(allocator, tc.name);
                try out.appendSlice(allocator, "<|content_invoke_tool_json|>{\"name\":");
                try appendEscapedJsonString(allocator, &out, tc.name);
                try out.appendSlice(allocator, ",\"args\":");
                try out.appendSlice(allocator, if (tc.arguments_json.len > 0) tc.arguments_json else "{}");
                try out.appendSlice(allocator, "}<|end_message|>");
            }
        }

        if (is_assistant) {
            try out.appendSlice(allocator, "<|content_model_end_sampling|>");
        }
    }

    if (!effort_emitted) {
        try emitThinkingEffort(allocator, &out, eff_str);
    }

    if (opts.prefill_assistant_text) {
        try out.appendSlice(allocator, "<|message_model|><|content_text|>");
    }

    return out.toOwnedSlice(allocator);
}

fn appendEscapedJsonString(allocator: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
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
            0x00...0x07, 0x0B, 0x0E...0x1F => {
                var esc_buf: [6]u8 = undefined;
                const esc = std.fmt.bufPrint(&esc_buf, "\\u{X:0>4}", .{ch}) catch unreachable;
                try out.appendSlice(allocator, esc);
            },
            else => try out.append(allocator, ch),
        }
    }
    try out.append(allocator, '"');
}

fn emitThinkingEffort(allocator: Allocator, out: *std.ArrayList(u8), eff_str: []const u8) !void {
    try out.appendSlice(allocator, "<|message_system|><|content_text|>Thinking effort level: ");
    try out.appendSlice(allocator, eff_str);
    try out.appendSlice(allocator, "<|end_message|>");
}

pub fn resolveEffortString(reasoning_effort: []const u8, enable_thinking: bool, buf: []u8) ![]const u8 {
    if (!enable_thinking) return "0";
    const key = std.mem.trim(u8, reasoning_effort, " \t\r\n");
    if (key.len == 0 or std.mem.eql(u8, key, "high")) return "0.9";
    if (std.mem.eql(u8, key, "none")) return "0";
    if (std.mem.eql(u8, key, "minimal")) return "0.1";
    if (std.mem.eql(u8, key, "low")) return "0.2";
    if (std.mem.eql(u8, key, "medium")) return "0.7";
    if (std.mem.eql(u8, key, "xhigh") or std.mem.eql(u8, key, "max")) return "0.99";

    const num = std.fmt.parseFloat(f64, key) catch return error.InvalidReasoningEffort;
    if (num < 0.0 or num > 0.99 or std.math.isNan(num)) return error.InvalidReasoningEffort;
    if (num == 0.0) return "0";
    return std.fmt.bufPrint(buf, "{d}", .{num});
}

// ============================================================================
// Unit Tests
// ============================================================================

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
const golden_ref_path = "engines/inkling/tests/golden_ref.json";

test "ByteLevel bijective round-trip for all 256 bytes" {
    var all_bytes: [256]u8 = undefined;
    for (0..256) |b| all_bytes[b] = @intCast(b);

    var encoded: [512]u8 = undefined;
    const enc_len = encodeByteLevel(&all_bytes, &encoded);

    var decoded: [256]u8 = undefined;
    const dec_len = try decodeByteLevel(encoded[0..enc_len], &decoded);
    try std.testing.expectEqual(@as(usize, 256), dec_len);
    try std.testing.expectEqualSlices(u8, &all_bytes, &decoded);
}

test "Inkling 2 chat_template.jinja formatting & prefill_assistant_text" {
    const allocator = std.testing.allocator;
    const msgs = [_]ChatMessage{
        .{ .role = "user", .content = "What is 17 * 23? Reply with just the number." },
    };

    const prefilled = try formatChatPromptEx(allocator, &msgs, "none", false, true);
    defer allocator.free(prefilled);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>What is 17 * 23? Reply with just the number.<|end_message|><|message_model|><|content_text|>",
        prefilled,
    );

    const open_gen = try formatChatPrompt(allocator, &msgs, "medium", true);
    defer allocator.free(open_gen);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|><|message_user|><|content_text|>What is 17 * 23? Reply with just the number.<|end_message|>",
        open_gen,
    );

    const multi = [_]ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Hi" },
        .{ .role = "assistant", .reasoning_content = "Greet back.", .content = "Hello!" },
        .{ .role = "user", .content = "Bye" },
    };
    const multi_prompt = try formatChatPrompt(allocator, &multi, "xhigh", true);
    defer allocator.free(multi_prompt);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Be concise.<|end_message|>" ++
            "<|message_system|><|content_text|>Thinking effort level: 0.99<|end_message|>" ++
            "<|message_user|><|content_text|>Hi<|end_message|>" ++
            "<|message_model|><|content_thinking|>Greet back.<|end_message|>" ++
            "<|message_model|><|content_text|>Hello!<|end_message|><|content_model_end_sampling|>" ++
            "<|message_user|><|content_text|>Bye<|end_message|>",
        multi_prompt,
    );
}

test "MANDATORY golden_ref.json exact 29 token IDs and decode 89431 == 391" {
    const allocator = std.testing.allocator;
    const model_z = getenv("KILN_INKLING_MODEL_DIR") orelse getenv("INKMAX_MODEL_DIR") orelse return;
    var tok_buf: [4096]u8 = undefined;
    const model_tok_path = try std.fmt.bufPrint(&tok_buf, "{s}/tokenizer.json", .{std.mem.span(model_z)});
    var tok = Tokenizer.initFromFile(allocator, model_tok_path) catch |err| switch (err) {
        error.FileNotFound => return,
        else => return err,
    };
    defer tok.deinit();

    try std.testing.expectEqual(@as(usize, 200058), tok.vocabSize());
    try std.testing.expect(tok.isSpecialToken(SpecialTokens.message_system));
    try std.testing.expect(tok.isSpecialToken(SpecialTokens.content_model_end_sampling));
    try std.testing.expect(!tok.isSpecialToken(89431));

    // Read golden_ref.json to verify both against disk and literal IDs
    const fd = posix.open(golden_ref_path, posix.O_RDONLY);
    try std.testing.expect(fd >= 0);
    defer _ = posix.close(fd);
    const fsize = posix.lseek(fd, 0, posix.SEEK_END);
    try std.testing.expect(fsize > 0);
    _ = posix.lseek(fd, 0, posix.SEEK_SET);
    const json_buf = try allocator.alloc(u8, @intCast(fsize));
    defer allocator.free(json_buf);
    const n_read = posix.read(fd, json_buf.ptr, json_buf.len);
    try std.testing.expectEqual(@as(isize, @intCast(json_buf.len)), n_read);

    const GoldenRef = struct {
        prompt_text: []const u8,
        prompt_ids: []const u32,
        greedy_ids: []const u32,
    };
    const parsed = try std.json.parseFromSlice(GoldenRef, allocator, json_buf, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();

    const expected_ids = [_]u32{
        200002, 200004, 34182,  279,    154554, 150628, 25,     220,    15,     200010,
        200000, 200004, 1775,   149884, 220,    68107,  196987, 220,    68169,  30,
        164896, 149899, 150239, 149876, 150107, 13,     200010, 200001, 200004,
    };
    try std.testing.expectEqualSlices(u32, &expected_ids, parsed.value.prompt_ids);

    const actual_ids = try tok.encode(allocator, parsed.value.prompt_text);
    defer allocator.free(actual_ids);
    try std.testing.expectEqual(@as(usize, 29), actual_ids.len);
    try std.testing.expectEqualSlices(u32, &expected_ids, actual_ids);

    // Mandatory decode(&.{89431}) == "391" + zero-alloc decodeTokenBytes
    const dec_391 = try tok.decode(allocator, &.{89431}, false);
    defer allocator.free(dec_391);
    try std.testing.expectEqualStrings("391", dec_391);

    var stream_buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("391", tok.decodeTokenBytes(89431, &stream_buf));
    try std.testing.expectEqualStrings("<|end_message|>", tok.decodeTokenBytes(SpecialTokens.end_message, &stream_buf));

    // Greedy output decode with skip_special true vs false
    const greedy_clean = try tok.decode(allocator, parsed.value.greedy_ids, true);
    defer allocator.free(greedy_clean);
    try std.testing.expectEqualStrings("391", greedy_clean);

    const greedy_raw = try tok.decode(allocator, parsed.value.greedy_ids, false);
    defer allocator.free(greedy_raw);
    try std.testing.expectEqualStrings("391<|end_message|><|content_model_end_sampling|>", greedy_raw);

    // Exact token-ID parity against HuggingFace `tokenizers` on adversarial UTF-8, code, contractions, special tags, and >128-byte heap BPE
    const eq300: [300]u8 = @splat('=');
    const ParityCase = struct {
        text: []const u8,
        expected: []const u32,
    };
    const parity_cases = [_]ParityCase{
        .{
            .text = "    def solve(x: int = 1234567) -> str:\r\n        return f\"It's {x}!\"\n\n  ",
            .expected = &.{ 149862, 151560, 152894, 7, 87, 25, 150167, 196977, 220, 70904, 81554, 22, 8, 197005, 150366, 25, 68247, 149860, 149862, 150583, 149983, 1, 1256, 6, 82, 196983, 87, 92, 0, 1, 68014, 149859 },
        },
        .{
            .text = "camelCase HTTPServer HTTPS USA's don'T I'VE we'LL they'RE he'D I'M",
            .expected = &.{ 39907, 4474, 198447, 52861, 198682, 198345, 6, 82, 150388, 6, 51, 149904, 6, 146051, 149961, 6, 145896, 150051, 6, 145868, 150026, 6, 35, 149904, 6, 44 },
        },
        .{
            .text = "🎉👨‍👩‍👧‍👦🚀 Hello 世界！こんにちは 1234567890 ½²³ café naïve résumé",
            .expected = &.{ 105041, 75157, 70363, 74269, 70363, 87292, 70363, 87862, 108185, 188766, 220, 110174, 6622, 116200, 2369, 144765, 220, 70904, 81554, 91927, 15, 220, 5153, 5142, 5143, 162389, 149946, 5169, 290, 150182, 118188 },
        },
        .{
            .text = "<|message_user|><|content_text|>a < b <|not_a_special_token|> c<|end_message|>",
            .expected = &.{ 200000, 200004, 64, 196982, 149963, 196982, 91, 799, 62, 64, 62, 31830, 62, 2906, 91, 29, 149972, 200010 },
        },
        .{
            .text = &eq300,
            .expected = &.{ 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68791, 68288 },
        },
    };
    for (parity_cases) |pc| {
        const ids = try tok.encode(allocator, pc.text);
        defer allocator.free(ids);
        try std.testing.expectEqualSlices(u32, pc.expected, ids);
        const rt = try tok.decode(allocator, ids, false);
        defer allocator.free(rt);
        try std.testing.expectEqualStrings(pc.text, rt);
    }
}
