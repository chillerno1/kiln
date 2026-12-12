//! Self-contained HuggingFace `tokenizer.json` Qwen2/Qwen3.5 ByteLevel BPE Tokenizer
//! for ACE-Music-V1-Flash (`lm/tokenizer.json` 280,845 vocab & `dit/tokenizer/tokenizer.json` 248,320 vocab).
//! Optimized with O(1) hash lookup for `tokenToId` and O(1) `<|DDDDD|>` music-token matching.
const std = @import("std");
const Allocator = std.mem.Allocator;

const cf = struct {
    const CFAllocatorRef = ?*const anyopaque;
    const CFStringRef = ?*const anyopaque;
    const CFMutableStringRef = ?*anyopaque;
    const CFIndex = isize;
    const CFStringEncoding = u32;
    const kCFStringEncodingUTF8: CFStringEncoding = 0x08000100;
    const kCFStringNormalizationFormC: CFIndex = 2;

    extern "c" fn CFStringCreateWithBytes(
        alloc: CFAllocatorRef,
        bytes: [*]const u8,
        numBytes: CFIndex,
        encoding: CFStringEncoding,
        isExternalRepresentation: u8,
    ) CFStringRef;
    extern "c" fn CFStringCreateMutableCopy(
        alloc: CFAllocatorRef,
        maxLength: CFIndex,
        theString: CFStringRef,
    ) CFMutableStringRef;
    extern "c" fn CFStringNormalize(theString: CFMutableStringRef, theForm: CFIndex) void;
    extern "c" fn CFStringGetLength(theString: CFStringRef) CFIndex;
    extern "c" fn CFStringGetMaximumSizeForEncoding(length: CFIndex, encoding: CFStringEncoding) CFIndex;
    extern "c" fn CFStringGetCString(
        theString: CFStringRef,
        buffer: [*]u8,
        bufferSize: CFIndex,
        encoding: CFStringEncoding,
    ) u8;
    extern "c" fn CFRelease(cf_obj: *const anyopaque) void;
};

fn normalizeNfcAlloc(allocator: Allocator, span: []const u8) !?[]u8 {
    var has_non_ascii = false;
    for (span) |b| {
        if (b >= 0x80) {
            has_non_ascii = true;
            break;
        }
    }
    if (!has_non_ascii) return null;

    const s = cf.CFStringCreateWithBytes(null, span.ptr, @intCast(span.len), cf.kCFStringEncodingUTF8, 0) orelse return null;
    defer cf.CFRelease(s);
    const ms = cf.CFStringCreateMutableCopy(null, 0, s) orelse return null;
    defer cf.CFRelease(ms);
    cf.CFStringNormalize(ms, cf.kCFStringNormalizationFormC);

    const u16_len = cf.CFStringGetLength(ms);
    const cap_i = cf.CFStringGetMaximumSizeForEncoding(u16_len, cf.kCFStringEncodingUTF8) + 1;
    if (cap_i <= 1) return null;
    const cap: usize = @intCast(cap_i);
    const buf = try allocator.alloc(u8, cap);
    errdefer allocator.free(buf);
    if (cf.CFStringGetCString(ms, buf.ptr, cap_i, cf.kCFStringEncodingUTF8) == 0) {
        allocator.free(buf);
        return null;
    }
    const nul = std.mem.indexOfScalar(u8, buf, 0) orelse cap;
    const out = try allocator.dupe(u8, buf[0..nul]);
    allocator.free(buf);
    return out;
}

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
    for (0..256) |b| {
        u2b[b2u[b]] = @intCast(b);
    }

    break :blk .{
        .byte_to_unicode = b2u,
        .unicode_to_byte = u2b,
    };
};

pub fn decodeByteLevel(encoded: []const u8, out: []u8) !usize {
    var r: usize = 0;
    var w: usize = 0;
    while (r < encoded.len) {
        const b0 = encoded[r];
        var cp: u21 = 0;
        if (b0 < 0x80) {
            cp = b0;
            r += 1;
        } else if ((b0 & 0xE0) == 0xC0 and r + 1 < encoded.len) {
            cp = (@as(u21, b0 & 0x1F) << 6) | @as(u21, encoded[r + 1] & 0x3F);
            r += 2;
        } else {
            return error.InvalidByteLevelToken;
        }
        if (cp >= 512) return error.InvalidByteLevelToken;
        const mapped = byte_level_tables.unicode_to_byte[cp];
        if (mapped == 0xFFFF) return error.InvalidByteLevelToken;
        if (w >= out.len) return error.TokenTooLong;
        out[w] = @intCast(mapped);
        w += 1;
    }
    return w;
}

const CharClass = enum(u3) {
    other = 0, // [^\s\p{L}\p{M}\p{N}]
    lu = 1,
    ll = 2,
    lo = 3,
    mark = 4, // \p{M}
    num = 5, // \p{N}
    ws = 6, // \s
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
    "CQoJChESCQoJGgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCgkKCgkKCQoJCgkKCQoJCgkKCgkKCQoJCgkKCQo5EgkSEQoJ" ++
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
    "CgkKCQoJCgkKCQoJCgkKCgkKCklCMBEwEkFCQUIwETASQAkICQgJCAkKQUJwEkFCQUJBQigKESgKCBoYChEoGiASESAiQSgqGAoR" ++
    "KB5Y7gEQLgj+AgiFAQsIFTArDVAzaJwDiAKJAQghCBIJGhEaCAkIGSgxCAkICQgJIAoJIgsiCBIRECkKICIIDZkDCg0otS3gA/UE" ++
    "sAG1J/AB4UaCA4EDCgkaEQoJCgkKCSIJChEKMxEaCQoJCgkKCQoJCgkKCQoJCgkKCgkKCQoJCgkKCQoJCgkKCQoJCgkKCQoJCQoJ" ++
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

inline fn isLetterOrMark(cls: CharClass) bool {
    return switch (cls) {
        .lu, .ll, .lo, .mark => true,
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

/// Exact Qwen3.5 pre-tokenization splitter (`lm/tokenizer_config.json` & `dit/tokenizer/tokenizer_config.json`):
///   (?i:'s|'t|'re|'ve|'m|'ll|'d)
/// | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
/// | \p{N}
/// |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
/// | \s*[\r\n]+
/// | \s+(?!\S)
/// | \s+
pub fn nextPretokenChunkEnd(bytes: []const u8, pos: usize) usize {
    const n = bytes.len;
    const d0 = decodeUtf8At(bytes, pos);

    const c_end = matchContraction(bytes, pos);
    if (c_end > pos) return c_end;

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    {
        if (d0.cp != '\r' and d0.cp != '\n' and (d0.cls == .other or d0.cls == .ws or d0.cls == .mark)) {
            if (!isLetterOrMark(d0.cls)) {
                const after0 = pos + d0.len;
                if (after0 < n) {
                    const d1 = decodeUtf8At(bytes, after0);
                    if (isLetterOrMark(d1.cls)) {
                        var i = after0 + d1.len;
                        while (i < n) {
                            const di = decodeUtf8At(bytes, i);
                            if (!isLetterOrMark(di.cls)) break;
                            i += di.len;
                        }
                        return i;
                    }
                }
            }
        }
        if (isLetterOrMark(d0.cls)) {
            var i = pos + d0.len;
            while (i < n) {
                const di = decodeUtf8At(bytes, i);
                if (!isLetterOrMark(di.cls)) break;
                i += di.len;
            }
            return i;
        }
    }

    // 3. \p{N}
    if (d0.cls == .num) {
        return pos + d0.len;
    }

    // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
    {
        var start = pos;
        if (d0.cp == ' ' and pos + 1 < n) {
            const d1 = decodeUtf8At(bytes, pos + 1);
            if (d1.cls == .other) {
                start = pos + 1;
            }
        }
        const ds = decodeUtf8At(bytes, start);
        if (ds.cls == .other) {
            var i = start + ds.len;
            while (i < n) {
                const di = decodeUtf8At(bytes, i);
                if (di.cls != .other) break;
                i += di.len;
            }
            while (i < n and (bytes[i] == '\r' or bytes[i] == '\n')) {
                i += 1;
            }
            return i;
        }
    }

    // 5..7. Whitespace rules
    if (d0.cls == .ws) {
        var i = pos;
        var last_nl_end: ?usize = null;
        while (i < n) {
            const di = decodeUtf8At(bytes, i);
            if (di.cls != .ws) break;
            i += di.len;
            if (di.cp == '\r' or di.cp == '\n') {
                last_nl_end = i;
            }
        }
        if (last_nl_end) |nl_end| return nl_end;
        if (i < n) {
            var prev = pos;
            var cur = pos;
            while (cur < i) {
                const dc = decodeUtf8At(bytes, cur);
                prev = cur;
                cur += dc.len;
            }
            if (prev > pos) return prev;
        }
        return i;
    }

    return pos + d0.len;
}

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

fn isMusicCodeToken(s: []const u8) ?u32 {
    if (s.len != 9 or s[0] != '<' or s[1] != '|' or s[7] != '|' or s[8] != '>') return null;
    var val: u32 = 0;
    for (s[2..7]) |ch| {
        if (ch < '0' or ch > '9') return null;
        val = val * 10 + (ch - '0');
    }
    return if (val < 32768) val else null;
}

pub const Tokenizer = struct {
    pub const TokenSpan = packed struct(u64) {
        offset: u32 = 0,
        len: u24 = 0,
        is_special: bool = false,
        from_added: bool = false,
        present: bool = false,
        _pad: u5 = 0,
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
    added_vocab: std.StringHashMapUnmanaged(u32),
    merges: std.AutoHashMapUnmanaged(u64, MergeVal),
    byte_tokens: [256]u32,
    added_tokens: []AddedToken, // excludes `<|00000|>`..`<|32767|>` which use O(1) music_code_base
    music_code_base: ?u32,
    added_first_byte: [256]bool,
    only_lt_added_prefix: bool,
    ignore_merges: bool,

    pub fn initFromFile(allocator: Allocator, path: []const u8) !Tokenizer {
        if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        const z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(z);
        const fd = std.c.open(z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        var stat: std.c.Stat = undefined;
        if (std.c.fstat(fd, &stat) != 0 or stat.size <= 2) return error.InvalidTokenizerFile;
        const len: usize = @intCast(stat.size);
        const raw = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (raw == std.c.MAP_FAILED) return error.MapFailed;
        defer _ = std.c.munmap(@alignCast(@ptrCast(raw)), len);
        const ptr: [*]const u8 = @ptrCast(raw);
        return initFromJson(allocator, ptr[0..len]);
    }

    pub fn initFromJson(allocator: Allocator, json_bytes: []const u8) !Tokenizer {
        var raw_pool: std.ArrayList(u8) = .empty;
        errdefer raw_pool.deinit(allocator);
        try raw_pool.ensureTotalCapacity(allocator, 2_400_000);

        var spans: std.ArrayList(TokenSpan) = .empty;
        errdefer spans.deinit(allocator);
        try spans.ensureTotalCapacity(allocator, 281_000);

        var added_list: std.ArrayList(AddedToken) = .empty;
        errdefer added_list.deinit(allocator);

        var raw_vocab: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer raw_vocab.deinit(allocator);

        var added_vocab: std.StringHashMapUnmanaged(u32) = .empty;
        errdefer added_vocab.deinit(allocator);

        var merges_map: std.AutoHashMapUnmanaged(u64, MergeVal) = .empty;
        errdefer merges_map.deinit(allocator);

        var ignore_merges: bool = false;
        var deferred_merges_pos: ?usize = null;
        var vocab_populated: bool = false;

        var cur = JsonCursor{ .src = json_bytes, .pos = 0 };
        var key_scratch: [512]u8 = undefined;
        var val_scratch: [2048]u8 = undefined;
        var raw_scratch: [2048]u8 = undefined;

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
                                    .from_added = true,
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
                                            .from_added = false,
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

        const owned_pool = try raw_pool.toOwnedSlice(allocator);
        errdefer allocator.free(owned_pool);

        const owned_spans = try spans.toOwnedSlice(allocator);
        errdefer allocator.free(owned_spans);

        try raw_vocab.ensureTotalCapacity(allocator, @intCast(owned_spans.len + (owned_spans.len / 3) + 64));
        var byte_tokens: [256]u32 = @splat(0);
        for (owned_spans, 0..) |sp, id| {
            if (sp.present and !sp.from_added) {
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
            try merges_map.ensureTotalCapacity(allocator, 340_000);
            var mcur = JsonCursor{ .src = json_bytes, .pos = mpos };
            try mcur.expectByte('[');
            var rank: u32 = 0;
            var scratch_a: [1024]u8 = undefined;
            var scratch_b: [1024]u8 = undefined;
            var ab_raw: [2048]u8 = undefined;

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
                        len_a = try decodeByteLevel(sa, ab_raw[0..1024]);
                        len_b = try decodeByteLevel(sb, ab_raw[len_a..]);
                    } else {
                        const pair_str = try mcur.readString(&scratch_a);
                        const sp_idx = std.mem.indexOfScalar(u8, pair_str, ' ') orelse return error.InvalidMergeEntry;
                        len_a = try decodeByteLevel(pair_str[0..sp_idx], ab_raw[0..1024]);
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

        try added_vocab.ensureTotalCapacity(allocator, @intCast(added_list.items.len + 64));
        for (added_list.items) |at| {
            const s = owned_pool[at.offset .. at.offset + at.len];
            added_vocab.putAssumeCapacity(s, at.id);
        }

        // Check whether `<|00000|>`..`<|32767|>` form a contiguous 32,768-token block so
        // `matchAddedTokenAt` can match them in O(1) without keeping 32,768 linear patterns.
        var music_base: ?u32 = null;
        if (added_vocab.get("<|00000|>")) |base0| {
            var contiguous = true;
            var code: u32 = 0;
            while (code < 32768) : (code += 1) {
                var buf: [9]u8 = undefined;
                const label = std.fmt.bufPrint(&buf, "<|{d:0>5}|>", .{code}) catch unreachable;
                if (added_vocab.get(label) != base0 + code) {
                    contiguous = false;
                    break;
                }
            }
            if (contiguous) music_base = base0;
        }

        var compact_added: std.ArrayList(AddedToken) = .empty;
        errdefer compact_added.deinit(allocator);
        for (added_list.items) |at| {
            const s = owned_pool[at.offset .. at.offset + at.len];
            if (music_base != null and isMusicCodeToken(s) != null) continue;
            try compact_added.append(allocator, at);
        }
        added_list.deinit(allocator);

        const owned_added = try compact_added.toOwnedSlice(allocator);
        errdefer allocator.free(owned_added);
        std.mem.sort(AddedToken, owned_added, {}, struct {
            fn lessThan(_: void, a: AddedToken, b: AddedToken) bool {
                return a.len > b.len;
            }
        }.lessThan);

        var first_byte: [256]bool = @splat(false);
        var only_lt = true;
        if (music_base != null) first_byte['<'] = true;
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
            .added_vocab = added_vocab,
            .merges = merges_map,
            .byte_tokens = byte_tokens,
            .added_tokens = owned_added,
            .music_code_base = music_base,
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
        self.added_vocab.deinit(self.allocator);
        self.merges.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn vocabSize(self: *const Tokenizer) usize {
        return self.token_spans.len;
    }

    pub fn tokenToId(self: *const Tokenizer, token_bytes: []const u8) ?u32 {
        return self.added_vocab.get(token_bytes) orelse self.raw_vocab.get(token_bytes);
    }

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

    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        try out.ensureTotalCapacity(allocator, (text.len / 3) + 8);
        try self.encodeInto(allocator, text, &out);
        return out.toOwnedSlice(allocator);
    }

    pub fn encodeAlloc(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        return self.encode(allocator, text);
    }

    pub fn decodeAlloc(self: *const Tokenizer, allocator: Allocator, ids: []const u32) ![]u8 {
        return self.decode(allocator, ids, false);
    }

    pub fn encodeInto(self: *const Tokenizer, allocator: Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        var span_start: usize = 0;
        var i: usize = 0;
        const has_any_added = self.added_tokens.len > 0 or self.music_code_base != null;
        while (i < text.len) {
            if (!has_any_added) {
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

            if (self.matchAddedTokenAt(text[i..])) |m| {
                if (i > span_start) {
                    try self.encodeNonSpecialSpan(allocator, text[span_start..i], out);
                }
                try out.append(allocator, m.id);
                i += m.len;
                span_start = i;
            } else {
                i += 1;
            }
        }
        if (span_start < text.len) {
            try self.encodeNonSpecialSpan(allocator, text[span_start..], out);
        }
    }

    const MatchedAdded = struct { id: u32, len: usize };

    fn matchAddedTokenAt(self: *const Tokenizer, rem: []const u8) ?MatchedAdded {
        var best: ?MatchedAdded = null;
        for (self.added_tokens) |at| {
            if (rem.len >= at.len) {
                const pat = self.raw_pool[at.offset .. at.offset + at.len];
                if (std.mem.eql(u8, rem[0..at.len], pat)) {
                    best = .{ .id = at.id, .len = at.len };
                    break;
                }
            }
        }
        if (self.music_code_base) |base| {
            if (rem.len >= 9) {
                if (isMusicCodeToken(rem[0..9])) |code| {
                    if (best == null or 9 > best.?.len) {
                        best = .{ .id = base + code, .len = 9 };
                    }
                }
            }
        }
        return best;
    }

    fn encodeNonSpecialSpan(self: *const Tokenizer, allocator: Allocator, raw_span: []const u8, out: *std.ArrayList(u32)) !void {
        const nfc_owned = try normalizeNfcAlloc(allocator, raw_span);
        defer if (nfc_owned) |b| allocator.free(b);
        const span = nfc_owned orelse raw_span;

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

        try self.encodeBpeChunkHeap(allocator, chunk, out);
    }

    const BpeNode = struct {
        id: u32,
        prev: u32,
        next: u32,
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
        const sentinel: u32 = std.math.maxInt(u32);
        const nodes = try allocator.alloc(BpeNode, chunk.len);
        defer allocator.free(nodes);

        for (chunk, 0..) |b, idx| {
            nodes[idx] = .{
                .id = self.byte_tokens[b],
                .prev = if (idx == 0) sentinel else @intCast(idx - 1),
                .next = if (idx + 1 == chunk.len) sentinel else @intCast(idx + 1),
                .alive = true,
            };
        }

        var heap: std.ArrayList(HeapItem) = .empty;
        defer heap.deinit(allocator);

        for (0..(chunk.len - 1)) |idx| {
            const id_a = nodes[idx].id;
            const id_b = nodes[idx + 1].id;
            const pair_key = (@as(u64, id_a) << 32) | @as(u64, id_b);
            if (self.merges.get(pair_key)) |mv| {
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
            if (r == sentinel or !nodes[r].alive or nodes[r].id != item.id_b) continue;

            nodes[l].id = item.new_id;
            nodes[r].alive = false;
            const next_r = nodes[r].next;
            nodes[l].next = next_r;
            if (next_r != sentinel) nodes[next_r].prev = l;

            const prev_l = nodes[l].prev;
            if (prev_l != sentinel) {
                const pk = (@as(u64, nodes[prev_l].id) << 32) | @as(u64, nodes[l].id);
                if (self.merges.get(pk)) |mv| {
                    try heapPush(allocator, &heap, .{
                        .rank = mv.rank,
                        .left = prev_l,
                        .id_a = nodes[prev_l].id,
                        .id_b = nodes[l].id,
                        .new_id = mv.new_id,
                    });
                }
            }
            if (next_r != sentinel) {
                const nk = (@as(u64, nodes[l].id) << 32) | @as(u64, nodes[next_r].id);
                if (self.merges.get(nk)) |mv| {
                    try heapPush(allocator, &heap, .{
                        .rank = mv.rank,
                        .left = l,
                        .id_a = nodes[l].id,
                        .id_b = nodes[next_r].id,
                        .new_id = mv.new_id,
                    });
                }
            }
        }

        var cur: u32 = 0;
        while (cur != sentinel) {
            if (nodes[cur].alive) try out.append(allocator, nodes[cur].id);
            cur = nodes[cur].next;
        }
    }
};
