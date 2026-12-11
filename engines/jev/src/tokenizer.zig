//! Native MiniCPM5 / GPT-2 ByteLevel BPE Tokenizer for Jevos (`jevos-v4`).
//! Loads vocabulary, merges, special control/user tokens, and BOS/answer IDs directly from GGUF v3
//! (`jevos-v4-*.gguf` or metadata-only `tokenizer.gguf`), implementing the exact two-stage non-recursive
//! `minicpm5` splitter (`\p{N}{1,3}` -> MiniCPM5/Llama-3 regex) and `O(L log L)` BPE priority-queue merge.
const std = @import("std");
const Allocator = std.mem.Allocator;
const gguf = @import("../../../core/weights/gguf.zig");

const CharClass = enum(u3) {
    other = 0,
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

inline fn isLetter(cls: CharClass) bool {
    return switch (cls) {
        .lu, .ll, .lo => true,
        else => false,
    };
}

fn makeByteEncoder() [256]u21 {
    var output: [256]u21 = undefined;
    var extra: u21 = 256;
    for (&output, 0..) |*cp, byte| {
        cp.* = switch (byte) {
            '!'...'~', 0xa1...0xac, 0xae...0xff => @intCast(byte),
            else => blk: {
                defer extra += 1;
                break :blk extra;
            },
        };
    }
    return output;
}

const byte_encoder = makeByteEncoder();

const CpEntry = struct {
    cp: u21,
    cls: CharClass,
    byte_start: u32,
    byte_end: u32,
};

inline fn decodeUtf8One(bytes: []const u8, pos: usize) struct { cp: u21, len: usize } {
    const b0 = bytes[pos];
    if (b0 < 0x80) return .{ .cp = b0, .len = 1 };
    if ((b0 & 0xE0) == 0xC0 and pos + 1 < bytes.len) {
        const b1 = bytes[pos + 1];
        if ((b1 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x1F) << 6) | @as(u21, b1 & 0x3F);
            if (cp >= 0x80) return .{ .cp = cp, .len = 2 };
        }
    } else if ((b0 & 0xF0) == 0xE0 and pos + 2 < bytes.len) {
        const b1 = bytes[pos + 1];
        const b2 = bytes[pos + 2];
        if ((b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x0F) << 12) | (@as(u21, b1 & 0x3F) << 6) | @as(u21, b2 & 0x3F);
            if (cp >= 0x800 and (cp < 0xD800 or cp > 0xDFFF)) return .{ .cp = cp, .len = 3 };
        }
    } else if ((b0 & 0xF8) == 0xF0 and pos + 3 < bytes.len) {
        const b1 = bytes[pos + 1];
        const b2 = bytes[pos + 2];
        const b3 = bytes[pos + 3];
        if ((b1 & 0xC0) == 0x80 and (b2 & 0xC0) == 0x80 and (b3 & 0xC0) == 0x80) {
            const cp = (@as(u21, b0 & 0x07) << 18) | (@as(u21, b1 & 0x3F) << 12) | (@as(u21, b2 & 0x3F) << 6) | @as(u21, b3 & 0x3F);
            if (cp >= 0x10000 and cp <= 0x10FFFF) return .{ .cp = cp, .len = 4 };
        }
    }
    return .{ .cp = 0xFFFD, .len = 1 };
}

pub const Merge = packed struct(u64) {
    rank: u32,
    token: u32,
};

pub const SpecialToken = struct {
    id: u32,
    offset: u32,
    len: u32,
};

pub const Tokenizer = struct {
    allocator: Allocator,
    string_pool: []u8,
    token_offsets: []u32,
    token_lens: []u16,
    merges: std.AutoHashMapUnmanaged(u64, Merge) = .empty,
    byte_ids: [256]u32,
    special_tokens: []SpecialToken,
    special_first_byte: [256]bool,
    bos_id: u32,
    eos_id: u32,
    answer_zero_id: u32,
    answer_one_id: u32,

    pub fn initFromGgufPath(allocator: Allocator, path: []const u8) !Tokenizer {
        var file = try gguf.GgufFile.open(allocator, path);
        defer file.deinit();
        return initFromGguf(allocator, &file);
    }

    pub fn initFromGguf(allocator: Allocator, file: *const gguf.GgufFile) !Tokenizer {
        const vocab = file.getValue("tokenizer.ggml.tokens", .array) orelse return error.MissingTokenizer;
        const merge_data = file.getValue("tokenizer.ggml.merges", .array) orelse return error.MissingTokenizer;
        const type_data = file.getValue("tokenizer.ggml.token_type", .array);
        if (vocab.kind != .string or merge_data.kind != .string) return error.InvalidTokenizer;

        const vocab_count = vocab.count;
        var pool_bytes: usize = 0;
        {
            var it = vocab.iterator();
            while (it.next()) |v| pool_bytes += v.string.len;
        }

        const string_pool = try allocator.alloc(u8, pool_bytes);
        errdefer allocator.free(string_pool);
        const token_offsets = try allocator.alloc(u32, vocab_count);
        errdefer allocator.free(token_offsets);
        const token_lens = try allocator.alloc(u16, vocab_count);
        errdefer allocator.free(token_lens);

        var ids: std.StringHashMapUnmanaged(u32) = .empty;
        defer ids.deinit(allocator);
        try ids.ensureTotalCapacity(allocator, @intCast(vocab_count));

        var cursor: usize = 0;
        var vit = vocab.iterator();
        for (0..vocab_count) |i| {
            const s = vit.next().?.string;
            if (s.len > std.math.maxInt(u16)) return error.TokenTooLong;
            @memcpy(string_pool[cursor..][0..s.len], s);
            const owned = string_pool[cursor..][0..s.len];
            token_offsets[i] = @intCast(cursor);
            token_lens[i] = @intCast(s.len);
            cursor += s.len;
            if (!ids.contains(owned)) {
                ids.putAssumeCapacity(owned, @intCast(i));
            }
        }

        var byte_ids: [256]u32 = undefined;
        for (byte_encoder, 0..) |cp, b| {
            var utf8_buf: [4]u8 = undefined;
            const len = try std.unicode.utf8Encode(cp, &utf8_buf);
            byte_ids[b] = ids.get(utf8_buf[0..len]) orelse return error.InvalidTokenizer;
        }

        const answer_zero_id = ids.get("0") orelse return error.MissingAnswerZeroToken;
        const answer_one_id = ids.get("1") orelse return error.MissingAnswerOneToken;
        const bos_id = file.getU32("tokenizer.ggml.bos_token_id") orelse 0;
        const eos_id = file.getU32("tokenizer.ggml.eos_token_id") orelse 1;
        if (bos_id >= vocab_count or eos_id >= vocab_count) return error.InvalidTokenizer;

        var merges: std.AutoHashMapUnmanaged(u64, Merge) = .empty;
        errdefer merges.deinit(allocator);
        try merges.ensureTotalCapacity(allocator, @intCast(merge_data.count));

        var joined: std.ArrayList(u8) = .empty;
        defer joined.deinit(allocator);

        var mit = merge_data.iterator();
        for (0..merge_data.count) |rank| {
            const pair = mit.next().?.string;
            const sp = std.mem.indexOfScalar(u8, pair, ' ') orelse return error.InvalidTokenizer;
            const a = pair[0..sp];
            const b = pair[sp + 1 ..];
            const left = ids.get(a) orelse return error.InvalidTokenizer;
            const right = ids.get(b) orelse return error.InvalidTokenizer;
            joined.clearRetainingCapacity();
            try joined.appendSlice(allocator, a);
            try joined.appendSlice(allocator, b);
            const merged = ids.get(joined.items) orelse return error.InvalidTokenizer;
            const key = (@as(u64, left) << 32) | @as(u64, right);
            if (!merges.contains(key)) {
                merges.putAssumeCapacity(key, .{ .rank = @intCast(rank), .token = merged });
            }
        }

        // Collect CONTROL (3) and USER_DEFINED (4) tokens for `parse_special = true`.
        var specials_list: std.ArrayList(SpecialToken) = .empty;
        errdefer specials_list.deinit(allocator);
        var special_first_byte: [256]bool = @splat(false);

        if (type_data) |td| {
            if (td.count != vocab_count) return error.InvalidTokenizer;
            var tit = td.iterator();
            for (0..vocab_count) |i| {
                const tv = tit.next().?;
                const tcode: i32 = switch (tv) {
                    .int32 => |x| x,
                    .uint32 => |x| @intCast(x),
                    else => return error.InvalidTokenizer,
                };
                if ((tcode == 3 or tcode == 4) and token_lens[i] > 0) {
                    const off = token_offsets[i];
                    const len = token_lens[i];
                    try specials_list.append(allocator, .{
                        .id = @intCast(i),
                        .offset = off,
                        .len = len,
                    });
                    special_first_byte[string_pool[off]] = true;
                }
            }
        }

        // Sort specials longest-first (tie-break by lower token ID) so leftmost scan matches llama.cpp.
        std.mem.sort(SpecialToken, specials_list.items, {}, struct {
            fn less(_: void, a: SpecialToken, b: SpecialToken) bool {
                if (a.len != b.len) return a.len > b.len;
                return a.id < b.id;
            }
        }.less);

        return .{
            .allocator = allocator,
            .string_pool = string_pool,
            .token_offsets = token_offsets,
            .token_lens = token_lens,
            .merges = merges,
            .byte_ids = byte_ids,
            .special_tokens = try specials_list.toOwnedSlice(allocator),
            .special_first_byte = special_first_byte,
            .bos_id = bos_id,
            .eos_id = eos_id,
            .answer_zero_id = answer_zero_id,
            .answer_one_id = answer_one_id,
        };
    }

    pub fn deinit(self: *Tokenizer) void {
        self.allocator.free(self.special_tokens);
        self.merges.deinit(self.allocator);
        self.allocator.free(self.token_lens);
        self.allocator.free(self.token_offsets);
        self.allocator.free(self.string_pool);
        self.* = undefined;
    }

    pub fn tokenBytes(self: *const Tokenizer, id: u32) []const u8 {
        const off = self.token_offsets[id];
        const len = self.token_lens[id];
        return self.string_pool[off..][0..len];
    }

    pub fn bosText(self: *const Tokenizer) []const u8 {
        return self.tokenBytes(self.bos_id);
    }

    pub fn vocabSize(self: *const Tokenizer) usize {
        return self.token_offsets.len;
    }

    /// Tokenizes `text` identically to `llama_tokenize(vocab, text, add_special=false, parse_special=true)`.
    pub fn encode(self: *const Tokenizer, allocator: Allocator, text: []const u8) ![]u32 {
        var out: std.ArrayList(u32) = .empty;
        errdefer out.deinit(allocator);
        if (text.len == 0) return out.toOwnedSlice(allocator);

        var cpts: std.ArrayList(CpEntry) = .empty;
        defer cpts.deinit(allocator);
        var bpe_scratch: BpeScratch = .{};
        defer bpe_scratch.deinit(allocator);

        var seg_start: usize = 0;
        var i: usize = 0;
        while (i < text.len) {
            if (self.special_first_byte[text[i]]) {
                if (self.matchSpecialAt(text[i..])) |sp| {
                    if (i > seg_start) {
                        try self.encodePlainFragment(allocator, text[seg_start..i], &cpts, &bpe_scratch, &out);
                    }
                    try out.append(allocator, sp.id);
                    i += sp.len;
                    seg_start = i;
                    continue;
                }
            }
            i += 1;
        }
        if (seg_start < text.len) {
            try self.encodePlainFragment(allocator, text[seg_start..], &cpts, &bpe_scratch, &out);
        }
        return out.toOwnedSlice(allocator);
    }

    fn matchSpecialAt(self: *const Tokenizer, tail: []const u8) ?SpecialToken {
        for (self.special_tokens) |sp| {
            if (sp.len <= tail.len) {
                const s = self.string_pool[sp.offset..][0..sp.len];
                if (std.mem.eql(u8, tail[0..sp.len], s)) return sp;
            }
        }
        return null;
    }

    fn encodePlainFragment(
        self: *const Tokenizer,
        allocator: Allocator,
        frag: []const u8,
        cpts: *std.ArrayList(CpEntry),
        bpe_scratch: *BpeScratch,
        out: *std.ArrayList(u32),
    ) !void {
        if (frag.len == 0) return;

        cpts.clearRetainingCapacity();
        try cpts.ensureTotalCapacity(allocator, frag.len);
        var bpos: usize = 0;
        while (bpos < frag.len) {
            const dec = decodeUtf8One(frag, bpos);
            cpts.appendAssumeCapacity(.{
                .cp = dec.cp,
                .cls = classifyCodepoint(dec.cp),
                .byte_start = @intCast(bpos),
                .byte_end = @intCast(bpos + dec.len),
            });
            bpos += dec.len;
        }

        const seq = cpts.items;
        // Stage 1: `\p{N}{1,3}` splits runs of numbers into chunks of <= 3, and non-numbers between them.
        var s_pos: usize = 0;
        while (s_pos < seq.len) {
            var s_end = s_pos;
            if (seq[s_pos].cls == .num) {
                while (s_end < seq.len and s_end - s_pos < 3 and seq[s_end].cls == .num) : (s_end += 1) {}
            } else {
                while (s_end < seq.len and seq[s_end].cls != .num) : (s_end += 1) {}
            }
            // Stage 2: MiniCPM5 second regex inside `[s_pos .. s_end)`.
            try self.splitAndEncodeMinicpm5(allocator, frag, seq, s_pos, s_end, bpe_scratch, out);
            s_pos = s_end;
        }
    }

    fn splitAndEncodeMinicpm5(
        self: *const Tokenizer,
        allocator: Allocator,
        frag: []const u8,
        seq: []const CpEntry,
        offset_ini: usize,
        offset_end: usize,
        bpe_scratch: *BpeScratch,
        out: *std.ArrayList(u32),
    ) !void {
        var pos = offset_ini;
        while (pos < offset_end) {
            const cur = seq[pos];
            const cpt = cur.cp;

            // 1. (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD]) — ASCII-only case fold
            if (cpt == '\'' and pos + 1 < offset_end) {
                const c1 = asciiLowerCp(seq[pos + 1].cp);
                if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') {
                    try self.encodeWordBytes(allocator, frag[seq[pos].byte_start..seq[pos + 1].byte_end], bpe_scratch, out);
                    pos += 2;
                    continue;
                }
                if (pos + 2 < offset_end) {
                    const c2 = asciiLowerCp(seq[pos + 2].cp);
                    if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) {
                        try self.encodeWordBytes(allocator, frag[seq[pos].byte_start..seq[pos + 2].byte_end], bpe_scratch, out);
                        pos += 3;
                        continue;
                    }
                }
            }

            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            if (!(cpt == '\r' or cpt == '\n' or cur.cls == .num)) {
                const cur_is_letter = isLetter(cur.cls);
                const next_is_letter = (pos + 1 < offset_end) and isLetter(seq[pos + 1].cls);
                if (cur_is_letter or next_is_letter) {
                    const start = pos;
                    pos += 1;
                    while (pos < offset_end and isLetter(seq[pos].cls)) : (pos += 1) {}
                    try self.encodeWordBytes(allocator, frag[seq[start].byte_start..seq[pos - 1].byte_end], bpe_scratch, out);
                    continue;
                }
            }

            // 3. \p{N}+
            if (cur.cls == .num) {
                const start = pos;
                while (pos < offset_end and seq[pos].cls == .num) : (pos += 1) {}
                try self.encodeWordBytes(allocator, frag[seq[start].byte_start..seq[pos - 1].byte_end], bpe_scratch, out);
                continue;
            }

            // 4. <space>?[^\s\p{L}\p{N}]+[\r\n]*
            const p2 = if (cpt == ' ') pos + 1 else pos;
            if (p2 < offset_end) {
                const cls2 = seq[p2].cls;
                if (cls2 != .ws and !isLetter(cls2) and cls2 != .num) {
                    const start = pos;
                    pos = p2 + 1;
                    while (pos < offset_end) {
                        const c = seq[pos].cls;
                        if (c == .ws or isLetter(c) or c == .num) break;
                        pos += 1;
                    }
                    while (pos < offset_end and (seq[pos].cp == '\r' or seq[pos].cp == '\n')) : (pos += 1) {}
                    try self.encodeWordBytes(allocator, frag[seq[start].byte_start..seq[pos - 1].byte_end], bpe_scratch, out);
                    continue;
                }
            }

            // 5, 6, 7. \s*[\r\n]+ | \s+(?!\S) | \s+
            var num_ws: usize = 0;
            var last_end_rn: usize = 0;
            while (pos + num_ws < offset_end and seq[pos + num_ws].cls == .ws) {
                const wc = seq[pos + num_ws].cp;
                if (wc == '\r' or wc == '\n') {
                    last_end_rn = pos + num_ws + 1;
                }
                num_ws += 1;
            }

            if (last_end_rn > 0) {
                const start = pos;
                pos = last_end_rn;
                try self.encodeWordBytes(allocator, frag[seq[start].byte_start..seq[pos - 1].byte_end], bpe_scratch, out);
                continue;
            }
            if (num_ws > 1 and pos + num_ws < offset_end) {
                const start = pos;
                pos += num_ws - 1;
                try self.encodeWordBytes(allocator, frag[seq[start].byte_start..seq[pos - 1].byte_end], bpe_scratch, out);
                continue;
            }
            if (num_ws > 0) {
                const start = pos;
                pos += num_ws;
                try self.encodeWordBytes(allocator, frag[seq[start].byte_start..seq[pos - 1].byte_end], bpe_scratch, out);
                continue;
            }

            try self.encodeWordBytes(allocator, frag[seq[pos].byte_start..seq[pos].byte_end], bpe_scratch, out);
            pos += 1;
        }
    }

    fn encodeWordBytes(
        self: *const Tokenizer,
        allocator: Allocator,
        word: []const u8,
        scratch: *BpeScratch,
        out: *std.ArrayList(u32),
    ) !void {
        if (word.len == 0) return;
        if (word.len == 1) {
            try out.append(allocator, self.byte_ids[word[0]]);
            return;
        }

        // Fast O(L^2) in-place loop for typical short words (<= 64 bytes), O(L log L) heap for long runs.
        if (word.len <= 64) {
            const base = out.items.len;
            try out.ensureUnusedCapacity(allocator, word.len);
            for (word) |b| out.appendAssumeCapacity(self.byte_ids[b]);

            while (out.items.len - base > 1) {
                const work = out.items[base..];
                var best_rank: u32 = std.math.maxInt(u32);
                var best_tok: u32 = 0;
                var best_idx: usize = 0;
                for (work[0 .. work.len - 1], work[1..], 0..) |l, r, idx| {
                    const key = (@as(u64, l) << 32) | @as(u64, r);
                    if (self.merges.get(key)) |m| {
                        if (m.rank < best_rank) {
                            best_rank = m.rank;
                            best_tok = m.token;
                            best_idx = idx;
                        }
                    }
                }
                if (best_rank == std.math.maxInt(u32)) break;
                work[best_idx] = best_tok;
                std.mem.copyForwards(u32, work[best_idx + 1 .. work.len - 1], work[best_idx + 2 ..]);
                out.items.len -= 1;
            }
            return;
        }

        try scratch.runHeapMerge(allocator, self, word, out);
    }
};

inline fn asciiLowerCp(cp: u21) u21 {
    return if (cp >= 'A' and cp <= 'Z') cp + ('a' - 'A') else cp;
}

const BpeScratch = struct {
    const Node = struct {
        tok: u32,
        prev: i32,
        next: i32,
        ver: u32,
    };

    const Bigram = struct {
        rank: u32,
        left: u32,
        right: u32,
        left_ver: u32,
        right_ver: u32,
        merged_tok: u32,

        inline fn less(a: Bigram, b: Bigram) bool {
            if (a.rank != b.rank) return a.rank < b.rank;
            return a.left < b.left;
        }
    };

    nodes: std.ArrayList(Node) = .empty,
    heap: std.ArrayList(Bigram) = .empty,

    fn deinit(self: *BpeScratch, allocator: Allocator) void {
        self.nodes.deinit(allocator);
        self.heap.deinit(allocator);
    }

    fn heapPush(self: *BpeScratch, allocator: Allocator, item: Bigram) !void {
        try self.heap.append(allocator, item);
        var idx = self.heap.items.len - 1;
        while (idx > 0) {
            const parent = (idx - 1) >> 1;
            if (!Bigram.less(self.heap.items[idx], self.heap.items[parent])) break;
            const tmp = self.heap.items[parent];
            self.heap.items[parent] = self.heap.items[idx];
            self.heap.items[idx] = tmp;
            idx = parent;
        }
    }

    fn heapPop(self: *BpeScratch) ?Bigram {
        if (self.heap.items.len == 0) return null;
        const top = self.heap.items[0];
        const last = self.heap.pop().?;
        if (self.heap.items.len > 0) {
            self.heap.items[0] = last;
            var idx: usize = 0;
            const len = self.heap.items.len;
            while (true) {
                const l = (idx << 1) + 1;
                const r = l + 1;
                var best = idx;
                if (l < len and Bigram.less(self.heap.items[l], self.heap.items[best])) best = l;
                if (r < len and Bigram.less(self.heap.items[r], self.heap.items[best])) best = r;
                if (best == idx) break;
                const tmp = self.heap.items[idx];
                self.heap.items[idx] = self.heap.items[best];
                self.heap.items[best] = tmp;
                idx = best;
            }
        }
        return top;
    }

    fn runHeapMerge(
        self: *BpeScratch,
        allocator: Allocator,
        tok: *const Tokenizer,
        word: []const u8,
        out: *std.ArrayList(u32),
    ) !void {
        self.heap.clearRetainingCapacity();

        self.nodes.clearRetainingCapacity();
        try self.nodes.ensureTotalCapacity(allocator, word.len);
        for (word, 0..) |b, i| {
            self.nodes.appendAssumeCapacity(.{
                .tok = tok.byte_ids[b],
                .prev = if (i == 0) -1 else @intCast(i - 1),
                .next = if (i + 1 == word.len) -1 else @intCast(i + 1),
                .ver = 0,
            });
        }

        const items = self.nodes.items;
        for (0..word.len - 1) |i| {
            const key = (@as(u64, items[i].tok) << 32) | @as(u64, items[i + 1].tok);
            if (tok.merges.get(key)) |m| {
                try self.heapPush(allocator, .{
                    .rank = m.rank,
                    .left = @intCast(i),
                    .right = @intCast(i + 1),
                    .left_ver = 0,
                    .right_ver = 0,
                    .merged_tok = m.token,
                });
            }
        }

        while (self.heapPop()) |bg| {
            const l = bg.left;
            const r = bg.right;
            if (items[l].ver != bg.left_ver or items[r].ver != bg.right_ver) continue;
            if (items[l].next != @as(i32, @intCast(r))) continue;

            items[l].tok = bg.merged_tok;
            items[l].ver +%= 1;
            const nxt = items[r].next;
            items[l].next = nxt;
            items[r].ver = std.math.maxInt(u32);
            if (nxt >= 0) {
                items[@intCast(nxt)].prev = @intCast(l);
            }

            if (items[l].prev >= 0) {
                const p: usize = @intCast(items[l].prev);
                const key = (@as(u64, items[p].tok) << 32) | @as(u64, items[l].tok);
                if (tok.merges.get(key)) |m| {
                    try self.heapPush(allocator, .{
                        .rank = m.rank,
                        .left = @intCast(p),
                        .right = l,
                        .left_ver = items[p].ver,
                        .right_ver = items[l].ver,
                        .merged_tok = m.token,
                    });
                }
            }
            if (nxt >= 0) {
                const n: usize = @intCast(nxt);
                const key = (@as(u64, items[l].tok) << 32) | @as(u64, items[n].tok);
                if (tok.merges.get(key)) |m| {
                    try self.heapPush(allocator, .{
                        .rank = m.rank,
                        .left = l,
                        .right = @intCast(n),
                        .left_ver = items[l].ver,
                        .right_ver = items[n].ver,
                        .merged_tok = m.token,
                    });
                }
            }
        }

        var cur: i32 = 0;
        while (cur >= 0) {
            const node = items[@intCast(cur)];
            try out.append(allocator, node.tok);
            cur = node.next;
        }
    }
};
