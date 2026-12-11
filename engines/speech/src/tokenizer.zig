//! Zero-Python HuggingFace `tokenizer.json` Decoder for `engines/speech`:
//!   1. `Metaspace` (`▁` U+2581 word-prefix BPE/SentencePiece for `parakeet-tdt-0.6b-v3`)
//!   2. `ByteLevel` (GPT-2 `bytes_to_unicode` inverse byte table for `whisper-large-v3-turbo`)
//! Reconstructs exact UTF-8 words and coalesces subword timestamps into word-level `[start_s, end_s]`.
const std = @import("std");
const diarize = @import("diarize.zig");

pub const DecoderKind = enum {
    metaspace,
    byte_level,
};

pub const TimedToken = struct {
    id: u32,
    start_s: f64,
    end_s: f64,
};

pub const SpeechTokenizer = struct {
    allocator: std.mem.Allocator,
    kind: DecoderKind,
    id_to_piece: [][]u8,
    is_special: []bool,
    lang_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    byte_decoder: [512]i16 = @splat(-1), // Unicode codepoint (0..511) -> original byte (0..255)

    // Whisper special IDs (populated if present)
    eot_id: u32 = 50257,
    sot_id: u32 = 50258,
    en_id: u32 = 50259,
    transcribe_id: u32 = 50360,
    notimestamps_id: u32 = 50364,
    timestamp_begin_id: u32 = 50365,

    pub fn loadFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !SpeechTokenizer {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(32 << 20));
        defer allocator.free(bytes);
        return parseJson(allocator, bytes);
    }

    pub fn parseJson(allocator: std.mem.Allocator, json_bytes: []const u8) !SpeechTokenizer {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidTokenizerJson;
        const root = parsed.value.object;

        var kind: DecoderKind = .byte_level;
        if (root.get("decoder")) |dec_v| {
            if (dec_v == .object) {
                if (dec_v.object.get("type")) |tv| {
                    if (tv == .string and std.mem.eql(u8, tv.string, "Metaspace")) {
                        kind = .metaspace;
                    }
                }
            }
        }

        const model_v = root.get("model") orelse return error.InvalidTokenizerJson;
        if (model_v != .object) return error.InvalidTokenizerJson;
        const vocab_v = model_v.object.get("vocab") orelse return error.InvalidTokenizerJson;
        if (vocab_v != .object) return error.InvalidTokenizerJson;

        var max_id: usize = 0;
        var vit = vocab_v.object.iterator();
        while (vit.next()) |entry| {
            if (entry.value_ptr.* == .integer and entry.value_ptr.*.integer >= 0) {
                const idx: usize = @intCast(entry.value_ptr.*.integer);
                if (idx > max_id) max_id = idx;
            }
        }

        if (root.get("added_tokens")) |added_v| {
            if (added_v == .array) {
                for (added_v.array.items) |item| {
                    if (item == .object) {
                        if (item.object.get("id")) |id_v| {
                            if (id_v == .integer and id_v.integer >= 0) {
                                const idx: usize = @intCast(id_v.integer);
                                if (idx > max_id) max_id = idx;
                            }
                        }
                    }
                }
            }
        }

        const table_len = max_id + 1;
        const pieces = try allocator.alloc([]u8, table_len);
        @memset(pieces, &.{});
        const special = try allocator.alloc(bool, table_len);
        @memset(special, false);

        var res: SpeechTokenizer = .{
            .allocator = allocator,
            .kind = kind,
            .id_to_piece = pieces,
            .is_special = special,
        };
        errdefer res.deinit();

        initGpt2ByteDecoder(&res.byte_decoder);

        var vit2 = vocab_v.object.iterator();
        while (vit2.next()) |entry| {
            if (entry.value_ptr.* == .integer and entry.value_ptr.*.integer >= 0) {
                const idx: usize = @intCast(entry.value_ptr.*.integer);
                if (res.id_to_piece[idx].len == 0) {
                    res.id_to_piece[idx] = try allocator.dupe(u8, entry.key_ptr.*);
                }
            }
        }

        if (root.get("added_tokens")) |added_v| {
            if (added_v == .array) {
                for (added_v.array.items) |item| {
                    if (item != .object) continue;
                    const id_v = item.object.get("id") orelse continue;
                    const content_v = item.object.get("content") orelse continue;
                    if (id_v != .integer or id_v.integer < 0 or content_v != .string) continue;
                    const idx: usize = @intCast(id_v.integer);
                    const content = content_v.string;

                    if (res.id_to_piece[idx].len > 0) allocator.free(res.id_to_piece[idx]);
                    res.id_to_piece[idx] = try allocator.dupe(u8, content);

                    const sp_flag = if (item.object.get("special")) |sv| (sv == .bool and sv.bool) else false;
                    const looks_special = (content.len >= 3 and content[0] == '<' and content[content.len - 1] == '>');
                    res.is_special[idx] = sp_flag or looks_special;

                    if (std.mem.eql(u8, content, "<|endoftext|>")) res.eot_id = @intCast(idx) else if (std.mem.eql(u8, content, "<|startoftranscript|>")) res.sot_id = @intCast(idx) else if (std.mem.eql(u8, content, "<|en|>")) res.en_id = @intCast(idx) else if (std.mem.eql(u8, content, "<|transcribe|>")) res.transcribe_id = @intCast(idx) else if (std.mem.eql(u8, content, "<|notimestamps|>")) res.notimestamps_id = @intCast(idx) else if (std.mem.eql(u8, content, "<|0.00|>")) res.timestamp_begin_id = @intCast(idx);

                    // Index language tags `<|xx|>` (e.g. `<|en|>`, `<|fr|>`, `<|zh|>`, `<|yue|>`)
                    if (content.len >= 6 and content.len <= 8 and std.mem.startsWith(u8, content, "<|") and std.mem.endsWith(u8, content, "|>")) {
                        const inner = content[2 .. content.len - 2];
                        var all_lower = true;
                        for (inner) |ch| if (ch < 'a' or ch > 'z') {
                            all_lower = false;
                        };
                        if (all_lower) {
                            const key = try allocator.dupe(u8, inner);
                            errdefer allocator.free(key);
                            const gop = try res.lang_to_id.getOrPut(allocator, key);
                            if (gop.found_existing) allocator.free(key);
                            gop.value_ptr.* = @intCast(idx);
                        }
                    }
                }
            }
        }

        // Also mark `<...>` entries in base vocab (like Parakeet `<|pnc|>`, `<unk>`, `<pad>`) as special.
        for (res.id_to_piece, 0..) |p, idx| {
            if (p.len >= 3 and p[0] == '<' and p[p.len - 1] == '>') {
                res.is_special[idx] = true;
            }
        }

        return res;
    }

    pub fn deinit(self: *SpeechTokenizer) void {
        for (self.id_to_piece) |p| {
            if (p.len > 0) self.allocator.free(p);
        }
        self.allocator.free(self.id_to_piece);
        self.allocator.free(self.is_special);
        var kit = self.lang_to_id.keyIterator();
        while (kit.next()) |k| self.allocator.free(k.*);
        self.lang_to_id.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn languageTokenId(self: *const SpeechTokenizer, lang: ?[]const u8) u32 {
        if (lang) |l| {
            if (self.lang_to_id.get(l)) |id| return id;
        }
        return self.en_id;
    }

    /// Decodes a sequence of timed subword tokens into newly allocated UTF-8 words (`WordTiming`).
    /// Caller frees each `w.word` (allocated from `out_alloc`).
    pub fn decodeTimedWords(
        self: *const SpeechTokenizer,
        out_alloc: std.mem.Allocator,
        tokens: []const TimedToken,
        out_words: *std.ArrayList(diarize.WordTiming),
    ) !void {
        switch (self.kind) {
            .metaspace => try self.decodeMetaspaceWords(out_alloc, tokens, out_words),
            .byte_level => try self.decodeByteLevelWords(out_alloc, tokens, out_words),
        }
    }

    fn decodeMetaspaceWords(
        self: *const SpeechTokenizer,
        out_alloc: std.mem.Allocator,
        tokens: []const TimedToken,
        out_words: *std.ArrayList(diarize.WordTiming),
    ) !void {
        const metaspace = "\xe2\x96\x81"; // '▁' (U+2581)
        var cur_buf: std.ArrayList(u8) = .empty;
        defer cur_buf.deinit(out_alloc);
        var cur_start: f64 = 0.0;
        var cur_end: f64 = 0.0;

        for (tokens) |tk| {
            if (tk.id >= self.id_to_piece.len or self.is_special[tk.id]) continue;
            const raw = self.id_to_piece[tk.id];
            if (raw.len == 0) continue;

            // A token may contain one or more `▁` word boundaries (usually leading `▁`).
            var rest = raw;
            var first_seg = true;
            while (rest.len > 0) {
                const starts_new = std.mem.startsWith(u8, rest, metaspace);
                if (starts_new) {
                    rest = rest[metaspace.len..];
                    if (cur_buf.items.len > 0) {
                        try out_words.append(out_alloc, .{
                            .word = try out_alloc.dupe(u8, cur_buf.items),
                            .start_s = cur_start,
                            .end_s = cur_end,
                        });
                        cur_buf.clearRetainingCapacity();
                    }
                }
                const next_ms = std.mem.indexOf(u8, rest, metaspace) orelse rest.len;
                const chunk = rest[0..next_ms];
                rest = rest[next_ms..];

                if (chunk.len > 0) {
                    if (cur_buf.items.len == 0) {
                        cur_start = tk.start_s;
                        cur_end = tk.end_s;
                    } else if (first_seg) {
                        cur_end = @max(cur_end, tk.end_s);
                    }
                    try cur_buf.appendSlice(out_alloc, chunk);
                }
                first_seg = false;
            }
        }

        if (cur_buf.items.len > 0) {
            try out_words.append(out_alloc, .{
                .word = try out_alloc.dupe(u8, cur_buf.items),
                .start_s = cur_start,
                .end_s = cur_end,
            });
        }
    }

    fn decodeByteLevelWords(
        self: *const SpeechTokenizer,
        out_alloc: std.mem.Allocator,
        tokens: []const TimedToken,
        out_words: *std.ArrayList(diarize.WordTiming),
    ) !void {
        var cur_bytes: std.ArrayList(u8) = .empty;
        defer cur_bytes.deinit(out_alloc);
        var cur_start: f64 = 0.0;
        var cur_end: f64 = 0.0;

        var piece_bytes: std.ArrayList(u8) = .empty;
        defer piece_bytes.deinit(out_alloc);

        for (tokens) |tk| {
            if (tk.id >= self.id_to_piece.len or self.is_special[tk.id]) continue;
            const piece = self.id_to_piece[tk.id];
            if (piece.len == 0) continue;

            piece_bytes.clearRetainingCapacity();
            var view = std.unicode.Utf8View.initUnchecked(piece);
            var it = view.iterator();
            while (it.nextCodepoint()) |cp| {
                if (cp < 512 and self.byte_decoder[cp] >= 0) {
                    try piece_bytes.append(out_alloc, @intCast(self.byte_decoder[cp]));
                } else {
                    var ubuf: [4]u8 = undefined;
                    const n = std.unicode.utf8Encode(cp, &ubuf) catch continue;
                    try piece_bytes.appendSlice(out_alloc, ubuf[0..n]);
                }
            }

            for (piece_bytes.items) |b| {
                if (b == ' ' or b == '\n' or b == '\t' or b == '\r') {
                    if (cur_bytes.items.len > 0) {
                        try out_words.append(out_alloc, .{
                            .word = try out_alloc.dupe(u8, cur_bytes.items),
                            .start_s = cur_start,
                            .end_s = cur_end,
                        });
                        cur_bytes.clearRetainingCapacity();
                    }
                } else {
                    if (cur_bytes.items.len == 0) {
                        cur_start = tk.start_s;
                        cur_end = tk.end_s;
                    } else {
                        cur_end = @max(cur_end, tk.end_s);
                    }
                    try cur_bytes.append(out_alloc, b);
                }
            }
        }

        if (cur_bytes.items.len > 0) {
            try out_words.append(out_alloc, .{
                .word = try out_alloc.dupe(u8, cur_bytes.items),
                .start_s = cur_start,
                .end_s = cur_end,
            });
        }
    }
};

/// Populates GPT-2 / OpenAI Whisper `bytes_to_unicode()` inverse lookup (`codepoint -> raw byte`).
fn initGpt2ByteDecoder(table: *[512]i16) void {
    table.* = @splat(-1);
    var used: [256]bool = @splat(false);

    var b: usize = '!';
    while (b <= '~') : (b += 1) {
        table[b] = @intCast(b);
        used[b] = true;
    }
    b = 0xA1;
    while (b <= 0xAC) : (b += 1) {
        table[b] = @intCast(b);
        used[b] = true;
    }
    b = 0xAE;
    while (b <= 0xFF) : (b += 1) {
        table[b] = @intCast(b);
        used[b] = true;
    }

    var extra: usize = 0;
    for (0..256) |byte_val| {
        if (!used[byte_val]) {
            table[256 + extra] = @intCast(byte_val);
            extra += 1;
        }
    }
}
