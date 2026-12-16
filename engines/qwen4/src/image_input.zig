//! OpenAI multimodal `image_url` inputs for Qwen4 vision.
//!
//! Runs on the HTTP handler thread so the GPU engine loop only receives prepared patches:
//!   `data:image/<png|jpeg|webp>;base64,...` -> base64 -> ImageIO RGB8 decode (EXIF-oriented) ->
//!   `smart_resize` + Pillow bicubic -> `[N, 1536]` bf16 patch rows + bilinear position tables.
//!
//! It also lays out the token stream for one request:
//!   - the prefix-cache key prompt, where every `<|image_pad|>` is replaced by a token derived from
//!     the image content hash (above the vocabulary, so it never matches text or other images);
//!   - the 3-D interleaved M-RoPE spans (one per image, sorted by KV position);
//!   - the per-image pad runs used to scatter vision embeddings during prefill.

const std = @import("std");
const vp = @import("vision_preproc.zig");
const metal = @import("metal.zig");

pub const vision_start_id: u32 = 248_053;
pub const vision_end_id: u32 = 248_054;
pub const image_pad_id: u32 = 248_056;
pub const video_pad_id: u32 = 248_057;

/// Max images per request (one M-RoPE span each).
pub const max_images: usize = metal.Q4_MROPE_MAX_SPANS;
/// Decoder guard before resizing (64 MP).
pub const max_decode_pixels: u64 = 1 << 26;
/// Key tokens live above the 248k vocabulary so they never equal a real token id.
pub const key_token_base: u32 = 0x8000_0000;

pub const Error = error{
    UnsupportedImageUrl,
    InvalidDataUrl,
    UnsupportedImageType,
    InvalidBase64,
    ImageDecodeFailed,
    TooManyImages,
    ImagePlacementMismatch,
};

pub const Options = struct {
    min_pixels: u64 = vp.default_min_pixels,
    max_pixels: u64 = vp.maxPixelsForTokens(vp.default_max_tokens),

    pub fn forMaxTokens(max_tokens: u32) Options {
        const min_tokens: u32 = @intCast(vp.default_min_pixels / vp.pixels_per_token);
        return .{ .max_pixels = vp.maxPixelsForTokens(@max(max_tokens, min_tokens)) };
    }
};

/// One preprocessed image. `prepared` is released by the engine thread once encoded.
pub const Image = struct {
    grid: vp.Grid,
    digest: [32]u8,
    width: u32,
    height: u32,
    prepare_ms: f64,
    prepared: ?vp.Prepared,

    pub fn nTokens(self: *const Image) u32 {
        return self.grid.nTokens();
    }

    pub fn release(self: *Image, allocator: std.mem.Allocator) void {
        if (self.prepared) |*p| {
            p.deinit(allocator);
            self.prepared = null;
        }
    }
};

// ----------------------------------------------------------------------------
// ImageIO bridge (`image_bridge.m`)
// ----------------------------------------------------------------------------

pub const KilnDecodedImage = extern struct {
    rgb: ?[*]u8 = null,
    width: u32 = 0,
    height: u32 = 0,
    source_format: u32 = 0,
    orientation: u32 = 0,
};

extern "c" fn kiln_image_decode_rgb8(
    bytes: [*]const u8,
    byte_len: usize,
    max_pixels: u64,
    out: *KilnDecodedImage,
    err_buf: [*]u8,
    err_buf_cap: usize,
) bool;
extern "c" fn kiln_image_free(img: *KilnDecodedImage) void;
extern "c" fn kiln_image_encode_png_rgb8(
    rgb: [*]const u8,
    width: u32,
    height: u32,
    out_bytes: *?[*]u8,
    out_len: *usize,
    err_buf: [*]u8,
    err_buf_cap: usize,
) bool;

/// Decoded RGB8 pixels owned by the ImageIO bridge.
pub const Decoded = struct {
    raw: KilnDecodedImage,

    pub fn rgb(self: *const Decoded) []const u8 {
        const n = @as(usize, self.raw.width) * self.raw.height * 3;
        return self.raw.rgb.?[0..n];
    }

    pub fn deinit(self: *Decoded) void {
        kiln_image_free(&self.raw);
    }
};

pub fn decodeRgb8(bytes: []const u8) Error!Decoded {
    if (bytes.len == 0) return error.ImageDecodeFailed;
    var out: KilnDecodedImage = .{};
    var err_buf: [256]u8 = undefined;
    if (!kiln_image_decode_rgb8(bytes.ptr, bytes.len, max_decode_pixels, &out, &err_buf, err_buf.len)) {
        return error.ImageDecodeFailed;
    }
    if (out.rgb == null or out.width == 0 or out.height == 0) {
        kiln_image_free(&out);
        return error.ImageDecodeFailed;
    }
    return .{ .raw = out };
}

/// PNG-encodes RGB8 pixels (test fixtures without binary files in git). Caller frees with `std.c.free`.
pub fn encodePngRgb8(rgb_pixels: []const u8, width: u32, height: u32) Error![]u8 {
    std.debug.assert(rgb_pixels.len == @as(usize, width) * height * 3);
    var out_ptr: ?[*]u8 = null;
    var out_len: usize = 0;
    var err_buf: [256]u8 = undefined;
    if (!kiln_image_encode_png_rgb8(rgb_pixels.ptr, width, height, &out_ptr, &out_len, &err_buf, err_buf.len)) {
        return error.ImageDecodeFailed;
    }
    return out_ptr.?[0..out_len];
}

// ----------------------------------------------------------------------------
// Data URLs
// ----------------------------------------------------------------------------

pub const DataUrl = struct {
    mime: []const u8,
    payload: []const u8,
};

fn isSupportedMime(mime: []const u8) bool {
    const ok = [_][]const u8{ "image/png", "image/jpeg", "image/jpg", "image/pjpeg", "image/webp" };
    for (ok) |m| if (std.ascii.eqlIgnoreCase(mime, m)) return true;
    return false;
}

/// Accepts only inline `data:image/<png|jpeg|webp>;base64,<payload>` URLs (no network fetches).
pub fn parseDataUrl(url_raw: []const u8) Error!DataUrl {
    const url = std.mem.trim(u8, url_raw, " \t\r\n");
    if (url.len < 5 or !std.ascii.eqlIgnoreCase(url[0..5], "data:")) return error.UnsupportedImageUrl;
    const comma = std.mem.indexOfScalar(u8, url, ',') orelse return error.InvalidDataUrl;
    var it = std.mem.splitScalar(u8, url[5..comma], ';');
    const mime = std.mem.trim(u8, it.next() orelse "", " \t");
    var is_base64 = false;
    while (it.next()) |param| {
        if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, param, " \t"), "base64")) is_base64 = true;
    }
    if (!is_base64) return error.InvalidDataUrl;
    if (!isSupportedMime(mime)) return error.UnsupportedImageType;
    return .{ .mime = mime, .payload = url[comma + 1 ..] };
}

/// Decodes standard or URL-safe base64, tolerating whitespace and missing `=` padding.
pub fn decodeBase64Alloc(allocator: std.mem.Allocator, payload: []const u8) ![]u8 {
    const clean = try allocator.alloc(u8, payload.len);
    defer allocator.free(clean);
    var n: usize = 0;
    for (payload) |ch| {
        switch (ch) {
            ' ', '\t', '\r', '\n' => {},
            '-' => {
                clean[n] = '+';
                n += 1;
            },
            '_' => {
                clean[n] = '/';
                n += 1;
            },
            else => {
                clean[n] = ch;
                n += 1;
            },
        }
    }
    while (n > 0 and clean[n - 1] == '=') n -= 1;
    const src = clean[0..n];
    if (src.len == 0) return error.InvalidBase64;
    const dec = std.base64.standard_no_pad.Decoder;
    const out_len = dec.calcSizeForSlice(src) catch return error.InvalidBase64;
    const out = try allocator.alloc(u8, out_len);
    errdefer allocator.free(out);
    dec.decode(out, src) catch return error.InvalidBase64;
    return out;
}

// ----------------------------------------------------------------------------
// Preparation + content keys
// ----------------------------------------------------------------------------

/// Content digest over the encoded file bytes and the resized grid (the grid pins the resize
/// budget, so the same file under a different `--qwen4-max-image-tokens` keys differently).
pub fn contentDigest(file_bytes: []const u8, grid: vp.Grid) [32]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    h.update("qwen4-image-v1");
    h.update(file_bytes);
    var dims: [8]u8 = undefined;
    std.mem.writeInt(u32, dims[0..4], grid.grid_h, .little);
    std.mem.writeInt(u32, dims[4..8], grid.grid_w, .little);
    h.update(&dims);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

/// Decodes and preprocesses one encoded image file (PNG / JPEG / WebP bytes).
pub fn prepareFromBytes(allocator: std.mem.Allocator, file_bytes: []const u8, opts: Options) !Image {
    const t0 = monotonicNs();
    var dec = try decodeRgb8(file_bytes);
    defer dec.deinit();
    const prepared = try vp.prepareRgb8(allocator, dec.rgb(), dec.raw.width, dec.raw.height, opts.min_pixels, opts.max_pixels);
    return .{
        .grid = prepared.grid,
        .digest = contentDigest(file_bytes, prepared.grid),
        .width = dec.raw.width,
        .height = dec.raw.height,
        .prepare_ms = @as(f64, @floatFromInt(monotonicNs() - t0)) / 1e6,
        .prepared = prepared,
    };
}

/// Parses, decodes and preprocesses an OpenAI `image_url.url` data URL.
pub fn prepareFromDataUrl(allocator: std.mem.Allocator, url: []const u8, opts: Options) !Image {
    const du = try parseDataUrl(url);
    const bytes = try decodeBase64Alloc(allocator, du.payload);
    defer allocator.free(bytes);
    return prepareFromBytes(allocator, bytes, opts);
}

/// Prefix-cache key token for pad `j` of an image (31 bits mixed from the 256-bit digest).
pub fn keyToken(digest: *const [32]u8, j: u32) u32 {
    const word = std.mem.readInt(u64, digest[(j % 4) * 8 ..][0..8], .little);
    var z = word +% (@as(u64, j) +% 1) *% 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    z ^= z >> 31;
    return key_token_base | @as(u32, @truncate(z & 0x7FFF_FFFF));
}

// ----------------------------------------------------------------------------
// Token-stream layout
// ----------------------------------------------------------------------------

/// Where the chat encoder emitted an image's `<|image_pad|>` run.
pub const Placement = struct {
    token_start: u32,
    image_index: u32,
};

pub const Run = struct {
    kv_start: u32,
    n_tokens: u32,
    image_index: u32,
};

pub const Layout = struct {
    /// Prompt ids with image pads replaced by content-hash key tokens (prefix-cache key).
    keyed: []u32,
    /// One M-RoPE span per image, sorted by `kv_start`.
    spans: []metal.Q4MropeSpan,
    /// Pad runs sorted by `kv_start`.
    runs: []Run,

    pub fn deinit(self: *Layout, allocator: std.mem.Allocator) void {
        allocator.free(self.keyed);
        allocator.free(self.spans);
        allocator.free(self.runs);
        self.* = undefined;
    }
};

/// Validates the encoder placements against the real prompt and builds the key prompt + spans.
/// Every image must own exactly one run of `nTokens()` pads, and no other image pads may exist.
pub fn buildLayout(
    allocator: std.mem.Allocator,
    real: []const u32,
    placements: []const Placement,
    images: []const Image,
) !Layout {
    if (images.len > max_images or placements.len > max_images) return error.TooManyImages;
    if (placements.len != images.len) return error.ImagePlacementMismatch;

    const runs = try allocator.alloc(Run, placements.len);
    errdefer allocator.free(runs);
    var used: [max_images]bool = @splat(false);
    var prev_end: u32 = 0;
    for (placements, 0..) |pl, i| {
        if (pl.image_index >= images.len or used[pl.image_index]) return error.ImagePlacementMismatch;
        used[pl.image_index] = true;
        const n = images[pl.image_index].nTokens();
        if (n == 0 or pl.token_start < prev_end) return error.ImagePlacementMismatch;
        const end = @as(usize, pl.token_start) + n;
        if (end > real.len) return error.ImagePlacementMismatch;
        for (real[pl.token_start..end]) |t| if (t != image_pad_id) return error.ImagePlacementMismatch;
        runs[i] = .{ .kv_start = pl.token_start, .n_tokens = n, .image_index = pl.image_index };
        prev_end = @intCast(end);
    }

    const keyed = try allocator.dupe(u32, real);
    errdefer allocator.free(keyed);
    var pads_in_runs: usize = 0;
    for (runs) |r| {
        const dg = &images[r.image_index].digest;
        for (0..r.n_tokens) |j| keyed[r.kv_start + j] = keyToken(dg, @intCast(j));
        pads_in_runs += r.n_tokens;
    }
    var pads_total: usize = 0;
    for (real) |t| {
        if (t == image_pad_id or t == video_pad_id) pads_total += 1;
    }
    if (pads_total != pads_in_runs) return error.ImagePlacementMismatch;

    var img_runs: [max_images]vp.ImageRun = undefined;
    for (runs, 0..) |r, i| {
        const g = images[r.image_index].grid;
        img_runs[i] = .{ .kv_start = r.kv_start, .merged_h = g.mergedH(), .merged_w = g.mergedW() };
    }
    var vspans: [max_images]vp.MropeSpan = undefined;
    vp.buildMropeSpans(img_runs[0..runs.len], vspans[0..runs.len]);
    const spans = try allocator.alloc(metal.Q4MropeSpan, runs.len);
    for (vspans[0..runs.len], 0..) |s, i| {
        spans[i] = .{ .kv_start = s.kv_start, .grid = s.grid, .rope_start = s.rope_start, .delta_after = s.delta_after };
    }
    return .{ .keyed = keyed, .spans = spans, .runs = runs };
}

/// Vision embedding rows for a prefill of `real[start..]`: images whose pad run intersects
/// `[start, len)` are encoded back-to-back from embedding row 0, in run order.
pub const PrefillPlan = struct {
    /// `rows[i]` = embedding row for prompt token `start + i` (`-1` for text).
    rows: []i32,
    /// Indices into `Layout.runs` that must be encoded, in embedding-row order.
    needed_runs: []u32,
    total_rows: u32,

    pub fn deinit(self: *PrefillPlan, allocator: std.mem.Allocator) void {
        allocator.free(self.rows);
        allocator.free(self.needed_runs);
        self.* = undefined;
    }
};

pub fn planPrefill(allocator: std.mem.Allocator, runs: []const Run, prompt_len: usize, start: usize) !PrefillPlan {
    std.debug.assert(start <= prompt_len);
    const rows = try allocator.alloc(i32, prompt_len - start);
    errdefer allocator.free(rows);
    @memset(rows, -1);
    var needed: std.ArrayList(u32) = .empty;
    errdefer needed.deinit(allocator);
    var next_row: u32 = 0;
    for (runs, 0..) |r, ri| {
        const run_end = @as(usize, r.kv_start) + r.n_tokens;
        if (run_end <= start) continue;
        try needed.append(allocator, @intCast(ri));
        const first = @max(@as(usize, r.kv_start), start);
        for (first..run_end) |k| {
            rows[k - start] = @intCast(next_row + (k - r.kv_start));
        }
        next_row += r.n_tokens;
    }
    return .{ .rows = rows, .needed_runs = try needed.toOwnedSlice(allocator), .total_rows = next_row };
}

// ----------------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------------

const testing = std.testing;

test "image_input: data URL parsing accepts png/jpeg/webp base64 only" {
    const ok = try parseDataUrl("data:image/png;base64,iVBORw0KGgo=");
    try testing.expectEqualStrings("image/png", ok.mime);
    try testing.expectEqualStrings("iVBORw0KGgo=", ok.payload);
    _ = try parseDataUrl("  DATA:image/JPEG;charset=binary;base64,AAAA");
    _ = try parseDataUrl("data:image/webp;base64,UklGRg==");
    try testing.expectError(error.UnsupportedImageUrl, parseDataUrl("https://example.com/a.png"));
    try testing.expectError(error.UnsupportedImageUrl, parseDataUrl("file:///tmp/a.png"));
    try testing.expectError(error.InvalidDataUrl, parseDataUrl("data:image/png,rawbytes"));
    try testing.expectError(error.InvalidDataUrl, parseDataUrl("data:image/png;base64"));
    try testing.expectError(error.UnsupportedImageType, parseDataUrl("data:image/gif;base64,R0lGOD=="));
    try testing.expectError(error.UnsupportedImageType, parseDataUrl("data:text/plain;base64,aGk="));
}

test "image_input: base64 decode tolerates whitespace, url-safe alphabet and missing padding" {
    const a = testing.allocator;
    const d1 = try decodeBase64Alloc(a, "aGVs\nbG8=");
    defer a.free(d1);
    try testing.expectEqualStrings("hello", d1);
    const d2 = try decodeBase64Alloc(a, "aGVsbG8");
    defer a.free(d2);
    try testing.expectEqualStrings("hello", d2);
    const d3 = try decodeBase64Alloc(a, "-_8");
    defer a.free(d3);
    try testing.expectEqualSlices(u8, &.{ 0xFB, 0xFF }, d3);
    try testing.expectError(error.InvalidBase64, decodeBase64Alloc(a, "a$b="));
    try testing.expectError(error.InvalidBase64, decodeBase64Alloc(a, "===="));
}

test "image_input: key tokens sit above the vocabulary and separate images" {
    const g = vp.Grid{ .grid_h = 16, .grid_w = 16 };
    const d1 = contentDigest("image-one", g);
    const d2 = contentDigest("image-two", g);
    const d1_big = contentDigest("image-one", .{ .grid_h = 32, .grid_w = 32 });
    try testing.expect(!std.mem.eql(u8, &d1, &d2));
    try testing.expect(!std.mem.eql(u8, &d1, &d1_big));
    var same: usize = 0;
    for (0..64) |j| {
        const k1 = keyToken(&d1, @intCast(j));
        const k2 = keyToken(&d2, @intCast(j));
        try testing.expect(k1 >= key_token_base and k2 >= key_token_base);
        try testing.expect(k1 > 248_320);
        if (k1 == k2) same += 1;
    }
    try testing.expect(same == 0);
    try testing.expectEqual(keyToken(&d1, 5), keyToken(&d1, 5));
}

fn fakeImage(digest_seed: []const u8, gh: u32, gw: u32) Image {
    const g = vp.Grid{ .grid_h = gh, .grid_w = gw };
    return .{ .grid = g, .digest = contentDigest(digest_seed, g), .width = gw * 16, .height = gh * 16, .prepare_ms = 0, .prepared = null };
}

test "image_input: layout validates pad runs, keys pads and builds M-RoPE spans" {
    const a = testing.allocator;
    // [text x3][vs][pad x4 (2x2 merged)][ve][text x2][vs][pad x6 (2x3 merged)][ve][text]
    const imgs = [_]Image{ fakeImage("A", 4, 4), fakeImage("B", 4, 6) };
    var real: std.ArrayList(u32) = .empty;
    defer real.deinit(a);
    try real.appendSlice(a, &.{ 1, 2, 3, vision_start_id });
    for (0..4) |_| try real.append(a, image_pad_id);
    try real.appendSlice(a, &.{ vision_end_id, 7, 8, vision_start_id });
    for (0..6) |_| try real.append(a, image_pad_id);
    try real.appendSlice(a, &.{ vision_end_id, 9 });
    const placements = [_]Placement{ .{ .token_start = 4, .image_index = 0 }, .{ .token_start = 12, .image_index = 1 } };

    var lay = try buildLayout(a, real.items, &placements, &imgs);
    defer lay.deinit(a);
    try testing.expectEqual(@as(usize, 2), lay.spans.len);
    for (real.items, lay.keyed) |r, k| {
        if (r == image_pad_id) try testing.expect(k >= key_token_base) else try testing.expectEqual(r, k);
    }
    // Image A (2x2 merged) at kv 4: rope_start 4; text resumes at 4 + max(2, 2) = 6 for kv 8 -> delta -2.
    try testing.expectEqual(@as(u32, 4), lay.spans[0].rope_start);
    try testing.expectEqual(@as(i32, 2 - 4), lay.spans[0].delta_after);
    // Image B starts at kv 12 -> rope 10; text after at 10 + 3 = 13 for kv 18 -> delta -5.
    try testing.expectEqual(@as(u32, 10), lay.spans[1].rope_start);
    try testing.expectEqual(@as(i32, -5), lay.spans[1].delta_after);
    const vs: []const vp.MropeSpan = @ptrCast(lay.spans);
    const p = vp.mropePosition(vs, 13); // 2nd pad of image B: row 0, col 1
    try testing.expectEqual(vp.Pos3{ .t = 10, .h = 10, .w = 11 }, p);
    const last = vp.mropePosition(vs, @intCast(real.items.len - 1));
    try testing.expectEqual(@as(u32, @intCast(real.items.len - 1 - 5)), last.t);

    // Same images swapped -> different keys for the same text skeleton.
    const imgs_swapped = [_]Image{ fakeImage("B", 4, 4), fakeImage("A", 4, 6) };
    var lay2 = try buildLayout(a, real.items, &placements, &imgs_swapped);
    defer lay2.deinit(a);
    try testing.expect(!std.mem.eql(u32, lay.keyed, lay2.keyed));
    try testing.expectEqualSlices(u32, lay.keyed[0..4], lay2.keyed[0..4]);

    // Mismatches: wrong run length, stray pads, duplicate image use.
    const short_imgs = [_]Image{ fakeImage("A", 4, 4), fakeImage("B", 4, 4) };
    try testing.expectError(error.ImagePlacementMismatch, buildLayout(a, real.items, &placements, &short_imgs));
    const one = [_]Placement{.{ .token_start = 4, .image_index = 0 }};
    try testing.expectError(error.ImagePlacementMismatch, buildLayout(a, real.items, &one, imgs[0..1]));
    const dup = [_]Placement{ .{ .token_start = 4, .image_index = 0 }, .{ .token_start = 12, .image_index = 0 } };
    try testing.expectError(error.ImagePlacementMismatch, buildLayout(a, real.items, &dup, &imgs));
}

test "image_input: prefill plan encodes only images intersecting the uncached suffix" {
    const a = testing.allocator;
    const runs = [_]Run{
        .{ .kv_start = 4, .n_tokens = 4, .image_index = 0 },
        .{ .kv_start = 12, .n_tokens = 6, .image_index = 1 },
    };
    var full = try planPrefill(a, &runs, 20, 0);
    defer full.deinit(a);
    try testing.expectEqual(@as(u32, 10), full.total_rows);
    try testing.expectEqualSlices(u32, &.{ 0, 1 }, full.needed_runs);
    try testing.expectEqual(@as(i32, -1), full.rows[3]);
    try testing.expectEqual(@as(i32, 0), full.rows[4]);
    try testing.expectEqual(@as(i32, 3), full.rows[7]);
    try testing.expectEqual(@as(i32, 4), full.rows[12]);
    try testing.expectEqual(@as(i32, 9), full.rows[17]);

    // Prefix cache restored 14 tokens: only image B (partially cached) is re-encoded.
    var tail = try planPrefill(a, &runs, 20, 14);
    defer tail.deinit(a);
    try testing.expectEqualSlices(u32, &.{1}, tail.needed_runs);
    try testing.expectEqual(@as(u32, 6), tail.total_rows);
    try testing.expectEqual(@as(i32, 2), tail.rows[0]); // kv 14 = pad 2 of image B
    try testing.expectEqual(@as(i32, 5), tail.rows[3]);
    try testing.expectEqual(@as(i32, -1), tail.rows[4]);

    var none = try planPrefill(a, &runs, 20, 19);
    defer none.deinit(a);
    try testing.expectEqual(@as(usize, 0), none.needed_runs.len);
}

test "image_input: ImageIO PNG round trip through preprocessing" {
    const a = testing.allocator;
    const w: u32 = 300;
    const h: u32 = 200;
    const rgb = try a.alloc(u8, w * h * 3);
    defer a.free(rgb);
    for (0..h) |y| {
        for (0..w) |x| {
            const o = (y * w + x) * 3;
            rgb[o] = @intCast(x % 256);
            rgb[o + 1] = @intCast(y % 256);
            rgb[o + 2] = @intCast((x + y) % 256);
        }
    }
    const png = try encodePngRgb8(rgb, w, h);
    defer std.c.free(png.ptr);

    var dec = try decodeRgb8(png);
    defer dec.deinit();
    try testing.expectEqual(w, dec.raw.width);
    try testing.expectEqual(h, dec.raw.height);
    try testing.expectEqualSlices(u8, rgb, dec.rgb());

    var img = try prepareFromBytes(a, png, .{});
    defer img.release(a);
    // smart_resize(200, 300): 192 x 288 is below min_pixels, so it scales up to 224 x 320
    // -> 14 x 20 patches -> 7 x 10 merged tokens.
    try testing.expectEqual(vp.Grid{ .grid_h = 14, .grid_w = 20 }, img.grid);
    try testing.expectEqual(@as(u32, 70), img.nTokens());
    try testing.expectEqual(@as(usize, 14 * 20 * vp.patch_dim), img.prepared.?.pixels.len);

    // Same bytes through a data URL give the same digest.
    const enc_len = std.base64.standard.Encoder.calcSize(png.len);
    const url = try a.alloc(u8, "data:image/png;base64,".len + enc_len);
    defer a.free(url);
    @memcpy(url[0.."data:image/png;base64,".len], "data:image/png;base64,");
    _ = std.base64.standard.Encoder.encode(url["data:image/png;base64,".len..], png);
    var img2 = try prepareFromDataUrl(a, url, .{});
    defer img2.release(a);
    try testing.expectEqualSlices(u8, &img.digest, &img2.digest);
    try testing.expectEqualSlices(u16, img.prepared.?.pixels, img2.prepared.?.pixels);

    try testing.expectError(error.ImageDecodeFailed, decodeRgb8("not an image"));
}
