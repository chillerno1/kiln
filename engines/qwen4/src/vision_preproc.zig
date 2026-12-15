//! Qwen4 (Qwen3-VL tower) image preprocessing — processor-exact CPU path.
//!
//! Mirrors the transformers `Qwen2VLImageProcessorPil` pipeline the reference
//! checkpoint ships with (`preprocessor_config.json`: patch 16, temporal 2, merge 2,
//! mean/std 0.5):
//!   1. `smart_resize` (factor 32, Python round-half-even, pixel budget),
//!   2. Pillow `Image.resize(..., BICUBIC)` (22-bit fixed-point separable filter,
//!      horizontal pass then vertical pass, uint8 intermediate),
//!   3. `rescale` (float64 `* (1/255)` -> float32) and `normalize` (float32 `(x - 0.5) / 0.5`),
//!   4. `patchify` into 2x2 merge-block patch order, temporally duplicated, then the
//!      bf16 cast the MLX model applies before the patch-embed Conv3d.
//!
//! Rows are emitted as `[t, ph, pw, c]` (1536 values) so they multiply directly
//! against the MLX Conv3d weight `[1152, 2, 16, 16, 3]` viewed as a `[1152, 1536]` GEMM.
//! The bilinear position-embedding tables replicate `fast_pos_embed_interpolate`
//! (MLX `linspace` in float32) and the 3-D M-RoPE span helpers replicate
//! `get_rope_index` for image runs.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const patch_size: u32 = 16;
pub const merge_size: u32 = 2;
pub const temporal_patch_size: u32 = 2;
pub const factor: u32 = patch_size * merge_size; // 32
pub const channels: u32 = 3;
pub const patch_dim: u32 = channels * temporal_patch_size * patch_size * patch_size; // 1536
pub const pos_side: u32 = 48; // sqrt(num_position_embeddings = 2304)
pub const pixels_per_token: u64 = @as(u64, factor) * factor; // 1024
pub const default_min_pixels: u64 = 65_536;
pub const default_max_tokens: u32 = 2048;
pub const max_aspect_ratio: f64 = 200.0;

pub const Error = error{
    EmptyImage,
    AspectRatioTooLarge,
    ImageTooSmall,
    ImageTooLarge,
};

pub const Size = struct { h: u32, w: u32 };

/// Merged-token grid for one image (`image_grid_thw` = [1, grid_h, grid_w]).
pub const Grid = struct {
    grid_h: u32,
    grid_w: u32,

    pub fn nPatches(self: Grid) u32 {
        return self.grid_h * self.grid_w;
    }
    pub fn mergedH(self: Grid) u32 {
        return self.grid_h / merge_size;
    }
    pub fn mergedW(self: Grid) u32 {
        return self.grid_w / merge_size;
    }
    /// Number of `<|image_pad|>` tokens (= vision tower output rows).
    pub fn nTokens(self: Grid) u32 {
        return self.mergedH() * self.mergedW();
    }
};

pub fn gridFor(size: Size) Grid {
    return .{ .grid_h = size.h / patch_size, .grid_w = size.w / patch_size };
}

/// Python `round(x)` (banker's rounding) for non-negative finite values.
pub fn roundHalfEven(x: f64) f64 {
    const fl = @floor(x);
    const diff = x - fl;
    if (diff > 0.5) return fl + 1.0;
    if (diff < 0.5) return fl;
    return if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
}

/// `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize` (factor 32).
pub fn smartResize(height: u32, width: u32, min_pixels: u64, max_pixels: u64) Error!Size {
    if (height == 0 or width == 0) return error.EmptyImage;
    const hf: f64 = @floatFromInt(height);
    const wf: f64 = @floatFromInt(width);
    const ff: f64 = @floatFromInt(factor);
    if (@max(hf, wf) / @min(hf, wf) > max_aspect_ratio) return error.AspectRatioTooLarge;

    var h_bar: f64 = roundHalfEven(hf / ff) * ff;
    var w_bar: f64 = roundHalfEven(wf / ff) * ff;
    const maxf: f64 = @floatFromInt(max_pixels);
    const minf: f64 = @floatFromInt(min_pixels);
    if (h_bar * w_bar > maxf) {
        const beta = @sqrt((hf * wf) / maxf);
        h_bar = @max(ff, @floor(hf / beta / ff) * ff);
        w_bar = @max(ff, @floor(wf / beta / ff) * ff);
    } else if (h_bar * w_bar < minf) {
        const beta = @sqrt(minf / (hf * wf));
        h_bar = @ceil(hf * beta / ff) * ff;
        w_bar = @ceil(wf * beta / ff) * ff;
    }
    if (h_bar < ff or w_bar < ff) return error.ImageTooSmall;
    if (h_bar > 65536.0 or w_bar > 65536.0) return error.ImageTooLarge;
    return .{ .h = @intFromFloat(h_bar), .w = @intFromFloat(w_bar) };
}

/// Pixel budget for a merged-token cap (`max_tokens * 32 * 32`).
pub fn maxPixelsForTokens(max_tokens: u32) u64 {
    return @as(u64, max_tokens) * pixels_per_token;
}

// ----------------------------------------------------------------------------
// Pillow BICUBIC resample (libImaging/Resample.c, 8 bits per channel)
// ----------------------------------------------------------------------------

const precision_bits: u5 = 32 - 8 - 2; // 22

fn bicubicFilter(x_in: f64) f64 {
    const a: f64 = -0.5;
    var x = x_in;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

const Coeffs = struct {
    ksize: usize,
    /// Per output sample: first input index and tap count.
    bounds: []u32,
    kk: []i32,

    fn deinit(self: *Coeffs, allocator: Allocator) void {
        allocator.free(self.bounds);
        allocator.free(self.kk);
    }
};

fn precomputeCoeffs(allocator: Allocator, in_size: u32, out_size: u32) !Coeffs {
    // box = (0, in_size): `in0`/`in1` are C floats, the span is promoted to double.
    const in0: f64 = 0.0;
    const in1: f64 = @floatCast(@as(f32, @floatFromInt(in_size)));
    const scale: f64 = (in1 - in0) / @as(f64, @floatFromInt(out_size));
    var filterscale = scale;
    if (filterscale < 1.0) filterscale = 1.0;
    const support: f64 = 2.0 * filterscale;
    const ksize: usize = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;

    const bounds = try allocator.alloc(u32, @as(usize, out_size) * 2);
    errdefer allocator.free(bounds);
    const kk = try allocator.alloc(i32, @as(usize, out_size) * ksize);
    errdefer allocator.free(kk);
    const prekk = try allocator.alloc(f64, ksize);
    defer allocator.free(prekk);

    const in_size_i: i64 = in_size;
    for (0..out_size) |xx| {
        const center: f64 = in0 + (@as(f64, @floatFromInt(xx)) + 0.5) * scale;
        var ww: f64 = 0.0;
        const ss: f64 = 1.0 / filterscale;
        var xmin: i64 = @intFromFloat(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        var xmax: i64 = @intFromFloat(center + support + 0.5);
        if (xmax > in_size_i) xmax = in_size_i;
        xmax -= xmin;
        const n: usize = @intCast(@max(xmax, 0));
        for (0..n) |x| {
            const xi: i64 = @as(i64, @intCast(x)) + xmin;
            const w = bicubicFilter((@as(f64, @floatFromInt(xi)) - center + 0.5) * ss);
            prekk[x] = w;
            ww += w;
        }
        for (0..n) |x| {
            if (ww != 0.0) prekk[x] /= ww;
        }
        const k = kk[xx * ksize ..][0..ksize];
        for (0..ksize) |x| {
            if (x >= n) {
                k[x] = 0;
                continue;
            }
            const v = prekk[x] * @as(f64, @floatFromInt(@as(u32, 1) << precision_bits));
            k[x] = if (prekk[x] < 0) @intFromFloat(-0.5 + v) else @intFromFloat(0.5 + v);
        }
        bounds[xx * 2] = @intCast(xmin);
        bounds[xx * 2 + 1] = @intCast(n);
    }
    return .{ .ksize = ksize, .bounds = bounds, .kk = kk };
}

inline fn clip8(v: i64) u8 {
    if (v >= (@as(i64, 1) << (precision_bits + 8))) return 255;
    if (v <= 0) return 0;
    return @intCast(v >> precision_bits);
}

/// Pillow `Image.resize((dst_w, dst_h), Image.BICUBIC)` on a packed RGB8 image.
/// Returns a newly allocated packed RGB8 buffer (`dst_w * dst_h * 3`).
pub fn resizeBicubicRgb8(
    allocator: Allocator,
    src: []const u8,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) ![]u8 {
    std.debug.assert(src.len == @as(usize, src_w) * src_h * 3);
    const need_h = dst_w != src_w;
    const need_v = dst_h != src_h;

    var cur: []const u8 = src;
    var cur_w: u32 = src_w;
    var tmp: ?[]u8 = null;
    defer if (tmp) |t| allocator.free(t);

    if (need_h) {
        var co = try precomputeCoeffs(allocator, src_w, dst_w);
        defer co.deinit(allocator);
        const out = try allocator.alloc(u8, @as(usize, dst_w) * src_h * 3);
        errdefer allocator.free(out);
        const half: i64 = @as(i64, 1) << (precision_bits - 1);
        for (0..src_h) |yy| {
            const row = src[yy * @as(usize, src_w) * 3 ..][0 .. @as(usize, src_w) * 3];
            const orow = out[yy * @as(usize, dst_w) * 3 ..][0 .. @as(usize, dst_w) * 3];
            for (0..dst_w) |xx| {
                const xmin: usize = co.bounds[xx * 2];
                const n: usize = co.bounds[xx * 2 + 1];
                const k = co.kk[xx * co.ksize ..][0..n];
                var s0: i64 = half;
                var s1: i64 = half;
                var s2: i64 = half;
                for (k, 0..) |kv, x| {
                    const p = (xmin + x) * 3;
                    s0 += @as(i64, row[p]) * kv;
                    s1 += @as(i64, row[p + 1]) * kv;
                    s2 += @as(i64, row[p + 2]) * kv;
                }
                orow[xx * 3] = clip8(s0);
                orow[xx * 3 + 1] = clip8(s1);
                orow[xx * 3 + 2] = clip8(s2);
            }
        }
        tmp = out;
        cur = out;
        cur_w = dst_w;
    }

    if (need_v) {
        var co = try precomputeCoeffs(allocator, src_h, dst_h);
        defer co.deinit(allocator);
        const out = try allocator.alloc(u8, @as(usize, cur_w) * dst_h * 3);
        errdefer allocator.free(out);
        const half: i64 = @as(i64, 1) << (precision_bits - 1);
        const stride: usize = @as(usize, cur_w) * 3;
        const acc = try allocator.alloc(i64, stride);
        defer allocator.free(acc);
        for (0..dst_h) |yy| {
            const ymin: usize = co.bounds[yy * 2];
            const n: usize = co.bounds[yy * 2 + 1];
            const k = co.kk[yy * co.ksize ..][0..n];
            @memset(acc, half);
            for (k, 0..) |kv, y| {
                const srow = cur[(ymin + y) * stride ..][0..stride];
                for (acc, srow) |*a, px| a.* += @as(i64, px) * kv;
            }
            const orow = out[yy * stride ..][0..stride];
            for (orow, acc) |*o, a| o.* = clip8(a);
        }
        return out;
    }

    // No vertical pass: hand back the horizontal result (or a copy of the source).
    if (tmp) |t| {
        tmp = null;
        return t;
    }
    return allocator.dupe(u8, src);
}

// ----------------------------------------------------------------------------
// Rescale + normalize + bf16 cast
// ----------------------------------------------------------------------------

pub fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((bits >> 16) | 0x40);
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @intCast((bits +% rounding) >> 16);
}

pub fn bf16ToF32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// uint8 -> bf16 bits of `(float32(float64(v) * (1/255)) - 0.5f) / 0.5f`.
pub const pixel_lut: [256]u16 = blk: {
    @setEvalBranchQuota(10_000);
    var t: [256]u16 = undefined;
    for (0..256) |v| {
        const r: f32 = @floatCast(@as(f64, @floatFromInt(v)) * (1.0 / 255.0));
        const n: f32 = (r - @as(f32, 0.5)) / @as(f32, 0.5);
        t[v] = f32ToBf16(n);
    }
    break :blk t;
};

/// Patchify a resized RGB8 image (`w`, `h` multiples of 32) into `[N, 1536]` bf16 rows in
/// 2x2 merge-block order; each row is `[t, ph, pw, c]` with the frame duplicated over t.
pub fn patchify(allocator: Allocator, rgb: []const u8, w: u32, h: u32) ![]u16 {
    std.debug.assert(w % factor == 0 and h % factor == 0);
    std.debug.assert(rgb.len == @as(usize, w) * h * 3);
    const grid = gridFor(.{ .h = h, .w = w });
    const n = grid.nPatches();
    const out = try allocator.alloc(u16, @as(usize, n) * patch_dim);
    errdefer allocator.free(out);
    const frame: usize = patch_size * patch_size * channels; // 768
    for (0..n) |pi| {
        const rc = patchRowCol(grid, @intCast(pi));
        const dst = out[pi * patch_dim ..][0..patch_dim];
        for (0..patch_size) |ph| {
            const y = @as(usize, rc.row) * patch_size + ph;
            const src_row = rgb[(y * w + @as(usize, rc.col) * patch_size) * 3 ..][0 .. patch_size * 3];
            const d = dst[ph * patch_size * channels ..][0 .. patch_size * channels];
            for (src_row, 0..) |px, i| d[i] = pixel_lut[px];
        }
        @memcpy(dst[frame..][0..frame], dst[0..frame]);
    }
    return out;
}

pub const RowCol = struct { row: u32, col: u32 };

/// Patch index (merge-block order) -> (row, col) on the `grid_h x grid_w` patch grid.
pub fn patchRowCol(grid: Grid, n: u32) RowCol {
    const gwm = grid.mergedW();
    const blk = n >> 2;
    const intra = n & 3;
    return .{
        .row = (blk / gwm) * merge_size + (intra >> 1),
        .col = (blk % gwm) * merge_size + (intra & 1),
    };
}

// ----------------------------------------------------------------------------
// Bilinear position-embedding tables (`fast_pos_embed_interpolate`)
// ----------------------------------------------------------------------------

/// MLX `linspace(0, side - 1, num)` in float32: `t = f32(i) / f32(num - 1)`, `v = t * stop`.
pub fn linspaceF32(i: u32, num: u32) f32 {
    if (num <= 1) return 0.0;
    const t: f32 = @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(num - 1));
    const stop: f32 = @floatFromInt(pos_side - 1);
    return t * stop;
}

pub const PosTables = struct {
    /// `[N][4]` row indices into the 48x48 table (floor/ceil combinations).
    idx: []u32,
    /// `[N][4]` bf16 weights `(1-dh)(1-dw), (1-dh)dw, dh(1-dw), dh*dw`.
    weights: []u16,

    pub fn deinit(self: *PosTables, allocator: Allocator) void {
        allocator.free(self.idx);
        allocator.free(self.weights);
    }
};

pub fn posTables(allocator: Allocator, grid: Grid) !PosTables {
    const n = grid.nPatches();
    const idx = try allocator.alloc(u32, @as(usize, n) * 4);
    errdefer allocator.free(idx);
    const weights = try allocator.alloc(u16, @as(usize, n) * 4);
    errdefer allocator.free(weights);
    const last: i32 = @intCast(pos_side - 1);
    for (0..n) |pi| {
        const rc = patchRowCol(grid, @intCast(pi));
        const hv = linspaceF32(rc.row, grid.grid_h);
        const wv = linspaceF32(rc.col, grid.grid_w);
        const hf: i32 = @intFromFloat(hv);
        const wf: i32 = @intFromFloat(wv);
        const hc: i32 = @min(hf + 1, last);
        const wc: i32 = @min(wf + 1, last);
        const dh: f32 = hv - @as(f32, @floatFromInt(hf));
        const dw: f32 = wv - @as(f32, @floatFromInt(wf));
        const side: i32 = @intCast(pos_side);
        const o = pi * 4;
        idx[o + 0] = @intCast(hf * side + wf);
        idx[o + 1] = @intCast(hf * side + wc);
        idx[o + 2] = @intCast(hc * side + wf);
        idx[o + 3] = @intCast(hc * side + wc);
        weights[o + 0] = f32ToBf16((1.0 - dh) * (1.0 - dw));
        weights[o + 1] = f32ToBf16((1.0 - dh) * dw);
        weights[o + 2] = f32ToBf16(dh * (1.0 - dw));
        weights[o + 3] = f32ToBf16(dh * dw);
    }
    return .{ .idx = idx, .weights = weights };
}

// ----------------------------------------------------------------------------
// Full pipeline
// ----------------------------------------------------------------------------

pub const Prepared = struct {
    size: Size,
    grid: Grid,
    /// `[N, 1536]` bf16 bits.
    pixels: []u16,
    pos: PosTables,

    pub fn deinit(self: *Prepared, allocator: Allocator) void {
        allocator.free(self.pixels);
        self.pos.deinit(allocator);
    }
};

/// RGB8 (already EXIF-oriented) -> patch rows + position tables.
pub fn prepareRgb8(
    allocator: Allocator,
    rgb: []const u8,
    width: u32,
    height: u32,
    min_pixels: u64,
    max_pixels: u64,
) !Prepared {
    const size = try smartResize(height, width, min_pixels, max_pixels);
    const resized = try resizeBicubicRgb8(allocator, rgb, width, height, size.w, size.h);
    defer allocator.free(resized);
    const grid = gridFor(size);
    const pixels = try patchify(allocator, resized, size.w, size.h);
    errdefer allocator.free(pixels);
    const pos = try posTables(allocator, grid);
    return .{ .size = size, .grid = grid, .pixels = pixels, .pos = pos };
}

// ----------------------------------------------------------------------------
// 3-D interleaved M-RoPE spans (`get_rope_index` for image runs)
// ----------------------------------------------------------------------------

/// One image run in the token stream: `n = gh * gw` consecutive `<|image_pad|>` tokens
/// starting at KV position `kv_start`. Mirrors `Q4MropeSpan` in `kernel_abi.h`.
pub const MropeSpan = extern struct {
    kv_start: u32 = 0,
    grid: u32 = 0, // gh | (gw << 16) on the merged grid
    rope_start: u32 = 0,
    delta_after: i32 = 0,

    pub fn gh(self: MropeSpan) u32 {
        return self.grid & 0xFFFF;
    }
    pub fn gw(self: MropeSpan) u32 {
        return self.grid >> 16;
    }
    pub fn len(self: MropeSpan) u32 {
        return self.gh() * self.gw();
    }
};

pub const ImageRun = struct {
    kv_start: u32,
    merged_h: u32,
    merged_w: u32,
};

/// Builds spans for image runs sorted by `kv_start`. Text before the first run keeps
/// `pos = kv`; each run starts at `kv_start + delta_before`, and text after it resumes at
/// `rope_start + max(gh, gw)` (so `delta_after = delta_before + max(gh, gw) - gh * gw`).
pub fn buildMropeSpans(runs: []const ImageRun, out: []MropeSpan) void {
    std.debug.assert(out.len >= runs.len);
    var delta: i64 = 0;
    for (runs, 0..) |r, i| {
        const rope_start: i64 = @as(i64, r.kv_start) + delta;
        const n: i64 = @as(i64, r.merged_h) * r.merged_w;
        const next_text: i64 = rope_start + @max(r.merged_h, r.merged_w);
        const kv_after: i64 = @as(i64, r.kv_start) + n;
        delta = next_text - kv_after;
        out[i] = .{
            .kv_start = r.kv_start,
            .grid = r.merged_h | (r.merged_w << 16),
            .rope_start = @intCast(rope_start),
            .delta_after = @intCast(delta),
        };
    }
}

pub const Pos3 = struct { t: u32, h: u32, w: u32 };

/// CPU oracle of the Metal `q4_mrope_position` resolver.
pub fn mropePosition(spans: []const MropeSpan, kv_pos: u32) Pos3 {
    var i = spans.len;
    while (i > 0) {
        i -= 1;
        const s = spans[i];
        if (s.kv_start <= kv_pos) {
            const idx = kv_pos - s.kv_start;
            if (idx < s.len()) {
                return .{ .t = s.rope_start, .h = s.rope_start + idx / s.gw(), .w = s.rope_start + idx % s.gw() };
            }
            const p: u32 = @intCast(@as(i64, kv_pos) + s.delta_after);
            return .{ .t = p, .h = p, .w = p };
        }
    }
    return .{ .t = kv_pos, .h = kv_pos, .w = kv_pos };
}

/// Interleaved `mrope_section = [11, 11, 10]` axis selection for rotary pair `p` (0..31).
pub fn mropePairAxis(pair_idx: u32) u2 {
    const m = pair_idx % 3;
    if (m == 1) return 1;
    if (m == 2 and pair_idx < 30) return 2;
    return 0;
}

/// Rope position delta for decode after the last span (`rope_deltas`).
pub fn finalDelta(spans: []const MropeSpan) i32 {
    if (spans.len == 0) return 0;
    return spans[spans.len - 1].delta_after;
}

pub fn fnv1a64(bytes: []const u8) u64 {
    var hsh: u64 = 0xcbf29ce484222325;
    for (bytes) |b| {
        hsh ^= b;
        hsh *%= 0x100000001b3;
    }
    return hsh;
}

// ----------------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------------

const testing = std.testing;

test "vision_preproc: round half even matches Python round" {
    try testing.expectEqual(@as(f64, 2.0), roundHalfEven(2.5));
    try testing.expectEqual(@as(f64, 4.0), roundHalfEven(3.5));
    try testing.expectEqual(@as(f64, 0.0), roundHalfEven(0.5));
    try testing.expectEqual(@as(f64, 3.0), roundHalfEven(2.5000001));
    try testing.expectEqual(@as(f64, 7.0), roundHalfEven(7.49));
}

test "vision_preproc: smart_resize branches" {
    const max2k = maxPixelsForTokens(2048);
    // Round branch: 1080p -> 1088 x 1920 fits the budget (1088 * 1920 = 2_088_960 <= 2_097_152).
    try testing.expectEqual(Size{ .h = 1088, .w = 1920 }, try smartResize(1080, 1920, default_min_pixels, max2k));
    // Downscale branch: 4K UHD.
    try testing.expectEqual(Size{ .h = 1056, .w = 1920 }, try smartResize(2160, 3840, default_min_pixels, max2k));
    // Upscale branch: tiny icon.
    try testing.expectEqual(Size{ .h = 256, .w = 256 }, try smartResize(32, 32, default_min_pixels, max2k));
    // Half-even rounding of 16 / 32 = 0.5 -> 0 then upscaled by min_pixels.
    const s = try smartResize(16, 400, default_min_pixels, max2k);
    try testing.expect(s.h % factor == 0 and s.w % factor == 0);
    try testing.expect(@as(u64, s.h) * s.w >= default_min_pixels);
    try testing.expectError(error.AspectRatioTooLarge, smartResize(10, 2500, default_min_pixels, max2k));
    try testing.expectError(error.EmptyImage, smartResize(0, 10, default_min_pixels, max2k));
}

test "vision_preproc: pixel LUT endpoints" {
    try testing.expectEqual(@as(f32, -1.0), bf16ToF32(pixel_lut[0]));
    try testing.expectEqual(@as(f32, 1.0), bf16ToF32(pixel_lut[255]));
    // f32(128 / 255) = 0.50196081 -> 0.00392163 = 1.0039368 * 2^-8; the fraction is above the
    // half step (2^-8), so RNE rounds up to bf16 0x3B81 (0.00393677).
    try testing.expectEqual(@as(u16, 0x3B81), pixel_lut[128]);
}

test "vision_preproc: identity resize is a copy and constant images stay constant" {
    const alloc = testing.allocator;
    var img: [6 * 4 * 3]u8 = undefined;
    for (&img, 0..) |*p, i| p.* = @intCast((i * 37) % 251);
    const same = try resizeBicubicRgb8(alloc, &img, 6, 4, 6, 4);
    defer alloc.free(same);
    try testing.expectEqualSlices(u8, &img, same);

    var flat: [7 * 5 * 3]u8 = undefined;
    for (0..7 * 5) |i| @memcpy(flat[i * 3 ..][0..3], &[_]u8{ 200, 10, 77 });
    for ([_][2]u32{ .{ 3, 2 }, .{ 13, 11 }, .{ 7, 9 }, .{ 2, 5 } }) |dims| {
        const out = try resizeBicubicRgb8(alloc, &flat, 7, 5, dims[0], dims[1]);
        defer alloc.free(out);
        for (0..out.len / 3) |i| {
            try testing.expectEqual(@as(u8, 200), out[i * 3]);
            try testing.expectEqual(@as(u8, 10), out[i * 3 + 1]);
            try testing.expectEqual(@as(u8, 77), out[i * 3 + 2]);
        }
    }
}

test "vision_preproc: patchify merge-block order and [t, ph, pw, c] layout" {
    const alloc = testing.allocator;
    const w: u32 = 64;
    const h: u32 = 32;
    const rgb = try alloc.alloc(u8, w * h * 3);
    defer alloc.free(rgb);
    for (0..h) |y| for (0..w) |x| {
        const o = (y * w + x) * 3;
        rgb[o] = @intCast(y); // row
        rgb[o + 1] = @intCast(x); // col
        rgb[o + 2] = @intCast((x + y) & 0xFF);
    };
    const rows = try patchify(alloc, rgb, w, h);
    defer alloc.free(rows);
    const grid = gridFor(.{ .h = h, .w = w });
    try testing.expectEqual(@as(u32, 8), grid.nPatches());
    try testing.expectEqual(@as(u32, 2), grid.nTokens());
    // Patch 1 is (row 0, col 1); patch 2 is (row 1, col 0); patch 4 starts block 1 at col 2.
    const expect = [_]RowCol{ .{ .row = 0, .col = 0 }, .{ .row = 0, .col = 1 }, .{ .row = 1, .col = 0 }, .{ .row = 1, .col = 1 }, .{ .row = 0, .col = 2 }, .{ .row = 0, .col = 3 }, .{ .row = 1, .col = 2 }, .{ .row = 1, .col = 3 } };
    for (expect, 0..) |rc, pi| {
        try testing.expectEqual(rc, patchRowCol(grid, @intCast(pi)));
        const r = rows[pi * patch_dim ..][0..patch_dim];
        for (0..2) |t| for (0..patch_size) |ph| for (0..patch_size) |pw| {
            const o = t * 768 + ph * 48 + pw * 3;
            const y = rc.row * patch_size + ph;
            const x = rc.col * patch_size + pw;
            try testing.expectEqual(pixel_lut[y], r[o]);
            try testing.expectEqual(pixel_lut[x], r[o + 1]);
            try testing.expectEqual(pixel_lut[(x + y) & 0xFF], r[o + 2]);
        };
    }
}

test "vision_preproc: position tables hit grid corners exactly" {
    const alloc = testing.allocator;
    const grid = Grid{ .grid_h = 4, .grid_w = 6 };
    var pos = try posTables(alloc, grid);
    defer pos.deinit(alloc);
    // Patch 0 = (0, 0): pure corner, weight 1 on idx 0.
    try testing.expectEqual(@as(u32, 0), pos.idx[0]);
    try testing.expectEqual(@as(u16, 0x3F80), pos.weights[0]);
    try testing.expectEqual(@as(u16, 0), pos.weights[3]);
    // Last patch = (3, 5): linspace end -> (47, 47) with ceil clamped.
    const last = (grid.nPatches() - 1) * 4;
    const rc = patchRowCol(grid, grid.nPatches() - 1);
    try testing.expectEqual(RowCol{ .row = 3, .col = 5 }, rc);
    try testing.expectEqual(@as(u32, 47 * 48 + 47), pos.idx[last]);
    try testing.expectEqual(@as(u16, 0x3F80), pos.weights[last]);
}

test "vision_preproc: M-RoPE spans match get_rope_index" {
    // [text x5][image 3x4 = 12 pads][text x3][image 2x2 = 4 pads][text x2]
    const runs = [_]ImageRun{
        .{ .kv_start = 5, .merged_h = 3, .merged_w = 4 },
        .{ .kv_start = 20, .merged_h = 2, .merged_w = 2 },
    };
    var spans: [2]MropeSpan = undefined;
    buildMropeSpans(&runs, &spans);
    // Reference positions built the `get_rope_index` way.
    var ref: [26]Pos3 = undefined;
    var st: u32 = 0;
    var kv: u32 = 0;
    for (0..5) |_| {
        ref[kv] = .{ .t = st, .h = st, .w = st };
        st += 1;
        kv += 1;
    }
    var rs = st;
    for (0..3) |r| for (0..4) |c| {
        ref[kv] = .{ .t = rs, .h = rs + @as(u32, @intCast(r)), .w = rs + @as(u32, @intCast(c)) };
        kv += 1;
    };
    st = rs + 4;
    for (0..3) |_| {
        ref[kv] = .{ .t = st, .h = st, .w = st };
        st += 1;
        kv += 1;
    }
    rs = st;
    for (0..2) |r| for (0..2) |c| {
        ref[kv] = .{ .t = rs, .h = rs + @as(u32, @intCast(r)), .w = rs + @as(u32, @intCast(c)) };
        kv += 1;
    };
    st = rs + 2;
    for (0..2) |_| {
        ref[kv] = .{ .t = st, .h = st, .w = st };
        st += 1;
        kv += 1;
    }
    for (ref, 0..) |want, p| try testing.expectEqual(want, mropePosition(&spans, @intCast(p)));
    // Decode continues at kv + rope_delta on all three axes.
    const delta = finalDelta(&spans);
    try testing.expectEqual(@as(i32, (5 + 4 + 3 + 2) - 20 - 4), delta);
    const next = mropePosition(&spans, 26);
    try testing.expectEqual(@as(u32, @intCast(26 + delta)), next.t);
    try testing.expectEqual(st, next.t);
    // Text-only stream: identity on all axes.
    try testing.expectEqual(Pos3{ .t = 9, .h = 9, .w = 9 }, mropePosition(&.{}, 9));
}

test "vision_preproc: interleaved mrope section [11, 11, 10]" {
    var counts = [_]u32{ 0, 0, 0 };
    for (0..32) |p| counts[mropePairAxis(@intCast(p))] += 1;
    try testing.expectEqual([_]u32{ 11, 11, 10 }, counts);
}
