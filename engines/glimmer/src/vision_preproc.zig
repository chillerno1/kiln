//! Muse Glimmer 1.5 image preprocessing — processor-exact CPU path.
//!
//! Mirrors `transformers.models.muse_glimmer.image_processing_muse_glimmer` +
//! `MuseGlimmerVisionModel` (`processor_config.json`: patch 14, temporal 2, merge 2,
//! LANCZOS resample, mean/std 0.5, `use_ij_pos_encoding = true`):
//!   1. `data:image/<png|jpeg|webp>;base64,...` -> ImageIO RGB8 decode (reuses `image_bridge.m`)
//!   2. `smart_resize` (grid unit `patch_size * merge_size = 28`, aspect-ratio closest under `max_image_tokens`)
//!   3. Pillow `LANCZOS` separable 22-bit fixed-point resample (`a = 3`)
//!   4. Rescale `(1/255)` + normalize `(x - 0.5) / 0.5` -> patchify `(t=2, c=3, ph=14, pw=14)` = `1176` BF16
//!   5. Bilinear `32x32` position-embedding interpolation (`align_corners=False`, `padding="zeros"`, `indexing="ij"`)
//!   6. Window partition (`32x32` patch windows), 2D RoPE `pos_ids`, and `2x2` `pixel_shuffle_index`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const gemm = @import("../../../core/metal/gemm.zig");
const specs = @import("specs.zig");

const VisionArch = specs.VisionArch;

pub const max_images: usize = 64;
pub const max_decode_pixels: u64 = 1 << 26; // 64 MP
pub const key_token_base: u32 = 0x8000_0000;

pub const Error = error{
    EmptyImage,
    UnsupportedImageUrl,
    InvalidDataUrl,
    UnsupportedImageType,
    InvalidBase64,
    ImageDecodeFailed,
    TooManyImages,
    ImagePlacementMismatch,
};

pub const Size = struct { h: u32, w: u32 };

pub const Grid = struct {
    grid_h: u32,
    grid_w: u32,

    pub fn nPatches(self: Grid) u32 {
        return self.grid_h * self.grid_w;
    }

    pub fn nTokens(self: Grid) u32 {
        return (self.grid_h / VisionArch.merge_size) * (self.grid_w / VisionArch.merge_size);
    }
};

pub const PreparedImage = struct {
    grid: Grid,
    digest: [32]u8,
    width: u32,
    height: u32,
    /// `[n_patches, 1176]` BF16 patch rows
    patches_bf16: []u16,
    /// `[n_patches]` 4 bilinear pos-table indices
    pos_idx: [][4]u32,
    /// `[n_patches]` 4 bilinear weights
    pos_w: [][4]f32,
    /// `[n_patches]` window reorder gather index
    window_index: []u32,
    /// `[n_patches]` `[seg_start, seg_end]` in window-ordered space for `window_attention`
    row_seg_window: [][2]u32,
    /// `[n_patches]` `[0, n_patches]` for `full_attention`
    row_seg_full: [][2]u32,
    /// `[n_patches]` 2D axial RoPE `(coord0, coord1)` in window-ordered space (`flip(-1) + 1`)
    rope_pos_ids: [][2]f32,
    /// `[n_patches]` gather index for `2x2` `pixel_shuffle`
    shuffle_index: []u32,

    pub fn deinit(self: *PreparedImage, allocator: Allocator) void {
        allocator.free(self.patches_bf16);
        allocator.free(self.pos_idx);
        allocator.free(self.pos_w);
        allocator.free(self.window_index);
        allocator.free(self.row_seg_window);
        allocator.free(self.row_seg_full);
        allocator.free(self.rope_pos_ids);
        allocator.free(self.shuffle_index);
        self.* = undefined;
    }
};

// Reuse `engines/qwen4/src/image_bridge.m` (already linked into `kiln` binary!)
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

pub const Decoded = struct {
    raw: KilnDecodedImage,

    pub fn rgb(self: *const Decoded) []const u8 {
        return self.raw.rgb.?[0 .. @as(usize, self.raw.width) * self.raw.height * 3];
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

pub const DataUrl = struct {
    mime: []const u8,
    payload: []const u8,
};

fn isSupportedMime(mime: []const u8) bool {
    const ok = [_][]const u8{ "image/png", "image/jpeg", "image/jpg", "image/pjpeg", "image/webp" };
    for (ok) |m| if (std.ascii.eqlIgnoreCase(mime, m)) return true;
    return false;
}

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

pub fn decodeBase64Alloc(allocator: Allocator, payload: []const u8) ![]u8 {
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
    const pad: usize = (4 - (n % 4)) % 4;
    if (pad == 3) return error.InvalidBase64;
    const padded = try allocator.alloc(u8, n + pad);
    defer allocator.free(padded);
    @memcpy(padded[0..n], clean[0..n]);
    @memset(padded[n..], '=');
    const out_len = std.base64.standard.Decoder.calcSizeForSlice(padded) catch return error.InvalidBase64;
    const out = try allocator.alloc(u8, out_len);
    errdefer allocator.free(out);
    std.base64.standard.Decoder.decode(out, padded) catch return error.InvalidBase64;
    return out;
}

/// Exact `transformers.models.muse_glimmer.image_processing_muse_glimmer.smart_resize`.
/// `grid_unit = patch_size * merge_size = 28`.
pub fn smartResize(height: u32, width: u32, max_tokens: u32) Error!Size {
    if (height == 0 or width == 0) return error.EmptyImage;
    const unit: f64 = @floatFromInt(VisionArch.patch_size * VisionArch.merge_size); // 28
    const hf: f64 = @floatFromInt(height);
    const wf: f64 = @floatFromInt(width);
    const max_t: f64 = @floatFromInt(@max(max_tokens, 1));

    var ideal_h = hf / unit;
    var ideal_w = wf / unit;
    const ratio = if (ideal_h > 0.0) ideal_w / ideal_h else 1.0;
    if (ideal_h * ideal_w > max_t) {
        ideal_h = @sqrt(max_t / ratio);
        ideal_w = ideal_h * ratio;
    }

    const hs = [2]i64{ @intFromFloat(@floor(ideal_h)), @intFromFloat(@ceil(ideal_h)) };
    const ws = [2]i64{ @intFromFloat(@floor(ideal_w)), @intFromFloat(@ceil(ideal_w)) };
    const target_aspect = hf / wf;

    var best_h: u32 = 0;
    var best_w: u32 = 0;
    var best_err: f64 = std.math.inf(f64);
    for (hs) |gh| {
        for (ws) |gw| {
            if (gh < 1 or gw < 1) continue;
            if (@as(u64, @intCast(gh)) * @as(u64, @intCast(gw)) > @as(u64, @max(max_tokens, 1))) continue;
            const err = @abs(@as(f64, @floatFromInt(gh)) / @as(f64, @floatFromInt(gw)) - target_aspect);
            if (err < best_err) {
                best_err = err;
                best_h = @intCast(gh);
                best_w = @intCast(gw);
            }
        }
    }
    if (best_h == 0 or best_w == 0) {
        best_h = @intFromFloat(@max(1.0, @round(ideal_h)));
        best_w = @intFromFloat(@max(1.0, @round(ideal_w)));
    }
    const u_int: u32 = VisionArch.patch_size * VisionArch.merge_size;
    return .{ .h = best_h * u_int, .w = best_w * u_int };
}

// ----------------------------------------------------------------------------
// Pillow LANCZOS separable resample (a = 3, 22-bit fixed-point)
// ----------------------------------------------------------------------------

const precision_bits: u5 = 22;

inline fn sinc(x_in: f64) f64 {
    if (x_in == 0.0) return 1.0;
    const px = x_in * std.math.pi;
    return @sin(px) / px;
}

fn lanczosFilter(x_in: f64) f64 {
    const x = @abs(x_in);
    if (x < 3.0) return sinc(x) * sinc(x / 3.0);
    return 0.0;
}

const Coeffs = struct {
    ksize: usize,
    bounds: []u32,
    kk: []i32,

    fn deinit(self: *Coeffs, allocator: Allocator) void {
        allocator.free(self.bounds);
        allocator.free(self.kk);
    }
};

fn precomputeLanczosCoeffs(allocator: Allocator, in_size: u32, out_size: u32) !Coeffs {
    const in1: f64 = @floatFromInt(in_size);
    const scale: f64 = in1 / @as(f64, @floatFromInt(out_size));
    const filterscale: f64 = if (scale < 1.0) 1.0 else scale;
    const support: f64 = 3.0 * filterscale;
    const ksize: usize = @as(usize, @intFromFloat(@ceil(support))) * 2 + 1;

    const bounds = try allocator.alloc(u32, @as(usize, out_size) * 2);
    errdefer allocator.free(bounds);
    const kk = try allocator.alloc(i32, @as(usize, out_size) * ksize);
    errdefer allocator.free(kk);
    const prekk = try allocator.alloc(f64, ksize);
    defer allocator.free(prekk);

    const in_size_i: i64 = in_size;
    const fixed_scale: f64 = @floatFromInt(@as(u64, 1) << precision_bits);
    const ss: f64 = 1.0 / filterscale;

    for (0..out_size) |xx| {
        const center: f64 = (@as(f64, @floatFromInt(xx)) + 0.5) * scale;
        var xmin: i64 = @intFromFloat(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        var xmax: i64 = @intFromFloat(center + support + 0.5);
        if (xmax > in_size_i) xmax = in_size_i;
        const count: usize = @intCast(@max(0, xmax - xmin));

        var ww: f64 = 0.0;
        for (0..count) |x| {
            const w = lanczosFilter((@as(f64, @floatFromInt(@as(i64, @intCast(x)) + xmin)) - center + 0.5) * ss);
            prekk[x] = w;
            ww += w;
        }
        const row_k = kk[xx * ksize .. (xx + 1) * ksize];
        @memset(row_k, 0);
        for (0..count) |x| {
            const norm_w = if (ww != 0.0) prekk[x] / ww else 0.0;
            const scaled = norm_w * fixed_scale;
            row_k[x] = if (scaled < 0.0) @intFromFloat(scaled - 0.5) else @intFromFloat(scaled + 0.5);
        }
        bounds[xx * 2 + 0] = @intCast(xmin);
        bounds[xx * 2 + 1] = @intCast(count);
    }

    return .{ .ksize = ksize, .bounds = bounds, .kk = kk };
}

inline fn clipU8(v: i64) u8 {
    const shifted = v >> precision_bits;
    if (shifted <= 0) return 0;
    if (shifted >= 255) return 255;
    return @intCast(shifted);
}

fn resizeRgb8Lanczos(allocator: Allocator, src: []const u8, src_h: u32, src_w: u32, dst_h: u32, dst_w: u32) ![]u8 {
    if (src_h == dst_h and src_w == dst_w) return allocator.dupe(u8, src);

    const half_round: i64 = @as(i64, 1) << (precision_bits - 1);
    var cx = try precomputeLanczosCoeffs(allocator, src_w, dst_w);
    defer cx.deinit(allocator);
    var cy = try precomputeLanczosCoeffs(allocator, src_h, dst_h);
    defer cy.deinit(allocator);

    const tmp = try allocator.alloc(u8, @as(usize, src_h) * dst_w * 3);
    defer allocator.free(tmp);

    // Horizontal pass
    for (0..src_h) |y| {
        const srow = src[y * src_w * 3 .. (y + 1) * src_w * 3];
        const trow = tmp[y * dst_w * 3 .. (y + 1) * dst_w * 3];
        for (0..dst_w) |x| {
            const xmin = cx.bounds[x * 2 + 0];
            const cnt = cx.bounds[x * 2 + 1];
            const k = cx.kk[x * cx.ksize .. x * cx.ksize + cnt];
            var s0: i64 = half_round;
            var s1: i64 = half_round;
            var s2: i64 = half_round;
            for (0..cnt) |j| {
                const px = (xmin + j) * 3;
                const kv: i64 = k[j];
                s0 += @as(i64, srow[px + 0]) * kv;
                s1 += @as(i64, srow[px + 1]) * kv;
                s2 += @as(i64, srow[px + 2]) * kv;
            }
            trow[x * 3 + 0] = clipU8(s0);
            trow[x * 3 + 1] = clipU8(s1);
            trow[x * 3 + 2] = clipU8(s2);
        }
    }

    // Vertical pass
    const dst = try allocator.alloc(u8, @as(usize, dst_h) * dst_w * 3);
    errdefer allocator.free(dst);
    for (0..dst_h) |y| {
        const ymin = cy.bounds[y * 2 + 0];
        const cnt = cy.bounds[y * 2 + 1];
        const k = cy.kk[y * cy.ksize .. y * cy.ksize + cnt];
        const drow = dst[y * dst_w * 3 .. (y + 1) * dst_w * 3];
        for (0..dst_w) |x| {
            var s0: i64 = half_round;
            var s1: i64 = half_round;
            var s2: i64 = half_round;
            for (0..cnt) |j| {
                const px = ((ymin + j) * dst_w + x) * 3;
                const kv: i64 = k[j];
                s0 += @as(i64, tmp[px + 0]) * kv;
                s1 += @as(i64, tmp[px + 1]) * kv;
                s2 += @as(i64, tmp[px + 2]) * kv;
            }
            drow[x * 3 + 0] = clipU8(s0);
            drow[x * 3 + 1] = clipU8(s1);
            drow[x * 3 + 2] = clipU8(s2);
        }
    }
    return dst;
}

/// Full processor-exact preprocessing for one RGB8 image.
pub fn prepareRgb8(
    allocator: Allocator,
    rgb: []const u8,
    height: u32,
    width: u32,
    digest: [32]u8,
    max_tokens: u32,
    use_ij_pos_encoding: bool,
) !PreparedImage {
    const sz = try smartResize(height, width, max_tokens);
    const resized = try resizeRgb8Lanczos(allocator, rgb, height, width, sz.h, sz.w);
    defer allocator.free(resized);

    const ps: u32 = VisionArch.patch_size; // 14
    const tp: u32 = VisionArch.patch_temporal; // 2
    const grid = Grid{ .grid_h = sz.h / ps, .grid_w = sz.w / ps };
    const n_patches: usize = grid.nPatches();
    const pdim: usize = VisionArch.patch_dim; // 2 * 3 * 14 * 14 = 1176
    const plane_elems: usize = 3 * @as(usize, ps) * ps; // 588

    // 1. Patchify in `(temporal, channel, ph, pw)` order, normalized with mean=0.5 std=0.5 -> `2*x/255 - 1`.
    const patches_bf16 = try allocator.alloc(u16, n_patches * pdim);
    errdefer allocator.free(patches_bf16);

    for (0..grid.grid_h) |gh| {
        for (0..grid.grid_w) |gw| {
            const p_idx = gh * grid.grid_w + gw;
            const dst = patches_bf16[p_idx * pdim .. (p_idx + 1) * pdim];
            for (0..3) |ch| {
                for (0..ps) |py| {
                    const img_y = gh * ps + py;
                    for (0..ps) |px| {
                        const img_x = gw * ps + px;
                        const pix: f32 = @floatFromInt(resized[(img_y * sz.w + img_x) * 3 + ch]);
                        const norm: f32 = (pix * (1.0 / 255.0) - 0.5) * 2.0;
                        const bf = gemm.f32ToBf16(norm);
                        const local_off = (ch * ps + py) * ps + px;
                        for (0..tp) |t| {
                            dst[t * plane_elems + local_off] = bf;
                        }
                    }
                }
            }
        }
    }

    // 2. Bilinear position-embedding interpolation (`align_corners=False`, `padding="zeros"`).
    // Muse Glimmer 1.5 (`use_ij_pos_encoding=true`) uses `(grid_h, grid_w)`; 1.0 swaps `(grid_w, grid_h)`.
    const pos_idx = try allocator.alloc([4]u32, n_patches);
    errdefer allocator.free(pos_idx);
    const pos_w = try allocator.alloc([4]f32, n_patches);
    errdefer allocator.free(pos_w);

    const side_i: i32 = @intCast(VisionArch.pos_emb_height); // 32
    const side_f: f32 = @floatFromInt(side_i);
    const eff_h: u32 = if (use_ij_pos_encoding) grid.grid_h else grid.grid_w;
    const eff_w: u32 = if (use_ij_pos_encoding) grid.grid_w else grid.grid_h;

    for (0..eff_h) |ih| {
        const hg: f32 = (@as(f32, @floatFromInt(ih)) + 0.5) * (side_f / @as(f32, @floatFromInt(eff_h))) - 0.5;
        const hf_i: i32 = @intFromFloat(@floor(hg));
        const hc_i: i32 = hf_i + 1;
        const hfrac: f32 = hg - @as(f32, @floatFromInt(hf_i));
        const hf_valid = (hf_i >= 0 and hf_i < side_i);
        const hc_valid = (hc_i >= 0 and hc_i < side_i);
        const hf_c: u32 = @intCast(std.math.clamp(hf_i, 0, side_i - 1));
        const hc_c: u32 = @intCast(std.math.clamp(hc_i, 0, side_i - 1));

        for (0..eff_w) |iw| {
            const wg: f32 = (@as(f32, @floatFromInt(iw)) + 0.5) * (side_f / @as(f32, @floatFromInt(eff_w))) - 0.5;
            const wf_i: i32 = @intFromFloat(@floor(wg));
            const wc_i: i32 = wf_i + 1;
            const wfrac: f32 = wg - @as(f32, @floatFromInt(wf_i));
            const wf_valid = (wf_i >= 0 and wf_i < side_i);
            const wc_valid = (wc_i >= 0 and wc_i < side_i);
            const wf_c: u32 = @intCast(std.math.clamp(wf_i, 0, side_i - 1));
            const wc_c: u32 = @intCast(std.math.clamp(wc_i, 0, side_i - 1));

            const row = ih * eff_w + iw;
            const su: u32 = @intCast(side_i);
            pos_idx[row] = .{
                hf_c * su + wf_c,
                hf_c * su + wc_c,
                hc_c * su + wf_c,
                hc_c * su + wc_c,
            };
            pos_w[row] = .{
                if (hf_valid and wf_valid) (1.0 - hfrac) * (1.0 - wfrac) else 0.0,
                if (hf_valid and wc_valid) (1.0 - hfrac) * wfrac else 0.0,
                if (hc_valid and wf_valid) hfrac * (1.0 - wfrac) else 0.0,
                if (hc_valid and wc_valid) hfrac * wfrac else 0.0,
            };
        }
    }

    // 3. Window index & per-row segment bounds (`window_patches = 32`, `spatial_merge_size = 1`).
    const window_index = try allocator.alloc(u32, n_patches);
    errdefer allocator.free(window_index);
    const row_seg_window = try allocator.alloc([2]u32, n_patches);
    errdefer allocator.free(row_seg_window);
    const row_seg_full = try allocator.alloc([2]u32, n_patches);
    errdefer allocator.free(row_seg_full);
    const rope_pos_ids = try allocator.alloc([2]f32, n_patches);
    errdefer allocator.free(rope_pos_ids);

    const win_p: u32 = VisionArch.window_patches; // 32
    const n_win_h = (grid.grid_h + win_p - 1) / win_p;
    const n_win_w = (grid.grid_w + win_p - 1) / win_p;
    var cursor: u32 = 0;
    for (0..n_win_h) |wh| {
        const h0 = wh * win_p;
        const h1 = @min(h0 + win_p, grid.grid_h);
        for (0..n_win_w) |ww| {
            const w0 = ww * win_p;
            const w1 = @min(w0 + win_p, grid.grid_w);
            const seg_start = cursor;
            for (h0..h1) |r| {
                for (w0..w1) |c_col| {
                    window_index[cursor] = @intCast(r * grid.grid_w + c_col);
                    // `modeling_muse_glimmer.py:841`: `position_ids = position_ids.flip(-1) + 1` -> (col+1, row+1)
                    rope_pos_ids[cursor] = .{ @floatFromInt(c_col + 1), @floatFromInt(r + 1) };
                    cursor += 1;
                }
            }
            const seg_end = cursor;
            for (seg_start..seg_end) |idx| {
                row_seg_window[idx] = .{ seg_start, seg_end };
            }
        }
    }
    std.debug.assert(cursor == n_patches);
    for (0..n_patches) |i| {
        row_seg_full[i] = .{ 0, @intCast(n_patches) };
    }

    // 4. 2x2 pixel_shuffle gather index (`get_vision_pixel_shuffle_index`, `merge_size = 2`).
    const shuffle_index = try allocator.alloc(u32, n_patches);
    errdefer allocator.free(shuffle_index);
    const mh = grid.grid_h / VisionArch.merge_size;
    const mw = grid.grid_w / VisionArch.merge_size;
    var s_cur: usize = 0;
    for (0..mh) |by| {
        for (0..mw) |bx| {
            for (0..VisionArch.merge_size) |dy| {
                for (0..VisionArch.merge_size) |dx| {
                    const r = by * VisionArch.merge_size + dy;
                    const c_col = bx * VisionArch.merge_size + dx;
                    shuffle_index[s_cur] = @intCast(r * grid.grid_w + c_col);
                    s_cur += 1;
                }
            }
        }
    }

    return .{
        .grid = grid,
        .digest = digest,
        .width = width,
        .height = height,
        .patches_bf16 = patches_bf16,
        .pos_idx = pos_idx,
        .pos_w = pos_w,
        .window_index = window_index,
        .row_seg_window = row_seg_window,
        .row_seg_full = row_seg_full,
        .rope_pos_ids = rope_pos_ids,
        .shuffle_index = shuffle_index,
    };
}

pub fn prepareFromDataUrl(
    allocator: Allocator,
    url: []const u8,
    max_tokens: u32,
    use_ij_pos_encoding: bool,
) !PreparedImage {
    const du = try parseDataUrl(url);
    const img_bytes = try decodeBase64Alloc(allocator, du.payload);
    defer allocator.free(img_bytes);

    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(img_bytes, &digest, .{});

    var dec = try decodeRgb8(img_bytes);
    defer dec.deinit();

    return prepareRgb8(allocator, dec.rgb(), dec.raw.height, dec.raw.width, digest, max_tokens, use_ij_pos_encoding);
}

/// Deterministic prefix-cache key token derived from image BLAKE3 digest + position index.
pub fn imageKeyToken(digest: [32]u8, token_idx: u32) u32 {
    const h0 = std.mem.readInt(u32, digest[0..4], .little);
    const h1 = std.mem.readInt(u32, digest[4..8], .little);
    const mixed = (h0 ^ (token_idx *% 0x9E3779B1)) +% h1;
    return key_token_base | (mixed & 0x7FFF_FFFF);
}

test "smartResize preserves aspect ratio under token cap" {
    const s1 = try smartResize(1024, 1024, 4096);
    try std.testing.expectEqual(@as(u32, 0), s1.h % 28);
    try std.testing.expectEqual(@as(u32, 0), s1.w % 28);
    try std.testing.expectEqual(s1.h, s1.w);

    const s2 = try smartResize(2000, 1000, 256);
    try std.testing.expect((s2.h / 28) * (s2.w / 28) <= 256);
    try std.testing.expect(s2.h > s2.w);
}
