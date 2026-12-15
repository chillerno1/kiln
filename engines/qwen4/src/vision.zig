//! Qwen4 vision tower host driver (Qwen3-VL style ViT: 27 blocks, hidden 1152, 16 heads x 72,
//! 2x2 patch merger -> 2048). BF16 weights are loaded lazily into one shared Metal buffer on the
//! first image request, so text-only serving allocates nothing. Each image is encoded with its
//! own command buffer on the engine thread (single encoder per CB):
//!
//!   patch GEMM -> q4v_patch_finish (bias + bilinear pos-embed)
//!   27 x [ LN1 -> qkv GEMM -> q4v_rope_split (2-D RoPE) -> q4v_attn_nax -> proj GEMM
//!          -> add + LN2 -> fc1 GEMM -> GELU(tanh) -> fc2 GEMM -> add + next LN ]
//!   merger: LN -> view [N/4, 4608] -> fc1 GEMM -> GELU(erf) -> fc2 GEMM -> [N/4, 2048]
//!
//! Dense projections use the shared `kiln_gemm_bf16_nax` NAX GEMM with the bias folded in
//! before the single bf16 rounding (MLX `addmm`).
const std = @import("std");
const metal = @import("metal.zig");
const safetensors = @import("safetensors.zig");
const vp = @import("vision_preproc.zig");

pub const hidden: u32 = 1152;
pub const num_heads: u32 = 16;
pub const head_dim: u32 = 72;
pub const head_pad: u32 = 96;
pub const mlp_dim: u32 = 4304;
pub const depth: u32 = 27;
pub const merge_dim: u32 = hidden * vp.merge_size * vp.merge_size; // 4608
pub const out_hidden: u32 = 2048;
pub const pos_rows: u32 = vp.pos_side * vp.pos_side; // 2304
pub const ln_eps: f32 = 1e-6;
pub const rope_theta: f32 = 10000.0;
pub const attn_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, head_dim)));

/// Scratch bf16 elements per patch: x, y, t (3 x 1152) + region A (qkv 3456 | q, k, v 3 x 1536 | attn 1152).
const region_a_per_patch: usize = 3 * hidden + 3 * num_heads * head_pad + hidden; // 9216
const scratch_elems_per_patch: usize = 3 * hidden + region_a_per_patch;
const buf_align: usize = 256;

pub const Error = error{
    VisionWeightsNotFound,
    UnsupportedVisionConfig,
    VisionKernelMissing,
    VisionAllocFailed,
    VisionImageTooLarge,
    VisionEncodeFailed,
};

pub const prefixes = [_][]const u8{ "vision_tower.", "model.visual.", "visual.", "model.vision_tower." };

fn alignUp(x: usize, a: usize) usize {
    return (x + a - 1) / a * a;
}

pub const Kernels = struct {
    gemm: c_int,
    patch_finish: c_int,
    add_ln: c_int,
    rope_split: c_int,
    attn: c_int,
    gelu: c_int,

    pub fn load(ctx: *metal.Q4MetalCtx) !Kernels {
        const req = struct {
            fn go(c: *metal.Q4MetalCtx, name: [:0]const u8) !c_int {
                const id = metal.q4_metal_get_kernel(c, name.ptr);
                if (id < 0) return error.VisionKernelMissing;
                return id;
            }
        }.go;
        const k = Kernels{
            .gemm = try req(ctx, "kiln_gemm_bf16_nax"),
            .patch_finish = try req(ctx, "q4v_patch_finish"),
            .add_ln = try req(ctx, "q4v_add_layernorm"),
            .rope_split = try req(ctx, "q4v_rope_split"),
            .attn = try req(ctx, "q4v_attn_nax"),
            .gelu = try req(ctx, "q4v_gelu"),
        };
        _ = try metal.checkPipelineGate(ctx, k.gemm, 128, 32_768);
        _ = try metal.checkPipelineGate(ctx, k.patch_finish, 128, 0);
        _ = try metal.checkPipelineGate(ctx, k.add_ln, 256, 1024);
        _ = try metal.checkPipelineGate(ctx, k.rope_split, head_pad, 0);
        _ = try metal.checkPipelineGate(ctx, k.attn, 64, 32_768);
        _ = try metal.checkPipelineGate(ctx, k.gelu, 256, 0);
        return k;
    }
};

pub const BlockWeights = struct {
    norm1_w: usize = 0,
    norm1_b: usize = 0,
    qkv_w: usize = 0,
    qkv_b: usize = 0,
    proj_w: usize = 0,
    proj_b: usize = 0,
    norm2_w: usize = 0,
    norm2_b: usize = 0,
    fc1_w: usize = 0,
    fc1_b: usize = 0,
    fc2_w: usize = 0,
    fc2_b: usize = 0,
};

/// Byte offsets of every vision tensor inside the shared weight buffer.
pub const Layout = struct {
    patch_w: usize = 0,
    patch_b: usize = 0,
    pos: usize = 0,
    blocks: [depth]BlockWeights = @splat(.{}),
    m_norm_w: usize = 0,
    m_norm_b: usize = 0,
    m_fc1_w: usize = 0,
    m_fc1_b: usize = 0,
    m_fc2_w: usize = 0,
    m_fc2_b: usize = 0,
    total: usize = 0,
};

const PatchLayout = enum { mlx, torch };

const Planned = struct {
    info: *const safetensors.TensorInfo,
    off: usize,
    patch_layout: ?PatchLayout = null,
};

const Planner = struct {
    st: *const safetensors.SafetensorSet,
    prefix: []const u8,
    list: std.ArrayList(Planned) = .empty,
    cursor: usize = 0,

    fn add(self: *Planner, alloc: std.mem.Allocator, comptime fmt: []const u8, args: anytype, shape: []const usize) !usize {
        var name_buf: [256]u8 = undefined;
        const suffix = try std.fmt.bufPrint(&name_buf, fmt, args);
        var full_buf: [320]u8 = undefined;
        const full = try std.fmt.bufPrint(&full_buf, "{s}{s}", .{ self.prefix, suffix });
        const info = self.st.require(full, .BF16, shape) catch |err| {
            std.log.err("qwen4 vision: tensor {s}: {s}", .{ full, @errorName(err) });
            return err;
        };
        const off = self.cursor;
        self.cursor = alignUp(off + info.byte_len, buf_align);
        try self.list.append(alloc, .{ .info = info, .off = off });
        return off;
    }
};

pub fn detectPrefix(st: *const safetensors.SafetensorSet) ?[]const u8 {
    for (prefixes) |p| {
        var buf: [96]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "{s}pos_embed.weight", .{p}) catch continue;
        if (st.get(name) != null) return p;
    }
    return null;
}

/// Validates `vision_config` in `<dir>/config.json` (when present) against the compiled tower.
pub fn checkConfig(allocator: std.mem.Allocator, model_path: []const u8) !void {
    if (std.mem.endsWith(u8, model_path, ".safetensors") or std.mem.endsWith(u8, model_path, ".json")) return;
    var path_buf: [4096]u8 = undefined;
    const cfg_path = std.fmt.bufPrint(&path_buf, "{s}/config.json", .{std.mem.trimEnd(u8, model_path, "/")}) catch return error.UnsupportedVisionConfig;
    if (!safetensors.fileExists(cfg_path)) return;
    const bytes = try safetensors.readEntireFileAlloc(allocator, cfg_path);
    defer allocator.free(bytes);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch return error.UnsupportedVisionConfig;
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedVisionConfig;
    const vc = parsed.value.object.get("vision_config") orelse return;
    if (vc != .object) return error.UnsupportedVisionConfig;
    const Expect = struct { key: []const u8, val: i64 };
    const expects = [_]Expect{
        .{ .key = "depth", .val = depth },
        .{ .key = "hidden_size", .val = hidden },
        .{ .key = "num_heads", .val = num_heads },
        .{ .key = "intermediate_size", .val = mlp_dim },
        .{ .key = "out_hidden_size", .val = out_hidden },
        .{ .key = "patch_size", .val = vp.patch_size },
        .{ .key = "spatial_merge_size", .val = vp.merge_size },
        .{ .key = "temporal_patch_size", .val = vp.temporal_patch_size },
        .{ .key = "num_position_embeddings", .val = pos_rows },
    };
    for (expects) |e| {
        const v = vc.object.get(e.key) orelse continue;
        if (v != .integer or v.integer != e.val) {
            std.log.err("qwen4 vision: unsupported vision_config.{s}", .{e.key});
            return error.UnsupportedVisionConfig;
        }
    }
    if (vc.object.get("hidden_act")) |act| {
        if (act != .string or !std.mem.eql(u8, act.string, "gelu_pytorch_tanh")) return error.UnsupportedVisionConfig;
    }
    if (vc.object.get("deepstack_visual_indexes")) |ds| {
        if (ds == .array and ds.array.items.len != 0) {
            std.log.err("qwen4 vision: DeepStack visual indexes are not supported", .{});
            return error.UnsupportedVisionConfig;
        }
    }
}

/// UMA bytes a loaded tower holds: weights, scratch for one `max_tokens` image, and
/// embedding rows for `2 * max_tokens` image tokens per request (larger requests grow it).
pub fn reserveBytes(max_tokens: u32) u64 {
    const patches = alignUp(@as(usize, max_tokens) * vp.merge_size * vp.merge_size, 256);
    const emb_rows = alignUp(@as(usize, max_tokens) * 2, 1024);
    return @as(u64, Tower.weightBytes()) + scratchBytes(patches) + emb_rows * out_hidden * 2;
}

/// Resolves a `--vision-model` setting: null/`off` disables vision, `auto` uses the text
/// checkpoint when it carries a tower, and any other value must be a directory with one.
pub fn resolveDir(allocator: std.mem.Allocator, setting: ?[]const u8, model_dir: []const u8) !?[]const u8 {
    const s = setting orelse return null;
    if (s.len == 0 or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return null;
    if (std.mem.eql(u8, s, "auto")) {
        if (probe(allocator, model_dir)) return model_dir;
        std.log.warn("qwen4 vision: checkpoint has no vision tower; image input disabled", .{});
        return null;
    }
    if (!probe(allocator, s)) {
        std.log.err("qwen4 vision: no complete vision tower under --vision-model", .{});
        return error.VisionWeightsNotFound;
    }
    return s;
}

/// True when `model_path` carries a complete vision tower (headers only; no weight bytes read).
pub fn probe(allocator: std.mem.Allocator, model_path: []const u8) bool {
    var st = safetensors.SafetensorSet.openModelDir(allocator, model_path, false) catch return false;
    defer st.deinit();
    const prefix = detectPrefix(&st) orelse return false;
    var planner = Planner{ .st = &st, .prefix = prefix };
    defer planner.list.deinit(allocator);
    var layout: Layout = .{};
    planLayout(allocator, &planner, &layout) catch return false;
    return true;
}

fn planLayout(alloc: std.mem.Allocator, pl: *Planner, lay: *Layout) !void {
    // Patch-embed Conv3d weight: MLX layout [o, t, h, w, c] or PyTorch [o, c, t, h, w].
    {
        var name_buf: [128]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "{s}patch_embed.proj.weight", .{pl.prefix});
        const info = pl.st.get(name) orelse return error.VisionWeightsNotFound;
        const mlx_shape = [_]usize{ hidden, vp.temporal_patch_size, vp.patch_size, vp.patch_size, vp.channels };
        const torch_shape = [_]usize{ hidden, vp.channels, vp.temporal_patch_size, vp.patch_size, vp.patch_size };
        const layout_kind: PatchLayout = if (info.check(.BF16, &mlx_shape)) |_| .mlx else |_| blk: {
            try info.check(.BF16, &torch_shape);
            break :blk .torch;
        };
        lay.patch_w = pl.cursor;
        pl.cursor = alignUp(pl.cursor + info.byte_len, buf_align);
        try pl.list.append(alloc, .{ .info = info, .off = lay.patch_w, .patch_layout = layout_kind });
    }
    lay.patch_b = try pl.add(alloc, "patch_embed.proj.bias", .{}, &.{hidden});
    lay.pos = try pl.add(alloc, "pos_embed.weight", .{}, &.{ pos_rows, hidden });
    for (&lay.blocks, 0..) |*b, i| {
        b.norm1_w = try pl.add(alloc, "blocks.{d}.norm1.weight", .{i}, &.{hidden});
        b.norm1_b = try pl.add(alloc, "blocks.{d}.norm1.bias", .{i}, &.{hidden});
        b.qkv_w = try pl.add(alloc, "blocks.{d}.attn.qkv.weight", .{i}, &.{ 3 * hidden, hidden });
        b.qkv_b = try pl.add(alloc, "blocks.{d}.attn.qkv.bias", .{i}, &.{3 * hidden});
        b.proj_w = try pl.add(alloc, "blocks.{d}.attn.proj.weight", .{i}, &.{ hidden, hidden });
        b.proj_b = try pl.add(alloc, "blocks.{d}.attn.proj.bias", .{i}, &.{hidden});
        b.norm2_w = try pl.add(alloc, "blocks.{d}.norm2.weight", .{i}, &.{hidden});
        b.norm2_b = try pl.add(alloc, "blocks.{d}.norm2.bias", .{i}, &.{hidden});
        b.fc1_w = try pl.add(alloc, "blocks.{d}.mlp.linear_fc1.weight", .{i}, &.{ mlp_dim, hidden });
        b.fc1_b = try pl.add(alloc, "blocks.{d}.mlp.linear_fc1.bias", .{i}, &.{mlp_dim});
        b.fc2_w = try pl.add(alloc, "blocks.{d}.mlp.linear_fc2.weight", .{i}, &.{ hidden, mlp_dim });
        b.fc2_b = try pl.add(alloc, "blocks.{d}.mlp.linear_fc2.bias", .{i}, &.{hidden});
    }
    lay.m_norm_w = try pl.add(alloc, "merger.norm.weight", .{}, &.{hidden});
    lay.m_norm_b = try pl.add(alloc, "merger.norm.bias", .{}, &.{hidden});
    lay.m_fc1_w = try pl.add(alloc, "merger.linear_fc1.weight", .{}, &.{ merge_dim, merge_dim });
    lay.m_fc1_b = try pl.add(alloc, "merger.linear_fc1.bias", .{}, &.{merge_dim});
    lay.m_fc2_w = try pl.add(alloc, "merger.linear_fc2.weight", .{}, &.{ out_hidden, merge_dim });
    lay.m_fc2_b = try pl.add(alloc, "merger.linear_fc2.bias", .{}, &.{out_hidden});
    lay.total = pl.cursor;
}

/// PyTorch Conv3d `[o, c, t, h, w]` -> MLX `[o, t, h, w, c]` (matches the patch row layout).
fn transposeTorchPatch(src: []const u16, dst: []u16) void {
    const T = vp.temporal_patch_size;
    const P = vp.patch_size;
    const C = vp.channels;
    const per_o: usize = vp.patch_dim;
    for (0..hidden) |o| {
        const s = src[o * per_o ..][0..per_o];
        const d = dst[o * per_o ..][0..per_o];
        for (0..C) |ci| for (0..T) |ti| for (0..P) |hi| for (0..P) |wi| {
            d[((ti * P + hi) * P + wi) * C + ci] = s[((ci * T + ti) * P + hi) * P + wi];
        };
    }
}

pub const EncodeStats = struct {
    n_patches: u32,
    n_tokens: u32,
    gpu_ms: f64,
};

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const Tower = struct {
    allocator: std.mem.Allocator,
    ctx: *metal.Q4MetalCtx,
    model_path: []u8,
    k: Kernels,
    layout: Layout = .{},
    weights: ?*metal.Q4MetalBuf = null,
    load_ms: f64 = 0,
    scratch: ?*metal.Q4MetalBuf = null,
    scratch_patches: u32 = 0,
    /// Concatenated `[rows, 2048]` bf16 embeddings for the request being admitted.
    emb: ?*metal.Q4MetalBuf = null,
    emb_rows: u32 = 0,

    /// Resolves kernels and pipeline gates; weights stay on disk until `ensureLoaded`.
    pub fn init(allocator: std.mem.Allocator, ctx: *metal.Q4MetalCtx, model_path: []const u8) !Tower {
        try checkConfig(allocator, model_path);
        const k = try Kernels.load(ctx);
        const owned = try allocator.dupe(u8, model_path);
        return .{ .allocator = allocator, .ctx = ctx, .model_path = owned, .k = k };
    }

    pub fn deinit(self: *Tower) void {
        if (self.weights) |b| metal.q4_metal_buf_free(b);
        if (self.scratch) |b| metal.q4_metal_buf_free(b);
        if (self.emb) |b| metal.q4_metal_buf_free(b);
        self.allocator.free(self.model_path);
        self.* = undefined;
    }

    pub fn isLoaded(self: *const Tower) bool {
        return self.weights != null;
    }

    pub fn weightBytes() usize {
        return @as(usize, 892) << 20;
    }

    /// Reads all vision tensors into one shared Metal buffer (idempotent).
    pub fn ensureLoaded(self: *Tower) !void {
        if (self.weights != null) return;
        const t0 = monotonicNs();
        var st = try safetensors.SafetensorSet.openModelDir(self.allocator, self.model_path, false);
        defer st.deinit();
        const prefix = detectPrefix(&st) orelse return error.VisionWeightsNotFound;
        var planner = Planner{ .st = &st, .prefix = prefix };
        defer planner.list.deinit(self.allocator);
        var layout: Layout = .{};
        try planLayout(self.allocator, &planner, &layout);

        const buf = metal.q4_metal_alloc_shared(self.ctx, layout.total) orelse return error.VisionAllocFailed;
        errdefer metal.q4_metal_buf_free(buf);
        const base: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(buf) orelse return error.VisionAllocFailed);
        for (planner.list.items) |p| {
            const dst = base[p.off..][0..p.info.byte_len];
            if (p.patch_layout == .torch) {
                const tmp = try self.allocator.alloc(u8, p.info.byte_len);
                defer self.allocator.free(tmp);
                try st.readTensor(p.info, tmp);
                const src16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, tmp));
                const dst16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, dst));
                transposeTorchPatch(src16, dst16);
            } else {
                try st.readTensor(p.info, dst);
            }
        }
        self.layout = layout;
        self.weights = buf;
        self.load_ms = @as(f64, @floatFromInt(monotonicNs() - t0)) / 1e6;
        std.log.info("qwen4 vision: loaded {d} tensors ({d:.1} MiB) in {d:.0} ms", .{
            planner.list.items.len,
            @as(f64, @floatFromInt(layout.total)) / (1024.0 * 1024.0),
            self.load_ms,
        });
    }

    fn ensureScratch(self: *Tower, n_patches: u32) !void {
        if (self.scratch != null and self.scratch_patches >= n_patches) return;
        const want = alignUp(n_patches, 256);
        const bytes = scratchBytes(want);
        const buf = metal.q4_metal_alloc_shared(self.ctx, bytes) orelse return error.VisionAllocFailed;
        if (self.scratch) |old| metal.q4_metal_buf_free(old);
        self.scratch = buf;
        self.scratch_patches = @intCast(want);
    }

    /// Grows the embedding buffer to at least `rows` x 2048 bf16 (contents are not preserved).
    pub fn reserveEmbeddings(self: *Tower, rows: u32) !void {
        if (self.emb != null and self.emb_rows >= rows) return;
        const want: u32 = @intCast(alignUp(@max(rows, 1), 1024));
        const buf = metal.q4_metal_alloc_shared(self.ctx, @as(usize, want) * out_hidden * 2) orelse return error.VisionAllocFailed;
        if (self.emb) |old| metal.q4_metal_buf_free(old);
        self.emb = buf;
        self.emb_rows = want;
    }

    pub fn embeddingRows(self: *const Tower, row: u32, count: u32) []const u16 {
        const base: [*]const u16 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(self.emb.?).?));
        return base[@as(usize, row) * out_hidden ..][0 .. @as(usize, count) * out_hidden];
    }

    /// Encodes one preprocessed image into embedding rows `[emb_row, emb_row + n_tokens)`.
    /// Requires `ensureLoaded` and `reserveEmbeddings(emb_row + n_tokens)`.
    pub fn encode(self: *Tower, img: *const vp.Prepared, emb_row: u32) !EncodeStats {
        const wbuf = self.weights orelse return error.VisionWeightsNotFound;
        const grid = img.grid;
        const n = grid.nPatches();
        const n_tok = grid.nTokens();
        if (n == 0 or n % 4 != 0) return error.VisionEncodeFailed;
        if (self.emb == null or emb_row + n_tok > self.emb_rows) return error.VisionEncodeFailed;
        try self.ensureScratch(n);
        const sbuf = self.scratch.?;
        const sc = scratchOffsets(self.scratch_patches);

        // Upload pixels (region A) and bilinear position tables.
        const sbase: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(sbuf).?);
        @memcpy(sbase[sc.a..][0 .. img.pixels.len * 2], std.mem.sliceAsBytes(img.pixels));
        const pidx: [*]u32 = @ptrCast(@alignCast(sbase + sc.pos_idx));
        @memcpy(pidx[0 .. @as(usize, n) * 4], img.pos.idx);
        const pw: [*]u16 = @ptrCast(@alignCast(sbase + sc.pos_w));
        @memcpy(pw[0 .. @as(usize, n) * 4], img.pos.weights);

        const ctx = self.ctx;
        const L = &self.layout;
        const N: usize = n;
        const off_q = sc.a + N * 3 * hidden * 2;
        const off_k = off_q + N * num_heads * head_pad * 2;
        const off_v = off_k + N * num_heads * head_pad * 2;
        const off_attn = off_v + N * num_heads * head_pad * 2;

        metal.q4_metal_begin(ctx, 0);
        // Patch embed: [N, 1536] x [1152, 1536]^T -> t (bias added in q4v_patch_finish).
        self.gemm(sbuf, sc.a, wbuf, L.patch_w, sbuf, sc.t, null, 0, n, hidden, vp.patch_dim);
        {
            metal.q4_metal_set_buf(ctx, sbuf, sc.t, 0);
            metal.q4_metal_set_buf(ctx, wbuf, L.patch_b, 1);
            metal.q4_metal_set_buf(ctx, wbuf, L.pos, 2);
            metal.q4_metal_set_buf(ctx, sbuf, sc.pos_idx, 3);
            metal.q4_metal_set_buf(ctx, sbuf, sc.pos_w, 4);
            metal.q4_metal_set_buf(ctx, sbuf, sc.x, 5);
            const p = metal.Q4VisPatchParams{ .n_patches = n, .hidden = hidden };
            metal.q4_metal_set_bytes(ctx, &p, @sizeOf(@TypeOf(p)), 6);
            metal.q4_metal_dispatch_threadgroups(ctx, self.k.patch_finish, n, 1, 1, 128, 1, 1);
        }
        self.layerNorm(sbuf, sc, wbuf, L.blocks[0].norm1_w, L.blocks[0].norm1_b, n, false);

        for (L.blocks, 0..) |b, bi| {
            // Attention branch.
            self.gemm(sbuf, sc.y, wbuf, b.qkv_w, sbuf, sc.a, wbuf, b.qkv_b, n, 3 * hidden, hidden);
            {
                metal.q4_metal_set_buf(ctx, sbuf, sc.a, 0);
                metal.q4_metal_set_buf(ctx, sbuf, off_q, 1);
                metal.q4_metal_set_buf(ctx, sbuf, off_k, 2);
                metal.q4_metal_set_buf(ctx, sbuf, off_v, 3);
                const p = metal.Q4VisRopeParams{
                    .n_patches = n,
                    .n_heads = num_heads,
                    .head_dim = head_dim,
                    .pad_dim = head_pad,
                    .grid_w = grid.grid_w,
                    .theta = rope_theta,
                };
                metal.q4_metal_set_bytes(ctx, &p, @sizeOf(@TypeOf(p)), 4);
                metal.q4_metal_dispatch_threadgroups(ctx, self.k.rope_split, n, num_heads, 1, head_pad, 1, 1);
            }
            {
                metal.q4_metal_set_buf(ctx, sbuf, off_q, 0);
                metal.q4_metal_set_buf(ctx, sbuf, off_k, 1);
                metal.q4_metal_set_buf(ctx, sbuf, off_v, 2);
                metal.q4_metal_set_buf(ctx, sbuf, off_attn, 3);
                const p = metal.Q4VisAttnParams{
                    .n_tokens = n,
                    .n_heads = num_heads,
                    .head_dim = head_dim,
                    .pad_dim = head_pad,
                    .scale = attn_scale,
                };
                metal.q4_metal_set_bytes(ctx, &p, @sizeOf(@TypeOf(p)), 4);
                metal.q4_metal_dispatch_threadgroups(ctx, self.k.attn, (n + 31) / 32, num_heads, 1, 64, 1, 1);
            }
            self.gemm(sbuf, off_attn, wbuf, b.proj_w, sbuf, sc.t, wbuf, b.proj_b, n, hidden, hidden);
            self.layerNorm(sbuf, sc, wbuf, b.norm2_w, b.norm2_b, n, true);
            // MLP branch.
            self.gemm(sbuf, sc.y, wbuf, b.fc1_w, sbuf, sc.a, wbuf, b.fc1_b, n, mlp_dim, hidden);
            self.gelu(sbuf, sc.a, n * mlp_dim, 0);
            self.gemm(sbuf, sc.a, wbuf, b.fc2_w, sbuf, sc.t, wbuf, b.fc2_b, n, hidden, mlp_dim);
            if (bi + 1 < depth) {
                const nb = L.blocks[bi + 1];
                self.layerNorm(sbuf, sc, wbuf, nb.norm1_w, nb.norm1_b, n, true);
            } else {
                self.layerNorm(sbuf, sc, wbuf, L.m_norm_w, L.m_norm_b, n, true);
            }
        }

        // Merger: y viewed as [N/4, 4608].
        const m_rows = n_tok;
        self.gemm(sbuf, sc.y, wbuf, L.m_fc1_w, sbuf, sc.a, wbuf, L.m_fc1_b, m_rows, merge_dim, merge_dim);
        self.gelu(sbuf, sc.a, m_rows * merge_dim, 1);
        const emb_off = @as(usize, emb_row) * out_hidden * 2;
        self.gemm(sbuf, sc.a, wbuf, L.m_fc2_w, self.emb.?, emb_off, wbuf, L.m_fc2_b, m_rows, out_hidden, merge_dim);
        const ms = metal.q4_metal_commit_wait(ctx);
        if (ms < 0) return error.VisionEncodeFailed;
        return .{ .n_patches = n, .n_tokens = n_tok, .gpu_ms = ms };
    }

    fn gemm(
        self: *Tower,
        a: *metal.Q4MetalBuf,
        a_off: usize,
        b: *metal.Q4MetalBuf,
        b_off: usize,
        c: *metal.Q4MetalBuf,
        c_off: usize,
        bias: ?*metal.Q4MetalBuf,
        bias_off: usize,
        m: u32,
        n: u32,
        k: u32,
    ) void {
        const ctx = self.ctx;
        metal.q4_metal_set_buf(ctx, a, a_off, 0);
        metal.q4_metal_set_buf(ctx, b, b_off, 1);
        metal.q4_metal_set_buf(ctx, c, c_off, 2);
        metal.q4_metal_set_buf(ctx, bias orelse b, if (bias != null) bias_off else b_off, 3);
        const p = metal.KilnGemmParams{ .M = m, .N = n, .K = k, .flags = if (bias != null) metal.KILN_GEMM_BIAS else 0 };
        metal.q4_metal_set_bytes(ctx, &p, @sizeOf(@TypeOf(p)), 4);
        metal.q4_metal_dispatch_threadgroups(ctx, self.k.gemm, (n + 63) / 64, (m + 63) / 64, 1, 128, 1, 1);
    }

    /// `add_residual`: x += t first. Always writes y = LN(x).
    fn layerNorm(self: *Tower, sbuf: *metal.Q4MetalBuf, sc: ScratchOffsets, w: *metal.Q4MetalBuf, w_off: usize, b_off: usize, rows: u32, add_residual: bool) void {
        const ctx = self.ctx;
        metal.q4_metal_set_buf(ctx, sbuf, sc.x, 0);
        metal.q4_metal_set_buf(ctx, sbuf, sc.t, 1);
        metal.q4_metal_set_buf(ctx, w, w_off, 2);
        metal.q4_metal_set_buf(ctx, w, b_off, 3);
        metal.q4_metal_set_buf(ctx, sbuf, sc.y, 4);
        const p = metal.Q4VisLnParams{ .rows = rows, .dim = hidden, .add_residual = @intFromBool(add_residual), .eps = ln_eps };
        metal.q4_metal_set_bytes(ctx, &p, @sizeOf(@TypeOf(p)), 5);
        metal.q4_metal_dispatch_threadgroups(ctx, self.k.add_ln, rows, 1, 1, 256, 1, 1);
    }

    fn gelu(self: *Tower, buf: *metal.Q4MetalBuf, off: usize, n_elems: u32, mode: u32) void {
        const ctx = self.ctx;
        metal.q4_metal_set_buf(ctx, buf, off, 0);
        const p = metal.Q4VisGeluParams{ .n_elems = n_elems, .mode = mode };
        metal.q4_metal_set_bytes(ctx, &p, @sizeOf(@TypeOf(p)), 1);
        metal.q4_metal_dispatch_threadgroups(ctx, self.k.gelu, (n_elems + 255) / 256, 1, 1, 256, 1, 1);
    }
};

pub const ScratchOffsets = struct {
    x: usize,
    y: usize,
    t: usize,
    a: usize,
    pos_idx: usize,
    pos_w: usize,
    total: usize,
};

pub fn scratchOffsets(cap_patches: u32) ScratchOffsets {
    const n: usize = cap_patches;
    var cur: usize = 0;
    const x = cur;
    cur = alignUp(cur + n * hidden * 2, buf_align);
    const y = cur;
    cur = alignUp(cur + n * hidden * 2, buf_align);
    const t = cur;
    cur = alignUp(cur + n * hidden * 2, buf_align);
    const a = cur;
    cur = alignUp(cur + n * region_a_per_patch * 2, buf_align);
    const pos_idx = cur;
    cur = alignUp(cur + n * 16, buf_align);
    const pos_w = cur;
    cur = alignUp(cur + n * 8, buf_align);
    return .{ .x = x, .y = y, .t = t, .a = a, .pos_idx = pos_idx, .pos_w = pos_w, .total = cur };
}

pub fn scratchBytes(cap_patches: usize) usize {
    return scratchOffsets(@intCast(cap_patches)).total;
}

comptime {
    // Region A must hold every aliased tensor: pixels, MLP hidden, merger fc1 output.
    std.debug.assert(region_a_per_patch >= vp.patch_dim);
    std.debug.assert(region_a_per_patch >= mlp_dim);
    std.debug.assert(region_a_per_patch >= merge_dim / 4);
    std.debug.assert(scratch_elems_per_patch == 12672);
}

// ----------------------------------------------------------------------------
// Tests
// ----------------------------------------------------------------------------

const testing = std.testing;

test "vision: scratch layout is aligned and non-overlapping" {
    const sc = scratchOffsets(1000);
    try testing.expect(sc.x % buf_align == 0 and sc.y % buf_align == 0 and sc.a % buf_align == 0);
    try testing.expect(sc.y >= sc.x + 1000 * hidden * 2);
    try testing.expect(sc.t >= sc.y + 1000 * hidden * 2);
    try testing.expect(sc.a >= sc.t + 1000 * hidden * 2);
    try testing.expect(sc.pos_idx >= sc.a + 1000 * region_a_per_patch * 2);
    try testing.expect(sc.total >= sc.pos_w + 1000 * 8);
}

test "vision: torch Conv3d weight transpose matches [o, t, h, w, c] patch rows" {
    const alloc = testing.allocator;
    const n = @as(usize, hidden) * vp.patch_dim;
    const src = try alloc.alloc(u16, n);
    defer alloc.free(src);
    const dst = try alloc.alloc(u16, n);
    defer alloc.free(dst);
    for (src, 0..) |*v, i| v.* = @truncate(i *% 2654435761);
    transposeTorchPatch(src, dst);
    // o=5, c=2, t=1, h=3, w=7
    const P = vp.patch_size;
    const s_idx = 5 * vp.patch_dim + ((2 * 2 + 1) * P + 3) * P + 7;
    const d_idx = 5 * vp.patch_dim + ((1 * P + 3) * P + 7) * 3 + 2;
    try testing.expectEqual(src[s_idx], dst[d_idx]);
}

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn openGoldenMetal() ?*metal.Q4MetalCtx {
    const paths = [_][:0]const u8{ "zig-out/bin/kiln_qwen4.metallib", "./kiln_qwen4.metallib" };
    for (paths) |p| {
        if (safetensors.fileExists(p)) return metal.q4_metal_init(p.ptr);
    }
    return null;
}

const GoldenMeta = struct {
    image: []const u8,
    grid_h: u32,
    grid_w: u32,
    n_patches: u32,
    n_tokens: u32,
    max_tokens: u32,
    mlx_bf16_vs_fp32: struct { cos: f64, min_row_cos: f64, rel_rms: f64, max_abs: f64 },
};

fn readGoldenF32(alloc: std.mem.Allocator, dir: []const u8, name: []const u8, n: usize) ![]f32 {
    var buf: [4096]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, name });
    const bytes = try safetensors.readEntireFileAlloc(alloc, path);
    defer alloc.free(bytes);
    if (bytes.len != n * 4) return error.GoldenSizeMismatch;
    const out = try alloc.alloc(f32, n);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

/// Compares kiln's ImageIO preprocessing + Metal tower against `tools/qwen4_vision/vision_reference.py golden`.
fn checkGolden(alloc: std.mem.Allocator, tower: *Tower, dir: []const u8) !void {
    const image_input = @import("image_input.zig");
    var path_buf: [4096]u8 = undefined;
    const meta_path = try std.fmt.bufPrint(&path_buf, "{s}/meta.json", .{dir});
    const meta_bytes = try safetensors.readEntireFileAlloc(alloc, meta_path);
    defer alloc.free(meta_bytes);
    const parsed = try std.json.parseFromSlice(GoldenMeta, alloc, meta_bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const meta = parsed.value;

    var img_buf: [4096]u8 = undefined;
    const img_path = try std.fmt.bufPrint(&img_buf, "{s}/{s}", .{ dir, meta.image });
    const file_bytes = try safetensors.readEntireFileAlloc(alloc, img_path);
    defer alloc.free(file_bytes);
    var img = try image_input.prepareFromBytes(alloc, file_bytes, image_input.Options.forMaxTokens(meta.max_tokens));
    defer img.release(alloc);
    const prep = &img.prepared.?;
    try testing.expectEqual(meta.grid_h, prep.grid.grid_h);
    try testing.expectEqual(meta.grid_w, prep.grid.grid_w);
    try testing.expectEqual(meta.n_patches, prep.grid.nPatches());
    try testing.expectEqual(meta.n_tokens, prep.grid.nTokens());

    // Pixels: golden is HF `[c, t, ph, pw]` per patch; kiln is `[t, ph, pw, c]` bf16.
    const pd: usize = vp.patch_dim;
    const ref_px = try readGoldenF32(alloc, dir, "pixels.f32", @as(usize, meta.n_patches) * pd);
    defer alloc.free(ref_px);
    var px_mismatch: usize = 0;
    const P: usize = vp.patch_size;
    const T: usize = vp.temporal_patch_size;
    const C: usize = vp.channels;
    for (0..meta.n_patches) |p| {
        for (0..C * T * P * P) |i| {
            const ch = i / (T * P * P);
            const t = (i / (P * P)) % T;
            const y = (i / P) % P;
            const x = i % P;
            const hf = p * pd + ((ch * T + t) * P + y) * P + x;
            const kl = p * pd + ((t * P + y) * P + x) * C + ch;
            const want = vp.f32ToBf16(ref_px[hf]);
            const got_px = prep.pixels[kl];
            if (want != got_px) px_mismatch += 1;
        }
    }

    try tower.reserveEmbeddings(meta.n_tokens);
    const st = try tower.encode(prep, 0);
    const got = tower.embeddingRows(0, meta.n_tokens);
    const n_out = @as(usize, meta.n_tokens) * out_hidden;
    const ref16 = try readGoldenF32(alloc, dir, "embeds.f32", n_out);
    defer alloc.free(ref16);
    const ref32 = try readGoldenF32(alloc, dir, "embeds_fp32.f32", n_out);
    defer alloc.free(ref32);

    const vs16 = compareRows(got, ref16, meta.n_tokens);
    const vs32 = compareRows(got, ref32, meta.n_tokens);
    const floor = meta.mlx_bf16_vs_fp32;
    std.debug.print("[VISION-GOLDEN] {s} grid={d}x{d} tokens={d} pixel_mismatch={d}/{d} gpu_ms={d:.1}\n" ++
        "  kiln vs mlx-bf16 : cos={d:.6} min_row_cos={d:.5} rel_rms={d:.4} max_abs={d:.4}\n" ++
        "  kiln vs mlx-fp32 : cos={d:.6} min_row_cos={d:.5} rel_rms={d:.4} max_abs={d:.4}\n" ++
        "  mlx-bf16 vs fp32 : cos={d:.6} min_row_cos={d:.5} rel_rms={d:.4} max_abs={d:.4}\n", .{
        meta.image,   meta.grid_h,      meta.grid_w,       meta.n_tokens, px_mismatch,   @as(usize, meta.n_patches) * pd, st.gpu_ms,
        vs16.cos,     vs16.min_row_cos, vs16.rel_rms,      vs16.max_abs,  vs32.cos,      vs32.min_row_cos,                vs32.rel_rms,
        vs32.max_abs, floor.cos,        floor.min_row_cos, floor.rel_rms, floor.max_abs,
    });
    try testing.expectEqual(@as(usize, 0), vs16.nans);
    if (std.mem.endsWith(u8, meta.image, ".png")) try testing.expectEqual(@as(usize, 0), px_mismatch);
    // Gate against the FP32 reference: kiln's bf16 tower must sit within the MLX bf16 precision floor.
    try testing.expect(vs32.cos >= 0.99);
    try testing.expect(1.0 - vs32.cos <= (1.0 - floor.cos) * 1.5 + 0.0005);
    try testing.expect(vs32.rel_rms <= floor.rel_rms * 1.5 + 0.005);
    try testing.expect(vs32.min_row_cos >= floor.min_row_cos - 0.02);
}

const RowStats = struct {
    cos: f64 = 0,
    min_row_cos: f64 = 1.0,
    rel_rms: f64 = 0,
    max_abs: f64 = 0,
    nans: usize = 0,
};

fn compareRows(got: []const u16, ref: []const f32, rows: usize) RowStats {
    var s: RowStats = .{};
    var dot: f64 = 0;
    var nr: f64 = 0;
    var ng: f64 = 0;
    var err2: f64 = 0;
    for (0..rows) |r| {
        var rd: f64 = 0;
        var rr: f64 = 0;
        var rg: f64 = 0;
        for (0..out_hidden) |j| {
            const g: f64 = vp.bf16ToF32(got[r * out_hidden + j]);
            const w: f64 = ref[r * out_hidden + j];
            if (std.math.isNan(g)) s.nans += 1;
            rd += g * w;
            rr += w * w;
            rg += g * g;
            err2 += (g - w) * (g - w);
            s.max_abs = @max(s.max_abs, @abs(g - w));
        }
        dot += rd;
        nr += rr;
        ng += rg;
        s.min_row_cos = @min(s.min_row_cos, rd / @sqrt(@max(rr * rg, 1e-30)));
    }
    s.cos = dot / @sqrt(@max(nr * ng, 1e-30));
    s.rel_rms = @sqrt(err2 / @max(nr, 1e-30));
    return s;
}

test "vision: GPU tower matches the Python reference golden (env QWEN4MAX_VISION_GOLDEN)" {
    const golden_z = getenv("QWEN4MAX_VISION_GOLDEN") orelse return;
    const model_z = getenv("QWEN4MAX_MODEL_DIR") orelse return;
    const ctx = openGoldenMetal() orelse return;
    defer metal.q4_metal_free(ctx);
    const alloc = testing.allocator;
    var tower = try Tower.init(alloc, ctx, std.mem.span(model_z));
    defer tower.deinit();
    try tower.ensureLoaded();
    var it = std.mem.tokenizeScalar(u8, std.mem.span(golden_z), ':');
    while (it.next()) |dir| try checkGolden(alloc, &tower, dir);
}
