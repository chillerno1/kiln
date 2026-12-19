//! Zero-copy 16 KiB page-aligned `mmap` + Metal `wrapNoCopy` BF16 weight loaders for
//! Muse Glimmer 1.5 30B (target text decoder, lazy ViT-G/14 vision tower, and DFlash-2 assistant).
//! Preserves 100% original BF16 safetensors weights with zero quantization or repacking.
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;

const metal = @import("../../../core/metal/metal.zig");
const safetensors = @import("../../../core/weights/safetensors.zig");
const mmap = @import("../../../core/weights/mmap.zig");
const specs = @import("specs.zig");

const Arch = specs.Arch;
const DFlash2Arch = specs.DFlash2Arch;
const VisionArch = specs.VisionArch;

extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;
const MADV_WILLNEED: c_int = 3;

/// 16 KiB page-aligned read-only POSIX `mmap` wrapped zero-copy into Metal unified memory.
pub const PageAlignedShard = struct {
    ptr: [*]align(mmap.apple_page_bytes) u8,
    file_len: usize,
    mapped_len: usize,
    metal_buf: metal.MetalBuf,

    pub fn openAndWrap(ctx: metal.MetalCtx, path: []const u8, willneed: bool) !PageAlignedShard {
        if (path.len == 0 or path.len >= std.fs.max_path_bytes) return error.InvalidPath;
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        @memcpy(path_buf[0..path.len], path);
        path_buf[path.len] = 0;

        const fd = c.open(path_buf[0..path.len :0], .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.ShardOpenFailed;
        defer _ = c.close(fd);

        var st: c.Stat = undefined;
        if (c.fstat(fd, &st) != 0 or (st.mode & c.S.IFMT) != c.S.IFREG or st.size <= 0) {
            return error.ShardStatFailed;
        }
        const file_len: usize = @intCast(st.size);
        const mapped_len = std.mem.alignForward(usize, file_len, mmap.apple_page_bytes);

        const raw = c.mmap(null, mapped_len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (raw == c.MAP_FAILED) return error.ShardMmapFailed;
        const aligned: [*]align(mmap.apple_page_bytes) u8 = @ptrCast(@alignCast(raw));
        errdefer _ = c.munmap(@ptrCast(aligned), mapped_len);
        if (willneed) {
            _ = madvise(@ptrCast(aligned), file_len, MADV_WILLNEED);
        }

        const mbuf = try ctx.wrapNoCopy(aligned[0..mapped_len]);
        return .{
            .ptr = aligned,
            .file_len = file_len,
            .mapped_len = mapped_len,
            .metal_buf = mbuf,
        };
    }

    pub fn fileBytes(self: *const PageAlignedShard) []const u8 {
        return self.ptr[0..self.file_len];
    }

    pub fn sliceForTensor(self: *const PageAlignedShard, view: safetensors.TensorView) !metal.BufferSlice {
        const base_addr = @intFromPtr(self.ptr);
        const data_addr = @intFromPtr(view.data.ptr);
        if (data_addr < base_addr or data_addr + view.data.len > base_addr + self.file_len) {
            return error.TensorOutOfBounds;
        }
        const off = data_addr - base_addr;
        return .{
            .buf = &self.metal_buf,
            .offset = off,
            .byte_len = view.data.len,
        };
    }

    pub fn deinit(self: *PageAlignedShard) void {
        self.metal_buf.deinit();
        _ = c.munmap(@ptrCast(self.ptr), self.mapped_len);
        self.* = undefined;
    }
};

pub const ShardRegistry = struct {
    allocator: Allocator,
    shards: []PageAlignedShard,
    views: []safetensors.SafetensorsView,
    total_file_bytes: u64,

    pub fn openModelDir(allocator: Allocator, ctx: metal.MetalCtx, model_dir: []const u8, willneed: bool) !ShardRegistry {
        var filenames: std.ArrayList([]u8) = .empty;
        defer {
            for (filenames.items) |f| allocator.free(f);
            filenames.deinit(allocator);
        }

        // 1. Prefer `model.safetensors.index.json` if present (sharded checkpoints like Muse-Glimmer-1.5-30B).
        const index_path = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors.index.json" });
        defer allocator.free(index_path);

        if (mmap.MmapRegion.openReadOnly(index_path, .sequential)) |reg| {
            defer reg.deinit();
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, reg.bytes, .{});
            defer parsed.deinit();
            if (parsed.value != .object) return error.InvalidIndexJson;
            const wm = parsed.value.object.get("weight_map") orelse return error.InvalidIndexJson;
            if (wm != .object) return error.InvalidIndexJson;

            var seen: std.StringHashMapUnmanaged(void) = .empty;
            defer seen.deinit(allocator);
            var it = wm.object.iterator();
            while (it.next()) |e| {
                if (e.value_ptr.* != .string) continue;
                const fname = e.value_ptr.*.string;
                if (!seen.contains(fname)) {
                    const dup = try allocator.dupe(u8, fname);
                    errdefer allocator.free(dup);
                    try seen.put(allocator, dup, {});
                    try filenames.append(allocator, dup);
                }
            }
            std.mem.sort([]u8, filenames.items, {}, struct {
                fn lt(_: void, a: []u8, b: []u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lt);
        } else |_| {
            // 2. Fallback to single `model.safetensors` (e.g., DFlash-2 assistant).
            try filenames.append(allocator, try allocator.dupe(u8, "model.safetensors"));
        }

        if (filenames.items.len == 0) return error.NoSafetensorsFound;

        const shards = try allocator.alloc(PageAlignedShard, filenames.items.len);
        errdefer allocator.free(shards);
        const views = try allocator.alloc(safetensors.SafetensorsView, filenames.items.len);
        errdefer allocator.free(views);

        var loaded: usize = 0;
        errdefer {
            for (0..loaded) |i| {
                views[i].deinit(allocator);
                shards[i].deinit();
            }
        }

        var total_bytes: u64 = 0;
        for (filenames.items, 0..) |fname, i| {
            const full_path = try std.fs.path.join(allocator, &.{ model_dir, fname });
            defer allocator.free(full_path);
            shards[i] = try PageAlignedShard.openAndWrap(ctx, full_path, willneed);
            errdefer shards[i].deinit();
            views[i] = try safetensors.SafetensorsView.parse(allocator, shards[i].fileBytes());
            total_bytes += shards[i].file_len;
            loaded += 1;
        }

        return .{
            .allocator = allocator,
            .shards = shards,
            .views = views,
            .total_file_bytes = total_bytes,
        };
    }

    pub fn deinit(self: *ShardRegistry) void {
        for (self.views) |*v| v.deinit(self.allocator);
        for (self.shards) |*s| s.deinit();
        self.allocator.free(self.views);
        self.allocator.free(self.shards);
        self.* = undefined;
    }

    pub fn find(self: *const ShardRegistry, name: []const u8) ?struct { shard: *const PageAlignedShard, view: safetensors.TensorView } {
        for (self.views, 0..) |*v, i| {
            if (v.get(name)) |tv| {
                return .{ .shard = &self.shards[i], .view = tv };
            }
        }
        return null;
    }

    pub fn requireBf16(self: *const ShardRegistry, name: []const u8, exp_shape: []const usize) !metal.BufferSlice {
        const hit = self.find(name) orelse {
            std.log.err("glimmer weights: missing tensor '{s}'", .{name});
            return error.MissingTensor;
        };
        if (hit.view.dtype != .BF16) {
            std.log.err("glimmer weights: tensor '{s}' expected BF16, got {s}", .{ name, @tagName(hit.view.dtype) });
            return error.UnexpectedTensorDType;
        }
        const sh = hit.view.shapeSlice();
        if (sh.len != exp_shape.len) {
            std.log.err("glimmer weights: tensor '{s}' ndim mismatch: got {d}, want {d}", .{ name, sh.len, exp_shape.len });
            return error.UnexpectedTensorShape;
        }
        for (sh, exp_shape) |got, want| {
            if (got != want) {
                std.log.err("glimmer weights: tensor '{s}' shape mismatch: got {d}, want {d}", .{ name, got, want });
                return error.UnexpectedTensorShape;
            }
        }
        return hit.shard.sliceForTensor(hit.view);
    }

    /// Tries `prefix_a + suffix`, then `prefix_b + suffix` so both `MuseGlimmerForConditionalGeneration`
    /// (`model.language_model.*`) and text-only checkpoints (`model.*`) load seamlessly.
    pub fn requireTextBf16(self: *const ShardRegistry, suffix: []const u8, exp_shape: []const usize) !metal.BufferSlice {
        var buf: [256]u8 = undefined;
        const primary = try std.fmt.bufPrint(&buf, "model.language_model.{s}", .{suffix});
        if (self.find(primary) != null) return self.requireBf16(primary, exp_shape);
        const fallback = try std.fmt.bufPrint(&buf, "model.{s}", .{suffix});
        return self.requireBf16(fallback, exp_shape);
    }
};

pub const LayerWeights = struct {
    input_ln: metal.BufferSlice, // [6656] centered (1+w), eps=1e-5
    q_proj: metal.BufferSlice, // [4096, 6656]
    k_proj: metal.BufferSlice, // [256, 6656]
    v_proj: metal.BufferSlice, // [256, 6656]
    attn_gate_proj: metal.BufferSlice, // [4096, 6656]
    o_proj: metal.BufferSlice, // [6656, 4096]
    post_attn_ln: metal.BufferSlice, // [6656] centered (1+w), eps=1e-8
    pre_ffn_ln: metal.BufferSlice, // [6656] centered (1+w), eps=1e-5
    mlp_gate_proj: metal.BufferSlice, // [19968, 6656]
    mlp_up_proj: metal.BufferSlice, // [19968, 6656]
    mlp_down_proj: metal.BufferSlice, // [6656, 19968]
    post_ffn_ln: metal.BufferSlice, // [6656] centered (1+w), eps=1e-8
};

pub const VisionLayerWeights = struct {
    norm1_w: metal.BufferSlice, // [1536]
    norm1_b: metal.BufferSlice, // [1536]
    q_proj_w: metal.BufferSlice, // [1536, 1536]
    q_proj_b: metal.BufferSlice, // [1536]
    k_proj_w: metal.BufferSlice, // [1536, 1536]
    k_proj_b: metal.BufferSlice, // [1536]
    v_proj_w: metal.BufferSlice, // [1536, 1536]
    v_proj_b: metal.BufferSlice, // [1536]
    proj_w: metal.BufferSlice, // [1536, 1536]
    proj_b: metal.BufferSlice, // [1536]
    norm2_w: metal.BufferSlice, // [1536]
    norm2_b: metal.BufferSlice, // [1536]
    fc1_w: metal.BufferSlice, // [8960, 1536]
    fc1_b: metal.BufferSlice, // [8960]
    fc2_w: metal.BufferSlice, // [1536, 8960]
    fc2_b: metal.BufferSlice, // [1536]
};

pub const VisionWeights = struct {
    patch_embedding: metal.BufferSlice, // [1536, 1176]
    pos_embed_table: metal.BufferSlice, // [1024, 1536]
    ln_pre_w: metal.BufferSlice, // [1536]
    ln_pre_b: metal.BufferSlice, // [1536]
    ln_post_w: metal.BufferSlice, // [1536]
    ln_post_b: metal.BufferSlice, // [1536]
    adapter_fc1: metal.BufferSlice, // [4096, 6144]
    adapter_fc2: metal.BufferSlice, // [4096, 4096]
    projection: metal.BufferSlice, // [6656, 4096]
    layers: [VisionArch.num_layers]VisionLayerWeights,

    pub fn resolve(reg: *const ShardRegistry) !VisionWeights {
        var out: VisionWeights = undefined;
        out.patch_embedding = try reg.requireBf16("model.vision_tower.patch_embedder.patch_embedding.weight", &.{ VisionArch.hidden_size, VisionArch.patch_dim });
        out.pos_embed_table = try reg.requireBf16("model.vision_tower.patch_embedder.position_embedding_table.weight", &.{ VisionArch.pos_emb_rows, VisionArch.hidden_size });
        out.ln_pre_w = try reg.requireBf16("model.vision_tower.ln_pre.weight", &.{VisionArch.hidden_size});
        out.ln_pre_b = try reg.requireBf16("model.vision_tower.ln_pre.bias", &.{VisionArch.hidden_size});
        out.ln_post_w = try reg.requireBf16("model.vision_tower.ln_post.weight", &.{VisionArch.hidden_size});
        out.ln_post_b = try reg.requireBf16("model.vision_tower.ln_post.bias", &.{VisionArch.hidden_size});
        out.adapter_fc1 = try reg.requireBf16("model.vision_adapter.fc1.weight", &.{ VisionArch.projector_hidden_size, VisionArch.out_hidden_size });
        out.adapter_fc2 = try reg.requireBf16("model.vision_adapter.fc2.weight", &.{ VisionArch.projector_hidden_size, VisionArch.projector_hidden_size });
        out.projection = try reg.requireBf16("model.vision_projection.weight", &.{ Arch.hidden_size, VisionArch.projector_hidden_size });

        var nb: [160]u8 = undefined;
        for (0..VisionArch.num_layers) |l| {
            out.layers[l] = .{
                .norm1_w = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm1.weight", .{l}), &.{VisionArch.hidden_size}),
                .norm1_b = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm1.bias", .{l}), &.{VisionArch.hidden_size}),
                .q_proj_w = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.q_proj.weight", .{l}), &.{ VisionArch.hidden_size, VisionArch.hidden_size }),
                .q_proj_b = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.q_proj.bias", .{l}), &.{VisionArch.hidden_size}),
                .k_proj_w = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.k_proj.weight", .{l}), &.{ VisionArch.hidden_size, VisionArch.hidden_size }),
                .k_proj_b = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.k_proj.bias", .{l}), &.{VisionArch.hidden_size}),
                .v_proj_w = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.v_proj.weight", .{l}), &.{ VisionArch.hidden_size, VisionArch.hidden_size }),
                .v_proj_b = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.v_proj.bias", .{l}), &.{VisionArch.hidden_size}),
                .proj_w = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.proj.weight", .{l}), &.{ VisionArch.hidden_size, VisionArch.hidden_size }),
                .proj_b = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.attn.proj.bias", .{l}), &.{VisionArch.hidden_size}),
                .norm2_w = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm2.weight", .{l}), &.{VisionArch.hidden_size}),
                .norm2_b = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.norm2.bias", .{l}), &.{VisionArch.hidden_size}),
                .fc1_w = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc1.weight", .{l}), &.{ VisionArch.intermediate_size, VisionArch.hidden_size }),
                .fc1_b = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc1.bias", .{l}), &.{VisionArch.intermediate_size}),
                .fc2_w = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc2.weight", .{l}), &.{ VisionArch.hidden_size, VisionArch.intermediate_size }),
                .fc2_b = try reg.requireBf16(try std.fmt.bufPrint(&nb, "model.vision_tower.layers.{d}.mlp.fc2.bias", .{l}), &.{VisionArch.hidden_size}),
            };
        }
        return out;
    }

    pub fn hasVisionTensors(reg: *const ShardRegistry) bool {
        return reg.find("model.vision_tower.patch_embedder.patch_embedding.weight") != null;
    }
};

/// Owning zero-copy BF16 target weights (heap-allocated `ShardRegistry` keeps `BufferSlice.buf` pointers stable).
pub const TargetWeights = struct {
    allocator: Allocator,
    registry: *ShardRegistry,
    embed_tokens: metal.BufferSlice, // [202048, 6656]
    final_norm: metal.BufferSlice, // [6656] plain RMSNorm (NO +1!)
    lm_head: metal.BufferSlice, // [202048, 6656]
    layers: [Arch.num_layers]LayerWeights,
    has_vision: bool,

    pub fn load(allocator: Allocator, ctx: metal.MetalCtx, model_dir: []const u8) !TargetWeights {
        const reg = try allocator.create(ShardRegistry);
        errdefer allocator.destroy(reg);
        reg.* = try ShardRegistry.openModelDir(allocator, ctx, model_dir, true);
        errdefer reg.deinit();

        const H = Arch.hidden_size;
        const I = Arch.intermediate_size;
        const Q = Arch.q_dim;
        const KV = Arch.kv_dim;

        var out: TargetWeights = undefined;
        out.allocator = allocator;
        out.registry = reg;
        out.embed_tokens = try reg.requireTextBf16("embed_tokens.weight", &.{ Arch.vocab_size, H });
        out.final_norm = try reg.requireTextBf16("norm.weight", &.{H});
        out.lm_head = try reg.requireBf16("lm_head.weight", &.{ Arch.vocab_size, H });
        out.has_vision = VisionWeights.hasVisionTensors(reg);

        var nb: [128]u8 = undefined;
        for (0..Arch.num_layers) |l| {
            out.layers[l] = .{
                .input_ln = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{l}), &.{H}),
                .q_proj = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{l}), &.{ Q, H }),
                .k_proj = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{l}), &.{ KV, H }),
                .v_proj = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{l}), &.{ KV, H }),
                .attn_gate_proj = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.gate_proj.weight", .{l}), &.{ Q, H }),
                .o_proj = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{l}), &.{ H, Q }),
                .post_attn_ln = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{l}), &.{H}),
                .pre_ffn_ln = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.pre_feedforward_layernorm.weight", .{l}), &.{H}),
                .mlp_gate_proj = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{l}), &.{ I, H }),
                .mlp_up_proj = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{l}), &.{ I, H }),
                .mlp_down_proj = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{l}), &.{ H, I }),
                .post_ffn_ln = try reg.requireTextBf16(try std.fmt.bufPrint(&nb, "layers.{d}.post_feedforward_layernorm.weight", .{l}), &.{H}),
            };
        }
        return out;
    }

    pub fn totalFileBytes(self: *const TargetWeights) u64 {
        return self.registry.total_file_bytes;
    }

    pub fn deinit(self: *TargetWeights) void {
        self.registry.deinit();
        self.allocator.destroy(self.registry);
        self.* = undefined;
    }
};

pub const DFlash2LayerWeights = struct {
    input_ln: metal.BufferSlice, // [6656]
    post_attn_ln: metal.BufferSlice, // [6656]
    attn_conv_base0: metal.BufferSlice, // [2, 6656]
    attn_conv_base1: metal.BufferSlice, // [2, 6656]
    attn_conv_proj: metal.BufferSlice, // [1664, 6656]
    mlp_conv_base0: metal.BufferSlice, // [2, 6656]
    mlp_conv_base1: metal.BufferSlice, // [2, 6656]
    mlp_conv_proj: metal.BufferSlice, // [1664, 6656]
    q_proj: metal.BufferSlice, // [4096, 6656]
    k_proj: metal.BufferSlice, // [1024, 6656]
    v_proj: metal.BufferSlice, // [1024, 6656]
    o_proj: metal.BufferSlice, // [6656, 4096]
    q_norm: metal.BufferSlice, // [128]
    k_norm: metal.BufferSlice, // [128]
    gate_proj: metal.BufferSlice, // [19968, 6656]
    up_proj: metal.BufferSlice, // [19968, 6656]
    down_proj: metal.BufferSlice, // [6656, 19968]
};

/// Zero-copy BF16 DFlash-2 assistant weights (`meta-models/Muse-Glimmer-1.5-30B-assistant`).
pub const DFlash2Weights = struct {
    allocator: Allocator,
    registry: *ShardRegistry,
    fc: metal.BufferSlice, // [6656, 33280]
    hidden_norm: metal.BufferSlice, // [6656]
    final_norm: metal.BufferSlice, // [6656]
    sel_hidden_proj: metal.BufferSlice, // [256, 6656]
    sel_pred_cb: metal.BufferSlice, // [202048, 256]
    sel_succ_cb: metal.BufferSlice, // [202048, 256]
    layers: [DFlash2Arch.num_layers]DFlash2LayerWeights,
    output_multiplier: f32 = 1.0,
    final_logit_softcap: f32 = 0.0,

    pub fn load(allocator: Allocator, ctx: metal.MetalCtx, draft_dir: []const u8) !DFlash2Weights {
        const reg = try allocator.create(ShardRegistry);
        errdefer allocator.destroy(reg);
        reg.* = try ShardRegistry.openModelDir(allocator, ctx, draft_dir, true);
        errdefer reg.deinit();

        const H = DFlash2Arch.hidden_size;
        const I = DFlash2Arch.inter_size;
        const Q = DFlash2Arch.q_dim;
        const KV = DFlash2Arch.kv_dim;
        const half_conv_bytes: usize = @as(usize, DFlash2Arch.conv_kernel_size) * @as(usize, H) * 2;

        var out: DFlash2Weights = undefined;
        out.allocator = allocator;
        out.registry = reg;
        out.output_multiplier = 1.0;
        out.final_logit_softcap = 0.0;

        // Parse optional draft `config.json` for `output_multiplier` / `final_logit_softcapping`.
        const cfg_path = try std.fs.path.join(allocator, &.{ draft_dir, "config.json" });
        defer allocator.free(cfg_path);
        if (mmap.MmapRegion.openReadOnly(cfg_path, .sequential)) |creg| {
            defer creg.deinit();
            if (std.json.parseFromSlice(std.json.Value, allocator, creg.bytes, .{})) |parsed| {
                defer parsed.deinit();
                if (parsed.value == .object) {
                    if (parsed.value.object.get("dflash_config")) |dc| {
                        if (dc == .object) {
                            if (dc.object.get("output_multiplier")) |v| {
                                if (v == .float) out.output_multiplier = @floatCast(v.float) else if (v == .integer) out.output_multiplier = @floatFromInt(v.integer);
                            }
                            if (dc.object.get("final_logit_softcapping")) |v| {
                                if (v == .float) out.final_logit_softcap = @floatCast(v.float) else if (v == .integer) out.final_logit_softcap = @floatFromInt(v.integer);
                            }
                        }
                    }
                }
            } else |_| {}
        } else |_| {}

        out.fc = try reg.requireBf16("fc.weight", &.{ H, DFlash2Arch.num_taps * H });
        out.hidden_norm = try reg.requireBf16("hidden_norm.weight", &.{H});
        out.final_norm = try reg.requireBf16("norm.weight", &.{H});
        out.sel_hidden_proj = try reg.requireBf16("candidate_selector.hidden_projection.weight", &.{ DFlash2Arch.selector_rank, H });
        out.sel_pred_cb = try reg.requireBf16("candidate_selector.predecessor_codebook", &.{ Arch.vocab_size, DFlash2Arch.selector_rank });
        out.sel_succ_cb = try reg.requireBf16("candidate_selector.successor_codebook", &.{ Arch.vocab_size, DFlash2Arch.selector_rank });

        var nb: [128]u8 = undefined;
        for (0..DFlash2Arch.num_layers) |l| {
            const ab = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.base_kernel", .{l}), &.{ 2, DFlash2Arch.conv_kernel_size, H });
            const mb = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.base_kernel", .{l}), &.{ 2, DFlash2Arch.conv_kernel_size, H });
            out.layers[l] = .{
                .input_ln = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.input_layernorm.weight", .{l}), &.{H}),
                .post_attn_ln = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.post_attention_layernorm.weight", .{l}), &.{H}),
                .attn_conv_base0 = try ab.subslice(0, half_conv_bytes),
                .attn_conv_base1 = try ab.subslice(half_conv_bytes, half_conv_bytes),
                .attn_conv_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.attention_conv.kernel_projection.weight", .{l}), &.{ DFlash2Arch.conv_proj_out, H }),
                .mlp_conv_base0 = try mb.subslice(0, half_conv_bytes),
                .mlp_conv_base1 = try mb.subslice(half_conv_bytes, half_conv_bytes),
                .mlp_conv_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}), &.{ DFlash2Arch.conv_proj_out, H }),
                .q_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_proj.weight", .{l}), &.{ Q, H }),
                .k_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_proj.weight", .{l}), &.{ KV, H }),
                .v_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.v_proj.weight", .{l}), &.{ KV, H }),
                .o_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.o_proj.weight", .{l}), &.{ H, Q }),
                .q_norm = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.q_norm.weight", .{l}), &.{DFlash2Arch.head_dim}),
                .k_norm = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.self_attn.k_norm.weight", .{l}), &.{DFlash2Arch.head_dim}),
                .gate_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.gate_proj.weight", .{l}), &.{ I, H }),
                .up_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.up_proj.weight", .{l}), &.{ I, H }),
                .down_proj = try reg.requireBf16(try std.fmt.bufPrint(&nb, "layers.{d}.mlp.down_proj.weight", .{l}), &.{ H, I }),
            };
        }
        return out;
    }

    pub fn totalFileBytes(self: *const DFlash2Weights) u64 {
        return self.registry.total_file_bytes;
    }

    pub fn deinit(self: *DFlash2Weights) void {
        self.registry.deinit();
        self.allocator.destroy(self.registry);
        self.* = undefined;
    }
};
