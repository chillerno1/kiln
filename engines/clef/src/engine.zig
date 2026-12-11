//! Metal 4.0 NAX Single-Command-Buffer Decision Engine for Cloudflare Clef (`clef-flash`).
//! Executes the 32-layer `Qwen3_5TextModel` hybrid GatedDeltaNet (`24` layers) + gated
//! Full-Attention (`8` layers) backbone, fused `hidden_norm`, and NAX `memory_projection`
//! in a single Metal 4.0 command buffer over zero-copy `wrapNoCopy` Safetensors shards,
//! followed by exact FP32/AMX `JointSchemaHead` joint multi-question scoring.
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;

const metal = @import("../../../core/metal/metal.zig");
const gemm = @import("../../../core/metal/gemm.zig");
const safetensors = @import("../../../core/weights/safetensors.zig");
const mmap = @import("../../../core/weights/mmap.zig");
const clef_abi = @import("clef_abi");

const tokenizer_mod = @import("tokenizer.zig");
const schema = @import("schema.zig");
const joint_head = @import("joint_head.zig");

pub const EngineConfig = struct {
    max_ctx: u32 = 8192,
    model_name_override: ?[]const u8 = null,
};

pub const LayerKind = enum {
    linear_attention,
    full_attention,
};

pub const ArchConfig = struct {
    vocab_size: u32 = 248320,
    d_model: u32 = 4096,
    ffn_dim: u32 = 12288,
    n_layers: u32 = 32,
    n_heads: u32 = 16,
    n_kv_heads: u32 = 4,
    head_dim: u32 = 256,
    rotary_dim: u32 = 64,
    rope_theta: f32 = 10_000_000.0,
    rms_eps: f32 = 1e-6,
    gdn_conv_k: u32 = 4,
    gdn_n_k: u32 = 16,
    gdn_dk: u32 = 128,
    gdn_n_v: u32 = 32,
    gdn_dv: u32 = 128,
    tie_word_embeddings: bool = false,
};

extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;
const MADV_WILLNEED: c_int = 3;

/// 16 KiB page-aligned read-only POSIX `mmap` suitable for zero-copy Metal `wrapNoCopy`.
const PageAlignedShard = struct {
    ptr: [*]align(mmap.apple_page_bytes) u8,
    file_len: usize,
    mapped_len: usize,
    metal_buf: metal.MetalBuf,

    fn openAndWrap(ctx: metal.MetalCtx, path: []const u8) !PageAlignedShard {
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
        _ = madvise(@ptrCast(aligned), file_len, MADV_WILLNEED);

        const mbuf = try ctx.wrapNoCopy(aligned[0..mapped_len]);
        return .{
            .ptr = aligned,
            .file_len = file_len,
            .mapped_len = mapped_len,
            .metal_buf = mbuf,
        };
    }

    fn fileBytes(self: *const PageAlignedShard) []const u8 {
        return self.ptr[0..self.file_len];
    }

    fn deinit(self: *PageAlignedShard) void {
        self.metal_buf.deinit();
        _ = c.munmap(@ptrCast(self.ptr), self.mapped_len);
        self.* = undefined;
    }
};

const LinearAttnSlices = struct {
    in_proj_qkv: metal.BufferSlice,
    conv1d_w: metal.BufferSlice,
    in_proj_z: metal.BufferSlice,
    in_proj_a: metal.BufferSlice,
    in_proj_b: metal.BufferSlice,
    a_log: metal.BufferSlice,
    dt_bias: metal.BufferSlice,
    norm_w: metal.BufferSlice,
    out_proj: metal.BufferSlice,
};

const FullAttnSlices = struct {
    q_proj: metal.BufferSlice,
    k_proj: metal.BufferSlice,
    v_proj: metal.BufferSlice,
    o_proj: metal.BufferSlice,
    q_norm: metal.BufferSlice,
    k_norm: metal.BufferSlice,
};

const LayerSlices = struct {
    kind: LayerKind,
    input_norm: metal.BufferSlice,
    post_attn_norm: metal.BufferSlice,
    gate_proj: metal.BufferSlice,
    up_proj: metal.BufferSlice,
    down_proj: metal.BufferSlice,
    linear: LinearAttnSlices = undefined,
    full: FullAttnSlices = undefined,
};

const ScratchBuffers = struct {
    mu: c.pthread_mutex_t = c.PTHREAD_MUTEX_INITIALIZER,
    tok_ids: metal.MetalBuf,
    x: metal.MetalBuf,
    norm_bf16: metal.MetalBuf,
    proj_a_bf16: metal.MetalBuf,
    proj_b_bf16: metal.MetalBuf,
    proj_c_bf16: metal.MetalBuf,
    gdn_ab_f32: metal.MetalBuf,
    seq_hidden_f32: metal.MetalBuf,
    memory_f32: metal.MetalBuf,

    fn deinit(self: *ScratchBuffers) void {
        self.memory_f32.deinit();
        self.seq_hidden_f32.deinit();
        self.gdn_ab_f32.deinit();
        self.proj_c_bf16.deinit();
        self.proj_b_bf16.deinit();
        self.proj_a_bf16.deinit();
        self.norm_bf16.deinit();
        self.x.deinit();
        self.tok_ids.deinit();
        self.* = undefined;
    }
};

pub const Engine = struct {
    allocator: Allocator,
    ctx: metal.MetalCtx,
    served_name: []u8,
    arch: ArchConfig,
    max_ctx: u32,

    tok: tokenizer_mod.Tokenizer,
    head: joint_head.JointHead,

    // Heap-allocated so `&shards[i].metal_buf` pointers inside `BufferSlice` remain stable when `Engine` moves by value!
    shards: []PageAlignedShard,
    head_shard: *PageAlignedShard,

    embed_slice: metal.BufferSlice,
    final_norm_slice: metal.BufferSlice,
    lm_head_bf16: []const u16,
    head_ln_w_slice: metal.BufferSlice,
    head_ln_b_slice: metal.BufferSlice,
    head_mem_proj_slice: metal.BufferSlice,
    layers: []LayerSlices,

    scratch: *ScratchBuffers,

    // Precompiled Metal 4.0 PSOs
    k_gemm_bf16: gemm.Kernel,
    k_gemm_bf16_f32: gemm.Kernel,
    k_gemm_dec_bf16: gemm.Kernel,
    k_gemm_dec_bf16_f32: gemm.Kernel,
    k_embed: metal.KernelId,
    k_rmsnorm: metal.KernelId,
    k_gdn_conv: metal.KernelId,
    k_gdn_scan: metal.KernelId,
    k_gdn_norm_gate: metal.KernelId,
    k_full_prep: metal.KernelId,
    k_full_sdpa: metal.KernelId,
    k_swiglu: metal.KernelId,
    k_final_norm: metal.KernelId,

    total_requests: u64 = 0,
    last_gpu_ms: f64 = 0.0,
    last_head_ms: f64 = 0.0,

    pub fn init(
        allocator: Allocator,
        metallib_path: [:0]const u8,
        model_dir: []const u8,
        cfg: EngineConfig,
    ) !Engine {
        const ctx = try metal.MetalCtx.init(metallib_path);
        errdefer ctx.deinit();

        const k_gemm_bf16 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_nax);
        const k_gemm_bf16_f32 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_nax);
        const k_gemm_dec_bf16 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_decode);
        const k_gemm_dec_bf16_f32 = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_decode);

        const k_embed = try ctx.getKernel("clef_embed_bf16_f32");
        const k_rmsnorm = try ctx.getKernel("clef_rmsnorm_1pw_bf16");
        const k_gdn_conv = try ctx.getKernel("clef_gdn_conv1d_silu_bf16");
        const k_gdn_scan = try ctx.getKernel("clef_gdn_scan_reg_bf16");
        const k_gdn_norm_gate = try ctx.getKernel("clef_gdn_rmsnorm_gated_silu_bf16");
        const k_full_prep = try ctx.getKernel("clef_full_attn_qknorm_rope_bf16");
        const k_full_sdpa = try ctx.getKernel("clef_full_attn_sdpa_gated_bf16");
        const k_swiglu = try ctx.getKernel("clef_swiglu_bf16");
        const k_final_norm = try ctx.getKernel("clef_final_rmsnorm_layernorm");

        var tok = try tokenizer_mod.Tokenizer.initFromModelDir(allocator, model_dir);
        errdefer tok.deinit();

        // Parse `config.json` -> `ArchConfig` + per-layer types
        const parsed_arch = try parseModelConfig(allocator, model_dir);
        defer allocator.free(parsed_arch.layer_kinds);
        const arch = parsed_arch.arch;

        if (arch.head_dim > 256 or (arch.head_dim % 32) != 0 or (arch.d_model % 32) != 0 or
            (arch.ffn_dim % 32) != 0 or arch.gdn_dk > 128 or (arch.gdn_dk % 32) != 0 or
            arch.gdn_conv_k != 4)
        {
            return error.UnsupportedClefDimensions;
        }

        // Load `joint_head_config.json` + zero-copy wrap `joint_head.safetensors`
        const head_cfg_path = try std.fs.path.join(allocator, &.{ model_dir, "joint_head_config.json" });
        defer allocator.free(head_cfg_path);
        const head_cfg_reg = try mmap.MmapRegion.openReadOnly(head_cfg_path, .sequential);
        defer head_cfg_reg.deinit();
        const parsed_head_cfg = try std.json.parseFromSlice(joint_head.HeadConfig, allocator, head_cfg_reg.bytes, .{
            .ignore_unknown_fields = true,
        });
        defer parsed_head_cfg.deinit();
        if (parsed_head_cfg.value.hidden_size != arch.d_model) return error.HeadHiddenSizeMismatch;

        const head_st_path = try std.fs.path.join(allocator, &.{ model_dir, "joint_head.safetensors" });
        defer allocator.free(head_st_path);
        const head_shard = try allocator.create(PageAlignedShard);
        errdefer allocator.destroy(head_shard);
        head_shard.* = try PageAlignedShard.openAndWrap(ctx, head_st_path);
        errdefer head_shard.deinit();

        var head = try joint_head.JointHead.initFromSafetensorsBytes(allocator, parsed_head_cfg.value, head_shard.fileBytes());
        errdefer head.deinit();

        const head_whole = metal.BufferSlice.whole(&head_shard.metal_buf);
        const head_ln_w_slice = try head_whole.subslice(head.hidden_norm_w_off, @as(usize, arch.d_model) * 2);
        const head_ln_b_slice = try head_whole.subslice(head.hidden_norm_b_off, @as(usize, arch.d_model) * 2);
        const head_mem_proj_slice = try head_whole.subslice(
            head.memory_proj_w_off,
            @as(usize, head.cfg.width) * arch.d_model * 2,
        );

        // Open and zero-copy wrap all backbone `.safetensors` shards
        const loaded_shards = try loadBackboneShards(allocator, ctx, model_dir);
        errdefer {
            for (loaded_shards.views) |*v| v.deinit(allocator);
            allocator.free(loaded_shards.views);
            for (loaded_shards.shards) |*s| s.deinit();
            allocator.free(loaded_shards.shards);
        }
        defer {
            for (loaded_shards.views) |*v| v.deinit(allocator);
            allocator.free(loaded_shards.views);
        }

        // Detect tensor prefix (`model.language_model.` vs `model.`)
        const prefix: []const u8 = if (findTensorRaw(loaded_shards.shards, loaded_shards.views, "model.language_model.embed_tokens.weight") != null)
            "model.language_model."
        else
            "model.";

        var name_buf: [192]u8 = undefined;
        const emb_name = try std.fmt.bufPrint(&name_buf, "{s}embed_tokens.weight", .{prefix});
        const emb_ref = try requireTensorBf16(loaded_shards.shards, loaded_shards.views, emb_name, &.{ arch.vocab_size, arch.d_model });

        const norm_name = try std.fmt.bufPrint(&name_buf, "{s}norm.weight", .{prefix});
        const final_norm_ref = try requireTensorBf16(loaded_shards.shards, loaded_shards.views, norm_name, &.{arch.d_model});

        const lm_head_ref = if (findTensorRaw(loaded_shards.shards, loaded_shards.views, "lm_head.weight") != null)
            try requireTensorBf16(loaded_shards.shards, loaded_shards.views, "lm_head.weight", &.{ arch.vocab_size, arch.d_model })
        else if (arch.tie_word_embeddings)
            emb_ref
        else
            return error.MissingLmHeadWeight;

        const lm_head_u16: []const u16 = @alignCast(std.mem.bytesAsSlice(u16, lm_head_ref.bytes));

        const gdn_key_dim: usize = @as(usize, arch.gdn_n_k) * arch.gdn_dk;
        const gdn_val_dim: usize = @as(usize, arch.gdn_n_v) * arch.gdn_dv;
        const gdn_qkv_dim: usize = 2 * gdn_key_dim + gdn_val_dim;
        const q_dim: usize = @as(usize, arch.n_heads) * arch.head_dim;
        const kv_dim: usize = @as(usize, arch.n_kv_heads) * arch.head_dim;

        const layers = try allocator.alloc(LayerSlices, arch.n_layers);
        errdefer allocator.free(layers);

        for (0..arch.n_layers) |li| {
            const kind = parsed_arch.layer_kinds[li];
            const in_norm = (try requireTensorBf16(
                loaded_shards.shards,
                loaded_shards.views,
                try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.input_layernorm.weight", .{ prefix, li }),
                &.{arch.d_model},
            )).slice;
            const post_norm = (try requireTensorBf16(
                loaded_shards.shards,
                loaded_shards.views,
                try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.post_attention_layernorm.weight", .{ prefix, li }),
                &.{arch.d_model},
            )).slice;
            const gate_p = (try requireTensorBf16(
                loaded_shards.shards,
                loaded_shards.views,
                try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.gate_proj.weight", .{ prefix, li }),
                &.{ arch.ffn_dim, arch.d_model },
            )).slice;
            const up_p = (try requireTensorBf16(
                loaded_shards.shards,
                loaded_shards.views,
                try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.up_proj.weight", .{ prefix, li }),
                &.{ arch.ffn_dim, arch.d_model },
            )).slice;
            const down_p = (try requireTensorBf16(
                loaded_shards.shards,
                loaded_shards.views,
                try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.mlp.down_proj.weight", .{ prefix, li }),
                &.{ arch.d_model, arch.ffn_dim },
            )).slice;

            layers[li] = .{
                .kind = kind,
                .input_norm = in_norm,
                .post_attn_norm = post_norm,
                .gate_proj = gate_p,
                .up_proj = up_p,
                .down_proj = down_p,
            };

            switch (kind) {
                .linear_attention => {
                    layers[li].linear = .{
                        .in_proj_qkv = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.in_proj_qkv.weight", .{ prefix, li }),
                            &.{ gdn_qkv_dim, arch.d_model },
                        )).slice,
                        .conv1d_w = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.conv1d.weight", .{ prefix, li }),
                            &.{ gdn_qkv_dim, 1, arch.gdn_conv_k },
                        )).slice,
                        .in_proj_z = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.in_proj_z.weight", .{ prefix, li }),
                            &.{ gdn_val_dim, arch.d_model },
                        )).slice,
                        .in_proj_a = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.in_proj_a.weight", .{ prefix, li }),
                            &.{ arch.gdn_n_v, arch.d_model },
                        )).slice,
                        .in_proj_b = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.in_proj_b.weight", .{ prefix, li }),
                            &.{ arch.gdn_n_v, arch.d_model },
                        )).slice,
                        .a_log = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.A_log", .{ prefix, li }),
                            &.{arch.gdn_n_v},
                        )).slice,
                        .dt_bias = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.dt_bias", .{ prefix, li }),
                            &.{arch.gdn_n_v},
                        )).slice,
                        .norm_w = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.norm.weight", .{ prefix, li }),
                            &.{arch.gdn_dv},
                        )).slice,
                        .out_proj = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.linear_attn.out_proj.weight", .{ prefix, li }),
                            &.{ arch.d_model, gdn_val_dim },
                        )).slice,
                    };
                },
                .full_attention => {
                    layers[li].full = .{
                        .q_proj = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_proj.weight", .{ prefix, li }),
                            &.{ 2 * q_dim, arch.d_model },
                        )).slice,
                        .k_proj = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_proj.weight", .{ prefix, li }),
                            &.{ kv_dim, arch.d_model },
                        )).slice,
                        .v_proj = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.v_proj.weight", .{ prefix, li }),
                            &.{ kv_dim, arch.d_model },
                        )).slice,
                        .o_proj = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.o_proj.weight", .{ prefix, li }),
                            &.{ arch.d_model, q_dim },
                        )).slice,
                        .q_norm = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.q_norm.weight", .{ prefix, li }),
                            &.{arch.head_dim},
                        )).slice,
                        .k_norm = (try requireTensorBf16(
                            loaded_shards.shards,
                            loaded_shards.views,
                            try std.fmt.bufPrint(&name_buf, "{s}layers.{d}.self_attn.k_norm.weight", .{ prefix, li }),
                            &.{arch.head_dim},
                        )).slice,
                    };
                },
            }
        }

        const max_ctx = @max(cfg.max_ctx, 64);
        const max_T: usize = max_ctx;

        const proj_a_cols = @max(arch.ffn_dim, @max(gdn_qkv_dim, 2 * q_dim));
        const proj_b_cols = @max(arch.ffn_dim, @max(gdn_qkv_dim, 2 * q_dim + 64));
        const proj_c_cols = @max(arch.ffn_dim, @max(gdn_val_dim, 3 * kv_dim + 96));
        const ab_half_bytes = std.mem.alignForward(usize, max_T * arch.gdn_n_v * @sizeOf(f32), 64);

        const scratch = try allocator.create(ScratchBuffers);
        errdefer allocator.destroy(scratch);

        var tok_ids_buf = try ctx.allocShared(max_T * @sizeOf(u32));
        errdefer tok_ids_buf.deinit();
        var x_buf = try ctx.allocShared(max_T * arch.d_model * @sizeOf(f32));
        errdefer x_buf.deinit();
        var norm_buf = try ctx.allocShared(max_T * arch.d_model * @sizeOf(u16));
        errdefer norm_buf.deinit();
        var proj_a_buf = try ctx.allocShared(std.mem.alignForward(usize, max_T * proj_a_cols * @sizeOf(u16), 64) + 128);
        errdefer proj_a_buf.deinit();
        var proj_b_buf = try ctx.allocShared(std.mem.alignForward(usize, max_T * proj_b_cols * @sizeOf(u16), 64) + 128);
        errdefer proj_b_buf.deinit();
        var proj_c_buf = try ctx.allocShared(std.mem.alignForward(usize, max_T * proj_c_cols * @sizeOf(u16), 64) + 256);
        errdefer proj_c_buf.deinit();
        var gdn_ab_buf = try ctx.allocShared(2 * ab_half_bytes + 64);
        errdefer gdn_ab_buf.deinit();
        var seq_hid_buf = try ctx.allocShared(max_T * arch.d_model * @sizeOf(f32));
        errdefer seq_hid_buf.deinit();
        var mem_buf = try ctx.allocShared(max_T * head.cfg.width * @sizeOf(f32));
        errdefer mem_buf.deinit();

        scratch.* = .{
            .tok_ids = tok_ids_buf,
            .x = x_buf,
            .norm_bf16 = norm_buf,
            .proj_a_bf16 = proj_a_buf,
            .proj_b_bf16 = proj_b_buf,
            .proj_c_bf16 = proj_c_buf,
            .gdn_ab_f32 = gdn_ab_buf,
            .seq_hidden_f32 = seq_hid_buf,
            .memory_f32 = mem_buf,
        };

        const served_name = if (cfg.model_name_override) |ov|
            try allocator.dupe(u8, if (ov.len > 0) ov else "clef-flash")
        else blk: {
            const base = std.fs.path.basename(model_dir);
            break :blk try allocator.dupe(u8, if (base.len > 0) base else "clef-flash");
        };

        return .{
            .allocator = allocator,
            .ctx = ctx,
            .served_name = served_name,
            .arch = arch,
            .max_ctx = max_ctx,
            .tok = tok,
            .head = head,
            .shards = loaded_shards.shards,
            .head_shard = head_shard,
            .embed_slice = emb_ref.slice,
            .final_norm_slice = final_norm_ref.slice,
            .lm_head_bf16 = lm_head_u16,
            .head_ln_w_slice = head_ln_w_slice,
            .head_ln_b_slice = head_ln_b_slice,
            .head_mem_proj_slice = head_mem_proj_slice,
            .layers = layers,
            .scratch = scratch,
            .k_gemm_bf16 = k_gemm_bf16,
            .k_gemm_bf16_f32 = k_gemm_bf16_f32,
            .k_gemm_dec_bf16 = k_gemm_dec_bf16,
            .k_gemm_dec_bf16_f32 = k_gemm_dec_bf16_f32,
            .k_embed = k_embed,
            .k_rmsnorm = k_rmsnorm,
            .k_gdn_conv = k_gdn_conv,
            .k_gdn_scan = k_gdn_scan,
            .k_gdn_norm_gate = k_gdn_norm_gate,
            .k_full_prep = k_full_prep,
            .k_full_sdpa = k_full_sdpa,
            .k_swiglu = k_swiglu,
            .k_final_norm = k_final_norm,
        };
    }

    pub fn deinit(self: *Engine) void {
        self.scratch.deinit();
        self.allocator.destroy(self.scratch);
        self.allocator.free(self.layers);
        for (self.shards) |*s| s.deinit();
        self.allocator.free(self.shards);
        self.head.deinit();
        self.head_shard.deinit();
        self.allocator.destroy(self.head_shard);
        self.tok.deinit();
        self.allocator.free(self.served_name);
        self.ctx.deinit();
        self.* = undefined;
    }

    fn dispatchLinearBf16(
        self: *const Engine,
        m: u32,
        n: u32,
        k: u32,
        a: metal.BufferSlice,
        w: metal.BufferSlice,
        out_bf16: metal.BufferSlice,
    ) !void {
        const kern = if (m <= 4 and (k % 8) == 0) self.k_gemm_dec_bf16 else self.k_gemm_bf16;
        try gemm.dispatch(self.ctx, kern, .{ .M = m, .N = n, .K = k, .flags = 0 }, a, w, out_bf16, null);
    }

    fn dispatchLinearF32(
        self: *const Engine,
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
        a: metal.BufferSlice,
        w: metal.BufferSlice,
        out_f32: metal.BufferSlice,
    ) !void {
        const kern = if (m <= 4 and (k % 8) == 0) self.k_gemm_dec_bf16_f32 else self.k_gemm_bf16_f32;
        try gemm.dispatch(self.ctx, kern, .{ .M = m, .N = n, .K = k, .flags = flags }, a, w, out_f32, null);
    }

    /// Runs the entire 32-layer `Qwen3_5TextModel` backbone + `hidden_norm` + `memory_projection`
    /// in ONE single Metal 4.0 command buffer, then runs `JointSchemaHead` on Apple AMX (`cblas_sgemm`).
    pub fn evaluateRecord(
        self: *Engine,
        arena: Allocator,
        rec: *const schema.EncodedRecord,
    ) !struct { logits: [][]f32, gpu_ms: f64, head_ms: f64 } {
        const T_usize = rec.input_ids.len;
        if (T_usize == 0) return error.EmptyInputTokens;
        if (T_usize > self.max_ctx) return error.ContextLengthExceeded;
        const T: u32 = @intCast(T_usize);

        _ = c.pthread_mutex_lock(&self.scratch.mu);
        defer _ = c.pthread_mutex_unlock(&self.scratch.mu);

        const tok_dst = self.scratch.tok_ids.asSlice(u32);
        @memcpy(tok_dst[0..T_usize], rec.input_ids);

        const D = self.arch.d_model;
        const FFN = self.arch.ffn_dim;
        const gdn_key_dim: u32 = self.arch.gdn_n_k * self.arch.gdn_dk;
        const gdn_val_dim: u32 = self.arch.gdn_n_v * self.arch.gdn_dv;
        const gdn_qkv_dim: u32 = 2 * gdn_key_dim + gdn_val_dim;
        const q_dim: u32 = self.arch.n_heads * self.arch.head_dim;
        const kv_dim: u32 = self.arch.n_kv_heads * self.arch.head_dim;
        const W = self.head.cfg.width;

        const tok_slice = try metal.BufferSlice.whole(&self.scratch.tok_ids).subslice(0, T_usize * @sizeOf(u32));
        const x_slice = try metal.BufferSlice.whole(&self.scratch.x).subslice(0, T_usize * D * @sizeOf(f32));
        const norm_slice = try metal.BufferSlice.whole(&self.scratch.norm_bf16).subslice(0, T_usize * D * @sizeOf(u16));
        const seq_hid_slice = try metal.BufferSlice.whole(&self.scratch.seq_hidden_f32).subslice(0, T_usize * D * @sizeOf(f32));
        const mem_slice = try metal.BufferSlice.whole(&self.scratch.memory_f32).subslice(0, T_usize * W * @sizeOf(f32));

        const pa_whole = metal.BufferSlice.whole(&self.scratch.proj_a_bf16);
        const pb_whole = metal.BufferSlice.whole(&self.scratch.proj_b_bf16);
        const pc_whole = metal.BufferSlice.whole(&self.scratch.proj_c_bf16);
        const ab_whole = metal.BufferSlice.whole(&self.scratch.gdn_ab_f32);

        const ab_stride = std.mem.alignForward(usize, T_usize * self.arch.gdn_n_v * @sizeOf(f32), 64);
        const a_slice = try ab_whole.subslice(0, T_usize * self.arch.gdn_n_v * @sizeOf(f32));
        const b_slice = try ab_whole.subslice(ab_stride, T_usize * self.arch.gdn_n_v * @sizeOf(f32));

        const q_bytes = T_usize * q_dim * @sizeOf(u16);
        const q_stride = std.mem.alignForward(usize, q_bytes, 64);
        const kv_bytes = T_usize * kv_dim * @sizeOf(u16);
        const kv_stride = std.mem.alignForward(usize, kv_bytes, 64);

        try self.ctx.begin(false);
        errdefer self.ctx.discard();

        // 1. Token embedding gather -> FP32 `x`
        {
            const p: clef_abi.ClefEmbedParams = .{
                .n_tokens = T,
                .d_model = D,
                .vocab_size = self.arch.vocab_size,
                ._pad0 = 0,
            };
            tok_slice.setOn(self.ctx, 0);
            self.embed_slice.setOn(self.ctx, 1);
            x_slice.setOn(self.ctx, 2);
            self.ctx.setParams(clef_abi.ClefEmbedParams, &p, 3);
            self.ctx.dispatchThreadgroups(self.k_embed, .{ T, 1, 1 }, .{ 256, 1, 1 });
            self.ctx.barrier();
        }

        const norm_p: clef_abi.ClefNormParams = .{
            .n_tokens = T,
            .d_model = D,
            .eps = self.arch.rms_eps,
            ._pad0 = 0,
        };

        // 2. All 32 hybrid GatedDeltaNet + Full-Attention decoder layers
        for (self.layers) |lyr| {
            // `input_layernorm` (zero-centered 1 + w)
            x_slice.setOn(self.ctx, 0);
            lyr.input_norm.setOn(self.ctx, 1);
            norm_slice.setOn(self.ctx, 2);
            self.ctx.setParams(clef_abi.ClefNormParams, &norm_p, 3);
            self.ctx.dispatchThreadgroups(self.k_rmsnorm, .{ T, 1, 1 }, .{ 256, 1, 1 });
            self.ctx.barrier();

            switch (lyr.kind) {
                .linear_attention => {
                    const qkv_in = try pa_whole.subslice(0, T_usize * gdn_qkv_dim * @sizeOf(u16));
                    const conv_out = try pb_whole.subslice(0, T_usize * gdn_qkv_dim * @sizeOf(u16));
                    const z_gate = try pc_whole.subslice(0, T_usize * gdn_val_dim * @sizeOf(u16));
                    const y_scan = try pa_whole.subslice(0, T_usize * gdn_val_dim * @sizeOf(u16));
                    const y_gated = try pb_whole.subslice(0, T_usize * gdn_val_dim * @sizeOf(u16));

                    try self.dispatchLinearBf16(T, gdn_qkv_dim, D, norm_slice, lyr.linear.in_proj_qkv, qkv_in);
                    try self.dispatchLinearBf16(T, gdn_val_dim, D, norm_slice, lyr.linear.in_proj_z, z_gate);
                    try self.dispatchLinearF32(T, self.arch.gdn_n_v, D, 0, norm_slice, lyr.linear.in_proj_a, a_slice);
                    try self.dispatchLinearF32(T, self.arch.gdn_n_v, D, 0, norm_slice, lyr.linear.in_proj_b, b_slice);
                    self.ctx.barrier();

                    const conv_p: clef_abi.ClefGdnConvParams = .{
                        .n_tokens = T,
                        .channels = gdn_qkv_dim,
                        .kernel_size = self.arch.gdn_conv_k,
                        ._pad0 = 0,
                    };
                    qkv_in.setOn(self.ctx, 0);
                    lyr.linear.conv1d_w.setOn(self.ctx, 1);
                    conv_out.setOn(self.ctx, 2);
                    self.ctx.setParams(clef_abi.ClefGdnConvParams, &conv_p, 3);
                    self.ctx.dispatchThreadgroups(
                        self.k_gdn_conv,
                        .{ std.math.divCeil(u32, gdn_qkv_dim, 256) catch unreachable, T, 1 },
                        .{ 256, 1, 1 },
                    );
                    self.ctx.barrier();

                    const scan_p: clef_abi.ClefGdnScanParams = .{
                        .n_tokens = T,
                        .n_k = self.arch.gdn_n_k,
                        .n_v = self.arch.gdn_n_v,
                        .dk = self.arch.gdn_dk,
                        .dv = self.arch.gdn_dv,
                        .q_inv_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.arch.gdn_dk))),
                        .eps = self.arch.rms_eps,
                        ._pad0 = 0,
                    };
                    conv_out.setOn(self.ctx, 0);
                    a_slice.setOn(self.ctx, 1);
                    b_slice.setOn(self.ctx, 2);
                    lyr.linear.a_log.setOn(self.ctx, 3);
                    lyr.linear.dt_bias.setOn(self.ctx, 4);
                    y_scan.setOn(self.ctx, 5);
                    self.ctx.setParams(clef_abi.ClefGdnScanParams, &scan_p, 6);
                    self.ctx.dispatchThreadgroups(
                        self.k_gdn_scan,
                        .{ self.arch.gdn_n_v, std.math.divCeil(u32, self.arch.gdn_dv, 32) catch unreachable, 1 },
                        .{ 128, 1, 1 },
                    );
                    self.ctx.barrier();

                    const ng_p: clef_abi.ClefGdnNormGateParams = .{
                        .n_tokens = T,
                        .n_v = self.arch.gdn_n_v,
                        .dv = self.arch.gdn_dv,
                        .eps = self.arch.rms_eps,
                    };
                    y_scan.setOn(self.ctx, 0);
                    z_gate.setOn(self.ctx, 1);
                    lyr.linear.norm_w.setOn(self.ctx, 2);
                    y_gated.setOn(self.ctx, 3);
                    self.ctx.setParams(clef_abi.ClefGdnNormGateParams, &ng_p, 4);
                    self.ctx.dispatchThreadgroups(self.k_gdn_norm_gate, .{ self.arch.gdn_n_v, T, 1 }, .{ 32, 1, 1 });
                    self.ctx.barrier();

                    try self.dispatchLinearF32(T, D, gdn_val_dim, gemm.flag_residual, y_gated, lyr.linear.out_proj, x_slice);
                    self.ctx.barrier();
                },
                .full_attention => {
                    const q_proj_out = try pa_whole.subslice(0, T_usize * 2 * q_dim * @sizeOf(u16));
                    const k_raw = try pc_whole.subslice(0, kv_bytes);
                    const v_raw = try pc_whole.subslice(kv_stride, kv_bytes);
                    const k_rot = try pc_whole.subslice(2 * kv_stride, kv_bytes);
                    const q_rot = try pb_whole.subslice(0, q_bytes);
                    const gate = try pb_whole.subslice(q_stride, q_bytes);
                    const attn_out = try pa_whole.subslice(0, q_bytes);

                    try self.dispatchLinearBf16(T, 2 * q_dim, D, norm_slice, lyr.full.q_proj, q_proj_out);
                    try self.dispatchLinearBf16(T, kv_dim, D, norm_slice, lyr.full.k_proj, k_raw);
                    try self.dispatchLinearBf16(T, kv_dim, D, norm_slice, lyr.full.v_proj, v_raw);
                    self.ctx.barrier();

                    const prep_p: clef_abi.ClefFullAttnPrepParams = .{
                        .n_tokens = T,
                        .n_heads = self.arch.n_heads,
                        .n_kv_heads = self.arch.n_kv_heads,
                        .head_dim = self.arch.head_dim,
                        .rotary_dim = self.arch.rotary_dim,
                        .eps = self.arch.rms_eps,
                        .rope_theta = self.arch.rope_theta,
                        ._pad0 = 0,
                    };
                    q_proj_out.setOn(self.ctx, 0);
                    k_raw.setOn(self.ctx, 1);
                    lyr.full.q_norm.setOn(self.ctx, 2);
                    lyr.full.k_norm.setOn(self.ctx, 3);
                    q_rot.setOn(self.ctx, 4);
                    gate.setOn(self.ctx, 5);
                    k_rot.setOn(self.ctx, 6);
                    self.ctx.setParams(clef_abi.ClefFullAttnPrepParams, &prep_p, 7);
                    self.ctx.dispatchThreadgroups(
                        self.k_full_prep,
                        .{ self.arch.n_heads + self.arch.n_kv_heads, T, 1 },
                        .{ 32, 1, 1 },
                    );
                    self.ctx.barrier();

                    const sdpa_p: clef_abi.ClefFullAttnSdpaParams = .{
                        .n_tokens = T,
                        .n_heads = self.arch.n_heads,
                        .n_kv_heads = self.arch.n_kv_heads,
                        .head_dim = self.arch.head_dim,
                        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(self.arch.head_dim))),
                        ._pad0 = 0,
                        ._pad1 = 0,
                        ._pad2 = 0,
                    };
                    q_rot.setOn(self.ctx, 0);
                    k_rot.setOn(self.ctx, 1);
                    v_raw.setOn(self.ctx, 2);
                    gate.setOn(self.ctx, 3);
                    attn_out.setOn(self.ctx, 4);
                    self.ctx.setParams(clef_abi.ClefFullAttnSdpaParams, &sdpa_p, 5);
                    self.ctx.dispatchThreadgroups(
                        self.k_full_sdpa,
                        .{ self.arch.n_heads, T, 1 },
                        .{ 128, 1, 1 },
                    );
                    self.ctx.barrier();

                    try self.dispatchLinearF32(T, D, q_dim, gemm.flag_residual, attn_out, lyr.full.o_proj, x_slice);
                    self.ctx.barrier();
                },
            }

            // `post_attention_layernorm` + SwiGLU MLP
            x_slice.setOn(self.ctx, 0);
            lyr.post_attn_norm.setOn(self.ctx, 1);
            norm_slice.setOn(self.ctx, 2);
            self.ctx.setParams(clef_abi.ClefNormParams, &norm_p, 3);
            self.ctx.dispatchThreadgroups(self.k_rmsnorm, .{ T, 1, 1 }, .{ 256, 1, 1 });
            self.ctx.barrier();

            const ffn_bytes = T_usize * FFN * @sizeOf(u16);
            const gate_out = try pa_whole.subslice(0, ffn_bytes);
            const up_out = try pb_whole.subslice(0, ffn_bytes);
            const act_out = try pc_whole.subslice(0, ffn_bytes);

            try self.dispatchLinearBf16(T, FFN, D, norm_slice, lyr.gate_proj, gate_out);
            try self.dispatchLinearBf16(T, FFN, D, norm_slice, lyr.up_proj, up_out);
            self.ctx.barrier();

            const sw_p: clef_abi.ClefSwigluParams = .{
                .n_tokens = T,
                .ffn_dim = FFN,
                ._pad0 = 0,
                ._pad1 = 0,
            };
            gate_out.setOn(self.ctx, 0);
            up_out.setOn(self.ctx, 1);
            act_out.setOn(self.ctx, 2);
            self.ctx.setParams(clef_abi.ClefSwigluParams, &sw_p, 3);
            const total_ffn: u32 = T * FFN;
            self.ctx.dispatchThreadgroups(
                self.k_swiglu,
                .{ std.math.divCeil(u32, total_ffn, 256) catch unreachable, 1, 1 },
                .{ 256, 1, 1 },
            );
            self.ctx.barrier();

            try self.dispatchLinearF32(T, D, FFN, gemm.flag_residual, act_out, lyr.down_proj, x_slice);
            self.ctx.barrier();
        }

        // 3. Fused Final `Qwen3_5RMSNorm` + `JointSchemaHead.hidden_norm` + NAX `memory_projection`
        {
            const fn_p: clef_abi.ClefFinalNormParams = .{
                .n_tokens = T,
                .d_model = D,
                .rms_eps = self.arch.rms_eps,
                .ln_eps = 1e-5,
            };
            x_slice.setOn(self.ctx, 0);
            self.final_norm_slice.setOn(self.ctx, 1);
            self.head_ln_w_slice.setOn(self.ctx, 2);
            self.head_ln_b_slice.setOn(self.ctx, 3);
            seq_hid_slice.setOn(self.ctx, 4);
            norm_slice.setOn(self.ctx, 5);
            self.ctx.setParams(clef_abi.ClefFinalNormParams, &fn_p, 6);
            self.ctx.dispatchThreadgroups(self.k_final_norm, .{ T, 1, 1 }, .{ 256, 1, 1 });
            self.ctx.barrier();

            try self.dispatchLinearF32(T, W, D, 0, norm_slice, self.head_mem_proj_slice, mem_slice);
        }

        const gpu_ms = try self.ctx.commitWait();

        var ts0: c.timespec = undefined;
        _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts0);

        const seq_hidden_host = self.scratch.seq_hidden_f32.asSlice(f32)[0 .. T_usize * D];
        const memory_host = self.scratch.memory_f32.asSlice(f32)[0 .. T_usize * W];
        const logits = try self.head.evaluateFromProjected(arena, seq_hidden_host, memory_host, self.lm_head_bf16, rec);

        var ts1: c.timespec = undefined;
        _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts1);
        const head_ms: f64 = @as(f64, @floatFromInt(ts1.sec - ts0.sec)) * 1000.0 +
            @as(f64, @floatFromInt(ts1.nsec - ts0.nsec)) / 1.0e6;

        self.total_requests += 1;
        self.last_gpu_ms = gpu_ms;
        self.last_head_ms = head_ms;

        return .{
            .logits = logits,
            .gpu_ms = gpu_ms,
            .head_ms = head_ms,
        };
    }
};

const TensorRef = struct {
    slice: metal.BufferSlice,
    bytes: []const u8,
};

fn findTensorRaw(
    shards: []const PageAlignedShard,
    views: []const safetensors.SafetensorsView,
    name: []const u8,
) ?struct { shard_idx: usize, tv: safetensors.TensorView } {
    for (views, 0..) |*v, si| {
        if (v.get(name)) |tv| {
            _ = shards;
            return .{ .shard_idx = si, .tv = tv };
        }
    }
    return null;
}

fn requireTensorBf16(
    shards: []const PageAlignedShard,
    views: []const safetensors.SafetensorsView,
    name: []const u8,
    expected_shape: []const usize,
) !TensorRef {
    const found = findTensorRaw(shards, views, name) orelse return error.MissingBackboneTensor;
    if (found.tv.dtype != .BF16) return error.UnexpectedBackboneDType;
    if (found.tv.ndim != expected_shape.len) return error.BackboneShapeMismatch;
    for (expected_shape, 0..) |dim, i| {
        if (found.tv.shape[i] != dim) return error.BackboneShapeMismatch;
    }
    const sh = &shards[found.shard_idx];
    const base_addr = @intFromPtr(sh.ptr);
    const t_addr = @intFromPtr(found.tv.data.ptr);
    const off = t_addr - base_addr;
    const bslice = try metal.BufferSlice.whole(&sh.metal_buf).subslice(off, found.tv.data.len);
    return .{ .slice = bslice, .bytes = found.tv.data };
}

fn loadBackboneShards(
    allocator: Allocator,
    ctx: metal.MetalCtx,
    model_dir: []const u8,
) !struct { shards: []PageAlignedShard, views: []safetensors.SafetensorsView } {
    const idx_path = try std.fs.path.join(allocator, &.{ model_dir, "model.safetensors.index.json" });
    defer allocator.free(idx_path);

    var shard_names: std.ArrayList([]u8) = .empty;
    defer {
        for (shard_names.items) |sn| allocator.free(sn);
        shard_names.deinit(allocator);
    }

    if (mmap.MmapRegion.openReadOnly(idx_path, .sequential)) |idx_reg| {
        defer idx_reg.deinit();
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_reg.bytes, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidIndexJson;
        const wm = parsed.value.object.get("weight_map") orelse return error.MissingWeightMap;
        if (wm != .object) return error.InvalidWeightMap;

        var it = wm.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.startsWith(u8, key, "model.visual.")) continue;
            if (entry.value_ptr.* != .string) return error.InvalidWeightMap;
            const sname = entry.value_ptr.*.string;
            var seen = false;
            for (shard_names.items) |existing| {
                if (std.mem.eql(u8, existing, sname)) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                try shard_names.append(allocator, try allocator.dupe(u8, sname));
            }
        }
        std.mem.sort([]u8, shard_names.items, {}, struct {
            fn lessThan(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lessThan);
    } else |_| {
        try shard_names.append(allocator, try allocator.dupe(u8, "model.safetensors"));
    }

    if (shard_names.items.len == 0) return error.NoBackboneShardsFound;

    var shards = try allocator.alloc(PageAlignedShard, shard_names.items.len);
    var opened: usize = 0;
    errdefer {
        for (shards[0..opened]) |*s| s.deinit();
        allocator.free(shards);
    }

    var views = try allocator.alloc(safetensors.SafetensorsView, shard_names.items.len);
    var parsed_v: usize = 0;
    errdefer {
        for (views[0..parsed_v]) |*v| v.deinit(allocator);
        allocator.free(views);
    }

    for (shard_names.items, 0..) |sname, i| {
        const spath = try std.fs.path.join(allocator, &.{ model_dir, sname });
        defer allocator.free(spath);
        shards[i] = try PageAlignedShard.openAndWrap(ctx, spath);
        opened += 1;
        views[i] = try safetensors.SafetensorsView.parse(allocator, shards[i].fileBytes());
        parsed_v += 1;
    }

    return .{ .shards = shards, .views = views };
}

fn getJsonU32(obj: std.json.ObjectMap, key: []const u8, default_val: u32) u32 {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .integer => |iv| if (iv > 0) @intCast(iv) else default_val,
        else => default_val,
    };
}

fn getJsonF32(obj: std.json.ObjectMap, key: []const u8, default_val: f32) f32 {
    const v = obj.get(key) orelse return default_val;
    return switch (v) {
        .float => |fv| @floatCast(fv),
        .integer => |iv| @floatFromInt(iv),
        else => default_val,
    };
}

fn getJsonBool(obj: std.json.ObjectMap, key: []const u8, default_val: bool) bool {
    const v = obj.get(key) orelse return default_val;
    return if (v == .bool) v.bool else default_val;
}

fn parseModelConfig(allocator: Allocator, model_dir: []const u8) !struct { arch: ArchConfig, layer_kinds: []LayerKind } {
    const cfg_path = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(cfg_path);
    const reg = try mmap.MmapRegion.openReadOnly(cfg_path, .sequential);
    defer reg.deinit();

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, reg.bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;

    const top = parsed.value.object;
    const tc = if (top.get("text_config")) |tv| (if (tv == .object) tv.object else top) else top;

    var arch: ArchConfig = .{};
    arch.vocab_size = getJsonU32(tc, "vocab_size", arch.vocab_size);
    arch.d_model = getJsonU32(tc, "hidden_size", arch.d_model);
    arch.ffn_dim = getJsonU32(tc, "intermediate_size", arch.ffn_dim);
    arch.n_layers = getJsonU32(tc, "num_hidden_layers", arch.n_layers);
    arch.n_heads = getJsonU32(tc, "num_attention_heads", arch.n_heads);
    arch.n_kv_heads = getJsonU32(tc, "num_key_value_heads", arch.n_kv_heads);
    arch.head_dim = getJsonU32(tc, "head_dim", arch.d_model / arch.n_heads);
    arch.rms_eps = getJsonF32(tc, "rms_norm_eps", arch.rms_eps);
    arch.gdn_conv_k = getJsonU32(tc, "linear_conv_kernel_dim", arch.gdn_conv_k);
    arch.gdn_n_k = getJsonU32(tc, "linear_num_key_heads", arch.gdn_n_k);
    arch.gdn_dk = getJsonU32(tc, "linear_key_head_dim", arch.gdn_dk);
    arch.gdn_n_v = getJsonU32(tc, "linear_num_value_heads", arch.gdn_n_v);
    arch.gdn_dv = getJsonU32(tc, "linear_value_head_dim", arch.gdn_dv);
    arch.tie_word_embeddings = getJsonBool(tc, "tie_word_embeddings", getJsonBool(top, "tie_word_embeddings", false));

    var partial_factor: f32 = getJsonF32(tc, "partial_rotary_factor", 0.25);
    arch.rope_theta = getJsonF32(tc, "rope_theta", arch.rope_theta);
    if (tc.get("rope_parameters")) |rp| {
        if (rp == .object) {
            partial_factor = getJsonF32(rp.object, "partial_rotary_factor", partial_factor);
            arch.rope_theta = getJsonF32(rp.object, "rope_theta", arch.rope_theta);
        }
    }
    arch.rotary_dim = @intFromFloat(@round(@as(f32, @floatFromInt(arch.head_dim)) * partial_factor));

    const kinds = try allocator.alloc(LayerKind, arch.n_layers);
    errdefer allocator.free(kinds);

    if (tc.get("layer_types")) |lt| {
        if (lt == .array and lt.array.items.len == arch.n_layers) {
            for (lt.array.items, 0..) |item, i| {
                if (item == .string and std.mem.eql(u8, item.string, "full_attention")) {
                    kinds[i] = .full_attention;
                } else {
                    kinds[i] = .linear_attention;
                }
            }
            return .{ .arch = arch, .layer_kinds = kinds };
        }
    }

    const interval = getJsonU32(tc, "full_attention_interval", 4);
    for (0..arch.n_layers) |i| {
        kinds[i] = if (interval > 0 and ((i + 1) % interval) == 0) .full_attention else .linear_attention;
    }
    return .{ .arch = arch, .layer_kinds = kinds };
}

// ============================================================================
// Synthetic Miniature Checkpoint Builder + Exact CPU FP32 Reference Parity Test
// ============================================================================

const SyntheticWriter = struct {
    const Entry = struct {
        name: []const u8,
        shape: []const usize,
        bf16_vals: []const u16,
    };

    fn writeSafetensorsFile(allocator: Allocator, path: []const u8, entries: []const Entry) !void {
        var hdr: std.ArrayList(u8) = .empty;
        defer hdr.deinit(allocator);
        try hdr.append(allocator, '{');

        var offset: usize = 0;
        for (entries, 0..) |e, idx| {
            if (idx > 0) try hdr.append(allocator, ',');
            try schema.writeJsonQuoted(&hdr, allocator, e.name);
            try hdr.appendSlice(allocator, ":{\"dtype\":\"BF16\",\"shape\":[");
            for (e.shape, 0..) |dim, di| {
                if (di > 0) try hdr.append(allocator, ',');
                var dbuf: [24]u8 = undefined;
                try hdr.appendSlice(allocator, std.fmt.bufPrint(&dbuf, "{d}", .{dim}) catch unreachable);
            }
            const end_off = offset + e.bf16_vals.len * 2;
            var obuf: [64]u8 = undefined;
            try hdr.appendSlice(
                allocator,
                std.fmt.bufPrint(&obuf, "],\"data_offsets\":[{d},{d}]}}", .{ offset, end_off }) catch unreachable,
            );
            offset = end_off;
        }
        try hdr.append(allocator, '}');
        while ((8 + hdr.items.len) % 8 != 0) {
            try hdr.append(allocator, ' ');
        }

        const total_bytes = 8 + hdr.items.len + offset;
        const out = try allocator.alloc(u8, total_bytes);
        defer allocator.free(out);
        std.mem.writeInt(u64, out[0..8], @intCast(hdr.items.len), .little);
        @memcpy(out[8 .. 8 + hdr.items.len], hdr.items);

        var w_off: usize = 8 + hdr.items.len;
        for (entries) |e| {
            for (e.bf16_vals) |bits| {
                std.mem.writeInt(u16, out[w_off..][0..2], bits, .little);
                w_off += 2;
            }
        }

        const path_z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(path_z);
        const fd = c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
        if (fd < 0) return error.TestFileWriteFailed;
        defer _ = c.close(fd);
        var written: usize = 0;
        while (written < out.len) {
            const rc = c.write(fd, out[written..].ptr, out.len - written);
            if (rc <= 0) return error.TestFileWriteFailed;
            written += @intCast(rc);
        }
    }
};

fn fillDetBf16(allocator: Allocator, count: usize, seed: u64, scale: f32, bias: f32) ![]u16 {
    var prng = std.Random.DefaultPrng.init(seed);
    const rnd = prng.random();
    const out = try allocator.alloc(u16, count);
    for (out) |*b| {
        const v = (rnd.float(f32) * 2.0 - 1.0) * scale + bias;
        b.* = joint_head.f32ToBf16(v);
    }
    return out;
}

fn cpuRmsNorm1pW(x: []const f32, w_bf16: []const u16, out: []f32, rows: usize, dim: usize, eps: f32) void {
    for (0..rows) |r| {
        const xr = x[r * dim .. (r + 1) * dim];
        const yr = out[r * dim .. (r + 1) * dim];
        var sq: f32 = 0.0;
        for (xr) |v| sq += v * v;
        const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(dim)) + eps);
        for (0..dim) |d| {
            const h = xr[d] * inv * (1.0 + joint_head.bf16ToF32(w_bf16[d]));
            yr[d] = joint_head.bf16ToF32(joint_head.f32ToBf16(h));
        }
    }
}

fn cpuMatmulBf16(a: []const f32, w_bf16: []const u16, out: []f32, M: usize, N: usize, K: usize, round_bf16: bool, residual: bool) void {
    for (0..M) |m| {
        for (0..N) |n| {
            var acc: f32 = 0.0;
            const arow = a[m * K .. (m + 1) * K];
            const wrow = w_bf16[n * K .. (n + 1) * K];
            for (0..K) |k| {
                acc += arow[k] * joint_head.bf16ToF32(wrow[k]);
            }
            if (residual) acc += out[m * N + n];
            out[m * N + n] = if (round_bf16) joint_head.bf16ToF32(joint_head.f32ToBf16(acc)) else acc;
        }
    }
}

test "Clef Metal 4.0 NAX hybrid GDN + Full-Attention + JointSchemaHead matches exact CPU FP32 reference" {
    var arena_inst = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena_inst.deinit();
    const arena = arena_inst.allocator();

    // Create an isolated synthetic 2-layer Clef model dir (`D=64, FFN=128, n_heads=2, n_kv=1, hd=32, GDN n_k=1, n_v=2, dk=32, dv=32`)
    var dir_buf: [256]u8 = undefined;
    const tmp_dir = try std.fmt.bufPrint(&dir_buf, "/tmp/kiln_clef_test_{d}", .{std.c.getpid()});
    const tmp_dir_z = try arena.dupeSentinel(u8, tmp_dir, 0);
    _ = c.mkdir(tmp_dir_z.ptr, 0o755);
    defer {
        // Best-effort cleanup of temp test files
        for ([_][]const u8{
            "config.json",
            "joint_head_config.json",
            "tokenizer.json",
            "model.safetensors",
            "joint_head.safetensors",
        }) |fn_name| {
            if (std.fs.path.joinZ(arena, &.{ tmp_dir, fn_name })) |pz| {
                _ = c.unlink(pz.ptr);
            } else |_| {}
        }
        _ = c.rmdir(tmp_dir_z.ptr);
    }

    // 1. Write synthetic `config.json`, `joint_head_config.json`, and `tokenizer.json`
    const cfg_json =
        \\{
        \\  "text_config": {
        \\    "vocab_size": 264,
        \\    "hidden_size": 64,
        \\    "intermediate_size": 128,
        \\    "num_hidden_layers": 2,
        \\    "num_attention_heads": 2,
        \\    "num_key_value_heads": 1,
        \\    "head_dim": 32,
        \\    "partial_rotary_factor": 0.5,
        \\    "rope_theta": 10000000.0,
        \\    "rms_norm_eps": 1e-6,
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_num_key_heads": 1,
        \\    "linear_key_head_dim": 32,
        \\    "linear_num_value_heads": 2,
        \\    "linear_value_head_dim": 32,
        \\    "layer_types": ["linear_attention", "full_attention"],
        \\    "tie_word_embeddings": false
        \\  }
        \\}
    ;
    const head_cfg_json =
        \\{"hidden_size":64,"width":32,"routing_layers":1,"layers":1,"heads":4,"feedforward":64}
    ;

    // Build complete 256-byte ByteLevel vocab + 4 special tokens (`260` total < `264`)
    var tok_json: std.ArrayList(u8) = .empty;
    try tok_json.appendSlice(arena, "{\"added_tokens\":[{\"id\":256,\"content\":\"<|im_start|>\",\"special\":true},{\"id\":257,\"content\":\"<|im_end|>\",\"special\":true},{\"id\":258,\"content\":\"<think>\",\"special\":false},{\"id\":259,\"content\":\"</think>\",\"special\":false}],\"model\":{\"type\":\"BPE\",\"ignore_merges\":false,\"vocab\":{");
    for (0..256) |b| {
        if (b > 0) try tok_json.append(arena, ',');
        const cp = tokenizer_mod.byte_level_tables.byte_to_unicode[b];
        var u8_buf: [4]u8 = undefined;
        const ulen = std.unicode.utf8Encode(cp, &u8_buf) catch unreachable;
        try schema.writeJsonQuoted(&tok_json, arena, u8_buf[0..ulen]);
        var ibuf: [16]u8 = undefined;
        try tok_json.appendSlice(arena, std.fmt.bufPrint(&ibuf, ":{d}", .{b}) catch unreachable);
    }
    try tok_json.appendSlice(arena, "},\"merges\":[]}}");

    const writeText = struct {
        fn call(a: Allocator, dir: []const u8, name: []const u8, body: []const u8) !void {
            const pz = try std.fs.path.joinZ(a, &.{ dir, name });
            const fd = c.open(pz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(c.mode_t, 0o644));
            if (fd < 0) return error.TestFileWriteFailed;
            defer _ = c.close(fd);
            _ = c.write(fd, body.ptr, body.len);
        }
    }.call;

    try writeText(arena, tmp_dir, "config.json", cfg_json);
    try writeText(arena, tmp_dir, "joint_head_config.json", head_cfg_json);
    try writeText(arena, tmp_dir, "tokenizer.json", tok_json.items);

    // 2. Generate deterministic BF16 weights for 2-layer backbone + `JointSchemaHead`
    const V: usize = 264;
    const D: usize = 64;
    const FFN: usize = 128;
    const W: usize = 32;
    const H_FF: usize = 64;

    const w_embed = try fillDetBf16(arena, V * D, 101, 0.15, 0.0);
    const w_lm_head = try fillDetBf16(arena, V * D, 102, 0.15, 0.0);
    const w_final_norm = try fillDetBf16(arena, D, 103, 0.05, 0.0);

    // Layer 0 (GDN: `qkv = 2*32 + 2*32 = 128`, `val = 64`, `n_v = 2`, `dv = 32`)
    const l0_in_norm = try fillDetBf16(arena, D, 201, 0.05, 0.0);
    const l0_qkv = try fillDetBf16(arena, 128 * D, 202, 0.12, 0.0);
    const l0_conv = try fillDetBf16(arena, 128 * 4, 203, 0.25, 0.0);
    const l0_z = try fillDetBf16(arena, 64 * D, 204, 0.12, 0.0);
    const l0_a = try fillDetBf16(arena, 2 * D, 205, 0.10, 0.0);
    const l0_b = try fillDetBf16(arena, 2 * D, 206, 0.10, 0.0);
    const l0_alog = try fillDetBf16(arena, 2, 207, 0.30, -0.5);
    const l0_dt = try fillDetBf16(arena, 2, 208, 0.20, 0.5);
    const l0_gnorm = try fillDetBf16(arena, 32, 209, 0.10, 1.0);
    const l0_out = try fillDetBf16(arena, D * 64, 210, 0.12, 0.0);
    const l0_post_norm = try fillDetBf16(arena, D, 211, 0.05, 0.0);
    const l0_gate = try fillDetBf16(arena, FFN * D, 212, 0.12, 0.0);
    const l0_up = try fillDetBf16(arena, FFN * D, 213, 0.12, 0.0);
    const l0_down = try fillDetBf16(arena, D * FFN, 214, 0.12, 0.0);

    // Layer 1 (FullAttn: `2*q_dim = 128`, `kv_dim = 32`, `head_dim = 32`, `rotary_dim = 16`)
    const l1_in_norm = try fillDetBf16(arena, D, 301, 0.05, 0.0);
    const l1_q = try fillDetBf16(arena, 128 * D, 302, 0.12, 0.0);
    const l1_k = try fillDetBf16(arena, 32 * D, 303, 0.12, 0.0);
    const l1_v = try fillDetBf16(arena, 32 * D, 304, 0.12, 0.0);
    const l1_o = try fillDetBf16(arena, D * 64, 305, 0.12, 0.0);
    const l1_qn = try fillDetBf16(arena, 32, 306, 0.05, 0.0);
    const l1_kn = try fillDetBf16(arena, 32, 307, 0.05, 0.0);
    const l1_post_norm = try fillDetBf16(arena, D, 308, 0.05, 0.0);
    const l1_gate = try fillDetBf16(arena, FFN * D, 309, 0.12, 0.0);
    const l1_up = try fillDetBf16(arena, FFN * D, 310, 0.12, 0.0);
    const l1_down = try fillDetBf16(arena, D * FFN, 311, 0.12, 0.0);

    const model_entries = [_]SyntheticWriter.Entry{
        .{ .name = "lm_head.weight", .shape = &.{ V, D }, .bf16_vals = w_lm_head },
        .{ .name = "model.language_model.embed_tokens.weight", .shape = &.{ V, D }, .bf16_vals = w_embed },
        .{ .name = "model.language_model.norm.weight", .shape = &.{D}, .bf16_vals = w_final_norm },
        .{ .name = "model.language_model.layers.0.input_layernorm.weight", .shape = &.{D}, .bf16_vals = l0_in_norm },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", .shape = &.{ 128, D }, .bf16_vals = l0_qkv },
        .{ .name = "model.language_model.layers.0.linear_attn.conv1d.weight", .shape = &.{ 128, 1, 4 }, .bf16_vals = l0_conv },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_z.weight", .shape = &.{ 64, D }, .bf16_vals = l0_z },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_a.weight", .shape = &.{ 2, D }, .bf16_vals = l0_a },
        .{ .name = "model.language_model.layers.0.linear_attn.in_proj_b.weight", .shape = &.{ 2, D }, .bf16_vals = l0_b },
        .{ .name = "model.language_model.layers.0.linear_attn.A_log", .shape = &.{2}, .bf16_vals = l0_alog },
        .{ .name = "model.language_model.layers.0.linear_attn.dt_bias", .shape = &.{2}, .bf16_vals = l0_dt },
        .{ .name = "model.language_model.layers.0.linear_attn.norm.weight", .shape = &.{32}, .bf16_vals = l0_gnorm },
        .{ .name = "model.language_model.layers.0.linear_attn.out_proj.weight", .shape = &.{ D, 64 }, .bf16_vals = l0_out },
        .{ .name = "model.language_model.layers.0.post_attention_layernorm.weight", .shape = &.{D}, .bf16_vals = l0_post_norm },
        .{ .name = "model.language_model.layers.0.mlp.gate_proj.weight", .shape = &.{ FFN, D }, .bf16_vals = l0_gate },
        .{ .name = "model.language_model.layers.0.mlp.up_proj.weight", .shape = &.{ FFN, D }, .bf16_vals = l0_up },
        .{ .name = "model.language_model.layers.0.mlp.down_proj.weight", .shape = &.{ D, FFN }, .bf16_vals = l0_down },
        .{ .name = "model.language_model.layers.1.input_layernorm.weight", .shape = &.{D}, .bf16_vals = l1_in_norm },
        .{ .name = "model.language_model.layers.1.self_attn.q_proj.weight", .shape = &.{ 128, D }, .bf16_vals = l1_q },
        .{ .name = "model.language_model.layers.1.self_attn.k_proj.weight", .shape = &.{ 32, D }, .bf16_vals = l1_k },
        .{ .name = "model.language_model.layers.1.self_attn.v_proj.weight", .shape = &.{ 32, D }, .bf16_vals = l1_v },
        .{ .name = "model.language_model.layers.1.self_attn.o_proj.weight", .shape = &.{ D, 64 }, .bf16_vals = l1_o },
        .{ .name = "model.language_model.layers.1.self_attn.q_norm.weight", .shape = &.{32}, .bf16_vals = l1_qn },
        .{ .name = "model.language_model.layers.1.self_attn.k_norm.weight", .shape = &.{32}, .bf16_vals = l1_kn },
        .{ .name = "model.language_model.layers.1.post_attention_layernorm.weight", .shape = &.{D}, .bf16_vals = l1_post_norm },
        .{ .name = "model.language_model.layers.1.mlp.gate_proj.weight", .shape = &.{ FFN, D }, .bf16_vals = l1_gate },
        .{ .name = "model.language_model.layers.1.mlp.up_proj.weight", .shape = &.{ FFN, D }, .bf16_vals = l1_up },
        .{ .name = "model.language_model.layers.1.mlp.down_proj.weight", .shape = &.{ D, FFN }, .bf16_vals = l1_down },
    };
    const model_st_path = try std.fs.path.join(arena, &.{ tmp_dir, "model.safetensors" });
    try SyntheticWriter.writeSafetensorsFile(arena, model_st_path, &model_entries);

    // JointHead weights (`W=32, H_FF=64, routing_layers=1, layers=1`)
    const head_entries = [_]SyntheticWriter.Entry{
        .{ .name = "hidden_norm.weight", .shape = &.{D}, .bf16_vals = try fillDetBf16(arena, D, 401, 0.1, 1.0) },
        .{ .name = "hidden_norm.bias", .shape = &.{D}, .bf16_vals = try fillDetBf16(arena, D, 402, 0.05, 0.0) },
        .{ .name = "memory_projection.weight", .shape = &.{ W, D }, .bf16_vals = try fillDetBf16(arena, W * D, 403, 0.15, 0.0) },
        .{ .name = "question_projection.weight", .shape = &.{ W, D }, .bf16_vals = try fillDetBf16(arena, W * D, 404, 0.15, 0.0) },
        .{ .name = "option_question_projection.weight", .shape = &.{ W, D }, .bf16_vals = try fillDetBf16(arena, W * D, 405, 0.15, 0.0) },
        .{ .name = "global_projection.weight", .shape = &.{ W, D }, .bf16_vals = try fillDetBf16(arena, W * D, 406, 0.15, 0.0) },
        .{ .name = "option_context_projection.weight", .shape = &.{ W, D }, .bf16_vals = try fillDetBf16(arena, W * D, 407, 0.15, 0.0) },
        .{ .name = "option_lexical_projection.weight", .shape = &.{ W, D }, .bf16_vals = try fillDetBf16(arena, W * D, 408, 0.15, 0.0) },
        .{ .name = "type_embedding.weight", .shape = &.{ 3, W }, .bf16_vals = try fillDetBf16(arena, 3 * W, 409, 0.1, 0.0) },
        .{ .name = "evidence_layers.0.query_norm.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 410, 0.1, 1.0) },
        .{ .name = "evidence_layers.0.query_norm.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 411, 0.05, 0.0) },
        .{ .name = "evidence_layers.0.memory_norm.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 412, 0.1, 1.0) },
        .{ .name = "evidence_layers.0.memory_norm.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 413, 0.05, 0.0) },
        .{ .name = "evidence_layers.0.attention.in_proj_weight", .shape = &.{ 3 * W, W }, .bf16_vals = try fillDetBf16(arena, 3 * W * W, 414, 0.15, 0.0) },
        .{ .name = "evidence_layers.0.attention.in_proj_bias", .shape = &.{3 * W}, .bf16_vals = try fillDetBf16(arena, 3 * W, 415, 0.05, 0.0) },
        .{ .name = "evidence_layers.0.attention.out_proj.weight", .shape = &.{ W, W }, .bf16_vals = try fillDetBf16(arena, W * W, 416, 0.15, 0.0) },
        .{ .name = "evidence_layers.0.attention.out_proj.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 417, 0.05, 0.0) },
        .{ .name = "evidence_layers.0.feedforward_norm.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 418, 0.1, 1.0) },
        .{ .name = "evidence_layers.0.feedforward_norm.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 419, 0.05, 0.0) },
        .{ .name = "evidence_layers.0.feedforward.0.weight", .shape = &.{ H_FF, W }, .bf16_vals = try fillDetBf16(arena, H_FF * W, 420, 0.15, 0.0) },
        .{ .name = "evidence_layers.0.feedforward.0.bias", .shape = &.{H_FF}, .bf16_vals = try fillDetBf16(arena, H_FF, 421, 0.05, 0.0) },
        .{ .name = "evidence_layers.0.feedforward.3.weight", .shape = &.{ W, H_FF }, .bf16_vals = try fillDetBf16(arena, W * H_FF, 422, 0.15, 0.0) },
        .{ .name = "evidence_layers.0.feedforward.3.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 423, 0.05, 0.0) },
        .{ .name = "option_summary_norm.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 424, 0.1, 1.0) },
        .{ .name = "option_summary_norm.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 425, 0.05, 0.0) },
        .{ .name = "layers.0.norm1.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 426, 0.1, 1.0) },
        .{ .name = "layers.0.norm1.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 427, 0.05, 0.0) },
        .{ .name = "layers.0.self_attn.in_proj_weight", .shape = &.{ 3 * W, W }, .bf16_vals = try fillDetBf16(arena, 3 * W * W, 428, 0.15, 0.0) },
        .{ .name = "layers.0.self_attn.in_proj_bias", .shape = &.{3 * W}, .bf16_vals = try fillDetBf16(arena, 3 * W, 429, 0.05, 0.0) },
        .{ .name = "layers.0.self_attn.out_proj.weight", .shape = &.{ W, W }, .bf16_vals = try fillDetBf16(arena, W * W, 430, 0.15, 0.0) },
        .{ .name = "layers.0.self_attn.out_proj.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 431, 0.05, 0.0) },
        .{ .name = "layers.0.norm2.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 432, 0.1, 1.0) },
        .{ .name = "layers.0.norm2.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 433, 0.05, 0.0) },
        .{ .name = "layers.0.multihead_attn.in_proj_weight", .shape = &.{ 3 * W, W }, .bf16_vals = try fillDetBf16(arena, 3 * W * W, 434, 0.15, 0.0) },
        .{ .name = "layers.0.multihead_attn.in_proj_bias", .shape = &.{3 * W}, .bf16_vals = try fillDetBf16(arena, 3 * W, 435, 0.05, 0.0) },
        .{ .name = "layers.0.multihead_attn.out_proj.weight", .shape = &.{ W, W }, .bf16_vals = try fillDetBf16(arena, W * W, 436, 0.15, 0.0) },
        .{ .name = "layers.0.multihead_attn.out_proj.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 437, 0.05, 0.0) },
        .{ .name = "layers.0.norm3.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 438, 0.1, 1.0) },
        .{ .name = "layers.0.norm3.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 439, 0.05, 0.0) },
        .{ .name = "layers.0.linear1.weight", .shape = &.{ H_FF, W }, .bf16_vals = try fillDetBf16(arena, H_FF * W, 440, 0.15, 0.0) },
        .{ .name = "layers.0.linear1.bias", .shape = &.{H_FF}, .bf16_vals = try fillDetBf16(arena, H_FF, 441, 0.05, 0.0) },
        .{ .name = "layers.0.linear2.weight", .shape = &.{ W, H_FF }, .bf16_vals = try fillDetBf16(arena, W * H_FF, 442, 0.15, 0.0) },
        .{ .name = "layers.0.linear2.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 443, 0.05, 0.0) },
        .{ .name = "field_norm.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 444, 0.1, 1.0) },
        .{ .name = "field_norm.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 445, 0.05, 0.0) },
        .{ .name = "option_norm.weight", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 446, 0.1, 1.0) },
        .{ .name = "option_norm.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 447, 0.05, 0.0) },
        .{ .name = "residual_scorer.0.weight", .shape = &.{ W, 4 * W }, .bf16_vals = try fillDetBf16(arena, W * 4 * W, 448, 0.15, 0.0) },
        .{ .name = "residual_scorer.0.bias", .shape = &.{W}, .bf16_vals = try fillDetBf16(arena, W, 449, 0.05, 0.0) },
        .{ .name = "residual_scorer.3.weight", .shape = &.{ 1, W }, .bf16_vals = try fillDetBf16(arena, W, 450, 0.15, 0.0) },
        .{ .name = "residual_scorer.3.bias", .shape = &.{1}, .bf16_vals = try fillDetBf16(arena, 1, 451, 0.05, 0.0) },
        .{ .name = "prior_logit_scale", .shape = &.{}, .bf16_vals = &.{joint_head.f32ToBf16(1.2)} },
        .{ .name = "joint_logit_scale", .shape = &.{}, .bf16_vals = &.{joint_head.f32ToBf16(1.5)} },
        .{ .name = "residual_gate", .shape = &.{}, .bf16_vals = &.{joint_head.f32ToBf16(0.4)} },
    };
    const head_st_path = try std.fs.path.join(arena, &.{ tmp_dir, "joint_head.safetensors" });
    try SyntheticWriter.writeSafetensorsFile(arena, head_st_path, &head_entries);

    // 3. Boot Metal 4.0 GPU `Engine`
    const opts = @import("test_options");
    const metallib_z = try arena.dupeSentinel(u8, opts.metallib, 0);
    var eng = try Engine.init(std.testing.allocator, metallib_z, tmp_dir, .{ .max_ctx = 2048 });
    defer eng.deinit();

    // 4. Encode a multi-question (`noul` + `choice` + `score`) `/v1/systemone` request
    const req_str =
        \\{
        \\  "model": "clef-flash",
        \\  "state": {"msg": "Checkout errors", "count": 5},
        \\  "questions": {
        \\    "urgent": {"type": "noul", "instructions": "Urgent?"},
        \\    "team": {"type": "choice", "criteria": {"ops": "Outage", "bill": "Billing"}},
        \\    "sev": {"type": "score", "criteria": ["Low", "Med", "High"]}
        \\  }
        \\}
    ;
    var parsed_req = try std.json.parseFromSlice(std.json.Value, arena, req_str, .{});
    defer parsed_req.deinit();
    var rec = try schema.encodeSystemOneObject(arena, &eng.tok, parsed_req.value.object, 2048, null);
    defer rec.deinit(arena);

    const gpu_res = try eng.evaluateRecord(arena, &rec);

    // 5. Independent exact CPU FP32 reference forward pass over the 2-layer hybrid backbone
    const T = rec.input_ids.len;
    const x_cpu = try arena.alloc(f32, T * D);
    for (rec.input_ids, 0..) |tid, t| {
        for (0..D) |d| {
            x_cpu[t * D + d] = joint_head.bf16ToF32(w_embed[@as(usize, tid) * D + d]);
        }
    }

    const norm_cpu = try arena.alloc(f32, T * D);

    // Layer 0: GatedDeltaNet (`linear_attention`)
    {
        cpuRmsNorm1pW(x_cpu, l0_in_norm, norm_cpu, T, D, 1e-6);
        const qkv = try arena.alloc(f32, T * 128);
        const z = try arena.alloc(f32, T * 64);
        const a = try arena.alloc(f32, T * 2);
        const b = try arena.alloc(f32, T * 2);
        cpuMatmulBf16(norm_cpu, l0_qkv, qkv, T, 128, D, true, false);
        cpuMatmulBf16(norm_cpu, l0_z, z, T, 64, D, true, false);
        cpuMatmulBf16(norm_cpu, l0_a, a, T, 2, D, false, false);
        cpuMatmulBf16(norm_cpu, l0_b, b, T, 2, D, false, false);

        // Causal conv1d (k=4) + SiLU -> BF16
        const conv = try arena.alloc(f32, T * 128);
        for (0..T) |t| {
            for (0..128) |ch| {
                var acc = joint_head.bf16ToF32(l0_conv[ch * 4 + 3]) * qkv[t * 128 + ch];
                if (t >= 1) acc += joint_head.bf16ToF32(l0_conv[ch * 4 + 2]) * qkv[(t - 1) * 128 + ch];
                if (t >= 2) acc += joint_head.bf16ToF32(l0_conv[ch * 4 + 1]) * qkv[(t - 2) * 128 + ch];
                if (t >= 3) acc += joint_head.bf16ToF32(l0_conv[ch * 4 + 0]) * qkv[(t - 3) * 128 + ch];
                const s = acc / (1.0 + @exp(-acc));
                conv[t * 128 + ch] = joint_head.bf16ToF32(joint_head.f32ToBf16(s));
            }
        }

        // Recurrent GDN scan (`n_k=1, dk=32, n_v=2, dv=32`)
        const y_scan = try arena.alloc(f32, T * 64);
        for (0..2) |hv| {
            var S: [32][32]f32 = @splat(@splat(0.0));
            const neg_A = -@exp(joint_head.bf16ToF32(l0_alog[hv]));
            const dt_b = joint_head.bf16ToF32(l0_dt[hv]);
            for (0..T) |t| {
                const row = conv[t * 128 .. (t + 1) * 128];
                var q_vec: [32]f32 = undefined;
                var k_vec: [32]f32 = undefined;
                var q_sq: f32 = 0.0;
                var k_sq: f32 = 0.0;
                for (0..32) |ki| {
                    q_vec[ki] = row[ki];
                    k_vec[ki] = row[32 + ki];
                    q_sq += q_vec[ki] * q_vec[ki];
                    k_sq += k_vec[ki] * k_vec[ki];
                }
                const q_scale = (1.0 / @sqrt(q_sq + 1e-6)) * (1.0 / @sqrt(@as(f32, 32.0)));
                const k_scale = 1.0 / @sqrt(k_sq + 1e-6);
                for (0..32) |ki| {
                    q_vec[ki] *= q_scale;
                    k_vec[ki] *= k_scale;
                }
                const x_sp = a[t * 2 + hv] + dt_b;
                const sp = if (x_sp > 20.0) x_sp else @log(1.0 + @exp(x_sp));
                const decay = @exp(neg_A * sp);
                const beta = 1.0 / (1.0 + @exp(-b[t * 2 + hv]));

                for (0..32) |vi| {
                    const vt = row[64 + hv * 32 + vi];
                    var kv_mem: f32 = 0.0;
                    for (0..32) |ki| {
                        S[vi][ki] *= decay;
                        kv_mem += S[vi][ki] * k_vec[ki];
                    }
                    const delta = (vt - kv_mem) * beta;
                    var yv: f32 = 0.0;
                    for (0..32) |ki| {
                        S[vi][ki] += delta * k_vec[ki];
                        yv += S[vi][ki] * q_vec[ki];
                    }
                    y_scan[(t * 2 + hv) * 32 + vi] = joint_head.bf16ToF32(joint_head.f32ToBf16(yv));
                }
            }
        }

        // Qwen3_5RMSNormGated (`silu(z)`)
        const y_gated = try arena.alloc(f32, T * 64);
        for (0..T) |t| {
            for (0..2) |hv| {
                const off = (t * 2 + hv) * 32;
                var sq: f32 = 0.0;
                for (0..32) |d| sq += y_scan[off + d] * y_scan[off + d];
                const inv = 1.0 / @sqrt(sq / 32.0 + 1e-6);
                for (0..32) |d| {
                    const nrm = joint_head.bf16ToF32(joint_head.f32ToBf16(y_scan[off + d] * inv)) * joint_head.bf16ToF32(l0_gnorm[d]);
                    const zv = z[off + d];
                    const silu_z = zv / (1.0 + @exp(-zv));
                    y_gated[off + d] = joint_head.bf16ToF32(joint_head.f32ToBf16(nrm * silu_z));
                }
            }
        }
        cpuMatmulBf16(y_gated, l0_out, x_cpu, T, D, 64, false, true);

        // Layer 0 MLP
        cpuRmsNorm1pW(x_cpu, l0_post_norm, norm_cpu, T, D, 1e-6);
        const g_mlp = try arena.alloc(f32, T * FFN);
        const u_mlp = try arena.alloc(f32, T * FFN);
        const act_mlp = try arena.alloc(f32, T * FFN);
        cpuMatmulBf16(norm_cpu, l0_gate, g_mlp, T, FFN, D, true, false);
        cpuMatmulBf16(norm_cpu, l0_up, u_mlp, T, FFN, D, true, false);
        for (0..T * FFN) |idx| {
            const gv = g_mlp[idx];
            const sv = (gv / (1.0 + @exp(-gv))) * u_mlp[idx];
            act_mlp[idx] = joint_head.bf16ToF32(joint_head.f32ToBf16(sv));
        }
        cpuMatmulBf16(act_mlp, l0_down, x_cpu, T, D, FFN, false, true);
    }

    // Layer 1: Full-Attention (`n_heads=2, n_kv=1, hd=32, rotary_dim=16`)
    {
        cpuRmsNorm1pW(x_cpu, l1_in_norm, norm_cpu, T, D, 1e-6);
        const q_proj = try arena.alloc(f32, T * 128);
        const k_raw = try arena.alloc(f32, T * 32);
        const v_raw = try arena.alloc(f32, T * 32);
        cpuMatmulBf16(norm_cpu, l1_q, q_proj, T, 128, D, true, false);
        cpuMatmulBf16(norm_cpu, l1_k, k_raw, T, 32, D, true, false);
        cpuMatmulBf16(norm_cpu, l1_v, v_raw, T, 32, D, true, false);

        const q_rot = try arena.alloc(f32, T * 64);
        const gate = try arena.alloc(f32, T * 64);
        const k_rot = try arena.alloc(f32, T * 32);

        for (0..T) |t| {
            for (0..2) |h| {
                const src = q_proj[(t * 2 + h) * 64 .. (t * 2 + h + 1) * 64];
                @memcpy(gate[(t * 2 + h) * 32 .. (t * 2 + h + 1) * 32], src[32..64]);
                var tmp: [32]f32 = undefined;
                var sq: f32 = 0.0;
                for (0..32) |d| sq += src[d] * src[d];
                const inv = 1.0 / @sqrt(sq / 32.0 + 1e-6);
                for (0..32) |d| {
                    tmp[d] = joint_head.bf16ToF32(joint_head.f32ToBf16(src[d] * inv * (1.0 + joint_head.bf16ToF32(l1_qn[d]))));
                }
                const dst = q_rot[(t * 2 + h) * 32 .. (t * 2 + h + 1) * 32];
                for (0..32) |d| {
                    var v = tmp[d];
                    if (d < 8) {
                        const freq = 1.0 / std.math.pow(f32, 10_000_000.0, @as(f32, @floatFromInt(2 * d)) / 16.0);
                        const ang = @as(f32, @floatFromInt(t)) * freq;
                        v = tmp[d] * @cos(ang) - tmp[d + 8] * @sin(ang);
                    } else if (d < 16) {
                        const p = d - 8;
                        const freq = 1.0 / std.math.pow(f32, 10_000_000.0, @as(f32, @floatFromInt(2 * p)) / 16.0);
                        const ang = @as(f32, @floatFromInt(t)) * freq;
                        v = tmp[d] * @cos(ang) + tmp[p] * @sin(ang);
                    }
                    dst[d] = joint_head.bf16ToF32(joint_head.f32ToBf16(v));
                }
            }
            // K norm + RoPE
            {
                const src = k_raw[t * 32 .. (t + 1) * 32];
                var tmp: [32]f32 = undefined;
                var sq: f32 = 0.0;
                for (0..32) |d| sq += src[d] * src[d];
                const inv = 1.0 / @sqrt(sq / 32.0 + 1e-6);
                for (0..32) |d| {
                    tmp[d] = joint_head.bf16ToF32(joint_head.f32ToBf16(src[d] * inv * (1.0 + joint_head.bf16ToF32(l1_kn[d]))));
                }
                const dst = k_rot[t * 32 .. (t + 1) * 32];
                for (0..32) |d| {
                    var v = tmp[d];
                    if (d < 8) {
                        const freq = 1.0 / std.math.pow(f32, 10_000_000.0, @as(f32, @floatFromInt(2 * d)) / 16.0);
                        const ang = @as(f32, @floatFromInt(t)) * freq;
                        v = tmp[d] * @cos(ang) - tmp[d + 8] * @sin(ang);
                    } else if (d < 16) {
                        const p = d - 8;
                        const freq = 1.0 / std.math.pow(f32, 10_000_000.0, @as(f32, @floatFromInt(2 * p)) / 16.0);
                        const ang = @as(f32, @floatFromInt(t)) * freq;
                        v = tmp[d] * @cos(ang) + tmp[p] * @sin(ang);
                    }
                    dst[d] = joint_head.bf16ToF32(joint_head.f32ToBf16(v));
                }
            }
        }

        const attn_out = try arena.alloc(f32, T * 64);
        const scale: f32 = 1.0 / @sqrt(@as(f32, 32.0));
        for (0..T) |t| {
            for (0..2) |h| {
                const qv = q_rot[(t * 2 + h) * 32 .. (t * 2 + h + 1) * 32];
                const sc = try arena.alloc(f32, t + 1);
                var max_s: f32 = -std.math.inf(f32);
                for (0..t + 1) |s| {
                    var dp: f32 = 0.0;
                    const kv = k_rot[s * 32 .. (s + 1) * 32];
                    for (0..32) |d| dp += qv[d] * kv[d];
                    sc[s] = dp * scale;
                    if (sc[s] > max_s) max_s = sc[s];
                }
                var sum_e: f32 = 0.0;
                for (sc) |*sv| {
                    sv.* = @exp(sv.* - max_s);
                    sum_e += sv.*;
                }
                for (0..32) |d| {
                    var acc_v: f32 = 0.0;
                    for (0..t + 1) |s| {
                        acc_v += (sc[s] / sum_e) * v_raw[s * 32 + d];
                    }
                    const g = gate[(t * 2 + h) * 32 + d];
                    const sig_g = 1.0 / (1.0 + @exp(-g));
                    attn_out[(t * 2 + h) * 32 + d] = joint_head.bf16ToF32(joint_head.f32ToBf16(acc_v * sig_g));
                }
            }
        }
        cpuMatmulBf16(attn_out, l1_o, x_cpu, T, D, 64, false, true);

        // Layer 1 MLP
        cpuRmsNorm1pW(x_cpu, l1_post_norm, norm_cpu, T, D, 1e-6);
        const g_mlp = try arena.alloc(f32, T * FFN);
        const u_mlp = try arena.alloc(f32, T * FFN);
        const act_mlp = try arena.alloc(f32, T * FFN);
        cpuMatmulBf16(norm_cpu, l1_gate, g_mlp, T, FFN, D, true, false);
        cpuMatmulBf16(norm_cpu, l1_up, u_mlp, T, FFN, D, true, false);
        for (0..T * FFN) |idx| {
            const gv = g_mlp[idx];
            const sv = (gv / (1.0 + @exp(-gv))) * u_mlp[idx];
            act_mlp[idx] = joint_head.bf16ToF32(joint_head.f32ToBf16(sv));
        }
        cpuMatmulBf16(act_mlp, l1_down, x_cpu, T, D, FFN, false, true);
    }

    // Final RMSNorm -> `JointHead.evaluateFromRawHidden`
    const last_hidden_cpu = try arena.alloc(f32, T * D);
    cpuRmsNorm1pW(x_cpu, w_final_norm, last_hidden_cpu, T, D, 1e-6);
    const cpu_logits = try eng.head.evaluateFromRawHidden(arena, last_hidden_cpu, w_lm_head, &rec);

    // 6. Verify tight probability parity (`|dP| < 2e-3`) across all 3 question types!
    for (gpu_res.logits, cpu_logits) |gl, cl| {
        try std.testing.expectEqual(gl.len, cl.len);
        const gp = try arena.alloc(f64, gl.len);
        const cp = try arena.alloc(f64, cl.len);
        schema.softmaxInPlace(gl, gp);
        schema.softmaxInPlace(cl, cp);
        for (gp, cp) |p_gpu, p_cpu| {
            try std.testing.expect(@abs(p_gpu - p_cpu) < 2.0e-3);
        }
    }
}
