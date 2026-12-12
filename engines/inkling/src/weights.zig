const std = @import("std");
const specs = @import("specs.zig");
const st_mod = @import("safetensors.zig");

pub const Arch = specs.Arch;
pub const QuantMode = specs.QuantMode;
pub const BufRef = specs.BufRef;
pub const QuantLinearRef = specs.QuantLinearRef;
pub const ExpertProjRef = specs.ExpertProjRef;
pub const DType = st_mod.DType;
pub const TensorInfo = st_mod.TensorInfo;
pub const SafetensorSet = st_mod.SafetensorSet;

pub const tensor_align: usize = 256;
pub const page_align: usize = 16384;
pub const copy_chunk_bytes: usize = 64 * 1024 * 1024; // 64 MiB balanced pread chunks

/// Direct C ABI delegation to kiln's unified Metal 4.0 runtime (`core/metal/metal_bridge.m`).
pub const c = struct {
    pub const InkMetalCtx = opaque {};
    pub const InkMetalBuf = opaque {};

    extern "c" fn kiln_metal_init(metallib_path: [*:0]const u8) ?*InkMetalCtx;
    extern "c" fn kiln_metal_free(ctx: *InkMetalCtx) void;
    extern "c" fn kiln_metal_device_name(ctx: *InkMetalCtx) [*:0]const u8;
    extern "c" fn kiln_metal_working_set_size(ctx: *InkMetalCtx) u64;
    extern "c" fn kiln_metal_get_kernel(ctx: *InkMetalCtx, fn_name: [*:0]const u8) c_int;
    extern "c" fn kiln_metal_alloc_shared(ctx: *InkMetalCtx, byte_len: usize) ?*InkMetalBuf;
    extern "c" fn kiln_metal_wrap_nocopy(ctx: *InkMetalCtx, page_aligned_ptr: *anyopaque, page_aligned_len: usize) ?*InkMetalBuf;
    extern "c" fn kiln_metal_buf_ptr(buf: *InkMetalBuf) ?*anyopaque;
    extern "c" fn kiln_metal_buf_len(buf: *InkMetalBuf) usize;
    extern "c" fn kiln_metal_buf_free(buf: *InkMetalBuf) void;
    extern "c" fn kiln_metal_begin(ctx: *InkMetalCtx, concurrent: bool) bool;
    extern "c" fn kiln_metal_barrier(ctx: *InkMetalCtx) void;
    extern "c" fn kiln_metal_set_buf(ctx: *InkMetalCtx, buf: ?*InkMetalBuf, offset: usize, index: u32) void;
    extern "c" fn kiln_metal_set_bytes(ctx: *InkMetalCtx, data: *const anyopaque, len: usize, index: u32) void;
    extern "c" fn kiln_metal_dispatch_threadgroups(
        ctx: *InkMetalCtx,
        kernel_id: c_int,
        grid_tgs_x: u32,
        grid_tgs_y: u32,
        grid_tgs_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
    ) void;
    extern "c" fn kiln_metal_commit_wait(ctx: *InkMetalCtx) f64;
    extern "c" fn kiln_metal_commit_async(ctx: *InkMetalCtx) bool;
    extern "c" fn kiln_metal_wait_async(ctx: *InkMetalCtx) f64;

    pub inline fn ink_metal_init(metallib_path: [*:0]const u8) ?*InkMetalCtx {
        return kiln_metal_init(metallib_path);
    }
    pub inline fn ink_metal_free(ctx: *InkMetalCtx) void {
        kiln_metal_free(ctx);
    }
    pub inline fn ink_metal_device_name(ctx: *InkMetalCtx) [*:0]const u8 {
        return kiln_metal_device_name(ctx);
    }
    pub inline fn ink_metal_recommended_working_set(ctx: *InkMetalCtx) u64 {
        return kiln_metal_working_set_size(ctx);
    }
    pub inline fn ink_metal_get_kernel(ctx: *InkMetalCtx, fn_name: [*:0]const u8) c_int {
        return kiln_metal_get_kernel(ctx, fn_name);
    }
    pub inline fn ink_metal_alloc_shared(ctx: *InkMetalCtx, byte_len: usize) ?*InkMetalBuf {
        return kiln_metal_alloc_shared(ctx, @max(byte_len, 64));
    }
    pub inline fn ink_metal_wrap_nocopy(ctx: *InkMetalCtx, page_aligned_ptr: *anyopaque, page_aligned_len: usize) ?*InkMetalBuf {
        return kiln_metal_wrap_nocopy(ctx, page_aligned_ptr, page_aligned_len);
    }
    pub inline fn ink_metal_buf_ptr(buf: *InkMetalBuf) ?*anyopaque {
        return kiln_metal_buf_ptr(buf);
    }
    pub inline fn ink_metal_buf_len(buf: *InkMetalBuf) usize {
        return kiln_metal_buf_len(buf);
    }
    pub inline fn ink_metal_buf_free(buf: *InkMetalBuf) void {
        kiln_metal_buf_free(buf);
    }
    pub inline fn ink_metal_begin(ctx: *InkMetalCtx, concurrent: c_int) void {
        _ = kiln_metal_begin(ctx, concurrent != 0);
    }
    pub inline fn ink_metal_barrier(ctx: *InkMetalCtx) void {
        kiln_metal_barrier(ctx);
    }
    pub inline fn ink_metal_set_buf(ctx: *InkMetalCtx, buf: ?*InkMetalBuf, offset: usize, index: u32) void {
        kiln_metal_set_buf(ctx, buf, offset, index);
    }
    pub inline fn ink_metal_set_bytes(ctx: *InkMetalCtx, data: *const anyopaque, len: usize, index: u32) void {
        kiln_metal_set_bytes(ctx, data, len, index);
    }
    pub inline fn ink_metal_dispatch_threadgroups(
        ctx: *InkMetalCtx,
        kernel_id: c_int,
        grid_tgs_x: u32,
        grid_tgs_y: u32,
        grid_tgs_z: u32,
        tg_x: u32,
        tg_y: u32,
        tg_z: u32,
    ) void {
        kiln_metal_dispatch_threadgroups(ctx, kernel_id, grid_tgs_x, grid_tgs_y, grid_tgs_z, tg_x, tg_y, tg_z);
    }
    pub inline fn ink_metal_commit_wait(ctx: *InkMetalCtx) f64 {
        return kiln_metal_commit_wait(ctx);
    }
    pub inline fn ink_metal_commit_async(ctx: *InkMetalCtx) void {
        _ = kiln_metal_commit_async(ctx);
    }
    pub inline fn ink_metal_wait_async(ctx: *InkMetalCtx) f64 {
        return kiln_metal_wait_async(ctx);
    }
};

pub fn emptyQuantLinear() QuantLinearRef {
    return .{
        .mode = .bf16,
        .out_dim = 0,
        .in_dim = 0,
        .weight = .{},
        .scales = .{},
        .biases = .{},
    };
}

pub fn emptyExpertProj() ExpertProjRef {
    return .{
        .mode = .nvfp4_gs16,
        .out_dim = 0,
        .in_dim = 0,
        .weight = .{},
        .scales = .{},
        .biases = .{},
        .global_scale = .{},
    };
}

pub const LayerWeights = struct {
    is_sliding: bool = true,
    has_loop: bool = false,
    attn_input_query: BufRef = .{},
    mlp_input_query: BufRef = .{},

    // Norms
    attn_norm: BufRef = .{}, // sliding only ([2304] BF16)
    q_input_norm: BufRef = .{}, // full only ([2304] BF16)
    k_input_norm: BufRef = .{}, // full only ([2304] BF16)
    v_input_norm: BufRef = .{}, // full only ([2304] BF16)
    mlp_norm: BufRef = .{}, // [2304] BF16

    // Loop controllers (has_loop == true, layers 6..17)
    loop_message_query: BufRef = .{}, // [4, 2304] F32
    loop_down: BufRef = .{}, // [4, 2, 2304, 64] F32
    loop_gain_forget: BufRef = .{}, // [4, 64, 4608] F32

    // Sliding attention projections & convs
    in_proj: QuantLinearRef = emptyQuantLinear(), // [8600, 2304] Q8
    k_conv: BufRef = .{}, // [1024, 4] BF16
    v_conv: BufRef = .{}, // [1024, 4] BF16

    // Full attention projections & static conv taps
    q_proj: QuantLinearRef = emptyQuantLinear(), // [6552, 2304] Q8
    k_proj: QuantLinearRef = emptyQuantLinear(), // [1056, 2304] Q8
    v_proj: QuantLinearRef = emptyQuantLinear(), // [1056, 2304] Q8
    k_static: BufRef = .{}, // [4, 1024] BF16
    v_static: BufRef = .{}, // [4, 1024] BF16

    // Common attention projections & convs
    o_proj: QuantLinearRef = emptyQuantLinear(), // [2304, 3072] Q8
    q_scale: BufRef = .{}, // [24, 128] BF16
    r_scale: BufRef = .{}, // [24, 16] BF16
    rel_proj: BufRef = .{}, // [16, 1024] BF16
    attn_conv: BufRef = .{}, // [2304, 4] BF16
    mlp_conv: BufRef = .{}, // [2304, 4] BF16

    // MoE
    router_weight: BufRef = .{}, // [128, 2304] F32
    router_bias: BufRef = .{}, // [128] F32
    w13: ExpertProjRef = emptyExpertProj(),
    w2: ExpertProjRef = emptyExpertProj(),
};

pub const DSparkLayerWeights = struct {
    is_sliding: bool = true, // true for layers 0, 2; false for layer 1
    alpha: [4]f32 = .{ 0.25, 0.25, 0.25, 0.25 }, // softmax(fuse_weight[layer_idx])

    input_layernorm: BufRef = .{}, // [2304] BF16
    post_attention_layernorm: BufRef = .{}, // [2304] BF16
    dflare_norm: BufRef = .{}, // [2304] BF16
    q_norm: BufRef = .{}, // [128] BF16
    k_norm: BufRef = .{}, // [128] BF16
    k_norm_ctx: BufRef = .{}, // [128] BF16

    // Quantized on CPU at load time from BF16 -> affine_q8_gs64
    q_proj: QuantLinearRef = emptyQuantLinear(), // [3072, 2304]
    k_proj: QuantLinearRef = emptyQuantLinear(), // [1024, 2304]
    v_proj: QuantLinearRef = emptyQuantLinear(), // [1024, 2304]
    o_proj: QuantLinearRef = emptyQuantLinear(), // [2304, 3072]
    k_proj_ctx: QuantLinearRef = emptyQuantLinear(), // [1024, 2304]
    v_proj_ctx: QuantLinearRef = emptyQuantLinear(), // [1024, 2304]
    gate_proj: QuantLinearRef = emptyQuantLinear(), // [9216, 2304]
    up_proj: QuantLinearRef = emptyQuantLinear(), // [9216, 2304]
    down_proj: QuantLinearRef = emptyQuantLinear(), // [2304, 9216]
};

pub const DSparkWeights = struct {
    pub const draft_vocab_size: usize = Arch.vocab_size; // 201024 (100% full vocab in fast Q4!)
    pub const valid_vocab_size: usize = Arch.unpadded_vocab_size; // 200058

    layers: [Arch.dspark_layers]DSparkLayerWeights = @splat(.{}),
    norm: BufRef = .{}, // [2304] BF16
    mask_embed: BufRef = .{}, // [2304] BF16
    markov_alpha: [4]f32 = .{ 0.25, 0.25, 0.25, 0.25 }, // softmax(fuse_weight[3])
    markov_dflare_norm: BufRef = .{}, // [2304] BF16
    markov_w1: BufRef = .{}, // [201024, 256] BF16
    rnn_proj: QuantLinearRef = emptyQuantLinear(), // BF16 [768, 5120]
    rnn_proj_bias: BufRef = .{}, // [768] BF16
    hidden_out_weight: BufRef = .{}, // [2304, 256] BF16
    hidden_out_bias: BufRef = .{}, // [2304] BF16

    // Full-Vocab Affine Q4 Acceleration (V = 201,024: 100% recall, ~0.6 ms total GPU time!)
    draft_lm_head: QuantLinearRef = emptyQuantLinear(), // affine_q4_gs64 [201024, 2304]
    fold_weight: QuantLinearRef = emptyQuantLinear(), // affine_q4_gs64 [201024, 256]
    fold_bias: BufRef = .{}, // f32 [201024]
};

pub const LoadOptions = struct {
    load_dspark: bool = true,
    use_mmap_cache: bool = true,
    /// Optional explicit cache file path; defaults to `<model_dir>/inkmax.weights`.
    cache_path: ?[]const u8 = null,
    num_threads: usize = 16,
};

pub const WeightsError = error{
    MetalBufferAllocFailed,
    MetalWrapNoCopyFailed,
    InvalidQuantShape,
    InvalidExpertFormat,
    UnexpectedTensorPresent,
    MmapFailed,
    CacheHeaderInvalid,
};

pub const CopySource = enum(u8) {
    backbone,
    mtp,
};

pub const CopyJob = struct {
    source: CopySource,
    shard_idx: u16,
    file_offset: u64,
    dst_offset: usize,
    byte_len: usize,
};

pub const DSparkQuantJob = struct {
    file_offset: u64,
    out_dim: u32,
    in_dim: u32,
    target: QuantLinearRef,
};

pub const BackboneBf16QuantJob = struct {
    shard_idx: u16,
    file_offset: u64,
    dst_row_offset: u32,
    row_count: u32,
    in_dim: u32,
    target: QuantLinearRef,
};

pub const Mxfp8ExpertQuantJob = struct {
    w_shard_idx: u16,
    w_file_offset: u64,
    s_shard_idx: u16,
    s_file_offset: u64,
    total_rows: u32, // Arch.n_experts * out_dim
    in_dim: u32,
    target: ExpertProjRef,
};

pub const Bf16ToF32Job = struct {
    shard_idx: u16,
    file_offset: u64,
    elem_count: usize,
    dst: BufRef,
};

pub const HfControllerJob = struct {
    slot: u8, // 0=attn, 1=k, 2=v, 3=mlp
    down_shard_idx: u16,
    down_file_offset: u64,
    gain_shard_idx: u16,
    gain_file_offset: u64,
    forget_shard_idx: u16,
    forget_file_offset: u64,
    loop_down_dst: BufRef,
    loop_gain_forget_dst: BufRef,
};

pub const Nvfp4ScaleRef = struct {
    ref: BufRef,
    denom: f32 = Arch.nvfp4_denom,
};

pub const ModelMeta = struct {
    is_base: bool = false,
    default_model_id: []const u8 = "inkling-2-mini",
    model_max_length: u32 = 1_048_576,
};

/// Inspects `<model_dir>/config.json` and `<model_dir>/chat_template.jinja` to distinguish
/// pretrained base checkpoints (`eos_token_id == 199999` / no chat template, `512K` context)
/// from post-trained assistant checkpoints (`eos_token_id == 200006`, `1M` context).
pub fn detectModelMeta(allocator: std.mem.Allocator, model_dir: []const u8) ModelMeta {
    var meta = ModelMeta{};
    const chat_tmpl_z = st_mod.joinPathZ(allocator, model_dir, "chat_template.jinja") catch null;
    defer if (chat_tmpl_z) |p| allocator.free(p);
    const has_chat_tmpl = if (chat_tmpl_z) |p| st_mod.fileExists(p) else true;
    if (!has_chat_tmpl) {
        meta.is_base = true;
    }

    const cfg_path_z = st_mod.joinPathZ(allocator, model_dir, "config.json") catch return finishModelMeta(meta);
    defer allocator.free(cfg_path_z);
    const cfg_bytes = st_mod.readEntireFileAlloc(allocator, cfg_path_z) catch return finishModelMeta(meta);
    defer allocator.free(cfg_bytes);

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, cfg_bytes, .{}) catch return finishModelMeta(meta);
    defer parsed.deinit();
    if (parsed.value == .object) {
        const root = parsed.value.object;
        if (root.get("eos_token_id")) |ev| {
            if (ev == .integer and ev.integer == 199999) {
                meta.is_base = true;
            }
        }
        if (root.get("text_config")) |tc| {
            if (tc == .object) {
                if (tc.object.get("model_max_length")) |ml| {
                    if (ml == .integer and ml.integer > 0 and ml.integer <= std.math.maxInt(u32)) {
                        meta.model_max_length = @intCast(ml.integer);
                    }
                }
            }
        } else if (root.get("model_max_length")) |ml| {
            if (ml == .integer and ml.integer > 0 and ml.integer <= std.math.maxInt(u32)) {
                meta.model_max_length = @intCast(ml.integer);
            }
        }
    }
    return finishModelMeta(meta);
}

fn finishModelMeta(meta: ModelMeta) ModelMeta {
    var out = meta;
    out.default_model_id = if (out.is_base) "inkling-2-mini-base" else "inkling-2-mini";
    return out;
}

/// Complete deterministic 256-byte-aligned memory layout & load plan for `ModelWeights`.
/// Can be constructed and verified purely from safetensor headers without allocating GPU memory.
pub const WeightPlan = struct {
    embed_w: BufRef = .{},
    embed_scales: BufRef = .{},
    embed_biases: BufRef = .{},
    embed_norm: BufRef = .{},
    final_input_query: BufRef = .{},
    final_norm: BufRef = .{},
    lm_head: QuantLinearRef = emptyQuantLinear(),
    layers: [Arch.num_layers]LayerWeights = @splat(.{}),
    dspark: ?DSparkWeights = null,

    backbone_bytes: usize = 0,
    dspark_bytes: usize = 0,
    total_bytes: usize = 0, // 16384-byte page aligned
    layout_hash: u64 = 0,

    copy_jobs: std.ArrayList(CopyJob) = .empty,
    dspark_quant_jobs: std.ArrayList(DSparkQuantJob) = .empty,
    backbone_bf16_quant_jobs: std.ArrayList(BackboneBf16QuantJob) = .empty,
    mxfp8_expert_quant_jobs: std.ArrayList(Mxfp8ExpertQuantJob) = .empty,
    bf16_to_f32_jobs: std.ArrayList(Bf16ToF32Job) = .empty,
    hf_controller_jobs: std.ArrayList(HfControllerJob) = .empty,
    nvfp4_scale_refs: std.ArrayList(Nvfp4ScaleRef) = .empty,
    affine_ones_refs: std.ArrayList(BufRef) = .empty,

    pub fn deinit(self: *WeightPlan, allocator: std.mem.Allocator) void {
        self.copy_jobs.deinit(allocator);
        self.dspark_quant_jobs.deinit(allocator);
        self.backbone_bf16_quant_jobs.deinit(allocator);
        self.mxfp8_expert_quant_jobs.deinit(allocator);
        self.bf16_to_f32_jobs.deinit(allocator);
        self.hf_controller_jobs.deinit(allocator);
        self.nvfp4_scale_refs.deinit(allocator);
        self.affine_ones_refs.deinit(allocator);
        self.* = undefined;
    }

    pub fn build(
        allocator: std.mem.Allocator,
        backbone_st: *const SafetensorSet,
        mtp_st: ?*const SafetensorSet,
    ) !WeightPlan {
        var plan = WeightPlan{};
        errdefer plan.deinit(allocator);

        var cursor: usize = 0;
        var hasher = Fnv1a64.init();
        hasher.updateU64(0x494E4B4D41585F56); // "INKMAX_V"
        hasher.updateU64(2); // layout schema version (v2: pre-transposed rel_proj [1024, 16] bf16)

        for (backbone_st.shards) |sh| {
            hasher.updateBytes(sh.path);
            hasher.updateU64(sh.file_size);
            hasher.updateU64(@bitCast(sh.mtime_sec));
            hasher.updateU64(@bitCast(sh.mtime_nsec));
        }

        const is_hf_format = (backbone_st.get("model.embed.weight") == null and
            backbone_st.get("model.llm.embed.weight") != null);

        var name_buf: [160]u8 = undefined;
        if (is_hf_format) {
            try buildHfBackbonePlan(allocator, &plan, backbone_st, &cursor, &hasher);
        } else {
            // 1. Top-level backbone tensors
            plan.embed_w = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                backbone_st,
                .backbone,
                "model.embed.weight",
                .U32,
                &.{ Arch.vocab_size, Arch.hidden_size / 4 },
            );
            plan.embed_scales = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                backbone_st,
                .backbone,
                "model.embed.scales",
                .BF16,
                &.{ Arch.vocab_size, Arch.hidden_size / 64 },
            );
            plan.embed_biases = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                backbone_st,
                .backbone,
                "model.embed.biases",
                .BF16,
                &.{ Arch.vocab_size, Arch.hidden_size / 64 },
            );
            plan.embed_norm = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                backbone_st,
                .backbone,
                "model.embed_norm.weight",
                .BF16,
                &.{Arch.hidden_size},
            );
            plan.final_input_query = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                backbone_st,
                .backbone,
                "model.final_input.query",
                .F32,
                &.{ 1, Arch.hidden_size },
            );
            plan.final_norm = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                backbone_st,
                .backbone,
                "model.norm.weight",
                .BF16,
                &.{Arch.hidden_size},
            );
            plan.lm_head = try allocQuantLinearFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                backbone_st,
                .backbone,
                "lm_head",
                Arch.vocab_size,
                Arch.hidden_size,
            );

            // 2. All 24 decoder layers
            for (0..Arch.num_layers) |l| {
                const is_sliding = Arch.isSliding(l);
                const has_loop = (l >= Arch.core_start and l < Arch.core_end);
                var lw = LayerWeights{
                    .is_sliding = is_sliding,
                    .has_loop = has_loop,
                };

                if (l == 0) {
                    const q0_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn_input.query", .{l});
                    if (backbone_st.get(q0_name) != null) return error.UnexpectedTensorPresent;
                    lw.attn_input_query = .{};
                } else {
                    const n_q: usize = if (is_sliding) 1 else 3;
                    const q_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn_input.query", .{l});
                    lw.attn_input_query = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        q_name,
                        .F32,
                        &.{ n_q, Arch.hidden_size },
                    );
                }

                lw.mlp_input_query = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp_input.query", .{l}),
                    .F32,
                    &.{ 1, Arch.hidden_size },
                );

                if (is_sliding) {
                    lw.attn_norm = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn_norm.weight", .{l}),
                        .BF16,
                        &.{Arch.hidden_size},
                    );
                } else {
                    lw.q_input_norm = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.q_input_norm.weight", .{l}),
                        .BF16,
                        &.{Arch.hidden_size},
                    );
                    lw.k_input_norm = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.k_input_norm.weight", .{l}),
                        .BF16,
                        &.{Arch.hidden_size},
                    );
                    lw.v_input_norm = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.v_input_norm.weight", .{l}),
                        .BF16,
                        &.{Arch.hidden_size},
                    );
                }

                lw.mlp_norm = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp_norm.weight", .{l}),
                    .BF16,
                    &.{Arch.hidden_size},
                );

                if (has_loop) {
                    lw.loop_message_query = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.loop_message.query", .{l}),
                        .F32,
                        &.{ 4, Arch.hidden_size },
                    );
                    lw.loop_down = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.loop_down", .{l}),
                        .F32,
                        &.{ 4, 2, Arch.hidden_size, Arch.loop_gate_rank },
                    );
                    lw.loop_gain_forget = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.loop_gain_forget", .{l}),
                        .F32,
                        &.{ 4, Arch.loop_gate_rank, 2 * Arch.hidden_size },
                    );
                } else {
                    const lm_name = try std.fmt.bufPrint(&name_buf, "model.layers.{d}.loop_down", .{l});
                    if (backbone_st.get(lm_name) != null) return error.UnexpectedTensorPresent;
                }

                if (is_sliding) {
                    lw.in_proj = try allocQuantLinearFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.in_proj", .{l}),
                        Arch.sliding_in_proj_out,
                        Arch.hidden_size,
                    );
                    lw.k_conv = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.k_conv", .{l}),
                        .BF16,
                        &.{ Arch.dkv, Arch.conv_k },
                    );
                    lw.v_conv = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.v_conv", .{l}),
                        .BF16,
                        &.{ Arch.dkv, Arch.conv_k },
                    );
                } else {
                    lw.q_proj = try allocQuantLinearFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.q_proj", .{l}),
                        Arch.full_q_proj_out,
                        Arch.hidden_size,
                    );
                    lw.k_proj = try allocQuantLinearFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.k_proj", .{l}),
                        Arch.full_kv_proj_out,
                        Arch.hidden_size,
                    );
                    lw.v_proj = try allocQuantLinearFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.v_proj", .{l}),
                        Arch.full_kv_proj_out,
                        Arch.hidden_size,
                    );
                    lw.k_static = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.k_static", .{l}),
                        .BF16,
                        &.{ Arch.conv_k, Arch.dkv },
                    );
                    lw.v_static = try allocFromSafetensor(
                        allocator,
                        &plan.copy_jobs,
                        &cursor,
                        &hasher,
                        backbone_st,
                        .backbone,
                        try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.v_static", .{l}),
                        .BF16,
                        &.{ Arch.conv_k, Arch.dkv },
                    );
                }

                lw.o_proj = try allocQuantLinearFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.o_proj", .{l}),
                    Arch.hidden_size,
                    Arch.dq,
                );
                lw.q_scale = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.q_scale", .{l}),
                    .BF16,
                    &.{ Arch.n_heads, Arch.head_dim },
                );
                lw.r_scale = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.r_scale", .{l}),
                    .BF16,
                    &.{ Arch.n_heads, Arch.d_rel },
                );
                lw.rel_proj = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn.rel_proj", .{l}),
                    .BF16,
                    &.{ Arch.d_rel, Arch.rel_extent },
                );
                lw.attn_conv = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.attn_conv", .{l}),
                    .BF16,
                    &.{ Arch.hidden_size, Arch.conv_k },
                );
                lw.mlp_conv = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp_conv", .{l}),
                    .BF16,
                    &.{ Arch.hidden_size, Arch.conv_k },
                );
                lw.router_weight = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.router_weight", .{l}),
                    .F32,
                    &.{ Arch.n_experts, Arch.hidden_size },
                );
                lw.router_bias = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    backbone_st,
                    .backbone,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.router_bias", .{l}),
                    .F32,
                    &.{Arch.n_experts},
                );

                lw.w13 = try allocExpertProj(
                    allocator,
                    &plan,
                    &cursor,
                    &hasher,
                    backbone_st,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.w13", .{l}),
                    Arch.moe_w13_out,
                    Arch.hidden_size,
                );
                lw.w2 = try allocExpertProj(
                    allocator,
                    &plan,
                    &cursor,
                    &hasher,
                    backbone_st,
                    try std.fmt.bufPrint(&name_buf, "model.layers.{d}.mlp.experts.w2", .{l}),
                    Arch.hidden_size,
                    Arch.intermediate_size,
                );

                plan.layers[l] = lw;
            }
        }

        plan.backbone_bytes = cursor;

        // 3. Optional DSpark drafter (`mtp.safetensors`) + Pruned 32K Draft Vocab
        if (mtp_st) |mst| {
            hasher.updateU64(1); // has_dspark = 1
            for (mst.shards) |sh| {
                hasher.updateBytes(sh.path);
                hasher.updateU64(sh.file_size);
                hasher.updateU64(@bitCast(sh.mtime_sec));
                hasher.updateU64(@bitCast(sh.mtime_nsec));
            }

            var dw = DSparkWeights{};

            // Read tiny 32-byte `fuse_weight: BF16 [4, 4]` immediately to precompute softmax alphas!
            const fw_info = try mst.require("fuse_weight", .BF16, &.{ 4, 4 });
            var fw_raw: [32]u8 = undefined;
            try mst.readTensor(fw_info, &fw_raw);
            const fw_u16 = std.mem.bytesAsSlice(u16, &fw_raw);
            for (0..4) |row| {
                var vals: [4]f32 = undefined;
                for (0..4) |col| {
                    vals[col] = bf16ToF32(std.mem.littleToNative(u16, fw_u16[row * 4 + col]));
                }
                const sm = softmax4(vals);
                if (row < Arch.dspark_layers) {
                    dw.layers[row].alpha = sm;
                } else {
                    dw.markov_alpha = sm;
                }
            }

            for (0..Arch.dspark_layers) |l| {
                var dl = &dw.layers[l];
                dl.is_sliding = (l != 1); // local_layer_ids = [0, 2]

                dl.input_layernorm = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    .mtp,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{l}),
                    .BF16,
                    &.{Arch.hidden_size},
                );
                dl.post_attention_layernorm = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    .mtp,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{l}),
                    .BF16,
                    &.{Arch.hidden_size},
                );
                dl.dflare_norm = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    .mtp,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.dflare_norm.weight", .{l}),
                    .BF16,
                    &.{Arch.hidden_size},
                );
                dl.q_norm = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    .mtp,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{l}),
                    .BF16,
                    &.{Arch.head_dim},
                );
                dl.k_norm = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    .mtp,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{l}),
                    .BF16,
                    &.{Arch.head_dim},
                );
                dl.k_norm_ctx = try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    .mtp,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm_ctx.weight", .{l}),
                    .BF16,
                    &.{Arch.head_dim},
                );

                dl.q_proj = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_proj.weight", .{l}),
                    Arch.dq,
                    Arch.hidden_size,
                );
                dl.k_proj = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj.weight", .{l}),
                    Arch.dkv,
                    Arch.hidden_size,
                );
                dl.v_proj = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj.weight", .{l}),
                    Arch.dkv,
                    Arch.hidden_size,
                );
                dl.o_proj = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{l}),
                    Arch.hidden_size,
                    Arch.dq,
                );
                dl.k_proj_ctx = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_proj_ctx.weight", .{l}),
                    Arch.dkv,
                    Arch.hidden_size,
                );
                dl.v_proj_ctx = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.v_proj_ctx.weight", .{l}),
                    Arch.dkv,
                    Arch.hidden_size,
                );
                dl.gate_proj = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{l}),
                    Arch.dspark_inter,
                    Arch.hidden_size,
                );
                dl.up_proj = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{l}),
                    Arch.dspark_inter,
                    Arch.hidden_size,
                );
                dl.down_proj = try allocDSparkQuantLinear(
                    allocator,
                    &plan.dspark_quant_jobs,
                    &cursor,
                    &hasher,
                    mst,
                    try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{l}),
                    Arch.hidden_size,
                    Arch.dspark_inter,
                );
            }

            dw.norm = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                mst,
                .mtp,
                "norm.weight",
                .BF16,
                &.{Arch.hidden_size},
            );
            dw.mask_embed = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                mst,
                .mtp,
                "mask_embed",
                .BF16,
                &.{Arch.hidden_size},
            );
            dw.markov_dflare_norm = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                mst,
                .mtp,
                "markov_head.dflare_norm.weight",
                .BF16,
                &.{Arch.hidden_size},
            );
            dw.markov_w1 = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                mst,
                .mtp,
                "markov_head.markov_w1.weight",
                .BF16,
                &.{ Arch.vocab_size, Arch.dspark_markov_rank },
            );

            const rnn_in_dim: usize = 2 * Arch.dspark_markov_rank + 2 * Arch.hidden_size; // 5120
            const rnn_out_dim: usize = 3 * Arch.dspark_markov_rank; // 768
            const rnn_w_ref = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                mst,
                .mtp,
                "markov_head.rnn_proj.weight",
                .BF16,
                &.{ rnn_out_dim, rnn_in_dim },
            );
            dw.rnn_proj = .{
                .mode = .bf16,
                .out_dim = @intCast(rnn_out_dim),
                .in_dim = @intCast(rnn_in_dim),
                .weight = rnn_w_ref,
                .scales = .{},
                .biases = .{},
            };
            dw.rnn_proj_bias = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                mst,
                .mtp,
                "markov_head.rnn_proj.bias",
                .BF16,
                &.{rnn_out_dim},
            );
            dw.hidden_out_weight = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                mst,
                .mtp,
                "markov_head.hidden_out.weight",
                .BF16,
                &.{ Arch.hidden_size, Arch.dspark_markov_rank },
            );
            dw.hidden_out_bias = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                &cursor,
                &hasher,
                mst,
                .mtp,
                "markov_head.hidden_out.bias",
                .BF16,
                &.{Arch.hidden_size},
            );

            // Synthetic Full-Vocab Affine Q4 Draft Head & Folded Markov buffers (256-byte aligned)
            const v_draft = DSparkWeights.draft_vocab_size; // 201024
            dw.draft_lm_head = allocSyntheticAffineQ4(&cursor, v_draft, Arch.hidden_size);
            dw.fold_weight = allocSyntheticAffineQ4(&cursor, v_draft, Arch.dspark_markov_rank);
            dw.fold_bias = allocAligned(&cursor, v_draft * @sizeOf(f32));

            hasher.updateU64(v_draft);
            hasher.updateU64(DSparkWeights.valid_vocab_size);
            hasher.updateU64(4); // Q4 draft format tag

            plan.dspark = dw;
            plan.dspark_bytes = cursor - plan.backbone_bytes;
        } else {
            hasher.updateU64(0); // has_dspark = 0
        }

        plan.total_bytes = std.mem.alignForward(usize, cursor, page_align);
        hasher.updateU64(plan.total_bytes);
        plan.layout_hash = hasher.final();
        return plan;
    }
};

const CacheHeader = extern struct {
    magic: [8]u8, // "INKMAXW1"
    version: u32,
    has_dspark: u32,
    layout_hash: u64,
    total_bytes: u64,
    layer_alphas: [Arch.dspark_layers][4]f32,
    markov_alpha: [4]f32,
};

const cache_magic = "INKMAXW1".*;
const cache_version: u32 = 2;

pub const ModelWeights = struct {
    metal_buf: *c.InkMetalBuf,
    base_ptr: [*]u8,
    total_bytes: usize,
    mmap_base: ?*align(page_align) anyopaque = null,
    mmap_total_len: usize = 0,
    loaded_from_cache: bool = false,
    load_ms: f64 = 0.0,

    embed_w: BufRef,
    embed_scales: BufRef,
    embed_biases: BufRef,
    embed_norm: BufRef,
    final_input_query: BufRef,
    final_norm: BufRef,
    lm_head: QuantLinearRef,
    layers: [Arch.num_layers]LayerWeights,
    dspark: ?DSparkWeights,

    pub fn loadDefault(
        allocator: std.mem.Allocator,
        metal_ctx: anytype,
        model_dir: []const u8,
    ) !ModelWeights {
        return load(allocator, metal_ctx, model_dir, .{});
    }

    /// Loads backbone + DSpark weights into a single unified-memory `MTLBuffer` (every tensor 256-byte aligned).
    /// Supports instant zero-copy `mmap` cache (`inkmax.weights`) via `ink_metal_wrap_nocopy`, falling back
    /// seamlessly to multi-threaded `pread` + CPU DSpark Q8 quantizer + pruned-32K Markov folder.
    pub fn load(
        allocator: std.mem.Allocator,
        metal_ctx: anytype,
        model_dir: []const u8,
        opts: LoadOptions,
    ) !ModelWeights {
        const ctx_ptr: *c.InkMetalCtx = @ptrCast(@alignCast(metal_ctx));
        const t_start = monotonicNs();

        var backbone_st = try SafetensorSet.openModelDir(allocator, model_dir, true);
        defer backbone_st.deinit();

        var mtp_st_opt: ?SafetensorSet = null;
        defer if (mtp_st_opt) |*ms| ms.deinit();

        if (opts.load_dspark) {
            const mtp_path = try st_mod.joinPathZ(allocator, model_dir, "mtp.safetensors");
            defer allocator.free(mtp_path);
            if (st_mod.fileExists(mtp_path)) {
                mtp_st_opt = try SafetensorSet.openFile(allocator, mtp_path, true);
            }
        }

        var plan = try WeightPlan.build(
            allocator,
            &backbone_st,
            if (mtp_st_opt) |*ms| ms else null,
        );
        defer plan.deinit(allocator);

        const cache_filename = if (opts.load_dspark) "inkmax.weights" else "inkmax.nodspark.weights";
        const default_cache_path = try st_mod.joinPathZ(allocator, model_dir, cache_filename);
        defer allocator.free(default_cache_path);
        const cache_path_slice = opts.cache_path orelse default_cache_path[0..default_cache_path.len];

        // Fast Path A: Warm zero-copy mmap cache hit!
        if (opts.use_mmap_cache) {
            if (tryBindExistingMmapCache(ctx_ptr, cache_path_slice, &plan)) |cached_weights| {
                var out = cached_weights;
                out.load_ms = @as(f64, @floatFromInt(monotonicNs() - t_start)) / 1e6;
                return out;
            }
        }

        // Cold Path B: Try creating page-aligned mmap cache file and writing directly into it,
        // or allocate shared Metal RAM directly if `use_mmap_cache == false` (or cache creation fails).
        var metal_buf: ?*c.InkMetalBuf = null;
        var base_ptr: [*]u8 = undefined;
        var mmap_base: ?*align(page_align) anyopaque = null;
        var mmap_total_len: usize = 0;
        var tmp_cache_path_z: ?[:0]u8 = null;
        defer if (tmp_cache_path_z) |p| allocator.free(p);

        if (opts.use_mmap_cache) {
            if (createWritableCacheMapping(allocator, cache_path_slice, plan.total_bytes)) |created| {
                mmap_base = created.mmap_base;
                mmap_total_len = created.mmap_total_len;
                tmp_cache_path_z = created.tmp_path_z;
                const payload_ptr: [*]u8 = @as([*]u8, @ptrCast(created.mmap_base)) + page_align;
                if (c.ink_metal_wrap_nocopy(ctx_ptr, @ptrCast(payload_ptr), plan.total_bytes)) |wrapped| {
                    metal_buf = wrapped;
                    base_ptr = payload_ptr;
                } else {
                    _ = std.c.munmap(created.mmap_base, created.mmap_total_len);
                    _ = std.c.unlink(created.tmp_path_z.ptr);
                    mmap_base = null;
                    mmap_total_len = 0;
                }
            } else |_| {}
        }

        if (metal_buf == null) {
            const shared = c.ink_metal_alloc_shared(ctx_ptr, plan.total_bytes) orelse
                return error.MetalBufferAllocFailed;
            const raw_ptr = c.ink_metal_buf_ptr(shared) orelse {
                c.ink_metal_buf_free(shared);
                return error.MetalBufferAllocFailed;
            };
            metal_buf = shared;
            base_ptr = @ptrCast(raw_ptr);
        }
        errdefer {
            if (metal_buf) |mb| c.ink_metal_buf_free(mb);
            if (mmap_base) |mp| _ = std.c.munmap(mp, mmap_total_len);
            if (tmp_cache_path_z) |tp| _ = std.c.unlink(tp.ptr);
        }

        const n_threads = @max(@as(usize, 1), @min(opts.num_threads, 32));
        try populateBufferFromPlan(
            allocator,
            base_ptr[0..plan.total_bytes],
            &plan,
            &backbone_st,
            if (mtp_st_opt) |*ms| ms else null,
            n_threads,
        );

        // Finalize cache header & atomically rename `.tmp` -> `inkmax.weights` if backed by mmap cache.
        if (mmap_base) |mp| {
            if (tmp_cache_path_z) |tp| {
                writeCacheHeader(@ptrCast(mp), &plan);
                var dst_buf: [4096]u8 = undefined;
                if (st_mod.toPosixPathBuf(cache_path_slice, &dst_buf)) |dst_z| {
                    if (std.c.rename(tp.ptr, dst_z.ptr) != 0) {
                        _ = std.c.unlink(tp.ptr);
                    }
                } else |_| {
                    _ = std.c.unlink(tp.ptr);
                }
            }
        }

        return ModelWeights{
            .metal_buf = metal_buf.?,
            .base_ptr = base_ptr,
            .total_bytes = plan.total_bytes,
            .mmap_base = mmap_base,
            .mmap_total_len = mmap_total_len,
            .loaded_from_cache = false,
            .load_ms = @as(f64, @floatFromInt(monotonicNs() - t_start)) / 1e6,
            .embed_w = plan.embed_w,
            .embed_scales = plan.embed_scales,
            .embed_biases = plan.embed_biases,
            .embed_norm = plan.embed_norm,
            .final_input_query = plan.final_input_query,
            .final_norm = plan.final_norm,
            .lm_head = plan.lm_head,
            .layers = plan.layers,
            .dspark = plan.dspark,
        };
    }

    pub fn deinit(self: *ModelWeights) void {
        c.ink_metal_buf_free(self.metal_buf);
        if (self.mmap_base) |mp| {
            _ = std.c.munmap(mp, self.mmap_total_len);
        }
        self.* = undefined;
    }

    pub fn slice(self: *const ModelWeights, ref: BufRef) []const u8 {
        return self.base_ptr[ref.offset .. ref.offset + ref.len];
    }

    pub fn sliceTyped(self: *const ModelWeights, comptime T: type, ref: BufRef) []const T {
        const bytes = self.base_ptr[ref.offset .. ref.offset + ref.len];
        const aligned: []align(@alignOf(T)) const u8 = @alignCast(bytes);
        return std.mem.bytesAsSlice(T, aligned);
    }

    pub fn metalBufOpaque(self: *const ModelWeights) *anyopaque {
        return @ptrCast(self.metal_buf);
    }
};

// ============================================================================
// Multi-threaded `pread` + DSpark Q8 Quantizer + Pruned 32K Vocab Folder
// ============================================================================

pub fn populateBufferFromPlan(
    allocator: std.mem.Allocator,
    buf: []u8,
    plan: *const WeightPlan,
    backbone_st: *const SafetensorSet,
    mtp_st: ?*const SafetensorSet,
    num_threads: usize,
) !void {
    // 1. Expand CopyJobs into balanced <= 64 MiB chunks for lock-free atomic work stealing.
    var chunks: std.ArrayList(CopyJob) = .empty;
    defer chunks.deinit(allocator);

    for (plan.copy_jobs.items) |job| {
        var off: usize = 0;
        while (off < job.byte_len) {
            const len = @min(job.byte_len - off, copy_chunk_bytes);
            try chunks.append(allocator, .{
                .source = job.source,
                .shard_idx = job.shard_idx,
                .file_offset = job.file_offset + off,
                .dst_offset = job.dst_offset + off,
                .byte_len = len,
            });
            off += len;
        }
    }

    try runPreadWorkers(allocator, buf, chunks.items, backbone_st, mtp_st, num_threads);

    // 1b. Native upstream HuggingFace `modelopt` conversions (BF16 -> Q8, MXFP8 -> Q4, BF16 -> F32 loop/router)
    if (plan.backbone_bf16_quant_jobs.items.len > 0) {
        try runBackboneBf16QuantWorkers(allocator, buf, backbone_st, plan.backbone_bf16_quant_jobs.items, num_threads);
    }
    if (plan.mxfp8_expert_quant_jobs.items.len > 0) {
        try runMxfp8ExpertQuantWorkers(allocator, buf, backbone_st, plan.mxfp8_expert_quant_jobs.items, num_threads);
    }
    if (plan.bf16_to_f32_jobs.items.len > 0 or plan.hf_controller_jobs.items.len > 0) {
        try runHfCastAndControllerJobs(allocator, buf, backbone_st, plan.bf16_to_f32_jobs.items, plan.hf_controller_jobs.items);
    }

    // 2. Post-process MoE `global_scale` buffers:
    //    - nvfp4_gs16 (layers 0..19): divide in-place by `denom` (default `Arch.nvfp4_denom` = 2688.0)
    //    - affine_q4_gs64 (layers 20..23): fill `F32 [128]` with `1.0`
    for (plan.nvfp4_scale_refs.items) |item| {
        const inv_denom: f32 = 1.0 / item.denom;
        const ref = item.ref;
        const raw: []align(4) u8 = @alignCast(buf[ref.offset .. ref.offset + ref.len]);
        const f32s = std.mem.bytesAsSlice(f32, raw);
        for (f32s) |*v| {
            v.* = v.* * inv_denom;
        }
    }
    for (plan.affine_ones_refs.items) |ref| {
        const raw: []align(4) u8 = @alignCast(buf[ref.offset .. ref.offset + ref.len]);
        const f32s = std.mem.bytesAsSlice(f32, raw);
        @memset(f32s, 1.0);
    }

    // 2b. Pre-transpose each layer's rel_proj from [16, 1024] -> [1024, 16] BF16 for coalesced bfloat4 reads
    for (plan.layers) |lw| {
        if (lw.rel_proj.len == Arch.d_rel * Arch.rel_extent * 2) {
            var tmp: [Arch.d_rel * Arch.rel_extent]u16 = undefined;
            const raw: []align(2) u8 = @alignCast(buf[lw.rel_proj.offset .. lw.rel_proj.offset + lw.rel_proj.len]);
            const dst = std.mem.bytesAsSlice(u16, raw);
            @memcpy(&tmp, dst);
            for (0..Arch.rel_extent) |d| {
                for (0..Arch.d_rel) |i| {
                    dst[d * Arch.d_rel + i] = tmp[i * Arch.rel_extent + d];
                }
            }
        }
    }

    // 3. DSpark CPU Q8 quantizer (layers.0..2) + Pruned 32K Draft Vocab + Folded Markov projection
    if (plan.dspark) |*dw| {
        const mst = mtp_st orelse return error.InvalidQuantShape;
        const mtp_fd = mst.shards[0].fd;
        try runDSparkQuantWorkers(allocator, buf, mtp_fd, plan.dspark_quant_jobs.items, num_threads);
        try buildPrunedVocabAndFold(allocator, buf, plan.lm_head, dw, num_threads);
    }
}

const PreadWorkerCtx = struct {
    buf: []u8,
    chunks: []const CopyJob,
    backbone_st: *const SafetensorSet,
    mtp_st: ?*const SafetensorSet,
    next_idx: std.atomic.Value(usize),
    failed: std.atomic.Value(bool),

    fn worker(self: *PreadWorkerCtx) void {
        while (true) {
            if (self.failed.load(.monotonic)) return;
            const idx = self.next_idx.fetchAdd(1, .monotonic);
            if (idx >= self.chunks.len) return;
            const job = self.chunks[idx];
            const fd = switch (job.source) {
                .backbone => self.backbone_st.shards[job.shard_idx].fd,
                .mtp => self.mtp_st.?.shards[job.shard_idx].fd,
            };
            st_mod.preadExact(fd, self.buf[job.dst_offset .. job.dst_offset + job.byte_len], job.file_offset) catch {
                self.failed.store(true, .release);
                return;
            };
        }
    }
};

fn runPreadWorkers(
    allocator: std.mem.Allocator,
    buf: []u8,
    chunks: []const CopyJob,
    backbone_st: *const SafetensorSet,
    mtp_st: ?*const SafetensorSet,
    num_threads: usize,
) !void {
    if (chunks.len == 0) return;
    const worker_count = @min(num_threads, chunks.len);
    var ctx = PreadWorkerCtx{
        .buf = buf,
        .chunks = chunks,
        .backbone_st = backbone_st,
        .mtp_st = mtp_st,
        .next_idx = std.atomic.Value(usize).init(0),
        .failed = std.atomic.Value(bool).init(false),
    };

    if (worker_count <= 1) {
        ctx.worker();
    } else {
        const threads = try allocator.alloc(std.Thread, worker_count - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |t| t.join();
        for (0..worker_count - 1) |i| {
            threads[i] = try std.Thread.spawn(.{}, PreadWorkerCtx.worker, .{&ctx});
            spawned += 1;
        }
        ctx.worker();
        for (threads[0..spawned]) |t| t.join();
    }

    if (ctx.failed.load(.acquire)) return error.ReadFailed;
}

const QuantRowSlice = struct {
    job_idx: u16,
    row_start: u32,
    row_count: u32,
};

const DSparkQuantCtx = struct {
    buf: []u8,
    mtp_fd: std.c.fd_t,
    jobs: []const DSparkQuantJob,
    slices: []const QuantRowSlice,
    max_in_dim: usize,
    allocator: std.mem.Allocator,
    next_idx: std.atomic.Value(usize),
    failed: std.atomic.Value(bool),

    const batch_rows: usize = 128;

    fn worker(self: *DSparkQuantCtx) void {
        const scratch_u16 = self.allocator.alloc(u16, batch_rows * self.max_in_dim) catch {
            self.failed.store(true, .release);
            return;
        };
        defer self.allocator.free(scratch_u16);

        while (true) {
            if (self.failed.load(.monotonic)) return;
            const s_idx = self.next_idx.fetchAdd(1, .monotonic);
            if (s_idx >= self.slices.len) return;

            const sl = self.slices[s_idx];
            const job = self.jobs[sl.job_idx];
            const in_dim: usize = job.in_dim;
            const groups_per_row = in_dim / 64;
            const u32_per_row = in_dim / 4;

            var done_rows: usize = 0;
            const total_rows: usize = sl.row_count;
            while (done_rows < total_rows) {
                const n_rows = @min(total_rows - done_rows, batch_rows);
                const cur_row = @as(usize, sl.row_start) + done_rows;
                const file_off = job.file_offset + @as(u64, cur_row * in_dim * @sizeOf(u16));
                const raw_bytes = std.mem.sliceAsBytes(scratch_u16[0 .. n_rows * in_dim]);
                st_mod.preadExact(self.mtp_fd, raw_bytes, file_off) catch {
                    self.failed.store(true, .release);
                    return;
                };

                for (0..n_rows) |r| {
                    const dst_row = cur_row + r;
                    const src_bf16 = scratch_u16[r * in_dim .. (r + 1) * in_dim];

                    const w_byte_off = job.target.weight.offset + dst_row * u32_per_row * @sizeOf(u32);
                    const s_byte_off = job.target.scales.offset + dst_row * groups_per_row * @sizeOf(u16);
                    const b_byte_off = job.target.biases.offset + dst_row * groups_per_row * @sizeOf(u16);

                    const w_dst = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(self.buf[w_byte_off .. w_byte_off + u32_per_row * 4])));
                    const s_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[s_byte_off .. s_byte_off + groups_per_row * 2])));
                    const b_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[b_byte_off .. b_byte_off + groups_per_row * 2])));

                    quantizeBf16RowToAffineQ8Gs64(src_bf16, w_dst, s_dst, b_dst);
                }
                done_rows += n_rows;
            }
        }
    }
};

pub fn runDSparkQuantWorkers(
    allocator: std.mem.Allocator,
    buf: []u8,
    mtp_fd: std.c.fd_t,
    jobs: []const DSparkQuantJob,
    num_threads: usize,
) !void {
    if (jobs.len == 0) return;

    var slices: std.ArrayList(QuantRowSlice) = .empty;
    defer slices.deinit(allocator);

    var max_in_dim: usize = 64;
    const rows_per_slice: u32 = 512;
    for (jobs, 0..) |job, j_idx| {
        max_in_dim = @max(max_in_dim, @as(usize, job.in_dim));
        var r: u32 = 0;
        while (r < job.out_dim) {
            const cnt = @min(job.out_dim - r, rows_per_slice);
            try slices.append(allocator, .{
                .job_idx = @intCast(j_idx),
                .row_start = r,
                .row_count = cnt,
            });
            r += cnt;
        }
    }

    // Spawn across threads (at least across the 3 DSpark layers, up to `num_threads` workers).
    const worker_count = @max(@as(usize, 1), @min(num_threads, slices.items.len));
    var ctx = DSparkQuantCtx{
        .buf = buf,
        .mtp_fd = mtp_fd,
        .jobs = jobs,
        .slices = slices.items,
        .max_in_dim = max_in_dim,
        .allocator = allocator,
        .next_idx = std.atomic.Value(usize).init(0),
        .failed = std.atomic.Value(bool).init(false),
    };

    if (worker_count <= 1) {
        ctx.worker();
    } else {
        const threads = try allocator.alloc(std.Thread, worker_count - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |t| t.join();
        for (0..worker_count - 1) |i| {
            threads[i] = try std.Thread.spawn(.{}, DSparkQuantCtx.worker, .{&ctx});
            spawned += 1;
        }
        ctx.worker();
        for (threads[0..spawned]) |t| t.join();
    }

    if (ctx.failed.load(.acquire)) return error.ReadFailed;
}

/// Builds the full-vocabulary (`201,024` rows, `200,058` active) Affine Q4 `draft_lm_head` (`[201024, 2304]`)
/// and folds `dequant(lm_head[vid]) @ hidden_out.{weight,bias}` into `fold_weight` (`[201024, 256]` Q4)
/// + `fold_bias` (`[201024]` F32) across CPU worker threads.
pub fn buildPrunedVocabAndFold(
    allocator: std.mem.Allocator,
    buf: []u8,
    lm_head: QuantLinearRef,
    dw: *const DSparkWeights,
    num_threads: usize,
) !void {
    const v_draft = DSparkWeights.draft_vocab_size; // 201024
    const v_valid = DSparkWeights.valid_vocab_size; // 200058

    const H = Arch.hidden_size; // 2304
    const R = Arch.dspark_markov_rank; // 256
    const ho_w_f32 = try allocator.alloc(f32, H * R);
    defer allocator.free(ho_w_f32);
    const ho_b_f32 = try allocator.alloc(f32, H);
    defer allocator.free(ho_b_f32);

    const ho_w_bf16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(buf[dw.hidden_out_weight.offset .. dw.hidden_out_weight.offset + dw.hidden_out_weight.len])));
    for (ho_w_bf16, 0..) |raw_u16, idx| {
        ho_w_f32[idx] = bf16ToF32(raw_u16);
    }
    const ho_b_bf16 = std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(buf[dw.hidden_out_bias.offset .. dw.hidden_out_bias.offset + dw.hidden_out_bias.len])));
    for (ho_b_bf16, 0..) |raw_u16, idx| {
        ho_b_f32[idx] = bf16ToF32(raw_u16);
    }

    var fold_ctx = PrunedFoldCtx{
        .buf = buf,
        .lm_head = lm_head,
        .dw = dw,
        .ho_w_f32 = ho_w_f32,
        .ho_b_f32 = ho_b_f32,
        .allocator = allocator,
        .v_valid = v_valid,
        .next_tile = std.atomic.Value(usize).init(0),
        .failed = std.atomic.Value(bool).init(false),
    };

    const total_tiles = v_draft / PrunedFoldCtx.tile_rows; // 201024 / 64 = 3141 tiles
    const worker_count = @max(@as(usize, 1), @min(num_threads, total_tiles));
    if (worker_count <= 1) {
        fold_ctx.worker();
    } else {
        const threads = try allocator.alloc(std.Thread, worker_count - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |t| t.join();
        for (0..worker_count - 1) |i| {
            threads[i] = try std.Thread.spawn(.{}, PrunedFoldCtx.worker, .{&fold_ctx});
            spawned += 1;
        }
        fold_ctx.worker();
        for (threads[0..spawned]) |t| t.join();
    }
    if (fold_ctx.failed.load(.acquire)) return error.OutOfMemory;
}

const PrunedFoldCtx = struct {
    const tile_rows: usize = 64;
    const mr: usize = 8; // 8-row NEON register micro-tile
    const kc_step: usize = 256; // L1D-resident K panel
    const H: usize = Arch.hidden_size; // 2304
    const R: usize = Arch.dspark_markov_rank; // 256

    buf: []u8,
    lm_head: QuantLinearRef,
    dw: *const DSparkWeights,
    ho_w_f32: []const f32,
    ho_b_f32: []const f32,
    allocator: std.mem.Allocator,
    v_valid: usize,
    next_tile: std.atomic.Value(usize),
    failed: std.atomic.Value(bool),

    fn worker(self: *PrunedFoldCtx) void {
        const total_tiles = DSparkWeights.draft_vocab_size / tile_rows;
        const w_row_bytes: usize = switch (self.lm_head.mode) {
            .affine_q8_gs64 => (H / 4) * @sizeOf(u32), // 2304 bytes
            .affine_q4_gs64 => (H / 8) * @sizeOf(u32), // 1152 bytes
            else => unreachable,
        };
        const sb_row_bytes: usize = (H / 64) * @sizeOf(u16); // 72 bytes
        const lm_q4_u32_row: usize = H / 8; // 288
        const lm_q4_sb_row: usize = H / 64; // 36
        const fold_w_u32_row: usize = R / 8; // 32 (Q4)
        const fold_sb_row: usize = R / 64; // 4

        const deq_tile = self.allocator.alloc([H]f32, tile_rows) catch {
            self.failed.store(true, .release);
            return;
        };
        defer self.allocator.free(deq_tile);

        const fold_tile = self.allocator.alloc([R]f32, tile_rows) catch {
            self.failed.store(true, .release);
            return;
        };
        defer self.allocator.free(fold_tile);

        const fold_bias_slice = std.mem.bytesAsSlice(
            f32,
            @as([]align(4) u8, @alignCast(self.buf[self.dw.fold_bias.offset .. self.dw.fold_bias.offset + self.dw.fold_bias.len])),
        );

        while (true) {
            if (self.failed.load(.monotonic)) return;
            const tile_idx = self.next_tile.fetchAdd(1, .monotonic);
            if (tile_idx >= total_tiles) return;
            const tile_start = tile_idx * tile_rows;

            // Step A: Dequantize 64 rows of `lm_head`, quantize to Q4 `draft_lm_head`, and compute `fold_bias`
            for (0..tile_rows) |r| {
                const dst_row = tile_start + r;
                const src_w = self.buf[self.lm_head.weight.offset + dst_row * w_row_bytes ..][0..w_row_bytes];
                const src_s = self.buf[self.lm_head.scales.offset + dst_row * sb_row_bytes ..][0..sb_row_bytes];
                const src_b = self.buf[self.lm_head.biases.offset + dst_row * sb_row_bytes ..][0..sb_row_bytes];

                @memset(&fold_tile[r], 0.0);

                if (dst_row < self.v_valid) {
                    dequantizeAffineRowToBf16F32(
                        self.lm_head.mode,
                        src_w,
                        std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(src_s))),
                        std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(src_b))),
                        &deq_tile[r],
                    );
                    var b_acc0: @Vector(8, f32) = @splat(0.0);
                    var b_acc1: @Vector(8, f32) = @splat(0.0);
                    var k: usize = 0;
                    while (k < H) : (k += 16) {
                        const h0: @Vector(8, f32) = deq_tile[r][k..][0..8].*;
                        const h1: @Vector(8, f32) = deq_tile[r][k + 8 ..][0..8].*;
                        const hb0: @Vector(8, f32) = self.ho_b_f32[k..][0..8].*;
                        const hb1: @Vector(8, f32) = self.ho_b_f32[k + 8 ..][0..8].*;
                        b_acc0 = @mulAdd(@Vector(8, f32), h0, hb0, b_acc0);
                        b_acc1 = @mulAdd(@Vector(8, f32), h1, hb1, b_acc1);
                    }
                    fold_bias_slice[dst_row] = @reduce(.Add, b_acc0 + b_acc1);
                } else {
                    @memset(&deq_tile[r], 0.0);
                    fold_bias_slice[dst_row] = -std.math.inf(f32);
                }

                const lmw_off = self.dw.draft_lm_head.weight.offset + dst_row * lm_q4_u32_row * 4;
                const lms_off = self.dw.draft_lm_head.scales.offset + dst_row * lm_q4_sb_row * 2;
                const lmb_off = self.dw.draft_lm_head.biases.offset + dst_row * lm_q4_sb_row * 2;
                const lmw_dst = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(self.buf[lmw_off .. lmw_off + lm_q4_u32_row * 4])));
                const lms_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[lms_off .. lms_off + lm_q4_sb_row * 2])));
                const lmb_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[lmb_off .. lmb_off + lm_q4_sb_row * 2])));
                quantizeF32RowToAffineQ4Gs64(&deq_tile[r], lmw_dst, lms_dst, lmb_dst);
            }

            // Step B: Cache-blocked 8x32 NEON GEMM (`[64, 2304] @ [2304, 256] -> [64, 256]`)
            if (tile_start < self.v_valid) {
                var k0: usize = 0;
                while (k0 < H) : (k0 += kc_step) {
                    const k_end = @min(k0 + kc_step, H);
                    var j0: usize = 0;
                    while (j0 < R) : (j0 += 32) {
                        var sub: usize = 0;
                        while (sub < tile_rows) : (sub += mr) {
                            if (tile_start + sub >= self.v_valid) break;
                            var acc: [mr][4]@Vector(8, f32) = undefined;
                            inline for (0..mr) |r| {
                                acc[r][0] = fold_tile[sub + r][j0..][0..8].*;
                                acc[r][1] = fold_tile[sub + r][j0 + 8 ..][0..8].*;
                                acc[r][2] = fold_tile[sub + r][j0 + 16 ..][0..8].*;
                                acc[r][3] = fold_tile[sub + r][j0 + 24 ..][0..8].*;
                            }
                            for (k0..k_end) |k| {
                                const w_base = k * R + j0;
                                const w0: @Vector(8, f32) = self.ho_w_f32[w_base..][0..8].*;
                                const w1: @Vector(8, f32) = self.ho_w_f32[w_base + 8 ..][0..8].*;
                                const w2: @Vector(8, f32) = self.ho_w_f32[w_base + 16 ..][0..8].*;
                                const w3: @Vector(8, f32) = self.ho_w_f32[w_base + 24 ..][0..8].*;

                                inline for (0..mr) |r| {
                                    const hv: @Vector(8, f32) = @splat(deq_tile[sub + r][k]);
                                    acc[r][0] = @mulAdd(@Vector(8, f32), hv, w0, acc[r][0]);
                                    acc[r][1] = @mulAdd(@Vector(8, f32), hv, w1, acc[r][1]);
                                    acc[r][2] = @mulAdd(@Vector(8, f32), hv, w2, acc[r][2]);
                                    acc[r][3] = @mulAdd(@Vector(8, f32), hv, w3, acc[r][3]);
                                }
                            }
                            inline for (0..mr) |r| {
                                fold_tile[sub + r][j0..][0..8].* = acc[r][0];
                                fold_tile[sub + r][j0 + 8 ..][0..8].* = acc[r][1];
                                fold_tile[sub + r][j0 + 16 ..][0..8].* = acc[r][2];
                                fold_tile[sub + r][j0 + 24 ..][0..8].* = acc[r][3];
                            }
                        }
                    }
                }
            }

            // Step C: Quantize each `[256]` folded row to `affine_q4_gs64` directly into `fold_weight`
            for (0..tile_rows) |r| {
                const dst_row = tile_start + r;
                if (dst_row >= self.v_valid) {
                    @memset(&fold_tile[r], 0.0);
                }
                const fw_off = self.dw.fold_weight.weight.offset + dst_row * fold_w_u32_row * 4;
                const fs_off = self.dw.fold_weight.scales.offset + dst_row * fold_sb_row * 2;
                const fb_off = self.dw.fold_weight.biases.offset + dst_row * fold_sb_row * 2;

                const fw_dst = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(self.buf[fw_off .. fw_off + fold_w_u32_row * 4])));
                const fs_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[fs_off .. fs_off + fold_sb_row * 2])));
                const fb_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[fb_off .. fb_off + fold_sb_row * 2])));

                quantizeF32RowToAffineQ4Gs64(&fold_tile[r], fw_dst, fs_dst, fb_dst);
            }
        }
    }
};

// ============================================================================
// BF16 & Affine Q8 (gs=64) Vectorized Conversion / Quantization Primitives
// ============================================================================

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F80_0000) == 0x7F80_0000 and (bits & 0x007F_FFFF) != 0) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const rounding_bias: u32 = 0x0000_7FFF + ((bits >> 16) & 1);
    return @truncate((bits + rounding_bias) >> 16);
}

pub fn softmax4(x: [4]f32) [4]f32 {
    const m = @max(@max(x[0], x[1]), @max(x[2], x[3]));
    var e: [4]f64 = undefined;
    var sum: f64 = 0.0;
    for (0..4) |i| {
        e[i] = @exp(@as(f64, x[i] - m));
        sum += e[i];
    }
    var out: [4]f32 = undefined;
    for (0..4) |i| {
        out[i] = @floatCast(e[i] / sum);
    }
    return out;
}

/// Vectorized CPU quantization of a BF16 row (`in_dim` multiple of 64) to MLX `affine_q8_gs64`.
pub fn quantizeBf16RowToAffineQ8Gs64(
    src_bf16: []const u16,
    dst_w_u32: []u32,
    dst_scales_bf16: []u16,
    dst_biases_bf16: []u16,
) void {
    const n_groups = src_bf16.len / 64;
    var group_f32: [64]f32 = undefined;
    for (0..n_groups) |g| {
        const g_src = src_bf16[g * 64 ..][0..64];
        inline for (0..8) |v| {
            const u16_vec: @Vector(8, u16) = g_src[v * 8 ..][0..8].*;
            const u32_vec: @Vector(8, u32) = @intCast(u16_vec);
            const shifted: @Vector(8, u32) = u32_vec << @as(@Vector(8, u5), @splat(16));
            group_f32[v * 8 ..][0..8].* = @bitCast(shifted);
        }
        quantizeGroup64F32(&group_f32, dst_w_u32[g * 16 ..][0..16], &dst_scales_bf16[g], &dst_biases_bf16[g]);
    }
}

/// Vectorized CPU quantization of an F32 row (`in_dim` multiple of 64) to MLX `affine_q8_gs64`.
pub fn quantizeF32RowToAffineQ8Gs64(
    src_f32: []const f32,
    dst_w_u32: []u32,
    dst_scales_bf16: []u16,
    dst_biases_bf16: []u16,
) void {
    const n_groups = src_f32.len / 64;
    for (0..n_groups) |g| {
        quantizeGroup64F32(
            src_f32[g * 64 ..][0..64],
            dst_w_u32[g * 16 ..][0..16],
            &dst_scales_bf16[g],
            &dst_biases_bf16[g],
        );
    }
}

inline fn quantizeGroup64F32(
    vals: *const [64]f32,
    dst_u32: *[16]u32,
    out_scale_bf16: *u16,
    out_bias_bf16: *u16,
) void {
    var vmin: @Vector(8, f32) = vals[0..8].*;
    var vmax: @Vector(8, f32) = vmin;
    inline for (1..8) |v| {
        const vec: @Vector(8, f32) = vals[v * 8 ..][0..8].*;
        vmin = @min(vmin, vec);
        vmax = @max(vmax, vec);
    }
    const gmin = @reduce(.Min, vmin);
    const gmax = @reduce(.Max, vmax);

    const bias_bf = f32ToBf16(gmin);
    out_bias_bf16.* = bias_bf;
    if (gmax <= gmin) {
        out_scale_bf16.* = 0;
        @memset(dst_u32, 0);
        return;
    }

    const bias_q = bf16ToF32(bias_bf);
    const raw_scale = @max((gmax - bias_q) / 255.0, 0.0);
    const scale_bf = f32ToBf16(raw_scale);
    out_scale_bf16.* = scale_bf;
    const scale_q = bf16ToF32(scale_bf);
    if (scale_q <= 0.0) {
        @memset(dst_u32, 0);
        return;
    }

    const inv_scale_vec: @Vector(8, f32) = @splat(1.0 / scale_q);
    const bias_vec: @Vector(8, f32) = @splat(bias_q);
    const zero_vec: @Vector(8, f32) = @splat(0.0);
    const max_vec: @Vector(8, f32) = @splat(255.0);

    var q_bytes: [64]u8 align(4) = undefined;
    inline for (0..8) |v| {
        const vec: @Vector(8, f32) = vals[v * 8 ..][0..8].*;
        const scaled = @round((vec - bias_vec) * inv_scale_vec);
        const clamped = @min(@max(scaled, zero_vec), max_vec);
        const u8_vec: @Vector(8, u8) = @intFromFloat(clamped);
        q_bytes[v * 8 ..][0..8].* = u8_vec;
    }
    dst_u32.* = @bitCast(q_bytes);
}

/// Dequantizes an affine Q8 or Q4 (`gs=64`) row matching `mx.dequantize(..., dtype=bfloat16).astype(float32)`.
pub fn dequantizeAffineRowToBf16F32(
    mode: QuantMode,
    w_bytes: []const u8,
    scales_bf16: []const u16,
    biases_bf16: []const u16,
    out_f32: []f32,
) void {
    const n_groups = scales_bf16.len;
    switch (mode) {
        .affine_q8_gs64 => {
            for (0..n_groups) |g| {
                const sc = bf16ToF32(scales_bf16[g]);
                const bi = bf16ToF32(biases_bf16[g]);
                const codes = w_bytes[g * 64 ..][0..64];
                for (0..64) |u| {
                    const val = @as(f32, @floatFromInt(codes[u])) * sc + bi;
                    out_f32[g * 64 + u] = bf16ToF32(f32ToBf16(val));
                }
            }
        },
        .affine_q4_gs64 => {
            for (0..n_groups) |g| {
                const sc = bf16ToF32(scales_bf16[g]);
                const bi = bf16ToF32(biases_bf16[g]);
                const packed_bytes = w_bytes[g * 32 ..][0..32];
                for (0..32) |b_idx| {
                    const byte = packed_bytes[b_idx];
                    const lo: u8 = byte & 0x0F;
                    const hi: u8 = byte >> 4;
                    out_f32[g * 64 + b_idx * 2 + 0] = bf16ToF32(f32ToBf16(@as(f32, @floatFromInt(lo)) * sc + bi));
                    out_f32[g * 64 + b_idx * 2 + 1] = bf16ToF32(f32ToBf16(@as(f32, @floatFromInt(hi)) * sc + bi));
                }
            }
        },
        else => unreachable,
    }
}

// ============================================================================
// Layout Allocation & Zero-Copy `mmap` Cache Helpers
// ============================================================================

fn allocAligned(cursor: *usize, byte_len: usize) BufRef {
    if (byte_len == 0) return .{ .offset = 0, .len = 0 };
    const aligned_off = std.mem.alignForward(usize, cursor.*, tensor_align);
    cursor.* = aligned_off + byte_len;
    return .{ .offset = aligned_off, .len = byte_len };
}

pub fn quantizeF32RowToAffineQ4Gs64(
    src_f32: []const f32,
    dst_w_u32: []u32,
    dst_scales_bf16: []u16,
    dst_biases_bf16: []u16,
) void {
    const n_groups = src_f32.len / 64;
    for (0..n_groups) |g| {
        quantizeGroup64Q4F32(
            src_f32[g * 64 ..][0..64],
            dst_w_u32[g * 8 ..][0..8],
            &dst_scales_bf16[g],
            &dst_biases_bf16[g],
        );
    }
}

inline fn quantizeGroup64Q4F32(
    vals: *const [64]f32,
    dst_u32: *[8]u32,
    out_scale_bf16: *u16,
    out_bias_bf16: *u16,
) void {
    var vmin: @Vector(8, f32) = vals[0..8].*;
    var vmax: @Vector(8, f32) = vmin;
    inline for (1..8) |v| {
        const vec: @Vector(8, f32) = vals[v * 8 ..][0..8].*;
        vmin = @min(vmin, vec);
        vmax = @max(vmax, vec);
    }
    const gmin = @reduce(.Min, vmin);
    const gmax = @reduce(.Max, vmax);

    const bias_bf = f32ToBf16(gmin);
    out_bias_bf16.* = bias_bf;
    if (gmax <= gmin) {
        out_scale_bf16.* = 0;
        @memset(dst_u32, 0);
        return;
    }

    const bias_q = bf16ToF32(bias_bf);
    const raw_scale = @max((gmax - bias_q) / 15.0, 0.0);
    const scale_bf = f32ToBf16(raw_scale);
    out_scale_bf16.* = scale_bf;
    const scale_q = bf16ToF32(scale_bf);
    if (scale_q <= 0.0) {
        @memset(dst_u32, 0);
        return;
    }

    const inv_scale_vec: @Vector(8, f32) = @splat(1.0 / scale_q);
    const bias_vec: @Vector(8, f32) = @splat(bias_q);
    const zero_vec: @Vector(8, f32) = @splat(0.0);
    const max_vec: @Vector(8, f32) = @splat(15.0);

    var q_nibbles: [64]u8 = undefined;
    inline for (0..8) |v| {
        const vec: @Vector(8, f32) = vals[v * 8 ..][0..8].*;
        const scaled = @round((vec - bias_vec) * inv_scale_vec);
        const clamped = @min(@max(scaled, zero_vec), max_vec);
        const u8_vec: @Vector(8, u8) = @intFromFloat(clamped);
        q_nibbles[v * 8 ..][0..8].* = u8_vec;
    }
    var packed_bytes: [32]u8 align(4) = undefined;
    for (0..32) |b_idx| {
        packed_bytes[b_idx] = (q_nibbles[b_idx * 2] & 0x0F) | ((q_nibbles[b_idx * 2 + 1] & 0x0F) << 4);
    }
    dst_u32.* = @bitCast(packed_bytes);
}

fn allocSyntheticAffineQ4(cursor: *usize, out_dim: usize, in_dim: usize) QuantLinearRef {
    const w_ref = allocAligned(cursor, out_dim * (in_dim / 8) * @sizeOf(u32));
    const s_ref = allocAligned(cursor, out_dim * (in_dim / 64) * @sizeOf(u16));
    const b_ref = allocAligned(cursor, out_dim * (in_dim / 64) * @sizeOf(u16));
    return .{
        .mode = .affine_q4_gs64,
        .out_dim = @intCast(out_dim),
        .in_dim = @intCast(in_dim),
        .weight = w_ref,
        .scales = s_ref,
        .biases = b_ref,
    };
}

fn allocSyntheticAffineQ8(cursor: *usize, out_dim: usize, in_dim: usize) QuantLinearRef {
    const w_ref = allocAligned(cursor, out_dim * (in_dim / 4) * @sizeOf(u32));
    const s_ref = allocAligned(cursor, out_dim * (in_dim / 64) * @sizeOf(u16));
    const b_ref = allocAligned(cursor, out_dim * (in_dim / 64) * @sizeOf(u16));
    return .{
        .mode = .affine_q8_gs64,
        .out_dim = @intCast(out_dim),
        .in_dim = @intCast(in_dim),
        .weight = w_ref,
        .scales = s_ref,
        .biases = b_ref,
    };
}

fn allocFromSafetensor(
    allocator: std.mem.Allocator,
    jobs: *std.ArrayList(CopyJob),
    cursor: *usize,
    hasher: *Fnv1a64,
    st: *const SafetensorSet,
    source: CopySource,
    name: []const u8,
    expected_dtype: DType,
    expected_shape: []const usize,
) !BufRef {
    const info = try st.require(name, expected_dtype, expected_shape);
    const ref = allocAligned(cursor, info.byte_len);
    hasher.updateBytes(name);
    hasher.updateU64(@backingInt(info.dtype));
    hasher.updateU64(info.file_offset);
    hasher.updateU64(info.byte_len);
    try jobs.append(allocator, .{
        .source = source,
        .shard_idx = info.shard_idx,
        .file_offset = info.file_offset,
        .dst_offset = ref.offset,
        .byte_len = info.byte_len,
    });
    return ref;
}

fn allocQuantLinearFromSafetensor(
    allocator: std.mem.Allocator,
    jobs: *std.ArrayList(CopyJob),
    cursor: *usize,
    hasher: *Fnv1a64,
    st: *const SafetensorSet,
    source: CopySource,
    prefix: []const u8,
    out_dim: usize,
    in_dim: usize,
) !QuantLinearRef {
    if (in_dim % 64 != 0) return error.InvalidQuantShape;
    var buf_w: [192]u8 = undefined;
    var buf_s: [192]u8 = undefined;
    var buf_b: [192]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&buf_w, "{s}.weight", .{prefix});
    const s_name = try std.fmt.bufPrint(&buf_s, "{s}.scales", .{prefix});
    const b_name = try std.fmt.bufPrint(&buf_b, "{s}.biases", .{prefix});

    const w_info = st.get(w_name) orelse return error.TensorNotFound;
    if (w_info.dtype != .U32 or w_info.ndim != 2 or w_info.shape[0] != out_dim) {
        return error.ShapeMismatch;
    }

    const mode: QuantMode = if (w_info.shape[1] == in_dim / 4)
        .affine_q8_gs64
    else if (w_info.shape[1] == in_dim / 8)
        .affine_q4_gs64
    else
        return error.ShapeMismatch;

    const w_ref = try allocFromSafetensor(
        allocator,
        jobs,
        cursor,
        hasher,
        st,
        source,
        w_name,
        .U32,
        &.{ out_dim, w_info.shape[1] },
    );
    const s_ref = try allocFromSafetensor(
        allocator,
        jobs,
        cursor,
        hasher,
        st,
        source,
        s_name,
        .BF16,
        &.{ out_dim, in_dim / 64 },
    );
    const b_ref = try allocFromSafetensor(
        allocator,
        jobs,
        cursor,
        hasher,
        st,
        source,
        b_name,
        .BF16,
        &.{ out_dim, in_dim / 64 },
    );

    return .{
        .mode = mode,
        .out_dim = @intCast(out_dim),
        .in_dim = @intCast(in_dim),
        .weight = w_ref,
        .scales = s_ref,
        .biases = b_ref,
    };
}

fn allocExpertProj(
    allocator: std.mem.Allocator,
    plan: *WeightPlan,
    cursor: *usize,
    hasher: *Fnv1a64,
    st: *const SafetensorSet,
    prefix: []const u8,
    out_dim: usize,
    in_dim: usize,
) !ExpertProjRef {
    var buf_w: [192]u8 = undefined;
    var buf_s: [192]u8 = undefined;
    var buf_b: [192]u8 = undefined;
    var buf_g: [192]u8 = undefined;

    const w_name = try std.fmt.bufPrint(&buf_w, "{s}.weight", .{prefix});
    const s_name = try std.fmt.bufPrint(&buf_s, "{s}.scales", .{prefix});
    const b_name = try std.fmt.bufPrint(&buf_b, "{s}.biases", .{prefix});
    const g_name = try std.fmt.bufPrint(&buf_g, "{s}.global_scale", .{prefix});

    const w_ref = try allocFromSafetensor(
        allocator,
        &plan.copy_jobs,
        cursor,
        hasher,
        st,
        .backbone,
        w_name,
        .U32,
        &.{ Arch.n_experts, out_dim, in_dim / 8 },
    );

    if (st.get(g_name) != null) {
        // NVFP4 (gs=16): U8 scales [128, out_dim, in_dim/16], no biases, F32 [128] global_scale pre-divided by 2688.0
        if (st.get(b_name) != null) return error.InvalidExpertFormat;
        const s_ref = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            st,
            .backbone,
            s_name,
            .U8,
            &.{ Arch.n_experts, out_dim, in_dim / 16 },
        );
        const g_ref = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            st,
            .backbone,
            g_name,
            .F32,
            &.{Arch.n_experts},
        );
        try plan.nvfp4_scale_refs.append(allocator, .{ .ref = g_ref });

        return .{
            .mode = .nvfp4_gs16,
            .out_dim = @intCast(out_dim),
            .in_dim = @intCast(in_dim),
            .weight = w_ref,
            .scales = s_ref,
            .biases = .{},
            .global_scale = g_ref,
        };
    } else {
        // Affine Q4 (gs=64): BF16 scales & biases [128, out_dim, in_dim/64], synthetic F32 [128] = 1.0 global_scale
        const s_ref = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            st,
            .backbone,
            s_name,
            .BF16,
            &.{ Arch.n_experts, out_dim, in_dim / 64 },
        );
        const b_ref = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            st,
            .backbone,
            b_name,
            .BF16,
            &.{ Arch.n_experts, out_dim, in_dim / 64 },
        );
        const g_ref = allocAligned(cursor, Arch.n_experts * @sizeOf(f32));
        try plan.affine_ones_refs.append(allocator, g_ref);

        return .{
            .mode = .affine_q4_gs64,
            .out_dim = @intCast(out_dim),
            .in_dim = @intCast(in_dim),
            .weight = w_ref,
            .scales = s_ref,
            .biases = b_ref,
            .global_scale = g_ref,
        };
    }
}

fn allocDSparkQuantLinear(
    allocator: std.mem.Allocator,
    quant_jobs: *std.ArrayList(DSparkQuantJob),
    cursor: *usize,
    hasher: *Fnv1a64,
    mst: *const SafetensorSet,
    weight_name: []const u8,
    out_dim: usize,
    in_dim: usize,
) !QuantLinearRef {
    const info = try mst.require(weight_name, .BF16, &.{ out_dim, in_dim });
    hasher.updateBytes(weight_name);
    hasher.updateU64(info.file_offset);
    hasher.updateU64(info.byte_len);

    const ref = allocSyntheticAffineQ8(cursor, out_dim, in_dim);
    try quant_jobs.append(allocator, .{
        .file_offset = info.file_offset,
        .out_dim = @intCast(out_dim),
        .in_dim = @intCast(in_dim),
        .target = ref,
    });
    return ref;
}

const CreatedCacheMap = struct {
    mmap_base: *align(page_align) anyopaque,
    mmap_total_len: usize,
    tmp_path_z: [:0]u8,
};

extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;
const MADV_WILLNEED: c_int = 3;

fn createWritableCacheMapping(
    allocator: std.mem.Allocator,
    cache_path: []const u8,
    payload_bytes: usize,
) !CreatedCacheMap {
    const pid = std.c.getpid();
    const tmp_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}", .{ cache_path, pid }, 0);
    errdefer allocator.free(tmp_path_z);

    const fd = std.c.open(
        tmp_path_z.ptr,
        .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true },
        @as(std.c.mode_t, 0o644),
    );
    if (fd < 0) return error.OpenFailed;
    defer _ = std.c.close(fd);

    const total_file_len = page_align + payload_bytes;
    if (std.c.ftruncate(fd, @intCast(total_file_len)) != 0) {
        _ = std.c.unlink(tmp_path_z.ptr);
        return error.WriteFailed;
    }

    const prot_rw: std.c.PROT = .{ .READ = true, .WRITE = true };
    const raw = std.c.mmap(null, total_file_len, prot_rw, .{ .TYPE = .SHARED }, fd, 0);
    if (raw == std.c.MAP_FAILED) {
        _ = std.c.unlink(tmp_path_z.ptr);
        return error.MmapFailed;
    }

    return .{
        .mmap_base = @alignCast(raw),
        .mmap_total_len = total_file_len,
        .tmp_path_z = tmp_path_z,
    };
}

fn writeCacheHeader(hdr_page_ptr: [*]u8, plan: *const WeightPlan) void {
    @memset(hdr_page_ptr[0..page_align], 0);
    var hdr = CacheHeader{
        .magic = cache_magic,
        .version = cache_version,
        .has_dspark = if (plan.dspark != null) 1 else 0,
        .layout_hash = plan.layout_hash,
        .total_bytes = plan.total_bytes,
        .layer_alphas = @splat(@splat(0.0)),
        .markov_alpha = @splat(0.0),
    };
    if (plan.dspark) |dw| {
        for (0..Arch.dspark_layers) |l| {
            hdr.layer_alphas[l] = dw.layers[l].alpha;
        }
        hdr.markov_alpha = dw.markov_alpha;
    }
    @memcpy(hdr_page_ptr[0..@sizeOf(CacheHeader)], std.mem.asBytes(&hdr));
}

fn validateCacheHeaderBytes(hdr_bytes: []const u8, plan: *const WeightPlan) bool {
    if (hdr_bytes.len < @sizeOf(CacheHeader)) return false;
    var hdr: CacheHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), hdr_bytes[0..@sizeOf(CacheHeader)]);
    if (!std.mem.eql(u8, &hdr.magic, &cache_magic)) return false;
    if (hdr.version != cache_version) return false;
    const exp_dspark: u32 = if (plan.dspark != null) 1 else 0;
    if (hdr.has_dspark != exp_dspark) return false;
    if (hdr.layout_hash != plan.layout_hash) return false;
    if (hdr.total_bytes != plan.total_bytes) return false;
    return true;
}

fn tryBindExistingMmapCache(
    ctx_ptr: *c.InkMetalCtx,
    cache_path: []const u8,
    plan: *const WeightPlan,
) ?ModelWeights {
    var path_buf: [4096]u8 = undefined;
    const path_z = st_mod.toPosixPathBuf(cache_path, &path_buf) catch return null;
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return null;
    defer _ = std.c.close(fd);

    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return null;
    const expected_file_size = page_align + plan.total_bytes;
    if (@as(u64, @intCast(st.size)) != expected_file_size) return null;

    var hdr_buf: [@sizeOf(CacheHeader)]u8 = undefined;
    st_mod.preadExact(fd, &hdr_buf, 0) catch return null;
    if (!validateCacheHeaderBytes(&hdr_buf, plan)) return null;

    // Map payload starting at page 1 (`offset = 16384`) zero-copy from unified page cache!
    const prot_ro: std.c.PROT = .{ .READ = true };
    var raw = std.c.mmap(null, plan.total_bytes, prot_ro, .{ .TYPE = .SHARED }, fd, page_align);
    if (raw == std.c.MAP_FAILED) return null;

    var metal_buf = c.ink_metal_wrap_nocopy(ctx_ptr, raw, plan.total_bytes);
    if (metal_buf == null) {
        _ = std.c.munmap(@alignCast(raw), plan.total_bytes);
        // Defensive fallback to copy-on-write PROT_READ|PROT_WRITE MAP_PRIVATE
        raw = std.c.mmap(null, plan.total_bytes, .{ .READ = true, .WRITE = true }, .{ .TYPE = .PRIVATE }, fd, page_align);
        if (raw == std.c.MAP_FAILED) return null;
        metal_buf = c.ink_metal_wrap_nocopy(ctx_ptr, raw, plan.total_bytes);
        if (metal_buf == null) {
            _ = std.c.munmap(@alignCast(raw), plan.total_bytes);
            return null;
        }
    }

    _ = madvise(raw, plan.total_bytes, MADV_WILLNEED);

    return ModelWeights{
        .metal_buf = metal_buf.?,
        .base_ptr = @ptrCast(raw),
        .total_bytes = plan.total_bytes,
        .mmap_base = @alignCast(raw),
        .mmap_total_len = plan.total_bytes,
        .loaded_from_cache = true,
        .load_ms = 0.0,
        .embed_w = plan.embed_w,
        .embed_scales = plan.embed_scales,
        .embed_biases = plan.embed_biases,
        .embed_norm = plan.embed_norm,
        .final_input_query = plan.final_input_query,
        .final_norm = plan.final_norm,
        .lm_head = plan.lm_head,
        .layers = plan.layers,
        .dspark = plan.dspark,
    };
}

const Fnv1a64 = struct {
    state: u64 = 0xcbf29ce484222325,

    fn init() Fnv1a64 {
        return .{};
    }

    fn updateBytes(self: *Fnv1a64, data: []const u8) void {
        for (data) |b| {
            self.state ^= b;
            self.state *%= 0x100000001b3;
        }
    }

    fn updateU64(self: *Fnv1a64, val: u64) void {
        const bytes = std.mem.toBytes(std.mem.nativeToLittle(u64, val));
        self.updateBytes(&bytes);
    }

    fn final(self: Fnv1a64) u64 {
        return self.state;
    }
};

fn monotonicNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

// ============================================================================
// Native Upstream HuggingFace (`model.llm.*`, NVFP4 + MXFP8 + BF16) Loader
// ============================================================================

pub inline fn decodeFp8E4m3(b: u8) f32 {
    const sign: f32 = if ((b & 0x80) != 0) -1.0 else 1.0;
    const exp: u8 = (b >> 3) & 0x0F;
    const mant: u8 = b & 0x07;
    if (exp == 15 and mant == 7) return 0.0; // E4M3FN NaN
    if (exp == 0) {
        return sign * (@as(f32, @floatFromInt(mant)) * 0.125) * (1.0 / 64.0);
    }
    const base = 1.0 + @as(f32, @floatFromInt(mant)) * 0.125;
    return sign * std.math.ldexp(base, @as(i32, exp) - 7);
}

pub inline fn decodeUe8m0(b: u8) f32 {
    if (b == 0xFF) return 0.0; // OCP UE8M0 NaN
    return std.math.ldexp(@as(f32, 1.0), @as(i32, b) - 127);
}

fn scheduleHfBf16SubQuant(
    allocator: std.mem.Allocator,
    plan: *WeightPlan,
    hasher: *Fnv1a64,
    st: *const SafetensorSet,
    name: []const u8,
    dst_row_offset: usize,
    row_count: usize,
    in_dim: usize,
    target: QuantLinearRef,
) !void {
    const info = try st.require(name, .BF16, &.{ row_count, in_dim });
    hasher.updateBytes(name);
    hasher.updateU64(info.file_offset);
    hasher.updateU64(info.byte_len);
    hasher.updateU64(dst_row_offset);
    try plan.backbone_bf16_quant_jobs.append(allocator, .{
        .shard_idx = info.shard_idx,
        .file_offset = info.file_offset,
        .dst_row_offset = @intCast(dst_row_offset),
        .row_count = @intCast(row_count),
        .in_dim = @intCast(in_dim),
        .target = target,
    });
}

fn allocHfBf16ToF32(
    allocator: std.mem.Allocator,
    plan: *WeightPlan,
    cursor: *usize,
    hasher: *Fnv1a64,
    st: *const SafetensorSet,
    name: []const u8,
    expected_shape: []const usize,
) !BufRef {
    const info = try st.require(name, .BF16, expected_shape);
    const elem_count = info.numel();
    const ref = allocAligned(cursor, elem_count * @sizeOf(f32));
    hasher.updateBytes(name);
    hasher.updateU64(info.file_offset);
    hasher.updateU64(info.byte_len);
    try plan.bf16_to_f32_jobs.append(allocator, .{
        .shard_idx = info.shard_idx,
        .file_offset = info.file_offset,
        .elem_count = elem_count,
        .dst = ref,
    });
    return ref;
}

fn allocHfExpertProj(
    allocator: std.mem.Allocator,
    plan: *WeightPlan,
    cursor: *usize,
    hasher: *Fnv1a64,
    st: *const SafetensorSet,
    prefix: []const u8,
    out_dim: usize,
    in_dim: usize,
) !ExpertProjRef {
    var buf_w: [192]u8 = undefined;
    var buf_s: [192]u8 = undefined;
    var buf_a: [192]u8 = undefined;
    var buf_d: [192]u8 = undefined;

    const w_name = try std.fmt.bufPrint(&buf_w, "{s}_weight", .{prefix});
    const s_name = try std.fmt.bufPrint(&buf_s, "{s}_weight_scale", .{prefix});
    const w_info = st.get(w_name) orelse return error.TensorNotFound;

    if (w_info.dtype == .U8) {
        // NVFP4 (gs=16): `U8 [128, out_dim, in_dim/2]` + `F8_E4M3 [128, out_dim, in_dim/16]` + `F32 [128]` amax / denom
        const a_name = try std.fmt.bufPrint(&buf_a, "{s}_weight_amax", .{prefix});
        const d_name = try std.fmt.bufPrint(&buf_d, "{s}_weight_outer_scale_denominator", .{prefix});

        const w_ref = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            st,
            .backbone,
            w_name,
            .U8,
            &.{ Arch.n_experts, out_dim, in_dim / 2 },
        );
        const s_ref = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            st,
            .backbone,
            s_name,
            .F8_E4M3,
            &.{ Arch.n_experts, out_dim, in_dim / 16 },
        );
        const g_ref = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            st,
            .backbone,
            a_name,
            .F32,
            &.{Arch.n_experts},
        );

        var denom: f32 = Arch.nvfp4_denom;
        if (st.get(d_name)) |d_info| {
            try d_info.check(.F32, &.{1});
            var d_raw: [4]u8 = undefined;
            try st.readTensor(d_info, &d_raw);
            const d_val: f32 = @bitCast(std.mem.readInt(u32, &d_raw, .little));
            if (d_val > 0.0 and std.math.isFinite(d_val)) {
                denom = d_val;
            }
            hasher.updateU64(@as(u32, @bitCast(denom)));
        }
        try plan.nvfp4_scale_refs.append(allocator, .{ .ref = g_ref, .denom = denom });

        return .{
            .mode = .nvfp4_gs16,
            .out_dim = @intCast(out_dim),
            .in_dim = @intCast(in_dim),
            .weight = w_ref,
            .scales = s_ref,
            .biases = .{},
            .global_scale = g_ref,
        };
    } else if (w_info.dtype == .F8_E4M3) {
        // MXFP8 (gs=32): `F8_E4M3 [128, out_dim, in_dim]` + `U8 (UE8M0) [128, out_dim, in_dim/32]`
        // Materialized on cold cache creation into `affine_q4_gs64` matching `oQ4e` Metal 4.0 kernels.
        try w_info.check(.F8_E4M3, &.{ Arch.n_experts, out_dim, in_dim });
        const s_info = try st.require(s_name, .U8, &.{ Arch.n_experts, out_dim, in_dim / 32 });

        hasher.updateBytes(w_name);
        hasher.updateU64(w_info.file_offset);
        hasher.updateU64(w_info.byte_len);
        hasher.updateBytes(s_name);
        hasher.updateU64(s_info.file_offset);
        hasher.updateU64(s_info.byte_len);

        const total_rows = Arch.n_experts * out_dim;
        const w_ref = allocAligned(cursor, total_rows * (in_dim / 8) * @sizeOf(u32));
        const s_ref = allocAligned(cursor, total_rows * (in_dim / 64) * @sizeOf(u16));
        const b_ref = allocAligned(cursor, total_rows * (in_dim / 64) * @sizeOf(u16));
        const g_ref = allocAligned(cursor, Arch.n_experts * @sizeOf(f32));
        try plan.affine_ones_refs.append(allocator, g_ref);

        const target = ExpertProjRef{
            .mode = .affine_q4_gs64,
            .out_dim = @intCast(out_dim),
            .in_dim = @intCast(in_dim),
            .weight = w_ref,
            .scales = s_ref,
            .biases = b_ref,
            .global_scale = g_ref,
        };
        try plan.mxfp8_expert_quant_jobs.append(allocator, .{
            .w_shard_idx = w_info.shard_idx,
            .w_file_offset = w_info.file_offset,
            .s_shard_idx = s_info.shard_idx,
            .s_file_offset = s_info.file_offset,
            .total_rows = @intCast(total_rows),
            .in_dim = @intCast(in_dim),
            .target = target,
        });
        return target;
    } else {
        return error.InvalidExpertFormat;
    }
}

fn buildHfBackbonePlan(
    allocator: std.mem.Allocator,
    plan: *WeightPlan,
    backbone_st: *const SafetensorSet,
    cursor: *usize,
    hasher: *Fnv1a64,
) !void {
    hasher.updateU64(0x48465F4D4F444F50); // "HF_MODOP"

    // 1. Top-level backbone tensors (`model.llm.*`)
    const emb_q8 = allocSyntheticAffineQ8(cursor, Arch.vocab_size, Arch.hidden_size);
    plan.embed_w = emb_q8.weight;
    plan.embed_scales = emb_q8.scales;
    plan.embed_biases = emb_q8.biases;
    try scheduleHfBf16SubQuant(
        allocator,
        plan,
        hasher,
        backbone_st,
        "model.llm.embed.weight",
        0,
        Arch.vocab_size,
        Arch.hidden_size,
        emb_q8,
    );

    plan.embed_norm = try allocFromSafetensor(
        allocator,
        &plan.copy_jobs,
        cursor,
        hasher,
        backbone_st,
        .backbone,
        "model.llm.embed_norm.weight",
        .BF16,
        &.{Arch.hidden_size},
    );
    plan.final_input_query = try allocFromSafetensor(
        allocator,
        &plan.copy_jobs,
        cursor,
        hasher,
        backbone_st,
        .backbone,
        "model.llm.attn_res.output_query",
        .F32,
        &.{Arch.hidden_size},
    );
    plan.final_norm = try allocFromSafetensor(
        allocator,
        &plan.copy_jobs,
        cursor,
        hasher,
        backbone_st,
        .backbone,
        "model.llm.norm.weight",
        .BF16,
        &.{Arch.hidden_size},
    );

    // Support `lm_head.{weight,scales,biases}` Q8 LoRA overlays when present in `model.safetensors.index.json`.
    if (backbone_st.get("lm_head.weight") != null) {
        plan.lm_head = try allocQuantLinearFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            "lm_head",
            Arch.vocab_size,
            Arch.hidden_size,
        );
    } else {
        plan.lm_head = allocSyntheticAffineQ8(cursor, Arch.vocab_size, Arch.hidden_size);
        try scheduleHfBf16SubQuant(
            allocator,
            plan,
            hasher,
            backbone_st,
            "model.llm.unembed.weight",
            0,
            Arch.vocab_size,
            Arch.hidden_size,
            plan.lm_head,
        );
    }

    const core_layers = Arch.core_end - Arch.core_start; // 12
    const mcq_info = try backbone_st.require(
        "model.llm.middle_cycle_cross_pass_queries",
        .F32,
        &.{ 2 * core_layers, Arch.hidden_size },
    );
    const mckv_info = try backbone_st.require(
        "model.llm.middle_cycle_cross_pass_kv_queries",
        .F32,
        &.{ 2 * core_layers, Arch.hidden_size },
    );
    if (backbone_st.get("model.llm.attn_res.attn_queries.23") != null) {
        return error.UnexpectedTensorPresent;
    }

    // 2. All 24 decoder layers
    var name_buf: [192]u8 = undefined;
    var name_buf2: [192]u8 = undefined;
    var name_buf3: [192]u8 = undefined;

    for (0..Arch.num_layers) |l| {
        const is_sliding = Arch.isSliding(l);
        const has_loop = (l >= Arch.core_start and l < Arch.core_end);
        var lw = LayerWeights{
            .is_sliding = is_sliding,
            .has_loop = has_loop,
        };

        if (l == 0) {
            lw.attn_input_query = .{};
        } else {
            const q_name = try std.fmt.bufPrint(&name_buf, "model.llm.attn_res.attn_queries.{d}", .{l - 1});
            lw.attn_input_query = if (is_sliding)
                try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    cursor,
                    hasher,
                    backbone_st,
                    .backbone,
                    q_name,
                    .F32,
                    &.{Arch.hidden_size},
                )
            else
                try allocFromSafetensor(
                    allocator,
                    &plan.copy_jobs,
                    cursor,
                    hasher,
                    backbone_st,
                    .backbone,
                    q_name,
                    .F32,
                    &.{ 3, Arch.hidden_size },
                );
        }

        lw.mlp_input_query = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            try std.fmt.bufPrint(&name_buf, "model.llm.attn_res.mlp_queries.{d}", .{l}),
            .F32,
            &.{Arch.hidden_size},
        );

        if (is_sliding) {
            lw.attn_norm = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                cursor,
                hasher,
                backbone_st,
                .backbone,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn_norm.weight", .{l}),
                .BF16,
                &.{Arch.hidden_size},
            );
        } else {
            lw.q_input_norm = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                cursor,
                hasher,
                backbone_st,
                .backbone,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.q_input_norm.weight", .{l}),
                .BF16,
                &.{Arch.hidden_size},
            );
            lw.k_input_norm = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                cursor,
                hasher,
                backbone_st,
                .backbone,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.k_input_norm.weight", .{l}),
                .BF16,
                &.{Arch.hidden_size},
            );
            lw.v_input_norm = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                cursor,
                hasher,
                backbone_st,
                .backbone,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.v_input_norm.weight", .{l}),
                .BF16,
                &.{Arch.hidden_size},
            );
        }

        lw.mlp_norm = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp_norm.weight", .{l}),
            .BF16,
            &.{Arch.hidden_size},
        );

        if (has_loop) {
            const c_idx = l - Arch.core_start;
            const row_bytes = Arch.hidden_size * @sizeOf(f32);
            lw.loop_message_query = allocAligned(cursor, 4 * row_bytes);
            hasher.updateU64(mcq_info.file_offset);
            hasher.updateU64(mckv_info.file_offset);
            hasher.updateU64(c_idx);

            // Slot ordering verified against `Inkling-2-Mini-oQ4e`: [0]=attn(mcq[2c]), [1]=k(mckv[2c]), [2]=v(mckv[2c+1]), [3]=mlp(mcq[2c+1])
            const msg_sources = [4]struct { info: *const TensorInfo, row: usize }{
                .{ .info = mcq_info, .row = 2 * c_idx + 0 },
                .{ .info = mckv_info, .row = 2 * c_idx + 0 },
                .{ .info = mckv_info, .row = 2 * c_idx + 1 },
                .{ .info = mcq_info, .row = 2 * c_idx + 1 },
            };
            for (msg_sources, 0..) |ms, slot| {
                try plan.copy_jobs.append(allocator, .{
                    .source = .backbone,
                    .shard_idx = ms.info.shard_idx,
                    .file_offset = ms.info.file_offset + @as(u64, ms.row * row_bytes),
                    .dst_offset = lw.loop_message_query.offset + slot * row_bytes,
                    .byte_len = row_bytes,
                });
            }

            lw.loop_down = allocAligned(cursor, 4 * 2 * Arch.hidden_size * Arch.loop_gate_rank * @sizeOf(f32));
            lw.loop_gain_forget = allocAligned(cursor, 4 * Arch.loop_gate_rank * 2 * Arch.hidden_size * @sizeOf(f32));

            const ctrl_names = [4][]const u8{ "attn", "k", "v", "mlp" };
            for (ctrl_names, 0..) |cname, slot| {
                const dw_name = try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ l, cname });
                const gw_name = try std.fmt.bufPrint(&name_buf2, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ l, cname });
                const fw_name = try std.fmt.bufPrint(&name_buf3, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ l, cname });

                const dw_info = try backbone_st.require(dw_name, .BF16, &.{ Arch.loop_gate_rank, 2 * Arch.hidden_size });
                const gw_info = try backbone_st.require(gw_name, .BF16, &.{ Arch.hidden_size, Arch.loop_gate_rank });
                const fw_info = try backbone_st.require(fw_name, .BF16, &.{ Arch.hidden_size, Arch.loop_gate_rank });

                hasher.updateBytes(dw_name);
                hasher.updateU64(dw_info.file_offset);
                hasher.updateU64(gw_info.file_offset);
                hasher.updateU64(fw_info.file_offset);

                try plan.hf_controller_jobs.append(allocator, .{
                    .slot = @intCast(slot),
                    .down_shard_idx = dw_info.shard_idx,
                    .down_file_offset = dw_info.file_offset,
                    .gain_shard_idx = gw_info.shard_idx,
                    .gain_file_offset = gw_info.file_offset,
                    .forget_shard_idx = fw_info.shard_idx,
                    .forget_file_offset = fw_info.file_offset,
                    .loop_down_dst = lw.loop_down,
                    .loop_gain_forget_dst = lw.loop_gain_forget,
                });
            }
        } else {
            const ctrl_probe = try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.controllers.attn.down_weight", .{l});
            if (backbone_st.get(ctrl_probe) != null) return error.UnexpectedTensorPresent;
        }

        if (is_sliding) {
            lw.in_proj = allocSyntheticAffineQ8(cursor, Arch.sliding_in_proj_out, Arch.hidden_size);
            const in_parts = [_]struct { suffix: []const u8, off: usize, rows: usize }{
                .{ .suffix = "wq_du.weight", .off = 0, .rows = Arch.dq },
                .{ .suffix = "wk_dv.weight", .off = 3072, .rows = Arch.dkv },
                .{ .suffix = "wv_dv.weight", .off = 4096, .rows = Arch.dkv },
                .{ .suffix = "wr_du.weight", .off = 5120, .rows = Arch.dr },
                .{ .suffix = "gate_attn.weight", .off = 5504, .rows = Arch.dq },
                .{ .suffix = "attn_sink_proj.weight", .off = 8576, .rows = Arch.n_heads },
            };
            for (in_parts) |part| {
                try scheduleHfBf16SubQuant(
                    allocator,
                    plan,
                    hasher,
                    backbone_st,
                    try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.{s}", .{ l, part.suffix }),
                    part.off,
                    part.rows,
                    Arch.hidden_size,
                    lw.in_proj,
                );
            }
            lw.k_conv = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                cursor,
                hasher,
                backbone_st,
                .backbone,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.weight", .{l}),
                .BF16,
                &.{ Arch.dkv, 1, Arch.conv_k },
            );
            lw.v_conv = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                cursor,
                hasher,
                backbone_st,
                .backbone,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.weight", .{l}),
                .BF16,
                &.{ Arch.dkv, 1, Arch.conv_k },
            );
        } else {
            lw.q_proj = allocSyntheticAffineQ8(cursor, Arch.full_q_proj_out, Arch.hidden_size);
            const q_parts = [_]struct { suffix: []const u8, off: usize, rows: usize }{
                .{ .suffix = "wq_du.weight", .off = 0, .rows = Arch.dq },
                .{ .suffix = "wr_du.weight", .off = 3072, .rows = Arch.dr },
                .{ .suffix = "gate_attn.weight", .off = 3456, .rows = Arch.dq },
                .{ .suffix = "attn_sink_proj.weight", .off = 6528, .rows = Arch.n_heads },
            };
            for (q_parts) |part| {
                try scheduleHfBf16SubQuant(
                    allocator,
                    plan,
                    hasher,
                    backbone_st,
                    try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.{s}", .{ l, part.suffix }),
                    part.off,
                    part.rows,
                    Arch.hidden_size,
                    lw.q_proj,
                );
            }

            lw.k_proj = allocSyntheticAffineQ8(cursor, Arch.full_kv_proj_out, Arch.hidden_size);
            try scheduleHfBf16SubQuant(
                allocator,
                plan,
                hasher,
                backbone_st,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wk_dv.weight", .{l}),
                0,
                Arch.dkv,
                Arch.hidden_size,
                lw.k_proj,
            );
            try scheduleHfBf16SubQuant(
                allocator,
                plan,
                hasher,
                backbone_st,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{l}),
                Arch.dkv,
                Arch.n_kv_heads * Arch.conv_k,
                Arch.hidden_size,
                lw.k_proj,
            );

            lw.v_proj = allocSyntheticAffineQ8(cursor, Arch.full_kv_proj_out, Arch.hidden_size);
            try scheduleHfBf16SubQuant(
                allocator,
                plan,
                hasher,
                backbone_st,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wv_dv.weight", .{l}),
                0,
                Arch.dkv,
                Arch.hidden_size,
                lw.v_proj,
            );
            try scheduleHfBf16SubQuant(
                allocator,
                plan,
                hasher,
                backbone_st,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{l}),
                Arch.dkv,
                Arch.n_kv_heads * Arch.conv_k,
                Arch.hidden_size,
                lw.v_proj,
            );

            lw.k_static = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                cursor,
                hasher,
                backbone_st,
                .backbone,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.k_sconv.static_w", .{l}),
                .BF16,
                &.{ Arch.conv_k, Arch.dkv },
            );
            lw.v_static = try allocFromSafetensor(
                allocator,
                &plan.copy_jobs,
                cursor,
                hasher,
                backbone_st,
                .backbone,
                try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.v_sconv.static_w", .{l}),
                .BF16,
                &.{ Arch.conv_k, Arch.dkv },
            );
        }

        lw.o_proj = allocSyntheticAffineQ8(cursor, Arch.hidden_size, Arch.dq);
        try scheduleHfBf16SubQuant(
            allocator,
            plan,
            hasher,
            backbone_st,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.wo_ud.weight", .{l}),
            0,
            Arch.hidden_size,
            Arch.dq,
            lw.o_proj,
        );

        lw.q_scale = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{l}),
            .BF16,
            &.{ Arch.n_heads, Arch.head_dim },
        );
        lw.r_scale = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{l}),
            .BF16,
            &.{ Arch.n_heads, Arch.d_rel },
        );
        lw.rel_proj = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{l}),
            .BF16,
            &.{ Arch.d_rel, Arch.rel_extent },
        );
        lw.attn_conv = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.attn_sconv.weight", .{l}),
            .BF16,
            &.{ Arch.hidden_size, 1, Arch.conv_k },
        );
        lw.mlp_conv = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp_sconv.weight", .{l}),
            .BF16,
            &.{ Arch.hidden_size, 1, Arch.conv_k },
        );
        lw.router_weight = try allocHfBf16ToF32(
            allocator,
            plan,
            cursor,
            hasher,
            backbone_st,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.gate.weight", .{l}),
            &.{ Arch.n_experts, Arch.hidden_size },
        );
        lw.router_bias = try allocFromSafetensor(
            allocator,
            &plan.copy_jobs,
            cursor,
            hasher,
            backbone_st,
            .backbone,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.gate.bias", .{l}),
            .F32,
            &.{Arch.n_experts},
        );

        lw.w13 = try allocHfExpertProj(
            allocator,
            plan,
            cursor,
            hasher,
            backbone_st,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.w13", .{l}),
            Arch.moe_w13_out,
            Arch.hidden_size,
        );
        lw.w2 = try allocHfExpertProj(
            allocator,
            plan,
            cursor,
            hasher,
            backbone_st,
            try std.fmt.bufPrint(&name_buf, "model.llm.layers.{d}.mlp.experts.w2", .{l}),
            Arch.hidden_size,
            Arch.intermediate_size,
        );

        plan.layers[l] = lw;
    }
}

const BackboneBf16QuantCtx = struct {
    buf: []u8,
    backbone_st: *const SafetensorSet,
    jobs: []const BackboneBf16QuantJob,
    slices: []const QuantRowSlice,
    max_in_dim: usize,
    allocator: std.mem.Allocator,
    next_idx: std.atomic.Value(usize),
    failed: std.atomic.Value(bool),

    const batch_rows: usize = 128;

    fn worker(self: *BackboneBf16QuantCtx) void {
        const scratch_u16 = self.allocator.alloc(u16, batch_rows * self.max_in_dim) catch {
            self.failed.store(true, .release);
            return;
        };
        defer self.allocator.free(scratch_u16);

        while (true) {
            if (self.failed.load(.monotonic)) return;
            const s_idx = self.next_idx.fetchAdd(1, .monotonic);
            if (s_idx >= self.slices.len) return;

            const sl = self.slices[s_idx];
            const job = self.jobs[sl.job_idx];
            const fd = self.backbone_st.shards[job.shard_idx].fd;
            const in_dim: usize = job.in_dim;
            const groups_per_row = in_dim / 64;
            const u32_per_row = in_dim / 4;

            var done_rows: usize = 0;
            const total_rows: usize = sl.row_count;
            while (done_rows < total_rows) {
                const n_rows = @min(total_rows - done_rows, batch_rows);
                const src_row = @as(usize, sl.row_start) + done_rows;
                const file_off = job.file_offset + @as(u64, src_row * in_dim * @sizeOf(u16));
                const raw_bytes = std.mem.sliceAsBytes(scratch_u16[0 .. n_rows * in_dim]);
                st_mod.preadExact(fd, raw_bytes, file_off) catch {
                    self.failed.store(true, .release);
                    return;
                };

                for (0..n_rows) |r| {
                    const dst_row = @as(usize, job.dst_row_offset) + src_row + r;
                    const src_bf16 = scratch_u16[r * in_dim .. (r + 1) * in_dim];

                    const w_byte_off = job.target.weight.offset + dst_row * u32_per_row * @sizeOf(u32);
                    const s_byte_off = job.target.scales.offset + dst_row * groups_per_row * @sizeOf(u16);
                    const b_byte_off = job.target.biases.offset + dst_row * groups_per_row * @sizeOf(u16);

                    const w_dst = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(self.buf[w_byte_off .. w_byte_off + u32_per_row * 4])));
                    const s_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[s_byte_off .. s_byte_off + groups_per_row * 2])));
                    const b_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[b_byte_off .. b_byte_off + groups_per_row * 2])));

                    quantizeBf16RowToAffineQ8Gs64(src_bf16, w_dst, s_dst, b_dst);
                }
                done_rows += n_rows;
            }
        }
    }
};

fn runBackboneBf16QuantWorkers(
    allocator: std.mem.Allocator,
    buf: []u8,
    backbone_st: *const SafetensorSet,
    jobs: []const BackboneBf16QuantJob,
    num_threads: usize,
) !void {
    if (jobs.len == 0) return;

    var slices: std.ArrayList(QuantRowSlice) = .empty;
    defer slices.deinit(allocator);

    var max_in_dim: usize = 64;
    const rows_per_slice: u32 = 512;
    for (jobs, 0..) |job, j_idx| {
        max_in_dim = @max(max_in_dim, @as(usize, job.in_dim));
        var r: u32 = 0;
        while (r < job.row_count) {
            const cnt = @min(job.row_count - r, rows_per_slice);
            try slices.append(allocator, .{
                .job_idx = @intCast(j_idx),
                .row_start = r,
                .row_count = cnt,
            });
            r += cnt;
        }
    }

    const worker_count = @max(@as(usize, 1), @min(num_threads, slices.items.len));
    var ctx = BackboneBf16QuantCtx{
        .buf = buf,
        .backbone_st = backbone_st,
        .jobs = jobs,
        .slices = slices.items,
        .max_in_dim = max_in_dim,
        .allocator = allocator,
        .next_idx = std.atomic.Value(usize).init(0),
        .failed = std.atomic.Value(bool).init(false),
    };

    if (worker_count <= 1) {
        ctx.worker();
    } else {
        const threads = try allocator.alloc(std.Thread, worker_count - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |t| t.join();
        for (0..worker_count - 1) |i| {
            threads[i] = try std.Thread.spawn(.{}, BackboneBf16QuantCtx.worker, .{&ctx});
            spawned += 1;
        }
        ctx.worker();
        for (threads[0..spawned]) |t| t.join();
    }

    if (ctx.failed.load(.acquire)) return error.ReadFailed;
}

const Mxfp8ExpertQuantCtx = struct {
    buf: []u8,
    backbone_st: *const SafetensorSet,
    jobs: []const Mxfp8ExpertQuantJob,
    slices: []const QuantRowSlice,
    max_in_dim: usize,
    e4m3_lut: [256]f32,
    ue8m0_lut: [256]f32,
    allocator: std.mem.Allocator,
    next_idx: std.atomic.Value(usize),
    failed: std.atomic.Value(bool),

    const batch_rows: usize = 128;

    fn worker(self: *Mxfp8ExpertQuantCtx) void {
        const scratch_w = self.allocator.alloc(u8, batch_rows * self.max_in_dim) catch {
            self.failed.store(true, .release);
            return;
        };
        defer self.allocator.free(scratch_w);

        const max_scale_cols = self.max_in_dim / 32;
        const scratch_s = self.allocator.alloc(u8, batch_rows * max_scale_cols) catch {
            self.failed.store(true, .release);
            return;
        };
        defer self.allocator.free(scratch_s);

        const row_f32 = self.allocator.alloc(f32, self.max_in_dim) catch {
            self.failed.store(true, .release);
            return;
        };
        defer self.allocator.free(row_f32);

        while (true) {
            if (self.failed.load(.monotonic)) return;
            const s_idx = self.next_idx.fetchAdd(1, .monotonic);
            if (s_idx >= self.slices.len) return;

            const sl = self.slices[s_idx];
            const job = self.jobs[sl.job_idx];
            const w_fd = self.backbone_st.shards[job.w_shard_idx].fd;
            const s_fd = self.backbone_st.shards[job.s_shard_idx].fd;
            const in_dim: usize = job.in_dim;
            const scale_cols = in_dim / 32;
            const q4_groups = in_dim / 64;
            const q4_u32_per_row = in_dim / 8;

            var done_rows: usize = 0;
            const total_rows: usize = sl.row_count;
            while (done_rows < total_rows) {
                const n_rows = @min(total_rows - done_rows, batch_rows);
                const cur_row = @as(usize, sl.row_start) + done_rows;
                const w_file_off = job.w_file_offset + @as(u64, cur_row * in_dim);
                const s_file_off = job.s_file_offset + @as(u64, cur_row * scale_cols);

                st_mod.preadExact(w_fd, scratch_w[0 .. n_rows * in_dim], w_file_off) catch {
                    self.failed.store(true, .release);
                    return;
                };
                st_mod.preadExact(s_fd, scratch_s[0 .. n_rows * scale_cols], s_file_off) catch {
                    self.failed.store(true, .release);
                    return;
                };

                for (0..n_rows) |r| {
                    const dst_row = cur_row + r;
                    const w_row = scratch_w[r * in_dim .. (r + 1) * in_dim];
                    const s_row = scratch_s[r * scale_cols .. (r + 1) * scale_cols];
                    const f_dst = row_f32[0..in_dim];

                    for (0..scale_cols) |blk| {
                        const sc = self.ue8m0_lut[s_row[blk]];
                        const base = blk * 32;
                        for (0..32) |j| {
                            f_dst[base + j] = self.e4m3_lut[w_row[base + j]] * sc;
                        }
                    }

                    const w_byte_off = job.target.weight.offset + dst_row * q4_u32_per_row * @sizeOf(u32);
                    const s_byte_off = job.target.scales.offset + dst_row * q4_groups * @sizeOf(u16);
                    const b_byte_off = job.target.biases.offset + dst_row * q4_groups * @sizeOf(u16);

                    const w_dst = std.mem.bytesAsSlice(u32, @as([]align(4) u8, @alignCast(self.buf[w_byte_off .. w_byte_off + q4_u32_per_row * 4])));
                    const s_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[s_byte_off .. s_byte_off + q4_groups * 2])));
                    const b_dst = std.mem.bytesAsSlice(u16, @as([]align(2) u8, @alignCast(self.buf[b_byte_off .. b_byte_off + q4_groups * 2])));

                    quantizeF32RowToAffineQ4Gs64(f_dst, w_dst, s_dst, b_dst);
                }
                done_rows += n_rows;
            }
        }
    }
};

fn runMxfp8ExpertQuantWorkers(
    allocator: std.mem.Allocator,
    buf: []u8,
    backbone_st: *const SafetensorSet,
    jobs: []const Mxfp8ExpertQuantJob,
    num_threads: usize,
) !void {
    if (jobs.len == 0) return;

    var slices: std.ArrayList(QuantRowSlice) = .empty;
    defer slices.deinit(allocator);

    var max_in_dim: usize = 64;
    const rows_per_slice: u32 = 1024;
    for (jobs, 0..) |job, j_idx| {
        max_in_dim = @max(max_in_dim, @as(usize, job.in_dim));
        var r: u32 = 0;
        while (r < job.total_rows) {
            const cnt = @min(job.total_rows - r, rows_per_slice);
            try slices.append(allocator, .{
                .job_idx = @intCast(j_idx),
                .row_start = r,
                .row_count = cnt,
            });
            r += cnt;
        }
    }

    var e4m3_lut: [256]f32 = undefined;
    var ue8m0_lut: [256]f32 = undefined;
    for (0..256) |i| {
        e4m3_lut[i] = decodeFp8E4m3(@intCast(i));
        ue8m0_lut[i] = decodeUe8m0(@intCast(i));
    }

    const worker_count = @max(@as(usize, 1), @min(num_threads, slices.items.len));
    var ctx = Mxfp8ExpertQuantCtx{
        .buf = buf,
        .backbone_st = backbone_st,
        .jobs = jobs,
        .slices = slices.items,
        .max_in_dim = max_in_dim,
        .e4m3_lut = e4m3_lut,
        .ue8m0_lut = ue8m0_lut,
        .allocator = allocator,
        .next_idx = std.atomic.Value(usize).init(0),
        .failed = std.atomic.Value(bool).init(false),
    };

    if (worker_count <= 1) {
        ctx.worker();
    } else {
        const threads = try allocator.alloc(std.Thread, worker_count - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |t| t.join();
        for (0..worker_count - 1) |i| {
            threads[i] = try std.Thread.spawn(.{}, Mxfp8ExpertQuantCtx.worker, .{&ctx});
            spawned += 1;
        }
        ctx.worker();
        for (threads[0..spawned]) |t| t.join();
    }

    if (ctx.failed.load(.acquire)) return error.ReadFailed;
}

fn runHfCastAndControllerJobs(
    allocator: std.mem.Allocator,
    buf: []u8,
    backbone_st: *const SafetensorSet,
    cast_jobs: []const Bf16ToF32Job,
    ctrl_jobs: []const HfControllerJob,
) !void {
    for (cast_jobs) |job| {
        const src_u16 = try allocator.alloc(u16, job.elem_count);
        defer allocator.free(src_u16);
        try st_mod.preadExact(
            backbone_st.shards[job.shard_idx].fd,
            std.mem.sliceAsBytes(src_u16),
            job.file_offset,
        );
        const dst_f32 = std.mem.bytesAsSlice(
            f32,
            @as([]align(4) u8, @alignCast(buf[job.dst.offset .. job.dst.offset + job.dst.len])),
        );
        for (src_u16, 0..) |raw_u16, idx| {
            dst_f32[idx] = bf16ToF32(std.mem.littleToNative(u16, raw_u16));
        }
    }

    if (ctrl_jobs.len > 0) {
        const H = Arch.hidden_size; // 2304
        const R = Arch.loop_gate_rank; // 64
        const dw_u16 = try allocator.alloc(u16, R * 2 * H);
        defer allocator.free(dw_u16);
        const gw_u16 = try allocator.alloc(u16, H * R);
        defer allocator.free(gw_u16);
        const fw_u16 = try allocator.alloc(u16, H * R);
        defer allocator.free(fw_u16);

        for (ctrl_jobs) |job| {
            try st_mod.preadExact(backbone_st.shards[job.down_shard_idx].fd, std.mem.sliceAsBytes(dw_u16), job.down_file_offset);
            try st_mod.preadExact(backbone_st.shards[job.gain_shard_idx].fd, std.mem.sliceAsBytes(gw_u16), job.gain_file_offset);
            try st_mod.preadExact(backbone_st.shards[job.forget_shard_idx].fd, std.mem.sliceAsBytes(fw_u16), job.forget_file_offset);

            const ld_f32 = std.mem.bytesAsSlice(
                f32,
                @as([]align(4) u8, @alignCast(buf[job.loop_down_dst.offset .. job.loop_down_dst.offset + job.loop_down_dst.len])),
            );
            const lgf_f32 = std.mem.bytesAsSlice(
                f32,
                @as([]align(4) u8, @alignCast(buf[job.loop_gain_forget_dst.offset .. job.loop_gain_forget_dst.offset + job.loop_gain_forget_dst.len])),
            );

            const s: usize = job.slot;
            // `down_weight`: BF16 `[64, 2, 2304]` -> transposed F32 `loop_down[s]` `[2, 2304, 64]`
            const ld_slot_base = s * 2 * H * R;
            for (0..R) |r| {
                for (0..2) |p| {
                    for (0..H) |h| {
                        const val = bf16ToF32(std.mem.littleToNative(u16, dw_u16[r * (2 * H) + p * H + h]));
                        ld_f32[ld_slot_base + (p * H + h) * R + r] = val;
                    }
                }
            }

            // `gain_weight` & `forget_weight`: BF16 `[2304, 64]` -> transposed & concatenated F32 `loop_gain_forget[s]` `[64, 4608]`
            const lgf_slot_base = s * R * (2 * H);
            for (0..R) |r| {
                for (0..H) |h| {
                    lgf_f32[lgf_slot_base + r * (2 * H) + h] = bf16ToF32(std.mem.littleToNative(u16, gw_u16[h * R + r]));
                    lgf_f32[lgf_slot_base + r * (2 * H) + H + h] = bf16ToF32(std.mem.littleToNative(u16, fw_u16[h * R + r]));
                }
            }
        }
    }
}

// ============================================================================
// Unit Tests (Real Checkpoint Header + Multi-Threaded DSpark Quant/Fold Tests)
// ============================================================================

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

fn verifyBufRefAligned(ref: BufRef, limit: usize) !void {
    try std.testing.expect(ref.len > 0);
    try std.testing.expectEqual(@as(usize, 0), ref.offset % tensor_align);
    try std.testing.expect(ref.offset + ref.len <= limit);
}

test "MXFP8 E4M3 + UE8M0 decoding & Q4 conversion precision" {
    try std.testing.expectEqual(@as(f32, 0.0), decodeFp8E4m3(0x00));
    try std.testing.expectEqual(@as(f32, 0.0), decodeFp8E4m3(0x7F)); // NaN -> 0.0
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), decodeFp8E4m3(0x38), 1e-6); // exp=7, mant=0 -> 1.0
    try std.testing.expectApproxEqAbs(@as(f32, -1.5), decodeFp8E4m3(0xBC), 1e-6); // sign=-1, exp=7, mant=4 -> -1.5
    try std.testing.expectApproxEqAbs(@as(f32, 448.0), decodeFp8E4m3(0x7E), 1e-4); // max normal E4M3FN = 448.0

    try std.testing.expectEqual(@as(f32, 0.0), decodeUe8m0(0xFF));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), decodeUe8m0(127), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), decodeUe8m0(125), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), decodeUe8m0(129), 1e-6);
}

test "WeightPlan validates all 24 Inkling-2 layers + DSpark shapes and 256B alignment" {
    const allocator = std.testing.allocator;
    const env_z = getenv("KILN_INKLING_MODEL_DIR") orelse getenv("INKMAX_MODEL_DIR") orelse return;
    const test_model_dir = std.mem.span(env_z);
    const idx_z = try st_mod.joinPathZ(allocator, test_model_dir, "model.safetensors.index.json");
    defer allocator.free(idx_z);
    if (!st_mod.fileExists(idx_z)) return;

    var backbone_st = try SafetensorSet.openModelDir(allocator, test_model_dir, true);
    defer backbone_st.deinit();

    const is_hf_format = (backbone_st.get("model.embed.weight") == null and
        backbone_st.get("model.llm.embed.weight") != null);
    if (is_hf_format) {
        // Upstream HF checkpoint: 1244 total - 422 vision = 822 text tensors
        try std.testing.expectEqual(@as(usize, 822), backbone_st.count());
        try std.testing.expectEqual(@as(usize, 422), backbone_st.skipped_vision_count);
    } else {
        // oQ4e checkpoint: 1098 total - 422 vision = 676 text tensors, saving 636,512,256 bytes!
        try std.testing.expectEqual(@as(usize, 676), backbone_st.count());
        try std.testing.expectEqual(@as(usize, 422), backbone_st.skipped_vision_count);
        try std.testing.expectEqual(@as(u64, 636_512_256), backbone_st.skipped_vision_bytes);
    }

    var mtp_buf: [4096]u8 = undefined;
    const mtp_path = try std.fmt.bufPrint(&mtp_buf, "{s}/mtp.safetensors", .{test_model_dir});
    var mtp_st_opt: ?SafetensorSet = if (st_mod.fileExists(mtp_path))
        try SafetensorSet.openFile(allocator, mtp_path, true)
    else
        null;
    defer if (mtp_st_opt) |*ms| ms.deinit();
    if (mtp_st_opt) |*ms| {
        try std.testing.expectEqual(@as(usize, 54), ms.count());
    }

    var plan = try WeightPlan.build(allocator, &backbone_st, if (mtp_st_opt) |*ms| ms else null);
    defer plan.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 0), plan.total_bytes % page_align);
    try std.testing.expect(plan.backbone_bytes > 15_000_000_000);
    if (mtp_st_opt != null) {
        try std.testing.expect(plan.dspark_bytes > 450_000_000 and plan.dspark_bytes < 800_000_000);
    } else {
        try std.testing.expectEqual(@as(usize, 0), plan.dspark_bytes);
    }

    try verifyBufRefAligned(plan.embed_w, plan.total_bytes);
    try verifyBufRefAligned(plan.embed_scales, plan.total_bytes);
    try verifyBufRefAligned(plan.embed_biases, plan.total_bytes);
    try verifyBufRefAligned(plan.embed_norm, plan.total_bytes);
    try verifyBufRefAligned(plan.final_input_query, plan.total_bytes);
    try verifyBufRefAligned(plan.final_norm, plan.total_bytes);
    try std.testing.expectEqual(QuantMode.affine_q8_gs64, plan.lm_head.mode);
    try verifyBufRefAligned(plan.lm_head.weight, plan.total_bytes);

    for (0..Arch.num_layers) |l| {
        const lw = plan.layers[l];
        const exp_sliding = ((l + 1) % 6) != 0;
        const exp_loop = (l >= 6 and l < 18);
        try std.testing.expectEqual(exp_sliding, lw.is_sliding);
        try std.testing.expectEqual(exp_loop, lw.has_loop);

        if (l == 0) {
            try std.testing.expectEqual(@as(usize, 0), lw.attn_input_query.len);
        } else if (exp_sliding) {
            try std.testing.expectEqual(@as(usize, 1 * 2304 * 4), lw.attn_input_query.len);
            try verifyBufRefAligned(lw.attn_input_query, plan.total_bytes);
        } else {
            try std.testing.expectEqual(@as(usize, 3 * 2304 * 4), lw.attn_input_query.len);
            try verifyBufRefAligned(lw.attn_input_query, plan.total_bytes);
        }

        try verifyBufRefAligned(lw.mlp_input_query, plan.total_bytes);
        try verifyBufRefAligned(lw.mlp_norm, plan.total_bytes);

        if (exp_loop) {
            try std.testing.expectEqual(@as(usize, 4 * 2304 * 4), lw.loop_message_query.len);
            try std.testing.expectEqual(@as(usize, 4 * 2 * 2304 * 64 * 4), lw.loop_down.len);
            try std.testing.expectEqual(@as(usize, 4 * 64 * 4608 * 4), lw.loop_gain_forget.len);
            try verifyBufRefAligned(lw.loop_message_query, plan.total_bytes);
            try verifyBufRefAligned(lw.loop_down, plan.total_bytes);
            try verifyBufRefAligned(lw.loop_gain_forget, plan.total_bytes);
        } else {
            try std.testing.expectEqual(@as(usize, 0), lw.loop_message_query.len);
        }

        if (exp_sliding) {
            try std.testing.expectEqual(QuantMode.affine_q8_gs64, lw.in_proj.mode);
            try std.testing.expectEqual(@as(u32, 8600), lw.in_proj.out_dim);
            try std.testing.expectEqual(@as(u32, 2304), lw.in_proj.in_dim);
            try verifyBufRefAligned(lw.in_proj.weight, plan.total_bytes);
            try verifyBufRefAligned(lw.k_conv, plan.total_bytes);
            try verifyBufRefAligned(lw.v_conv, plan.total_bytes);
            try verifyBufRefAligned(lw.attn_norm, plan.total_bytes);
        } else {
            try std.testing.expectEqual(QuantMode.affine_q8_gs64, lw.q_proj.mode);
            try std.testing.expectEqual(@as(u32, 6552), lw.q_proj.out_dim);
            try std.testing.expectEqual(@as(u32, 1056), lw.k_proj.out_dim);
            try std.testing.expectEqual(@as(u32, 1056), lw.v_proj.out_dim);
            try verifyBufRefAligned(lw.q_proj.weight, plan.total_bytes);
            try verifyBufRefAligned(lw.k_static, plan.total_bytes);
            try verifyBufRefAligned(lw.v_static, plan.total_bytes);
            try verifyBufRefAligned(lw.q_input_norm, plan.total_bytes);
            try verifyBufRefAligned(lw.k_input_norm, plan.total_bytes);
            try verifyBufRefAligned(lw.v_input_norm, plan.total_bytes);
        }

        const exp_moe_mode: QuantMode = if (l < 20) .nvfp4_gs16 else .affine_q4_gs64;
        try std.testing.expectEqual(exp_moe_mode, lw.w13.mode);
        try std.testing.expectEqual(exp_moe_mode, lw.w2.mode);
        try std.testing.expectEqual(@as(usize, 128 * 4), lw.w13.global_scale.len);
        try std.testing.expectEqual(@as(usize, 128 * 4), lw.w2.global_scale.len);
        try verifyBufRefAligned(lw.w13.global_scale, plan.total_bytes);
        try verifyBufRefAligned(lw.w2.global_scale, plan.total_bytes);
    }

    if (plan.dspark) |dw| {
        for (0..Arch.dspark_layers) |dl_idx| {
            const dl = dw.layers[dl_idx];
            const sum_a = dl.alpha[0] + dl.alpha[1] + dl.alpha[2] + dl.alpha[3];
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), sum_a, 1e-5);
            try std.testing.expectEqual(QuantMode.affine_q8_gs64, dl.q_proj.mode);
            try std.testing.expectEqual(QuantMode.affine_q8_gs64, dl.gate_proj.mode);
            try std.testing.expectEqual(QuantMode.affine_q8_gs64, dl.down_proj.mode);
            try verifyBufRefAligned(dl.q_proj.weight, plan.total_bytes);
            try verifyBufRefAligned(dl.down_proj.weight, plan.total_bytes);
        }
        const markov_sum = dw.markov_alpha[0] + dw.markov_alpha[1] + dw.markov_alpha[2] + dw.markov_alpha[3];
        try std.testing.expectApproxEqAbs(@as(f32, 1.0), markov_sum, 1e-5);

        try std.testing.expectEqual(@as(u32, 201024), dw.draft_lm_head.out_dim);
        try std.testing.expectEqual(@as(u32, 2304), dw.draft_lm_head.in_dim);
        try std.testing.expectEqual(@as(usize, 201024 * 288 * 4), dw.draft_lm_head.weight.len);
        try std.testing.expectEqual(@as(u32, 201024), dw.fold_weight.out_dim);
        try std.testing.expectEqual(@as(u32, 256), dw.fold_weight.in_dim);
        try std.testing.expectEqual(@as(usize, 201024 * 32 * 4), dw.fold_weight.weight.len);
        try std.testing.expectEqual(@as(usize, 201024 * 4), dw.fold_bias.len);
    }

    // Cache header roundtrip validation check
    var hdr_page: [page_align]u8 = undefined;
    writeCacheHeader(&hdr_page, &plan);
    try std.testing.expect(validateCacheHeaderBytes(&hdr_page, &plan));
}

test "Multi-threaded DSpark Q8 quantizer & Full-Vocab Q4 Markov Fold on real tensors" {
    const allocator = std.testing.allocator;
    const env_z = getenv("KILN_INKLING_MODEL_DIR") orelse getenv("INKMAX_MODEL_DIR") orelse return;
    const test_model_dir = std.mem.span(env_z);
    const mtp_z = try st_mod.joinPathZ(allocator, test_model_dir, "mtp.safetensors");
    defer allocator.free(mtp_z);
    if (!st_mod.fileExists(mtp_z)) return;

    var backbone_st = try SafetensorSet.openModelDir(allocator, test_model_dir, true);
    defer backbone_st.deinit();
    var mtp_st = try SafetensorSet.openFile(allocator, mtp_z[0..mtp_z.len], true);
    defer mtp_st.deinit();

    // 1. Test multi-threaded CPU Q8 quantization of all 3 DSpark layers (`510 MB -> 265 MB`!)
    var quant_jobs: std.ArrayList(DSparkQuantJob) = .empty;
    defer quant_jobs.deinit(allocator);
    var q_cursor: usize = 0;
    var dummy_hash = Fnv1a64.init();
    var name_buf: [128]u8 = undefined;

    for (0..3) |l| {
        for ([_]struct { s: []const u8, o: usize, i: usize }{
            .{ .s = "self_attn.q_proj.weight", .o = 3072, .i = 2304 },
            .{ .s = "self_attn.k_proj.weight", .o = 1024, .i = 2304 },
            .{ .s = "self_attn.v_proj.weight", .o = 1024, .i = 2304 },
            .{ .s = "self_attn.o_proj.weight", .o = 2304, .i = 3072 },
            .{ .s = "self_attn.k_proj_ctx.weight", .o = 1024, .i = 2304 },
            .{ .s = "self_attn.v_proj_ctx.weight", .o = 1024, .i = 2304 },
            .{ .s = "mlp.gate_proj.weight", .o = 9216, .i = 2304 },
            .{ .s = "mlp.up_proj.weight", .o = 9216, .i = 2304 },
            .{ .s = "mlp.down_proj.weight", .o = 2304, .i = 9216 },
        }) |spec| {
            const nm = try std.fmt.bufPrint(&name_buf, "layers.{d}.{s}", .{ l, spec.s });
            _ = try allocDSparkQuantLinear(allocator, &quant_jobs, &q_cursor, &dummy_hash, &mtp_st, nm, spec.o, spec.i);
        }
    }

    const q_buf = try allocator.alignedAlloc(u8, .@"16", q_cursor);
    defer allocator.free(q_buf);

    const t0 = monotonicNs();
    try runDSparkQuantWorkers(allocator, q_buf, mtp_st.shards[0].fd, quant_jobs.items, 8);
    const quant_ms = @as(f64, @floatFromInt(monotonicNs() - t0)) / 1e6;

    // Verify quantized `layers.0.self_attn.q_proj.weight` row 0 matches raw BF16 to < 0.002
    const q0_info = try mtp_st.require("layers.0.self_attn.q_proj.weight", .BF16, &.{ 3072, 2304 });
    var raw_row0: [2304]u16 = undefined;
    try mtp_st.readTensorSlice(q0_info, 0, std.mem.sliceAsBytes(&raw_row0));

    const q0_ref = quant_jobs.items[0].target;
    var deq_row0: [2304]f32 = undefined;
    dequantizeAffineRowToBf16F32(
        .affine_q8_gs64,
        q_buf[q0_ref.weight.offset .. q0_ref.weight.offset + 2304],
        std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(q_buf[q0_ref.scales.offset .. q0_ref.scales.offset + 72]))),
        std.mem.bytesAsSlice(u16, @as([]align(2) const u8, @alignCast(q_buf[q0_ref.biases.offset .. q0_ref.biases.offset + 72]))),
        &deq_row0,
    );
    var max_q_err: f32 = 0.0;
    for (0..2304) |k| {
        max_q_err = @max(max_q_err, @abs(deq_row0[k] - bf16ToF32(raw_row0[k])));
    }
    try std.testing.expect(max_q_err < 0.002);

    // 2. Test Q4 group roundtrip accuracy
    var src_vals: [256]f32 = undefined;
    for (&src_vals, 0..) |*v, idx| v.* = @sin(@as(f32, @floatFromInt(idx)) * 0.1) * 0.5;
    var w_u32: [32]u32 = undefined;
    var s_u16: [4]u16 = undefined;
    var b_u16: [4]u16 = undefined;
    quantizeF32RowToAffineQ4Gs64(&src_vals, &w_u32, &s_u16, &b_u16);
    var deq_q4: [256]f32 = undefined;
    dequantizeAffineRowToBf16F32(.affine_q4_gs64, std.mem.sliceAsBytes(&w_u32), &s_u16, &b_u16, &deq_q4);
    for (0..256) |j| {
        try std.testing.expectApproxEqAbs(src_vals[j], deq_q4[j], 0.08);
    }
    _ = quant_ms;
}
