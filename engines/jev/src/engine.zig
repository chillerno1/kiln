//! Metal 4.0 NAX Single-Command-Buffer Decision Engine for Jevos (`jevos-v4`).
//! Executes 17-layer Llama GQA + SwiGLU decision evaluation in FP32 residual / BF16 NAX
//! precision with `PromptTree` tree-mask batching, final-layer leaf gathering, 2-row
//! binary logit scoring (`"0"` vs `"1"`), and LRU `<evidence>` state KV snapshots.
const std = @import("std");
const c = std.c;
const Allocator = std.mem.Allocator;

const metal = @import("../../../core/metal/metal.zig");
const gemm = @import("../../../core/metal/gemm.zig");
const gguf = @import("../../../core/weights/gguf.zig");
const jev_abi = @import("jev_abi");
const tokenizer_mod = @import("tokenizer.zig");
const decision = @import("decision.zig");

pub const EngineConfig = struct {
    max_ctx: u32 = 8192,
    call_budget: u32 = 2048,
    piece_budget: u32 = 2048,
    state_cache_entries: usize = 16,
    state_cache_tokens: usize = 8192,
    model_name_override: ?[]const u8 = null,
};

pub const ResolvedModel = struct {
    gguf_path: []u8,
    served_name: []u8,

    pub fn deinit(self: *ResolvedModel, allocator: Allocator) void {
        allocator.free(self.gguf_path);
        allocator.free(self.served_name);
        self.* = undefined;
    }
};

/// Resolves either a `.gguf` file path or a model folder containing `*.gguf` + optional `model.json`.
pub fn resolveModelPaths(allocator: Allocator, model_arg: []const u8, name_override: ?[]const u8) !ResolvedModel {
    const path_z = try allocator.dupeSentinel(u8, model_arg, 0);
    defer allocator.free(path_z);

    var st: c.Stat = undefined;
    if (c.stat(path_z, &st) != 0) return error.ModelPathNotFound;

    var gguf_path: []u8 = undefined;
    var dir_path: []const u8 = undefined;

    if ((st.mode & c.S.IFMT) == c.S.IFREG) {
        gguf_path = try allocator.dupe(u8, model_arg);
        dir_path = std.fs.path.dirname(model_arg) orelse ".";
    } else if ((st.mode & c.S.IFMT) == c.S.IFDIR) {
        dir_path = model_arg;
        const dirp = c.opendir(path_z) orelse return error.ModelDirOpenFailed;
        defer _ = c.closedir(dirp);

        var best_name: ?[]u8 = null;
        var best_is_q8 = false;
        errdefer if (best_name) |bn| allocator.free(bn);

        while (c.readdir(dirp)) |ent| {
            const raw_name: [*:0]const u8 = @ptrCast(&ent.name);
            const name = std.mem.span(raw_name);
            if (!std.mem.endsWith(u8, name, ".gguf")) continue;
            if (std.mem.eql(u8, name, "tokenizer.gguf")) continue;
            const is_q8 = decision.containsAsciiIgnoreCase(name, "q8_0") or decision.containsAsciiIgnoreCase(name, "q8");
            const take = if (best_name == null)
                true
            else if (is_q8 and !best_is_q8)
                true
            else if (is_q8 == best_is_q8)
                std.mem.lessThan(u8, name, best_name.?)
            else
                false;
            if (take) {
                if (best_name) |old| allocator.free(old);
                best_name = try allocator.dupe(u8, name);
                best_is_q8 = is_q8;
            }
        }
        const chosen = best_name orelse return error.NoGgufModelInDirectory;
        defer allocator.free(chosen);
        gguf_path = try std.fs.path.join(allocator, &.{ model_arg, chosen });
    } else {
        return error.InvalidModelPath;
    }
    errdefer allocator.free(gguf_path);

    if (name_override) |ov| {
        if (ov.len > 0) {
            return .{
                .gguf_path = gguf_path,
                .served_name = try allocator.dupe(u8, ov),
            };
        }
    }

    // Check sibling `model.json` for `{"name": "..."}`.
    if (readModelJsonName(allocator, dir_path)) |json_name| {
        return .{
            .gguf_path = gguf_path,
            .served_name = json_name,
        };
    }

    // Fallback: derive from GGUF filename stem (stripping quantization suffix like `-q8_0` / `-q4_k_m`).
    const base = std.fs.path.basename(gguf_path);
    var stem = base[0 .. base.len - ".gguf".len];
    for ([_][]const u8{ "-q8_0", "-Q8_0", "-q4_k_m", "-Q4_K_M", "-bf16", "-f16" }) |suf| {
        if (std.mem.endsWith(u8, stem, suf) and stem.len > suf.len) {
            stem = stem[0 .. stem.len - suf.len];
            break;
        }
    }
    return .{
        .gguf_path = gguf_path,
        .served_name = try allocator.dupe(u8, stem),
    };
}

fn readModelJsonName(allocator: Allocator, dir_path: []const u8) ?[]u8 {
    const mj_path = std.fs.path.join(allocator, &.{ dir_path, "model.json" }) catch return null;
    defer allocator.free(mj_path);
    const mj_z = allocator.dupeSentinel(u8, mj_path, 0) catch return null;
    defer allocator.free(mj_z);

    const fd = c.open(mj_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
    if (fd < 0) return null;
    defer _ = c.close(fd);

    var buf: [4096]u8 = undefined;
    const n = c.read(fd, &buf, buf.len);
    if (n <= 0) return null;

    const Meta = struct { name: ?[]const u8 = null };
    var parsed = std.json.parseFromSlice(Meta, allocator, buf[0..@intCast(n)], .{
        .ignore_unknown_fields = true,
    }) catch return null;
    defer parsed.deinit();

    const nm = parsed.value.name orelse return null;
    if (nm.len == 0) return null;
    return allocator.dupe(u8, nm) catch null;
}

const LayerSlices = struct {
    attn_norm: metal.BufferSlice,
    ffn_norm: metal.BufferSlice,
    w_qkv: metal.BufferSlice,
    w_q: metal.BufferSlice,
    w_kv: metal.BufferSlice,
    w_o: metal.BufferSlice,
    w_gate_up: metal.BufferSlice,
    w_down: metal.BufferSlice,
    k_cache: metal.BufferSlice,
    v_cache: metal.BufferSlice,
};

pub const SnapshotCells = struct {
    count: usize,
    k: []f32, // [n_layers * count * kv_dim]
    v: []f32, // [n_layers * count * kv_dim]

    pub fn free(allocator: Allocator, self: *SnapshotCells) void {
        allocator.free(self.k);
        allocator.free(self.v);
        self.* = undefined;
    }
};

pub const Snapshots = decision.SnapshotIndex(SnapshotCells, SnapshotCells.free);

pub const ScoreResult = struct {
    ps: []f64,
    queue_ms: f64,
    gpu_ms: f64,
};

pub const Engine = struct {
    allocator: Allocator,
    ctx: metal.MetalCtx,
    tok: tokenizer_mod.Tokenizer,
    served_name: []u8,
    gguf_path: []u8,

    // Architecture hyperparameters
    n_layers: u32,
    d_model: u32,
    ffn_dim: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    q_dim: u32,
    kv_dim: u32,
    rms_eps: f32,
    rope_theta: f32,
    max_ctx: u32,
    call_budget: u32,
    piece_budget: u32,
    load_gpu_ms: f64,

    // Metal PSOs
    k_gemm_nax: gemm.Kernel,
    k_gemm_dec: gemm.Kernel,
    k_q8_to_bf16: metal.KernelId,
    k_embed: metal.KernelId,
    k_rmsnorm: metal.KernelId,
    k_gather: metal.KernelId,
    k_rope_kv: metal.KernelId,
    k_sdpa: metal.KernelId,
    k_swiglu: metal.KernelId,
    k_answer_head: metal.KernelId,

    // Persistent GPU weight & scratch buffers (heap-pinned via *MetalBuffers so BufferSlice pointers stay valid)
    bufs: *MetalBuffers,
    layers: []LayerSlices,
    inv_freq_slice: metal.BufferSlice,
    output_norm_slice: metal.BufferSlice,
    answer_head_slice: metal.BufferSlice,

    snaps: Snapshots,
    mu: c.pthread_mutex_t = c.PTHREAD_MUTEX_INITIALIZER,

    const MetalBuffers = struct {
        embd_q8: metal.MetalBuf,
        norms_head: metal.MetalBuf,
        layers_bf16: metal.MetalBuf,
        kv_k: metal.MetalBuf,
        kv_v: metal.MetalBuf,
        tok_ids: metal.MetalBuf,
        pos_ids: metal.MetalBuf,
        logit_idx: metal.MetalBuf,
        mask: metal.MetalBuf,
        x: metal.MetalBuf,
        x_leaf: metal.MetalBuf,
        norm: metal.MetalBuf,
        qkv: metal.MetalBuf,
        q_rot: metal.MetalBuf,
        gu: metal.MetalBuf,
        logits: metal.MetalBuf,

        fn deinit(self: *MetalBuffers) void {
            self.logits.deinit();
            self.gu.deinit();
            self.q_rot.deinit();
            self.qkv.deinit();
            self.norm.deinit();
            self.x_leaf.deinit();
            self.x.deinit();
            self.mask.deinit();
            self.logit_idx.deinit();
            self.pos_ids.deinit();
            self.tok_ids.deinit();
            self.kv_v.deinit();
            self.kv_k.deinit();
            self.layers_bf16.deinit();
            self.norms_head.deinit();
            self.embd_q8.deinit();
            self.* = undefined;
        }
    };

    pub fn init(
        allocator: Allocator,
        metallib_path: [:0]const u8,
        model_arg: []const u8,
        cfg: EngineConfig,
    ) !Engine {
        var resolved = try resolveModelPaths(allocator, model_arg, cfg.model_name_override);
        errdefer resolved.deinit(allocator);

        const ctx = try metal.MetalCtx.init(metallib_path);
        errdefer ctx.deinit();

        const k_gemm_nax = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_nax);
        const k_gemm_dec = try gemm.Kernel.load(ctx, .kiln_gemm_bf16_f32_decode);
        const k_q8_to_bf16 = try ctx.getKernel("jev_q8_to_bf16");
        const k_embed = try ctx.getKernel("jev_embed_q8_f32");
        const k_rmsnorm = try ctx.getKernel("jev_rmsnorm_bf16");
        const k_gather = try ctx.getKernel("jev_gather_f32");
        const k_rope_kv = try ctx.getKernel("jev_rope_kv_f32");
        const k_sdpa = try ctx.getKernel("jev_sdpa_tree_bf16");
        const k_swiglu = try ctx.getKernel("jev_swiglu_bf16");
        const k_answer_head = try ctx.getKernel("jev_answer_head_f32");

        var file = try gguf.GgufFile.open(allocator, resolved.gguf_path);
        defer file.deinit();

        const arch = file.getValue("general.architecture", .string) orelse return error.MissingGgufArchitecture;
        if (!std.mem.eql(u8, arch, "llama")) return error.UnsupportedJevArchitecture;

        var tok = try tokenizer_mod.Tokenizer.initFromGguf(allocator, &file);
        errdefer tok.deinit();

        const n_layers = file.getU32("llama.block_count") orelse return error.MissingGgufMetadata;
        const d_model = file.getU32("llama.embedding_length") orelse return error.MissingGgufMetadata;
        const ffn_dim = file.getU32("llama.feed_forward_length") orelse return error.MissingGgufMetadata;
        const q_heads = file.getU32("llama.attention.head_count") orelse return error.MissingGgufMetadata;
        const kv_heads = file.getU32("llama.attention.head_count_kv") orelse return error.MissingGgufMetadata;
        const head_dim = file.getU32("llama.attention.key_length") orelse (d_model / q_heads);
        const rms_eps = file.getF32("llama.attention.layer_norm_rms_epsilon") orelse 1e-6;
        const rope_theta = file.getF32("llama.rope.freq_base") orelse 5_000_000.0;

        if (head_dim != 128 or (d_model % 32) != 0 or (ffn_dim % 32) != 0 or (q_heads % kv_heads) != 0) {
            return error.UnsupportedJevDimensions;
        }
        const q_dim = q_heads * head_dim;
        const kv_dim = kv_heads * head_dim;
        const max_ctx = @max(cfg.max_ctx, 64);
        const call_budget = @min(@max(cfg.call_budget, 64), max_ctx);
        const piece_budget = @min(@max(cfg.piece_budget, 64), call_budget);

        const bufs = try allocator.create(MetalBuffers);
        errdefer allocator.destroy(bufs);

        // 1. Upload Q8_0 token embeddings (`token_embd.weight`: [vocab_size, d_model]).
        const embd_t = file.get("token_embd.weight") orelse return error.MissingTokenEmbd;
        if (embd_t.dtype != .q8_0 or embd_t.ndim != 2 or embd_t.shape[1] != d_model) {
            return error.InvalidTokenEmbdTensor;
        }
        bufs.embd_q8 = try ctx.allocShared(embd_t.byte_len);
        errdefer bufs.embd_q8.deinit();
        @memcpy(bufs.embd_q8.bytes()[0..embd_t.byte_len], file.getBytes("token_embd.weight").?);

        // 2. Pack FP32 `inv_freq`, all RMSNorm vectors, and the 2-row FP32 `answer_head` (`"0"`, `"1"`).
        const half_head = head_dim / 2;
        var nh_len: usize = 0;
        const inv_freq_off = nh_len;
        nh_len = try gguf.alignForward(nh_len + half_head * 4, 64);

        const norms_stride = try gguf.alignForward(@as(usize, d_model) * 4, 64);
        const attn_norms_base = nh_len;
        nh_len += @as(usize, n_layers) * norms_stride;
        const ffn_norms_base = nh_len;
        nh_len += @as(usize, n_layers) * norms_stride;
        const output_norm_off = nh_len;
        nh_len += norms_stride;
        const answer_head_off = nh_len;
        nh_len = try gguf.alignForward(nh_len + @as(usize, d_model) * 2 * 4, 64);

        bufs.norms_head = try ctx.allocShared(nh_len);
        errdefer bufs.norms_head.deinit();
        @memset(bufs.norms_head.bytes(), 0);

        {
            const inv_slice: []f32 = @alignCast(std.mem.bytesAsSlice(f32, bufs.norms_head.bytes()[inv_freq_off..][0 .. half_head * 4]));
            for (0..half_head) |i| {
                const exp_f = @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(head_dim));
                inv_slice[i] = @floatCast(1.0 / std.math.pow(f64, @as(f64, rope_theta), exp_f));
            }

            var name_buf: [64]u8 = undefined;
            for (0..n_layers) |l| {
                const an_name = try std.fmt.bufPrint(&name_buf, "blk.{d}.attn_norm.weight", .{l});
                try copyF32Vector(&file, an_name, d_model, bufs.norms_head.bytes()[attn_norms_base + l * norms_stride ..][0 .. d_model * 4]);

                const fn_name = try std.fmt.bufPrint(&name_buf, "blk.{d}.ffn_norm.weight", .{l});
                try copyF32Vector(&file, fn_name, d_model, bufs.norms_head.bytes()[ffn_norms_base + l * norms_stride ..][0 .. d_model * 4]);
            }
            try copyF32Vector(&file, "output_norm.weight", d_model, bufs.norms_head.bytes()[output_norm_off..][0 .. d_model * 4]);

            const head_tensor_name = if (file.get("output.weight") != null) "output.weight" else "token_embd.weight";
            const ans_f32: []f32 = @alignCast(std.mem.bytesAsSlice(f32, bufs.norms_head.bytes()[answer_head_off..][0 .. @as(usize, d_model) * 2 * 4]));
            try file.dequantRowF32(head_tensor_name, tok.answer_zero_id, ans_f32[0..d_model]);
            try file.dequantRowF32(head_tensor_name, tok.answer_one_id, ans_f32[d_model .. 2 * d_model]);
        }

        // 3. Allocate and GPU-dequantize fused BF16 layer matrices:
        //    `w_qkv` [q_dim + 2*kv_dim, d_model], `w_o` [d_model, q_dim],
        //    `w_gate_up` [2*ffn_dim, d_model], `w_down` [d_model, ffn_dim].
        const qkv_rows: usize = q_dim + 2 * kv_dim;
        const w_qkv_bytes = qkv_rows * d_model * 2;
        const w_q_bytes = @as(usize, q_dim) * d_model * 2;
        const w_kv_bytes = @as(usize, 2 * kv_dim) * d_model * 2;
        const w_o_bytes = @as(usize, d_model) * q_dim * 2;
        const w_gu_bytes = @as(usize, 2 * ffn_dim) * d_model * 2;
        const w_down_bytes = @as(usize, d_model) * ffn_dim * 2;

        const w_qkv_stride = try gguf.alignForward(w_qkv_bytes, 64);
        const w_o_stride = try gguf.alignForward(w_o_bytes, 64);
        const w_gu_stride = try gguf.alignForward(w_gu_bytes, 64);
        const w_down_stride = try gguf.alignForward(w_down_bytes, 64);
        const per_layer_bytes = w_qkv_stride + w_o_stride + w_gu_stride + w_down_stride;

        bufs.layers_bf16 = try ctx.allocShared(@as(usize, n_layers) * per_layer_bytes);
        errdefer bufs.layers_bf16.deinit();

        // Reusable staging buffer sized for the largest single Q8_0 tensor (`ffn_gate` = ffn_dim * d_model / 32 * 34).
        const max_single_elems = @max(@as(usize, ffn_dim) * d_model, @as(usize, q_dim) * d_model);
        const stage_bytes = (max_single_elems / 32) * 34;
        const stage_buf = try ctx.allocShared(stage_bytes);
        defer stage_buf.deinit();

        var load_gpu_ms: f64 = 0.0;
        const layers = try allocator.alloc(LayerSlices, n_layers);
        errdefer allocator.free(layers);

        const kv_layer_floats = @as(usize, max_ctx) * kv_dim;
        const kv_layer_bytes = try gguf.alignForward(kv_layer_floats * 4, 64);
        bufs.kv_k = try ctx.allocShared(@as(usize, n_layers) * kv_layer_bytes);
        errdefer bufs.kv_k.deinit();
        bufs.kv_v = try ctx.allocShared(@as(usize, n_layers) * kv_layer_bytes);
        errdefer bufs.kv_v.deinit();

        {
            var tname: [64]u8 = undefined;
            for (0..n_layers) |l| {
                const l_base = l * per_layer_bytes;
                const qkv_off = l_base;
                const wo_off = qkv_off + w_qkv_stride;
                const gu_off = wo_off + w_o_stride;
                const wd_off = gu_off + w_gu_stride;

                load_gpu_ms += try uploadMatrixBf16(ctx, k_q8_to_bf16, &file, &stage_buf, &bufs.layers_bf16, qkv_off, try std.fmt.bufPrint(&tname, "blk.{d}.attn_q.weight", .{l}), q_dim, d_model);
                load_gpu_ms += try uploadMatrixBf16(ctx, k_q8_to_bf16, &file, &stage_buf, &bufs.layers_bf16, qkv_off + w_q_bytes, try std.fmt.bufPrint(&tname, "blk.{d}.attn_k.weight", .{l}), kv_dim, d_model);
                load_gpu_ms += try uploadMatrixBf16(ctx, k_q8_to_bf16, &file, &stage_buf, &bufs.layers_bf16, qkv_off + w_q_bytes + (@as(usize, kv_dim) * d_model * 2), try std.fmt.bufPrint(&tname, "blk.{d}.attn_v.weight", .{l}), kv_dim, d_model);

                load_gpu_ms += try uploadMatrixBf16(ctx, k_q8_to_bf16, &file, &stage_buf, &bufs.layers_bf16, wo_off, try std.fmt.bufPrint(&tname, "blk.{d}.attn_output.weight", .{l}), d_model, q_dim);

                load_gpu_ms += try uploadMatrixBf16(ctx, k_q8_to_bf16, &file, &stage_buf, &bufs.layers_bf16, gu_off, try std.fmt.bufPrint(&tname, "blk.{d}.ffn_gate.weight", .{l}), ffn_dim, d_model);
                load_gpu_ms += try uploadMatrixBf16(ctx, k_q8_to_bf16, &file, &stage_buf, &bufs.layers_bf16, gu_off + (@as(usize, ffn_dim) * d_model * 2), try std.fmt.bufPrint(&tname, "blk.{d}.ffn_up.weight", .{l}), ffn_dim, d_model);

                load_gpu_ms += try uploadMatrixBf16(ctx, k_q8_to_bf16, &file, &stage_buf, &bufs.layers_bf16, wd_off, try std.fmt.bufPrint(&tname, "blk.{d}.ffn_down.weight", .{l}), d_model, ffn_dim);

                layers[l] = .{
                    .attn_norm = .{ .buf = &bufs.norms_head, .offset = attn_norms_base + l * norms_stride, .byte_len = @as(usize, d_model) * 4 },
                    .ffn_norm = .{ .buf = &bufs.norms_head, .offset = ffn_norms_base + l * norms_stride, .byte_len = @as(usize, d_model) * 4 },
                    .w_qkv = .{ .buf = &bufs.layers_bf16, .offset = qkv_off, .byte_len = w_qkv_bytes },
                    .w_q = .{ .buf = &bufs.layers_bf16, .offset = qkv_off, .byte_len = w_q_bytes },
                    .w_kv = .{ .buf = &bufs.layers_bf16, .offset = qkv_off + w_q_bytes, .byte_len = w_kv_bytes },
                    .w_o = .{ .buf = &bufs.layers_bf16, .offset = wo_off, .byte_len = w_o_bytes },
                    .w_gate_up = .{ .buf = &bufs.layers_bf16, .offset = gu_off, .byte_len = w_gu_bytes },
                    .w_down = .{ .buf = &bufs.layers_bf16, .offset = wd_off, .byte_len = w_down_bytes },
                    .k_cache = .{ .buf = &bufs.kv_k, .offset = l * kv_layer_bytes, .byte_len = kv_layer_floats * 4 },
                    .v_cache = .{ .buf = &bufs.kv_v, .offset = l * kv_layer_bytes, .byte_len = kv_layer_floats * 4 },
                };
            }
        }

        // 4. Allocate reusable execution scratch buffers sized to `call_budget` / `max_ctx`.
        const cb: usize = call_budget;
        const norm_max_cols = @max(@max(d_model, q_dim), ffn_dim);
        bufs.tok_ids = try ctx.allocShared(cb * 4);
        errdefer bufs.tok_ids.deinit();
        bufs.pos_ids = try ctx.allocShared(cb * 4);
        errdefer bufs.pos_ids.deinit();
        bufs.logit_idx = try ctx.allocShared(cb * 4);
        errdefer bufs.logit_idx.deinit();
        bufs.mask = try ctx.allocShared(cb * @as(usize, max_ctx));
        errdefer bufs.mask.deinit();
        bufs.x = try ctx.allocShared(cb * @as(usize, d_model) * 4);
        errdefer bufs.x.deinit();
        bufs.x_leaf = try ctx.allocShared(cb * @as(usize, d_model) * 4);
        errdefer bufs.x_leaf.deinit();
        bufs.norm = try ctx.allocShared(cb * @as(usize, norm_max_cols) * 2);
        errdefer bufs.norm.deinit();
        bufs.qkv = try ctx.allocShared(cb * qkv_rows * 4);
        errdefer bufs.qkv.deinit();
        bufs.q_rot = try ctx.allocShared(cb * @as(usize, q_dim) * 4);
        errdefer bufs.q_rot.deinit();
        bufs.gu = try ctx.allocShared(cb * @as(usize, 2 * ffn_dim) * 4);
        errdefer bufs.gu.deinit();
        bufs.logits = try ctx.allocShared(cb * 2 * 4);
        errdefer bufs.logits.deinit();

        const served_name = try allocator.dupe(u8, resolved.served_name);
        errdefer allocator.free(served_name);
        const gguf_path = try allocator.dupe(u8, resolved.gguf_path);
        errdefer allocator.free(gguf_path);
        resolved.deinit(allocator);

        var eng: Engine = .{
            .allocator = allocator,
            .ctx = ctx,
            .tok = tok,
            .served_name = served_name,
            .gguf_path = gguf_path,
            .n_layers = n_layers,
            .d_model = d_model,
            .ffn_dim = ffn_dim,
            .q_heads = q_heads,
            .kv_heads = kv_heads,
            .head_dim = head_dim,
            .q_dim = q_dim,
            .kv_dim = kv_dim,
            .rms_eps = rms_eps,
            .rope_theta = rope_theta,
            .max_ctx = max_ctx,
            .call_budget = call_budget,
            .piece_budget = piece_budget,
            .load_gpu_ms = load_gpu_ms,
            .k_gemm_nax = k_gemm_nax,
            .k_gemm_dec = k_gemm_dec,
            .k_q8_to_bf16 = k_q8_to_bf16,
            .k_embed = k_embed,
            .k_rmsnorm = k_rmsnorm,
            .k_gather = k_gather,
            .k_rope_kv = k_rope_kv,
            .k_sdpa = k_sdpa,
            .k_swiglu = k_swiglu,
            .k_answer_head = k_answer_head,
            .bufs = bufs,
            .layers = layers,
            .inv_freq_slice = .{ .buf = &bufs.norms_head, .offset = inv_freq_off, .byte_len = half_head * 4 },
            .output_norm_slice = .{ .buf = &bufs.norms_head, .offset = output_norm_off, .byte_len = @as(usize, d_model) * 4 },
            .answer_head_slice = .{ .buf = &bufs.norms_head, .offset = answer_head_off, .byte_len = @as(usize, d_model) * 2 * 4 },
            .snaps = Snapshots.init(allocator, cfg.state_cache_entries, cfg.state_cache_tokens),
        };
        try eng.warmup();
        return eng;
    }

    pub fn deinit(self: *Engine) void {
        _ = c.pthread_mutex_destroy(&self.mu);
        self.snaps.deinit();
        self.allocator.free(self.layers);
        self.bufs.deinit();
        self.allocator.destroy(self.bufs);
        self.tok.deinit();
        self.allocator.free(self.served_name);
        self.allocator.free(self.gguf_path);
        self.ctx.deinit();
        self.* = undefined;
    }

    pub fn warmup(self: *Engine) !void {
        var dummy: [16]u32 = undefined;
        for (&dummy, 0..) |*t, i| t.* = @intCast(100 + i);
        var out_p: [1]f64 = undefined;
        _ = try self.runBlockLocked(self.allocator, 0, &dummy, 0, &.{}, 0, &out_p);
    }

    pub fn snapshotStats(self: *Engine) decision.SnapshotStats {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        const bytes_per_tok = @as(usize, self.n_layers) * 2 * self.kv_dim * @sizeOf(f32);
        return self.snaps.stats(bytes_per_tok);
    }

    pub fn scoreRequest(self: *Engine, allocator: Allocator, rt: *const decision.RequestTokens) !ScoreResult {
        const q_t0 = monotonicMs();
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        const queue_ms = monotonicMs() - q_t0;

        const out_ps = try allocator.alloc(f64, rt.prompts.len);
        errdefer allocator.free(out_ps);

        var total_gpu_ms: f64 = 0.0;

        if (rt.prefix.len == 0) {
            for (rt.prompts, 0..) |p, idx| {
                if (p.len > self.max_ctx) return error.ContextLengthExceeded;
                var pos: usize = 0;
                while (pos + self.call_budget < p.len) {
                    const chunk = @min(@as(usize, self.piece_budget), p.len - 1 - pos);
                    var unused: [1]f64 = undefined;
                    total_gpu_ms += try self.runBlockLocked(allocator, pos, p[pos .. pos + chunk], pos, &.{}, 0, &unused);
                    pos += chunk;
                }
                var one_p: [1]f64 = undefined;
                total_gpu_ms += try self.runBlockLocked(allocator, pos, p[pos..], pos, &.{}, 0, &one_p);
                out_ps[idx] = one_p[0];
            }
            return .{ .ps = out_ps, .queue_ms = queue_ms, .gpu_ms = total_gpu_ms };
        }

        const prompts_const = try allocator.alloc([]const u32, rt.prompts.len);
        defer allocator.free(prompts_const);
        for (rt.prompts, 0..) |p, i| {
            if (p.len > self.max_ctx) return error.ContextLengthExceeded;
            prompts_const[i] = p;
        }

        const hit = self.snaps.find(rt.prefix);
        if (hit.entry) |entry| {
            self.restoreSnapshotLocked(&entry.payload, hit.common);
        }

        const calls = try decision.planCalls(
            allocator,
            hit.common,
            rt.prefix.len,
            prompts_const,
            self.piece_budget,
            self.call_budget,
            rt.prompts.len,
        );
        defer decision.freePlannedCalls(allocator, calls);

        var call_pieces: std.ArrayList([]const u32) = .empty;
        defer call_pieces.deinit(allocator);
        var call_ps: std.ArrayList(f64) = .empty;
        defer call_ps.deinit(allocator);

        for (calls) |call| {
            call_pieces.clearRetainingCapacity();
            try call_pieces.ensureTotalCapacity(allocator, call.questions.len);
            for (call.questions) |qi| call_pieces.appendAssumeCapacity(rt.prompts[qi]);

            const k_out = @max(@as(usize, 1), call.questions.len);
            try call_ps.resize(allocator, k_out);

            const shared_slice = rt.prefix[call.state_from..call.state_to];
            // Single-question tail exceeding `call_budget` after prefix: chunk its unique suffix first.
            if (call.questions.len == 1 and (shared_slice.len + (rt.prompts[call.questions[0]].len - rt.prefix.len)) > self.call_budget) {
                const qi = call.questions[0];
                const full_p = rt.prompts[qi];
                var cur = call.state_from;
                while (cur + self.call_budget < full_p.len) {
                    const step = @min(@as(usize, self.piece_budget), full_p.len - 1 - cur);
                    var unused: [1]f64 = undefined;
                    total_gpu_ms += try self.runBlockLocked(allocator, cur, full_p[cur .. cur + step], cur, &.{}, 0, &unused);
                    cur += step;
                }
                var one_p: [1]f64 = undefined;
                total_gpu_ms += try self.runBlockLocked(allocator, cur, full_p[cur..], cur, &.{}, 0, &one_p);
                out_ps[qi] = one_p[0];
                continue;
            }

            total_gpu_ms += try self.runBlockLocked(
                allocator,
                call.state_from,
                shared_slice,
                call.state_from,
                call_pieces.items,
                rt.prefix.len,
                call_ps.items,
            );
            for (call.questions, 0..) |qi, s| {
                out_ps[qi] = call_ps.items[s];
            }
        }

        // Save state KV `[0 .. state_len)` into the LRU snapshot cache if newly evaluated.
        if (rt.state_len >= Snapshots.min_tokens and hit.common < rt.state_len) {
            const state_slice = rt.prefix[0..rt.state_len];
            if (self.snaps.wants(state_slice)) {
                const snap = try self.captureSnapshotLocked(rt.state_len);
                try self.snaps.add(state_slice, snap);
            }
        }

        return .{
            .ps = out_ps,
            .queue_ms = queue_ms,
            .gpu_ms = total_gpu_ms,
        };
    }

    fn restoreSnapshotLocked(self: *Engine, cells: *const SnapshotCells, count: usize) void {
        const floats_per_layer = count * self.kv_dim;
        const src_stride = cells.count * self.kv_dim;
        for (self.layers, 0..) |layer, l| {
            const k_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, layer.k_cache.buf.bytes()[layer.k_cache.offset..][0 .. floats_per_layer * 4]));
            const v_dst: []f32 = @alignCast(std.mem.bytesAsSlice(f32, layer.v_cache.buf.bytes()[layer.v_cache.offset..][0 .. floats_per_layer * 4]));
            @memcpy(k_dst, cells.k[l * src_stride ..][0..floats_per_layer]);
            @memcpy(v_dst, cells.v[l * src_stride ..][0..floats_per_layer]);
        }
    }

    fn captureSnapshotLocked(self: *Engine, count: usize) !SnapshotCells {
        const floats_per_layer = count * self.kv_dim;
        const total_floats = @as(usize, self.n_layers) * floats_per_layer;
        const k_copy = try self.allocator.alloc(f32, total_floats);
        errdefer self.allocator.free(k_copy);
        const v_copy = try self.allocator.alloc(f32, total_floats);
        errdefer self.allocator.free(v_copy);

        for (self.layers, 0..) |layer, l| {
            const k_src: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, layer.k_cache.buf.bytes()[layer.k_cache.offset..][0 .. floats_per_layer * 4]));
            const v_src: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, layer.v_cache.buf.bytes()[layer.v_cache.offset..][0 .. floats_per_layer * 4]));
            @memcpy(k_copy[l * floats_per_layer ..][0..floats_per_layer], k_src);
            @memcpy(v_copy[l * floats_per_layer ..][0..floats_per_layer], v_src);
        }
        return .{ .count = count, .k = k_copy, .v = v_copy };
    }

    fn runBlockLocked(
        self: *Engine,
        allocator: Allocator,
        past_n: usize,
        shared: []const u32,
        shared_pos: usize,
        pieces: []const []const u32,
        skip: usize,
        out_ps: []f64,
    ) !f64 {
        var tree = if (pieces.len > 0)
            try decision.buildPromptTree(allocator, pieces, skip)
        else
            decision.PromptTree{
                .nodes = try allocator.alloc(decision.TreeNode, 0),
                .leaf = try allocator.alloc(usize, 0),
                .tokens = 0,
            };
        defer tree.deinit(allocator);

        const S = shared.len;
        const T = S + tree.tokens;
        const K = @max(@as(usize, 1), pieces.len);
        const W = past_n + T;
        if (T == 0 or T > self.call_budget or W > self.max_ctx) return error.CallExceedsBudget;
        std.debug.assert(out_ps.len == K);

        const tok_ids = self.bufs.tok_ids.asSlice(u32)[0..T];
        const pos_ids = self.bufs.pos_ids.asSlice(u32)[0..T];
        const logit_idx = self.bufs.logit_idx.asSlice(u32)[0..K];
        const mask = self.bufs.mask.bytes()[0 .. T * W];
        @memset(mask, 0);

        for (0..S) |j| {
            tok_ids[j] = shared[j];
            pos_ids[j] = @intCast(shared_pos + j);
            @memset(mask[j * W .. j * W + past_n], 1);
            @memset(mask[j * W + past_n .. j * W + past_n + j + 1], 1);
        }

        const node_row = try allocator.alloc(usize, tree.nodes.len);
        defer allocator.free(node_row);

        var r: usize = S;
        for (tree.nodes, 0..) |node, n| {
            const p = pieces[node.prompt];
            node_row[n] = r;
            const span = node.to - node.from;
            for (0..span) |j| {
                const row = r + j;
                tok_ids[row] = p[node.from + j];
                pos_ids[row] = @intCast(node.from + j);
                @memset(mask[row * W .. row * W + past_n], 1);
                @memset(mask[row * W + past_n .. row * W + past_n + S], 1);
                var anc = node.parent;
                while (anc != decision.TreeNode.no_parent) : (anc = tree.nodes[anc].parent) {
                    const a_start = past_n + node_row[anc];
                    const a_len = tree.nodes[anc].to - tree.nodes[anc].from;
                    @memset(mask[row * W + a_start .. row * W + a_start + a_len], 1);
                }
                @memset(mask[row * W + past_n + r .. row * W + past_n + r + j + 1], 1);
            }
            r += span;
        }
        std.debug.assert(r == T);

        if (pieces.len > 0) {
            for (0..pieces.len) |q| logit_idx[q] = @intCast(node_row[tree.leaf[q]]);
        } else {
            logit_idx[0] = @intCast(S - 1);
        }

        const T_u32: u32 = @intCast(T);
        const K_u32: u32 = @intCast(K);
        const W_u32: u32 = @intCast(W);
        const qkv_cols = self.q_dim + 2 * self.kv_dim;
        const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim)));

        const x_slice = metal.BufferSlice.whole(&self.bufs.x);
        const x_leaf_slice = metal.BufferSlice.whole(&self.bufs.x_leaf);
        const norm_slice = metal.BufferSlice.whole(&self.bufs.norm);
        const qkv_slice = metal.BufferSlice.whole(&self.bufs.qkv);
        const q_rot_slice = metal.BufferSlice.whole(&self.bufs.q_rot);
        const gu_slice = metal.BufferSlice.whole(&self.bufs.gu);

        // Record entire 17-layer transformer + 2-row binary head in ONE single Metal 4.0 command buffer.
        try self.ctx.begin(false);
        errdefer self.ctx.discard();

        // Token embedding gather (`Q8_0` -> `FP32`).
        {
            const ep: jev_abi.JevEmbedParams = .{ .T = T_u32, .dim = self.d_model };
            self.ctx.setBuf(&self.bufs.tok_ids, 0, 0);
            self.ctx.setBuf(&self.bufs.embd_q8, 0, 1);
            self.ctx.setBuf(&self.bufs.x, 0, 2);
            self.ctx.setParams(jev_abi.JevEmbedParams, &ep, 3);
            self.ctx.dispatchThreadgroups(self.k_embed, .{ T_u32, 1, 1 }, .{ 128, 1, 1 });
        }

        for (self.layers, 0..) |layer, l| {
            const is_last = (l + 1 == self.n_layers);

            // Pre-attention RMSNorm (`T` rows).
            self.encodeRmsNorm(x_slice, layer.attn_norm, norm_slice, T_u32);

            if (!is_last) {
                // Fused QKV projection (`[T, d_model]` -> `[T, q_dim + 2*kv_dim]`).
                try self.encodeGemm(T_u32, qkv_cols, self.d_model, 0, norm_slice, layer.w_qkv, qkv_slice);

                // Interleaved RoPE + KV cache write.
                const rp: jev_abi.JevRopeKvParams = .{
                    .T = T_u32,
                    .q_rows = T_u32,
                    .past_len = @intCast(past_n),
                    .q_heads = self.q_heads,
                    .kv_heads = self.kv_heads,
                    .head_dim = self.head_dim,
                    .q_stride = qkv_cols,
                    .kv_stride = qkv_cols,
                    .q_uses_logit_idx = 0,
                    ._pad0 = 0,
                };
                self.ctx.setBuf(&self.bufs.qkv, 0, 0);
                self.ctx.setBuf(&self.bufs.qkv, @as(usize, self.q_dim) * 4, 1);
                self.ctx.setBuf(&self.bufs.pos_ids, 0, 2);
                self.ctx.setBuf(&self.bufs.logit_idx, 0, 3);
                self.inv_freq_slice.setOn(self.ctx, 4);
                q_rot_slice.setOn(self.ctx, 5);
                layer.k_cache.setOn(self.ctx, 6);
                layer.v_cache.setOn(self.ctx, 7);
                self.ctx.setParams(jev_abi.JevRopeKvParams, &rp, 8);
                self.ctx.dispatchThreadgroups(self.k_rope_kv, .{ T_u32, 1, 1 }, .{ 64, 1, 1 });

                // Tree-masked GQA FlashAttention (`T` query rows).
                self.encodeSdpa(q_rot_slice, layer.k_cache, layer.v_cache, norm_slice, T_u32, W_u32, attn_scale, 0);

                // Output projection + residual into `x_slice`.
                try self.encodeGemm(T_u32, self.d_model, self.q_dim, gemm.flag_residual, norm_slice, layer.w_o, x_slice);

                // FFN RMSNorm + fused Gate/Up + SwiGLU + Down + residual.
                self.encodeRmsNorm(x_slice, layer.ffn_norm, norm_slice, T_u32);
                try self.encodeGemm(T_u32, 2 * self.ffn_dim, self.d_model, 0, norm_slice, layer.w_gate_up, gu_slice);
                self.encodeSwiglu(gu_slice, norm_slice, T_u32);
                try self.encodeGemm(T_u32, self.d_model, self.ffn_dim, gemm.flag_residual, norm_slice, layer.w_down, x_slice);
            } else {
                // Final layer (`last_layer_at_answers`):
                // 1. Project K/V for all `T` rows (`[T, 2*kv_dim]`) so KV state snapshots stay complete.
                const kv_cols = 2 * self.kv_dim;
                try self.encodeGemm(T_u32, kv_cols, self.d_model, 0, norm_slice, layer.w_kv, qkv_slice);

                // 2. Gather ONLY the `K` leaf answer rows from `x_slice` into `x_leaf_slice`, and project Q for `K` rows.
                {
                    const gp: jev_abi.JevGatherParams = .{ .count = K_u32, .dim = self.d_model };
                    x_slice.setOn(self.ctx, 0);
                    self.ctx.setBuf(&self.bufs.logit_idx, 0, 1);
                    x_leaf_slice.setOn(self.ctx, 2);
                    self.ctx.setParams(jev_abi.JevGatherParams, &gp, 3);
                    self.ctx.dispatchThreadgroups(self.k_gather, .{ K_u32, 1, 1 }, .{ 128, 1, 1 });
                }
                self.encodeRmsNorm(x_leaf_slice, layer.attn_norm, norm_slice, K_u32);

                const q_leaf_off = try gguf.alignForward(@as(usize, self.call_budget) * kv_cols * 4, 64);
                const q_leaf_slice = try qkv_slice.subslice(q_leaf_off, @as(usize, K) * self.q_dim * 4);
                try self.encodeGemm(K_u32, self.q_dim, self.d_model, 0, norm_slice, layer.w_q, q_leaf_slice);

                const rp: jev_abi.JevRopeKvParams = .{
                    .T = T_u32,
                    .q_rows = K_u32,
                    .past_len = @intCast(past_n),
                    .q_heads = self.q_heads,
                    .kv_heads = self.kv_heads,
                    .head_dim = self.head_dim,
                    .q_stride = self.q_dim,
                    .kv_stride = kv_cols,
                    .q_uses_logit_idx = 1,
                    ._pad0 = 0,
                };
                q_leaf_slice.setOn(self.ctx, 0);
                qkv_slice.setOn(self.ctx, 1);
                self.ctx.setBuf(&self.bufs.pos_ids, 0, 2);
                self.ctx.setBuf(&self.bufs.logit_idx, 0, 3);
                self.inv_freq_slice.setOn(self.ctx, 4);
                q_rot_slice.setOn(self.ctx, 5);
                layer.k_cache.setOn(self.ctx, 6);
                layer.v_cache.setOn(self.ctx, 7);
                self.ctx.setParams(jev_abi.JevRopeKvParams, &rp, 8);
                self.ctx.dispatchThreadgroups(self.k_rope_kv, .{ T_u32, 1, 1 }, .{ 64, 1, 1 });

                // Attention + Wo + FFN ONLY on the `K` leaf answer rows!
                self.encodeSdpa(q_rot_slice, layer.k_cache, layer.v_cache, norm_slice, K_u32, W_u32, attn_scale, 1);
                try self.encodeGemm(K_u32, self.d_model, self.q_dim, gemm.flag_residual, norm_slice, layer.w_o, x_leaf_slice);

                self.encodeRmsNorm(x_leaf_slice, layer.ffn_norm, norm_slice, K_u32);
                try self.encodeGemm(K_u32, 2 * self.ffn_dim, self.d_model, 0, norm_slice, layer.w_gate_up, gu_slice);
                self.encodeSwiglu(gu_slice, norm_slice, K_u32);
                try self.encodeGemm(K_u32, self.d_model, self.ffn_dim, gemm.flag_residual, norm_slice, layer.w_down, x_leaf_slice);
            }
        }

        // Final FP32 RMSNorm + 2-row binary answer head (`"0"` = row 0, `"1"` = row 1).
        {
            const np: jev_abi.JevNormParams = .{
                .rows = K_u32,
                .dim = self.d_model,
                .eps = self.rms_eps,
                ._pad = 0,
            };
            x_leaf_slice.setOn(self.ctx, 0);
            self.output_norm_slice.setOn(self.ctx, 1);
            self.answer_head_slice.setOn(self.ctx, 2);
            self.ctx.setBuf(&self.bufs.logits, 0, 3);
            self.ctx.setParams(jev_abi.JevNormParams, &np, 4);
            self.ctx.dispatchThreadgroups(
                self.k_answer_head,
                .{ std.math.divCeil(u32, K_u32, 4) catch unreachable, 1, 1 },
                .{ 128, 1, 1 },
            );
        }

        const gpu_ms = try self.ctx.commitWait();
        const lg = self.bufs.logits.asSlice(f32)[0 .. 2 * K];
        for (0..K) |j| {
            const diff = @as(f64, lg[2 * j]) - @as(f64, lg[2 * j + 1]);
            out_ps[j] = 1.0 / (1.0 + @exp(diff));
        }
        return gpu_ms;
    }

    fn encodeGemm(
        self: *const Engine,
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
        a: metal.BufferSlice,
        b: metal.BufferSlice,
        c_out: metal.BufferSlice,
    ) !void {
        const kern = if (m <= 4) self.k_gemm_dec else self.k_gemm_nax;
        try gemm.dispatch(self.ctx, kern, .{
            .M = m,
            .N = n,
            .K = k,
            .flags = flags,
        }, a, b, c_out, null);
    }

    fn encodeRmsNorm(
        self: *const Engine,
        x: metal.BufferSlice,
        w: metal.BufferSlice,
        out: metal.BufferSlice,
        rows: u32,
    ) void {
        const np: jev_abi.JevNormParams = .{
            .rows = rows,
            .dim = self.d_model,
            .eps = self.rms_eps,
            ._pad = 0,
        };
        x.setOn(self.ctx, 0);
        w.setOn(self.ctx, 1);
        out.setOn(self.ctx, 2);
        self.ctx.setParams(jev_abi.JevNormParams, &np, 3);
        self.ctx.dispatchThreadgroups(
            self.k_rmsnorm,
            .{ std.math.divCeil(u32, rows, 4) catch unreachable, 1, 1 },
            .{ 128, 1, 1 },
        );
    }

    fn encodeSdpa(
        self: *const Engine,
        q: metal.BufferSlice,
        k_cache: metal.BufferSlice,
        v_cache: metal.BufferSlice,
        out: metal.BufferSlice,
        q_rows: u32,
        total_kv: u32,
        scale: f32,
        use_logit_idx: u32,
    ) void {
        const sp: jev_abi.JevSdpaParams = .{
            .q_rows = q_rows,
            .total_kv = total_kv,
            .q_heads = self.q_heads,
            .kv_heads = self.kv_heads,
            .head_dim = self.head_dim,
            .scale = scale,
            .use_logit_idx_for_mask = use_logit_idx,
            ._pad0 = 0,
        };
        q.setOn(self.ctx, 0);
        k_cache.setOn(self.ctx, 1);
        v_cache.setOn(self.ctx, 2);
        self.ctx.setBuf(&self.bufs.mask, 0, 3);
        self.ctx.setBuf(&self.bufs.logit_idx, 0, 4);
        out.setOn(self.ctx, 5);
        self.ctx.setParams(jev_abi.JevSdpaParams, &sp, 6);
        self.ctx.dispatchThreadgroups(
            self.k_sdpa,
            .{ std.math.divCeil(u32, self.q_heads, 4) catch unreachable, q_rows, 1 },
            .{ 128, 1, 1 },
        );
    }

    fn encodeSwiglu(
        self: *const Engine,
        gu: metal.BufferSlice,
        out: metal.BufferSlice,
        rows: u32,
    ) void {
        const sp: jev_abi.JevSwigluParams = .{
            .rows = rows,
            .ffn_dim = self.ffn_dim,
        };
        const vecs = self.ffn_dim / 4;
        gu.setOn(self.ctx, 0);
        out.setOn(self.ctx, 1);
        self.ctx.setParams(jev_abi.JevSwigluParams, &sp, 2);
        self.ctx.dispatchThreadgroups(
            self.k_swiglu,
            .{
                std.math.divCeil(u32, vecs, 32) catch unreachable,
                std.math.divCeil(u32, rows, 4) catch unreachable,
                1,
            },
            .{ 32, 4, 1 },
        );
    }
};

fn copyF32Vector(file: *const gguf.GgufFile, name: []const u8, expected_len: u32, dst_bytes: []u8) !void {
    const t = file.get(name) orelse return error.MissingGgufTensor;
    if (t.dtype != .f32 or t.ndim != 1 or t.shape[0] != expected_len) {
        return error.InvalidGgufShape;
    }
    @memcpy(dst_bytes, file.getBytes(name).?);
}

fn uploadMatrixBf16(
    ctx: metal.MetalCtx,
    k_q8_to_bf16: metal.KernelId,
    file: *const gguf.GgufFile,
    stage_buf: *const metal.MetalBuf,
    dst_buf: *const metal.MetalBuf,
    dst_offset: usize,
    name: []const u8,
    rows: u32,
    cols: u32,
) !f64 {
    const t = file.get(name) orelse return error.MissingGgufTensor;
    if (t.ndim != 2 or t.shape[0] != rows or t.shape[1] != cols) {
        return error.InvalidGgufShape;
    }
    const raw = file.getBytes(name).?;
    const elems = @as(usize, rows) * cols;

    switch (t.dtype) {
        .q8_0 => {
            if (raw.len > stage_buf.len()) return error.StagingBufferTooSmall;
            @memcpy(stage_buf.bytes()[0..raw.len], raw);
            const blocks: u32 = @intCast(elems / 32);
            try ctx.begin(false);
            errdefer ctx.discard();
            ctx.setBuf(stage_buf, 0, 0);
            ctx.setBuf(dst_buf, dst_offset, 1);
            ctx.setParams(u32, &blocks, 2);
            ctx.dispatchThreadgroups(
                k_q8_to_bf16,
                .{ std.math.divCeil(u32, blocks, 128) catch unreachable, 1, 1 },
                .{ 128, 1, 1 },
            );
            return ctx.commitWait();
        },
        .bf16 => {
            @memcpy(dst_buf.bytes()[dst_offset..][0 .. elems * 2], raw);
            return 0.0;
        },
        .f32 => {
            const dst_u16: []u16 = @alignCast(std.mem.bytesAsSlice(u16, dst_buf.bytes()[dst_offset..][0 .. elems * 2]));
            for (dst_u16, 0..) |*out, i| {
                const f: f32 = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                out.* = gemm.f32ToBf16(f);
            }
            return 0.0;
        },
        else => return error.UnsupportedGgufTensorType,
    }
}

pub fn monotonicMs() f64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(c.CLOCK.MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.sec)) * 1000.0 + @as(f64, @floatFromInt(ts.nsec)) / 1_000_000.0;
}
