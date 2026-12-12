//! Shared utilities, Metal 4.0 kernel registry, mapped safetensors weights,
//! and bit-exact MLX Threefry2x32-20 + erfinv seeded noise for ACE-Music-V1-Flash.
const std = @import("std");
const metal = @import("../metal.zig");
const gemm = @import("../gemm.zig");
const st = @import("../safetensors.zig");
const abi = @import("kernel_abi");

pub const sample_rate: u32 = 48_000;
pub const channels: u16 = 2;
pub const frame_rate: u32 = 25;
pub const samples_per_frame: usize = sample_rate / frame_rate; // 1920
pub const latent_channels: usize = 128;
pub const music_vocab: u32 = 32_768;
pub const max_seconds: f64 = 600.0;
pub const window_context_frames: usize = 256;
pub const window_hop_frames: usize = 512;
pub const window_frames: usize = window_context_frames + window_hop_frames; // 768
pub const default_redo_frames: usize = 16;

pub const Kernels = struct {
    gemm_bf16_nax: gemm.Kernel,
    gemm_bf16_f32_nax: gemm.Kernel,
    gemm_bf16_f32_nax_wide: gemm.Kernel,
    gemm_bf16_decode: gemm.Kernel,
    gemm_bf16_f32_decode: gemm.Kernel,
    gemm_f16_nax: gemm.Kernel,
    gemm_f32: gemm.Kernel,

    embed_bf16_f32: metal.KernelId,
    rmsnorm_bf16: metal.KernelId,
    f32_to_bf16: metal.KernelId,
    add_bf16_to_f32: metal.KernelId,
    swiglu_bf16: metal.KernelId,
    loop_boundary_f32: metal.KernelId,
    gdn_conv1d_silu_bf16: metal.KernelId,
    gdn_conv_state_update: metal.KernelId,
    gdn_scan_bf16: metal.KernelId,
    gdn_rmsnorm_gated_bf16: metal.KernelId,
    qknorm_rope_bf16: metal.KernelId,
    sdpa_gated_bf16: metal.KernelId,
    dit_refiner_bf16: metal.KernelId,
    dit_copy_target_bf16: metal.KernelId,
    dit_assemble_seq_f32: metal.KernelId,
    snake_f32: metal.KernelId,
    snake_f16: metal.KernelId,
    conv2d_nax_f16: metal.KernelId,
    split_stereo_f16: metal.KernelId,
    output_conv7x7_f32: metal.KernelId,
    irfft4096_f32: metal.KernelId,
    istft_ola_f32: metal.KernelId,

    // Hill-climb Metal 4.0 kernels
    drafter_ctx_kv_bf16: metal.KernelId,
    drafter_qknorm_rope_bf16: metal.KernelId,
    sdpa_gqa_split_bf16: metal.KernelId,
    sdpa_gqa_reduce_bf16: metal.KernelId,
    flash_attn_nax_bf16: metal.KernelId,
    gemm_bf16_swiglu_2048: metal.KernelId,
    gemm_bf16_swiglu_1024: metal.KernelId,
    bf16_qkv_nax_2048: metal.KernelId,
    bf16_qkv_z_nax_2048: metal.KernelId,
    bf16_ab_f32: metal.KernelId,
    q8_linear_f32: metal.KernelId,
    q8_linear_bf16: metal.KernelId,
    q8_split_bf16: metal.KernelId,
    q8_gate_up_swiglu: metal.KernelId,
    q8_prepare: metal.KernelId,
    q8_prefill_bf16: metal.KernelId,
    q8_prefill_f32: metal.KernelId,
    tap_copy_bf16: metal.KernelId,
    gdn_scan_verify_bf16: metal.KernelId,
    gdn_commit_verify: metal.KernelId,
    dspark_markov_q8_add: metal.KernelId,
    topk_stage1: metal.KernelId,
    topk_stage2: metal.KernelId,

    pub fn load(ctx: metal.MetalCtx) !Kernels {
        return .{
            .gemm_bf16_nax = try gemm.Kernel.load(ctx, .am_gemm_bf16_nax),
            .gemm_bf16_f32_nax = try gemm.Kernel.load(ctx, .am_gemm_bf16_f32_nax),
            .gemm_bf16_f32_nax_wide = try gemm.Kernel.load(ctx, .am_gemm_bf16_f32_nax_wide),
            .gemm_bf16_decode = try gemm.Kernel.load(ctx, .am_gemm_bf16_decode),
            .gemm_bf16_f32_decode = try gemm.Kernel.load(ctx, .am_gemm_bf16_f32_decode),
            .gemm_f16_nax = try gemm.Kernel.load(ctx, .am_gemm_f16_nax),
            .gemm_f32 = try gemm.Kernel.load(ctx, .am_gemm_f32),

            .embed_bf16_f32 = try ctx.getKernel("am_ace_embed_bf16_f32"),
            .rmsnorm_bf16 = try ctx.getKernel("am_ace_rmsnorm_bf16"),
            .f32_to_bf16 = try ctx.getKernel("am_ace_f32_to_bf16"),
            .add_bf16_to_f32 = try ctx.getKernel("am_ace_add_bf16_to_f32"),
            .swiglu_bf16 = try ctx.getKernel("am_ace_swiglu_bf16"),
            .loop_boundary_f32 = try ctx.getKernel("am_ace_loop_boundary_f32"),
            .gdn_conv1d_silu_bf16 = try ctx.getKernel("am_ace_gdn_conv1d_silu_bf16"),
            .gdn_conv_state_update = try ctx.getKernel("am_ace_gdn_conv_state_update"),
            .gdn_scan_bf16 = try ctx.getKernel("am_ace_gdn_scan_bf16"),
            .gdn_rmsnorm_gated_bf16 = try ctx.getKernel("am_ace_gdn_rmsnorm_gated_bf16"),
            .qknorm_rope_bf16 = try ctx.getKernel("am_ace_qknorm_rope_bf16"),
            .sdpa_gated_bf16 = try ctx.getKernel("am_ace_sdpa_gated_bf16"),
            .dit_refiner_bf16 = try ctx.getKernel("am_ace_dit_refiner_bf16"),
            .dit_copy_target_bf16 = try ctx.getKernel("am_ace_dit_copy_target_bf16"),
            .dit_assemble_seq_f32 = try ctx.getKernel("am_ace_dit_assemble_seq_f32"),
            .snake_f32 = try ctx.getKernel("am_ace_snake_f32"),
            .snake_f16 = try ctx.getKernel("am_ace_snake_f16"),
            .conv2d_nax_f16 = try ctx.getKernel("am_ace_conv2d_nax_f16"),
            .split_stereo_f16 = try ctx.getKernel("am_ace_split_stereo_f16"),
            .output_conv7x7_f32 = try ctx.getKernel("am_ace_output_conv7x7_f32"),
            .irfft4096_f32 = try ctx.getKernel("am_ace_irfft4096_f32"),
            .istft_ola_f32 = try ctx.getKernel("am_ace_istft_ola_f32"),

            .drafter_ctx_kv_bf16 = try ctx.getKernel("am_ace_drafter_ctx_kv_bf16"),
            .drafter_qknorm_rope_bf16 = try ctx.getKernel("am_ace_drafter_qknorm_rope_bf16"),
            .sdpa_gqa_split_bf16 = try ctx.getKernel("am_ace_sdpa_gqa_split_bf16"),
            .sdpa_gqa_reduce_bf16 = try ctx.getKernel("am_ace_sdpa_gqa_reduce_bf16"),
            .flash_attn_nax_bf16 = try ctx.getKernel("am_ace_flash_attn_nax_bf16"),
            .gemm_bf16_swiglu_2048 = try ctx.getKernel("am_ace_gemm_bf16_swiglu_2048"),
            .gemm_bf16_swiglu_1024 = try ctx.getKernel("am_ace_gemm_bf16_swiglu_1024"),
            .bf16_qkv_nax_2048 = try ctx.getKernel("am_ace_bf16_qkv_nax_2048"),
            .bf16_qkv_z_nax_2048 = try ctx.getKernel("am_ace_bf16_qkv_z_nax_2048"),
            .bf16_ab_f32 = try ctx.getKernel("am_ace_bf16_ab_f32"),
            .q8_linear_f32 = try ctx.getKernel("am_ace_q8_linear_f32"),
            .q8_linear_bf16 = try ctx.getKernel("am_ace_q8_linear_bf16"),
            .q8_split_bf16 = try ctx.getKernel("am_ace_q8_split_bf16"),
            .q8_gate_up_swiglu = try ctx.getKernel("am_ace_q8_gate_up_swiglu"),
            .q8_prepare = try ctx.getKernel("am_q8_prepare"),
            .q8_prefill_bf16 = try ctx.getKernel("am_q8_prefill_bf16"),
            .q8_prefill_f32 = try ctx.getKernel("am_gemm_f16_f32_nax"),
            .tap_copy_bf16 = try ctx.getKernel("am_ace_tap_copy_bf16"),
            .gdn_scan_verify_bf16 = try ctx.getKernel("am_ace_gdn_scan_verify_bf16"),
            .gdn_commit_verify = try ctx.getKernel("am_ace_gdn_commit_verify"),
            .dspark_markov_q8_add = try ctx.getKernel("am_ace_dspark_markov_q8_add"),
            .topk_stage1 = try ctx.getKernel("am_ace_topk_stage1"),
            .topk_stage2 = try ctx.getKernel("am_ace_topk_stage2"),
        };
    }

    pub fn linearBf16(
        self: *const Kernels,
        ctx: metal.MetalCtx,
        m: u32,
        n: u32,
        k: u32,
        a: metal.BufferSlice,
        b: metal.BufferSlice,
        c: metal.BufferSlice,
        bias_buf: ?metal.BufferSlice,
        f32_out: bool,
        add_residual: bool,
    ) !void {
        if (m == 0 or n == 0) return;
        const flags: u32 = if (add_residual) gemm.residual else 0;
        const kern = if (m <= 4)
            (if (f32_out) self.gemm_bf16_f32_decode else self.gemm_bf16_decode)
        else if (f32_out)
            (if (n >= 32768 and k == 2048) self.gemm_bf16_f32_nax_wide else self.gemm_bf16_f32_nax)
        else
            self.gemm_bf16_nax;
        try gemm.dispatch(ctx, kern, .{ .M = m, .N = n, .K = k, .flags = flags }, a, b, c, bias_buf);
    }

    pub fn linearQ8(
        self: *const Kernels,
        ctx: metal.MetalCtx,
        m: u32,
        n: u32,
        k: u32,
        a_bf16: metal.BufferSlice,
        w_quants: metal.BufferSlice,
        w_scales: metal.BufferSlice,
        c_out: metal.BufferSlice,
        f32_out: bool,
        add_residual: bool,
        f16_temp: ?metal.BufferSlice,
    ) void {
        if (m == 0 or n == 0) return;
        const flags: u32 = if (add_residual) gemm.residual else 0;
        if (m >= 32 and (n % 64) == 0) {
            if (f16_temp) |tmp| {
                const needed = (@as(usize, n) + m) * k * @sizeOf(f16);
                if (tmp.byte_len >= needed) {
                    const gp: gemm.Params = .{ .M = m, .N = n, .K = k, .flags = flags };
                    a_bf16.setOn(ctx, 0);
                    w_quants.setOn(ctx, 1);
                    tmp.setOn(ctx, 2);
                    w_scales.setOn(ctx, 3);
                    ctx.setBytes(std.mem.asBytes(&gp), 4);
                    ctx.dispatchThreadgroups(self.q8_prepare, .{ n + m, 1, 1 }, .{ 128, 1, 1 });

                    const a_f16: metal.BufferSlice = .{
                        .buf = tmp.buf,
                        .offset = tmp.offset + @as(usize, n) * k * @sizeOf(f16),
                        .byte_len = @as(usize, m) * k * @sizeOf(f16),
                    };
                    const b_f16: metal.BufferSlice = .{
                        .buf = tmp.buf,
                        .offset = tmp.offset,
                        .byte_len = @as(usize, n) * k * @sizeOf(f16),
                    };
                    a_f16.setOn(ctx, 0);
                    b_f16.setOn(ctx, 1);
                    c_out.setOn(ctx, 2);
                    c_out.setOn(ctx, 3);
                    ctx.setBytes(std.mem.asBytes(&gp), 4);
                    ctx.dispatchThreadgroups(
                        if (f32_out) self.q8_prefill_f32 else self.q8_prefill_bf16,
                        .{ (n + 63) / 64, (m + 63) / 64, 1 },
                        .{ 128, 1, 1 },
                    );
                    return;
                }
            }
        }
        const qp: abi.AMAceQ8LinearParams = .{
            .M = m,
            .N = n,
            .K = k,
            .flags = flags,
            .n0 = n,
            .n1 = 0,
        };
        a_bf16.setOn(ctx, 0);
        w_quants.setOn(ctx, 1);
        w_scales.setOn(ctx, 2);
        c_out.setOn(ctx, 3);
        ctx.setBytes(std.mem.asBytes(&qp), 4);
        ctx.dispatchThreadgroups(
            if (f32_out) self.q8_linear_f32 else self.q8_linear_bf16,
            .{ (n + 3) / 4, (m + 7) / 8, 1 },
            .{ 128, 1, 1 },
        );
    }

    pub fn splitQ8Bf16(
        self: *const Kernels,
        ctx: metal.MetalCtx,
        m: u32,
        n_total: u32,
        n0: u32,
        n1: u32,
        k: u32,
        a_bf16: metal.BufferSlice,
        w_quants: metal.BufferSlice,
        w_scales: metal.BufferSlice,
        out0: metal.BufferSlice,
        out1: metal.BufferSlice,
        out2: metal.BufferSlice,
    ) void {
        if (m == 0 or n_total == 0) return;
        const qp: abi.AMAceQ8LinearParams = .{
            .M = m,
            .N = n_total,
            .K = k,
            .flags = 0,
            .n0 = n0,
            .n1 = n1,
        };
        a_bf16.setOn(ctx, 0);
        w_quants.setOn(ctx, 1);
        w_scales.setOn(ctx, 2);
        out0.setOn(ctx, 3);
        out1.setOn(ctx, 4);
        out2.setOn(ctx, 5);
        ctx.setBytes(std.mem.asBytes(&qp), 6);
        ctx.dispatchThreadgroups(self.q8_split_bf16, .{ (n_total + 3) / 4, (m + 7) / 8, 1 }, .{ 128, 1, 1 });
    }

    pub fn gateUpSwigluQ8(
        self: *const Kernels,
        ctx: metal.MetalCtx,
        m: u32,
        ff_dim: u32,
        k: u32,
        a_bf16: metal.BufferSlice,
        g_quants: metal.BufferSlice,
        g_scales: metal.BufferSlice,
        u_quants: metal.BufferSlice,
        u_scales: metal.BufferSlice,
        out_bf16: metal.BufferSlice,
    ) void {
        if (m == 0 or ff_dim == 0) return;
        const qp: abi.AMAceQ8LinearParams = .{
            .M = m,
            .N = ff_dim,
            .K = k,
            .flags = 0,
            .n0 = ff_dim,
            .n1 = 0,
        };
        a_bf16.setOn(ctx, 0);
        g_quants.setOn(ctx, 1);
        g_scales.setOn(ctx, 2);
        u_quants.setOn(ctx, 3);
        u_scales.setOn(ctx, 4);
        out_bf16.setOn(ctx, 5);
        ctx.setBytes(std.mem.asBytes(&qp), 6);
        ctx.dispatchThreadgroups(self.q8_gate_up_swiglu, .{ (ff_dim + 3) / 4, (m + 7) / 8, 1 }, .{ 128, 1, 1 });
    }

    /// Dispatches GQA-4 Split-KV Flash-Decoding for `n_tokens <= 8` or Metal 4.0 NAX FlashAttention-2 for `n_tokens > 8`.
    pub fn sdpaGqa(
        self: *const Kernels,
        ctx: metal.MetalCtx,
        q_in: metal.BufferSlice,
        k_cache: metal.BufferSlice,
        v_cache: metal.BufferSlice,
        gate_in: metal.BufferSlice,
        attn_out: metal.BufferSlice,
        split_acc: metal.BufferSlice,
        split_ml: metal.BufferSlice,
        n_tokens: u32,
        kv_len: u32,
        pos_offset: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        causal: bool,
        has_gate: bool,
    ) void {
        if (n_tokens == 0) return;
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

        if (n_tokens > 8 and head_dim == 256) {
            const p: abi.AMAceSdpaSplitParams = .{
                .n_tokens = n_tokens,
                .kv_len = kv_len,
                .pos_offset = pos_offset,
                .n_heads = n_heads,
                .n_kv_heads = n_kv_heads,
                .head_dim = head_dim,
                .causal = @intFromBool(causal),
                .has_gate = @intFromBool(has_gate),
                .num_splits = 1,
                .split_kv = kv_len,
                .scale = scale,
                .pad0 = 0,
            };
            q_in.setOn(ctx, 0);
            k_cache.setOn(ctx, 1);
            v_cache.setOn(ctx, 2);
            gate_in.setOn(ctx, 3);
            attn_out.setOn(ctx, 4);
            ctx.setBytes(std.mem.asBytes(&p), 5);
            ctx.dispatchThreadgroups(self.flash_attn_nax_bf16, .{ (n_tokens + 31) / 32, n_heads, 1 }, .{ 64, 1, 1 });
            return;
        }

        if (n_heads == 8 and n_kv_heads == 2 and head_dim == 256) {
            const max_splits: u32 = abi.AM_ACE_MAX_SPLITS;
            const target_split_kv: u32 = 128;
            const raw_splits: u32 = if (kv_len <= target_split_kv) 1 else (kv_len + target_split_kv - 1) / target_split_kv;
            const num_splits: u32 = @min(raw_splits, max_splits);
            const split_kv: u32 = if (num_splits <= 1) @max(kv_len, 1) else (kv_len + num_splits - 1) / num_splits;

            const p: abi.AMAceSdpaSplitParams = .{
                .n_tokens = n_tokens,
                .kv_len = kv_len,
                .pos_offset = pos_offset,
                .n_heads = n_heads,
                .n_kv_heads = n_kv_heads,
                .head_dim = head_dim,
                .causal = @intFromBool(causal),
                .has_gate = @intFromBool(has_gate),
                .num_splits = num_splits,
                .split_kv = split_kv,
                .scale = scale,
                .pad0 = 0,
            };
            q_in.setOn(ctx, 0);
            k_cache.setOn(ctx, 1);
            v_cache.setOn(ctx, 2);
            gate_in.setOn(ctx, 3);
            attn_out.setOn(ctx, 4);
            split_acc.setOn(ctx, 5);
            split_ml.setOn(ctx, 6);
            ctx.setBytes(std.mem.asBytes(&p), 7);
            ctx.dispatchThreadgroups(self.sdpa_gqa_split_bf16, .{ n_kv_heads, n_tokens, num_splits }, .{ 128, 1, 1 });

            if (num_splits > 1) {
                split_acc.setOn(ctx, 0);
                split_ml.setOn(ctx, 1);
                gate_in.setOn(ctx, 2);
                attn_out.setOn(ctx, 3);
                ctx.setBytes(std.mem.asBytes(&p), 4);
                ctx.dispatchThreadgroups(self.sdpa_gqa_reduce_bf16, .{ n_heads, n_tokens, 1 }, .{ 32, 1, 1 });
            }
            return;
        }

        // Fallback for synthetic test shapes
        q_in.setOn(ctx, 0);
        k_cache.setOn(ctx, 1);
        v_cache.setOn(ctx, 2);
        gate_in.setOn(ctx, 3);
        attn_out.setOn(ctx, 4);
        const sp: abi.AMAceSdpaParams = .{
            .n_tokens = n_tokens,
            .kv_len = kv_len,
            .pos_offset = pos_offset,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .causal = @intFromBool(causal),
            .scale = scale,
        };
        ctx.setBytes(std.mem.asBytes(&sp), 5);
        ctx.dispatchThreadgroups(self.sdpa_gated_bf16, .{ n_heads, n_tokens, 1 }, .{ 128, 1, 1 });
    }
};

/// 256-byte-aligned GPU shared buffer builder backed by one `MetalBuf`.
pub const ArenaBuilder = struct {
    pub const Span = struct {
        offset: usize,
        byte_len: usize,

        pub fn slice(self: Span, buf: *metal.MetalBuf) metal.BufferSlice {
            return .{ .buf = buf, .offset = self.offset, .byte_len = self.byte_len };
        }
    };

    cursor: usize = 0,

    pub fn reserve(self: *ArenaBuilder, byte_len: usize) Span {
        const aligned = std.mem.alignForward(usize, self.cursor, 256);
        self.cursor = aligned + @max(byte_len, 4);
        return .{ .offset = aligned, .byte_len = byte_len };
    }

    pub fn reserveTyped(self: *ArenaBuilder, comptime T: type, count: usize) Span {
        return self.reserve(count * @sizeOf(T));
    }

    pub fn alloc(self: ArenaBuilder, ctx: metal.MetalCtx) !metal.MetalBuf {
        const buf = try self.allocUninitialized(ctx);
        @memset(buf.bytes(), 0);
        return buf;
    }

    /// For weights whose entire readable payload is written before the first dispatch.
    pub fn allocUninitialized(self: ArenaBuilder, ctx: metal.MetalCtx) !metal.MetalBuf {
        return ctx.allocShared(std.mem.alignForward(usize, @max(self.cursor, 256), 4096));
    }
};

pub fn checkTensor(file: *const st.File, name: []const u8, expected_dtype: st.DType, expected_shape: []const usize) !st.Tensor {
    const t = file.tensors.get(name) orelse return error.MissingAceMusicTensor;
    if (t.dtype != expected_dtype) return error.InvalidAceMusicDtype;
    if (!std.mem.eql(usize, t.shape, expected_shape)) return error.InvalidAceMusicShape;
    return t;
}

// dispatch_apply_f joins all iterations before returning. Keep the mapped source
// and the destination borrowed for that call only. A null queue selects the
// system's concurrent queue at the caller's QoS.
extern "c" fn dispatch_apply_f(usize, ?*anyopaque, *anyopaque, *const fn (*anyopaque, usize) callconv(.c) void) void;

pub fn parallelFor(count: usize, context: anytype, comptime run: fn (@TypeOf(context), usize) void) void {
    const T = @TypeOf(context);
    var args = context;
    const Worker = struct {
        fn invoke(raw: *anyopaque, i: usize) callconv(.c) void {
            const ptr: *const T = @ptrCast(@alignCast(raw));
            run(ptr.*, i);
        }
    };
    dispatch_apply_f(count, null, &args, Worker.invoke);
}

pub fn copyTensor(dst_buf: *metal.MetalBuf, span: ArenaBuilder.Span, tensor: st.Tensor) void {
    @memcpy(dst_buf.bytes()[span.offset..][0..span.byte_len], tensor.bytes);
}

/// The OS maps the whole final page. Metal requires a page-multiple length,
/// while individual tensor spans must remain within the actual file.
pub fn wrapWeights(ctx: metal.MetalCtx, file: *const st.File) !metal.MetalBuf {
    const end = std.mem.alignForward(usize, file.mapping.len, std.heap.pageSize());
    return ctx.wrapNoCopy(@constCast(file.mapping.ptr[0..end]));
}

pub fn weightSpan(file: *const st.File, tensor: st.Tensor) ArenaBuilder.Span {
    return .{
        .offset = @intFromPtr(tensor.bytes.ptr) - @intFromPtr(file.mapping.ptr),
        .byte_len = tensor.bytes.len,
    };
}

// PyTorch / MLX compatible float32 erfinv rational approximation + 2 Newton steps.
extern "c" fn erff(f32) f32;

pub fn erfinvF32(y: f32) f32 {
    const a = [4]f32{ 0.886226899, -1.645349621, 0.914624893, -0.140543331 };
    const b = [4]f32{ -2.118377725, 1.442710462, -0.329097515, 0.012229801 };
    const c = [4]f32{ -1.970840454, -1.624906493, 3.429567803, 1.641345311 };
    const d = [2]f32{ 3.543889200, 1.637067800 };

    const size = @abs(y);
    var x: f32 = 0;
    if (size <= 0.7) {
        const z = y * y;
        const num = ((a[3] * z + a[2]) * z + a[1]) * z + a[0];
        const dem = (((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + 1.0;
        x = y * num / dem;
    } else {
        const z = @sqrt(-@log((1.0 - size) / 2.0));
        const num = ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
        const dem = (d[1] * z + d[0]) * z + 1.0;
        x = std.math.copysign(num, y) / dem;
    }
    const slope: f32 = @floatCast(2.0 / @sqrt(std.math.pi));
    x = x - (erff(x) - y) / (slope * @exp(-x * x));
    x = x - (erff(x) - y) / (slope * @exp(-x * x));
    return x;
}

/// Exact MLX Threefry2x32-20 split-counter normal noise (`mx.random.normal(shape, key=mx.random.key(seed))`).
/// `out.len` must be even.
pub fn mlxSeededNormal(out: []f32, seed: u64) void {
    std.debug.assert(out.len % 2 == 0);
    const half = out.len / 2;
    normalRange(out[0..half], out[half..], seed, 0, @intCast(half));
}

// The two halves share a counter pair. Splitting into independent sub-shapes
// would change the second counter and hence every sample.
fn normalRange(lo: []f32, hi: []f32, seed: u64, start: u32, half: u32) void {
    const key_hi: u32 = @truncate(seed >> 32);
    const key_lo: u32 = @truncate(seed);
    const keys = [3]u32{ key_hi, key_lo, key_hi ^ key_lo ^ 0x1bd11bda };
    const rotations = [2][4]u5{
        .{ 13, 15, 26, 6 },
        .{ 17, 29, 16, 24 },
    };
    const upper = std.math.nextAfter(f32, 1.0, 0.0);
    const root_two: f32 = @floatCast(@sqrt(2.0));

    var i: u32 = 0;
    while (i < lo.len) : (i += 1) {
        var pair = [2]u32{ start +% i +% key_hi, (half +% start +% i) +% key_lo };
        for (0..5) |block| {
            for (rotations[block % 2]) |shift| {
                pair[0] +%= pair[1];
                pair[1] = pair[0] ^ std.math.rotl(u32, pair[1], shift);
            }
            pair[0] +%= keys[(block + 1) % 3];
            pair[1] +%= keys[(block + 2) % 3] +% @as(u32, @intCast(block + 1));
        }
        inline for (0..2) |side| {
            var uniform: f32 = @as(f32, @floatFromInt(pair[side])) * 0x1p-32;
            uniform = @min(uniform, upper);
            uniform = uniform * 2.0 - upper;
            (if (side == 0) lo else hi)[i] = erfinvF32(uniform) * root_two;
        }
    }
}

const NormalPack = struct {
    dst: []align(1) u16,
    seed: u64,
    scale: f32,
    const block = 2048;

    fn run(self: NormalPack, i: usize) void {
        var tmp: [2 * block]f32 = undefined;
        const half = self.dst.len / 2;
        const start = i * block;
        const len = @min(block, half - start);
        normalRange(tmp[0..len], tmp[block..][0..len], self.seed, @intCast(start), @intCast(half));
        inline for (0..2) |side| {
            const dst = self.dst[side * half + start ..][0..len];
            for (tmp[side * block ..][0..len], dst) |v, *d| {
                d.* = gemm.bf16Bits(gemm.bf16Float(gemm.bf16Bits(v)) * self.scale);
            }
        }
    }
};

/// Preserve both BF16 rounding points while packing the loop state directly.
pub fn mlxSeededNormalScaledBf16(out: []align(1) u16, seed: u64, scale: f32) void {
    std.debug.assert(out.len % 2 == 0);
    const job = NormalPack{ .dst = out, .seed = seed, .scale = gemm.bf16Float(gemm.bf16Bits(scale)) };
    parallelFor((out.len / 2 + NormalPack.block - 1) / NormalPack.block, job, NormalPack.run);
}
