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
