//! Offset- & alignment-validated Metal 4.0 NAX GEMM and decode GEMV dispatcher.
const std = @import("std");
const metal = @import("metal.zig");
const abi = @import("kiln_abi");

pub const Params = abi.KilnGemmParams;
pub const I8QuantParams = abi.KilnI8QuantParams;
pub const flag_bias: u32 = abi.KILN_GEMM_BIAS;
pub const flag_bias_f32: u32 = abi.KILN_GEMM_BIAS_F32;
pub const flag_residual: u32 = abi.KILN_GEMM_RESIDUAL;

pub const I8Variant = enum {
    kiln_gemm_i8_bf16_nax,
    kiln_gemm_i8_f32_nax,

    pub fn outputByteSize(self: I8Variant) usize {
        return switch (self) {
            .kiln_gemm_i8_bf16_nax => @sizeOf(u16),
            .kiln_gemm_i8_f32_nax => @sizeOf(f32),
        };
    }
};

pub const I8Kernel = struct {
    id: metal.KernelId,
    variant: I8Variant,

    pub fn load(ctx: metal.MetalCtx, variant: I8Variant) !I8Kernel {
        const id = try ctx.getKernel(@tagName(variant));
        const info = try ctx.pipelineInfo(id);
        try info.checkGate(128, 32768);
        return .{ .id = id, .variant = variant };
    }
};

pub const Variant = enum {
    kiln_gemm_f16_nax,
    kiln_gemm_f16_nax_short,
    kiln_gemm_f16_nax_residual,
    kiln_gemm_f16_f32_nax,
    kiln_gemm_f32_nax,
    kiln_gemm_bf16_nax,
    kiln_gemm_bf16_f32_nax,
    kiln_gemm_bf16_f32_nax_wide,
    kiln_gemm_bf16_decode,
    kiln_gemm_bf16_f32_decode,

    pub fn isBf16(self: Variant) bool {
        return switch (self) {
            .kiln_gemm_bf16_nax,
            .kiln_gemm_bf16_f32_nax,
            .kiln_gemm_bf16_f32_nax_wide,
            .kiln_gemm_bf16_decode,
            .kiln_gemm_bf16_f32_decode,
            => true,
            else => false,
        };
    }

    pub fn isDecode(self: Variant) bool {
        return self == .kiln_gemm_bf16_decode or self == .kiln_gemm_bf16_f32_decode;
    }

    pub fn inputByteSize(self: Variant) usize {
        return if (self == .kiln_gemm_f32_nax) @sizeOf(f32) else @sizeOf(u16);
    }

    pub fn outputByteSize(self: Variant) usize {
        return switch (self) {
            .kiln_gemm_f16_f32_nax,
            .kiln_gemm_f32_nax,
            .kiln_gemm_bf16_f32_nax,
            .kiln_gemm_bf16_f32_nax_wide,
            .kiln_gemm_bf16_f32_decode,
            => @sizeOf(f32),
            else => self.inputByteSize(),
        };
    }
};

pub const Kernel = struct {
    id: metal.KernelId,
    variant: Variant,

    pub fn load(ctx: metal.MetalCtx, variant: Variant) !Kernel {
        const id = try ctx.getKernel(@tagName(variant));
        const info = try ctx.pipelineInfo(id);
        try info.checkGate(128, 32768);
        return .{ .id = id, .variant = variant };
    }
};

fn spanBytes(rows: u32, cols: u32, elem_bytes: usize) !usize {
    const elems = try std.math.mul(usize, rows, cols);
    return std.math.mul(usize, elems, elem_bytes);
}

fn validateSlice(slice: metal.BufferSlice, required: usize, alignment: usize) !void {
    if (slice.offset % alignment != 0) return error.MisalignedGemmSlice;
    if (!slice.inBounds() or required > slice.byte_len or slice.offset == slice.buf.len()) {
        return error.GemmSliceOutOfBounds;
    }
}

/// Encodes C[M, N] = A[M, K] * B[N, K]^T (+ bias + residual) into the caller's active command buffer.
pub fn dispatch(
    ctx: metal.MetalCtx,
    kernel: Kernel,
    p: Params,
    a: metal.BufferSlice,
    b: metal.BufferSlice,
    c: metal.BufferSlice,
    bias_buf: ?metal.BufferSlice,
) !void {
    if (p.flags & ~(flag_bias | flag_bias_f32 | flag_residual) != 0) return error.InvalidGemmFlags;
    if (bias_buf == null and (p.flags & (flag_bias | flag_bias_f32)) != 0) return error.MissingGemmBias;

    const max_extent = std.math.maxInt(i32);
    if (p.M > max_extent or p.N > max_extent or p.K > max_extent) return error.InvalidGemmShape;

    const is_decode = kernel.variant.isDecode();
    if (is_decode and (p.M > 4 or (p.K % 8) != 0)) return error.InvalidGemmShape;

    const min_align: usize = if (is_decode) 8 else if (kernel.variant.isBf16()) 2 else 4;
    const in_bytes = kernel.variant.inputByteSize();
    const out_bytes = kernel.variant.outputByteSize();

    try validateSlice(a, try spanBytes(p.M, p.K, in_bytes), @max(min_align, in_bytes));
    try validateSlice(b, try spanBytes(p.N, p.K, in_bytes), @max(min_align, in_bytes));
    try validateSlice(c, try spanBytes(p.M, p.N, out_bytes), @max(4, out_bytes));

    var params = p;
    if (bias_buf) |slice| {
        const bias_bytes = if ((p.flags & flag_bias_f32) != 0) @sizeOf(f32) else in_bytes;
        try validateSlice(slice, try spanBytes(1, p.N, bias_bytes), bias_bytes);
        params.flags |= flag_bias;
    }
    if (p.M == 0 or p.N == 0) return;

    a.setOn(ctx, 0);
    b.setOn(ctx, 1);
    c.setOn(ctx, 2);
    (bias_buf orelse a).setOn(ctx, 3);
    ctx.setParams(Params, &params, 4);

    if (is_decode) {
        const cols: u32 = abi.KILN_GEMM_DECODE_COLS;
        ctx.dispatchThreadgroups(
            kernel.id,
            .{ std.math.divCeil(u32, p.N, cols) catch unreachable, 1, 1 },
            .{ cols * 32, 1, 1 },
        );
        return;
    }
    const tile_n: u32 = if (kernel.variant == .kiln_gemm_bf16_f32_nax_wide) 128 else 64;
    const tile_m: u32 = if (kernel.variant == .kiln_gemm_f16_nax_short) 32 else 64;
    ctx.dispatchThreadgroups(
        kernel.id,
        .{
            std.math.divCeil(u32, p.N, tile_n) catch unreachable,
            std.math.divCeil(u32, p.M, tile_m) catch unreachable,
            1,
        },
        .{ 128, 1, 1 },
    );
}

/// Encodes C[M, N] = float(A_i8[M, K] * B_i8[N, K]^T) * (a_scale[M] * b_scale[N]) (+ bias + residual).
pub fn dispatchI8(
    ctx: metal.MetalCtx,
    kernel: I8Kernel,
    p: Params,
    a: metal.BufferSlice,
    b: metal.BufferSlice,
    a_scale: metal.BufferSlice,
    b_scale: metal.BufferSlice,
    c: metal.BufferSlice,
    bias_buf: ?metal.BufferSlice,
) !void {
    if (p.flags & ~(flag_bias | flag_bias_f32 | flag_residual) != 0) return error.InvalidGemmFlags;
    if (bias_buf == null and (p.flags & (flag_bias | flag_bias_f32)) != 0) return error.MissingGemmBias;

    const max_extent = std.math.maxInt(i32);
    if (p.M > max_extent or p.N > max_extent or p.K > max_extent) return error.InvalidGemmShape;

    const out_bytes = kernel.variant.outputByteSize();
    try validateSlice(a, try spanBytes(p.M, p.K, 1), 4);
    try validateSlice(b, try spanBytes(p.N, p.K, 1), 4);
    try validateSlice(a_scale, try spanBytes(1, p.M, @sizeOf(f32)), @sizeOf(f32));
    try validateSlice(b_scale, try spanBytes(1, p.N, @sizeOf(f32)), @sizeOf(f32));
    try validateSlice(c, try spanBytes(p.M, p.N, out_bytes), @max(4, out_bytes));

    var params = p;
    if (bias_buf) |slice| {
        const bias_bytes = if ((p.flags & flag_bias_f32) != 0) @sizeOf(f32) else out_bytes;
        try validateSlice(slice, try spanBytes(1, p.N, bias_bytes), bias_bytes);
        params.flags |= flag_bias;
    }
    if (p.M == 0 or p.N == 0) return;

    a.setOn(ctx, 0);
    b.setOn(ctx, 1);
    a_scale.setOn(ctx, 2);
    b_scale.setOn(ctx, 3);
    c.setOn(ctx, 4);
    (bias_buf orelse a).setOn(ctx, 5);
    ctx.setParams(Params, &params, 6);

    ctx.dispatchThreadgroups(
        kernel.id,
        .{
            std.math.divCeil(u32, p.N, 64) catch unreachable,
            std.math.divCeil(u32, p.M, 64) catch unreachable,
            1,
        },
        .{ 128, 1, 1 },
    );
}

pub fn tflops(M: u32, N: u32, K: u32, gpu_ms: f64) f64 {
    return 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) *
        @as(f64, @floatFromInt(K)) / (gpu_ms * 1e9);
}

/// IEEE-754 round-to-nearest-even FP32 -> BF16 conversion.
pub inline fn f32ToBf16(value: f32) u16 {
    const bits: u32 = @bitCast(value);
    if ((bits & 0x7fffffff) > 0x7f800000) return @as(u16, @truncate(bits >> 16)) | 0x0040;
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

pub inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}
