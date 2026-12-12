//! ACE-Music-V1-Flash Metal 4.0 (NAX) Spectral Audio Decoder + 4096-pt Periodic-Hann iSTFT.
//! Decodes 25 Hz `[frames, 128]` latents directly into 48 kHz planar stereo `[2, frames * 1920]` FP32 PCM
//! in a single `MTLCommandBuffer` per 128-frame chunk (zero CPU<->GPU mid-chunk round-trips).
const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("../metal.zig");
const gemm = @import("../gemm.zig");
const st = @import("../safetensors.zig");
const abi = @import("kernel_abi");
const common = @import("common.zig");

const Span = common.ArenaBuilder.Span;

const DecoderConfigJson = struct {
    width: u32 = 128,
    latent_channels: u32 = 128,
    fft_size: u32 = 4096,
    hop_size: u32 = 480,
    samples_per_latent: u32 = 1920,
    chunk_frames: u32 = 128,
    chunk_overlap: u32 = 32,
};

const PhaseGroup = struct {
    weight: Span, // [sub_kh * sub_kw * c_mid, group_out] FP16
    sub_kh: u32,
    sub_kw: u32,
    low_h: u32,
    low_w: u32,
    group_out: u32,
    col_offset: u32,
};

const BlockPlan = struct {
    stride_t: u32,
    stride_f: u32,
    in_bins: u32,
    c_in: u32,
    c_mid: u32,
    c_out: u32,
    alpha: Span, // [in_bins] FP32
    inv_beta: Span, // [in_bins] FP32
    proj_w: Span, // [c_out, c_in] FP16
    merged_bias: Span, // [c_out] FP32 (`projection.bias + transposed_conv.bias`)
    conv1_w: Span, // [9 * c_in, c_mid] FP16
    conv1_b: Span, // [c_mid] FP32
    groups: [4]PhaseGroup = undefined,
    num_groups: usize = 0,
};

const AxisGroup = struct {
    low: u32,
    sub_k: u32,
    phase_start: u32,
    num_phases: u32,
    taps: [2][3]usize = undefined,
};

fn buildAxisGroups(kernel: u32, stride: u32, out: *[2]AxisGroup) !usize {
    if (stride == 1) {
        if (kernel != 3) return error.UnsupportedDecoderKernel;
        out[0] = .{
            .low = 1,
            .sub_k = 3,
            .phase_start = 0,
            .num_phases = 1,
        };
        out[0].taps[0] = .{ 2, 1, 0 };
        return 1;
    }
    if (stride == 2) {
        if (kernel != 4) return error.UnsupportedDecoderKernel;
        out[0] = .{ .low = 1, .sub_k = 2, .phase_start = 0, .num_phases = 1 };
        out[0].taps[0] = .{ 3, 1, 0 };
        out[1] = .{ .low = 0, .sub_k = 2, .phase_start = 1, .num_phases = 1 };
        out[1].taps[0] = .{ 2, 0, 0 };
        return 2;
    }
    if (stride == 4) {
        if (kernel != 8) return error.UnsupportedDecoderKernel;
        out[0] = .{ .low = 1, .sub_k = 2, .phase_start = 0, .num_phases = 2 };
        out[0].taps[0] = .{ 6, 2, 0 };
        out[0].taps[1] = .{ 7, 3, 0 };
        out[1] = .{ .low = 0, .sub_k = 2, .phase_start = 2, .num_phases = 2 };
        out[1].taps[0] = .{ 4, 0, 0 };
        out[1].taps[1] = .{ 5, 1, 0 };
        return 2;
    }
    return error.UnsupportedDecoderStride;
}

const block_names = [8][]const u8{
    "pre_split_block",
    "decoder_stream.0",
    "decoder_stream.1",
    "decoder_stream.2",
    "decoder_stream.3",
    "decoder_stream.4",
    "decoder_stream.5",
    "decoder_stream.6",
};

const block_strides = [8][2]u32{
    .{ 1, 1 },
    .{ 2, 2 },
    .{ 2, 2 },
    .{ 1, 2 },
    .{ 1, 2 },
    .{ 1, 4 },
    .{ 1, 2 },
    .{ 1, 2 },
};

pub const Engine = struct {
    allocator: Allocator,
    cfg: DecoderConfigJson,

    // Bottleneck weights
    bn_act1_alpha: Span,
    bn_act1_ibeta: Span,
    bn_conv1_w: Span,
    bn_conv1_b: Span,
    bn_act2_alpha: Span,
    bn_act2_ibeta: Span,
    bn_conv2_w: Span,
    bn_conv2_b: Span,
    bn_sc_w: Span,
    bn_sc_b: Span,

    blocks: [8]BlockPlan,

    // Output 7x7 conv + iSTFT window + zeros
    out_conv_w: Span, // [2, 7, 7, 128] FP32
    out_conv_b: Span, // [2] FP32
    hann_win: Span, // [4096] FP32
    zeros_f16: Span, // [4096] FP16

    weights_buf: metal.MetalBuf,
    scratch_buf: metal.MetalBuf,

    // Scratch spans (sized for `chunk_frames = 128`)
    lat_f16: Span, // [128, 128] FP16
    bn_s1_f16: Span, // [128, 128] FP16
    bn_h_f16: Span, // [128, 8192] FP16
    bn_s2_f16: Span, // [128, 8192] FP16
    left_init: Span, // [128, 8, 1024] FP16
    right_init: Span, // [128, 8, 1024] FP16
    map_a: Span, // ping-pong FP16 map A
    map_b: Span, // ping-pong FP16 map B
    map_sc: Span, // shortcut FP16 map
    map_mid: Span, // post-conv1 FP16 map
    spectrum_f32: Span, // [2, 512, 2048, 2] FP32
    irfft_f32: Span, // [2, 512, 4096] FP32
    chunk_pcm: Span, // [2, 128 * 1920] FP32

    pub fn load(allocator: Allocator, io: std.Io, ctx: metal.MetalCtx, model_root: []const u8) !*Engine {
        const dec_dir = try std.fs.path.join(allocator, &.{ model_root, "decoder" });
        defer allocator.free(dec_dir);

        const cfg_path = try std.fs.path.join(allocator, &.{ dec_dir, "config.json" });
        defer allocator.free(cfg_path);
        const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(64 << 10));
        defer allocator.free(cfg_bytes);
        const parsed_cfg = try std.json.parseFromSlice(DecoderConfigJson, allocator, cfg_bytes, .{ .ignore_unknown_fields = true });
        defer parsed_cfg.deinit();
        const cfg = parsed_cfg.value;

        if (cfg.latent_channels != 128 or cfg.fft_size != 4096 or cfg.hop_size != 480 or cfg.samples_per_latent != 1920)
            return error.UnsupportedDecoderConfig;

        const st_path = try std.fs.path.join(allocator, &.{ dec_dir, "weights.safetensors" });
        defer allocator.free(st_path);
        var file = try st.File.open(allocator, st_path);
        defer file.deinit();

        const bn_dim: usize = 64 * @as(usize, cfg.width); // 8192
        const init_c: usize = 8 * @as(usize, cfg.width); // 1024

        _ = try common.checkTensor(&file, "bottleneck_block.act.alpha", .F32, &.{128});
        _ = try common.checkTensor(&file, "bottleneck_block.act.inverse_beta", .F32, &.{128});
        _ = try common.checkTensor(&file, "bottleneck_block.conv1.weight", .F32, &.{ bn_dim, 128 });
        _ = try common.checkTensor(&file, "bottleneck_block.conv1.bias", .F32, &.{bn_dim});
        _ = try common.checkTensor(&file, "bottleneck_block.act2.alpha", .F32, &.{bn_dim});
        _ = try common.checkTensor(&file, "bottleneck_block.act2.inverse_beta", .F32, &.{bn_dim});
        _ = try common.checkTensor(&file, "bottleneck_block.conv2.weight", .F32, &.{ bn_dim, bn_dim });
        _ = try common.checkTensor(&file, "bottleneck_block.conv2.bias", .F32, &.{bn_dim});
        _ = try common.checkTensor(&file, "bottleneck_block.shortcut.weight", .F32, &.{ bn_dim, 128 });
        _ = try common.checkTensor(&file, "bottleneck_block.shortcut.bias", .F32, &.{bn_dim});
        _ = try common.checkTensor(&file, "output_conv.weight", .F32, &.{ 2, 7, 7, 128 });
        _ = try common.checkTensor(&file, "output_conv.bias", .F32, &.{2});

        var wb: common.ArenaBuilder = .{};
        const bn_act1_alpha = wb.reserveTyped(f32, 128);
        const bn_act1_ibeta = wb.reserveTyped(f32, 128);
        const bn_conv1_w = wb.reserveTyped(f16, bn_dim * 128);
        const bn_conv1_b = wb.reserveTyped(f32, bn_dim);
        const bn_act2_alpha = wb.reserveTyped(f32, bn_dim);
        const bn_act2_ibeta = wb.reserveTyped(f32, bn_dim);
        const bn_conv2_w = wb.reserveTyped(f16, bn_dim * bn_dim);
        const bn_conv2_b = wb.reserveTyped(f32, bn_dim);
        const bn_sc_w = wb.reserveTyped(f16, bn_dim * 128);
        const bn_sc_b = wb.reserveTyped(f32, bn_dim);

        var blocks: [8]BlockPlan = undefined;
        var cur_t: usize = cfg.chunk_frames;
        var cur_f: usize = 8;
        var cur_c: usize = init_c;
        var max_map_halfs: usize = cur_t * cur_f * cur_c;
        var max_sc_halfs: usize = 0;
        var max_mid_halfs: usize = 0;

        var key_buf: [128]u8 = undefined;
        for (0..8) |bi| {
            const bname = block_names[bi];
            const st_t = block_strides[bi][0];
            const st_f = block_strides[bi][1];

            const alpha_t = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "{s}.act.alpha", .{bname}), .F32, &.{cur_f});
            _ = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "{s}.act.inverse_beta", .{bname}), .F32, &.{cur_f});

            const c1_t = file.tensors.get(try std.fmt.bufPrint(&key_buf, "{s}.conv1.weight", .{bname})) orelse return error.MissingAceMusicTensor;
            if (c1_t.dtype != .F32 or c1_t.shape.len != 4 or c1_t.shape[1] != 3 or c1_t.shape[2] != 3 or c1_t.shape[3] != cur_c)
                return error.InvalidAceMusicShape;
            const c_mid = c1_t.shape[0];
            _ = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "{s}.conv1.bias", .{bname}), .F32, &.{c_mid});

            const tc_t = file.tensors.get(try std.fmt.bufPrint(&key_buf, "{s}.transposed_conv.weight", .{bname})) orelse return error.MissingAceMusicTensor;
            if (tc_t.dtype != .F32 or tc_t.shape.len != 4 or tc_t.shape[3] != c_mid)
                return error.InvalidAceMusicShape;
            const c_out = tc_t.shape[0];
            const kt: u32 = @intCast(tc_t.shape[1]);
            const kf: u32 = @intCast(tc_t.shape[2]);

            if (cur_c % 32 != 0 or c_mid % 32 != 0 or c_out % 32 != 0)
                return error.UnsupportedDecoderChannels;

            _ = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "{s}.transposed_conv.bias", .{bname}), .F32, &.{c_out});
            _ = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "{s}.projection.weight", .{bname}), .F32, &.{ c_out, cur_c });
            _ = try common.checkTensor(&file, try std.fmt.bufPrint(&key_buf, "{s}.projection.bias", .{bname}), .F32, &.{c_out});

            var bp: BlockPlan = .{
                .stride_t = st_t,
                .stride_f = st_f,
                .in_bins = @intCast(cur_f),
                .c_in = @intCast(cur_c),
                .c_mid = @intCast(c_mid),
                .c_out = @intCast(c_out),
                .alpha = wb.reserve(alpha_t.bytes.len),
                .inv_beta = wb.reserve(alpha_t.bytes.len),
                .proj_w = wb.reserveTyped(f16, c_out * cur_c),
                .merged_bias = wb.reserveTyped(f32, c_out),
                .conv1_w = wb.reserveTyped(f16, 9 * cur_c * c_mid),
                .conv1_b = wb.reserveTyped(f32, c_mid),
            };

            var hg_buf: [2]AxisGroup = undefined;
            var wg_buf: [2]AxisGroup = undefined;
            const n_hg = try buildAxisGroups(kt, st_t, &hg_buf);
            const n_wg = try buildAxisGroups(kf, st_f, &wg_buf);
            for (hg_buf[0..n_hg]) |hg| {
                for (wg_buf[0..n_wg]) |wg| {
                    const group_out: u32 = wg.num_phases * @as(u32, @intCast(c_out));
                    const first_phase: u32 = hg.phase_start * st_f + wg.phase_start;
                    bp.groups[bp.num_groups] = .{
                        .weight = wb.reserveTyped(f16, @as(usize, hg.sub_k) * wg.sub_k * c_mid * group_out),
                        .sub_kh = hg.sub_k,
                        .sub_kw = wg.sub_k,
                        .low_h = hg.low,
                        .low_w = wg.low,
                        .group_out = group_out,
                        .col_offset = first_phase * @as(u32, @intCast(c_out)),
                    };
                    bp.num_groups += 1;
                }
            }
            blocks[bi] = bp;

            const in_pos = cur_t * cur_f;
            max_map_halfs = @max(max_map_halfs, in_pos * cur_c);
            max_map_halfs = @max(max_map_halfs, in_pos * c_mid);
            max_sc_halfs = @max(max_sc_halfs, in_pos * c_out);
            max_mid_halfs = @max(max_mid_halfs, in_pos * c_mid);

            cur_t *= st_t;
            cur_f *= st_f;
            max_map_halfs = @max(max_map_halfs, cur_t * cur_f * c_out);
            cur_c = if (bi == 0) (c_out / 2) else c_out;
        }
        if (cur_t != 4 * cfg.chunk_frames or cur_f != 2048 or cur_c != 128)
            return error.UnexpectedDecoderOutputShape;

        const out_conv_w = wb.reserveTyped(f32, 2 * 7 * 7 * 128);
        const out_conv_b = wb.reserveTyped(f32, 2);
        const hann_win = wb.reserveTyped(f32, 4096);
        const zeros_f16 = wb.reserveTyped(f16, 4096);

        var weights_buf = try wb.allocUninitialized(ctx);
        errdefer weights_buf.deinit();

        @memset(weights_buf.bytes()[zeros_f16.offset..][0..zeros_f16.byte_len], 0);

        // Copy & pack bottleneck weights
        common.copyTensor(&weights_buf, bn_act1_alpha, file.tensors.get("bottleneck_block.act.alpha").?);
        common.copyTensor(&weights_buf, bn_act1_ibeta, file.tensors.get("bottleneck_block.act.inverse_beta").?);
        copyF32ToF16(&weights_buf, bn_conv1_w, file.tensors.get("bottleneck_block.conv1.weight").?);
        common.copyTensor(&weights_buf, bn_conv1_b, file.tensors.get("bottleneck_block.conv1.bias").?);
        common.copyTensor(&weights_buf, bn_act2_alpha, file.tensors.get("bottleneck_block.act2.alpha").?);
        common.copyTensor(&weights_buf, bn_act2_ibeta, file.tensors.get("bottleneck_block.act2.inverse_beta").?);

        // Permute `conv2` and `shortcut` rows from `[c (1024), f (8)]` to `[f (8), c (1024)]`
        permuteRowsToF16(&weights_buf, bn_conv2_w, file.tensors.get("bottleneck_block.conv2.weight").?, init_c, 8, bn_dim);
        permuteRowsToF32(&weights_buf, bn_conv2_b, file.tensors.get("bottleneck_block.conv2.bias").?, init_c, 8, 1);
        permuteRowsToF16(&weights_buf, bn_sc_w, file.tensors.get("bottleneck_block.shortcut.weight").?, init_c, 8, 128);
        permuteRowsToF32(&weights_buf, bn_sc_b, file.tensors.get("bottleneck_block.shortcut.bias").?, init_c, 8, 1);

        // Copy & repack all 8 2-D residual blocks
        for (0..8) |bi| {
            const bname = block_names[bi];
            const bp = blocks[bi];
            common.copyTensor(&weights_buf, bp.alpha, file.tensors.get(std.fmt.bufPrint(&key_buf, "{s}.act.alpha", .{bname}) catch unreachable).?);
            common.copyTensor(&weights_buf, bp.inv_beta, file.tensors.get(std.fmt.bufPrint(&key_buf, "{s}.act.inverse_beta", .{bname}) catch unreachable).?);
            copyF32ToF16(&weights_buf, bp.proj_w, file.tensors.get(std.fmt.bufPrint(&key_buf, "{s}.projection.weight", .{bname}) catch unreachable).?);

            const pb_t = file.tensors.get(std.fmt.bufPrint(&key_buf, "{s}.projection.bias", .{bname}) catch unreachable).?;
            const tb_t = file.tensors.get(std.fmt.bufPrint(&key_buf, "{s}.transposed_conv.bias", .{bname}) catch unreachable).?;
            const mb_dst = std.mem.bytesAsSlice(f32, weights_buf.bytes()[bp.merged_bias.offset..][0..bp.merged_bias.byte_len]);
            for (0..bp.c_out) |c| mb_dst[c] = pb_t.value(c) + tb_t.value(c);

            const c1_t = file.tensors.get(std.fmt.bufPrint(&key_buf, "{s}.conv1.weight", .{bname}) catch unreachable).?;
            packConv2dF16(&weights_buf, bp.conv1_w, c1_t, bp.c_mid, 3, 3, bp.c_in);
            common.copyTensor(&weights_buf, bp.conv1_b, file.tensors.get(std.fmt.bufPrint(&key_buf, "{s}.conv1.bias", .{bname}) catch unreachable).?);

            const tc_t = file.tensors.get(std.fmt.bufPrint(&key_buf, "{s}.transposed_conv.weight", .{bname}) catch unreachable).?;
            const kt: u32 = @intCast(tc_t.shape[1]);
            const kf: u32 = @intCast(tc_t.shape[2]);
            var hg_buf: [2]AxisGroup = undefined;
            var wg_buf: [2]AxisGroup = undefined;
            const n_hg = try buildAxisGroups(kt, bp.stride_t, &hg_buf);
            const n_wg = try buildAxisGroups(kf, bp.stride_f, &wg_buf);
            var gi: usize = 0;
            for (hg_buf[0..n_hg]) |hg| {
                for (wg_buf[0..n_wg]) |wg| {
                    packTransposedGroupF16(&weights_buf, bp.groups[gi].weight, tc_t, bp.c_out, kt, kf, bp.c_mid, hg, wg);
                    gi += 1;
                }
            }
        }

        common.copyTensor(&weights_buf, out_conv_w, file.tensors.get("output_conv.weight").?);
        common.copyTensor(&weights_buf, out_conv_b, file.tensors.get("output_conv.bias").?);

        // Precompute 4096-point periodic Hann window `0.5 - 0.5 * cos(2 * pi * n / 4096)`.
        const win_dst = std.mem.bytesAsSlice(f32, weights_buf.bytes()[hann_win.offset..][0..hann_win.byte_len]);
        for (0..4096) |n| {
            const ang = (2.0 * std.math.pi * @as(f64, @floatFromInt(n))) / 4096.0;
            win_dst[n] = @floatCast(0.5 - 0.5 * @cos(ang));
        }

        // Allocate reusable GPU scratch buffer for up to `chunk_frames = 128`.
        const max_f: usize = cfg.chunk_frames;
        const max_stft: usize = 4 * max_f;
        var sb: common.ArenaBuilder = .{};
        const lat_f16 = sb.reserveTyped(f16, max_f * 128);
        const bn_s1_f16 = sb.reserveTyped(f16, max_f * 128);
        const bn_h_f16 = sb.reserveTyped(f16, max_f * bn_dim);
        const bn_s2_f16 = sb.reserveTyped(f16, max_f * bn_dim);
        const left_init = sb.reserveTyped(f16, max_f * 8 * init_c);
        const right_init = sb.reserveTyped(f16, max_f * 8 * init_c);
        const map_a = sb.reserveTyped(f16, max_map_halfs);
        const map_b = sb.reserveTyped(f16, max_map_halfs);
        const map_sc = sb.reserveTyped(f16, max_sc_halfs);
        const map_mid = sb.reserveTyped(f16, max_mid_halfs);
        const spectrum_f32 = sb.reserveTyped(f32, 2 * max_stft * 2048 * 2);
        const irfft_f32 = sb.reserveTyped(f32, 2 * max_stft * 4096);
        const chunk_pcm = sb.reserveTyped(f32, 2 * max_f * cfg.samples_per_latent);

        var scratch_buf = try sb.alloc(ctx);
        errdefer scratch_buf.deinit();

        const self = try allocator.create(Engine);
        self.* = .{
            .allocator = allocator,
            .cfg = cfg,
            .bn_act1_alpha = bn_act1_alpha,
            .bn_act1_ibeta = bn_act1_ibeta,
            .bn_conv1_w = bn_conv1_w,
            .bn_conv1_b = bn_conv1_b,
            .bn_act2_alpha = bn_act2_alpha,
            .bn_act2_ibeta = bn_act2_ibeta,
            .bn_conv2_w = bn_conv2_w,
            .bn_conv2_b = bn_conv2_b,
            .bn_sc_w = bn_sc_w,
            .bn_sc_b = bn_sc_b,
            .blocks = blocks,
            .out_conv_w = out_conv_w,
            .out_conv_b = out_conv_b,
            .hann_win = hann_win,
            .zeros_f16 = zeros_f16,
            .weights_buf = weights_buf,
            .scratch_buf = scratch_buf,
            .lat_f16 = lat_f16,
            .bn_s1_f16 = bn_s1_f16,
            .bn_h_f16 = bn_h_f16,
            .bn_s2_f16 = bn_s2_f16,
            .left_init = left_init,
            .right_init = right_init,
            .map_a = map_a,
            .map_b = map_b,
            .map_sc = map_sc,
            .map_mid = map_mid,
            .spectrum_f32 = spectrum_f32,
            .irfft_f32 = irfft_f32,
            .chunk_pcm = chunk_pcm,
        };
        return self;
    }

    pub fn deinit(self: *Engine) void {
        const alloc = self.allocator;
        self.scratch_buf.deinit();
        self.weights_buf.deinit();
        alloc.destroy(self);
    }

    pub fn residentBytes(self: *const Engine) u64 {
        return self.weights_buf.len() + self.scratch_buf.len();
    }

    /// Decodes one `[frames, 128]` chunk (`1 <= frames <= 128`) in a SINGLE `MTLCommandBuffer`,
    /// writing planar stereo `[2, frames * 1920]` FP32 into `self.chunk_pcm`.
    pub fn decodeChunk(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        latent_chunk: []const f32,
        frames: u32,
        gpu_ms_out: *f64,
    ) ![]const f32 {
        if (frames == 0 or frames > self.cfg.chunk_frames) return error.InvalidDecoderChunkFrames;
        std.debug.assert(latent_chunk.len == @as(usize, frames) * 128);

        const lat_dst = std.mem.bytesAsSlice(f16, self.scratch_buf.bytes()[self.lat_f16.offset..][0 .. @as(usize, frames) * 128 * 2]);
        for (latent_chunk, lat_dst) |v, *dst| dst.* = @floatCast(v);

        const bn_dim: u32 = 64 * self.cfg.width;
        const init_c: u32 = 8 * self.cfg.width;
        const stft_frames: u32 = 4 * frames;
        const samples: u32 = frames * self.cfg.samples_per_latent;

        try ctx.begin(false);
        errdefer ctx.discard();

        // 1. 1-D Bottleneck -> `map_a [1, frames, 8, 1024]` FP16
        dispatchSnakeF16(ctx, kernels, self.lat_f16.slice(&self.scratch_buf), self.bn_act1_alpha.slice(&self.weights_buf), self.bn_act1_ibeta.slice(&self.weights_buf), self.bn_s1_f16.slice(&self.scratch_buf), frames * 128, 128, 1, true);

        try gemm.dispatch(ctx, kernels.gemm_f16_nax, .{ .M = frames, .N = bn_dim, .K = 128, .flags = gemm.bias_f32 }, self.bn_s1_f16.slice(&self.scratch_buf), self.bn_conv1_w.slice(&self.weights_buf), self.bn_h_f16.slice(&self.scratch_buf), self.bn_conv1_b.slice(&self.weights_buf));

        dispatchSnakeF16(ctx, kernels, self.bn_h_f16.slice(&self.scratch_buf), self.bn_act2_alpha.slice(&self.weights_buf), self.bn_act2_ibeta.slice(&self.weights_buf), self.bn_s2_f16.slice(&self.scratch_buf), frames * bn_dim, bn_dim, 1, true);

        try gemm.dispatch(ctx, kernels.gemm_f16_nax, .{ .M = frames, .N = bn_dim, .K = 128, .flags = gemm.bias_f32 }, self.lat_f16.slice(&self.scratch_buf), self.bn_sc_w.slice(&self.weights_buf), self.map_a.slice(&self.scratch_buf), self.bn_sc_b.slice(&self.weights_buf));

        try gemm.dispatch(ctx, kernels.gemm_f16_nax, .{ .M = frames, .N = bn_dim, .K = bn_dim, .flags = gemm.bias_f32 | gemm.residual }, self.bn_s2_f16.slice(&self.scratch_buf), self.bn_conv2_w.slice(&self.weights_buf), self.map_a.slice(&self.scratch_buf), self.bn_conv2_b.slice(&self.weights_buf));

        // 2. `pre_split_block` (`[1, frames, 8, 1024] -> [1, frames, 8, 2048]` in `map_b`)
        try self.encodeBlock(ctx, kernels, &self.blocks[0], frames, 8, self.map_a, self.map_b);

        // 3. Split `[1, frames, 8, 2048]` into `left_init` and `right_init` (`[1, frames, 8, 1024]`)
        self.map_b.slice(&self.scratch_buf).setOn(ctx, 0);
        self.left_init.slice(&self.scratch_buf).setOn(ctx, 1);
        self.right_init.slice(&self.scratch_buf).setOn(ctx, 2);
        const sp: abi.AMAceSplitStereoParams = .{ .frames = frames, .half_channels = init_c };
        ctx.setBytes(std.mem.asBytes(&sp), 3);
        const split_total = frames * 8 * init_c;
        ctx.dispatchThreadgroups(kernels.split_stereo_f16, .{ (split_total + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        // 4. Process Left (`side = 0`) and Right (`side = 1`) through `decoder_stream.0..6` + `output_conv`
        const side_inits = [2]Span{ self.left_init, self.right_init };
        const side_spec_bytes = @as(usize, stft_frames) * 2048 * 2 * @sizeOf(f32);
        for (0..2) |side| {
            var cur_h: u32 = frames;
            var cur_w: u32 = 8;
            var src_span = side_inits[side];
            var dst_span = self.map_a;

            for (1..8) |bi| {
                const bp = &self.blocks[bi];
                try self.encodeBlock(ctx, kernels, bp, cur_h, cur_w, src_span, dst_span);
                cur_h *= bp.stride_t;
                cur_w *= bp.stride_f;
                src_span = dst_span;
                dst_span = if (src_span.offset == self.map_a.offset) self.map_b else self.map_a;
            }

            // `output_conv` (7x7, pad=3): `[1, 4*frames, 2048, 128] -> [1, 4*frames, 2048, 2]` FP32
            const spec_slice: metal.BufferSlice = .{
                .buf = &self.scratch_buf,
                .offset = self.spectrum_f32.offset + side * side_spec_bytes,
                .byte_len = side_spec_bytes,
            };
            src_span.slice(&self.scratch_buf).setOn(ctx, 0);
            self.out_conv_w.slice(&self.weights_buf).setOn(ctx, 1);
            self.out_conv_b.slice(&self.weights_buf).setOn(ctx, 2);
            spec_slice.setOn(ctx, 3);
            const ocp: abi.AMAceConv2dParams = .{
                .batch = 1,
                .height = stft_frames,
                .width = 2048,
                .in_channels = 128,
                .out_channels = 2,
                .kernel_h = 7,
                .kernel_w = 7,
                .low_h = 3,
                .low_w = 3,
                .has_bias = 1,
                .out_stride = 2,
                .out_col_offset = 0,
            };
            ctx.setBytes(std.mem.asBytes(&ocp), 4);
            ctx.dispatchThreadgroups(kernels.output_conv7x7_f32, .{ (2048 + 15) / 16, stft_frames, 1 }, .{ 128, 1, 1 });
        }

        // 5. 4096-pt Inverse Real FFT across all `2 * stft_frames` frames
        self.spectrum_f32.slice(&self.scratch_buf).setOn(ctx, 0);
        self.irfft_f32.slice(&self.scratch_buf).setOn(ctx, 1);
        const ip: abi.AMAceIrfftParams = .{ .total_frames = 2 * stft_frames };
        ctx.setBytes(std.mem.asBytes(&ip), 2);
        ctx.dispatchThreadgroups(kernels.irfft4096_f32, .{ 2 * stft_frames, 1, 1 }, .{ 256, 1, 1 });

        // 6. Centered 4096-pt Periodic-Hann Overlap-Add -> `chunk_pcm [2, samples]`
        self.irfft_f32.slice(&self.scratch_buf).setOn(ctx, 0);
        self.hann_win.slice(&self.weights_buf).setOn(ctx, 1);
        self.chunk_pcm.slice(&self.scratch_buf).setOn(ctx, 2);
        const olap: abi.AMAceIstftOlaParams = .{
            .channels = 2,
            .samples = samples,
            .stft_frames = stft_frames,
            .fft_size = 4096,
            .hop_size = 480,
        };
        ctx.setBytes(std.mem.asBytes(&olap), 3);
        const total_pcm = 2 * samples;
        ctx.dispatchThreadgroups(kernels.istft_ola_f32, .{ (total_pcm + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        gpu_ms_out.* += try ctx.commitWait();

        return self.scratch_buf.asSlice(f32)[self.chunk_pcm.offset / @sizeOf(f32) ..][0..total_pcm];
    }

    fn encodeBlock(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        bp: *const BlockPlan,
        in_h: u32,
        in_w: u32,
        x_span: Span,
        y_span: Span,
    ) !void {
        const positions = in_h * in_w;

        // 1. 1x1 Shortcut projection + `(projection.bias + transposed_conv.bias)` -> `map_sc`
        try gemm.dispatch(
            ctx,
            kernels.gemm_f16_nax,
            .{ .M = positions, .N = bp.c_out, .K = bp.c_in, .flags = gemm.bias_f32 },
            x_span.slice(&self.scratch_buf),
            bp.proj_w.slice(&self.weights_buf),
            self.map_sc.slice(&self.scratch_buf),
            bp.merged_bias.slice(&self.weights_buf),
        );

        // 2. Use the output buffer for the pre-convolution Snake.
        dispatchSnakeF16(
            ctx,
            kernels,
            x_span.slice(&self.scratch_buf),
            bp.alpha.slice(&self.weights_buf),
            bp.inv_beta.slice(&self.weights_buf),
            y_span.slice(&self.scratch_buf),
            positions * bp.c_in,
            bp.c_in,
            bp.in_bins,
            false,
        );

        // 3. Bias and per-bin Snake run in the convolution epilogue.
        dispatchConv2dNax(
            self,
            ctx,
            kernels,
            y_span.slice(&self.scratch_buf),
            bp.conv1_w.slice(&self.weights_buf),
            bp.conv1_b.slice(&self.weights_buf),
            self.zeros_f16.slice(&self.weights_buf),
            self.map_mid.slice(&self.scratch_buf),
            bp,
            .{
                .batch = 1,
                .height = in_h,
                .width = in_w,
                .in_channels = bp.c_in,
                .out_channels = bp.c_mid,
                .kernel_h = 3,
                .kernel_w = 3,
                .low_h = 1,
                .low_w = 1,
                .has_bias = 1,
                .snake = 1,
                .out_stride = bp.c_mid,
                .out_col_offset = 0,
            },
        );

        // 4. Write each phase directly to its final pixels with the shortcut.
        for (bp.groups[0..bp.num_groups]) |pg| {
            dispatchConv2dNax(
                self,
                ctx,
                kernels,
                self.map_mid.slice(&self.scratch_buf),
                pg.weight.slice(&self.weights_buf),
                bp.conv1_b.slice(&self.weights_buf), // unused when has_bias = 0
                self.zeros_f16.slice(&self.weights_buf),
                y_span.slice(&self.scratch_buf),
                bp,
                .{
                    .batch = 1,
                    .height = in_h,
                    .width = in_w,
                    .in_channels = bp.c_mid,
                    .out_channels = pg.group_out,
                    .kernel_h = pg.sub_kh,
                    .kernel_w = pg.sub_kw,
                    .low_h = pg.low_h,
                    .low_w = pg.low_w,
                    .has_bias = 0,
                    .out_stride = bp.c_out,
                    .stride_h = bp.stride_t,
                    .stride_w = bp.stride_f,
                    .out_col_offset = pg.col_offset,
                },
            );
        }
    }

    /// Decodes a latent sequence `[total_frames, 128]` from `start_sample` onwards directly into
    /// caller-owned planar stereo `out [2 * (total_frames * spl - start_sample)]` FP32.
    pub fn decodeLatentInto(
        self: *Engine,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        latent: []const f32,
        total_frames: usize,
        start_sample: usize,
        out: []f32,
        gpu_ms_out: *f64,
    ) !void {
        const spl: usize = self.cfg.samples_per_latent;
        std.debug.assert(latent.len == total_frames * 128);
        const total_samples = total_frames * spl;
        if (start_sample > total_samples) return error.InvalidDecoderStartSample;
        const out_frames = total_samples - start_sample;
        std.debug.assert(out.len == 2 * out_frames);
        if (out_frames == 0) return;

        const out_l = out[0..out_frames];
        const out_r = out[out_frames .. 2 * out_frames];

        const chunk: usize = self.cfg.chunk_frames;
        const overlap: usize = self.cfg.chunk_overlap;
        const hop: usize = chunk - overlap;
        const margin: usize = (overlap / 2) * spl;
        const last_start: usize = if (total_frames > chunk) total_frames - chunk else 0;

        var position: usize = start_sample;
        var written: usize = 0;
        var start: usize = 0;
        while (true) {
            if (start > last_start) start = last_start;
            const is_last = (start == last_start);
            const end = @min(total_frames, start + chunk);
            const stable_end_samples = (if (is_last) end else end - overlap / 2) * spl;

            if (stable_end_samples > position) {
                const chunk_len: u32 = @intCast(end - start);
                const chunk_samples: usize = @as(usize, chunk_len) * spl;
                const pcm = try self.decodeChunk(
                    ctx,
                    kernels,
                    latent[start * 128 .. end * 128],
                    chunk_len,
                    gpu_ms_out,
                );
                const valid_end = chunk_samples - (if (is_last) 0 else margin);
                const local_start = position - start * spl;
                const count = valid_end - local_start;
                @memcpy(out_l[written .. written + count], pcm[local_start..valid_end]);
                @memcpy(out_r[written .. written + count], pcm[chunk_samples + local_start .. chunk_samples + valid_end]);
                written += count;
                position = stable_end_samples;
            }
            if (is_last) break;
            start += hop;
        }
        std.debug.assert(written == out_frames);
    }

    /// Decodes a latent window `[total_frames, 128]` from `start_sample` onwards using 128-frame
    /// chunks (`32`-frame overlap, `16`-frame interior margin), returning planar stereo `[2, out_samples]` FP32.
    pub fn decodeLatentAlloc(
        self: *Engine,
        allocator: Allocator,
        ctx: metal.MetalCtx,
        kernels: *const common.Kernels,
        latent: []const f32,
        total_frames: usize,
        start_sample: usize,
        gpu_ms_out: *f64,
    ) ![]f32 {
        const spl: usize = self.cfg.samples_per_latent;
        const total_samples = total_frames * spl;
        if (start_sample > total_samples) return error.InvalidDecoderStartSample;
        const out_frames = total_samples - start_sample;
        const out = try allocator.alloc(f32, 2 * out_frames);
        errdefer allocator.free(out);
        try self.decodeLatentInto(ctx, kernels, latent, total_frames, start_sample, out, gpu_ms_out);
        return out;
    }
};

fn dispatchSnakeF16(
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    x: metal.BufferSlice,
    alpha: metal.BufferSlice,
    inv_beta: metal.BufferSlice,
    y: metal.BufferSlice,
    total_size: u32,
    channels: u32,
    bins: u32,
    is_1d: bool,
) void {
    x.setOn(ctx, 0);
    alpha.setOn(ctx, 1);
    inv_beta.setOn(ctx, 2);
    y.setOn(ctx, 3);
    const sp: abi.AMAceSnakeParams = .{
        .total_size = total_size,
        .channels = channels,
        .bins = bins,
        .is_1d = @intFromBool(is_1d),
    };
    ctx.setBytes(std.mem.asBytes(&sp), 4);
    ctx.dispatchThreadgroups(kernels.snake_f16, .{ (total_size + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
}

fn dispatchConv2dNax(
    self: *Engine,
    ctx: metal.MetalCtx,
    kernels: *const common.Kernels,
    x: metal.BufferSlice,
    w: metal.BufferSlice,
    bias: metal.BufferSlice,
    zeros: metal.BufferSlice,
    y: metal.BufferSlice,
    bp: *const BlockPlan,
    params: abi.AMAceConv2dParams,
) void {
    const positions = params.batch * params.height * params.width;
    x.setOn(ctx, 0);
    w.setOn(ctx, 1);
    bias.setOn(ctx, 2);
    zeros.setOn(ctx, 3);
    y.setOn(ctx, 4);
    ctx.setBytes(std.mem.asBytes(&params), 5);
    bp.alpha.slice(&self.weights_buf).setOn(ctx, 6);
    bp.inv_beta.slice(&self.weights_buf).setOn(ctx, 7);
    self.map_sc.slice(&self.scratch_buf).setOn(ctx, 8);
    ctx.dispatchThreadgroups(
        kernels.conv2d_nax_f16,
        .{ (params.out_channels + 127) / 128, (positions + 63) / 64, 1 },
        .{ 256, 1, 1 },
    );
}

fn copyF32ToF16(dst_buf: *metal.MetalBuf, span: Span, tensor: st.Tensor) void {
    const src = std.mem.bytesAsSlice(f32, tensor.bytes);
    const dst = std.mem.bytesAsSlice(f16, dst_buf.bytes()[span.offset..][0..span.byte_len]);
    std.debug.assert(src.len == dst.len);
    for (src, dst) |v, *d| d.* = @floatCast(v);
}

const RowPack = struct {
    src: []align(1) const f32,
    dst: []align(1) f16,
    channels: usize,
    bins: usize,
    cols: usize,

    fn run(self: RowPack, row: usize) void {
        const src_row = (row % self.channels) * self.bins + row / self.channels;
        const src = self.src[src_row * self.cols ..][0..self.cols];
        const dst = self.dst[row * self.cols ..][0..self.cols];
        for (src, dst) |v, *d| d.* = @floatCast(v);
    }
};

fn permuteRowsToF16(dst_buf: *metal.MetalBuf, span: Span, tensor: st.Tensor, c_count: usize, f_count: usize, cols: usize) void {
    common.parallelFor(c_count * f_count, RowPack{
        .src = std.mem.bytesAsSlice(f32, tensor.bytes),
        .dst = std.mem.bytesAsSlice(f16, dst_buf.bytes()[span.offset..][0..span.byte_len]),
        .channels = c_count,
        .bins = f_count,
        .cols = cols,
    }, RowPack.run);
}

fn permuteRowsToF32(dst_buf: *metal.MetalBuf, span: Span, tensor: st.Tensor, c_count: usize, f_count: usize, cols: usize) void {
    const dst = std.mem.bytesAsSlice(f32, dst_buf.bytes()[span.offset..][0..span.byte_len]);
    for (0..c_count) |c| {
        for (0..f_count) |f| {
            const src_row = c * f_count + f;
            const dst_row = f * c_count + c;
            for (0..cols) |k| {
                dst[dst_row * cols + k] = tensor.value(src_row * cols + k);
            }
        }
    }
}

// Each worker owns a disjoint range of output columns. Tile the transpose so
// each group of stores fills its cache lines before moving to the next tile.
const ConvPack = struct {
    src: []align(1) const f32,
    dst: []align(1) f16,
    out_c: usize,
    in_c: usize,
    kh: usize,
    kw: usize,
    phases: ?struct { h: AxisGroup, w: AxisGroup } = null,

    const tile = 32;

    fn pack(self: ConvPack) void {
        common.parallelFor((self.out_c + tile - 1) / tile, self, run);
    }

    fn run(self: ConvPack, index: usize) void {
        const first = index * tile;
        const last = @min(self.out_c, first + tile);
        const height = if (self.phases) |p| p.h.sub_k else self.kh;
        const width = if (self.phases) |p| p.w.sub_k else self.kw;
        const count: usize = if (self.phases) |p| p.w.num_phases else 1;
        for (0..count) |phase| {
            for (0..height) |th| {
                const h = if (self.phases) |p| p.h.taps[0][th] else th;
                for (0..width) |tw| {
                    const w = if (self.phases) |p| p.w.taps[phase][tw] else tw;
                    const src_tap = (h * self.kw + w) * self.in_c;
                    const dst_tap = (th * width + tw) * self.in_c;
                    var start: usize = 0;
                    while (start < self.in_c) : (start += tile) {
                        for (first..last) |oc| {
                            const src = self.src[oc * self.kh * self.kw * self.in_c + src_tap ..];
                            for (start..@min(start + tile, self.in_c)) |ic| {
                                const row = (dst_tap + ic) * count + phase;
                                self.dst[row * self.out_c + oc] = @floatCast(src[ic]);
                            }
                        }
                    }
                }
            }
        }
    }
};

/// Repacks [out_c, kh, kw, in_c] FP32 into [kh * kw * in_c, out_c] FP16.
pub fn packConv2dF16(dst_buf: *metal.MetalBuf, span: Span, tensor: st.Tensor, out_c: usize, kh: usize, kw: usize, in_c: usize) void {
    const job = ConvPack{
        .src = std.mem.bytesAsSlice(f32, tensor.bytes),
        .dst = std.mem.bytesAsSlice(f16, dst_buf.bytes()[span.offset..][0..span.byte_len]),
        .out_c = out_c,
        .in_c = in_c,
        .kh = kh,
        .kw = kw,
    };
    job.pack();
}

/// Repacks one padding group of `[c_out, kt, kf, c_mid]` FP32 into `[sub_kh * sub_kw * c_mid, group_phases * c_out]` FP16.
fn packTransposedGroupF16(
    dst_buf: *metal.MetalBuf,
    span: Span,
    tensor: st.Tensor,
    c_out: usize,
    kt: usize,
    kf: usize,
    c_mid: usize,
    hg: AxisGroup,
    wg: AxisGroup,
) void {
    const job = ConvPack{
        .src = std.mem.bytesAsSlice(f32, tensor.bytes),
        .dst = std.mem.bytesAsSlice(f16, dst_buf.bytes()[span.offset..][0..span.byte_len]),
        .out_c = c_out,
        .in_c = c_mid,
        .kh = kt,
        .kw = kf,
        .phases = .{ .h = hg, .w = wg },
    };
    job.pack();
}
