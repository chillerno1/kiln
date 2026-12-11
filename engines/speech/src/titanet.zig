//! Real-Weight `TitaNet-Large` (`23M` params, 192-D Speaker Verification Embeddings)
//! Neural Speaker Diarization Front-End for `engines/speech`.
//! Loads `titanet-large.gguf` (`cstr/titanet-large-GGUF` / `nvidia/speakerverification_en_titanet_large`)
//! via `core.gguf.GgufFile`, folds all Jasper & ASP BatchNorms at init, and executes 1×1 pointwise
//! convolutions + Attentive Statistics Pooling on Apple Silicon AMX (`Accelerate.framework` `cblas_sgemm`).
const std = @import("std");
const core = @import("../../../core/root.zig");
const gemm = core.gemm;
const gguf_mod = core.gguf;
const parakeet_mod = @import("parakeet.zig");

extern "c" fn kiln_speech_sgemm_nn(
    m: c_int,
    n: c_int,
    k: c_int,
    a: [*]const f32,
    b: [*]const f32,
    c: [*]f32,
) void;

pub const embedding_dim: usize = 192;

const BnFolded = struct {
    gamma: []f32,
    beta: []f32,

    fn deinit(self: *BnFolded, allocator: std.mem.Allocator) void {
        allocator.free(self.gamma);
        allocator.free(self.beta);
    }
};

const SubBlock = struct {
    dw_w: []f32, // [dw_c * dw_k]
    dw_c: usize,
    dw_k: usize,
    pw_w: []f32, // [pw_out * pw_in]
    pw_in: usize,
    pw_out: usize,
    bn: BnFolded,

    fn deinit(self: *SubBlock, allocator: std.mem.Allocator) void {
        allocator.free(self.dw_w);
        allocator.free(self.pw_w);
        self.bn.deinit(allocator);
    }
};

const SeBlock = struct {
    fc1_w: []f32, // [se_ch * c]
    fc2_w: []f32, // [c * se_ch]
    se_ch: usize,
    c: usize,

    fn deinit(self: *SeBlock, allocator: std.mem.Allocator) void {
        allocator.free(self.fc1_w);
        allocator.free(self.fc2_w);
    }
};

const ResBlock = struct {
    conv_w: []f32, // [out_ch * in_ch]
    in_ch: usize,
    out_ch: usize,
    bn: BnFolded,

    fn deinit(self: *ResBlock, allocator: std.mem.Allocator) void {
        allocator.free(self.conv_w);
        self.bn.deinit(allocator);
    }
};

const JasperBlock = struct {
    subs: []SubBlock,
    se: SeBlock,
    res: ?ResBlock,

    fn deinit(self: *JasperBlock, allocator: std.mem.Allocator) void {
        for (self.subs) |*s| s.deinit(allocator);
        allocator.free(self.subs);
        self.se.deinit(allocator);
        if (self.res) |*r| r.deinit(allocator);
    }
};

pub const TitaNetModel = struct {
    allocator: std.mem.Allocator,
    n_mels: usize,
    n_fft: usize,
    channels: usize,
    epilog_channels: usize,
    emb_dim: usize,

    hann_periodic_400: [400]f32,
    mel_fb: []f32, // [80 * 257]
    blocks: []JasperBlock,

    // Attentive Statistics Pooling (ASP) + Output Projection
    tdnn_w: []f32, // [128 * 9216]
    tdnn_b: []f32, // [128]
    tdnn_bn: BnFolded,
    aconv_w: []f32, // [3072 * 128]
    aconv_b: []f32, // [3072]
    pool_bn: BnFolded,
    fc_w: []f32, // [192 * 6144]
    fc_b: []f32, // [192]

    pub fn load(allocator: std.mem.Allocator, gguf_path: []const u8) !*TitaNetModel {
        var gf = try gguf_mod.GgufFile.open(allocator, gguf_path);
        defer gf.deinit();

        const n_mels: usize = gf.getU32("titanet.n_mels") orelse 80;
        const n_fft: usize = gf.getU32("titanet.n_fft") orelse 512;
        const channels: usize = gf.getU32("titanet.channels") orelse 1024;
        const epilog_channels: usize = gf.getU32("titanet.epilog_channels") orelse 3072;
        const emb_dim: usize = gf.getU32("titanet.emb_dim") orelse embedding_dim;
        const n_blocks: usize = gf.getU32("titanet.n_blocks") orelse 5;
        const eps_enc: f32 = gf.getF32("titanet.bn_eps_encoder") orelse 1e-3;
        const eps_dec: f32 = gf.getF32("titanet.bn_eps_decoder") orelse 1e-5;

        const block_repeats = try readUsizeArray(allocator, &gf, "titanet.block_repeats", &.{ 1, 3, 3, 3, 1 });
        defer allocator.free(block_repeats);
        const block_kernels = try readUsizeArray(allocator, &gf, "titanet.block_kernels", &.{ 3, 7, 11, 15, 1 });
        defer allocator.free(block_kernels);
        if (block_repeats.len != n_blocks or block_kernels.len != n_blocks) return error.InvalidGguf;

        const self = try allocator.create(TitaNetModel);
        errdefer allocator.destroy(self);

        self.allocator = allocator;
        self.n_mels = n_mels;
        self.n_fft = n_fft;
        self.channels = channels;
        self.epilog_channels = epilog_channels;
        self.emb_dim = emb_dim;

        for (0..400) |i| {
            const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / 400.0;
            self.hann_periodic_400[i] = @floatCast(0.5 * (1.0 - @cos(ang)));
        }

        self.mel_fb = try readGgufTensorF32(allocator, &gf, "mel_filterbank");
        errdefer allocator.free(self.mel_fb);

        var blocks = try allocator.alloc(JasperBlock, n_blocks);
        var loaded_blocks: usize = 0;
        errdefer {
            for (blocks[0..loaded_blocks]) |*b| b.deinit(allocator);
            allocator.free(blocks);
        }

        var nbuf: [128]u8 = undefined;
        for (0..n_blocks) |bi| {
            const r_cnt = block_repeats[bi];
            const k_sz = block_kernels[bi];
            const c_in_blk: usize = if (bi == 0) n_mels else channels;
            const c_out_blk: usize = if (bi == n_blocks - 1) epilog_channels else channels;

            var subs = try allocator.alloc(SubBlock, r_cnt);
            var loaded_subs: usize = 0;
            errdefer {
                for (subs[0..loaded_subs]) |*s| s.deinit(allocator);
                allocator.free(subs);
            }

            for (0..r_cnt) |si| {
                const dw_c: usize = if (si == 0) c_in_blk else channels;
                const pw_out: usize = c_out_blk;
                const dw_w = try readGgufFmtF32(allocator, &gf, &nbuf, "enc.b{d}.s{d}.dw.w", .{ bi, si });
                errdefer allocator.free(dw_w);
                const pw_w = try readGgufFmtF32(allocator, &gf, &nbuf, "enc.b{d}.s{d}.pw.w", .{ bi, si });
                errdefer allocator.free(pw_w);
                const bn = try foldGgufBn(allocator, &gf, &nbuf, "enc.b{d}.s{d}.bn", .{ bi, si }, pw_out, eps_enc);

                std.debug.assert(dw_w.len == dw_c * k_sz);
                std.debug.assert(pw_w.len == pw_out * dw_c);

                subs[si] = .{
                    .dw_w = dw_w,
                    .dw_c = dw_c,
                    .dw_k = k_sz,
                    .pw_w = pw_w,
                    .pw_in = dw_c,
                    .pw_out = pw_out,
                    .bn = bn,
                };
                loaded_subs += 1;
            }

            const fc1_w = try readGgufFmtF32(allocator, &gf, &nbuf, "enc.b{d}.se.fc1.w", .{bi});
            errdefer allocator.free(fc1_w);
            const fc2_w = try readGgufFmtF32(allocator, &gf, &nbuf, "enc.b{d}.se.fc2.w", .{bi});
            errdefer allocator.free(fc2_w);
            const se_ch = fc1_w.len / c_out_blk;

            const res_name = try std.fmt.bufPrint(&nbuf, "enc.b{d}.res.conv.w", .{bi});
            const res_opt: ?ResBlock = if (gf.get(res_name) != null) blk: {
                const rc_w = try readGgufTensorF32(allocator, &gf, res_name);
                errdefer allocator.free(rc_w);
                const rbn = try foldGgufBn(allocator, &gf, &nbuf, "enc.b{d}.res.bn", .{bi}, c_out_blk, eps_enc);
                break :blk .{
                    .conv_w = rc_w,
                    .in_ch = c_in_blk,
                    .out_ch = c_out_blk,
                    .bn = rbn,
                };
            } else null;

            blocks[bi] = .{
                .subs = subs,
                .se = .{ .fc1_w = fc1_w, .fc2_w = fc2_w, .se_ch = se_ch, .c = c_out_blk },
                .res = res_opt,
            };
            loaded_blocks += 1;
        }
        self.blocks = blocks;

        self.tdnn_w = try readGgufTensorF32(allocator, &gf, "dec.asp.tdnn.w");
        errdefer allocator.free(self.tdnn_w);
        self.tdnn_b = try readGgufTensorF32(allocator, &gf, "dec.asp.tdnn.b");
        errdefer allocator.free(self.tdnn_b);
        self.tdnn_bn = try foldGgufBn(allocator, &gf, &nbuf, "dec.asp.bn", .{}, 128, eps_dec);
        errdefer self.tdnn_bn.deinit(allocator);

        self.aconv_w = try readGgufTensorF32(allocator, &gf, "dec.asp.conv.w");
        errdefer allocator.free(self.aconv_w);
        self.aconv_b = try readGgufTensorF32(allocator, &gf, "dec.asp.conv.b");
        errdefer allocator.free(self.aconv_b);
        self.pool_bn = try foldGgufBn(allocator, &gf, &nbuf, "dec.pool_bn", .{}, epilog_channels * 2, eps_dec);
        errdefer self.pool_bn.deinit(allocator);

        self.fc_w = try readGgufTensorF32(allocator, &gf, "dec.fc.w");
        errdefer allocator.free(self.fc_w);
        self.fc_b = try readGgufTensorF32(allocator, &gf, "dec.fc.b");
        errdefer allocator.free(self.fc_b);

        return self;
    }

    pub fn deinit(self: *TitaNetModel) void {
        const alloc = self.allocator;
        alloc.free(self.mel_fb);
        for (self.blocks) |*b| b.deinit(alloc);
        alloc.free(self.blocks);
        alloc.free(self.tdnn_w);
        alloc.free(self.tdnn_b);
        self.tdnn_bn.deinit(alloc);
        alloc.free(self.aconv_w);
        alloc.free(self.aconv_b);
        self.pool_bn.deinit(alloc);
        alloc.free(self.fc_w);
        alloc.free(self.fc_b);
        alloc.destroy(self);
    }

    /// Extracts an unnormalized or L2-normalized 192-D neural speaker embedding from 16 kHz mono PCM.
    pub fn embedPcm16k(self: *const TitaNetModel, pcm: []const f32, out_emb: *[embedding_dim]f32) !void {
        if (pcm.len < 160) {
            out_emb.* = @splat(0.0);
            out_emb[0] = 1.0;
            return;
        }

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        // 1. NeMo AudioToMelSpectrogramPreprocessor -> channel-first [80, T]
        const mel_ct = try self.computeNeMoMelChannelFirst(aa, pcm);
        const t_len = mel_ct.t_len;
        var x = mel_ct.data; // [C, T]

        // 2. 5 Jasper Depthwise-Separable + SE + Residual Blocks
        for (self.blocks) |*blk| {
            const r_cnt = blk.subs.len;
            const res_in = if (blk.res != null) try aa.dupe(f32, x) else &[_]f32{};

            for (blk.subs, 0..) |*sub, si| {
                const dw_out = try aa.alloc(f32, sub.dw_c * t_len);
                depthwiseConv1d(x, sub.dw_c, t_len, sub.dw_w, sub.dw_k, dw_out);

                const pw_out = try aa.alloc(f32, sub.pw_out * t_len);
                kiln_speech_sgemm_nn(
                    @intCast(sub.pw_out),
                    @intCast(t_len),
                    @intCast(sub.pw_in),
                    sub.pw_w.ptr,
                    dw_out.ptr,
                    pw_out.ptr,
                );
                applyBn(pw_out, sub.pw_out, t_len, sub.bn);
                if (si + 1 < r_cnt) applyRelu(pw_out);
                x = pw_out;
            }

            try applySe(aa, x, blk.se.c, t_len, blk.se);

            if (blk.res) |*res| {
                const r_out = try aa.alloc(f32, res.out_ch * t_len);
                kiln_speech_sgemm_nn(
                    @intCast(res.out_ch),
                    @intCast(t_len),
                    @intCast(res.in_ch),
                    res.conv_w.ptr,
                    res_in.ptr,
                    r_out.ptr,
                );
                applyBn(r_out, res.out_ch, t_len, res.bn);
                for (x, r_out) |*xv, rv| xv.* += rv;
            }
            applyRelu(x);
        }

        // 3. Attentive Statistics Pooling (ASP): [3072, T] -> [6144] -> Linear(6144 -> 192) -> L2-norm
        const c_enc = self.epilog_channels; // 3072
        const asp_in = c_enc * 3;           // 9216
        const inv_t = 1.0 / @as(f64, @floatFromInt(t_len));

        var x_cat = try aa.alloc(f32, asp_in * t_len);
        @memcpy(x_cat[0 .. c_enc * t_len], x[0 .. c_enc * t_len]);
        for (0..c_enc) |c| {
            const row = x[c * t_len .. (c + 1) * t_len];
            var sum: f64 = 0.0;
            var sum2: f64 = 0.0;
            for (row) |v| {
                const dv: f64 = v;
                sum += dv;
                sum2 += dv * dv;
            }
            const mean: f32 = @floatCast(sum * inv_t);
            const var_v: f32 = @floatCast(sum2 * inv_t - @as(f64, mean) * @as(f64, mean));
            const std_v: f32 = @sqrt(@max(var_v, 1e-10));
            @memset(x_cat[(c_enc + c) * t_len .. (c_enc + c + 1) * t_len], mean);
            @memset(x_cat[(2 * c_enc + c) * t_len .. (2 * c_enc + c + 1) * t_len], std_v);
        }

        var asp_h = try aa.alloc(f32, 128 * t_len);
        kiln_speech_sgemm_nn(128, @intCast(t_len), @intCast(asp_in), self.tdnn_w.ptr, x_cat.ptr, asp_h.ptr);
        for (0..128) |c| {
            const b = self.tdnn_b[c];
            const g = self.tdnn_bn.gamma[c];
            const bt = self.tdnn_bn.beta[c];
            const row = asp_h[c * t_len .. (c + 1) * t_len];
            for (row) |*v| v.* = std.math.tanh((v.* + b) * g + bt);
        }

        var attn = try aa.alloc(f32, c_enc * t_len);
        kiln_speech_sgemm_nn(@intCast(c_enc), @intCast(t_len), 128, self.aconv_w.ptr, asp_h.ptr, attn.ptr);

        var pool = try aa.alloc(f32, c_enc * 2);
        for (0..c_enc) |c| {
            const a_row = attn[c * t_len .. (c + 1) * t_len];
            const x_row = x[c * t_len .. (c + 1) * t_len];
            const bias = self.aconv_b[c];

            var mx: f32 = -std.math.inf(f32);
            for (a_row) |*av| {
                av.* += bias;
                if (av.* > mx) mx = av.*;
            }
            var s_exp: f32 = 0.0;
            for (a_row) |*av| {
                av.* = @exp(av.* - mx);
                s_exp += av.*;
            }
            const inv_s = 1.0 / @max(s_exp, 1e-12);

            var wm: f32 = 0.0;
            var wm2: f32 = 0.0;
            for (a_row, x_row) |av, xv| {
                const w = av * inv_s;
                wm += w * xv;
                wm2 += w * xv * xv;
            }
            pool[c] = wm;
            pool[c_enc + c] = @sqrt(@max(wm2 - wm * wm, 1e-10));
        }

        for (0..(c_enc * 2)) |i| {
            pool[i] = pool[i] * self.pool_bn.gamma[i] + self.pool_bn.beta[i];
        }

        kiln_speech_sgemm_nn(@intCast(embedding_dim), 1, @intCast(c_enc * 2), self.fc_w.ptr, pool.ptr, out_emb);
        var sq: f32 = 0.0;
        for (0..embedding_dim) |i| {
            out_emb[i] += self.fc_b[i];
            sq += out_emb[i] * out_emb[i];
        }
        const inv_norm = 1.0 / (@sqrt(sq) + 1e-12);
        for (out_emb) |*v| v.* *= inv_norm;
    }

    const ChannelFirstMel = struct {
        data: []f32,
        t_len: usize,
    };

    fn computeNeMoMelChannelFirst(self: *const TitaNetModel, aa: std.mem.Allocator, pcm: []const f32) !ChannelFirstMel {
        const hop: usize = 160;
        const pad: usize = 256;
        const n_bins: usize = 257;
        const n_samples = pcm.len;

        var padded = try aa.alloc(f32, n_samples + 2 * pad);
        @memset(padded, 0.0);
        padded[pad] = pcm[0] * 0.03; // x[0] - 0.97 * x[0]
        for (1..n_samples) |i| {
            padded[pad + i] = pcm[i] - 0.97 * pcm[i - 1];
        }

        const t_total = (padded.len - 512) / hop + 1;
        const t_valid = @min(t_total, (n_samples + hop - 1) / hop);

        var ct = try aa.alloc(f32, self.n_mels * t_total);
        var fre: [512]f32 = undefined;
        var fim: [512]f32 = undefined;
        var pwr: [257]f32 = undefined;

        for (0..t_total) |t| {
            @memset(&fre, 0.0);
            @memset(&fim, 0.0);
            const off = t * hop;
            for (0..400) |i| {
                fre[56 + i] = padded[off + 56 + i] * self.hann_periodic_400[i];
            }
            parakeet_mod.fft512InPlace(&fre, &fim);
            for (0..n_bins) |k| pwr[k] = fre[k] * fre[k] + fim[k] * fim[k];

            for (0..self.n_mels) |m| {
                const fb_row = self.mel_fb[m * n_bins .. (m + 1) * n_bins];
                var sum: f32 = 0.0;
                for (0..n_bins) |k| sum = @mulAdd(f32, pwr[k], fb_row[k], sum);
                ct[m * t_total + t] = @log(sum + 5.960464477539063e-8);
            }
        }

        // NeMo per-feature population std normalization over `t_total`, then truncate to `t_valid`
        const inv_t = 1.0 / @as(f64, @floatFromInt(t_total));
        var out = try aa.alloc(f32, self.n_mels * t_valid);
        for (0..self.n_mels) |m| {
            const row = ct[m * t_total .. (m + 1) * t_total];
            var sum: f64 = 0.0;
            var sum2: f64 = 0.0;
            for (row) |v| {
                const dv: f64 = v;
                sum += dv;
                sum2 += dv * dv;
            }
            const mean: f32 = @floatCast(sum * inv_t);
            const var_v: f32 = @floatCast(sum2 * inv_t - @as(f64, mean) * @as(f64, mean));
            const inv_std: f32 = 1.0 / (@sqrt(@max(var_v, 0.0)) + 1e-5);

            const dst_row = out[m * t_valid .. (m + 1) * t_valid];
            for (0..t_valid) |t| {
                dst_row[t] = (row[t] - mean) * inv_std;
            }
        }
        return .{ .data = out, .t_len = t_valid };
    }
};

fn depthwiseConv1d(in_ct: []const f32, c_len: usize, t_len: usize, kernel: []const f32, k_sz: usize, out_ct: []f32) void {
    const pad: isize = @intCast((k_sz - 1) / 2);
    const t_isize: isize = @intCast(t_len);
    for (0..c_len) |c| {
        const ic = in_ct[c * t_len .. (c + 1) * t_len];
        const kc = kernel[c * k_sz .. (c + 1) * k_sz];
        const oc = out_ct[c * t_len .. (c + 1) * t_len];
        for (0..t_len) |t| {
            var acc: f32 = 0.0;
            for (0..k_sz) |k| {
                const ti = @as(isize, @intCast(t + k)) - pad;
                if (ti >= 0 and ti < t_isize) {
                    acc = @mulAdd(f32, ic[@intCast(ti)], kc[k], acc);
                }
            }
            oc[t] = acc;
        }
    }
}

fn applyBn(data_ct: []f32, c_len: usize, t_len: usize, bn: BnFolded) void {
    for (0..c_len) |c| {
        const g = bn.gamma[c];
        const b = bn.beta[c];
        const row = data_ct[c * t_len .. (c + 1) * t_len];
        for (row) |*v| v.* = v.* * g + b;
    }
}

fn applyRelu(data: []f32) void {
    for (data) |*v| {
        if (v.* < 0.0) v.* = 0.0;
    }
}

fn applySe(aa: std.mem.Allocator, data_ct: []f32, c_len: usize, t_len: usize, se: SeBlock) !void {
    var pooled = try aa.alloc(f32, c_len);
    const inv_t = 1.0 / @as(f32, @floatFromInt(t_len));
    for (0..c_len) |c| {
        var s: f32 = 0.0;
        for (data_ct[c * t_len .. (c + 1) * t_len]) |v| s += v;
        pooled[c] = s * inv_t;
    }

    const h = try aa.alloc(f32, se.se_ch);
    kiln_speech_sgemm_nn(@intCast(se.se_ch), 1, @intCast(c_len), se.fc1_w.ptr, pooled.ptr, h.ptr);
    applyRelu(h);

    const scale = try aa.alloc(f32, c_len);
    kiln_speech_sgemm_nn(@intCast(c_len), 1, @intCast(se.se_ch), se.fc2_w.ptr, h.ptr, scale.ptr);
    for (0..c_len) |c| {
        const sc = 1.0 / (1.0 + @exp(-scale[c]));
        for (data_ct[c * t_len .. (c + 1) * t_len]) |*v| v.* *= sc;
    }
}

fn readGgufTensorF32(allocator: std.mem.Allocator, gf: *const gguf_mod.GgufFile, name: []const u8) ![]f32 {
    const t = gf.get(name) orelse return error.MissingGgufTensor;
    const raw = gf.getBytes(name).?;
    var numel: usize = 1;
    for (t.dimensions()) |d| numel *= d;

    const out = try allocator.alloc(f32, numel);
    switch (t.dtype) {
        .f32 => {
            for (out, 0..) |*dst, i| {
                dst.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
            }
        },
        .f16 => {
            for (out, 0..) |*dst, i| {
                const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
                dst.* = @floatCast(h);
            }
        },
        .bf16 => {
            for (out, 0..) |*dst, i| {
                dst.* = gemm.bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            }
        },
        else => {
            allocator.free(out);
            return error.UnsupportedGgufTensorType;
        },
    }
    return out;
}

fn readGgufFmtF32(
    allocator: std.mem.Allocator,
    gf: *const gguf_mod.GgufFile,
    buf: *[128]u8,
    comptime fmt: []const u8,
    args: anytype,
) ![]f32 {
    const name = try std.fmt.bufPrint(buf, fmt, args);
    return readGgufTensorF32(allocator, gf, name);
}

fn foldGgufBn(
    allocator: std.mem.Allocator,
    gf: *const gguf_mod.GgufFile,
    buf: *[128]u8,
    comptime prefix_fmt: []const u8,
    args: anytype,
    c_len: usize,
    eps: f32,
) !BnFolded {
    var pbuf: [112]u8 = undefined;
    const pfx = try std.fmt.bufPrint(&pbuf, prefix_fmt, args);

    const w = try readGgufFmtF32(allocator, gf, buf, "{s}.w", .{pfx});
    defer allocator.free(w);
    const b = try readGgufFmtF32(allocator, gf, buf, "{s}.b", .{pfx});
    defer allocator.free(b);
    const m = try readGgufFmtF32(allocator, gf, buf, "{s}.m", .{pfx});
    defer allocator.free(m);
    const v = try readGgufFmtF32(allocator, gf, buf, "{s}.v", .{pfx});
    defer allocator.free(v);

    std.debug.assert(w.len == c_len and b.len == c_len and m.len == c_len and v.len == c_len);
    const gamma = try allocator.alloc(f32, c_len);
    errdefer allocator.free(gamma);
    const beta = try allocator.alloc(f32, c_len);
    errdefer allocator.free(beta);

    for (0..c_len) |i| {
        const g = w[i] / @sqrt(v[i] + eps);
        gamma[i] = g;
        beta[i] = b[i] - m[i] * g;
    }
    return .{ .gamma = gamma, .beta = beta };
}

fn readUsizeArray(
    allocator: std.mem.Allocator,
    gf: *const gguf_mod.GgufFile,
    key: []const u8,
    fallback: []const usize,
) ![]usize {
    const arr = gf.getValue(key, .array) orelse return allocator.dupe(usize, fallback);
    const out = try allocator.alloc(usize, arr.count);
    var it = arr.iterator();
    var idx: usize = 0;
    while (it.next()) |v| : (idx += 1) {
        out[idx] = switch (v) {
            .uint32 => |x| x,
            .int32 => |x| @intCast(x),
            .uint64 => |x| @intCast(x),
            .int64 => |x| @intCast(x),
            else => 1,
        };
    }
    return out;
}
