//! GPU-Accelerated Speaker Diarization + Normalized Laplacian Eigen-Gap Spectral Clustering.
//! Replaces `sherpa-onnx` greedy `FastClustering` with:
//!   1. Sub-window speaker embedding extraction + Metal 4.0 GPU L2-norm & NAX `E * E^T` affinity
//!   2. P-percentile pruned Normalized Symmetric Graph Laplacian (`M = D^{-1/2} A D^{-1/2}`)
//!   3. Cyclic Jacobi eigensolver + Maximum Eigen-Gap Auto-Speaker-Count + Micro-Cluster Guard
//!   4. Duration-weighted word speaker voting + schema-compatible `.speakers.{json,txt,srt}` formatters
const std = @import("std");
const core = @import("../../../core/root.zig");
const metal = core.metal;
const gemm = core.gemm;
const speech_abi = @import("speech_abi");
const vad = @import("vad.zig");
const titanet_mod = @import("titanet.zig");

pub const embedding_dim: u32 = 128;
pub const neural_embedding_dim: u32 = @intCast(titanet_mod.embedding_dim); // 192
pub const max_landmarks: usize = 192;

pub const DiarSegment = struct {
    start_s: f64,
    end_s: f64,
    speaker: u32,
};

pub const WordTiming = struct {
    word: []const u8,
    start_s: f64,
    end_s: f64,
    probability: f32 = 1.0,
};

pub const SpeakerTurn = struct {
    speaker: u32,
    start_s: f64,
    end_s: f64,
    text: []u8,
};

pub const DiarizeOptions = struct {
    num_speakers: ?u32 = null, // null = automatic eigen-gap selection
    max_speakers: u32 = 10,
    window_frames: u32 = 150,  // 1.50 s
    hop_frames: u32 = 75,      // 0.75 s
    single_speaker_cosine_floor: f32 = 0.78,
    affinity_cosine_floor: f32 = 0.35,
    min_cluster_share: f32 = 0.035, // prevents <3.5% noise micro-clusters in auto mode
};

pub const DiarizeResult = struct {
    num_speakers: u32,
    segments: []DiarSegment,
    gpu_ms: f64,

    pub fn deinit(self: *DiarizeResult, allocator: std.mem.Allocator) void {
        allocator.free(self.segments);
        self.* = undefined;
    }
};

pub const GpuDiarizer = struct {
    k_l2: metal.KernelId,
    k_gemm_f32: gemm.Kernel,
    proj_weights: ?metal.MetalBuf = null, // Optional loaded TitaNet/Sortformer projection [embedding_dim, feat_dim]

    pub fn init(ctx: metal.MetalCtx) !GpuDiarizer {
        const k_l2 = try ctx.getKernel("speech_l2_normalize_f32");
        try (try ctx.pipelineInfo(k_l2)).checkGate(128, 32768);
        const k_gemm = try gemm.Kernel.load(ctx, .kiln_gemm_f32_nax);
        return .{
            .k_l2 = k_l2,
            .k_gemm_f32 = k_gemm,
        };
    }

    pub fn deinit(self: *GpuDiarizer) void {
        if (self.proj_weights) |b| b.deinit();
        self.* = undefined;
    }

    /// Neural TitaNet-Large 192-D Speaker Diarization + Metal 4.0 NAX `E * E^T` Affinity + Eigen-Gap Spectral Clustering.
    pub fn diarizePcmTitaNet(
        self: *const GpuDiarizer,
        allocator: std.mem.Allocator,
        ctx: metal.MetalCtx,
        pcm_16k: []const f32,
        titanet: *const titanet_mod.TitaNetModel,
        vad_spans: []const vad.SpeechSpan,
        user_opts: DiarizeOptions,
    ) !DiarizeResult {
        var opts = user_opts;
        // Calibrated AAM-Softmax angular thresholds for 192-D TitaNet-Large speaker embeddings:
        // cross-speaker cosines concentrate in [-0.10, +0.25], same-speaker sub-windows in [0.40, 0.90].
        opts.window_frames = 200; // 2.00 s sub-window for phonetic stability
        opts.hop_frames = 100;    // 1.00 s hop
        opts.single_speaker_cosine_floor = 0.38;
        opts.affinity_cosine_floor = 0.22;
        return self.diarizeImpl(allocator, ctx, null, 0, pcm_16k, titanet, vad_spans, opts);
    }

    /// Extracts sub-window embeddings across `vad_spans`, normalizes and computes `S = E * E^T`
    /// on Metal 4.0 NAX `matmul2d`, and runs Normalized Laplacian Eigen-Gap Spectral Clustering.
    pub fn diarizeMel(
        self: *const GpuDiarizer,
        allocator: std.mem.Allocator,
        ctx: metal.MetalCtx,
        mel_bf16: []const u16,
        n_mels: u32,
        vad_spans: []const vad.SpeechSpan,
        opts: DiarizeOptions,
    ) !DiarizeResult {
        return self.diarizeImpl(allocator, ctx, mel_bf16, n_mels, &.{}, null, vad_spans, opts);
    }

    fn diarizeImpl(
        self: *const GpuDiarizer,
        allocator: std.mem.Allocator,
        ctx: metal.MetalCtx,
        mel_bf16_opt: ?[]const u16,
        n_mels: u32,
        pcm_16k: []const f32,
        titanet_opt: ?*const titanet_mod.TitaNetModel,
        vad_spans: []const vad.SpeechSpan,
        opts: DiarizeOptions,
    ) !DiarizeResult {
        if (vad_spans.len == 0) {
            return .{
                .num_speakers = 0,
                .segments = try allocator.alloc(DiarSegment, 0),
                .gpu_ms = 0.0,
            };
        }

        const WinMeta = struct { start_f: u32, end_f: u32 };
        var wins: std.ArrayList(WinMeta) = .empty;
        defer wins.deinit(allocator);

        for (vad_spans) |sp| {
            if (sp.numFrames() <= opts.window_frames) {
                try wins.append(allocator, .{ .start_f = sp.start_frame, .end_f = sp.end_frame });
            } else {
                var cur = sp.start_frame;
                while (cur + opts.window_frames <= sp.end_frame) : (cur += opts.hop_frames) {
                    try wins.append(allocator, .{ .start_f = cur, .end_f = cur + opts.window_frames });
                }
                if (cur < sp.end_frame and (sp.end_frame - cur) >= opts.hop_frames / 2) {
                    try wins.append(allocator, .{ .start_f = sp.end_frame - opts.window_frames, .end_f = sp.end_frame });
                }
            }
        }

        const n_win = wins.items.len;
        if (n_win == 0) {
            return .{ .num_speakers = 0, .segments = try allocator.alloc(DiarSegment, 0), .gpu_ms = 0.0 };
        }
        if (n_win == 1) {
            const segs = try allocator.alloc(DiarSegment, 1);
            segs[0] = .{
                .start_s = @as(f64, @floatFromInt(wins.items[0].start_f)) * vad.frame_seconds,
                .end_s = @as(f64, @floatFromInt(wins.items[0].end_f)) * vad.frame_seconds,
                .speaker = 0,
            };
            return .{ .num_speakers = 1, .segments = segs, .gpu_ms = 0.0 };
        }

        const dim_u32: u32 = if (titanet_opt != null) neural_embedding_dim else embedding_dim;
        const dim: usize = dim_u32;

        const raw_emb_buf = try ctx.allocShared(n_win * dim * @sizeOf(f32));
        defer raw_emb_buf.deinit();
        const norm_emb_buf = try ctx.allocShared(n_win * dim * @sizeOf(f32));
        defer norm_emb_buf.deinit();

        const raw_emb = raw_emb_buf.asSlice(f32)[0 .. n_win * dim];
        if (titanet_opt) |tn| {
            for (wins.items, 0..) |w, wi| {
                const s0 = @min(pcm_16k.len, @as(usize, w.start_f) * 160);
                const s1 = @min(pcm_16k.len, @as(usize, w.end_f) * 160);
                const dst_arr: *[titanet_mod.embedding_dim]f32 = @ptrCast(raw_emb[wi * dim .. (wi + 1) * dim].ptr);
                try tn.embedPcm16k(pcm_16k[s0..s1], dst_arr);
            }
        } else {
            extractAcousticEmbeddings(mel_bf16_opt.?, n_mels, wins.items, raw_emb);
        }

        // Select up to `max_landmarks` evenly spaced anchor embeddings for O(L^3) spectral eigensolve,
        // while computing full `[n_win, n_landmarks]` cosine similarity on Metal 4.0 NAX `matmul2d`!
        const n_land: usize = @min(n_win, max_landmarks);
        var land_idx = try allocator.alloc(usize, n_land);
        defer allocator.free(land_idx);
        for (0..n_land) |li| {
            land_idx[li] = (li * n_win) / n_land;
        }

        const land_buf = try ctx.allocShared(n_land * dim * @sizeOf(f32));
        defer land_buf.deinit();
        const aff_all_to_land_buf = try ctx.allocShared(n_win * n_land * @sizeOf(f32));
        defer aff_all_to_land_buf.deinit();

        // Step 1 on GPU: L2-normalize all `n_win` embeddings -> copy landmarks -> NAX GEMM [n_win, dim] x [n_land, dim]^T.
        const l2_p: speech_abi.SpeechL2NormParams = .{
            .rows = @intCast(n_win),
            .dim = dim_u32,
            .eps = 1e-12,
            ._pad0 = 0,
        };
        try ctx.begin(false);
        errdefer ctx.discard();
        ctx.setBuf(&raw_emb_buf, 0, 0);
        ctx.setBuf(&norm_emb_buf, 0, 1);
        ctx.setParams(speech_abi.SpeechL2NormParams, &l2_p, 2);
        ctx.dispatchThreadgroups(
            self.k_l2,
            .{ std.math.divCeil(u32, @intCast(n_win), 4) catch unreachable, 1, 1 },
            .{ 128, 1, 1 },
        );
        var gpu_ms = try ctx.commitWait();

        const norm_emb = norm_emb_buf.asSlice(f32)[0 .. n_win * dim];
        const land_emb = land_buf.asSlice(f32)[0 .. n_land * dim];
        for (land_idx, 0..) |src_i, li| {
            @memcpy(
                land_emb[li * dim .. (li + 1) * dim],
                norm_emb[src_i * dim .. (src_i + 1) * dim],
            );
        }

        try ctx.begin(false);
        errdefer ctx.discard();
        try gemm.dispatch(
            ctx,
            self.k_gemm_f32,
            .{ .M = @intCast(n_win), .N = @intCast(n_land), .K = dim_u32, .flags = 0 },
            metal.BufferSlice.whole(&norm_emb_buf),
            metal.BufferSlice.whole(&land_buf),
            metal.BufferSlice.whole(&aff_all_to_land_buf),
            null,
        );
        gpu_ms += try ctx.commitWait();

        // Extract `[n_land, n_land]` landmark cosine similarity matrix from `aff_all_to_land`.
        const all_to_land = aff_all_to_land_buf.asSlice(f32)[0 .. n_win * n_land];
        const land_sim = try allocator.alloc(f32, n_land * n_land);
        defer allocator.free(land_sim);
        for (land_idx, 0..) |src_i, r| {
            for (0..n_land) |c| {
                land_sim[r * n_land + c] = all_to_land[src_i * n_land + c];
            }
        }

        // Cluster landmarks via Normalized Laplacian Spectral Clustering, then assign all `n_win` windows.
        const land_clustering = try clusterSpectralCosine(allocator, land_sim, n_land, opts);
        defer allocator.free(land_clustering.labels);

        const win_labels = try allocator.alloc(u32, n_win);
        defer allocator.free(win_labels);

        if (land_clustering.num_speakers <= 1) {
            @memset(win_labels, 0);
        } else if (n_land == n_win) {
            @memcpy(win_labels, land_clustering.labels);
        } else {
            const k_spk = land_clustering.num_speakers;
            var centroids = try allocator.alloc(f32, @as(usize, k_spk) * dim);
            defer allocator.free(centroids);
            @memset(centroids, 0.0);

            for (0..n_land) |li| {
                const spk = land_clustering.labels[li];
                const src = land_emb[li * dim .. (li + 1) * dim];
                const dst = centroids[@as(usize, spk) * dim .. (@as(usize, spk) + 1) * dim];
                for (dst, src) |*d, s| d.* += s;
            }
            for (0..k_spk) |spk| {
                const c = centroids[@as(usize, spk) * dim .. (@as(usize, spk) + 1) * dim];
                var sq: f32 = 0.0;
                for (c) |v| sq += v * v;
                const inv = 1.0 / @sqrt(@max(sq, 1e-12));
                for (c) |*v| v.* *= inv;
            }
            for (0..n_win) |wi| {
                const e = norm_emb[wi * dim .. (wi + 1) * dim];
                var best_s: u32 = 0;
                var best_dot: f32 = -2.0;
                for (0..k_spk) |spk| {
                    const c = centroids[@as(usize, spk) * dim .. (@as(usize, spk) + 1) * dim];
                    var d: f32 = 0.0;
                    for (e, c) |a, b| d += a * b;
                    if (d > best_dot) {
                        best_dot = d;
                        best_s = @intCast(spk);
                    }
                }
                win_labels[wi] = best_s;
            }
        }

        // Merge consecutive overlapping windows sharing the same speaker label into clean DiarSegments.
        var segs: std.ArrayList(DiarSegment) = .empty;
        errdefer segs.deinit(allocator);
        for (wins.items, 0..) |w, wi| {
            const st_s = @as(f64, @floatFromInt(w.start_f)) * vad.frame_seconds;
            const en_s = @as(f64, @floatFromInt(w.end_f)) * vad.frame_seconds;
            const spk = win_labels[wi];
            if (segs.items.len > 0) {
                const prev = &segs.items[segs.items.len - 1];
                if (prev.speaker == spk and st_s <= prev.end_s + 0.35) {
                    prev.end_s = @max(prev.end_s, en_s);
                    continue;
                } else if (st_s < prev.end_s) {
                    // Split overlap midpoint cleanly at speaker change boundary.
                    const mid = 0.5 * (st_s + prev.end_s);
                    prev.end_s = mid;
                    try segs.append(allocator, .{ .start_s = mid, .end_s = en_s, .speaker = spk });
                    continue;
                }
            }
            try segs.append(allocator, .{ .start_s = st_s, .end_s = en_s, .speaker = spk });
        }

        return .{
            .num_speakers = land_clustering.num_speakers,
            .segments = try segs.toOwnedSlice(allocator),
            .gpu_ms = gpu_ms,
        };
    }
};

fn extractAcousticEmbeddings(
    mel_bf16: []const u16,
    n_mels: u32,
    wins: anytype,
    out_emb: []f32,
) void {
    @memset(out_emb, 0.0);
    for (wins, 0..) |w, wi| {
        const dst = out_emb[wi * embedding_dim .. (wi + 1) * embedding_dim];
        const nf = @max(@as(u32, 1), w.end_f - w.start_f);
        const inv_nf = 1.0 / @as(f32, @floatFromInt(nf));

        // 1. Mean log-mel envelope (downsampled / pooled into 64 vocal-tract channels, zero-mean per window
        //    to remove volume differences and isolate speaker timbre / formant structure).
        var mean_bins: [64]f32 = @splat(0.0);
        var var_bins: [64]f32 = @splat(0.0);

        for (w.start_f..w.end_f) |f| {
            const row = mel_bf16[f * n_mels .. (f + 1) * n_mels];
            for (0..64) |b| {
                const m0 = (b * n_mels) / 64;
                const m1 = @max(m0 + 1, ((b + 1) * n_mels) / 64);
                var s: f32 = 0.0;
                for (m0..m1) |m| s += gemm.bf16ToF32(row[m]);
                mean_bins[b] += s / @as(f32, @floatFromInt(m1 - m0));
            }
        }
        var global_mean: f32 = 0.0;
        for (&mean_bins) |*mb| {
            mb.* *= inv_nf;
            global_mean += mb.*;
        }
        global_mean /= 64.0;

        for (w.start_f..w.end_f) |f| {
            const row = mel_bf16[f * n_mels .. (f + 1) * n_mels];
            for (0..64) |b| {
                const m0 = (b * n_mels) / 64;
                const m1 = @max(m0 + 1, ((b + 1) * n_mels) / 64);
                var s: f32 = 0.0;
                for (m0..m1) |m| s += gemm.bf16ToF32(row[m]);
                const val = s / @as(f32, @floatFromInt(m1 - m0));
                const d = val - mean_bins[b];
                var_bins[b] += d * d;
            }
        }

        // First 64 dims: cepstral-centered vocal tract profile; next 64 dims: DCT-II pitch/formant + std profile.
        for (0..64) |b| {
            dst[b] = mean_bins[b] - global_mean;
        }
        for (0..32) |c| {
            var dct: f32 = 0.0;
            for (0..64) |b| {
                const ang = std.math.pi * (@as(f32, @floatFromInt(b)) + 0.5) * @as(f32, @floatFromInt(c + 1)) / 64.0;
                dct += (mean_bins[b] - global_mean) * @cos(ang);
            }
            dst[64 + c] = dct * 0.25;
            dst[96 + c] = @sqrt(var_bins[c * 2] * inv_nf + 1e-6) - 0.5;
        }
    }
}

pub const SpectralClusterOutput = struct {
    num_speakers: u32,
    labels: []u32, // relabeled in arrival order (0, 1, ..., k-1)
};

/// Normalized Symmetric Graph Laplacian (`M = D^{-1/2} A D^{-1/2}`) Spectral Clustering
/// with Cyclic Jacobi Eigensolver, Eigen-Gap Auto-K, and Minimum-Share Micro-Cluster Guard.
pub fn clusterSpectralCosine(
    allocator: std.mem.Allocator,
    cosine_sim: []const f32, // [n * n] symmetric cosine similarity in [-1, 1]
    n: usize,
    opts: DiarizeOptions,
) !SpectralClusterOutput {
    const labels = try allocator.alloc(u32, n);
    errdefer allocator.free(labels);
    if (n == 0) return .{ .num_speakers = 0, .labels = labels };
    if (n == 1 or (opts.num_speakers != null and opts.num_speakers.? <= 1)) {
        @memset(labels, 0);
        return .{ .num_speakers = 1, .labels = labels };
    }

    // Check single-speaker homogeneity when `num_speakers` is auto (`null`).
    if (opts.num_speakers == null) {
        var off_diag: std.ArrayList(f32) = .empty;
        defer off_diag.deinit(allocator);
        for (0..n) |i| {
            for ((i + 1)..n) |j| {
                try off_diag.append(allocator, 0.5 * (cosine_sim[i * n + j] + cosine_sim[j * n + i]));
            }
        }
        if (off_diag.items.len > 0) {
            std.mem.sort(f32, off_diag.items, {}, std.sort.asc(f32));
            const p10 = off_diag.items[(off_diag.items.len * 10) / 100];
            if (p10 >= opts.single_speaker_cosine_floor) {
                @memset(labels, 0);
                return .{ .num_speakers = 1, .labels = labels };
            }
        }
    }

    // 1. Build thresholded power-cosine affinity A[n, n] in f64 without fixed-kNN cap
    //    (a fixed 30% row cap splits a 50%-share speaker in a 2-person call into 2 sub-cliques!).
    var A = try allocator.alloc(f64, n * n);
    defer allocator.free(A);

    for (0..n) |i| {
        for (0..n) |j| {
            if (i == j) {
                A[i * n + j] = 1.0;
            } else {
                const s = 0.5 * (cosine_sim[i * n + j] + cosine_sim[j * n + i]);
                if (s <= opts.affinity_cosine_floor) {
                    A[i * n + j] = 0.0;
                } else {
                    const sd: f64 = s;
                    A[i * n + j] = sd * sd * sd * sd;
                }
            }
        }
    }

    // 2. Normalized affinity M = D^{-1/2} A D^{-1/2} (eigenvalues mu_0 >= mu_1 >= ... in [-1, 1]).
    var inv_sqrt_d = try allocator.alloc(f64, n);
    defer allocator.free(inv_sqrt_d);
    for (0..n) |i| {
        var deg: f64 = 0.0;
        for (0..n) |j| deg += A[i * n + j];
        inv_sqrt_d[i] = 1.0 / @sqrt(@max(deg, 1e-12));
    }
    for (0..n) |i| {
        for (0..n) |j| {
            A[i * n + j] *= inv_sqrt_d[i] * inv_sqrt_d[j];
        }
    }

    // 3. Cyclic Jacobi Symmetric Eigendecomposition: A = V * diag(evals) * V^T.
    var V = try allocator.alloc(f64, n * n);
    defer allocator.free(V);
    @memset(V, 0.0);
    for (0..n) |i| V[i * n + i] = 1.0;

    jacobiEigenSymmetric(A, V, n, 40);

    // Sort eigenvalues descending (`mu_0 >= mu_1 >= ...`, corresponding to smallest Laplacian `lambda = 1 - mu`).
    var order = try allocator.alloc(usize, n);
    defer allocator.free(order);
    for (0..n) |i| order[i] = i;

    const SortCtx = struct {
        mat: []const f64,
        dim: usize,
        pub fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            return ctx.mat[a * ctx.dim + a] > ctx.mat[b * ctx.dim + b];
        }
    };
    std.mem.sort(usize, order, SortCtx{ .mat = A, .dim = n }, SortCtx.lessThan);

    const k_cap: usize = @min(n, @max(@as(usize, 2), opts.max_speakers));
    var chosen_k: usize = if (opts.num_speakers) |forced|
        @min(n, @max(@as(usize, 1), forced))
    else blk: {
        // Maximum eigen-gap `mu_{k-1} - mu_k` for k in 2..k_cap.
        var best_k: usize = 2;
        var best_gap: f64 = -1.0;
        var k: usize = 2;
        while (k <= k_cap and k < n) : (k += 1) {
            const mu_prev = A[order[k - 1] * n + order[k - 1]];
            const mu_next = A[order[k] * n + order[k]];
            const gap = mu_prev - mu_next;
            if (gap > best_gap) {
                best_gap = gap;
                best_k = k;
            }
        }
        break :blk best_k;
    };

    if (chosen_k <= 1) {
        @memset(labels, 0);
        return .{ .num_speakers = 1, .labels = labels };
    }

    // 4. Ng-Jordan-Weiss row-normalized spectral embedding U[n, chosen_k] + deterministic K-Means++.
    //    If `auto` mode produces micro-clusters below `min_cluster_share`, decrement k and re-fit cleanly.
    while (chosen_k >= 2) {
        var U = try allocator.alloc(f64, n * chosen_k);
        defer allocator.free(U);
        for (0..n) |i| {
            var norm_sq: f64 = 0.0;
            for (0..chosen_k) |c| {
                const col = order[c];
                const v = V[i * n + col];
                U[i * chosen_k + c] = v;
                norm_sq += v * v;
            }
            const inv = 1.0 / @sqrt(@max(norm_sq, 1e-15));
            for (0..chosen_k) |c| U[i * chosen_k + c] *= inv;
        }

        try kmeansPlusPlus(allocator, U, n, chosen_k, labels);

        if (opts.num_speakers != null or chosen_k == 2) break;

        var counts = try allocator.alloc(usize, chosen_k);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (labels) |lb| counts[lb] += 1;

        var min_cnt: usize = n;
        for (counts) |cnt| min_cnt = @min(min_cnt, cnt);
        const min_share = @as(f32, @floatFromInt(min_cnt)) / @as(f32, @floatFromInt(n));
        if (min_share >= opts.min_cluster_share) break;
        chosen_k -= 1;
    }

    // 5. Canonicalize speaker IDs in arrival-time order (first voice heard = SPEAKER_00, second = SPEAKER_01, ...).
    const final_k = relabelArrivalOrder(labels, chosen_k);
    return .{ .num_speakers = final_k, .labels = labels };
}

fn jacobiEigenSymmetric(a: []f64, v: []f64, n: usize, max_sweeps: usize) void {
    for (0..max_sweeps) |_| {
        var max_off: f64 = 0.0;
        for (0..n) |p| {
            for ((p + 1)..n) |q| {
                max_off = @max(max_off, @abs(a[p * n + q]));
            }
        }
        if (max_off < 1e-10) break;

        for (0..n) |p| {
            for ((p + 1)..n) |q| {
                const apq = a[p * n + q];
                if (@abs(apq) < 1e-12) continue;
                const app = a[p * n + p];
                const aqq = a[q * n + q];
                const tau = (aqq - app) / (2.0 * apq);
                const t = if (tau >= 0.0)
                    1.0 / (tau + @sqrt(1.0 + tau * tau))
                else
                    -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                const c = 1.0 / @sqrt(1.0 + t * t);
                const s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for (0..n) |r| {
                    if (r != p and r != q) {
                        const arp = a[r * n + p];
                        const arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                    const vrp = v[r * n + p];
                    const vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
}

fn kmeansPlusPlus(
    allocator: std.mem.Allocator,
    u: []const f64,
    n: usize,
    k: usize,
    labels: []u32,
) !void {
    var centroids = try allocator.alloc(f64, k * k);
    defer allocator.free(centroids);
    var min_dist = try allocator.alloc(f64, n);
    defer allocator.free(min_dist);
    @memset(min_dist, std.math.inf(f64));

    // Deterministic farthest-first / max-margin K-Means++ seeding (zero RNG flake!).
    @memcpy(centroids[0..k], u[0..k]);
    for (1..k) |ci| {
        const prev = centroids[(ci - 1) * k .. ci * k];
        var best_idx: usize = 0;
        var best_d: f64 = -1.0;
        for (0..n) |i| {
            const row = u[i * k .. (i + 1) * k];
            var d: f64 = 0.0;
            for (row, prev) |a, b| {
                const diff = a - b;
                d += diff * diff;
            }
            if (d < min_dist[i]) min_dist[i] = d;
            if (min_dist[i] > best_d) {
                best_d = min_dist[i];
                best_idx = i;
            }
        }
        @memcpy(centroids[ci * k .. (ci + 1) * k], u[best_idx * k .. (best_idx + 1) * k]);
    }

    var counts = try allocator.alloc(usize, k);
    defer allocator.free(counts);
    var next_c = try allocator.alloc(f64, k * k);
    defer allocator.free(next_c);

    for (0..25) |_| {
        var changed = false;
        @memset(counts, 0);
        @memset(next_c, 0.0);

        for (0..n) |i| {
            const row = u[i * k .. (i + 1) * k];
            var best_c: u32 = 0;
            var best_d: f64 = std.math.inf(f64);
            for (0..k) |ci| {
                const c = centroids[ci * k .. (ci + 1) * k];
                var d: f64 = 0.0;
                for (row, c) |a, b| {
                    const diff = a - b;
                    d += diff * diff;
                }
                if (d < best_d) {
                    best_d = d;
                    best_c = @intCast(ci);
                }
            }
            if (labels[i] != best_c) {
                labels[i] = best_c;
                changed = true;
            }
            counts[best_c] += 1;
            const dst = next_c[@as(usize, best_c) * k .. (@as(usize, best_c) + 1) * k];
            for (dst, row) |*acc, val| acc.* += val;
        }

        for (0..k) |ci| {
            if (counts[ci] > 0) {
                const dst = centroids[ci * k .. (ci + 1) * k];
                const src = next_c[ci * k .. (ci + 1) * k];
                var norm_sq: f64 = 0.0;
                for (src) |val| norm_sq += val * val;
                const inv = if (norm_sq > 1e-18) (1.0 / @sqrt(norm_sq)) else (1.0 / @as(f64, @floatFromInt(counts[ci])));
                for (dst, src) |*d, s| d.* = s * inv;
            }
        }
        if (!changed) break;
    }
}

fn relabelArrivalOrder(labels: []u32, max_k: usize) u32 {
    var map: [32]i32 = @splat(-1);
    const cap = @min(max_k, 32);
    _ = cap;
    var next_id: u32 = 0;
    for (labels) |*lb| {
        const idx = @min(@as(usize, lb.*), 31);
        if (map[idx] < 0) {
            map[idx] = @intCast(next_id);
            next_id += 1;
        }
        lb.* = @intCast(map[idx]);
    }
    return next_id;
}

// ============================================================================
// Duration-Weighted Word Speaker Voting & Turn Formatters (`transcribe` Compatible)
// ============================================================================

pub fn speakerAt(segs: []const DiarSegment, t: f64) u32 {
    if (segs.len == 0) return 0; // Safe silent-audio guard (fixes diarize_sherpa.py ValueError)
    for (segs) |s| {
        if (t >= s.start_s and t <= s.end_s) return s.speaker;
    }
    var best_spk: u32 = segs[0].speaker;
    var best_dist: f64 = std.math.inf(f64);
    for (segs) |s| {
        const d = @min(@abs(s.start_s - t), @abs(s.end_s - t));
        if (d < best_dist) {
            best_dist = d;
            best_spk = s.speaker;
        }
    }
    return best_spk;
}

pub fn buildSpeakerTurns(
    allocator: std.mem.Allocator,
    words: []const WordTiming,
    segs: []const DiarSegment,
) ![]SpeakerTurn {
    var turns: std.ArrayList(SpeakerTurn) = .empty;
    errdefer {
        for (turns.items) |t| allocator.free(t.text);
        turns.deinit(allocator);
    }
    if (words.len == 0) return turns.toOwnedSlice(allocator);

    var cur_spk: u32 = 0;
    var cur_start: f64 = 0;
    var cur_end: f64 = 0;
    var text_buf: std.ArrayList(u8) = .empty;
    defer text_buf.deinit(allocator);

    for (words, 0..) |w, idx| {
        const trimmed = std.mem.trim(u8, w.word, " \t\r\n");
        if (trimmed.len == 0) continue;

        // Overlap-weighted speaker vote across the word's [start_s, end_s] span.
        var spk: u32 = 0;
        if (segs.len > 0) {
            var votes: [32]f64 = @splat(0.0);
            var any_overlap = false;
            for (segs) |s| {
                const ov = @min(w.end_s, s.end_s) - @max(w.start_s, s.start_s);
                if (ov > 0.0 and s.speaker < 32) {
                    votes[s.speaker] += ov;
                    any_overlap = true;
                }
            }
            if (any_overlap) {
                var best_v: f64 = -1.0;
                for (votes, 0..) |v, si| {
                    if (v > best_v) {
                        best_v = v;
                        spk = @intCast(si);
                    }
                }
            } else {
                spk = speakerAt(segs, 0.5 * (w.start_s + w.end_s));
            }
        }

        if (idx == 0 or text_buf.items.len == 0) {
            cur_spk = spk;
            cur_start = w.start_s;
            cur_end = w.end_s;
            try text_buf.appendSlice(allocator, trimmed);
        } else if (spk == cur_spk) {
            cur_end = @max(cur_end, w.end_s);
            const is_punct = (trimmed.len == 1 and std.mem.indexOfScalar(u8, ".,!?;:", trimmed[0]) != null);
            if (!is_punct) try text_buf.append(allocator, ' ');
            try text_buf.appendSlice(allocator, trimmed);
        } else {
            try turns.append(allocator, .{
                .speaker = cur_spk,
                .start_s = cur_start,
                .end_s = cur_end,
                .text = try allocator.dupe(u8, text_buf.items),
            });
            text_buf.clearRetainingCapacity();
            cur_spk = spk;
            cur_start = w.start_s;
            cur_end = w.end_s;
            try text_buf.appendSlice(allocator, trimmed);
        }
    }

    if (text_buf.items.len > 0) {
        try turns.append(allocator, .{
            .speaker = cur_spk,
            .start_s = cur_start,
            .end_s = cur_end,
            .text = try allocator.dupe(u8, text_buf.items),
        });
    }
    return turns.toOwnedSlice(allocator);
}

pub fn freeTurns(allocator: std.mem.Allocator, turns: []SpeakerTurn) void {
    for (turns) |t| allocator.free(t.text);
    allocator.free(turns);
}

fn writeTimestamp(w: *std.Io.Writer, t_in: f64, srt_comma: bool) !void {
    const t = @max(0.0, t_in);
    const total_ms: u64 = @intFromFloat(@round(t * 1000.0));
    const h = total_ms / 3_600_000;
    const m = (total_ms / 60_000) % 60;
    const s = (total_ms / 1_000) % 60;
    const ms = total_ms % 1_000;
    const sep: u8 = if (srt_comma) ',' else '.';
    try w.print("{d:0>2}:{d:0>2}:{d:0>2}{c}{d:0>3}", .{ h, m, s, sep, ms });
}

/// Formats `[HH:MM:SS.mmm] SPEAKER_NN:\n<text>\n\n` matching `kfa-skills/skills/transcribe` `.speakers.txt`.
pub fn formatSpeakersTxt(allocator: std.mem.Allocator, turns: []const SpeakerTurn) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    for (turns) |t| {
        try out.writer.writeByte('[');
        try writeTimestamp(&out.writer, t.start_s, false);
        try out.writer.print("] SPEAKER_{d:0>2}:\n{s}\n\n", .{ t.speaker, t.text });
    }
    return out.toOwnedSlice();
}

/// Formats standard SRT subtitles with `SPEAKER_NN:` prefixes matching `.speakers.srt`.
pub fn formatSpeakersSrt(allocator: std.mem.Allocator, turns: []const SpeakerTurn) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(allocator);
    errdefer out.deinit();
    for (turns, 1..) |t, idx| {
        try out.writer.print("{d}\n", .{idx});
        try writeTimestamp(&out.writer, t.start_s, true);
        try out.writer.writeAll(" --> ");
        try writeTimestamp(&out.writer, t.end_s, true);
        try out.writer.print("\nSPEAKER_{d:0>2}: {s}\n\n", .{ t.speaker, t.text });
    }
    return out.toOwnedSlice();
}
