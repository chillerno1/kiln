//! Adaptive speculative draft-depth controller and windowed ratio-of-sums governor.
//! Combines:
//!   - Censored per-position conditional survival tracking (`DepthController` from inkmax/qwen4max)
//!   - Unbiased sliding-window `sum(step_ms) / sum(emitted_tokens)` on/off `SpecGovernor`
//!     (kb/upstream/techniques/speculative/speculation-on-off-governor.md)
const std = @import("std");

pub const max_spec_drafts: u32 = 7;

pub const DrafterKind = enum {
    off,
    mtp,
    dflash2,
    dspark,
    suffix_shadow,
};

pub const DepthController = struct {
    max_depth: u32 = max_spec_drafts,
    fixed_depth: ?u32 = null,
    cur_depth: u32 = 4,
    cond_p: [max_spec_drafts]f32 = .{ 0.85, 0.79, 0.75, 0.70, 0.65, 0.60, 0.55 },
    cycle_ms: [max_spec_drafts + 1]f32 = default_ratios,
    ratios: [max_spec_drafts + 1]f32 = default_ratios,
    calibrated: bool = false,
    cycles: u64 = 0,
    total_drafted: u64 = 0,
    total_accepted: u64 = 0,
    full_accept_streak: u32 = 0,
    depth_hist: [max_spec_drafts + 1]u64 = @splat(0),

    const default_ratios = [max_spec_drafts + 1]f32{ 1.00, 1.42, 1.58, 1.76, 1.95, 2.12, 2.26, 2.42 };
    const mtp_ratios = [max_spec_drafts + 1]f32{ 1.00, 1.32, 1.58, 1.86, 2.20, 2.39, 2.57, 2.79 };

    pub fn init(kind: DrafterKind, fixed_depth: ?u32, max_depth: u32) DepthController {
        const clamped = @min(max_depth, max_spec_drafts);
        const r = if (kind == .mtp) mtp_ratios else default_ratios;
        const cp = if (kind == .mtp)
            [max_spec_drafts]f32{ 0.90, 0.65, 0.30, 0.12, 0.06, 0.04, 0.03 }
        else
            [max_spec_drafts]f32{ 0.85, 0.79, 0.75, 0.70, 0.65, 0.60, 0.55 };
        const init_d: u32 = if (kind == .off)
            0
        else if (fixed_depth) |fd|
            @min(fd, clamped)
        else if (kind == .mtp)
            @min(@as(u32, 2), clamped)
        else
            @min(@as(u32, 5), clamped);
        return .{
            .max_depth = if (kind == .off) 0 else clamped,
            .fixed_depth = if (fixed_depth) |fd| @min(fd, clamped) else null,
            .cur_depth = init_d,
            .cond_p = cp,
            .cycle_ms = r,
            .ratios = r,
        };
    }

    pub fn nextDepth(self: *const DepthController) u32 {
        if (self.max_depth == 0) return 0;
        if (self.fixed_depth) |fd| return fd;
        return self.cur_depth;
    }

    pub fn recordCycle(self: *DepthController, depth_used: u32, accepted: u32, gpu_ms: f32) void {
        self.cycles += 1;
        self.total_drafted += depth_used;
        self.total_accepted += accepted;
        if (depth_used <= max_spec_drafts) self.depth_hist[depth_used] += 1;
        if (self.fixed_depth != null or self.max_depth == 0) return;

        if (gpu_ms > 0 and !self.calibrated) {
            self.calibrated = true;
            const base_ms = gpu_ms / self.ratios[depth_used];
            for (&self.cycle_ms, self.ratios) |*cost, ratio| cost.* = base_ms * ratio;
        } else if (gpu_ms > 0) {
            self.cycle_ms[depth_used] += 0.15 * (gpu_ms - self.cycle_ms[depth_used]);
        }

        // First rejection censors all later positions.
        const obs_len = @min(depth_used, accepted + 1);
        for (self.cond_p[0..obs_len], 0..) |*p, j| {
            const hit: f32 = if (j < accepted) 1.0 else 0.0;
            p.* += 0.14 * (hit - p.*);
        }

        var best_depth: u32 = 0;
        var best_score: f32 = 1.0 / self.cycle_ms[0];
        var current_score: f32 = best_score;
        var expected_tokens: f32 = 1.0;
        var survival: f32 = 1.0;
        for (1..self.max_depth + 1) |d| {
            survival *= self.cond_p[d - 1];
            expected_tokens += survival;
            const score = expected_tokens / self.cycle_ms[d];
            if (d == self.cur_depth) current_score = score;
            if (score > best_score) {
                best_score = score;
                best_depth = @intCast(d);
            }
        }
        if (best_score > current_score * 1.02) self.cur_depth = best_depth;

        if (depth_used > 0 and accepted == depth_used) {
            self.full_accept_streak += 1;
            if (self.full_accept_streak >= 2 and self.cur_depth < self.max_depth) {
                self.cur_depth = @min(self.cur_depth + 2, self.max_depth);
                self.full_accept_streak = 0;
            }
        } else {
            self.full_accept_streak = 0;
        }

        // Periodic probe so plain cycles do not permanently lock out recovery.
        if (self.cycles % 16 == 0 and self.cur_depth == 0) {
            self.cur_depth = @min(@as(u32, 2), self.max_depth);
        }
    }

    /// Computes VL1 effective unmasked verify length where cumulative survival P_t >= threshold.
    /// Positions beyond this index can safely reuse the last surviving row's routed MoE experts.
    pub fn effectiveVerifyRows(self: *const DepthController, depth: u32, survival_floor: f32) u32 {
        var survival: f32 = 1.0;
        var keep: u32 = 1; // Always evaluate row 0 (target anchor token)
        for (0..@min(depth, max_spec_drafts)) |j| {
            survival *= self.cond_p[j];
            if (survival < survival_floor) break;
            keep += 1;
        }
        return keep;
    }
};

/// Sliding-window ratio-of-sums speculation governor (`sum(ms) / sum(emitted_tokens)`).
/// Avoids the 25-40% upward bias of averaging per-step `ms/tok` across variable-token steps.
pub const SpecGovernor = struct {
    pub const window_cap: usize = 32;

    step_ms_ring: [window_cap]f32 = @splat(0),
    tokens_ring: [window_cap]u32 = @splat(0),
    cursor: usize = 0,
    filled: usize = 0,
    plain_baseline_ms_per_tok: f32 = 0,
    enabled: bool = true,
    disabled_steps_remaining: u32 = 0,
    probe_steps_remaining: u32 = 0,
    max_active_batch: u16 = 2,

    pub fn shouldSpeculate(self: *const SpecGovernor, active_batch_size: u16) bool {
        if (active_batch_size > self.max_active_batch) return false;
        if (self.probe_steps_remaining > 0) return true;
        return self.enabled;
    }

    pub fn recordStep(self: *SpecGovernor, was_speculative: bool, emitted_tokens: u32, gpu_ms: f32) void {
        if (emitted_tokens == 0 or gpu_ms <= 0) return;

        if (!was_speculative and emitted_tokens == 1) {
            if (self.plain_baseline_ms_per_tok <= 0) {
                self.plain_baseline_ms_per_tok = gpu_ms;
            } else {
                self.plain_baseline_ms_per_tok += 0.15 * (gpu_ms - self.plain_baseline_ms_per_tok);
            }
            if (!self.enabled and self.disabled_steps_remaining > 0) {
                self.disabled_steps_remaining -= 1;
                if (self.disabled_steps_remaining == 0) {
                    self.probe_steps_remaining = 4;
                    self.filled = 0;
                }
            }
            return;
        }

        self.step_ms_ring[self.cursor] = gpu_ms;
        self.tokens_ring[self.cursor] = emitted_tokens;
        self.cursor = (self.cursor + 1) % window_cap;
        if (self.filled < window_cap) self.filled += 1;

        if (self.probe_steps_remaining > 0) {
            self.probe_steps_remaining -= 1;
            if (self.probe_steps_remaining == 0) {
                const ratio = self.windowMsPerToken();
                if (self.plain_baseline_ms_per_tok > 0 and ratio <= self.plain_baseline_ms_per_tok * 0.97) {
                    self.enabled = true;
                } else {
                    self.enabled = false;
                    self.disabled_steps_remaining = 32;
                }
            }
            return;
        }

        if (self.filled >= 8 and self.plain_baseline_ms_per_tok > 0) {
            // Hysteresis: trip off only if speculative ms/tok exceeds plain decode by >4%.
            if (self.windowMsPerToken() > self.plain_baseline_ms_per_tok * 1.04) {
                self.enabled = false;
                self.disabled_steps_remaining = 32;
            }
        }
    }

    pub fn windowMsPerToken(self: *const SpecGovernor) f32 {
        var sum_ms: f32 = 0;
        var sum_tok: u32 = 0;
        for (0..self.filled) |i| {
            sum_ms += self.step_ms_ring[i];
            sum_tok += self.tokens_ring[i];
        }
        if (sum_tok == 0) return 0;
        return sum_ms / @as(f32, @floatFromInt(sum_tok));
    }
};

/// Incremental n-gram prompt/context-lookup drafter (`DrafterKind.suffix_shadow`).
/// Indexes committed sequence tokens in `O(1)` amortized time and proposes exact
/// zero-GPU-cost continuation chains when coding/tool turns quote earlier context.
pub const CopyIndex = struct {
    pub const Proposal = struct {
        len: u32 = 0,
        match_len: u32 = 0,
    };

    last_pos: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    indexed_upto: usize = 0,
    ngram: u8 = 3,

    pub fn deinit(self: *CopyIndex, allocator: std.mem.Allocator) void {
        self.last_pos.deinit(allocator);
        self.* = .{};
    }

    pub fn reset(self: *CopyIndex) void {
        self.last_pos.clearRetainingCapacity();
        self.indexed_upto = 0;
    }

    pub fn hashNgram(toks: []const u32) u64 {
        var h: u64 = 0x9E3779B97F4A7C15;
        for (toks) |t| {
            h = (h ^ @as(u64, t)) *% 0x100000001B3 +% (h >> 29);
        }
        return h;
    }

    /// Indexes newly committed tokens prior to `end_idx` (`toks[end_idx]` is the staged anchor token)
    /// and writes up to `out_drafts.len` continuation tokens following the most recent matching n-gram.
    pub fn propose(
        self: *CopyIndex,
        allocator: std.mem.Allocator,
        toks: []const u32,
        end_idx: usize,
        out_drafts: []u32,
    ) !Proposal {
        const ng: usize = self.ngram;
        if (ng < 2 or out_drafts.len == 0 or end_idx >= toks.len or end_idx + 1 <= ng) {
            return .{};
        }

        while (self.indexed_upto < end_idx) : (self.indexed_upto += 1) {
            if (self.indexed_upto + 1 >= ng) {
                const start = self.indexed_upto + 1 - ng;
                const key = hashNgram(toks[start .. self.indexed_upto + 1]);
                try self.last_pos.put(allocator, key, @intCast(self.indexed_upto));
            }
        }

        const anchor_key = hashNgram(toks[end_idx + 1 - ng .. end_idx + 1]);
        const pos_u32 = self.last_pos.get(anchor_key) orelse return .{};
        const pos: usize = pos_u32;

        // Verify exact n-gram equality against hash collisions.
        for (0..ng) |i| {
            if (toks[pos - i] != toks[end_idx - i]) return .{};
        }

        var match_len: usize = ng;
        while (match_len < 64 and pos >= match_len and toks[pos - match_len] == toks[end_idx - match_len]) {
            match_len += 1;
        }

        const max_copy = @min(out_drafts.len, end_idx - pos);
        for (0..max_copy) |i| {
            out_drafts[i] = toks[pos + 1 + i];
        }
        return .{
            .len = @intCast(max_copy),
            .match_len = @intCast(match_len),
        };
    }
};

/// Expected `tokens / ms` selector deciding whether (and at what length) a zero-cost
/// `CopyIndex` proposal beats the neural drafter (`MTP` / `DFlash2` / `DSpark`).
pub const CopyPolicy = struct {
    pub const num_buckets: usize = 5;
    const cost_points = [_]struct { rows: u32, ms: f32 }{
        .{ .rows = 1, .ms = 11.40 },
        .{ .rows = 4, .ms = 16.75 },
        .{ .rows = 6, .ms = 23.90 },
        .{ .rows = 8, .ms = 26.20 },
        .{ .rows = 12, .ms = 31.30 },
        .{ .rows = 16, .ms = 36.00 },
    };

    succ: [num_buckets]f32 = .{ 20.0 * 0.55, 20.0 * 0.70, 20.0 * 0.80, 20.0 * 0.88, 20.0 * 0.93 },
    tried: [num_buckets]f32 = @splat(20.0),
    drafter_ema_tokens: f32 = 3.5,

    pub fn bucketForMatch(match_len: u32) usize {
        if (match_len <= 4) return 0;
        if (match_len <= 8) return 1;
        if (match_len <= 16) return 2;
        if (match_len <= 32) return 3;
        return 4;
    }

    pub fn verifyCostMs(rows: u32) f32 {
        if (rows <= cost_points[0].rows) return cost_points[0].ms;
        for (1..cost_points.len) |i| {
            if (rows <= cost_points[i].rows) {
                const p0 = cost_points[i - 1];
                const p1 = cost_points[i];
                const frac = @as(f32, @floatFromInt(rows - p0.rows)) / @as(f32, @floatFromInt(p1.rows - p0.rows));
                return p0.ms + (p1.ms - p0.ms) * frac;
            }
        }
        const last = cost_points[cost_points.len - 1];
        return last.ms * (@as(f32, @floatFromInt(rows)) / @as(f32, @floatFromInt(last.rows)));
    }

    /// Returns optimal copy draft length `1..avail_drafts` if expected `tok/ms` exceeds
    /// the neural drafter at verify block `drafter_verify_rows` (`0` means keep neural draft).
    pub fn chooseDepth(self: *const CopyPolicy, match_len: u32, avail_drafts: u32, drafter_verify_rows: u32) u32 {
        if (avail_drafts == 0 or match_len < 2) return 0;
        const b = bucketForMatch(match_len);
        const alpha = @min(@as(f32, 0.995), self.succ[b] / @max(self.tried[b], 1.0));
        const min_drafts: u32 = if (drafter_verify_rows > 1) drafter_verify_rows - 1 else 1;
        const base_rate: f32 = if (drafter_verify_rows > 1)
            self.drafter_ema_tokens / verifyCostMs(drafter_verify_rows)
        else
            1.0 / verifyCostMs(1);

        var best_n: u32 = 0;
        var best_rate: f32 = base_rate;
        var expected_emitted: f32 = 1.0;
        var survival: f32 = 1.0;

        var n: u32 = 1;
        while (n <= avail_drafts) : (n += 1) {
            survival *= alpha;
            expected_emitted += survival;
            if (n < min_drafts) continue;
            const rate = expected_emitted / verifyCostMs(n + 1);
            if (rate > best_rate) {
                best_rate = rate;
                best_n = n;
            }
        }
        return best_n;
    }

    pub fn recordCopyOutcome(self: *CopyPolicy, match_len: u32, drafted: u32, emitted_tokens: u32) void {
        if (drafted == 0 or emitted_tokens == 0) return;
        const b = bucketForMatch(match_len);
        const accepted = emitted_tokens - 1;
        self.succ[b] += @floatFromInt(@min(accepted, drafted));
        self.tried[b] += @floatFromInt(@min(emitted_tokens, drafted));
    }

    pub fn recordDrafterOutcome(self: *CopyPolicy, emitted_tokens: u32) void {
        if (emitted_tokens == 0) return;
        self.drafter_ema_tokens = 0.98 * self.drafter_ema_tokens + 0.02 * @as(f32, @floatFromInt(emitted_tokens));
    }
};
