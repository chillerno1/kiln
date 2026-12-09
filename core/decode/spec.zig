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
