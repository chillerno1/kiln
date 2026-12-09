const std = @import("std");
const specs = @import("specs.zig");
const Arch = specs.Arch;

/// Adaptive & fixed speculative draft-depth controller tuned for Inkling 2 DSpark on M5 Ultra.
/// Tracks conditional per-position acceptance probabilities p[0..6] and measured GPU cycle times
/// t_ms[0..7], picking argmax_d E[emitted_tokens(d)] / E[cycle_ms(d)].
pub const DepthController = struct {
    max_depth: u32 = Arch.dspark_max_drafts,
    fixed_depth: ?u32 = null,
    cur_depth: u32 = 5,
    /// Conditional acceptance probability at draft position j (0..6) given 0..j-1 accepted.
    cond_p: [Arch.dspark_max_drafts]f32 = .{ 0.82, 0.76, 0.72, 0.68, 0.62, 0.55, 0.50 },
    cycle_ms: [8]f32 = ratios,
    calibrated: bool = false,
    cycles: u64 = 0,
    total_drafted: u64 = 0,
    total_accepted: u64 = 0,
    depth_hist: [Arch.dspark_max_drafts + 1]u64 = @splat(0),

    const ratios = [8]f32{ 1.00, 1.38, 1.52, 1.68, 1.82, 1.99, 2.18, 2.40 };

    pub fn init(fixed_depth: ?u32, max_depth: u32) DepthController {
        const clamped_max = @min(max_depth, @as(u32, Arch.dspark_max_drafts));
        return .{
            .max_depth = clamped_max,
            .fixed_depth = if (fixed_depth) |fd| @min(fd, clamped_max) else null,
            .cur_depth = if (fixed_depth) |fd| @min(fd, clamped_max) else @min(@as(u32, 4), clamped_max),
        };
    }

    pub fn nextDepth(self: *const DepthController) u32 {
        if (self.fixed_depth) |fd| return fd;
        return self.cur_depth;
    }

    pub fn recordCycle(self: *DepthController, depth_used: u32, accepted: u32, elapsed_ms: f32) void {
        self.cycles += 1;
        self.total_drafted += depth_used;
        self.total_accepted += accepted;
        self.depth_hist[depth_used] += 1;
        if (self.fixed_depth != null) return;

        // Put all priors on the device's measured time scale on the first cycle.
        if (elapsed_ms > 0 and !self.calibrated) {
            self.calibrated = true;
            const base_ms = elapsed_ms / ratios[depth_used];
            for (&self.cycle_ms, ratios) |*cost, ratio| cost.* = base_ms * ratio;
        } else if (elapsed_ms > 0) {
            self.cycle_ms[depth_used] += 0.15 * (elapsed_ms - self.cycle_ms[depth_used]);
        }

        // The first rejection censors all subsequent positions.
        for (self.cond_p[0..@min(depth_used, accepted + 1)], 0..) |*p, j| {
            const hit: f32 = if (j < accepted) 1 else 0;
            p.* += 0.14 * (hit - p.*);
        }

        var best_depth: u32 = 0;
        var best_score = 1 / self.cycle_ms[0];
        var current_score = best_score;
        var tokens: f32 = 1;
        var survival: f32 = 1;
        for (1..self.max_depth + 1) |d| {
            survival *= self.cond_p[d - 1];
            tokens += survival;
            const score = tokens / self.cycle_ms[d];
            if (d == self.cur_depth) current_score = score;
            if (score > best_score) {
                best_score = score;
                best_depth = @intCast(d);
            }
        }
        if (best_score > current_score * 1.02) self.cur_depth = best_depth;

        // Probe even after plain cycles, which provide no new acceptance evidence.
        if (self.cycles % 20 == 0 and accepted == depth_used) {
            self.cur_depth = @min(self.cur_depth + 2, self.max_depth);
        }
    }

    pub fn meanTokensPerCycle(self: *const DepthController) f64 {
        if (self.cycles == 0) return 1.0;
        return @as(f64, @floatFromInt(self.cycles + self.total_accepted)) / @as(f64, @floatFromInt(self.cycles));
    }

    pub fn acceptRate(self: *const DepthController) f64 {
        if (self.total_drafted == 0) return 0.0;
        return @as(f64, @floatFromInt(self.total_accepted)) / @as(f64, @floatFromInt(self.total_drafted));
    }
};

test "conditional acceptance, per-depth timing and bounded zero-depth probes" {
    var ctrl = DepthController.init(null, 7);
    const prior = ctrl.cond_p;
    ctrl.recordCycle(3, 1, 16.8);
    try std.testing.expect(ctrl.cond_p[0] > prior[0] and ctrl.cond_p[1] < prior[1]);
    try std.testing.expectEqualSlices(f32, prior[2..], ctrl.cond_p[2..]);
    const costs = ctrl.cycle_ms;
    ctrl.recordCycle(3, 0, 30);
    try std.testing.expect(ctrl.cycle_ms[3] > costs[3]);
    try std.testing.expectEqual(costs[7], ctrl.cycle_ms[7]);

    ctrl.cond_p = @splat(0);
    ctrl.recordCycle(3, 0, 16.8);
    try std.testing.expectEqual(0, ctrl.nextDepth());
    while (ctrl.cycles < 20) ctrl.recordCycle(0, 0, 10);
    try std.testing.expectEqual(2, ctrl.nextDepth());
    // End between probes so recovery must come from the measured score.
    for (0..201) |_| {
        const depth = ctrl.nextDepth();
        ctrl.recordCycle(depth, depth, ctrl.cycle_ms[depth]);
    }
    try std.testing.expect(ctrl.nextDepth() > 0);

    // Equal survival estimates with a large measured slowdown change the winner.
    var measured = DepthController.init(null, 1);
    measured.cond_p[0] = 1;
    measured.recordCycle(0, 0, 10);
    try std.testing.expectEqual(1, measured.nextDepth());
    measured.recordCycle(1, 1, 100);
    try std.testing.expectEqual(0, measured.nextDepth());
}
