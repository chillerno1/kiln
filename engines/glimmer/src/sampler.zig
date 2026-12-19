//! Zero-allocation FP32 sampler with temperature, top-k, top-p, repetition/presence penalties,
//! and exact zero-bias speculative rejection sampling (`verifyDraftToken`, Leviathan et al.).
const std = @import("std");

pub const SamplingParams = struct {
    temperature: f32 = 1.0,
    top_p: f32 = 0.95,
    top_k: u32 = 64,
    repetition_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    seed: u64 = 0,
};

const Cand = struct {
    id: u32,
    val: f32,
};

pub const VerifyResult = struct {
    accepted: bool,
    token: u32,
};

pub const Sampler = struct {
    rng: std.Random.Xoshiro256,

    pub fn init(seed: u64) Sampler {
        const eff_seed: u64 = if (seed != 0) seed else blk: {
            var ts: std.c.timespec = undefined;
            _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
            const raw: u64 = @as(u64, @intCast(ts.sec)) *% 0x9E3779B97F4A7C15 +% @as(u64, @intCast(ts.nsec));
            break :blk if (raw != 0) raw else 0xCAFEBABE12345678;
        };
        return .{ .rng = std.Random.Xoshiro256.init(eff_seed) };
    }

    pub fn isGreedy(params: SamplingParams) bool {
        return params.temperature <= 1e-6 and params.repetition_penalty == 1.0 and params.presence_penalty == 0.0;
    }

    const DistCap: usize = 256;
    const FilteredDist = struct {
        top: [DistCap]Cand = undefined,
        probs: [DistCap]f32 = undefined,
        keep: usize = 0,
        cum: f32 = 0.0,
    };

    inline fn applyPenalties(v_in: f32, params: SamplingParams) f32 {
        var v = v_in;
        if (params.repetition_penalty != 1.0) {
            v = if (v > 0.0) v / params.repetition_penalty else v * params.repetition_penalty;
        }
        if (params.presence_penalty != 0.0) {
            v -= params.presence_penalty;
        }
        return v;
    }

    fn buildFilteredDist(
        logits: []const f32,
        params: SamplingParams,
        recent_tokens: []const u32,
    ) FilteredDist {
        var dist = FilteredDist{};
        const k_lim: usize = if (params.top_k > 0) @min(@as(usize, params.top_k), DistCap) else 128;
        var count: usize = 0;
        var min_pos: usize = 0;
        var min_val: f32 = std.math.inf(f32);
        const use_pen = ((params.repetition_penalty != 1.0 or params.presence_penalty != 0.0) and recent_tokens.len > 0);
        const pen_only_lowers = (params.repetition_penalty >= 1.0 and params.presence_penalty >= 0.0);

        for (logits, 0..) |raw_v, i| {
            var v = raw_v;
            if (std.math.isNan(v)) continue;
            if (count == k_lim and v <= min_val and (!use_pen or pen_only_lowers)) continue;
            if (use_pen and isInSlice(recent_tokens, @intCast(i))) {
                v = applyPenalties(v, params);
            }
            if (count < k_lim) {
                dist.top[count] = .{ .id = @intCast(i), .val = v };
                if (v < min_val) {
                    min_val = v;
                    min_pos = count;
                }
                count += 1;
            } else if (v > min_val) {
                dist.top[min_pos] = .{ .id = @intCast(i), .val = v };
                min_pos = 0;
                min_val = dist.top[0].val;
                for (1..count) |j| {
                    if (dist.top[j].val < min_val) {
                        min_val = dist.top[j].val;
                        min_pos = j;
                    }
                }
            }
        }
        if (count == 0) return dist;

        std.mem.sort(Cand, dist.top[0..count], {}, struct {
            fn desc(_: void, a: Cand, b: Cand) bool {
                if (a.val != b.val) return a.val > b.val;
                return a.id < b.id;
            }
        }.desc);

        const inv_t: f32 = 1.0 / params.temperature;
        const max_v = dist.top[0].val;
        var sum_p: f32 = 0.0;
        for (0..count) |i| {
            const p = @exp((dist.top[i].val - max_v) * inv_t);
            dist.probs[i] = p;
            sum_p += p;
        }
        if (sum_p <= 0.0 or !std.math.isFinite(sum_p)) {
            dist.probs[0] = 1.0;
            dist.keep = 1;
            dist.cum = 1.0;
            return dist;
        }

        const top_p = std.math.clamp(params.top_p, 1e-4, 1.0);
        const target_mass = sum_p * top_p;
        var cum: f32 = 0.0;
        var keep: usize = 0;
        for (0..count) |i| {
            cum += dist.probs[i];
            keep = i + 1;
            if (cum >= target_mass) break;
        }
        dist.keep = keep;
        dist.cum = cum;
        return dist;
    }

    pub fn sample(
        self: *Sampler,
        logits: []const f32,
        params: SamplingParams,
        recent_tokens: []const u32,
    ) u32 {
        if (logits.len == 0) return 0;

        if (params.temperature <= 1e-6) {
            var best_id: u32 = 0;
            var best_v: f32 = -std.math.inf(f32);
            const use_pen = ((params.repetition_penalty != 1.0 or params.presence_penalty != 0.0) and recent_tokens.len > 0);
            const pen_only_lowers = (params.repetition_penalty >= 1.0 and params.presence_penalty >= 0.0);
            for (logits, 0..) |raw_v, i| {
                var v = raw_v;
                if (std.math.isNan(v)) continue;
                if (v <= best_v and (!use_pen or pen_only_lowers)) continue;
                if (use_pen and isInSlice(recent_tokens, @intCast(i))) {
                    v = applyPenalties(v, params);
                }
                if (v > best_v) {
                    best_v = v;
                    best_id = @intCast(i);
                }
            }
            return best_id;
        }

        const dist = buildFilteredDist(logits, params, recent_tokens);
        if (dist.keep == 0) return 0;

        const r = self.rng.random().float(f32) * dist.cum;
        var acc: f32 = 0.0;
        for (0..dist.keep) |i| {
            acc += dist.probs[i];
            if (r <= acc) return dist.top[i].id;
        }
        return dist.top[dist.keep - 1].id;
    }

    /// Exact zero-bias speculative rejection sampling (Leviathan et al.) for deterministic draft token `draft_tok`.
    pub fn verifyDraftToken(
        self: *Sampler,
        logits: []const f32,
        params: SamplingParams,
        recent_tokens: []const u32,
        draft_tok: u32,
    ) VerifyResult {
        if (params.temperature <= 1e-6) {
            const best = self.sample(logits, params, recent_tokens);
            return .{ .accepted = (best == draft_tok), .token = best };
        }

        const dist = buildFilteredDist(logits, params, recent_tokens);
        if (dist.keep == 0) return .{ .accepted = (draft_tok == 0), .token = 0 };

        var draft_idx: ?usize = null;
        var p_draft_unnorm: f32 = 0.0;
        for (0..dist.keep) |i| {
            if (dist.top[i].id == draft_tok) {
                draft_idx = i;
                p_draft_unnorm = dist.probs[i];
                break;
            }
        }

        const p_accept = p_draft_unnorm / dist.cum;
        if (p_accept > 0.0) {
            const u = self.rng.random().float(f32);
            if (u < p_accept) {
                return .{ .accepted = true, .token = draft_tok };
            }
        }

        const res_cum = dist.cum - p_draft_unnorm;
        if (res_cum <= 1e-12) {
            return .{ .accepted = true, .token = draft_tok };
        }
        const r = self.rng.random().float(f32) * res_cum;
        var acc: f32 = 0.0;
        var last_valid: u32 = dist.top[0].id;
        for (0..dist.keep) |i| {
            if (draft_idx != null and i == draft_idx.?) continue;
            last_valid = dist.top[i].id;
            acc += dist.probs[i];
            if (r <= acc) return .{ .accepted = false, .token = dist.top[i].id };
        }
        return .{ .accepted = false, .token = last_valid };
    }

    inline fn isInSlice(slice: []const u32, tok: u32) bool {
        for (slice) |t| {
            if (t == tok) return true;
        }
        return false;
    }
};

test "Sampler greedy and verifyDraftToken lossless semantics" {
    var s = Sampler.init(42);
    const logits = [_]f32{ -1.0, 2.5, 5.0, 1.0, 5.0 };
    // Lowest-ID tie-break picks index 2 over 4
    try std.testing.expectEqual(@as(u32, 2), s.sample(&logits, .{ .temperature = 0.0 }, &.{}));
    const v_ok = s.verifyDraftToken(&logits, .{ .temperature = 0.0 }, &.{}, 2);
    try std.testing.expect(v_ok.accepted and v_ok.token == 2);
    const v_rej = s.verifyDraftToken(&logits, .{ .temperature = 0.0 }, &.{}, 1);
    try std.testing.expect(!v_rej.accepted and v_rej.token == 2);
}
