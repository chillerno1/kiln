//! Zero-allocation CPU sampler over BF16 logits with exact Leviathan
//! speculative rejection sampling (`verifyDraftToken`) and deterministic
//! lowest-index greedy tie-breaking.
const std = @import("std");
const gemm = @import("../metal/gemm.zig");

pub const SamplingParams = struct {
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    top_k: u32 = 0,
    repetition_penalty: f32 = 1.0,
    presence_penalty: f32 = 0.0,
    seed: u64 = 42,
};

pub const VerifyResult = struct {
    accepted: bool,
    token: u32,
};

pub const Sampler = struct {
    rng: std.Random.Xoshiro256,

    const Cand = struct { id: u32, val: f32 };
    const dist_cap: usize = 256;

    const FilteredDist = struct {
        top: [dist_cap]Cand = undefined,
        probs: [dist_cap]f32 = undefined,
        keep: usize = 0,
    };

    pub fn init(seed: u64) Sampler {
        const s: u64 = if (seed != 0) seed else 0x9E3779B97F4A7C15;
        return .{ .rng = std.Random.Xoshiro256.init(s) };
    }

    pub fn isGreedy(params: SamplingParams) bool {
        return params.temperature <= 1e-6 and params.repetition_penalty == 1.0 and params.presence_penalty == 0.0;
    }

    /// Deterministic greedy argmax breaking exact logit ties toward the lowest token ID.
    pub fn argmaxBf16(logits_bf16: []const u16) u32 {
        var best_id: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (logits_bf16, 0..) |h, i| {
            const v = gemm.bf16ToF32(h);
            if (!std.math.isNan(v) and v > best_val) {
                best_val = v;
                best_id = @intCast(i);
            }
        }
        return best_id;
    }

    pub fn sampleBf16(self: *Sampler, logits_bf16: []const u16, params: SamplingParams, recent: []const u32) u32 {
        if (isGreedy(params)) return argmaxBf16(logits_bf16);
        const dist = buildDist(logits_bf16, params, recent);
        if (dist.keep == 0) return argmaxBf16(logits_bf16);

        const r = self.rng.random().float(f32);
        var acc: f32 = 0;
        for (0..dist.keep) |i| {
            acc += dist.probs[i];
            if (r <= acc) return dist.top[i].id;
        }
        return dist.top[dist.keep - 1].id;
    }

    /// Exact zero-bias speculative rejection sampling against draft probability `q_draft`.
    pub fn verifyDraftToken(
        self: *Sampler,
        target_logits_bf16: []const u16,
        draft_token: u32,
        q_draft: f32,
        params: SamplingParams,
        recent: []const u32,
    ) VerifyResult {
        if (isGreedy(params)) {
            const win = argmaxBf16(target_logits_bf16);
            return .{ .accepted = (win == draft_token), .token = win };
        }
        const dist = buildDist(target_logits_bf16, params, recent);
        if (dist.keep == 0) {
            const win = argmaxBf16(target_logits_bf16);
            return .{ .accepted = (win == draft_token), .token = win };
        }

        var p_target: f32 = 0.0;
        for (0..dist.keep) |i| {
            if (dist.top[i].id == draft_token) {
                p_target = dist.probs[i];
                break;
            }
        }
        const eff_q = @max(q_draft, 1e-8);
        const accept_prob = @min(1.0, p_target / eff_q);
        if (self.rng.random().float(f32) < accept_prob) {
            return .{ .accepted = true, .token = draft_token };
        }

        // Sample from residual max(0, p_target(x) - q_draft(x))
        var res_probs: [dist_cap]f32 = undefined;
        var res_sum: f32 = 0.0;
        for (0..dist.keep) |i| {
            const q_i: f32 = if (dist.top[i].id == draft_token) q_draft else 0.0;
            const rem = @max(0.0, dist.probs[i] - q_i);
            res_probs[i] = rem;
            res_sum += rem;
        }
        if (res_sum <= 1e-8) {
            return .{ .accepted = false, .token = dist.top[0].id };
        }
        const draw = self.rng.random().float(f32) * res_sum;
        var cum: f32 = 0.0;
        for (0..dist.keep) |i| {
            cum += res_probs[i];
            if (draw <= cum) return .{ .accepted = false, .token = dist.top[i].id };
        }
        return .{ .accepted = false, .token = dist.top[0].id };
    }

    fn buildDist(logits_bf16: []const u16, params: SamplingParams, recent: []const u32) FilteredDist {
        var dist: FilteredDist = .{};
        const k_lim: usize = if (params.top_k > 0) @min(@as(usize, params.top_k), dist_cap) else 128;
        var count: usize = 0;
        var min_pos: usize = 0;
        var min_val: f32 = std.math.inf(f32);
        const use_pen = (params.repetition_penalty != 1.0 or params.presence_penalty != 0.0) and recent.len > 0;
        const pen_only_lowers = params.repetition_penalty >= 1.0 and params.presence_penalty >= 0.0;

        for (logits_bf16, 0..) |h, i| {
            var v = gemm.bf16ToF32(h);
            if (std.math.isNan(v)) continue;
            if (count == k_lim and v <= min_val and (!use_pen or pen_only_lowers)) continue;
            if (use_pen and std.mem.indexOfScalar(u32, recent, @intCast(i)) != null) {
                if (params.repetition_penalty != 1.0) {
                    v = if (v > 0.0) v / params.repetition_penalty else v * params.repetition_penalty;
                }
                v -= params.presence_penalty;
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

        const inv_t: f32 = 1.0 / @max(params.temperature, 1e-6);
        const max_v = dist.top[0].val;
        var sum_p: f32 = 0.0;
        for (0..count) |i| {
            const p = @exp((dist.top[i].val - max_v) * inv_t);
            dist.probs[i] = p;
            sum_p += p;
        }
        const inv_sum = 1.0 / sum_p;
        var cum: f32 = 0.0;
        var keep: usize = 0;
        for (0..count) |i| {
            dist.probs[i] *= inv_sum;
            cum += dist.probs[i];
            keep = i + 1;
            if (params.top_p < 1.0 and cum >= params.top_p) break;
        }
        if (keep < count) {
            const renorm = 1.0 / cum;
            for (0..keep) |i| dist.probs[i] *= renorm;
        }
        dist.keep = keep;
        return dist;
    }
};
