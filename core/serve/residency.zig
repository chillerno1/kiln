//! Global Apple Silicon Unified-Memory `ResidencyManager`.
//! Coordinates memory budgets, pinning, multi-tower cache toggles, and LRU eviction
//! across ALL registered `StreamEngine` and `StepJobBackend` plugins in one daemon.
const std = @import("std");
const eng = @import("engine.zig");

pub const max_engines: usize = 32;

pub const ResidencySnapshot = struct {
    id: []const u8,
    modality: eng.Modality,
    bytes: u64,
    pins: usize,
};

pub const ResidencyManager = struct {
    const Entry = struct {
        engine: eng.AnyEngine,
        pins: usize = 0,
        last_use_tick: u64 = 0,
    };

    entries: [max_engines]Entry = undefined,
    count: usize = 0,
    budget_bytes: u64 = 0,
    clock: u64 = 0,

    pub fn configureBudget(self: *ResidencyManager, recommended_working_set: u64, explicit_cap: ?u64) void {
        self.budget_bytes = if (explicit_cap) |cap| @min(cap, recommended_working_set) else recommended_working_set;
    }

    pub fn register(self: *ResidencyManager, engine: eng.AnyEngine) !void {
        const id = engine.describe().id;
        if (self.findIndex(id) != null) return error.DuplicateEngineId;
        if (self.count >= max_engines) return error.TooManyEngines;
        self.entries[self.count] = .{ .engine = engine };
        self.count += 1;
    }

    pub fn findIndex(self: *const ResidencyManager, id: []const u8) ?usize {
        for (self.entries[0..self.count], 0..) |entry, idx| {
            if (std.mem.eql(u8, entry.engine.describe().id, id)) return idx;
        }
        return null;
    }

    pub fn totalResidentBytes(self: *const ResidencyManager) u64 {
        var sum: u64 = 0;
        for (self.entries[0..self.count]) |entry| sum +|= entry.engine.residentBytes();
        return sum;
    }

    pub fn snapshotResidency(self: *const ResidencyManager, out: *[max_engines]ResidencySnapshot) []const ResidencySnapshot {
        var n: usize = 0;
        for (self.entries[0..self.count]) |entry| {
            if (!entry.engine.isLoaded()) continue;
            const d = entry.engine.describe();
            out[n] = .{
                .id = d.id,
                .modality = d.modality,
                .bytes = entry.engine.residentBytes(),
                .pins = entry.pins,
            };
            n += 1;
        }
        return out[0..n];
    }

    pub fn describeAll(self: *const ResidencyManager, out: *[max_engines]eng.EngineDescriptor) []const eng.EngineDescriptor {
        for (self.entries[0..self.count], 0..) |entry, i| {
            out[i] = entry.engine.describe();
        }
        return out[0..self.count];
    }

    /// Acquires and pins an engine under the global UMA working-set budget,
    /// evicting unpinned LRU engines across modalities when necessary.
    pub fn acquire(
        self: *ResidencyManager,
        index: usize,
        ctx: eng.RuntimeContext,
        estimate: eng.ResourceEstimate,
    ) !eng.AnyEngine {
        if (index >= self.count) return error.UnknownEngine;
        const target = &self.entries[index];
        if (!target.engine.describe().available) return error.EngineUnavailable;
        if (estimate.weight_bytes +| estimate.scratch_bytes > self.budget_bytes) {
            return error.MemoryBudgetExceeded;
        }
        if (estimate.cached_peak_bytes != null and target.pins != 0) {
            return error.EngineBusy;
        }

        var use_optional_cache = false;
        while (true) {
            if (estimate.cached_peak_bytes) |peak| {
                const others = self.totalResidentBytes() -| target.engine.residentBytes();
                use_optional_cache = (others +| peak) <= self.budget_bytes;
                target.engine.setCacheEnabled(use_optional_cache);
                if (use_optional_cache) break;
            }
            const needed = if (target.engine.isLoaded())
                estimate.scratch_bytes
            else
                estimate.weight_bytes +| estimate.scratch_bytes;
            if (self.totalResidentBytes() +| needed <= self.budget_bytes) break;
            if (!self.evictOldest(index) and !self.evictOldest(null)) {
                return error.MemoryBudgetExceeded;
            }
        }

        if (!target.engine.isLoaded()) {
            try target.engine.load(ctx);
            errdefer target.engine.unload();
            if (!use_optional_cache and (self.totalResidentBytes() +| estimate.scratch_bytes > self.budget_bytes)) {
                return error.MemoryBudgetExceeded;
            }
        }

        self.clock += 1;
        target.last_use_tick = self.clock;
        target.pins += 1;
        return target.engine;
    }

    pub fn release(self: *ResidencyManager, index: usize) void {
        self.entries[index].pins -= 1;
        while (self.totalResidentBytes() > self.budget_bytes and self.evictOldest(null)) {}
    }

    pub fn unloadAll(self: *ResidencyManager) void {
        for (self.entries[0..self.count]) |entry| {
            if (entry.engine.isLoaded()) entry.engine.unload();
        }
    }

    fn evictOldest(self: *ResidencyManager, except: ?usize) bool {
        var oldest: ?*Entry = null;
        for (self.entries[0..self.count], 0..) |*entry, idx| {
            if (idx == except or entry.pins > 0 or !entry.engine.isLoaded()) continue;
            if (oldest == null or entry.last_use_tick < oldest.?.last_use_tick) {
                oldest = entry;
            }
        }
        const victim = oldest orelse return false;
        victim.engine.unload();
        return true;
    }
};
