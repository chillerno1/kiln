//! Multi-entry LRU Prefix State Cache for Muse Glimmer 1.5 30B.
//! Stores:
//!   - 13 global full-attention KV layers (`[0 .. seq_len)`)
//!   - 39 local sliding-window KV rings (most recent `min(seq_len, 2048)` positions)
//!   - Optional 5-layer DFlash-2 context KV rings (most recent `min(seq_len, 2048)` positions)
//!   - Exact `next_token` for 0-prefill exact retries.
const std = @import("std");
const Allocator = std.mem.Allocator;
const specs = @import("specs.zig");

const Arch = specs.Arch;
const DFlash2Arch = specs.DFlash2Arch;

pub const default_max_cache_bytes: usize = 8 * 1024 * 1024 * 1024; // 8 GiB
pub const slide_keep: u32 = Arch.sliding_window; // 2048

pub const EntryKind = enum(u8) {
    system_checkpoint = 0,
    prompt_end = 1,
    completion_end = 2,
};

pub const PrefixEntry = struct {
    tokens: []u32,
    next_token: ?u32,
    kv_mode: specs.KvCacheMode,
    kind: EntryKind,
    last_used_tick: u64,

    // Global KV: 13 layers x (K + V [+ scales if Q8]) x seq_len
    global_k: []u8,
    global_v: []u8,
    global_ks: ?[]u8,
    global_vs: ?[]u8,

    // Local SWA KV: 39 layers x (K + V [+ scales if Q8]) x slide_len covering [slide_start .. tokens.len)
    slide_start_pos: u32,
    slide_len: u32,
    local_k: []u8,
    local_v: []u8,
    local_ks: ?[]u8,
    local_vs: ?[]u8,

    // Optional DFlash-2 context KV rings: 5 layers x (K + V) BF16 x dflash_len covering [dflash_start .. tokens.len)
    has_dflash: bool = false,
    dflash_start_pos: u32 = 0,
    dflash_len: u32 = 0,
    dflash_k: ?[]u8 = null,
    dflash_v: ?[]u8 = null,

    pub fn deinit(self: *PrefixEntry, allocator: Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.global_k);
        allocator.free(self.global_v);
        if (self.global_ks) |b| allocator.free(b);
        if (self.global_vs) |b| allocator.free(b);
        allocator.free(self.local_k);
        allocator.free(self.local_v);
        if (self.local_ks) |b| allocator.free(b);
        if (self.local_vs) |b| allocator.free(b);
        if (self.dflash_k) |b| allocator.free(b);
        if (self.dflash_v) |b| allocator.free(b);
        self.* = undefined;
    }

    pub fn totalBytes(self: *const PrefixEntry) usize {
        var n: usize = self.tokens.len * @sizeOf(u32) +
            self.global_k.len + self.global_v.len +
            self.local_k.len + self.local_v.len;
        if (self.global_ks) |b| n += b.len;
        if (self.global_vs) |b| n += b.len;
        if (self.local_ks) |b| n += b.len;
        if (self.local_vs) |b| n += b.len;
        if (self.dflash_k) |b| n += b.len;
        if (self.dflash_v) |b| n += b.len;
        return n;
    }
};

pub const RestoreResult = struct {
    matched_tokens: usize = 0,
    exact_next_token: ?u32 = null,
};

pub fn copyRingToPacked(
    ring_base: [*]const u8,
    ring_cap: u32,
    start_pos: u32,
    count: u32,
    elem_bytes: usize,
    dst: []u8,
) void {
    if (count == 0) return;
    const ring_start: u32 = start_pos % ring_cap;
    const first_n: u32 = @min(count, ring_cap - ring_start);
    const second_n: u32 = count - first_n;
    const first_bytes = @as(usize, first_n) * elem_bytes;
    @memcpy(dst[0..first_bytes], ring_base[@as(usize, ring_start) * elem_bytes ..][0..first_bytes]);
    if (second_n > 0) {
        const second_bytes = @as(usize, second_n) * elem_bytes;
        @memcpy(dst[first_bytes..][0..second_bytes], ring_base[0..second_bytes]);
    }
}

pub fn copyPackedToRing(
    src: []const u8,
    ring_base: [*]u8,
    ring_cap: u32,
    start_pos: u32,
    count: u32,
    elem_bytes: usize,
) void {
    if (count == 0) return;
    const ring_start: u32 = start_pos % ring_cap;
    const first_n: u32 = @min(count, ring_cap - ring_start);
    const second_n: u32 = count - first_n;
    const first_bytes = @as(usize, first_n) * elem_bytes;
    @memcpy(ring_base[@as(usize, ring_start) * elem_bytes ..][0..first_bytes], src[0..first_bytes]);
    if (second_n > 0) {
        const second_bytes = @as(usize, second_n) * elem_bytes;
        @memcpy(ring_base[0..second_bytes], src[first_bytes..][0..second_bytes]);
    }
}

pub const PrefixStateCache = struct {
    allocator: Allocator,
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize = 0,
    tick: u64 = 0,
    entries: std.ArrayList(PrefixEntry) = .empty,
    entries_gauge: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

    pub fn init(allocator: Allocator, max_entries: usize) PrefixStateCache {
        return .{
            .allocator = allocator,
            .max_entries = max_entries,
            .max_bytes = default_max_cache_bytes,
        };
    }

    pub fn deinit(self: *PrefixStateCache) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        self.total_bytes = 0;
        self.entries_gauge.store(0, .monotonic);
    }

    pub fn findBestMatchIndex(self: *const PrefixStateCache, prompt_keys: []const u32, kv_mode: specs.KvCacheMode, require_dflash: bool, allow_exact: bool) ?usize {
        if (self.max_entries == 0 or prompt_keys.len == 0) return null;
        const max_len = if (allow_exact) prompt_keys.len else (prompt_keys.len - 1);
        if (max_len == 0) return null;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        var best_tick: u64 = 0;

        for (self.entries.items, 0..) |*e, idx| {
            if (e.kv_mode != kv_mode) continue;
            if (require_dflash and !e.has_dflash) continue;
            if (e.tokens.len > max_len) continue;
            if (!std.mem.eql(u8, std.mem.sliceAsBytes(e.tokens), std.mem.sliceAsBytes(prompt_keys[0..e.tokens.len]))) continue;
            if (e.tokens.len > best_len or (e.tokens.len == best_len and e.last_used_tick > best_tick)) {
                best_len = e.tokens.len;
                best_tick = e.last_used_tick;
                best_idx = idx;
            }
        }
        return best_idx;
    }

    pub fn touchEntry(self: *PrefixStateCache, idx: usize) *const PrefixEntry {
        self.tick += 1;
        self.entries.items[idx].last_used_tick = self.tick;
        return &self.entries.items[idx];
    }

    pub fn insert(self: *PrefixStateCache, entry: PrefixEntry) !void {
        if (self.max_entries == 0) {
            var mut_e = entry;
            mut_e.deinit(self.allocator);
            return;
        }
        var mut_e = entry;
        self.tick += 1;
        mut_e.last_used_tick = self.tick;

        // Replace identical token sequence if already present
        for (self.entries.items, 0..) |*existing, i| {
            if (existing.kv_mode == mut_e.kv_mode and
                existing.tokens.len == mut_e.tokens.len and
                std.mem.eql(u8, std.mem.sliceAsBytes(existing.tokens), std.mem.sliceAsBytes(mut_e.tokens)))
            {
                self.total_bytes -= existing.totalBytes();
                existing.deinit(self.allocator);
                self.entries.items[i] = mut_e;
                self.total_bytes += self.entries.items[i].totalBytes();
                self.evictIfNeeded();
                self.entries_gauge.store(self.entries.items.len, .monotonic);
                return;
            }
        }

        const new_bytes = mut_e.totalBytes();
        if (new_bytes > self.max_bytes) {
            mut_e.deinit(self.allocator);
            return;
        }

        try self.entries.append(self.allocator, mut_e);
        self.total_bytes += new_bytes;
        self.evictIfNeeded();
        self.entries_gauge.store(self.entries.items.len, .monotonic);
    }

    fn evictIfNeeded(self: *PrefixStateCache) void {
        while (self.entries.items.len > self.max_entries or self.total_bytes > self.max_bytes) {
            if (self.entries.items.len == 0) break;
            var victim: usize = 0;
            var oldest_tick: u64 = std.math.maxInt(u64);
            for (self.entries.items, 0..) |*e, i| {
                // Slightly protect system checkpoints unless everything is a checkpoint
                const eff_tick = if (e.kind == .system_checkpoint) e.last_used_tick +| 1 else e.last_used_tick;
                if (eff_tick < oldest_tick) {
                    oldest_tick = eff_tick;
                    victim = i;
                }
            }
            self.total_bytes -= self.entries.items[victim].totalBytes();
            self.entries.items[victim].deinit(self.allocator);
            _ = self.entries.orderedRemove(victim);
        }
    }
};
