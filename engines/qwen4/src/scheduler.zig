const std = @import("std");
const specs = @import("specs.zig");
const ple = @import("ple.zig");

const Arch = specs.Arch;

pub const max_batch_slots: usize = 256;
pub const kv_block_tokens: usize = 16;

pub const SlotState = enum(u8) {
    free = 0,
    prefill = 1,
    decode = 2,
};

pub const RequestSlot = struct {
    slot_id: u16,
    state: SlotState = .free,
    seq_len: u32 = 0,
    max_new_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    /// Dedicated GDN + conv + PLE state index (`0..max_slots-1`).
    recurrent_slot: u16 = 0,
    /// Per-sequence PLE n-gram history (`prev[0..1]`).
    ple_history: ple.PleTokenHistory = .{},
    /// Physical QSA KV block IDs allocated to this sequence (`ceil(seq_len / kv_block_tokens)`).
    kv_blocks: std.ArrayList(u32) = .empty,

    pub fn numBlocks(self: *const RequestSlot) usize {
        return self.kv_blocks.items.len;
    }
};

/// Continuous-batching scheduler & ref-counted Copy-on-Write paged QSA KV + GDN slot manager (`C = 1..256`).
pub const BatchScheduler = struct {
    allocator: std.mem.Allocator,
    max_slots: u16,
    total_kv_blocks: u32,
    slots: []RequestSlot,
    free_kv_blocks: std.ArrayList(u32),
    block_ref_counts: []u16,
    slot_block_refs: []u16,
    active_unique_blocks: usize = 0,
    active_count: usize = 0,

    pub fn init(allocator: std.mem.Allocator, max_slots: u16, total_kv_blocks: u32) !BatchScheduler {
        if (max_slots == 0 or max_slots > max_batch_slots) return error.InvalidBatchLimit;
        const slots = try allocator.alloc(RequestSlot, max_slots);
        errdefer allocator.free(slots);
        for (slots, 0..) |*s, idx| {
            s.* = .{
                .slot_id = @intCast(idx),
                .recurrent_slot = @intCast(idx),
            };
        }

        const ref_counts = try allocator.alloc(u16, total_kv_blocks);
        errdefer allocator.free(ref_counts);
        @memset(ref_counts, 0);

        const slot_refs = try allocator.alloc(u16, total_kv_blocks);
        errdefer allocator.free(slot_refs);
        @memset(slot_refs, 0);

        var free_blocks: std.ArrayList(u32) = .empty;
        errdefer free_blocks.deinit(allocator);
        try free_blocks.ensureTotalCapacity(allocator, total_kv_blocks);
        // Push in reverse so low block IDs are handed out first for locality.
        var b: u32 = total_kv_blocks;
        while (b > 0) {
            b -= 1;
            free_blocks.appendAssumeCapacity(b);
        }

        return .{
            .allocator = allocator,
            .max_slots = max_slots,
            .total_kv_blocks = total_kv_blocks,
            .slots = slots,
            .free_kv_blocks = free_blocks,
            .block_ref_counts = ref_counts,
            .slot_block_refs = slot_refs,
            .active_unique_blocks = 0,
            .active_count = 0,
        };
    }

    pub fn deinit(self: *BatchScheduler) void {
        for (self.slots) |*s| {
            s.kv_blocks.deinit(self.allocator);
        }
        self.allocator.free(self.slots);
        self.free_kv_blocks.deinit(self.allocator);
        self.allocator.free(self.block_ref_counts);
        self.allocator.free(self.slot_block_refs);
        self.* = undefined;
    }

    pub fn freeKvBlocks(self: *const BatchScheduler) usize {
        return self.free_kv_blocks.items.len;
    }

    pub fn blockRefCount(self: *const BatchScheduler, blk_id: u32) u16 {
        return self.block_ref_counts[blk_id];
    }

    pub fn isBlockShared(self: *const BatchScheduler, blk_id: u32) bool {
        return self.block_ref_counts[blk_id] > 1;
    }

    /// Allocate one free physical KV block with `ref_count = 1`.
    pub fn allocBlock(self: *BatchScheduler) !u32 {
        if (self.free_kv_blocks.items.len == 0) return error.OutOfKvBlocks;
        const blk_id = self.free_kv_blocks.pop().?;
        if (self.block_ref_counts[blk_id] != 0) @panic("allocBlock on non-zero refcount KV block");
        self.block_ref_counts[blk_id] = 1;
        return blk_id;
    }

    /// Increment reference count on an already-allocated physical KV block (`ref_count >= 1`).
    pub fn retainBlock(self: *BatchScheduler, blk_id: u32) void {
        if (blk_id >= self.total_kv_blocks) @panic("retainBlock KV block ID out of bounds");
        const rc = self.block_ref_counts[blk_id];
        if (rc == 0) @panic("retainBlock on unallocated KV block");
        if (rc == std.math.maxInt(u16)) @panic("KV block refcount overflow");
        self.block_ref_counts[blk_id] = rc + 1;
    }

    /// Decrement reference count on a physical KV block and recycle it to `free_kv_blocks` ONLY when `ref_count` hits 0.
    pub fn releaseBlock(self: *BatchScheduler, blk_id: u32) void {
        if (blk_id >= self.total_kv_blocks) @panic("releaseBlock KV block ID out of bounds");
        const rc = self.block_ref_counts[blk_id];
        if (rc == 0) @panic("releaseBlock underflow on free KV block");
        self.block_ref_counts[blk_id] = rc - 1;
        if (rc == 1) {
            self.free_kv_blocks.appendAssumeCapacity(blk_id);
        }
    }

    fn pinSlotBlock(self: *BatchScheduler, blk_id: u32) void {
        const rc = self.slot_block_refs[blk_id];
        if (rc == std.math.maxInt(u16)) @panic("KV slot_block_refs overflow");
        if (rc == 0) self.active_unique_blocks += 1;
        self.slot_block_refs[blk_id] = rc + 1;
    }

    fn unpinSlotBlock(self: *BatchScheduler, blk_id: u32) void {
        const rc = self.slot_block_refs[blk_id];
        if (rc == 0) @panic("KV slot_block_refs underflow");
        self.slot_block_refs[blk_id] = rc - 1;
        if (rc == 1) self.active_unique_blocks -= 1;
    }

    /// Zero-copy attach a slice of retained physical block IDs to `slot_id`, incrementing each block's refcount.
    pub fn attachSharedBlocks(self: *BatchScheduler, slot_id: u16, blocks: []const u32) !void {
        const s = &self.slots[slot_id];
        try s.kv_blocks.ensureTotalCapacity(self.allocator, blocks.len);
        for (s.kv_blocks.items) |old_blk| {
            self.unpinSlotBlock(old_blk);
            self.releaseBlock(old_blk);
        }
        s.kv_blocks.clearRetainingCapacity();
        for (blocks) |blk_id| {
            self.retainBlock(blk_id);
            self.pinSlotBlock(blk_id);
            s.kv_blocks.appendAssumeCapacity(blk_id);
        }
    }

    /// Release all physical KV blocks attached to `slot_id` without releasing the slot itself.
    pub fn releaseSlotBlocks(self: *BatchScheduler, slot_id: u16) void {
        const s = &self.slots[slot_id];
        for (s.kv_blocks.items) |blk_id| {
            self.unpinSlotBlock(blk_id);
            self.releaseBlock(blk_id);
        }
        s.kv_blocks.clearRetainingCapacity();
    }

    /// Release any trailing physical KV blocks on `slot_id` beyond `keep_seq_len` (e.g. after speculative rollback).
    pub fn truncateSlotKv(self: *BatchScheduler, slot_id: u16, keep_seq_len: u32) void {
        const s = &self.slots[slot_id];
        const keep_blocks = (@as(usize, keep_seq_len) + kv_block_tokens - 1) / kv_block_tokens;
        while (s.kv_blocks.items.len > keep_blocks) {
            const blk_id = s.kv_blocks.pop().?;
            self.unpinSlotBlock(blk_id);
            self.releaseBlock(blk_id);
        }
    }

    pub const CowSwap = struct {
        old_phys: u32,
        new_phys: u32,
    };

    /// Copy-on-Write unshare `logical_blk_idx` on `slot_id` if its physical block has `ref_count > 1`.
    /// Returns `{ old_phys, new_phys }` when replaced (`old_phys` still has `ref_count >= 1` so caller can copy safely).
    pub fn cowReplaceBlock(self: *BatchScheduler, slot_id: u16, logical_blk_idx: usize) !?CowSwap {
        const s = &self.slots[slot_id];
        if (logical_blk_idx >= s.kv_blocks.items.len) return null;
        const old_phys = s.kv_blocks.items[logical_blk_idx];
        if (self.block_ref_counts[old_phys] <= 1) return null;

        const new_phys = try self.allocBlock();
        s.kv_blocks.items[logical_blk_idx] = new_phys;
        self.pinSlotBlock(new_phys);
        self.unpinSlotBlock(old_phys);
        self.releaseBlock(old_phys);
        return .{ .old_phys = old_phys, .new_phys = new_phys };
    }

    /// Exact `O(1)` count of distinct physical KV blocks pinned by active (`state != .free`) slots.
    /// `total_kv_blocks - activeUniqueBlocks()` equals free blocks + all blocks exclusively held by `PrefixStateCache`.
    pub inline fn activeUniqueBlocks(self: *const BatchScheduler) usize {
        return self.active_unique_blocks;
    }

    /// Count total free blocks needed (new tail blocks + CoW unshare blocks) before writing positions `[first_write_pos .. target_seq_len)`.
    pub fn blocksNeededForWrite(
        self: *const BatchScheduler,
        slot_id: u16,
        first_write_pos: u32,
        target_seq_len: u32,
    ) usize {
        const s = &self.slots[slot_id];
        const needed_blocks = (@as(usize, target_seq_len) + kv_block_tokens - 1) / kv_block_tokens;
        const add_count = if (needed_blocks > s.kv_blocks.items.len) needed_blocks - s.kv_blocks.items.len else 0;
        const first_blk: usize = @as(usize, first_write_pos) / kv_block_tokens;
        const check_end: usize = @min(needed_blocks, s.kv_blocks.items.len);
        var cow_count: usize = 0;
        if (first_blk < check_end) {
            for (s.kv_blocks.items[first_blk..check_end]) |phys| {
                if (self.block_ref_counts[phys] > 1) cow_count += 1;
            }
        }
        return add_count + cow_count;
    }

    pub fn acquireSlot(self: *BatchScheduler, max_new_tokens: u32) !u16 {
        for (self.slots) |*s| {
            if (s.state == .free) {
                s.state = .prefill;
                s.seq_len = 0;
                s.max_new_tokens = max_new_tokens;
                s.generated_tokens = 0;
                s.ple_history.reset();
                s.kv_blocks.clearRetainingCapacity();
                self.active_count += 1;
                return s.slot_id;
            }
        }
        return error.NoFreeSlots;
    }

    /// Ensure enough paged QSA KV blocks are allocated for `target_seq_len` tokens.
    pub fn ensureKvCapacity(self: *BatchScheduler, slot_id: u16, target_seq_len: u32) !void {
        const s = &self.slots[slot_id];
        const needed_blocks = (@as(usize, target_seq_len) + kv_block_tokens - 1) / kv_block_tokens;
        if (needed_blocks <= s.kv_blocks.items.len) return;

        const add_count = needed_blocks - s.kv_blocks.items.len;
        if (add_count > self.free_kv_blocks.items.len) return error.OutOfKvBlocks;

        try s.kv_blocks.ensureTotalCapacity(self.allocator, needed_blocks);
        for (0..add_count) |_| {
            const blk_id = self.allocBlock() catch unreachable;
            self.pinSlotBlock(blk_id);
            s.kv_blocks.appendAssumeCapacity(blk_id);
        }
    }

    pub fn releaseSlot(self: *BatchScheduler, slot_id: u16) void {
        const s = &self.slots[slot_id];
        if (s.state == .free) return;
        self.releaseSlotBlocks(slot_id);
        s.state = .free;
        s.seq_len = 0;
        s.generated_tokens = 0;
        self.active_count -= 1;
    }

    /// GPU bytes per physical 16-token KV block across all 10 QSA layers (K + V + paged indexer `raw_k` & `blk_k`)
    /// plus optional 1-layer MTP paged KV + indexer (`37 KiB/block`).
    pub fn kvBlockBytesAllLayers(kv_mode: specs.KvCacheMode, include_mtp: bool) usize {
        const qsa_kv_blk = kv_block_tokens * kv_mode.bytesPerTokenAllLayers();
        const qsa_idx_blk = Arch.qsaIndexerBytesPerBlockAllLayers(kv_block_tokens); // 50 KiB / block
        const mtp_blk: usize = if (include_mtp)
            (2 * Arch.qsa_num_kv_heads * kv_block_tokens * Arch.qsa_head_dim * 2) + Arch.qsaIdxTotalBlockBytesPerLayer(kv_block_tokens)
        else
            0;
        return qsa_kv_blk + qsa_idx_blk + mtp_blk;
    }

    /// Compute a UMA-safe physical KV block count (`<= desired_blocks`, `>= min_blocks_for_one_seq`)
    /// accounting for QSA K/V + paged 50 KiB/block indexer (+ optional 37 KiB/block MTP pool).
    /// When `strict_budget` is true (explicit `--memory-cap-mib`), returns `error.MemoryCapTooSmall` if even one
    /// sequence of `max_seq_len` plus `reserved_bytes` cannot fit within `budget_bytes`.
    pub fn computeCheckedTotalKvBlocks(
        desired_blocks: u32,
        max_seq_len: u32,
        kv_mode: specs.KvCacheMode,
        include_mtp: bool,
        budget_bytes: u64,
        reserved_bytes: u64,
        strict_budget: bool,
    ) !u32 {
        const blk_sz: u32 = @intCast(kv_block_tokens);
        const min_blocks: u32 = @max(@as(u32, 1), (max_seq_len + blk_sz - 1) / blk_sz);
        const target_desired: u32 = @max(desired_blocks, min_blocks);
        const per_blk: u64 = kvBlockBytesAllLayers(kv_mode, include_mtp);
        if (per_blk == 0) return target_desired;
        if (budget_bytes == 0 or budget_bytes <= reserved_bytes) {
            if (strict_budget) return error.MemoryCapTooSmall;
            return min_blocks;
        }
        const avail_bytes: u64 = budget_bytes - reserved_bytes;
        const fit_blocks_u64: u64 = avail_bytes / per_blk;
        const fit_blocks: u32 = if (fit_blocks_u64 > std.math.maxInt(u32)) std.math.maxInt(u32) else @intCast(fit_blocks_u64);
        if (strict_budget and fit_blocks < min_blocks) return error.MemoryCapTooSmall;
        if (fit_blocks >= target_desired) return target_desired;
        return @max(min_blocks, fit_blocks);
    }

    pub fn computeSafeTotalKvBlocks(
        desired_blocks: u32,
        max_seq_len: u32,
        kv_mode: specs.KvCacheMode,
        include_mtp: bool,
        budget_bytes: u64,
        reserved_bytes: u64,
    ) u32 {
        return computeCheckedTotalKvBlocks(
            desired_blocks,
            max_seq_len,
            kv_mode,
            include_mtp,
            budget_bytes,
            reserved_bytes,
            false,
        ) catch unreachable;
    }

    /// Total GPU bytes needed for GDN FP32 states + paged QSA KV + paged QSA indexer pool (+ optional MTP pool).
    pub fn estimateStateBytesEx(self: *const BatchScheduler, kv_mode: specs.KvCacheMode, fp32_gdn: bool, include_mtp: bool) usize {
        const gdn_bytes = @as(usize, self.max_slots) * Arch.gdnStateBytesPerSeq(fp32_gdn);
        const kv_bytes = @as(usize, self.total_kv_blocks) * kvBlockBytesAllLayers(kv_mode, include_mtp);
        return gdn_bytes + kv_bytes;
    }

    /// Total GPU bytes needed for GDN FP32 states + paged QSA KV + paged QSA indexer pool at this scheduler config.
    pub fn estimateStateBytes(self: *const BatchScheduler, kv_mode: specs.KvCacheMode, fp32_gdn: bool) usize {
        return self.estimateStateBytesEx(kv_mode, fp32_gdn, false);
    }
};

test "BatchScheduler manages C=16..256 slots and paged QSA KV blocks cleanly" {
    const allocator = std.testing.allocator;
    // Simulate C=16 concurrent coding agents with 8K tokens each (16 * 512 = 8192 blocks of 16 tokens).
    var sched = try BatchScheduler.init(allocator, 16, 8192);
    defer sched.deinit();

    var ids: [16]u16 = undefined;
    for (0..16) |i| {
        ids[i] = try sched.acquireSlot(512);
        try sched.ensureKvCapacity(ids[i], 8192);
        try std.testing.expectEqual(@as(usize, 512), sched.slots[ids[i]].numBlocks());
    }
    try std.testing.expectEqual(@as(usize, 16), sched.active_count);
    try std.testing.expectEqual(@as(usize, 0), sched.freeKvBlocks());
    try std.testing.expectError(error.NoFreeSlots, sched.acquireSlot(64));

    // Release half and verify exact block reclamation with zero leaks.
    for (0..8) |i| {
        sched.releaseSlot(ids[i]);
    }
    try std.testing.expectEqual(@as(usize, 8), sched.active_count);
    try std.testing.expectEqual(@as(usize, 4096), sched.freeKvBlocks());

    // Sanity check memory footprint for C=16 x 8K (BF16 KV + 50 KiB/blk paged indexer + FP32 GDN):
    // 0.94 GiB GDN + 2.50 GiB KV + 0.39 GiB Indexer = 3.83 GiB!
    const bytes = sched.estimateStateBytes(.bf16, true);
    try std.testing.expect(bytes > 3 * 1024 * 1024 * 1024 and bytes < 4 * 1024 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 170 * 1024 + 50 * 1024), BatchScheduler.kvBlockBytesAllLayers(.q8, false));
    try std.testing.expectEqual(@as(usize, 170 * 1024 + 50 * 1024 + 37 * 1024), BatchScheduler.kvBlockBytesAllLayers(.q8, true));
}

test "BatchScheduler ref-counted CoW sharing, blocksNeededForWrite, and UMA auto-sizing" {
    const allocator = std.testing.allocator;
    var sched = try BatchScheduler.init(allocator, 8, 512);
    defer sched.deinit();

    // 1. Slot 0 allocates 130 blocks (2070 tokens -> P % 16 == 6 != 0)
    const s0 = try sched.acquireSlot(64);
    try sched.ensureKvCapacity(s0, 2070);
    try std.testing.expectEqual(@as(usize, 130), sched.slots[s0].numBlocks());
    try std.testing.expectEqual(@as(usize, 512 - 130), sched.freeKvBlocks());

    // Retain all 130 blocks as a zero-copy prefix cache entry
    const snap = try allocator.dupe(u32, sched.slots[s0].kv_blocks.items);
    defer allocator.free(snap);
    for (snap) |b| sched.retainBlock(b);

    // Attach to 3 additional concurrent slots (4 total + snapshot = refcount 5)
    var sids = [_]u16{ s0, 0, 0, 0 };
    for (1..4) |i| {
        sids[i] = try sched.acquireSlot(64);
        try sched.attachSharedBlocks(sids[i], snap);
    }
    try std.testing.expectEqual(@as(usize, 512 - 130), sched.freeKvBlocks());
    for (snap) |b| try std.testing.expectEqual(@as(u16, 5), sched.blockRefCount(b));

    // Partial tail write at pos=2070 (block 129, shared) needs 1 CoW block
    try std.testing.expectEqual(@as(usize, 1), sched.blocksNeededForWrite(s0, 2070, 2071));
    // Aligned write starting at pos=2080 (new block 130) needs 1 new block, 0 CoW
    try std.testing.expectEqual(@as(usize, 1), sched.blocksNeededForWrite(s0, 2080, 2081));
    // MTP boundary patch at pos=2063 (block 128, shared) + suffix to 2080 needs 2 CoW (128, 129) + 0 new = 2
    try std.testing.expectEqual(@as(usize, 2), sched.blocksNeededForWrite(s0, 2063, 2080));

    // Simulate CoW unshare on tail block 129 for all 4 slots
    for (sids) |sid| {
        const sw = (try sched.cowReplaceBlock(sid, 129)).?;
        try std.testing.expect(sw.old_phys != sw.new_phys);
    }
    // 130 shared/cached + 4 private tail blocks = 134 blocks total (vs 4 * 130 = 520 unshared!)
    // Active slots uniquely pin 129 shared blocks + 4 private tail blocks = 133 blocks (`snap[129]` is cache-only!)
    try std.testing.expectEqual(@as(usize, 512 - 134), sched.freeKvBlocks());
    try std.testing.expectEqual(@as(usize, 133), sched.activeUniqueBlocks());
    try std.testing.expectEqual(@as(u16, 5), sched.blockRefCount(snap[0]));
    try std.testing.expectEqual(@as(u16, 1), sched.blockRefCount(snap[129]));

    // Simulate speculative verify overshoot across a 16-token boundary on s0 (e.g. 2070 + 14 -> 2084 = 131 blocks),
    // then rollback to 2072 (`130` blocks) via `truncateSlotKv` -> immediately frees the overshot block!
    try sched.ensureKvCapacity(s0, 2084);
    try std.testing.expectEqual(@as(usize, 131), sched.slots[s0].numBlocks());
    try std.testing.expectEqual(@as(usize, 512 - 135), sched.freeKvBlocks());
    sched.truncateSlotKv(s0, 2072);
    try std.testing.expectEqual(@as(usize, 130), sched.slots[s0].numBlocks());
    try std.testing.expectEqual(@as(usize, 512 - 134), sched.freeKvBlocks());

    // Release all slots + snapshot -> 0 leaks!
    for (sids) |sid| sched.releaseSlot(sid);
    try std.testing.expectEqual(@as(usize, 0), sched.activeUniqueBlocks());
    try std.testing.expectEqual(@as(usize, 512 - 130), sched.freeKvBlocks());
    for (snap) |b| sched.releaseBlock(b);
    try std.testing.expectEqual(@as(usize, 512), sched.freeKvBlocks());
    for (0..512) |b| try std.testing.expectEqual(@as(u16, 0), sched.blockRefCount(@intCast(b)));

    // 2. UMA safe block sizing accounts for 50 KiB/blk paged indexer and enforces explicit strict caps
    const cap_blks = BatchScheduler.computeSafeTotalKvBlocks(
        8 * 65536, // desired: 8 slots x 1M ctx
        1_048_576,
        .q8,
        false,
        96 * 1024 * 1024 * 1024, // 96 GiB budget
        26 * 1024 * 1024 * 1024, // 26 GiB reserved (weights + GDN + scratch)
    );
    // 70 GiB / 220 KiB per block = 333,596 blocks (>= 65,536 for 1M seq, < 524,288 desired)
    try std.testing.expect(cap_blks >= 65536 and cap_blks < 8 * 65536);
    try std.testing.expect(@as(u64, cap_blks) * BatchScheduler.kvBlockBytesAllLayers(.q8, false) <= 70 * 1024 * 1024 * 1024);
    try std.testing.expectError(
        error.MemoryCapTooSmall,
        BatchScheduler.computeCheckedTotalKvBlocks(
            65536,
            1_048_576,
            .q8,
            false,
            30 * 1024 * 1024 * 1024, // 30 GiB explicit cap cannot fit 26 GiB reserved + ~13.75 GiB 1M Q8 seq!
            26 * 1024 * 1024 * 1024,
            true,
        ),
    );
}
