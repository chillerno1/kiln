//! Paged KV block allocator and fixed recurrent-state slot manager for
//! pure-attention, sliding-window, and hybrid SSM/GDN + attention engines.
const std = @import("std");

pub const max_batch_slots: usize = 256;
pub const default_block_tokens: u32 = 16;

pub const KvCodec = enum {
    bf16,
    q8,
    q4,
    /// Asymmetric 8-bit K (phase/exponent sensitive) + 4-bit V (kb/upstream/techniques/kv-cache/hadamard-q4-and-k8v4-kv-formats.md)
    k8v4,

    /// Bytes per token for one KV layer (K + V + group=32 scales).
    pub fn bytesPerTokenLayer(self: KvCodec, n_kv_heads: u32, head_dim: u32) usize {
        const elems = @as(usize, n_kv_heads) * @as(usize, head_dim);
        const groups = (elems + 31) / 32;
        return switch (self) {
            .bf16 => elems * 2 * 2,
            .q8 => (elems * 1 + groups * 2) * 2,
            .q4 => (elems / 2 + groups * 4) * 2,
            .k8v4 => (elems * 1 + groups * 2) + (elems / 2 + groups * 4),
        };
    }
};

pub const SlotState = enum(u8) {
    free = 0,
    prefill = 1,
    decode = 2,
};

pub const SequenceSlot = struct {
    slot_id: u16,
    state: SlotState = .free,
    seq_len: u32 = 0,
    max_new_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    recurrent_slot: u16,
    kv_blocks: std.ArrayList(u32) = .empty,

    pub fn numBlocks(self: *const SequenceSlot) usize {
        return self.kv_blocks.items.len;
    }
};

pub const PagedKvScheduler = struct {
    allocator: std.mem.Allocator,
    max_slots: u16,
    block_tokens: u32 = default_block_tokens,
    total_kv_blocks: u32,
    slots: []SequenceSlot,
    free_kv_blocks: std.ArrayList(u32),
    block_ref_counts: []u16,
    active_count: usize = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        max_slots: u16,
        total_kv_blocks: u32,
        block_tokens: u32,
    ) !PagedKvScheduler {
        if (max_slots == 0 or max_slots > max_batch_slots or block_tokens == 0) {
            return error.InvalidSchedulerConfig;
        }
        const slots = try allocator.alloc(SequenceSlot, max_slots);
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

        var free_blocks: std.ArrayList(u32) = .empty;
        errdefer free_blocks.deinit(allocator);
        try free_blocks.ensureTotalCapacity(allocator, total_kv_blocks);
        var b: u32 = total_kv_blocks;
        while (b > 0) {
            b -= 1;
            free_blocks.appendAssumeCapacity(b);
        }

        return .{
            .allocator = allocator,
            .max_slots = max_slots,
            .block_tokens = block_tokens,
            .total_kv_blocks = total_kv_blocks,
            .slots = slots,
            .free_kv_blocks = free_blocks,
            .block_ref_counts = ref_counts,
        };
    }

    pub fn deinit(self: *PagedKvScheduler) void {
        for (self.slots) |*s| s.kv_blocks.deinit(self.allocator);
        self.allocator.free(self.slots);
        self.free_kv_blocks.deinit(self.allocator);
        self.allocator.free(self.block_ref_counts);
        self.* = undefined;
    }

    pub fn freeBlocks(self: *const PagedKvScheduler) usize {
        return self.free_kv_blocks.items.len;
    }

    pub fn blockRefCount(self: *const PagedKvScheduler, blk_id: u32) u16 {
        return self.block_ref_counts[blk_id];
    }

    pub fn isBlockShared(self: *const PagedKvScheduler, blk_id: u32) bool {
        return self.block_ref_counts[blk_id] > 1;
    }

    pub fn allocBlock(self: *PagedKvScheduler) !u32 {
        if (self.free_kv_blocks.items.len == 0) return error.OutOfKvBlocks;
        const blk_id = self.free_kv_blocks.pop().?;
        if (self.block_ref_counts[blk_id] != 0) @panic("allocBlock on non-zero refcount KV block");
        self.block_ref_counts[blk_id] = 1;
        return blk_id;
    }

    pub fn retainBlock(self: *PagedKvScheduler, blk_id: u32) void {
        if (blk_id >= self.total_kv_blocks) @panic("retainBlock KV block ID out of bounds");
        const rc = self.block_ref_counts[blk_id];
        if (rc == 0) @panic("retainBlock on unallocated KV block");
        if (rc == std.math.maxInt(u16)) @panic("KV block refcount overflow");
        self.block_ref_counts[blk_id] = rc + 1;
    }

    pub fn releaseBlock(self: *PagedKvScheduler, blk_id: u32) void {
        if (blk_id >= self.total_kv_blocks) @panic("releaseBlock KV block ID out of bounds");
        const rc = self.block_ref_counts[blk_id];
        if (rc == 0) @panic("releaseBlock underflow on free KV block");
        self.block_ref_counts[blk_id] = rc - 1;
        if (rc == 1) {
            self.free_kv_blocks.appendAssumeCapacity(blk_id);
        }
    }

    /// Zero-copy attach a slice of retained physical block IDs to `slot_id`.
    pub fn attachSharedBlocks(self: *PagedKvScheduler, slot_id: u16, blocks: []const u32) !void {
        const s = &self.slots[slot_id];
        try s.kv_blocks.ensureTotalCapacity(self.allocator, blocks.len);
        for (s.kv_blocks.items) |old_blk| self.releaseBlock(old_blk);
        s.kv_blocks.clearRetainingCapacity();
        for (blocks) |blk_id| {
            self.retainBlock(blk_id);
            s.kv_blocks.appendAssumeCapacity(blk_id);
        }
    }

    /// Count total free blocks needed (new tail blocks + CoW unshare blocks) before writing `[first_write_pos .. target_seq_len)`.
    pub fn blocksNeededForWrite(
        self: *const PagedKvScheduler,
        slot_id: u16,
        first_write_pos: u32,
        target_seq_len: u32,
    ) usize {
        const s = &self.slots[slot_id];
        const needed_blocks = (@as(usize, target_seq_len) + self.block_tokens - 1) / self.block_tokens;
        const add_count = if (needed_blocks > s.kv_blocks.items.len) needed_blocks - s.kv_blocks.items.len else 0;
        const first_blk = @as(usize, first_write_pos) / self.block_tokens;
        const check_end = @min(needed_blocks, s.kv_blocks.items.len);
        var cow_count: usize = 0;
        if (first_blk < check_end) {
            for (s.kv_blocks.items[first_blk..check_end]) |phys| {
                if (self.block_ref_counts[phys] > 1) cow_count += 1;
            }
        }
        return add_count + cow_count;
    }

    pub const CowSwap = struct {
        old_phys: u32,
        new_phys: u32,
    };

    /// Copy-on-Write unshare a single logical block on `slot_id` if its physical block has `ref_count > 1`.
    /// Returns `{ old_phys, new_phys }` when a fresh block was allocated (caller copies `old_phys -> new_phys`;
    /// `old_phys` still has `ref_count >= 1` so its data remains pinned during the copy), or `null` if already exclusive.
    pub fn cowReplaceBlock(self: *PagedKvScheduler, slot_id: u16, logical_blk_idx: usize) !?CowSwap {
        const s = &self.slots[slot_id];
        if (logical_blk_idx >= s.kv_blocks.items.len) return null;
        const old_phys = s.kv_blocks.items[logical_blk_idx];
        if (self.block_ref_counts[old_phys] <= 1) return null;
        const new_phys = try self.allocBlock();
        s.kv_blocks.items[logical_blk_idx] = new_phys;
        self.releaseBlock(old_phys);
        std.debug.assert(self.block_ref_counts[old_phys] >= 1);
        return .{ .old_phys = old_phys, .new_phys = new_phys };
    }

    /// Zero-preemption conservative admission check: verifies `prompt_len + reserve_tokens` fits before admitting.
    pub fn canAdmit(self: *const PagedKvScheduler, target_tokens: u32) bool {
        if (self.active_count >= self.max_slots) return false;
        const needed = (@as(usize, target_tokens) + self.block_tokens - 1) / self.block_tokens;
        return needed <= self.free_kv_blocks.items.len;
    }

    pub fn acquireSlot(self: *PagedKvScheduler, max_new_tokens: u32) !u16 {
        for (self.slots) |*s| {
            if (s.state == .free) {
                s.state = .prefill;
                s.seq_len = 0;
                s.max_new_tokens = max_new_tokens;
                s.generated_tokens = 0;
                s.kv_blocks.clearRetainingCapacity();
                self.active_count += 1;
                return s.slot_id;
            }
        }
        return error.NoFreeSlots;
    }

    pub fn ensureKvCapacity(self: *PagedKvScheduler, slot_id: u16, target_seq_len: u32) !void {
        const s = &self.slots[slot_id];
        const needed = (@as(usize, target_seq_len) + self.block_tokens - 1) / self.block_tokens;
        if (needed <= s.kv_blocks.items.len) return;

        const add_count = needed - s.kv_blocks.items.len;
        if (add_count > self.free_kv_blocks.items.len) return error.OutOfKvBlocks;

        try s.kv_blocks.ensureTotalCapacity(self.allocator, needed);
        for (0..add_count) |_| {
            s.kv_blocks.appendAssumeCapacity(self.allocBlock() catch unreachable);
        }
    }

    /// Release any trailing physical KV blocks on `slot_id` beyond `keep_seq_len` (e.g. after speculative rollback).
    pub fn truncateSlotKv(self: *PagedKvScheduler, slot_id: u16, keep_seq_len: u32) void {
        const s = &self.slots[slot_id];
        const keep_blocks = (@as(usize, keep_seq_len) + self.block_tokens - 1) / self.block_tokens;
        while (s.kv_blocks.items.len > keep_blocks) {
            const blk_id = s.kv_blocks.pop().?;
            self.releaseBlock(blk_id);
        }
    }

    pub fn releaseSlotBlocks(self: *PagedKvScheduler, slot_id: u16) void {
        const s = &self.slots[slot_id];
        for (s.kv_blocks.items) |blk_id| {
            self.releaseBlock(blk_id);
        }
        s.kv_blocks.clearRetainingCapacity();
    }

    pub fn releaseSlot(self: *PagedKvScheduler, slot_id: u16) void {
        const s = &self.slots[slot_id];
        if (s.state == .free) return;
        self.releaseSlotBlocks(slot_id);
        s.state = .free;
        s.seq_len = 0;
        s.generated_tokens = 0;
        self.active_count -= 1;
    }
};
