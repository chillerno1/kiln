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
        };
    }

    pub fn deinit(self: *PagedKvScheduler) void {
        for (self.slots) |*s| s.kv_blocks.deinit(self.allocator);
        self.allocator.free(self.slots);
        self.free_kv_blocks.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn freeBlocks(self: *const PagedKvScheduler) usize {
        return self.free_kv_blocks.items.len;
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
            s.kv_blocks.appendAssumeCapacity(self.free_kv_blocks.pop().?);
        }
    }

    pub fn releaseSlot(self: *PagedKvScheduler, slot_id: u16) void {
        const s = &self.slots[slot_id];
        if (s.state == .free) return;
        for (s.kv_blocks.items) |blk_id| {
            self.free_kv_blocks.appendAssumeCapacity(blk_id);
        }
        s.kv_blocks.clearRetainingCapacity();
        s.state = .free;
        s.seq_len = 0;
        s.generated_tokens = 0;
        self.active_count -= 1;
    }
};
