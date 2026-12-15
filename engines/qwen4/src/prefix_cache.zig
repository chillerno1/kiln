const std = @import("std");
const specs = @import("specs.zig");
const metal = @import("metal.zig");
const ple_mod = @import("ple.zig");
const sched_mod = @import("scheduler.zig");
const dflash2_mod = @import("dflash2.zig");
const engine_mod = @import("engine.zig");

const Arch = specs.Arch;

pub const PrefixEntry = struct {
    tokens: []u32,
    next_token: u32,
    kv_mode: specs.KvCacheMode,
    last_used_tick: u64,

    // Target recurrent & PLE state (fixed-size regardless of context length)
    gdn_ssm: []u8, // [30, 32, 128, 128] F32 (~60 MiB)
    gdn_conv: []u8, // [30, 3, 8192] BF16 (~1.41 MiB)
    ple_conv: []u8, // [9, 8192] BF16 (144 KiB)
    ple_history: ple_mod.PleTokenHistory,

    // Zero-copy retained physical KV block IDs in `eng.scheduler`.
    // Covers ALL 10 QSA layers (`qsa_k_pool`, `qsa_v_pool`, `qsa_idx_raw_k`, `qsa_idx_blk_k`)
    // AND optional 1-layer MTP (`k_pool`, `v_pool`, `idx_raw_k`, `idx_blk_k`)!
    kv_blocks: []u32,

    // Optional DFlash2 5-layer sliding-window KV ring (`[5, 2048, 256] BF16` each, fixed 10 MiB)
    has_dflash: bool = false,
    dflash_k: ?[]u8 = null,
    dflash_v: ?[]u8 = null,

    // Optional MTP boundary metadata (1-layer KV + indexer live zero-copy in `kv_blocks`!)
    has_mtp: bool = false,
    mtp_pos_offset: i32 = 0,
    mtp_last_target_hc: ?[]u8 = null, // [8192] BF16 (row P-1 of target hc_hidden)
    mtp_hc_carry: ?[]u8 = null, // [8192] BF16 (row P-1 of MTP output hc)
    mtp_first_draft_tok: u32 = 0,

    fn freeHeapFields(self: *PrefixEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.gdn_ssm);
        allocator.free(self.gdn_conv);
        allocator.free(self.ple_conv);
        allocator.free(self.kv_blocks);
        if (self.dflash_k) |b| allocator.free(b);
        if (self.dflash_v) |b| allocator.free(b);
        if (self.mtp_last_target_hc) |b| allocator.free(b);
        if (self.mtp_hc_carry) |b| allocator.free(b);
        self.* = undefined;
    }

    pub fn deinit(self: *PrefixEntry, allocator: std.mem.Allocator, sched: ?*sched_mod.BatchScheduler) void {
        if (sched) |sc| {
            for (self.kv_blocks) |blk_id| sc.releaseBlock(blk_id);
        } else {
            std.debug.assert(self.kv_blocks.len == 0);
        }
        self.freeHeapFields(allocator);
    }

    pub fn numKvBlocks(self: *const PrefixEntry) usize {
        return self.kv_blocks.len;
    }

    /// Host heap bytes owned by this entry (fixed ~61.5 MiB recurrent state; 0 bytes duplicated for KV/indexer!).
    pub fn totalBytes(self: *const PrefixEntry) usize {
        var n: usize = self.tokens.len * 4 + self.gdn_ssm.len + self.gdn_conv.len +
            self.ple_conv.len + self.kv_blocks.len * 4;
        if (self.dflash_k) |b| n += b.len;
        if (self.dflash_v) |b| n += b.len;
        if (self.mtp_last_target_hc) |b| n += b.len;
        if (self.mtp_hc_carry) |b| n += b.len;
        return n;
    }
};

pub const RestoreResult = struct {
    matched_tokens: usize = 0,
    exact_next_token: ?u32 = null,
};

/// Bounded LRU exact-prefix recurrent + zero-copy CoW paged-KV state cache (`<50 ms` TTFT on repeated prompts / multi-turn chat!).
pub const PrefixStateCache = struct {
    pub const max_safe_entries: usize = 32_768;

    allocator: std.mem.Allocator,
    max_entries: usize,
    min_prefix_tokens: usize = 16,
    tick: u64 = 0,
    entries: std.ArrayList(PrefixEntry) = .empty,

    pub fn init(allocator: std.mem.Allocator, max_entries: usize) PrefixStateCache {
        return .{
            .allocator = allocator,
            .max_entries = @min(max_entries, max_safe_entries),
        };
    }

    pub fn deinit(self: *PrefixStateCache, sched: ?*sched_mod.BatchScheduler) void {
        for (self.entries.items) |*e| e.deinit(self.allocator, sched);
        self.entries.deinit(self.allocator);
    }

    pub fn clear(self: *PrefixStateCache, sched: *sched_mod.BatchScheduler) void {
        for (self.entries.items) |*e| e.deinit(self.allocator, sched);
        self.entries.clearRetainingCapacity();
    }

    pub fn count(self: *const PrefixStateCache) usize {
        return self.entries.items.len;
    }

    pub fn totalBytes(self: *const PrefixStateCache) usize {
        var sum: usize = 0;
        for (self.entries.items) |*e| sum += e.totalBytes();
        return sum;
    }

    /// Evict cached entries in LRU order (preferring entries that immediately free >= 1 physical block)
    /// until `sched.freeKvBlocks() >= target_free_blocks` or the cache is empty. Returns evicted count.
    pub fn evictUntilFreeBlocks(
        self: *PrefixStateCache,
        sched: *sched_mod.BatchScheduler,
        target_free_blocks: usize,
    ) usize {
        var evicted: usize = 0;
        while (sched.freeKvBlocks() < target_free_blocks and self.entries.items.len > 0) {
            var best_reclaim_idx: ?usize = null;
            var best_reclaim_tick: u64 = std.math.maxInt(u64);
            var lru_idx: usize = 0;
            var lru_tick: u64 = self.entries.items[0].last_used_tick;

            for (self.entries.items, 0..) |*e, idx| {
                if (e.last_used_tick < lru_tick) {
                    lru_tick = e.last_used_tick;
                    lru_idx = idx;
                }
                var has_reclaimable = false;
                for (e.kv_blocks) |blk_id| {
                    if (sched.blockRefCount(blk_id) == 1) {
                        has_reclaimable = true;
                        break;
                    }
                }
                if (has_reclaimable and e.last_used_tick < best_reclaim_tick) {
                    best_reclaim_tick = e.last_used_tick;
                    best_reclaim_idx = idx;
                }
            }

            const victim = best_reclaim_idx orelse lru_idx;
            self.entries.items[victim].deinit(self.allocator, sched);
            _ = self.entries.swapRemove(victim);
            evicted += 1;
        }
        return evicted;
    }

    fn reclaimHookFn(raw: *anyopaque, eng: *engine_mod.Engine, needed_free_blocks: usize) usize {
        const self: *PrefixStateCache = @ptrCast(@alignCast(raw));
        return self.evictUntilFreeBlocks(&eng.scheduler, needed_free_blocks);
    }

    /// Register this cache as `eng`'s automatic on-demand block pressure reclaimer.
    /// Caller must ensure `self` stays at a stable address and call `eng.clearBlockReclaimHook()` before destroying `self`.
    pub fn attachReclaimHook(self: *PrefixStateCache, eng: *engine_mod.Engine) void {
        eng.setBlockReclaimHook(.{
            .ctx = self,
            .reclaim_fn = reclaimHookFn,
        });
    }

    /// Find the longest cached entry whose full token slice is a prefix of `tokens`.
    pub fn findBestMatch(self: *PrefixStateCache, tokens: []const u32, kv_mode: specs.KvCacheMode, want_dflash: bool, want_mtp: bool) ?usize {
        return self.findBestMatchEx(tokens, kv_mode, want_dflash, want_mtp, 0);
    }

    pub fn findBestMatchEx(
        self: *PrefixStateCache,
        tokens: []const u32,
        kv_mode: specs.KvCacheMode,
        want_dflash: bool,
        want_mtp: bool,
        want_mtp_pos_offset: i32,
    ) ?usize {
        if (self.max_entries == 0 or tokens.len < self.min_prefix_tokens) return null;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.entries.items, 0..) |*e, idx| {
            if (e.kv_mode != kv_mode) continue;
            if (want_dflash and !e.has_dflash) continue;
            if (want_mtp and (!e.has_mtp or e.mtp_pos_offset != want_mtp_pos_offset)) continue;
            if (e.tokens.len > tokens.len) continue;
            if (e.tokens.len <= best_len) continue;
            if (std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                best_len = e.tokens.len;
                best_idx = idx;
            }
        }
        if (best_idx) |bi| {
            self.tick += 1;
            self.entries.items[bi].last_used_tick = self.tick;
        }
        return best_idx;
    }

    /// Pick an existing entry index to replace in-place (or evict if full):
    /// 1. If a strict prefix of `tokens` exists (same conversation advancing to a longer turn) and either
    ///    it is an incremental extension (`prefix_len * 2 >= tokens.len`) or the cache is at capacity,
    ///    supersede that longest strict-prefix entry in-place so busy multi-turn agents occupy 1 slot
    ///    each and never evict sleeping concurrent conversations!
    /// 2. Otherwise, if at capacity, evict the global LRU entry.
    pub fn chooseVictimIndex(
        entries: []const PrefixEntry,
        max_entries: usize,
        tokens: []const u32,
        kv_mode: specs.KvCacheMode,
        has_dflash: bool,
        has_mtp: bool,
    ) ?usize {
        var best_prefix_idx: ?usize = null;
        var best_prefix_len: usize = 0;
        for (entries, 0..) |*e, idx| {
            if (e.kv_mode != kv_mode) continue;
            if (e.has_dflash != has_dflash or e.has_mtp != has_mtp) continue;
            if (e.tokens.len >= tokens.len) continue;
            if (e.tokens.len <= best_prefix_len) continue;
            if (std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                best_prefix_len = e.tokens.len;
                best_prefix_idx = idx;
            }
        }
        if (best_prefix_idx) |pi| {
            if (best_prefix_len * 2 >= tokens.len or entries.len >= max_entries) {
                return pi;
            }
        }
        if (entries.len >= max_entries and entries.len > 0) {
            var victim: usize = 0;
            var min_tick = entries[0].last_used_tick;
            for (entries[1..], 1..) |*e, idx| {
                if (e.last_used_tick < min_tick) {
                    min_tick = e.last_used_tick;
                    victim = idx;
                }
            }
            return victim;
        }
        return null;
    }

    fn buildSnapshotEntry(
        self: *PrefixStateCache,
        eng: *const engine_mod.Engine,
        slot_id: u16,
        tokens: []const u32,
        next_token: u32,
        last_target_hc_row: ?[]const u8,
        num_blks: usize,
        tick: u64,
    ) !PrefixEntry {
        const slot = &eng.scheduler.slots[slot_id];
        const s: usize = slot_id;
        const ms: usize = eng.cfg.max_slots;
        const gdn_slot_bytes = Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const gdn_conv_slot_bytes = Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
        const ple_slot_bytes = Arch.ple_conv_state_len * Arch.hc_dim * 2;

        const tok_copy = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(tok_copy);
        const gdn_ssm = try self.allocator.alloc(u8, Arch.num_gdn_layers * gdn_slot_bytes);
        errdefer self.allocator.free(gdn_ssm);
        const gdn_conv = try self.allocator.alloc(u8, Arch.num_gdn_layers * gdn_conv_slot_bytes);
        errdefer self.allocator.free(gdn_conv);
        const ple_conv = try self.allocator.alloc(u8, ple_slot_bytes);
        errdefer self.allocator.free(ple_conv);
        const kv_blocks = try self.allocator.dupe(u32, slot.kv_blocks.items[0..num_blks]);
        errdefer self.allocator.free(kv_blocks);

        // Copy 30 GDN SSM + conv states + 1 PLE conv state from bank 0 (~61.5 MiB fixed!)
        const ssm_src: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.gdn_ssm_state[0].?).?);
        const conv_src: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.gdn_conv_state[0].?).?);
        for (0..Arch.num_gdn_layers) |gi| {
            const off_s = (gi * ms + s) * gdn_slot_bytes;
            @memcpy(gdn_ssm[gi * gdn_slot_bytes .. (gi + 1) * gdn_slot_bytes], ssm_src[off_s .. off_s + gdn_slot_bytes]);
            const off_c = (gi * ms + s) * gdn_conv_slot_bytes;
            @memcpy(gdn_conv[gi * gdn_conv_slot_bytes .. (gi + 1) * gdn_conv_slot_bytes], conv_src[off_c .. off_c + gdn_conv_slot_bytes]);
        }
        const ple_src: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.ple_conv_state[0].?).?);
        @memcpy(ple_conv, ple_src[s * ple_slot_bytes .. (s + 1) * ple_slot_bytes]);

        var has_dflash = false;
        var df_k: ?[]u8 = null;
        var df_v: ?[]u8 = null;
        errdefer if (df_k) |b| self.allocator.free(b);
        errdefer if (df_v) |b| self.allocator.free(b);

        if (eng.dflash2) |*df| {
            const slot_stride = dflash2_mod.DFlash2Arch.window_size * dflash2_mod.DFlash2Arch.kv_dim * 2;
            const layer_stride = @as(usize, df.max_slots) * slot_stride;
            const alloc_k = try self.allocator.alloc(u8, dflash2_mod.DFlash2Arch.num_layers * slot_stride);
            df_k = alloc_k;
            const alloc_v = try self.allocator.alloc(u8, dflash2_mod.DFlash2Arch.num_layers * slot_stride);
            df_v = alloc_v;
            const src_k: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(df.k_ring).?);
            const src_v: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(df.v_ring).?);
            for (0..dflash2_mod.DFlash2Arch.num_layers) |l| {
                const src_off = l * layer_stride + s * slot_stride;
                @memcpy(alloc_k[l * slot_stride .. (l + 1) * slot_stride], src_k[src_off .. src_off + slot_stride]);
                @memcpy(alloc_v[l * slot_stride .. (l + 1) * slot_stride], src_v[src_off .. src_off + slot_stride]);
            }
            has_dflash = true;
        }

        var has_mtp = false;
        var mtp_pos_offset: i32 = 0;
        var mlhc: ?[]u8 = null;
        var mcarry: ?[]u8 = null;
        var mtp_first_draft: u32 = 0;
        errdefer if (mlhc) |b| self.allocator.free(b);
        errdefer if (mcarry) |b| self.allocator.free(b);

        if (eng.mtp) |*m| {
            if (last_target_hc_row) |lhc| {
                const alloc_lhc = try self.allocator.dupe(u8, lhc);
                mlhc = alloc_lhc;
                const alloc_carry = try self.allocator.alloc(u8, Arch.hc_dim * 2);
                mcarry = alloc_carry;
                const carry_src: [*]const u8 = @ptrCast(metal.q4_metal_buf_ptr(m.hc_carry_buf).?);
                @memcpy(alloc_carry, carry_src[0 .. Arch.hc_dim * 2]);

                has_mtp = true;
                mtp_pos_offset = m.pos_offset;
                mtp_first_draft = m.first_draft_tok;
            }
        }

        return .{
            .tokens = tok_copy,
            .next_token = next_token,
            .kv_mode = eng.cfg.kv_mode,
            .last_used_tick = tick,
            .gdn_ssm = gdn_ssm,
            .gdn_conv = gdn_conv,
            .ple_conv = ple_conv,
            .ple_history = slot.ple_history,
            .kv_blocks = kv_blocks,
            .has_dflash = has_dflash,
            .dflash_k = df_k,
            .dflash_v = df_v,
            .has_mtp = has_mtp,
            .mtp_pos_offset = mtp_pos_offset,
            .mtp_last_target_hc = mlhc,
            .mtp_hc_carry = mcarry,
            .mtp_first_draft_tok = mtp_first_draft,
        };
    }

    /// Snapshot `slot_id` (at `seq_len == tokens.len`) into the LRU cache via zero-copy ref-counted KV blocks.
    pub fn saveFromSlot(
        self: *PrefixStateCache,
        eng: *engine_mod.Engine,
        slot_id: u16,
        tokens: []const u32,
        next_token: u32,
        last_target_hc_row: ?[]const u8,
    ) !void {
        if (self.max_entries == 0 or tokens.len < self.min_prefix_tokens) return;
        const slot = &eng.scheduler.slots[slot_id];
        if (slot.seq_len != tokens.len) return;

        const will_have_dflash = (eng.dflash2 != null);
        const will_have_mtp = (eng.mtp != null and last_target_hc_row != null);
        const mtp_pos_off: i32 = if (will_have_mtp) eng.mtp.?.pos_offset else 0;

        // Avoid duplicate snapshot of exact same token sequence + compatible state flags
        for (self.entries.items) |*e| {
            if (e.kv_mode == eng.cfg.kv_mode and
                e.has_dflash == will_have_dflash and
                e.has_mtp == will_have_mtp and
                (!will_have_mtp or e.mtp_pos_offset == mtp_pos_off) and
                e.tokens.len == tokens.len and
                std.mem.eql(u32, e.tokens, tokens))
            {
                self.tick += 1;
                e.last_used_tick = self.tick;
                return;
            }
        }

        // Flush pending speculative rollback / DFlash2 context / MTP extend so bank 0 and KV are exact
        eng.flushPendingSpec(slot_id);

        const P = tokens.len;
        const mtp_extra: usize = if (will_have_mtp) @intCast(@max(mtp_pos_off, 0)) else 0;
        const num_blks = (P + mtp_extra + sched_mod.kv_block_tokens - 1) / sched_mod.kv_block_tokens;
        if (slot.kv_blocks.items.len < num_blks) return error.IncompleteKvBlocks;

        // Build snapshot entry and reserve ArrayList capacity BEFORE evicting any victim or retaining KV blocks,
        // with a single ownership boundary so partial OOM never double-frees or drops an existing victim entry.
        const next_tick = self.tick + 1;
        var entry = try self.buildSnapshotEntry(eng, slot_id, tokens, next_token, last_target_hc_row, num_blks, next_tick);
        var entry_uncommitted = true;
        errdefer if (entry_uncommitted) entry.freeHeapFields(self.allocator);

        const victim_opt = chooseVictimIndex(self.entries.items, self.max_entries, tokens, eng.cfg.kv_mode, will_have_dflash, will_have_mtp);
        if (victim_opt == null) {
            try self.entries.ensureUnusedCapacity(self.allocator, 1);
        }
        if (victim_opt) |victim| {
            self.entries.items[victim].deinit(self.allocator, &eng.scheduler);
            _ = self.entries.swapRemove(victim);
        }

        self.tick = next_tick;
        for (entry.kv_blocks) |blk_id| {
            eng.scheduler.retainBlock(blk_id);
        }
        entry_uncommitted = false;
        self.entries.appendAssumeCapacity(entry);
    }

    /// Zero-copy restore the longest matching prefix of `tokens` into an acquired `slot_id`.
    /// Returns `matched_tokens` (0 on miss) and `exact_next_token` if `matched_tokens == tokens.len`.
    pub fn restoreToSlot(
        self: *PrefixStateCache,
        eng: *engine_mod.Engine,
        slot_id: u16,
        tokens: []const u32,
    ) !RestoreResult {
        return self.restoreToSlotEx(eng, slot_id, tokens, tokens);
    }

    /// `restoreToSlot` matching on `key_tokens` (multimodal prompts key `<|image_pad|>` rows by image
    /// content hash) while patching the MTP boundary with the real vocabulary id from `real_tokens`.
    pub fn restoreToSlotEx(
        self: *PrefixStateCache,
        eng: *engine_mod.Engine,
        slot_id: u16,
        key_tokens: []const u32,
        real_tokens: []const u32,
    ) !RestoreResult {
        std.debug.assert(real_tokens.len == key_tokens.len);
        const tokens = key_tokens;
        const want_df = (eng.dflash2 != null);
        const want_mtp = (eng.mtp != null);
        const want_mtp_off: i32 = if (eng.mtp) |m| m.pos_offset else 0;
        const idx = self.findBestMatchEx(tokens, eng.cfg.kv_mode, want_df, want_mtp, want_mtp_off) orelse return .{};
        const e = &self.entries.items[idx];
        const P = e.tokens.len;
        const exact_next = e.next_token;
        const ple_hist = e.ple_history;
        const has_mtp = e.has_mtp;
        const mtp_first_draft = e.mtp_first_draft_tok;

        // Zero-copy attach all retained physical KV + indexer blocks (QSA 10L + MTP 1L)!
        try eng.scheduler.attachSharedBlocks(slot_id, e.kv_blocks);
        errdefer eng.clearSlotStateKeepAcquired(slot_id);
        eng.syncSlotBlockTable(slot_id);

        const s: usize = slot_id;
        const ms: usize = eng.cfg.max_slots;
        const gdn_slot_bytes = Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
        const gdn_conv_slot_bytes = Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
        const ple_slot_bytes = Arch.ple_conv_state_len * Arch.hc_dim * 2;

        // Restore 30 GDN SSM + conv states + 1 PLE conv state into bank 0
        const ssm_dst: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.gdn_ssm_state[0].?).?);
        const conv_dst: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.gdn_conv_state[0].?).?);
        for (0..Arch.num_gdn_layers) |gi| {
            const off_s = (gi * ms + s) * gdn_slot_bytes;
            @memcpy(ssm_dst[off_s .. off_s + gdn_slot_bytes], e.gdn_ssm[gi * gdn_slot_bytes .. (gi + 1) * gdn_slot_bytes]);
            const off_c = (gi * ms + s) * gdn_conv_slot_bytes;
            @memcpy(conv_dst[off_c .. off_c + gdn_conv_slot_bytes], e.gdn_conv[gi * gdn_conv_slot_bytes .. (gi + 1) * gdn_conv_slot_bytes]);
        }
        const ple_dst: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.ple_conv_state[0].?).?);
        @memcpy(ple_dst[s * ple_slot_bytes .. (s + 1) * ple_slot_bytes], e.ple_conv);

        // Restore DFlash2 ring if attached
        if (eng.dflash2) |*df| {
            if (e.has_dflash) {
                const slot_stride = dflash2_mod.DFlash2Arch.window_size * dflash2_mod.DFlash2Arch.kv_dim * 2;
                const layer_stride = @as(usize, df.max_slots) * slot_stride;
                const dst_k: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(df.k_ring).?);
                const dst_v: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(df.v_ring).?);
                for (0..dflash2_mod.DFlash2Arch.num_layers) |l| {
                    const dst_off = l * layer_stride + s * slot_stride;
                    @memcpy(dst_k[dst_off .. dst_off + slot_stride], e.dflash_k.?[l * slot_stride .. (l + 1) * slot_stride]);
                    @memcpy(dst_v[dst_off .. dst_off + slot_stride], e.dflash_v.?[l * slot_stride .. (l + 1) * slot_stride]);
                }
            }
        }

        // Restore MTP boundary state (and CoW-patch position `P - 1` when extending suffix!)
        // Copy `mtp_last_target_hc` to stack BEFORE `patchMtpBoundaryToken` so even if block-pressure
        // eviction removes `e` from `self.entries`, there is zero use-after-free!
        if (eng.mtp) |*m| {
            if (has_mtp) {
                if (P == tokens.len) {
                    const carry_dst: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(m.hc_carry_buf).?);
                    @memcpy(carry_dst[0 .. Arch.hc_dim * 2], e.mtp_hc_carry.?);
                    m.first_draft_tok = mtp_first_draft;
                    m.has_first_draft = true;
                    m.pending_extend_len = 0;
                } else {
                    var last_hc_local: [Arch.hc_dim * 2]u8 = undefined;
                    @memcpy(&last_hc_local, e.mtp_last_target_hc.?[0 .. Arch.hc_dim * 2]);
                    // Rewrite MTP position `P - 1` with `(tokens[P], last_target_hc)` after CoW-unsharing its block!
                    try eng.patchMtpBoundaryToken(slot_id, @intCast(P - 1), real_tokens[P], &last_hc_local);
                }
            }
        }

        const slot = &eng.scheduler.slots[slot_id];
        slot.ple_history = ple_hist;
        slot.seq_len = @intCast(P);
        slot.state = if (P == tokens.len) .decode else .prefill;
        eng.slot_state_bank[slot_id] = 0;

        return .{
            .matched_tokens = P,
            .exact_next_token = if (P == tokens.len) exact_next else null,
        };
    }
};

test "PrefixStateCache supersedes same-conversation strict prefixes without evicting sleeping agents" {
    const allocator = std.testing.allocator;
    var entries: std.ArrayList(PrefixEntry) = .empty;
    defer {
        for (entries.items) |*e| allocator.free(e.tokens);
        entries.deinit(allocator);
    }

    const makeDummy = struct {
        fn mk(alloc: std.mem.Allocator, toks: []const u32, tick: u64) !PrefixEntry {
            return .{
                .tokens = try alloc.dupe(u32, toks),
                .next_token = 0,
                .kv_mode = .q8,
                .last_used_tick = tick,
                .gdn_ssm = &.{},
                .gdn_conv = &.{},
                .ple_conv = &.{},
                .ple_history = .{},
                .kv_blocks = &.{},
                .has_dflash = true,
            };
        }
    }.mk;

    // 4-slot cache: sleeping parent (agent 0) + 3 active sub-agents (agents 1..3)
    const max_entries: usize = 4;
    var tick: u64 = 1;
    try entries.append(allocator, try makeDummy(allocator, &.{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 }, tick));
    tick += 1;

    var agent_seqs: [3]std.ArrayList(u32) = .{ .empty, .empty, .empty };
    defer for (&agent_seqs) |*s| s.deinit(allocator);
    for (0..3) |a| {
        for (0..10) |k| try agent_seqs[a].append(allocator, @intCast((a + 1) * 1000 + k));
        try entries.append(allocator, try makeDummy(allocator, agent_seqs[a].items, tick));
        tick += 1;
    }

    // Advance all 3 sub-agents by 20 turns each (60 saves total inside a 4-slot cache!)
    for (0..20) |turn| {
        for (0..3) |a| {
            try agent_seqs[a].append(allocator, @intCast(50_000 + turn * 10 + a));
            try agent_seqs[a].append(allocator, @intCast(60_000 + turn * 10 + a));
            if (PrefixStateCache.chooseVictimIndex(entries.items, max_entries, agent_seqs[a].items, .q8, true, false)) |v| {
                allocator.free(entries.items[v].tokens);
                _ = entries.swapRemove(v);
            }
            try entries.append(allocator, try makeDummy(allocator, agent_seqs[a].items, tick));
            tick += 1;
        }
    }

    // Cache stays at 4 entries AND sleeping parent (token 10..19) is STILL intact!
    try std.testing.expectEqual(@as(usize, 4), entries.items.len);
    var found_parent = false;
    for (entries.items) |*e| {
        if (e.tokens.len == 10 and e.tokens[0] == 10 and e.tokens[9] == 19) found_parent = true;
    }
    try std.testing.expect(found_parent);
}

test "PrefixStateCache zero-copy CoW save/restore, block-pressure LRU eviction, and zero-leak deinit" {
    @setEvalBranchQuota(10000);
    const safetensors = @import("safetensors.zig");
    const allocator = std.testing.allocator;

    const lib_path: [:0]const u8 = if (safetensors.fileExists("zig-out/bin/kiln_qwen4.metallib"))
        "zig-out/bin/kiln_qwen4.metallib"
    else if (safetensors.fileExists("./kiln_qwen4.metallib"))
        "./kiln_qwen4.metallib"
    else
        return error.MetallibNotFound;

    const ctx = metal.q4_metal_init(lib_path.ptr) orelse return error.MetalInitFailed;
    defer metal.q4_metal_free(ctx);

    const max_slots: u16 = 6;
    const max_seq_len: u32 = 5120;
    const total_kv_blocks: u32 = 320;
    const kv_mode: specs.KvCacheMode = .q8;
    const blk_sz: u32 = @intCast(sched_mod.kv_block_tokens);
    const max_blks_per_seq: u32 = (max_seq_len + blk_sz - 1) / blk_sz;
    const ms: usize = max_slots;

    const gdn_ssm_bytes = Arch.num_gdn_layers * ms * Arch.gdn_num_v_heads * Arch.gdn_v_head_dim * Arch.gdn_k_head_dim * 4;
    const gdn_conv_bytes = Arch.num_gdn_layers * ms * Arch.gdn_conv_state_len * Arch.gdn_conv_dim * 2;
    const ple_conv_bytes = ms * Arch.ple_conv_state_len * Arch.hc_dim * 2;
    const kv_blk_bytes = Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * kv_mode.slotHeadBytes();
    const qsa_kv_bytes = Arch.num_qsa_layers * @as(usize, total_kv_blocks) * kv_blk_bytes;
    const raw_blk_bytes = Arch.qsaIdxRawBlockBytesPerLayer(sched_mod.kv_block_tokens);
    const blk_blk_bytes = Arch.qsaIdxBlkBlockBytesPerLayer(sched_mod.kv_block_tokens);
    const qsa_raw_bytes = Arch.num_qsa_layers * @as(usize, total_kv_blocks) * raw_blk_bytes;
    const qsa_blk_bytes = Arch.num_qsa_layers * @as(usize, total_kv_blocks) * blk_blk_bytes;

    const gdn_ssm_buf = metal.q4_metal_alloc_shared(ctx, gdn_ssm_bytes) orelse return error.MetalAllocFailed;
    defer metal.q4_metal_buf_free(gdn_ssm_buf);
    const gdn_conv_buf = metal.q4_metal_alloc_shared(ctx, gdn_conv_bytes) orelse return error.MetalAllocFailed;
    defer metal.q4_metal_buf_free(gdn_conv_buf);
    const ple_conv_buf = metal.q4_metal_alloc_shared(ctx, ple_conv_bytes) orelse return error.MetalAllocFailed;
    defer metal.q4_metal_buf_free(ple_conv_buf);
    const qsa_k_buf = metal.q4_metal_alloc_shared(ctx, qsa_kv_bytes) orelse return error.MetalAllocFailed;
    defer metal.q4_metal_buf_free(qsa_k_buf);
    const qsa_v_buf = metal.q4_metal_alloc_shared(ctx, qsa_kv_bytes) orelse return error.MetalAllocFailed;
    defer metal.q4_metal_buf_free(qsa_v_buf);
    const qsa_raw_buf = metal.q4_metal_alloc_shared(ctx, qsa_raw_bytes) orelse return error.MetalAllocFailed;
    defer metal.q4_metal_buf_free(qsa_raw_buf);
    const qsa_blk_buf = metal.q4_metal_alloc_shared(ctx, qsa_blk_bytes) orelse return error.MetalAllocFailed;
    defer metal.q4_metal_buf_free(qsa_blk_buf);
    const btbl_buf = metal.q4_metal_alloc_shared(ctx, ms * @as(usize, max_blks_per_seq) * 4) orelse return error.MetalAllocFailed;
    defer metal.q4_metal_buf_free(btbl_buf);

    @memset(@as([*]u8, @ptrCast(metal.q4_metal_buf_ptr(gdn_ssm_buf).?))[0..gdn_ssm_bytes], 0);
    @memset(@as([*]u8, @ptrCast(metal.q4_metal_buf_ptr(gdn_conv_buf).?))[0..gdn_conv_bytes], 0);
    @memset(@as([*]u8, @ptrCast(metal.q4_metal_buf_ptr(ple_conv_buf).?))[0..ple_conv_bytes], 0);
    @memset(@as([*]u8, @ptrCast(metal.q4_metal_buf_ptr(btbl_buf).?))[0 .. ms * @as(usize, max_blks_per_seq) * 4], 0);

    const slot_banks = try allocator.alloc(u1, ms);
    defer allocator.free(slot_banks);
    @memset(slot_banks, 0);

    var eng: engine_mod.Engine = undefined;
    eng.allocator = allocator;
    eng.cfg = .{
        .max_slots = max_slots,
        .max_seq_len = max_seq_len,
        .total_kv_blocks = total_kv_blocks,
        .kv_mode = kv_mode,
    };
    eng.ctx = ctx;
    eng.scheduler = try sched_mod.BatchScheduler.init(allocator, max_slots, total_kv_blocks);
    defer eng.scheduler.deinit();
    eng.max_blocks_per_seq = max_blks_per_seq;
    eng.gdn_ssm_state = .{ gdn_ssm_buf, null };
    eng.gdn_conv_state = .{ gdn_conv_buf, null };
    eng.ple_conv_state = .{ ple_conv_buf, null };
    eng.slot_state_bank = slot_banks;
    const slot_spans = try allocator.alloc(u8, ms);
    defer allocator.free(slot_spans);
    @memset(slot_spans, 0);
    eng.slot_mrope_spans = slot_spans;
    eng.mrope_active_slots = 0;
    eng.pending_rollback = .{};
    eng.pending_dflash_ctx = .{};
    eng.qsa_k_pool = qsa_k_buf;
    eng.qsa_v_pool = qsa_v_buf;
    eng.qsa_idx_raw_k = qsa_raw_buf;
    eng.qsa_idx_blk_k = qsa_blk_buf;
    eng.block_tables = btbl_buf;
    eng.block_reclaim_hook = null;
    eng.dflash2 = null;
    eng.mtp = null;

    var cache = PrefixStateCache.init(allocator, 4);
    defer cache.deinit(&eng.scheduler);
    cache.attachReclaimHook(&eng);
    defer eng.clearBlockReclaimHook();

    // 1. Save a 2055-token prefix (`P % 16 == 7 != 0`, 129 physical blocks) and verify zero-copy sharing + CoW tail copy across 4 concurrent slots!
    const P1: usize = 2055;
    const blks1: usize = (P1 + sched_mod.kv_block_tokens - 1) / sched_mod.kv_block_tokens; // 129
    const p1_toks = try allocator.alloc(u32, P1);
    defer allocator.free(p1_toks);
    for (0..P1) |i| p1_toks[i] = @intCast(10_000 + i);

    const s0 = try eng.scheduler.acquireSlot(64);
    try eng.prepareKvWrite(s0, 0, @intCast(P1));
    eng.scheduler.slots[s0].seq_len = @intCast(P1);

    // Stamp unique deterministic byte patterns into tail physical block 128 across all 10 QSA layers (K, V, idx_raw, idx_blk) + GDN/PLE
    const tail_phys = eng.scheduler.slots[s0].kv_blocks.items[blks1 - 1];
    const k_pool_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_k_pool).?);
    const v_pool_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_v_pool).?);
    const raw_pool_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_idx_raw_k).?);
    const blk_pool_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.qsa_idx_blk_k).?);
    const kv_l_stride = @as(usize, total_kv_blocks) * kv_blk_bytes;
    const raw_l_stride = @as(usize, total_kv_blocks) * raw_blk_bytes;
    const blk_l_stride = @as(usize, total_kv_blocks) * blk_blk_bytes;
    for (0..Arch.num_qsa_layers) |qi| {
        @memset(k_pool_u8[qi * kv_l_stride + @as(usize, tail_phys) * kv_blk_bytes ..][0..kv_blk_bytes], @intCast(0x10 + qi));
        @memset(v_pool_u8[qi * kv_l_stride + @as(usize, tail_phys) * kv_blk_bytes ..][0..kv_blk_bytes], @intCast(0x30 + qi));
        @memset(raw_pool_u8[qi * raw_l_stride + @as(usize, tail_phys) * raw_blk_bytes ..][0..raw_blk_bytes], @intCast(0x50 + qi));
        @memset(blk_pool_u8[qi * blk_l_stride + @as(usize, tail_phys) * blk_blk_bytes ..][0..blk_blk_bytes], @intCast(0x70 + qi));
    }
    const ple_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(eng.ple_conv_state[0].?).?);
    const ple_slot_bytes = Arch.ple_conv_state_len * Arch.hc_dim * 2;
    @memset(ple_u8[@as(usize, s0) * ple_slot_bytes ..][0..ple_slot_bytes], 0xAB);

    try cache.saveFromSlot(&eng, s0, p1_toks, 4242, null);
    try std.testing.expectEqual(@as(usize, 1), cache.count());
    try std.testing.expectEqual(blks1, cache.entries.items[0].numKvBlocks());
    // Zero-copy entry holds ONLY fixed ~61.5 MiB recurrent state (NO heap KV/indexer copies!)
    try std.testing.expect(cache.entries.items[0].totalBytes() < 64 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, total_kv_blocks - blks1), eng.scheduler.freeKvBlocks());

    // Restore zero-copy onto 3 more concurrent slots (4 total + cache = refcount 5)
    var sids = [_]u16{ s0, 0, 0, 0 };
    for (1..4) |i| {
        sids[i] = try eng.scheduler.acquireSlot(64);
        const rr = try cache.restoreToSlot(&eng, sids[i], p1_toks);
        try std.testing.expectEqual(P1, rr.matched_tokens);
        try std.testing.expectEqual(@as(?u32, 4242), rr.exact_next_token);
        try std.testing.expectEqual(@as(u8, 0xAB), ple_u8[@as(usize, sids[i]) * ple_slot_bytes]);
    }
    // 0 extra physical blocks consumed for 3 concurrent restores!
    try std.testing.expectEqual(@as(usize, total_kv_blocks - blks1), eng.scheduler.freeKvBlocks());
    for (cache.entries.items[0].kv_blocks) |b| try std.testing.expectEqual(@as(u16, 5), eng.scheduler.blockRefCount(b));

    // Write at `pos = 2055` (`P1 % 16 != 0`) on all 4 slots -> CoW-unshares ONLY tail block 128 on each slot!
    const btbl_u32: [*]const u32 = @ptrCast(@alignCast(metal.q4_metal_buf_ptr(eng.block_tables).?));
    for (sids, 0..) |sid, idx| {
        try eng.prepareKvWrite(sid, @intCast(P1), @intCast(P1 + 1));
        const new_tail = eng.scheduler.slots[sid].kv_blocks.items[blks1 - 1];
        try std.testing.expect(new_tail != tail_phys);
        try std.testing.expectEqual(@as(u16, 1), eng.scheduler.blockRefCount(new_tail));
        try std.testing.expectEqual(new_tail, btbl_u32[@as(usize, sid) * max_blks_per_seq + (blks1 - 1)]);
        // Verify byte-exact CoW copy across ALL 10 QSA layers (K, V, idx_raw, idx_blk)!
        for (0..Arch.num_qsa_layers) |qi| {
            try std.testing.expectEqual(@as(u8, @intCast(0x10 + qi)), k_pool_u8[qi * kv_l_stride + @as(usize, new_tail) * kv_blk_bytes]);
            try std.testing.expectEqual(@as(u8, @intCast(0x30 + qi)), v_pool_u8[qi * kv_l_stride + @as(usize, new_tail) * kv_blk_bytes]);
            try std.testing.expectEqual(@as(u8, @intCast(0x50 + qi)), raw_pool_u8[qi * raw_l_stride + @as(usize, new_tail) * raw_blk_bytes]);
            try std.testing.expectEqual(@as(u8, @intCast(0x70 + qi)), blk_pool_u8[qi * blk_l_stride + @as(usize, new_tail) * blk_blk_bytes]);
            // Mutate this slot's private tail block and prove cached tail block stays untouched
            k_pool_u8[qi * kv_l_stride + @as(usize, new_tail) * kv_blk_bytes] = @intCast(0xE0 + idx);
        }
    }
    // Cached original tail block is completely unmutated and has refcount == 1; blocks 0..127 stay refcount == 5!
    for (0..Arch.num_qsa_layers) |qi| {
        try std.testing.expectEqual(@as(u8, @intCast(0x10 + qi)), k_pool_u8[qi * kv_l_stride + @as(usize, tail_phys) * kv_blk_bytes]);
    }
    try std.testing.expectEqual(@as(u16, 5), eng.scheduler.blockRefCount(cache.entries.items[0].kv_blocks[0]));
    try std.testing.expectEqual(@as(u16, 1), eng.scheduler.blockRefCount(tail_phys));
    try std.testing.expectEqual(@as(usize, total_kv_blocks - blks1 - 4), eng.scheduler.freeKvBlocks());

    for (sids) |sid| eng.resetSlot(sid);
    cache.clear(&eng.scheduler);
    try std.testing.expectEqual(@as(usize, total_kv_blocks), eng.scheduler.freeKvBlocks());

    // 2. Aligned `P = 2048` (`P % 16 == 0`, 128 blocks): extending at `pos = 2048` does ZERO CoW copies!
    const P2: usize = 2048;
    const p2_toks = try allocator.alloc(u32, P2);
    defer allocator.free(p2_toks);
    for (0..P2) |i| p2_toks[i] = @intCast(20_000 + i);
    const sa = try eng.scheduler.acquireSlot(64);
    try eng.prepareKvWrite(sa, 0, @intCast(P2));
    eng.scheduler.slots[sa].seq_len = @intCast(P2);
    try cache.saveFromSlot(&eng, sa, p2_toks, 111, null);
    const sb = try eng.scheduler.acquireSlot(64);
    _ = try cache.restoreToSlot(&eng, sb, p2_toks);
    const free_before = eng.scheduler.freeKvBlocks();
    try eng.prepareKvWrite(sb, @intCast(P2), @intCast(P2 + 16));
    // Exactly 1 new block allocated, 0 CoW copies! Block 127 remains shared (refcount 3)!
    try std.testing.expectEqual(free_before - 1, eng.scheduler.freeKvBlocks());
    try std.testing.expectEqual(@as(u16, 3), eng.scheduler.blockRefCount(cache.entries.items[0].kv_blocks[127]));
    eng.resetSlot(sa);
    eng.resetSlot(sb);
    cache.clear(&eng.scheduler);
    try std.testing.expectEqual(@as(usize, total_kv_blocks), eng.scheduler.freeKvBlocks());

    // 3. Automatic Block-Pressure LRU Eviction + Ultra-Tight Self-Eviction (100% pool utilization!)
    const conv_len: usize = 2070; // 130 blocks, P % 16 == 6 != 0
    const conv_a = try allocator.alloc(u32, conv_len);
    defer allocator.free(conv_a);
    const conv_b = try allocator.alloc(u32, conv_len);
    defer allocator.free(conv_b);
    for (0..conv_len) |i| {
        conv_a[i] = @intCast(30_000 + i);
        conv_b[i] = @intCast(40_000 + i);
    }

    const s_a = try eng.scheduler.acquireSlot(64);
    try eng.prepareKvWrite(s_a, 0, @intCast(conv_len));
    eng.scheduler.slots[s_a].seq_len = @intCast(conv_len);
    try cache.saveFromSlot(&eng, s_a, conv_a, 1, null);
    eng.resetSlot(s_a);

    const s_b = try eng.scheduler.acquireSlot(64);
    try eng.prepareKvWrite(s_b, 0, @intCast(conv_len));
    eng.scheduler.slots[s_b].seq_len = @intCast(conv_len);
    try cache.saveFromSlot(&eng, s_b, conv_b, 2, null);
    eng.resetSlot(s_b);

    // 260 / 320 blocks pinned by Conv A (LRU) & Conv B (MRU) -> only 60 free!
    try std.testing.expectEqual(@as(usize, 2), cache.count());
    try std.testing.expectEqual(@as(usize, 60), eng.scheduler.freeKvBlocks());

    // Request needing 130 blocks triggers automatic LRU eviction of Conv A while keeping Conv B cached!
    const s_c = try eng.scheduler.acquireSlot(64);
    try eng.prepareKvWrite(s_c, 0, @intCast(conv_len));
    try std.testing.expectEqual(@as(usize, 1), cache.count());
    try std.testing.expectEqual(@as(u32, 40_000), cache.entries.items[0].tokens[0]);
    try std.testing.expectEqual(@as(usize, 60), eng.scheduler.freeKvBlocks());
    eng.resetSlot(s_c);

    // Ultra-tight 100% utilization: Conv B holds 130 blocks (190 free). Restore Conv B into s_d and extend by
    // 190 * 16 tokens (needs 190 new + 1 CoW = 191 > 190 free!). Reclaim evicts Conv B, dropping refcount 2 -> 1
    // so tail block is reused in-place with 0 CoW copy and allocation succeeds using all 320/320 blocks!
    const s_d = try eng.scheduler.acquireSlot(64);
    const rr_b = try cache.restoreToSlot(&eng, s_d, conv_b);
    try std.testing.expectEqual(conv_len, rr_b.matched_tokens);
    try eng.prepareKvWrite(s_d, @intCast(conv_len), @intCast(conv_len + 190 * sched_mod.kv_block_tokens));
    try std.testing.expectEqual(@as(usize, 0), cache.count());
    try std.testing.expectEqual(@as(usize, 0), eng.scheduler.freeKvBlocks());
    eng.resetSlot(s_d);

    // 4. Synthetic MTP paged pool CoW check: `P = 2048` (`P % 16 == 0`), boundary patch at `P - 1 = 2047`
    // MUST CoW-unshare block 127 across BOTH 10 QSA layers AND MTP `{k_pool, v_pool, idx_raw_k, idx_blk_k}`!
    {
        const mtp_mod = @import("mtp.zig");
        const mtp_kv_blk_bytes = Arch.qsa_num_kv_heads * sched_mod.kv_block_tokens * Arch.qsa_head_dim * 2;
        const mk_buf = metal.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * mtp_kv_blk_bytes) orelse return error.MetalAllocFailed;
        defer metal.q4_metal_buf_free(mk_buf);
        const mv_buf = metal.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * mtp_kv_blk_bytes) orelse return error.MetalAllocFailed;
        defer metal.q4_metal_buf_free(mv_buf);
        const mir_buf = metal.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * raw_blk_bytes) orelse return error.MetalAllocFailed;
        defer metal.q4_metal_buf_free(mir_buf);
        const mib_buf = metal.q4_metal_alloc_shared(ctx, @as(usize, total_kv_blocks) * blk_blk_bytes) orelse return error.MetalAllocFailed;
        defer metal.q4_metal_buf_free(mib_buf);
        const carry_buf = metal.q4_metal_alloc_shared(ctx, Arch.hc_dim * 2) orelse return error.MetalAllocFailed;
        defer metal.q4_metal_buf_free(carry_buf);

        var mtp_state: mtp_mod.MtpState = undefined;
        mtp_state.k_pool = mk_buf;
        mtp_state.v_pool = mv_buf;
        mtp_state.idx_raw_k = mir_buf;
        mtp_state.idx_blk_k = mib_buf;
        mtp_state.hc_carry_buf = carry_buf;
        mtp_state.pending_extend_len = 0;
        mtp_state.has_first_draft = true;
        mtp_state.first_draft_tok = 7777;
        mtp_state.pos_offset = 0;
        eng.mtp = mtp_state;
        defer eng.mtp = null;

        const carry_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(carry_buf).?);
        @memset(carry_u8[0 .. Arch.hc_dim * 2], 0x5C);
        var lhc_row: [Arch.hc_dim * 2]u8 = @splat(0x3A);

        const s_m0 = try eng.scheduler.acquireSlot(64);
        try eng.prepareKvWrite(s_m0, 0, @intCast(P2));
        eng.scheduler.slots[s_m0].seq_len = @intCast(P2);
        const b127_orig = eng.scheduler.slots[s_m0].kv_blocks.items[127];

        const mk_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(mk_buf).?);
        const mv_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(mv_buf).?);
        const mir_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(mir_buf).?);
        const mib_u8: [*]u8 = @ptrCast(metal.q4_metal_buf_ptr(mib_buf).?);
        @memset(mk_u8[@as(usize, b127_orig) * mtp_kv_blk_bytes ..][0..mtp_kv_blk_bytes], 0x91);
        @memset(mv_u8[@as(usize, b127_orig) * mtp_kv_blk_bytes ..][0..mtp_kv_blk_bytes], 0x92);
        @memset(mir_u8[@as(usize, b127_orig) * raw_blk_bytes ..][0..raw_blk_bytes], 0x93);
        @memset(mib_u8[@as(usize, b127_orig) * blk_blk_bytes ..][0..blk_blk_bytes], 0x94);

        try cache.saveFromSlot(&eng, s_m0, p2_toks, 8888, &lhc_row);
        try std.testing.expectEqual(@as(usize, 1), cache.count());
        try std.testing.expect(cache.entries.items[0].has_mtp);
        try std.testing.expect(cache.entries.items[0].totalBytes() < 64 * 1024 * 1024);

        // Zero carry buffer, restore exact match into s_m1 -> restores carry & first_draft_tok zero-copy!
        @memset(carry_u8[0 .. Arch.hc_dim * 2], 0);
        eng.mtp.?.first_draft_tok = 0;
        const s_m1 = try eng.scheduler.acquireSlot(64);
        const rr_m = try cache.restoreToSlot(&eng, s_m1, p2_toks);
        try std.testing.expectEqual(P2, rr_m.matched_tokens);
        try std.testing.expectEqual(@as(?u32, 8888), rr_m.exact_next_token);
        try std.testing.expectEqual(@as(u32, 7777), eng.mtp.?.first_draft_tok);
        try std.testing.expectEqual(@as(u8, 0x5C), carry_u8[0]);

        // CoW-prepare MTP boundary position `P2 - 1 = 2047` on s_m1 -> unshares block 127 & copies all 4 MTP pools!
        try eng.prepareKvWrite(s_m1, @intCast(P2 - 1), @intCast(P2));
        const b127_new = eng.scheduler.slots[s_m1].kv_blocks.items[127];
        try std.testing.expect(b127_new != b127_orig);
        try std.testing.expectEqual(@as(u8, 0x91), mk_u8[@as(usize, b127_new) * mtp_kv_blk_bytes]);
        try std.testing.expectEqual(@as(u8, 0x92), mv_u8[@as(usize, b127_new) * mtp_kv_blk_bytes]);
        try std.testing.expectEqual(@as(u8, 0x93), mir_u8[@as(usize, b127_new) * raw_blk_bytes]);
        try std.testing.expectEqual(@as(u8, 0x94), mib_u8[@as(usize, b127_new) * blk_blk_bytes]);
        try std.testing.expectEqual(@as(u16, 3), eng.scheduler.blockRefCount(cache.entries.items[0].kv_blocks[126]));
        try std.testing.expectEqual(@as(u16, 2), eng.scheduler.blockRefCount(b127_orig));
        try std.testing.expectEqual(@as(u16, 1), eng.scheduler.blockRefCount(b127_new));

        // OOM safety across every allocation site in `saveFromSlot` (including MTP fields & `entries` growth):
        // must never double-free, leak heap memory, or leak KV block refcounts!
        var saw_oom = false;
        var saw_ok = false;
        for (0..9) |fail_idx| {
            var failing = std.testing.FailingAllocator.init(allocator, .{ .fail_index = fail_idx });
            var oom_cache = PrefixStateCache.init(failing.allocator(), 4);
            defer oom_cache.deinit(&eng.scheduler);
            if (oom_cache.saveFromSlot(&eng, s_m0, p2_toks, 8888, &lhc_row)) |_| {
                saw_ok = true;
                try std.testing.expectEqual(@as(usize, 1), oom_cache.count());
            } else |err| {
                try std.testing.expectEqual(error.OutOfMemory, err);
                saw_oom = true;
                try std.testing.expectEqual(@as(usize, 0), oom_cache.count());
            }
        }
        try std.testing.expect(saw_oom and saw_ok);

        eng.resetSlot(s_m0);
        eng.resetSlot(s_m1);
        cache.clear(&eng.scheduler);
    }

    // Zero block leaks after everything releases!
    try std.testing.expectEqual(@as(usize, total_kv_blocks), eng.scheduler.freeKvBlocks());
    for (0..total_kv_blocks) |b| try std.testing.expectEqual(@as(u16, 0), eng.scheduler.blockRefCount(@intCast(b)));
}
