const std = @import("std");
const specs = @import("specs.zig");
const engine_mod = @import("engine.zig");

const Arch = specs.Arch;
const StateArena = engine_mod.StateArena;

/// Number of most-recent sliding-window KV positions retained per snapshot.
/// Inkling's sliding window is 1024 tokens and `kv_unpack_bf16` aligns `first_key`
/// down to a 32-key tile (`(pos -| 1023) & ~31`), so at most 1024 + 31 = 1055
/// positions prior to `seq_len` can ever be read; 1056 (33 * 32) covers all cases.
pub const slide_window_keep: u32 = 1056;

/// Default maximum total heap bytes cached across all prefix snapshots (8 GiB).
pub const default_max_cache_bytes: usize = 8 * 1024 * 1024 * 1024;

pub const EntryKind = enum(u8) {
    /// Shared leading system/tools/effort prefix boundary; protected from supersession by extensions.
    system_checkpoint = 0,
    /// End of prompt prefill (includes exact argmax `next_token` for 0-prefill exact retries).
    prompt_end = 1,
    /// End of assistant generation; never overwrites `prompt_end` so clients that strip
    /// reasoning or reformat tool calls still hit the preceding `prompt_end`.
    completion_end = 2,
};

pub const PrefixEntry = struct {
    tokens: []u32,
    next_token: ?u32,
    kv_mode: specs.KvCacheMode,
    kind: EntryKind,
    last_used_tick: u64,
    has_dspark: bool,

    // Full-attention KV for all 8 full visits: [0 .. tokens.len) contiguous.
    full_kv: []u8,

    // Sliding-window KV for all 40 sliding visits: logical [slide_start_pos .. tokens.len).
    slide_start_pos: u32,
    slide_len: u32,
    slide_kv: []u8,

    // Single active bank of conv states across all 48 visits * 4 tensors (~3.66 MiB).
    conv_state: []u8,

    // Optional DSpark context rings (3 layers * K/V) + last-token Markov rows_f.
    dspark_ctx_total: u32 = 0,
    dspark_start_pos: u32 = 0,
    dspark_len: u32 = 0,
    dspark_kv: ?[]u8 = null,
    dspark_rows_f: ?[]u8 = null,

    pub fn deinit(self: *PrefixEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.tokens);
        allocator.free(self.full_kv);
        allocator.free(self.slide_kv);
        allocator.free(self.conv_state);
        if (self.dspark_kv) |b| allocator.free(b);
        if (self.dspark_rows_f) |b| allocator.free(b);
        self.* = undefined;
    }

    pub fn totalBytes(self: *const PrefixEntry) usize {
        var n: usize = self.tokens.len * @sizeOf(u32) +
            self.full_kv.len +
            self.slide_kv.len +
            self.conv_state.len;
        if (self.dspark_kv) |b| n += b.len;
        if (self.dspark_rows_f) |b| n += b.len;
        return n;
    }
};

pub const RestoreResult = struct {
    matched_tokens: usize = 0,
    exact_next_token: ?u32 = null,
};

/// Compute exact heap byte footprint for a snapshot of `seq_len` tokens.
pub fn estimateSnapshotBytes(
    seq_len: usize,
    kv_mode: specs.KvCacheMode,
    conv_bank_bytes: usize,
    has_dspark: bool,
    dspark_ctx_total: u32,
) usize {
    const kv_elem = StateArena.kvBytesPerTokenPerTensor(kv_mode);
    const kv_sc = StateArena.kvScaleBytesPerTokenPerVisit(kv_mode);
    const per_visit_per_tok = 2 * kv_elem + kv_sc;

    const full_bytes = StateArena.num_full_visits * seq_len * per_visit_per_tok;
    const slide_len: usize = @min(seq_len, @as(usize, slide_window_keep));
    const slide_bytes = StateArena.num_sliding_visits * slide_len * per_visit_per_tok;

    var total: usize = seq_len * @sizeOf(u32) + full_bytes + slide_bytes + conv_bank_bytes;
    if (has_dspark) {
        const ds_len: usize = @min(@as(usize, dspark_ctx_total), @as(usize, StateArena.dspark_ctx_cap));
        total += Arch.dspark_layers * 2 * ds_len * (Arch.dkv * 2);
        total += Arch.hidden_size * 2;
    }
    return total;
}

/// Copy `count` logical ring elements starting at `start_pos` from a ring buffer of `ring_cap`
/// elements (each `elem_bytes` wide) into contiguous `dst`.
pub fn copyRingToPacked(
    ring_base: [*]const u8,
    ring_cap: u32,
    start_pos: u32,
    count: u32,
    elem_bytes: usize,
    dst: []u8,
) void {
    if (count == 0 or elem_bytes == 0) return;
    std.debug.assert(count <= ring_cap);
    std.debug.assert(dst.len == @as(usize, count) * elem_bytes);

    const ring_start: u32 = start_pos % ring_cap;
    const first_n: u32 = @min(count, ring_cap - ring_start);
    const second_n: u32 = count - first_n;

    const first_off = @as(usize, ring_start) * elem_bytes;
    const first_len = @as(usize, first_n) * elem_bytes;
    @memcpy(dst[0..first_len], ring_base[first_off .. first_off + first_len]);

    if (second_n > 0) {
        const second_len = @as(usize, second_n) * elem_bytes;
        @memcpy(dst[first_len .. first_len + second_len], ring_base[0..second_len]);
    }
}

/// Scatter `count` contiguous elements from `src` back into their exact physical ring positions
/// `[start_pos % ring_cap ..)` inside a ring buffer of `ring_cap` elements.
pub fn copyPackedToRing(
    src: []const u8,
    ring_base: [*]u8,
    ring_cap: u32,
    start_pos: u32,
    count: u32,
    elem_bytes: usize,
) void {
    if (count == 0 or elem_bytes == 0) return;
    std.debug.assert(count <= ring_cap);
    std.debug.assert(src.len == @as(usize, count) * elem_bytes);

    const ring_start: u32 = start_pos % ring_cap;
    const first_n: u32 = @min(count, ring_cap - ring_start);
    const second_n: u32 = count - first_n;

    const first_off = @as(usize, ring_start) * elem_bytes;
    const first_len = @as(usize, first_n) * elem_bytes;
    @memcpy(ring_base[first_off .. first_off + first_len], src[0..first_len]);

    if (second_n > 0) {
        const second_len = @as(usize, second_n) * elem_bytes;
        @memcpy(ring_base[0..second_len], src[first_len .. first_len + second_len]);
    }
}

/// Multi-entry bounded LRU prefix state cache for Inkling 2 Mini.
/// Snapshots full-attention KV (8 visits), active sliding-window KV (40 visits x <=1056),
/// active conv bank (48 visits), and optional DSpark context rings + Markov rows_f.
pub const PrefixStateCache = struct {
    pub const max_safe_entries: usize = 256;

    allocator: std.mem.Allocator,
    max_entries: usize,
    max_bytes: usize,
    min_prefix_tokens: usize = 16,
    tick: u64 = 0,
    cached_bytes: usize = 0,
    entries: std.ArrayList(PrefixEntry) = .empty,
    /// Lock-free gauge for `/health` telemetry.
    entries_gauge: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

    pub fn init(allocator: std.mem.Allocator, max_entries: usize) PrefixStateCache {
        return initWithBudget(allocator, max_entries, default_max_cache_bytes);
    }

    pub fn initWithBudget(allocator: std.mem.Allocator, max_entries: usize, max_bytes: usize) PrefixStateCache {
        return .{
            .allocator = allocator,
            .max_entries = @min(max_entries, max_safe_entries),
            .max_bytes = max_bytes,
        };
    }

    pub fn deinit(self: *PrefixStateCache) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        self.cached_bytes = 0;
        self.entries_gauge.store(0, .release);
    }

    pub fn clear(self: *PrefixStateCache) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.clearRetainingCapacity();
        self.cached_bytes = 0;
        self.entries_gauge.store(0, .release);
    }

    pub fn count(self: *const PrefixStateCache) usize {
        return self.entries.items.len;
    }

    pub fn totalBytes(self: *const PrefixStateCache) usize {
        return self.cached_bytes;
    }

    /// Find the longest cached entry whose token sequence is a prefix of `tokens`.
    /// - Exact-length matches (`e.tokens.len == tokens.len`) require `e.next_token != null`
    ///   so we don't restore a state with zero remaining tokens to compute logits.
    /// - When `want_dspark` is true, entries without DSpark state are only eligible if
    ///   at least `Arch.dspark_window` uncached suffix tokens remain to refill the DSpark ring.
    pub fn findBestMatch(
        self: *PrefixStateCache,
        tokens: []const u32,
        kv_mode: specs.KvCacheMode,
        want_dspark: bool,
    ) ?usize {
        if (self.max_entries == 0 or tokens.len < self.min_prefix_tokens) return null;
        var best_idx: ?usize = null;
        var best_len: usize = 0;
        for (self.entries.items, 0..) |*e, idx| {
            if (e.kv_mode != kv_mode) continue;
            if (e.tokens.len > tokens.len) continue;
            if (e.tokens.len == tokens.len and e.next_token == null) continue;
            if (want_dspark and !e.has_dspark and (tokens.len - e.tokens.len < Arch.dspark_window)) continue;
            if (e.tokens.len < best_len) continue;
            // Tie-break equal-length matches in favor of entries with `has_dspark` or `next_token`.
            if (e.tokens.len == best_len and best_idx != null) {
                const cur = &self.entries.items[best_idx.?];
                const e_better = (e.has_dspark and !cur.has_dspark) or
                    (e.has_dspark == cur.has_dspark and e.next_token != null and cur.next_token == null);
                if (!e_better) continue;
            }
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

    /// Choose an entry index to replace in-place when inserting a snapshot of `(tokens, kv_mode, kind)`:
    /// 1. Exact duplicate `(tokens, kv_mode)`: always replace in-place.
    /// 2. Incremental strict-prefix superseding (`prefix_len * 2 >= tokens.len`):
    ///    - `prompt_end` supersedes the longest strict-prefix `prompt_end` (or `completion_end`),
    ///      so advancing multi-turn conversations reuse 1 slot each without evicting sibling workers.
    ///    - `completion_end` only supersedes an earlier strict-prefix `completion_end` (never
    ///      overwriting `prompt_end` or `system_checkpoint`).
    ///    - `system_checkpoint` is never superseded by extensions (only LRU-evicted if needed).
    /// 3. If still at capacity, evict LRU (preferring non-`system_checkpoint` entries when available).
    pub fn chooseVictimIndex(
        entries: []const PrefixEntry,
        max_entries: usize,
        tokens: []const u32,
        kv_mode: specs.KvCacheMode,
        kind: EntryKind,
    ) ?usize {
        // 1. Exact duplicate match
        for (entries, 0..) |*e, idx| {
            if (e.kv_mode == kv_mode and e.tokens.len == tokens.len and std.mem.eql(u32, e.tokens, tokens)) {
                return idx;
            }
        }

        // 2. Strict-prefix supersession for advancing conversations
        if (kind != .system_checkpoint) {
            var best_sup_idx: ?usize = null;
            var best_sup_len: usize = 0;
            for (entries, 0..) |*e, idx| {
                if (e.kv_mode != kv_mode) continue;
                if (e.kind != kind) continue;
                if (e.tokens.len >= tokens.len) continue;
                if (e.tokens.len * 2 < tokens.len and entries.len < max_entries) continue;
                if (e.tokens.len <= best_sup_len) continue;
                if (std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len])) {
                    best_sup_len = e.tokens.len;
                    best_sup_idx = idx;
                }
            }
            if (best_sup_idx) |idx| return idx;
        }

        // 3. Capacity LRU eviction
        if (entries.len >= max_entries and entries.len > 0) {
            return pickLruVictim(entries);
        }
        return null;
    }

    fn pickLruVictim(entries: []const PrefixEntry) usize {
        var non_sys_idx: ?usize = null;
        var non_sys_tick: u64 = std.math.maxInt(u64);
        var any_idx: usize = 0;
        var any_tick: u64 = entries[0].last_used_tick;

        for (entries, 0..) |*e, idx| {
            if (e.last_used_tick < any_tick) {
                any_tick = e.last_used_tick;
                any_idx = idx;
            }
            if (e.kind != .system_checkpoint and e.last_used_tick < non_sys_tick) {
                non_sys_tick = e.last_used_tick;
                non_sys_idx = idx;
            }
        }
        return non_sys_idx orelse any_idx;
    }

    fn removeEntryAt(self: *PrefixStateCache, idx: usize) void {
        const bytes = self.entries.items[idx].totalBytes();
        self.entries.items[idx].deinit(self.allocator);
        _ = self.entries.swapRemove(idx);
        self.cached_bytes -= bytes;
        self.entries_gauge.store(@intCast(self.entries.items.len), .release);
    }

    /// Snapshot `eng`'s live KV, sliding-window, conv, and optional DSpark state at `tokens`.
    pub fn saveFromEngine(
        self: *PrefixStateCache,
        eng: *engine_mod.Engine,
        tokens: []const u32,
        next_token: ?u32,
        kind: EntryKind,
        has_dspark: bool,
    ) !void {
        if (self.max_entries == 0 or tokens.len < self.min_prefix_tokens) return;
        if (eng.seq_len != tokens.len) return;

        eng.finishPendingState();

        const eff_dspark = has_dspark and (eng.weights.dspark != null) and (eng.dspark_ctx_total == eng.seq_len);
        const arena = &eng.arena;
        const conv_bank_bytes = arena.conv_states_all.len / 2;
        std.debug.assert(arena.conv_states[1][0][0].offset == arena.conv_states[0][0][0].offset + conv_bank_bytes);

        const needed_bytes = estimateSnapshotBytes(
            tokens.len,
            arena.kv_mode,
            conv_bank_bytes,
            eff_dspark,
            eng.dspark_ctx_total,
        );
        if (self.max_bytes > 0 and needed_bytes > self.max_bytes) return;

        const kv_elem = StateArena.kvBytesPerTokenPerTensor(arena.kv_mode);
        const kv_sc = StateArena.kvScaleBytesPerTokenPerVisit(arena.kv_mode);
        const per_visit_per_tok = 2 * kv_elem + kv_sc;
        const seq_len: u32 = eng.seq_len;

        const tok_copy = try self.allocator.dupe(u32, tokens);
        errdefer self.allocator.free(tok_copy);

        // 1. Full-attention KV (8 visits)
        const full_kv = try self.allocator.alloc(u8, StateArena.num_full_visits * tokens.len * per_visit_per_tok);
        errdefer self.allocator.free(full_kv);
        {
            var dst_off: usize = 0;
            const k_len = tokens.len * kv_elem;
            const s_len = tokens.len * kv_sc;
            for (0..StateArena.num_full_visits) |v| {
                const fk = arena.full_k[v].offset;
                @memcpy(full_kv[dst_off .. dst_off + k_len], arena.base_ptr[fk .. fk + k_len]);
                dst_off += k_len;

                const fv = arena.full_v[v].offset;
                @memcpy(full_kv[dst_off .. dst_off + k_len], arena.base_ptr[fv .. fv + k_len]);
                dst_off += k_len;

                if (s_len > 0) {
                    const fs = arena.full_scales[v].offset;
                    @memcpy(full_kv[dst_off .. dst_off + s_len], arena.base_ptr[fs .. fs + s_len]);
                    dst_off += s_len;
                }
            }
            std.debug.assert(dst_off == full_kv.len);
        }

        // 2. Sliding-window KV (40 visits, active tail <= slide_window_keep)
        const slide_len: u32 = @min(seq_len, slide_window_keep);
        const slide_start_pos: u32 = seq_len - slide_len;
        const slide_kv = try self.allocator.alloc(u8, StateArena.num_sliding_visits * @as(usize, slide_len) * per_visit_per_tok);
        errdefer self.allocator.free(slide_kv);
        {
            var dst_off: usize = 0;
            const k_len = @as(usize, slide_len) * kv_elem;
            const s_len = @as(usize, slide_len) * kv_sc;
            for (0..StateArena.num_sliding_visits) |v| {
                copyRingToPacked(
                    arena.base_ptr + arena.slide_k[v].offset,
                    StateArena.slide_cap,
                    slide_start_pos,
                    slide_len,
                    kv_elem,
                    slide_kv[dst_off .. dst_off + k_len],
                );
                dst_off += k_len;

                copyRingToPacked(
                    arena.base_ptr + arena.slide_v[v].offset,
                    StateArena.slide_cap,
                    slide_start_pos,
                    slide_len,
                    kv_elem,
                    slide_kv[dst_off .. dst_off + k_len],
                );
                dst_off += k_len;

                if (s_len > 0) {
                    copyRingToPacked(
                        arena.base_ptr + arena.slide_scales[v].offset,
                        StateArena.slide_cap,
                        slide_start_pos,
                        slide_len,
                        kv_sc,
                        slide_kv[dst_off .. dst_off + s_len],
                    );
                    dst_off += s_len;
                }
            }
            std.debug.assert(dst_off == slide_kv.len);
        }

        // 3. Active conv state bank (48 visits * 4 tensors)
        const conv_state = try self.allocator.alloc(u8, conv_bank_bytes);
        errdefer self.allocator.free(conv_state);
        const active_conv_off = arena.conv_states[eng.conv_bank][0][0].offset;
        @memcpy(conv_state, arena.base_ptr[active_conv_off .. active_conv_off + conv_bank_bytes]);

        // 4. Optional DSpark context rings + Markov rows_f
        var dspark_kv: ?[]u8 = null;
        var dspark_rows_f: ?[]u8 = null;
        var ds_total: u32 = 0;
        var ds_start: u32 = 0;
        var ds_len: u32 = 0;
        errdefer {
            if (dspark_kv) |b| self.allocator.free(b);
            if (dspark_rows_f) |b| self.allocator.free(b);
        }

        if (eff_dspark) {
            ds_total = eng.dspark_ctx_total;
            ds_len = @min(ds_total, StateArena.dspark_ctx_cap);
            ds_start = ds_total - ds_len;
            const ds_elem: usize = Arch.dkv * 2;
            const ds_bytes = Arch.dspark_layers * 2 * @as(usize, ds_len) * ds_elem;
            const dk_buf = try self.allocator.alloc(u8, ds_bytes);
            dspark_kv = dk_buf;

            var dst_off: usize = 0;
            const span_len = @as(usize, ds_len) * ds_elem;
            for (0..Arch.dspark_layers) |l| {
                copyRingToPacked(
                    arena.base_ptr + arena.dspark_k_ring[l].offset,
                    StateArena.dspark_ctx_cap,
                    ds_start,
                    ds_len,
                    ds_elem,
                    dk_buf[dst_off .. dst_off + span_len],
                );
                dst_off += span_len;

                copyRingToPacked(
                    arena.base_ptr + arena.dspark_v_ring[l].offset,
                    StateArena.dspark_ctx_cap,
                    ds_start,
                    ds_len,
                    ds_elem,
                    dk_buf[dst_off .. dst_off + span_len],
                );
                dst_off += span_len;
            }
            std.debug.assert(dst_off == dk_buf.len);

            const rf_len = arena.dspark_rows_f.len;
            const rf_buf = try self.allocator.alloc(u8, rf_len);
            dspark_rows_f = rf_buf;
            @memcpy(rf_buf, arena.base_ptr[arena.dspark_rows_f.offset .. arena.dspark_rows_f.offset + rf_len]);
        }

        self.tick += 1;
        var new_entry = PrefixEntry{
            .tokens = tok_copy,
            .next_token = next_token,
            .kv_mode = arena.kv_mode,
            .kind = kind,
            .last_used_tick = self.tick,
            .has_dspark = eff_dspark,
            .full_kv = full_kv,
            .slide_start_pos = slide_start_pos,
            .slide_len = slide_len,
            .slide_kv = slide_kv,
            .conv_state = conv_state,
            .dspark_ctx_total = ds_total,
            .dspark_start_pos = ds_start,
            .dspark_len = ds_len,
            .dspark_kv = dspark_kv,
            .dspark_rows_f = dspark_rows_f,
        };

        try self.entries.ensureUnusedCapacity(self.allocator, 1);

        // Insert or supersede in-place
        if (chooseVictimIndex(self.entries.items, self.max_entries, tokens, arena.kv_mode, kind)) |victim| {
            // Preserve `system_checkpoint` kind and `next_token` when updating an exact duplicate.
            const old = &self.entries.items[victim];
            if (old.tokens.len == tokens.len and std.mem.eql(u32, old.tokens, tokens)) {
                if (old.kind == .system_checkpoint) new_entry.kind = .system_checkpoint;
                if (new_entry.next_token == null) new_entry.next_token = old.next_token;
            }
            self.removeEntryAt(victim);
        }

        // Enforce byte budget before appending
        const entry_bytes = new_entry.totalBytes();
        if (self.max_bytes > 0) {
            while (self.cached_bytes + entry_bytes > self.max_bytes and self.entries.items.len > 0) {
                const victim = pickLruVictim(self.entries.items);
                self.removeEntryAt(victim);
            }
        }

        // When saving a `prompt_end`, also prune any stale strict-prefix `completion_end`
        // from the same conversation so old completion snapshots don't linger past turn N+1.
        if (kind == .prompt_end) {
            var i: usize = 0;
            while (i < self.entries.items.len) {
                const e = &self.entries.items[i];
                if (e.kind == .completion_end and
                    e.kv_mode == arena.kv_mode and
                    e.tokens.len < tokens.len and
                    e.tokens.len * 2 >= tokens.len and
                    std.mem.eql(u32, e.tokens, tokens[0..e.tokens.len]))
                {
                    self.removeEntryAt(i);
                } else {
                    i += 1;
                }
            }
        }

        self.entries.appendAssumeCapacity(new_entry);
        self.cached_bytes += entry_bytes;
        self.entries_gauge.store(@intCast(self.entries.items.len), .release);
    }

    /// Restore the longest matching prefix snapshot into `eng`'s live `StateArena`.
    pub fn restoreToEngine(
        self: *PrefixStateCache,
        eng: *engine_mod.Engine,
        tokens: []const u32,
        want_dspark: bool,
    ) RestoreResult {
        const idx = self.findBestMatch(tokens, eng.arena.kv_mode, want_dspark) orelse return .{};
        const entry = &self.entries.items[idx];
        const arena = &eng.arena;
        const kv_elem = StateArena.kvBytesPerTokenPerTensor(arena.kv_mode);
        const kv_sc = StateArena.kvScaleBytesPerTokenPerVisit(arena.kv_mode);

        // 1. Restore full-attention KV (8 visits)
        {
            var src_off: usize = 0;
            const k_len = entry.tokens.len * kv_elem;
            const s_len = entry.tokens.len * kv_sc;
            for (0..StateArena.num_full_visits) |v| {
                const fk = arena.full_k[v].offset;
                @memcpy(arena.base_ptr[fk .. fk + k_len], entry.full_kv[src_off .. src_off + k_len]);
                src_off += k_len;

                const fv = arena.full_v[v].offset;
                @memcpy(arena.base_ptr[fv .. fv + k_len], entry.full_kv[src_off .. src_off + k_len]);
                src_off += k_len;

                if (s_len > 0) {
                    const fs = arena.full_scales[v].offset;
                    @memcpy(arena.base_ptr[fs .. fs + s_len], entry.full_kv[src_off .. src_off + s_len]);
                    src_off += s_len;
                }
            }
            std.debug.assert(src_off == entry.full_kv.len);
        }

        // 2. Restore sliding-window KV (40 visits) back to exact physical ring positions
        {
            var src_off: usize = 0;
            const k_len = @as(usize, entry.slide_len) * kv_elem;
            const s_len = @as(usize, entry.slide_len) * kv_sc;
            for (0..StateArena.num_sliding_visits) |v| {
                copyPackedToRing(
                    entry.slide_kv[src_off .. src_off + k_len],
                    arena.base_ptr + arena.slide_k[v].offset,
                    StateArena.slide_cap,
                    entry.slide_start_pos,
                    entry.slide_len,
                    kv_elem,
                );
                src_off += k_len;

                copyPackedToRing(
                    entry.slide_kv[src_off .. src_off + k_len],
                    arena.base_ptr + arena.slide_v[v].offset,
                    StateArena.slide_cap,
                    entry.slide_start_pos,
                    entry.slide_len,
                    kv_elem,
                );
                src_off += k_len;

                if (s_len > 0) {
                    copyPackedToRing(
                        entry.slide_kv[src_off .. src_off + s_len],
                        arena.base_ptr + arena.slide_scales[v].offset,
                        StateArena.slide_cap,
                        entry.slide_start_pos,
                        entry.slide_len,
                        kv_sc,
                    );
                    src_off += s_len;
                }
            }
            std.debug.assert(src_off == entry.slide_kv.len);
        }

        // 3. Restore active conv state into bank 0 and clear pending rollback/capture state
        const conv_bank0_off = arena.conv_states[0][0][0].offset;
        @memcpy(arena.base_ptr[conv_bank0_off .. conv_bank0_off + entry.conv_state.len], entry.conv_state);
        eng.conv_bank = 0;
        eng.seq_len = @intCast(entry.tokens.len);
        eng.pending_keep_offset = 0;
        eng.pending_dspark_offset = 0;
        eng.pending_dspark_rows = 0;
        eng.pending_dspark_pos = 0;

        // 4. Restore DSpark context rings + Markov rows_f if cached
        if (entry.has_dspark and entry.dspark_kv != null and entry.dspark_rows_f != null) {
            const dk_buf = entry.dspark_kv.?;
            const ds_elem: usize = Arch.dkv * 2;
            const span_len = @as(usize, entry.dspark_len) * ds_elem;
            var src_off: usize = 0;
            for (0..Arch.dspark_layers) |l| {
                copyPackedToRing(
                    dk_buf[src_off .. src_off + span_len],
                    arena.base_ptr + arena.dspark_k_ring[l].offset,
                    StateArena.dspark_ctx_cap,
                    entry.dspark_start_pos,
                    entry.dspark_len,
                    ds_elem,
                );
                src_off += span_len;

                copyPackedToRing(
                    dk_buf[src_off .. src_off + span_len],
                    arena.base_ptr + arena.dspark_v_ring[l].offset,
                    StateArena.dspark_ctx_cap,
                    entry.dspark_start_pos,
                    entry.dspark_len,
                    ds_elem,
                );
                src_off += span_len;
            }
            std.debug.assert(src_off == dk_buf.len);

            const rf = entry.dspark_rows_f.?;
            @memcpy(arena.base_ptr[arena.dspark_rows_f.offset .. arena.dspark_rows_f.offset + rf.len], rf);
            eng.dspark_ctx_total = entry.dspark_ctx_total;
        } else {
            eng.dspark_ctx_total = 0;
        }

        return .{
            .matched_tokens = entry.tokens.len,
            .exact_next_token = if (entry.tokens.len == tokens.len) entry.next_token else null,
        };
    }
};

// ============================================================================
// Unit Tests
// ============================================================================

fn makeDummyEntry(
    alloc: std.mem.Allocator,
    tokens: []const u32,
    next_token: ?u32,
    kv_mode: specs.KvCacheMode,
    kind: EntryKind,
    tick: u64,
    has_dspark: bool,
) !PrefixEntry {
    return .{
        .tokens = try alloc.dupe(u32, tokens),
        .next_token = next_token,
        .kv_mode = kv_mode,
        .kind = kind,
        .last_used_tick = tick,
        .has_dspark = has_dspark,
        .full_kv = try alloc.alloc(u8, 16),
        .slide_start_pos = 0,
        .slide_len = 0,
        .slide_kv = try alloc.alloc(u8, 16),
        .conv_state = try alloc.alloc(u8, 16),
    };
}

test "copyRingToPacked and copyPackedToRing preserve exact physical slots across wrap-around" {
    const cap: u32 = 16;
    const stride: usize = 4;
    var src_ring: [cap * stride]u8 = @splat(0);
    // Simulate writing positions 12..22 (count = 10, wrapping from 12..15 then 0..5)
    for (12..22) |pos| {
        const slot = pos % cap;
        const off = slot * stride;
        src_ring[off + 0] = @intCast(pos);
        src_ring[off + 1] = @intCast(pos ^ 0x5A);
        src_ring[off + 2] = @intCast((pos * 3) & 0xFF);
        src_ring[off + 3] = 0xEE;
    }

    var packed_buf: [10 * stride]u8 = undefined;
    copyRingToPacked(&src_ring, cap, 12, 10, stride, &packed_buf);

    // Packed buffer should be in logical order 12..21
    for (0..10) |i| {
        try std.testing.expectEqual(@as(u8, @intCast(12 + i)), packed_buf[i * stride]);
    }

    // Scatter back into a fresh zeroed ring and verify exact physical positions match
    var dst_ring: [cap * stride]u8 = @splat(0);
    copyPackedToRing(&packed_buf, &dst_ring, cap, 12, 10, stride);
    try std.testing.expectEqualSlices(u8, &src_ring, &dst_ring);
}

test "PrefixStateCache matching, supersession, system_checkpoint preservation, and DSpark eligibility" {
    const alloc = std.testing.allocator;
    var cache = PrefixStateCache.init(alloc, 4);
    defer cache.deinit();

    var sys_toks: [20]u32 = undefined;
    var turn1_toks: [24]u32 = undefined;
    var comp1_toks: [28]u32 = undefined;
    var turn2_toks: [32]u32 = undefined;
    for (0..32) |i| {
        const v: u32 = @intCast(100 + i);
        if (i < 20) sys_toks[i] = v;
        if (i < 24) turn1_toks[i] = v;
        if (i < 28) comp1_toks[i] = v;
        turn2_toks[i] = v;
    }

    // Insert system_checkpoint (20), prompt_end (24), completion_end (28)
    try cache.entries.append(alloc, try makeDummyEntry(alloc, &sys_toks, null, .q4, .system_checkpoint, 1, true));
    try cache.entries.append(alloc, try makeDummyEntry(alloc, &turn1_toks, 777, .q4, .prompt_end, 2, true));
    try cache.entries.append(alloc, try makeDummyEntry(alloc, &comp1_toks, null, .q4, .completion_end, 3, true));

    // Exact match on turn1_toks -> hits prompt_end (24) with next_token=777
    const m1 = cache.findBestMatch(&turn1_toks, .q4, true).?;
    try std.testing.expectEqual(@as(usize, 24), cache.entries.items[m1].tokens.len);
    try std.testing.expectEqual(@as(?u32, 777), cache.entries.items[m1].next_token);

    // Exact-length match on comp1_toks (which has next_token == null) falls back to turn1_toks (24)
    const m_comp_exact = cache.findBestMatch(&comp1_toks, .q4, true).?;
    try std.testing.expectEqual(@as(usize, 24), cache.entries.items[m_comp_exact].tokens.len);

    // Extension turn2_toks (32) matches comp1_toks (28)
    const m2 = cache.findBestMatch(&turn2_toks, .q4, true).?;
    try std.testing.expectEqual(@as(usize, 28), cache.entries.items[m2].tokens.len);

    // Diverged worker B sharing only sys_toks (20) hits system_checkpoint
    var worker_b: [26]u32 = undefined;
    @memcpy(worker_b[0..20], &sys_toks);
    for (20..26) |i| worker_b[i] = @intCast(900 + i);
    const mb = cache.findBestMatch(&worker_b, .q4, true).?;
    try std.testing.expectEqual(@as(usize, 20), cache.entries.items[mb].tokens.len);

    // Supersession rules:
    // - Saving a new `prompt_end` at 32 supersedes `turn1_toks` (idx 1, prompt_end), NEVER `sys_toks` (idx 0)
    //   (and stale strict-prefix `completion_end` entries are pruned cleanly in saveFromEngine).
    const v_prompt = PrefixStateCache.chooseVictimIndex(cache.entries.items, 4, &turn2_toks, .q4, .prompt_end);
    try std.testing.expectEqual(@as(?usize, 1), v_prompt);

    // - Saving a `completion_end` at 32 only supersedes `comp1_toks` (idx 2), never `turn1_toks` (idx 1) or `sys_toks` (idx 0)
    const v_comp = PrefixStateCache.chooseVictimIndex(cache.entries.items, 4, &turn2_toks, .q4, .completion_end);
    try std.testing.expectEqual(@as(?usize, 2), v_comp);

    // - Non-DSpark entry is skipped when want_dspark=true and suffix < 1024
    cache.entries.items[0].has_dspark = false;
    try std.testing.expect(cache.findBestMatch(&worker_b, .q4, true) == null);
    try std.testing.expect(cache.findBestMatch(&worker_b, .q4, false) != null);
}

test "PrefixStateCache saveFromEngine and restoreToEngine round-trip all arena buffers across ring wrap" {
    const alloc = std.testing.allocator;
    var mlib_buf: [4096]u8 = undefined;
    const mlib_z = engine_mod.resolveMetallibPath(null, &mlib_buf) catch return error.SkipZigTest;
    const ctx = engine_mod.c.ink_metal_init(mlib_z.ptr) orelse return error.SkipZigTest;
    defer engine_mod.c.ink_metal_free(ctx);

    var arena = try StateArena.init(ctx, 8192, .q4, null);
    defer arena.deinit();

    var eng: engine_mod.Engine = undefined;
    eng.allocator = alloc;
    eng.ctx = ctx;
    eng.arena = arena;
    eng.weights.dspark = null;
    eng.seq_len = 0;
    eng.conv_bank = 0;
    eng.pending_keep_offset = 0;
    eng.dspark_ctx_total = 0;
    eng.pending_dspark_offset = 0;
    eng.pending_dspark_rows = 0;
    eng.pending_dspark_pos = 0;

    // Simulate seq_len = 4200 (wraps past slide_cap = 4096!) and conv_bank = 1
    const seq_len: u32 = 4200;
    eng.seq_len = seq_len;
    eng.conv_bank = 1;

    const kv_elem = StateArena.kvBytesPerTokenPerTensor(.q4);
    const kv_sc = StateArena.kvScaleBytesPerTokenPerVisit(.q4);

    // Fill full KV (8 visits) with deterministic pattern
    for (0..StateArena.num_full_visits) |v| {
        const fk = arena.base_ptr + arena.full_k[v].offset;
        const fv = arena.base_ptr + arena.full_v[v].offset;
        const fs = arena.base_ptr + arena.full_scales[v].offset;
        for (0..seq_len) |p| {
            fk[p * kv_elem] = @intCast((v * 31 + p) & 0xFF);
            fv[p * kv_elem + kv_elem - 1] = @intCast((v * 17 + p * 3) & 0xFF);
            fs[p * kv_sc] = @intCast((v * 7 + p) & 0xFF);
        }
    }

    // Fill sliding KV (40 visits) across wrapped ring window [seq_len - slide_window_keep .. seq_len)
    const slide_start = seq_len - slide_window_keep;
    for (0..StateArena.num_sliding_visits) |v| {
        const sk = arena.base_ptr + arena.slide_k[v].offset;
        const sv = arena.base_ptr + arena.slide_v[v].offset;
        const ss = arena.base_ptr + arena.slide_scales[v].offset;
        for (slide_start..seq_len) |p| {
            const slot = p % StateArena.slide_cap;
            sk[slot * kv_elem] = @intCast((v * 13 + p) & 0xFF);
            sv[slot * kv_elem + 1] = @intCast((v * 29 + p) & 0xFF);
            ss[slot * kv_sc] = @intCast((v * 5 + p) & 0xFF);
        }
    }

    // Fill conv bank 1
    const bank_bytes = arena.conv_states_all.len / 2;
    const bank1_off = arena.conv_states[1][0][0].offset;
    for (0..bank_bytes) |i| {
        arena.base_ptr[bank1_off + i] = @intCast((i * 7 + 3) & 0xFF);
    }

    const toks = try alloc.alloc(u32, seq_len);
    defer alloc.free(toks);
    for (toks, 0..) |*t, i| t.* = @intCast(500 + (i % 10000));

    var cache = PrefixStateCache.init(alloc, 4);
    defer cache.deinit();
    try cache.saveFromEngine(&eng, toks, 4242, .prompt_end, false);
    try std.testing.expectEqual(@as(usize, 1), cache.count());
    try std.testing.expectEqual(@as(u32, 1), cache.entries_gauge.load(.acquire));

    // Poison entire KV + conv arena and reset engine
    @memset(arena.base_ptr[0..arena.kv_bytes], 0xAA);
    eng.resetState();
    try std.testing.expectEqual(@as(u32, 0), eng.seq_len);

    // Restore and verify exact match
    const rest = cache.restoreToEngine(&eng, toks, false);
    try std.testing.expectEqual(@as(usize, seq_len), rest.matched_tokens);
    try std.testing.expectEqual(@as(?u32, 4242), rest.exact_next_token);
    try std.testing.expectEqual(seq_len, eng.seq_len);
    try std.testing.expectEqual(@as(u1, 0), eng.conv_bank);

    // Verify full KV bytes
    for (0..StateArena.num_full_visits) |v| {
        const fk = arena.base_ptr + arena.full_k[v].offset;
        const fv = arena.base_ptr + arena.full_v[v].offset;
        const fs = arena.base_ptr + arena.full_scales[v].offset;
        for (0..seq_len) |p| {
            try std.testing.expectEqual(@as(u8, @intCast((v * 31 + p) & 0xFF)), fk[p * kv_elem]);
            try std.testing.expectEqual(@as(u8, @intCast((v * 17 + p * 3) & 0xFF)), fv[p * kv_elem + kv_elem - 1]);
            try std.testing.expectEqual(@as(u8, @intCast((v * 7 + p) & 0xFF)), fs[p * kv_sc]);
        }
    }

    // Verify sliding KV wrapped ring slots
    for (0..StateArena.num_sliding_visits) |v| {
        const sk = arena.base_ptr + arena.slide_k[v].offset;
        const sv = arena.base_ptr + arena.slide_v[v].offset;
        const ss = arena.base_ptr + arena.slide_scales[v].offset;
        for (slide_start..seq_len) |p| {
            const slot = p % StateArena.slide_cap;
            try std.testing.expectEqual(@as(u8, @intCast((v * 13 + p) & 0xFF)), sk[slot * kv_elem]);
            try std.testing.expectEqual(@as(u8, @intCast((v * 29 + p) & 0xFF)), sv[slot * kv_elem + 1]);
            try std.testing.expectEqual(@as(u8, @intCast((v * 5 + p) & 0xFF)), ss[slot * kv_sc]);
        }
    }

    // Verify conv bank 0 now holds exact bank 1 contents
    const bank0_off = arena.conv_states[0][0][0].offset;
    for (0..bank_bytes) |i| {
        try std.testing.expectEqual(@as(u8, @intCast((i * 7 + 3) & 0xFF)), arena.base_ptr[bank0_off + i]);
    }
}
