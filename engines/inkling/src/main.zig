const std = @import("std");
const specs = @import("specs.zig");
const st_mod = @import("safetensors.zig");
const weights_mod = @import("weights.zig");
const tok_mod = @import("tokenizer.zig");
const srv_mod = @import("server.zig");
const dspark_mod = @import("dspark.zig");
const engine_mod = @import("engine.zig");

const Arch = specs.Arch;
const KvCacheMode = specs.KvCacheMode;
const Tokenizer = tok_mod.Tokenizer;
const ChatMessage = tok_mod.ChatMessage;
const SpecialTokens = tok_mod.SpecialTokens;
const Engine = engine_mod.Engine;
const EngineConfig = engine_mod.EngineConfig;
const StateArena = engine_mod.StateArena;

extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;

const default_golden_dir = "engines/inkling/tests";
const default_ledger_path = "ledger.jsonl";

fn resolveDefaultModelDir() ?[]const u8 {
    if (getenv("KILN_INKLING_MODEL_DIR")) |env_ptr| {
        const env_dir = std.mem.span(env_ptr);
        if (env_dir.len > 0) return env_dir;
    }
    if (getenv("INKMAX_MODEL_DIR")) |env_ptr| {
        const env_dir = std.mem.span(env_ptr);
        if (env_dir.len > 0) return env_dir;
    }
    return null;
}

// ============================================================================
// Zero-Dependency POSIX File & Stream Helpers
// ============================================================================

const posix_io = struct {
    const O_WRONLY: c_int = 0x0001;
    const O_CREAT: c_int = 0x0200;
    const O_APPEND: c_int = 0x0008;

    fn writeFd(fd: std.c.fd_t, data: []const u8) void {
        var off: usize = 0;
        while (off < data.len) {
            const rc = std.c.write(fd, data[off..].ptr, data.len - off);
            if (rc > 0) {
                off += @intCast(rc);
                continue;
            }
            if (rc < 0 and std.c._errno().* == @backingInt(std.c.E.INTR)) continue;
            break;
        }
    }

    fn printOut(comptime fmt: []const u8, args: anytype) void {
        var buf: [8192]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, fmt, args) catch return;
        writeFd(1, msg);
    }

    fn printErr(comptime fmt: []const u8, args: anytype) void {
        var buf: [8192]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, fmt, args) catch return;
        writeFd(2, msg);
    }

    fn readWholeFile(allocator: std.mem.Allocator, path: []const u8) ![]u8 {
        var pbuf: [4096]u8 = undefined;
        const pz = try st_mod.toPosixPathBuf(path, &pbuf);
        const fd = std.c.open(pz.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileOpenFailed;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
        const size: usize = @intCast(st.size);
        const out = try allocator.alloc(u8, size);
        errdefer allocator.free(out);
        try st_mod.preadExact(fd, out, 0);
        return out;
    }

    fn appendFileLine(path: []const u8, line: []const u8) !void {
        var pbuf: [4096]u8 = undefined;
        const pz = try st_mod.toPosixPathBuf(path, &pbuf);
        const flags_int: u32 = @intCast(O_WRONLY | O_CREAT | O_APPEND);
        const fd = std.c.open(pz.ptr, @bitCast(flags_int), @as(std.c.mode_t, 0o644));
        if (fd < 0) return error.FileOpenFailed;
        defer _ = std.c.close(fd);
        writeFd(fd, line);
    }
};

fn parseKvMode(s: []const u8) !KvCacheMode {
    if (std.ascii.eqlIgnoreCase(s, "bf16")) return .bf16;
    if (std.ascii.eqlIgnoreCase(s, "q8")) return .q8;
    if (std.ascii.eqlIgnoreCase(s, "q4")) return .q4;
    return error.InvalidKvCacheMode;
}

fn parseDraftDepthArg(s: []const u8) !?u32 {
    if (std.ascii.eqlIgnoreCase(s, "auto") or std.ascii.eqlIgnoreCase(s, "adaptive")) {
        return null;
    }
    const v = try std.fmt.parseInt(u32, s, 10);
    return @min(v, @as(u32, Arch.dspark_max_drafts));
}

fn loadTokenizerFromModelDir(allocator: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
    const tok_path = try st_mod.joinPathZ(allocator, model_dir, "tokenizer.json");
    defer allocator.free(tok_path);
    return Tokenizer.initFromFile(allocator, tok_path);
}

// ============================================================================
// 1. `inkmax verify` — Numerical, Speculative & Long-Context Needle Verification
// ============================================================================

const GoldenRefJson = struct {
    prompt_text: []const u8,
    prompt_ids: []const u32,
    top10_idx: []const u32,
    top10_logits: []const f32,
    greedy_ids: []const u32,
};

const GoldenCodeJson = struct {
    prompt_text: []const u8,
    prompt_ids: []const u32,
    greedy_ids: []const u32,
};

fn runVerify(allocator: std.mem.Allocator, model_dir: []const u8, golden_dir: []const u8) !void {
    posix_io.printOut("=== inkmax :: Numerical & Speculative Equivalence Suite ===\n", .{});
    posix_io.printOut("Model dir : {s}\nGolden dir: {s}\n\n", .{ model_dir, golden_dir });

    var tok = try loadTokenizerFromModelDir(allocator, model_dir);
    defer tok.deinit();

    var eng = try Engine.init(allocator, model_dir, .{
        .max_context = 8192,
        .kv_mode = .bf16,
        .load_dspark = true,
        .use_mmap_cache = true,
    });
    defer eng.deinit();

    posix_io.printOut("[GPU] Device: {s} | Weights: {d:.2} GiB ({s} in {d:.1} ms)\n\n", .{
        eng.deviceName(),
        @as(f64, @floatFromInt(eng.weights.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
        if (eng.weights.loaded_from_cache) "mmap zero-copy cache" else "cold safetensors pack",
        eng.weights.load_ms,
    });

    // ------------------------------------------------------------------------
    // Check 1: golden_ref.json (29-token math prompt -> "391", top-10 logits & visits)
    // ------------------------------------------------------------------------
    var ref_path_buf: [4096]u8 = undefined;
    const ref_path = try std.fmt.bufPrint(&ref_path_buf, "{s}/golden_ref.json", .{golden_dir});
    const ref_bytes = try posix_io.readWholeFile(allocator, ref_path);
    defer allocator.free(ref_bytes);
    const ref_parsed = try std.json.parseFromSlice(GoldenRefJson, allocator, ref_bytes, .{ .ignore_unknown_fields = true });
    defer ref_parsed.deinit();
    const gref = ref_parsed.value;

    const enc_ids = try tok.encode(allocator, gref.prompt_text);
    defer allocator.free(enc_ids);
    if (!std.mem.eql(u32, enc_ids, gref.prompt_ids)) return error.TokenizerMismatch;
    posix_io.printOut("[PASS] Tokenizer exact 29-token BPE match on golden_ref.json\n", .{});

    eng.resetState();
    _ = try eng.forwardStep(gref.prompt_ids, .{
        .need_logits = true,
        .all_rows_logits = false,
        .compute_f32_logits = true,
        .capture_debug_visits = true,
    });

    // Print debug visit first-4 values for visual audit
    const dbg_u16 = eng.arena.slice(u16, eng.arena.debug_captures);
    const visit_labels = [7]u32{ 0, 5, 6, 18, 23, 41, 48 };
    for (visit_labels, 0..) |vl, slot| {
        const base = slot * Arch.hidden_size;
        posix_io.printOut("       Visit {d:2} h[0..4]: [{d:.4}, {d:.4}, {d:.4}, {d:.4}]\n", .{
            vl,
            engine_mod.bf16BitsToF32(dbg_u16[base + 0]),
            engine_mod.bf16BitsToF32(dbg_u16[base + 1]),
            engine_mod.bf16BitsToF32(dbg_u16[base + 2]),
            engine_mod.bf16BitsToF32(dbg_u16[base + 3]),
        });
    }

    const logits = eng.arena.slice(f32, eng.arena.logits_f32)[0..Arch.unpadded_vocab_size];
    const top1_tok = eng.arena.slice(u32, eng.arena.out_tokens)[0];
    const top1_logit = logits[gref.top10_idx[0]];
    const top2_logit = logits[gref.top10_idx[1]];
    const logit_diff = @abs(top1_logit - gref.top10_logits[0]);

    posix_io.printOut("       Top-1 token: {d} (expected {d}) | logit={d:.4} vs ref={d:.4} (|diff|={d:.4}, margin={d:.2})\n", .{
        top1_tok,
        gref.top10_idx[0],
        top1_logit,
        gref.top10_logits[0],
        logit_diff,
        top1_logit - top2_logit,
    });
    if (top1_tok != gref.top10_idx[0]) return error.Top1TokenMismatch;
    if (logit_diff > 0.35 or (top1_logit - top2_logit) < 6.0) return error.LogitDriftTooLarge;

    // Plain greedy (d=0) vs DSpark greedy (d=5) on golden_ref.json
    var ref_out_d0: std.ArrayList(u32) = .empty;
    defer ref_out_d0.deinit(allocator);
    _ = try eng.generateTokens(gref.prompt_ids, .{
        .max_new_tokens = 16,
        .draft_depth_override = @as(?u32, 0),
    }, &ref_out_d0, null, null);

    var ref_out_d5: std.ArrayList(u32) = .empty;
    defer ref_out_d5.deinit(allocator);
    _ = try eng.generateTokens(gref.prompt_ids, .{
        .max_new_tokens = 16,
        .draft_depth_override = @as(?u32, 5),
    }, &ref_out_d5, null, null);

    if (!std.mem.eql(u32, ref_out_d0.items, gref.greedy_ids)) return error.GoldenRefGreedyMismatch;
    if (!std.mem.eql(u32, ref_out_d5.items, gref.greedy_ids)) return error.GoldenRefSpecMismatch;
    const dec_ref = try tok.decode(allocator, ref_out_d5.items, true);
    defer allocator.free(dec_ref);
    posix_io.printOut("[PASS] golden_ref.json exact greedy match (d=0 & d=5): \"{s}\" ({any})\n\n", .{ dec_ref, ref_out_d5.items });

    // ------------------------------------------------------------------------
    // Check 2: golden_code.json (200-token C radix sort: d=0 vs d=7 vs adaptive)
    // ------------------------------------------------------------------------
    var code_path_buf: [4096]u8 = undefined;
    const code_path = try std.fmt.bufPrint(&code_path_buf, "{s}/golden_code.json", .{golden_dir});
    const code_bytes = try posix_io.readWholeFile(allocator, code_path);
    defer allocator.free(code_bytes);
    const code_parsed = try std.json.parseFromSlice(GoldenCodeJson, allocator, code_bytes, .{ .ignore_unknown_fields = true });
    defer code_parsed.deinit();
    const gcode = code_parsed.value;

    var code_d0: std.ArrayList(u32) = .empty;
    defer code_d0.deinit(allocator);
    const stats_d0 = try eng.generateTokens(gcode.prompt_ids, .{
        .max_new_tokens = 200,
        .stop_on_eos = false,
        .draft_depth_override = @as(?u32, 0),
    }, &code_d0, null, null);

    var code_d7: std.ArrayList(u32) = .empty;
    defer code_d7.deinit(allocator);
    const stats_d7 = try eng.generateTokens(gcode.prompt_ids, .{
        .max_new_tokens = 200,
        .stop_on_eos = false,
        .draft_depth_override = @as(?u32, 7),
    }, &code_d7, null, null);

    var code_auto: std.ArrayList(u32) = .empty;
    defer code_auto.deinit(allocator);
    const stats_auto = try eng.generateTokens(gcode.prompt_ids, .{
        .max_new_tokens = 200,
        .stop_on_eos = false,
        .draft_depth_override = @as(?u32, null),
    }, &code_auto, null, null);

    var spec_mismatch_idx: ?usize = null;
    for (0..@min(code_d0.items.len, code_d7.items.len)) |i| {
        if (code_d0.items[i] != code_d7.items[i]) {
            spec_mismatch_idx = i;
            break;
        }
    }

    var auto_mismatch_idx: ?usize = null;
    for (0..@min(code_d0.items.len, code_auto.items.len)) |i| {
        if (code_d0.items[i] != code_auto.items[i]) {
            auto_mismatch_idx = i;
            break;
        }
    }

    var mlx_prefix_match: usize = 0;
    while (mlx_prefix_match < @min(code_d0.items.len, gcode.greedy_ids.len) and
        code_d0.items[mlx_prefix_match] == gcode.greedy_ids[mlx_prefix_match]) : (mlx_prefix_match += 1)
    {}

    const code_text = try tok.decode(allocator, code_d7.items, true);
    defer allocator.free(code_text);
    const has_coherent_c = (std.mem.indexOf(u8, code_text, "radix") != null) and
        (std.mem.indexOf(u8, code_text, "uint32_t") != null);

    posix_io.printOut(
        "       golden_code (200 tok): d=0 {d:.1} tok/s | d=7 {d:.1} tok/s (accept={d:.1}%) | auto {d:.1} tok/s (accept={d:.1}%)\n",
        .{
            stats_d0.decode_tps,
            stats_d7.decode_tps,
            stats_d7.accept_rate * 100.0,
            stats_auto.decode_tps,
            stats_auto.accept_rate * 100.0,
        },
    );
    posix_io.printOut(
        "       d=0 vs d=7 match: {d}/200 | d=0 vs auto match: {d}/200 | prefix match vs MLX: {d}/200 | coherent: {}\n",
        .{
            if (spec_mismatch_idx) |idx| idx else 200,
            if (auto_mismatch_idx) |idx| idx else 200,
            mlx_prefix_match,
            has_coherent_c,
        },
    );
    if (spec_mismatch_idx) |idx| {
        posix_io.printOut(
            "       [NOTE] first d=0 vs d=7 diff at tok[{d}]: d0={d}, d7={d}\n",
            .{ idx, code_d0.items[idx], code_d7.items[idx] },
        );
    }
    if (!has_coherent_c) return error.IncoherentCodeOutput;
    if (@max(stats_d7.accept_rate, stats_auto.accept_rate) < 0.35) return error.LowSpeculativeAcceptance;
    if (spec_mismatch_idx != null or auto_mismatch_idx != null) return error.SpeculativeParityMismatch;
    posix_io.printOut("[PASS] Lossless 200/200 speculative code generation verified!\n\n", .{});

    // ------------------------------------------------------------------------
    // Check 3: Long-Context (>2,048 tokens, beyond 1,024 sliding window) Needle Retrieval + Q4 KV
    // ------------------------------------------------------------------------
    var eng_q4 = try Engine.init(allocator, model_dir, .{
        .max_context = 4096,
        .kv_mode = .q4,
        .load_dspark = true,
        .use_mmap_cache = true,
    });
    defer eng_q4.deinit();

    var needle_prompt: std.ArrayList(u8) = .empty;
    defer needle_prompt.deinit(allocator);
    try needle_prompt.appendSlice(
        allocator,
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Memorize the build metadata carefully.\nProject build reference number: 739284.\n",
    );
    for (0..130) |_| {
        try needle_prompt.appendSlice(allocator, "Distractor log line: system telemetry nominal, all sensors green, packet checksum verified.\n");
    }
    try needle_prompt.appendSlice(
        allocator,
        "What is the 6-digit project build reference number? Reply with just the 6 digits.<|end_message|><|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>",
    );

    const needle_ids = try tok.encode(allocator, needle_prompt.items);
    defer allocator.free(needle_ids);
    var needle_out: std.ArrayList(u32) = .empty;
    defer needle_out.deinit(allocator);
    const needle_stats = try eng_q4.generateTokens(needle_ids, .{
        .max_new_tokens = 12,
        .draft_depth_override = @as(?u32, 0),
    }, &needle_out, null, null);
    const needle_ans = try tok.decode(allocator, needle_out.items, true);
    defer allocator.free(needle_ans);

    posix_io.printOut(
        "       Long-Context Q4 KV Needle ({d} prompt tokens > 1024 sliding window): \"{s}\" (prefill {d:.1} tok/s)\n",
        .{ needle_ids.len, needle_ans, needle_stats.prefill_tps },
    );
    if (std.mem.indexOf(u8, needle_ans, "739284") == null) return error.NeedleRetrievalFailed;
    posix_io.printOut("[PASS] Long-context (>2K) Q4 KV full-attention passkey retrieval verified!\n\n", .{});

    // ------------------------------------------------------------------------
    // Check 4: >4,096-token Multi-Chunk Parity (chunk=512 vs chunk=2048)
    //          Verifies slide_cap=4096 ring wrap, 2-bank conv_states, and relattn_nax Loop 1 far keys.
    // ------------------------------------------------------------------------
    var long_prompt: std.ArrayList(u8) = .empty;
    defer long_prompt.deinit(allocator);
    try long_prompt.appendSlice(
        allocator,
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Remember the archive checksum code: 582914.\n",
    );
    for (0..220) |_| {
        try long_prompt.appendSlice(allocator, "Distractor log line: system telemetry nominal, all sensors green, packet checksum verified.\n");
    }
    try long_prompt.appendSlice(
        allocator,
        "What is the 6-digit archive checksum code? Reply with just the 6 digits.<|end_message|><|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>",
    );
    const long_ids = try tok.encode(allocator, long_prompt.items);
    defer allocator.free(long_ids);

    const tok_c512 = try eng.prefillChunked(long_ids, false, 512);
    const tok_c2048 = try eng.prefillChunked(long_ids, false, 2048);
    var long_ans_ids: [8]u32 = undefined;
    long_ans_ids[0] = tok_c2048;
    var n_long: usize = 1;
    var cur_t: u32 = tok_c2048;
    while (n_long < long_ans_ids.len) : (n_long += 1) {
        _ = try eng.forwardStep(&[_]u32{cur_t}, .{ .need_logits = true });
        cur_t = eng.arena.slice(u32, eng.arena.out_tokens)[0];
        long_ans_ids[n_long] = cur_t;
    }
    const long_ans = try tok.decode(allocator, long_ans_ids[0..n_long], true);
    defer allocator.free(long_ans);
    posix_io.printOut(
        "       >4K Multi-Chunk Parity ({d} tok): chunk=512 tok={d} vs chunk=2048 tok={d} | ans=\"{s}\"\n",
        .{ long_ids.len, tok_c512, tok_c2048, long_ans },
    );
    if (tok_c512 != tok_c2048) return error.MultiChunkParityMismatch;
    if (std.mem.indexOf(u8, long_ans, "582914") == null) return error.LongNeedleRetrievalFailed;
    posix_io.printOut("[PASS] >4K multi-chunk parity (chunk=512 == chunk=2048) & slide_cap wrap verified!\n\n", .{});
    posix_io.printOut("=== ALL VERIFICATION CHECKS PASSED ===\n", .{});
}

// ============================================================================
// 2. `inkmax profile` — Hardware GPU Stage Breakdown
// ============================================================================

fn runProfile(allocator: std.mem.Allocator, model_dir: []const u8) !void {
    var eng = try Engine.init(allocator, model_dir, .{
        .max_context = 8192,
        .kv_mode = .bf16,
        .load_dspark = true,
        .use_mmap_cache = true,
    });
    defer eng.deinit();

    posix_io.printOut("=== inkmax :: M5 Ultra Hardware GPU Stage Profile (512 ctx) ===\n", .{});
    posix_io.printOut("Device: {s} | Load: {d:.1} ms (cache={})\n\n", .{
        eng.deviceName(),
        eng.weights.load_ms,
        eng.weights.loaded_from_cache,
    });
    posix_io.printOut("Rows | Total CB (ms) | Attn QMM | MoE W13 | MoE W2  | Router  | BandedAttn | LM Head | Norms+Conv+Gate | DSpark(d=7)\n", .{});
    posix_io.printOut("-----+---------------+----------+---------+---------+---------+------------+---------+-----------------+------------\n", .{});

    const batch_sizes = [_]u32{ 1, 4, 8, 512, 2048 };
    for (batch_sizes) |rows| {
        const p = try eng.profileStep(rows, if (rows == 1) 7 else 0);
        posix_io.printOut(
            "{d:4} | {d:13.3} | {d:8.3} | {d:7.3} | {d:7.3} | {d:7.3} | {d:10.3} | {d:7.3} | {d:15.3} | {d:10.3}\n",
            .{
                rows,
                p.single_cb_total_ms,
                p.attn_qmm_ms,
                p.moe_w13_ms,
                p.moe_w2_ms,
                p.moe_route_ms,
                p.banded_attn_ms,
                p.lm_head_ms,
                p.convs_and_prep_ms,
                p.dspark_draft_ms,
            },
        );
    }
}

// ============================================================================
// 3. `inkmax bench` — Noise-Controlled Benchmark Suite (`inference-optimisation-skill`)
// ============================================================================

fn medianF64(vals: []f64) f64 {
    std.mem.sort(f64, vals, {}, std.sort.asc(f64));
    const n = vals.len;
    if (n == 0) return 0.0;
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

fn iqrF64(sorted_vals: []const f64) f64 {
    const n = sorted_vals.len;
    if (n < 4) return 0.0;
    return sorted_vals[(3 * n) / 4] - sorted_vals[n / 4];
}

fn runBench(allocator: std.mem.Allocator, model_dir: []const u8, runs: usize, tag: []const u8, ledger_path: []const u8) !void {
    const n_runs = @max(runs, 6);
    posix_io.printOut("=== inkmax :: Controlled Benchmark Suite (runs={d}, tag={s}) ===\n", .{ n_runs, tag });

    var tok = try loadTokenizerFromModelDir(allocator, model_dir);
    defer tok.deinit();

    var eng = try Engine.init(allocator, model_dir, .{
        .max_context = 16384,
        .kv_mode = .bf16,
        .load_dspark = true,
        .use_mmap_cache = true,
    });
    defer eng.deinit();

    posix_io.printOut("[Init] Device: {s} | Weights: {d:.2} GiB | Load: {d:.2} ms (mmap_cache={})\n\n", .{
        eng.deviceName(),
        @as(f64, @floatFromInt(eng.weights.total_bytes)) / (1024.0 * 1024.0 * 1024.0),
        eng.weights.load_ms,
        eng.weights.loaded_from_cache,
    });

    // Build 512-token and 4096-token prompts + structured C code & prose prompts
    const code_msgs = [_]ChatMessage{
        .{
            .role = "user",
            .content = "Write a complete, self-contained C99 implementation of a 32-bit unsigned integer 4-pass LSD base-256 radix sort `void radix_sort_u32(uint32_t *a, uint32_t *tmp, size_t n)`, followed by a binary search helper `size_t lower_bound_u32(const uint32_t *a, size_t n, uint32_t key)` and a test harness sorting 65536 Xorshift32 values.",
        },
    };
    const code_prompt_str = try tok.formatChatPromptWithOptions(allocator, &code_msgs, .{
        .reasoning_effort = "none",
        .enable_thinking = false,
        .prefill_assistant_text = false,
    });
    defer allocator.free(code_prompt_str);
    const code_prompt_ids = try tok.encode(allocator, code_prompt_str);
    defer allocator.free(code_prompt_ids);

    const prose_msgs = [_]ChatMessage{
        .{
            .role = "user",
            .content = "Explain the architectural trade-offs between unified memory on Apple Silicon Ultra chips and discrete GDDR7 GPUs for sparse Mixture-of-Experts language model inference, covering memory bandwidth ceilings, KV cache capacity at 1M context, and speculative block decoding.",
        },
    };
    const prose_prompt_str = try tok.formatChatPromptWithOptions(allocator, &prose_msgs, .{
        .reasoning_effort = "none",
        .enable_thinking = false,
        .prefill_assistant_text = false,
    });
    defer allocator.free(prose_prompt_str);
    const prose_prompt_ids = try tok.encode(allocator, prose_prompt_str);
    defer allocator.free(prose_prompt_ids);

    const pad_512 = try allocator.alloc(u32, 512);
    defer allocator.free(pad_512);
    for (pad_512, 0..) |*v, i| v.* = code_prompt_ids[i % code_prompt_ids.len];

    const pad_4096 = try allocator.alloc(u32, 4096);
    defer allocator.free(pad_4096);
    for (pad_4096, 0..) |*v, i| v.* = code_prompt_ids[i % code_prompt_ids.len];

    // Warmup GPU clocks & Metal pipelines
    _ = try eng.generateTokens(code_prompt_ids, .{ .max_new_tokens = 32, .stop_on_eos = false, .draft_depth_override = @as(?u32, 5) }, null, null, null);

    // 1. Prefill @ 512 & 4096
    const pf512_vals = try allocator.alloc(f64, n_runs);
    defer allocator.free(pf512_vals);
    const pf4k_vals = try allocator.alloc(f64, n_runs);
    defer allocator.free(pf4k_vals);

    for (0..n_runs) |r| {
        const t0 = engine_mod.monotonicNs();
        _ = try eng.prefill(pad_512, false);
        const ms512 = @as(f64, @floatFromInt(engine_mod.monotonicNs() - t0)) / 1e6;
        pf512_vals[r] = 512.0 * 1000.0 / ms512;

        const t1 = engine_mod.monotonicNs();
        _ = try eng.prefill(pad_4096, false);
        const ms4k = @as(f64, @floatFromInt(engine_mod.monotonicNs() - t1)) / 1e6;
        pf4k_vals[r] = 4096.0 * 1000.0 / ms4k;
    }
    const med_pf512 = medianF64(pf512_vals);
    const med_pf4k = medianF64(pf4k_vals);

    // 2. Plain L=1 Decode @ 512 ctx (128 tokens)
    const dec_l1_vals = try allocator.alloc(f64, n_runs);
    defer allocator.free(dec_l1_vals);
    for (0..n_runs) |r| {
        const res = try eng.generateTokens(pad_512, .{
            .max_new_tokens = 128,
            .stop_on_eos = false,
            .draft_depth_override = @as(?u32, 0),
        }, null, null, null);
        dec_l1_vals[r] = res.decode_tps;
    }
    const med_l1 = medianF64(dec_l1_vals);

    // 3. Interleaved Speculative Depth Sweep on C Code & Prose (256 tokens)
    const depths = [_]?u32{ 3, 5, 7, null };
    var best_code_tps: f64 = 0.0;
    var best_code_acc: f64 = 0.0;
    var best_code_label: []const u8 = "auto";

    posix_io.printOut("Workload                         | Median tok/s |   IQR   | Accept % | vs oMLX 0.8.3\n", .{});
    posix_io.printOut("---------------------------------+--------------+---------+----------+--------------\n", .{});
    const pf4k_pct = (med_pf4k / 3670.6 - 1.0) * 100.0;
    const l1_pct = (med_l1 / 60.8 - 1.0) * 100.0;
    posix_io.printOut("Prefill @ 512                    | {d:12.1} | {d:7.1} |        - | -\n", .{ med_pf512, iqrF64(pf512_vals) });
    posix_io.printOut("Prefill @ 4096                   | {d:12.1} | {d:7.1} |        - | {s}{d:.1}% (vs 3670.6)\n", .{
        med_pf4k,
        iqrF64(pf4k_vals),
        if (pf4k_pct >= 0) "+" else "",
        pf4k_pct,
    });
    posix_io.printOut("Decode L=1 (512 ctx, d=0)        | {d:12.1} | {d:7.1} |        - | {s}{d:.1}% (vs 60.8)\n", .{
        med_l1,
        iqrF64(dec_l1_vals),
        if (l1_pct >= 0) "+" else "",
        l1_pct,
    });

    const run_vals = try allocator.alloc(f64, n_runs);
    defer allocator.free(run_vals);

    for (depths) |d_opt| {
        var last_acc: f64 = 0.0;
        for (0..n_runs) |r| {
            const res = try eng.generateTokens(code_prompt_ids, .{
                .max_new_tokens = 256,
                .stop_on_eos = false,
                .draft_depth_override = d_opt,
                .use_pruned_vocab_override = true,
            }, null, null, null);
            run_vals[r] = res.decode_tps;
            last_acc = res.accept_rate;
        }
        const med = medianF64(run_vals);
        const label = if (d_opt) |d| switch (d) {
            3 => "d=3",
            5 => "d=5",
            7 => "d=7",
            else => "fixed",
        } else "auto";
        if (med > best_code_tps) {
            best_code_tps = med;
            best_code_acc = last_acc;
            best_code_label = label;
        }
        const pct = (med / 102.3 - 1.0) * 100.0;
        posix_io.printOut("Code + DSpark ({s:4}, Q4 head)   | {d:12.1} | {d:7.1} | {d:7.1}% | {s}{d:.1}% (vs 102.3)\n", .{
            label,
            med,
            iqrF64(run_vals),
            last_acc * 100.0,
            if (pct >= 0) "+" else "",
            pct,
        });
    }

    // Interleaved A/B control: Q8 target lm_head vs Q4 draft_lm_head at d=7
    var unpruned_acc: f64 = 0.0;
    for (0..n_runs) |r| {
        const res = try eng.generateTokens(code_prompt_ids, .{
            .max_new_tokens = 256,
            .stop_on_eos = false,
            .draft_depth_override = @as(?u32, 7),
            .use_pruned_vocab_override = false,
        }, null, null, null);
        run_vals[r] = res.decode_tps;
        unpruned_acc = res.accept_rate;
    }
    const med_unpruned = medianF64(run_vals);
    const unp_pct = (med_unpruned / 102.3 - 1.0) * 100.0;
    posix_io.printOut("Code + DSpark (d=7, Q8 head)    | {d:12.1} | {d:7.1} | {d:7.1}% | {s}{d:.1}% (vs 102.3)\n", .{
        med_unpruned,
        iqrF64(run_vals),
        unpruned_acc * 100.0,
        if (unp_pct >= 0) "+" else "",
        unp_pct,
    });

    // Prose + DSpark (auto, Q4 head)
    var prose_acc: f64 = 0.0;
    for (0..n_runs) |r| {
        const res = try eng.generateTokens(prose_prompt_ids, .{
            .max_new_tokens = 256,
            .stop_on_eos = false,
            .draft_depth_override = @as(?u32, null),
            .use_pruned_vocab_override = true,
        }, null, null, null);
        run_vals[r] = res.decode_tps;
        prose_acc = res.accept_rate;
    }
    const med_prose = medianF64(run_vals);
    const prose_pct = (med_prose / 85.0 - 1.0) * 100.0;
    posix_io.printOut("Prose + DSpark (auto, Q4 head)  | {d:12.1} | {d:7.1} | {d:7.1}% | {s}{d:.1}% (vs 85.0)\n", .{
        med_prose,
        iqrF64(run_vals),
        prose_acc * 100.0,
        if (prose_pct >= 0) "+" else "",
        prose_pct,
    });

    // Direct Structured C Code (empty thinking block prefilled -> pure C99 code stream!)
    var direct_code_str: std.ArrayList(u8) = .empty;
    defer direct_code_str.deinit(allocator);
    try direct_code_str.appendSlice(allocator, code_prompt_str);
    try direct_code_str.appendSlice(allocator, "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>```c\n");
    const direct_code_ids = try tok.encode(allocator, direct_code_str.items);
    defer allocator.free(direct_code_ids);

    var direct_code_acc: f64 = 0.0;
    for (0..n_runs) |r| {
        const res = try eng.generateTokens(direct_code_ids, .{
            .max_new_tokens = 256,
            .stop_on_eos = false,
            .draft_depth_override = @as(?u32, null),
            .use_pruned_vocab_override = true,
        }, null, null, null);
        run_vals[r] = res.decode_tps;
        direct_code_acc = res.accept_rate;
    }
    const med_direct_code = medianF64(run_vals);
    const dc_pct = (med_direct_code / 102.3 - 1.0) * 100.0;
    posix_io.printOut("Structured C Code (direct, auto)| {d:12.1} | {d:7.1} | {d:7.1}% | {s}{d:.1}% (vs 102.3)\n", .{
        med_direct_code,
        iqrF64(run_vals),
        direct_code_acc * 100.0,
        if (dc_pct >= 0) "+" else "",
        dc_pct,
    });

    // 1M Context Memory Accounting
    const w_gib = @as(f64, @floatFromInt(eng.weights.total_bytes)) / (1024.0 * 1024.0 * 1024.0);
    const kv_1m_q4_gib = @as(f64, @floatFromInt(1_048_576 * 8 * (2 * StateArena.kvBytesPerTokenPerTensor(.q4) + StateArena.kvScaleBytesPerTokenPerVisit(.q4)))) / (1024.0 * 1024.0 * 1024.0);
    const slide_q4_gib = @as(f64, @floatFromInt(StateArena.slide_cap * 40 * (2 * StateArena.kvBytesPerTokenPerTensor(.q4) + StateArena.kvScaleBytesPerTokenPerVisit(.q4)))) / (1024.0 * 1024.0 * 1024.0);
    posix_io.printOut(
        "\n[1M Context Footprint (Q4 KV)] Weights: {d:.2} GiB + Full KV (1,048,576 tok): {d:.2} GiB + Sliding KV: {d:.2} GiB = {d:.2} GiB total (zero spill on 256 GiB M5 Ultra!)\n",
        .{ w_gib, kv_1m_q4_gib, slide_q4_gib, w_gib + kv_1m_q4_gib + slide_q4_gib },
    );

    // Append JSON record to ledger.jsonl
    var line_buf: [1024]u8 = undefined;
    const line = try std.fmt.bufPrint(
        &line_buf,
        "{{\"tag\":\"{s}\",\"runs\":{d},\"load_ms\":{d:.2},\"mmap_cache\":{},\"prefill_512_tps\":{d:.2},\"prefill_4096_tps\":{d:.2},\"decode_l1_tps\":{d:.2},\"best_code_depth\":\"{s}\",\"code_dspark_tps\":{d:.2},\"code_accept_rate\":{d:.4},\"code_unpruned_tps\":{d:.2},\"prose_dspark_tps\":{d:.2},\"prose_accept_rate\":{d:.4},\"code_direct_tps\":{d:.2},\"code_direct_accept_rate\":{d:.4}}}\n",
        .{
            tag,
            n_runs,
            eng.weights.load_ms,
            eng.weights.loaded_from_cache,
            med_pf512,
            med_pf4k,
            med_l1,
            best_code_label,
            best_code_tps,
            best_code_acc,
            med_unpruned,
            med_prose,
            prose_acc,
            med_direct_code,
            direct_code_acc,
        },
    );
    posix_io.appendFileLine(ledger_path, line) catch {};
}

// ============================================================================
// 4. `inkmax run` — Interactive Streaming CLI Generation
// ============================================================================

const CliStreamPrinter = struct {
    tok: *const Tokenizer,
    parser: srv_mod.ControlStreamParser = undefined,
    in_thinking: bool = false,
    printed_answer_sep: bool = false,

    fn onDelta(ctx_ptr: *anyopaque, kind: srv_mod.DeltaKind, text: []const u8) !void {
        if (text.len == 0) return;
        const self: *CliStreamPrinter = @ptrCast(@alignCast(ctx_ptr));
        switch (kind) {
            .reasoning_content => {
                if (!self.in_thinking) {
                    posix_io.writeFd(2, "\x1b[2m[thinking] ");
                    self.in_thinking = true;
                }
                posix_io.writeFd(2, text);
            },
            .content, .tool_json_delta => {
                if (self.in_thinking and !self.printed_answer_sep) {
                    posix_io.writeFd(2, "\x1b[0m\n\n");
                    self.printed_answer_sep = true;
                }
                posix_io.writeFd(1, text);
            },
            .tool_json_end => {},
        }
    }

    fn onBytes(ctx_ptr: *anyopaque, bytes: []const u8) !bool {
        const self: *CliStreamPrinter = @ptrCast(@alignCast(ctx_ptr));
        return self.parser.feedBytes(bytes);
    }

    fn onTokenId(ctx_ptr: *anyopaque, id: u32) !bool {
        const self: *CliStreamPrinter = @ptrCast(@alignCast(ctx_ptr));
        return self.parser.feedToken(self.tok, id);
    }
};

const RawCliPrinter = struct {
    tok: *const Tokenizer,
    streamer: srv_mod.RawCompletionStreamer = undefined,

    fn onText(_: *anyopaque, utf8_text: []const u8) !void {
        posix_io.writeFd(1, utf8_text);
    }

    fn onBytes(ctx_ptr: *anyopaque, bytes: []const u8) !bool {
        const self: *RawCliPrinter = @ptrCast(@alignCast(ctx_ptr));
        return self.streamer.feedBytes(bytes);
    }

    fn onTokenId(ctx_ptr: *anyopaque, id: u32) !bool {
        const self: *RawCliPrinter = @ptrCast(@alignCast(ctx_ptr));
        return self.streamer.feedToken(self.tok, id);
    }
};

fn runCliGenerate(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    prompt: []const u8,
    max_tokens: u32,
    enable_thinking: bool,
    effort: []const u8,
    kv_mode: KvCacheMode,
    max_ctx: u32,
    draft_depth: ?u32,
    raw_override: ?bool,
) !void {
    const meta = weights_mod.detectModelMeta(allocator, model_dir);
    const use_raw = raw_override orelse meta.is_base;

    var tok = try loadTokenizerFromModelDir(allocator, model_dir);
    defer tok.deinit();

    var eng = try Engine.init(allocator, model_dir, .{
        .max_context = max_ctx,
        .kv_mode = kv_mode,
        .load_dspark = (draft_depth == null or draft_depth.? > 0),
        .fixed_draft_depth = draft_depth,
    });
    defer eng.deinit();

    var res: engine_mod.GenerateResult = undefined;
    if (use_raw) {
        const prompt_ids = try tok.encode(allocator, prompt);
        defer allocator.free(prompt_ids);

        var raw_printer = RawCliPrinter{ .tok = &tok };
        raw_printer.streamer = srv_mod.RawCompletionStreamer.init(allocator, &.{}, &raw_printer, RawCliPrinter.onText);
        defer raw_printer.streamer.pending.deinit(allocator);
        const sink = srv_mod.TokenSink{
            .ctx = &raw_printer,
            .on_bytes_fn = RawCliPrinter.onBytes,
            .on_token_id_fn = RawCliPrinter.onTokenId,
        };

        res = try eng.generateTokens(prompt_ids, .{
            .max_new_tokens = max_tokens,
            .stop_on_eos = true,
        }, null, sink, &tok);
        try raw_printer.streamer.finish();
        posix_io.writeFd(1, "\n");
    } else {
        const msgs = [_]ChatMessage{
            .{ .role = "user", .content = prompt },
        };
        const formatted = try tok.formatChatPromptWithOptions(allocator, &msgs, .{
            .reasoning_effort = effort,
            .enable_thinking = enable_thinking,
            .prefill_assistant_text = false,
        });
        defer allocator.free(formatted);

        const prompt_ids = try tok.encode(allocator, formatted);
        defer allocator.free(prompt_ids);

        var printer = CliStreamPrinter{ .tok = &tok };
        printer.parser = srv_mod.ControlStreamParser.init(&printer, CliStreamPrinter.onDelta);
        const sink = srv_mod.TokenSink{
            .ctx = &printer,
            .on_bytes_fn = CliStreamPrinter.onBytes,
            .on_token_id_fn = CliStreamPrinter.onTokenId,
        };

        res = try eng.generateTokens(prompt_ids, .{
            .max_new_tokens = max_tokens,
            .stop_on_eos = true,
        }, null, sink, &tok);
        try printer.parser.finish();
        if (printer.in_thinking and !printer.printed_answer_sep) {
            posix_io.writeFd(2, "\x1b[0m\n");
        }
        posix_io.writeFd(1, "\n");
    }

    posix_io.printErr(
        "\n[inkmax] load={d:.1} ms (mmap={}) | prompt={d} tok ({d:.1} tok/s) | gen={d} tok ({d:.1} tok/s, accept={d:.1}%)\n",
        .{
            eng.weights.load_ms,
            eng.weights.loaded_from_cache,
            res.prompt_tokens,
            res.prefill_tps,
            res.generated_tokens,
            res.decode_tps,
            res.accept_rate * 100.0,
        },
    );
}

// ============================================================================
// 5. `inkmax serve` — Zero-Alloc OpenAI HTTP/1.1 + SSE Server
// ============================================================================

fn runServe(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    host: []const u8,
    port: u16,
    max_ctx: u32,
    kv_mode: KvCacheMode,
    draft_depth: ?u32,
    model_id: []const u8,
    prefix_cache_entries: usize,
) !void {
    var tok = try loadTokenizerFromModelDir(allocator, model_dir);
    defer tok.deinit();

    var eng = try Engine.init(allocator, model_dir, .{
        .max_context = max_ctx,
        .kv_mode = kv_mode,
        .load_dspark = (draft_depth == null or draft_depth.? > 0),
        .fixed_draft_depth = draft_depth,
    });
    defer eng.deinit();

    var prefix_cache = engine_mod.PrefixStateCache.init(allocator, prefix_cache_entries);
    defer prefix_cache.deinit();

    var bridge_ctx = engine_mod.ServerEngineContext{
        .engine = &eng,
        .tok = &tok,
        .prefix_cache = if (prefix_cache_entries > 0) &prefix_cache else null,
    };

    var server = srv_mod.Server.init(
        allocator,
        .{
            .host = host,
            .port = port,
            .model_id = model_id,
        },
        &bridge_ctx,
        engine_mod.ServerEngineContext.generateCallback,
        &tok,
    );
    defer server.deinit();
    server.setPrefixEntriesGauge(&prefix_cache.entries_gauge);

    const actual_port = try server.bindAndListen();
    posix_io.printOut(
        "inkmax OpenAI API listening on http://{s}:{d}/v1 (model={s}, gpu={s}, ctx={d}, kv={s}, prefix-cache={d}, load={d:.1}ms, zero-malloc=on)\n",
        .{
            host,
            actual_port,
            model_id,
            eng.deviceName(),
            max_ctx,
            @tagName(kv_mode),
            prefix_cache_entries,
            eng.weights.load_ms,
        },
    );
    try server.serveForever();
}

fn printUsage() void {
    posix_io.printOut(
        \\inkmax — Zero-Dependency Zig + Metal 4 Inference Engine for Inkling 2 Mini
        \\
        \\Usage:
        \\  inkmax verify  [--model <dir>] [--golden-dir <dir>]
        \\  inkmax profile [--model <dir>]
        \\  inkmax bench   [--model <dir>] [--runs 7] [--tag <name>] [--ledger <path>]
        \\  inkmax run     [--model <dir>] -p "<prompt>" [--max-tokens N] [--raw|--chat] [--draft-depth auto|0..7] [--think|--no-think] [--effort <lvl>] [--kv bf16|q8|q4] [--ctx N]
        \\  inkmax serve   [--model <dir>] [--model-id <id>] [--host 127.0.0.1] [--port 8080] [--ctx 1048576] [--kv q4|q8|bf16] [--draft-depth auto|0..7] [--prefix-cache 16]
        \\
    , .{});
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    return runWithArgs(allocator, args);
}

pub fn runWithArgs(allocator: std.mem.Allocator, args: []const [:0]const u8) !void {
    if (args.len < 2) {
        printUsage();
        return;
    }
    const cmd = args[1];
    if (std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        printUsage();
        return;
    }

    var model_dir_opt: ?[]const u8 = resolveDefaultModelDir();
    var golden_dir: []const u8 = default_golden_dir;
    var ledger_path: []const u8 = default_ledger_path;
    var tag: []const u8 = "kiln-inkling";
    var prompt: []const u8 = "What is 17 * 23? Reply briefly.";
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var max_tokens: u32 = 512;
    var max_ctx: u32 = 32768;
    var max_ctx_set = false;
    var kv_mode: KvCacheMode = .bf16;
    var kv_set = false;
    var draft_depth: ?u32 = null;
    var enable_thinking = false;
    var effort: []const u8 = "none";
    var runs: usize = 7;
    var raw_override: ?bool = null;
    var model_id_opt: ?[]const u8 = null;
    var prefix_cache_entries: usize = 16;

    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            printUsage();
            return;
        } else if (std.mem.eql(u8, arg, "--model") or std.mem.eql(u8, arg, "-m")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            model_dir_opt = args[i];
        } else if (std.mem.eql(u8, arg, "--golden-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            golden_dir = args[i];
        } else if (std.mem.eql(u8, arg, "--ledger")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            ledger_path = args[i];
        } else if (std.mem.eql(u8, arg, "--tag")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            tag = args[i];
        } else if (std.mem.eql(u8, arg, "--runs")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            runs = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, arg, "-p") or std.mem.eql(u8, arg, "--prompt")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            prompt = args[i];
        } else if (std.mem.eql(u8, arg, "--max-tokens") or std.mem.eql(u8, arg, "-n")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            max_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--ctx")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            max_ctx = try std.fmt.parseInt(u32, args[i], 10);
            max_ctx_set = true;
        } else if (std.mem.eql(u8, arg, "--kv")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            kv_mode = try parseKvMode(args[i]);
            kv_set = true;
        } else if (std.mem.eql(u8, arg, "--draft-depth") or std.mem.eql(u8, arg, "-d")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            draft_depth = try parseDraftDepthArg(args[i]);
        } else if (std.mem.eql(u8, arg, "--think")) {
            enable_thinking = true;
            if (std.mem.eql(u8, effort, "none")) effort = "medium";
        } else if (std.mem.eql(u8, arg, "--no-think")) {
            enable_thinking = false;
            effort = "none";
        } else if (std.mem.eql(u8, arg, "--effort")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            effort = args[i];
            enable_thinking = !std.mem.eql(u8, effort, "none") and !std.mem.eql(u8, effort, "0");
        } else if (std.mem.eql(u8, arg, "--host")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            host = args[i];
        } else if (std.mem.eql(u8, arg, "--port")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, arg, "--raw")) {
            raw_override = true;
        } else if (std.mem.eql(u8, arg, "--chat")) {
            raw_override = false;
        } else if (std.mem.eql(u8, arg, "--model-id")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            model_id_opt = args[i];
        } else if (std.mem.eql(u8, arg, "--prefix-cache")) {
            i += 1;
            if (i >= args.len) return error.MissingArgValue;
            prefix_cache_entries = try std.fmt.parseInt(usize, args[i], 10);
        } else {
            posix_io.printErr("Unknown argument: {s}\n", .{arg});
            return error.UnknownArgument;
        }
    }

    const model_dir = model_dir_opt orelse {
        posix_io.printErr("error: specify --model <dir> or set KILN_INKLING_MODEL_DIR\n", .{});
        return error.MissingModelPath;
    };

    if (std.mem.eql(u8, cmd, "verify")) {
        try runVerify(allocator, model_dir, golden_dir);
    } else if (std.mem.eql(u8, cmd, "profile")) {
        try runProfile(allocator, model_dir);
    } else if (std.mem.eql(u8, cmd, "bench")) {
        try runBench(allocator, model_dir, runs, tag, ledger_path);
    } else if (std.mem.eql(u8, cmd, "run")) {
        try runCliGenerate(allocator, model_dir, prompt, max_tokens, enable_thinking, effort, kv_mode, max_ctx, draft_depth, raw_override);
    } else if (std.mem.eql(u8, cmd, "serve")) {
        const meta = weights_mod.detectModelMeta(allocator, model_dir);
        const serve_ctx: u32 = if (max_ctx_set) max_ctx else meta.model_max_length;
        const serve_kv: KvCacheMode = if (kv_set) kv_mode else .q4;
        const serve_model_id = model_id_opt orelse meta.default_model_id;
        try runServe(allocator, model_dir, host, port, serve_ctx, serve_kv, draft_depth, serve_model_id, prefix_cache_entries);
    } else {
        printUsage();
        return error.UnknownCommand;
    }
}

test {
    _ = @import("specs.zig");
    _ = @import("safetensors.zig");
    _ = @import("weights.zig");
    _ = @import("tokenizer.zig");
    _ = @import("server.zig");
    _ = @import("dspark.zig");
    _ = @import("prefix_cache.zig");
    _ = @import("engine.zig");
}
