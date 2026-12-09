//! Embedded Optimization Knowledge Base (`kiln kb <query>`) with automatic
//! Apple Silicon Unified Memory (UMA) / Metal 4.0 NAX Tier Classification:
//!   - `native_metal4` : First-party `kb/metal4-nax/*.md` Metal 4.0 NAX cards
//!   - `tier_a_uma`    : Upstream cards transferring 1:1 to Zig + Apple Silicon UMA
//!   - `tier_b_port`   : Upstream GPU cards whose dataflow translates cleanly to Metal 4.0 NAX
//!   - `tier_c_cuda`   : PCIe/NVLink/DDR4-offload/AVX-VNNI/SASS cards (excluded unless `--all`)
const std = @import("std");

pub const UmaTier = enum {
    native_metal4,
    tier_a_uma,
    tier_b_port,
    tier_c_cuda,

    pub fn label(self: UmaTier) []const u8 {
        return switch (self) {
            .native_metal4 => "NATIVE-METAL4",
            .tier_a_uma => "TIER-A (1:1)",
            .tier_b_port => "TIER-B (MSL/NAX)",
            .tier_c_cuda => "TIER-C (CUDA/PCIe)",
        };
    }
};

pub const CardHit = struct {
    id: []const u8,
    name: []const u8,
    category: []const u8,
    summary: []const u8,
    path: []const u8,
    tier: UmaTier,
    has_negative_result: bool,
    score: i32,
};

pub fn classifyCard(is_native_metal4: bool, category: []const u8, id: []const u8, frontmatter: []const u8) UmaTier {
    if (is_native_metal4) return .native_metal4;

    if (std.mem.eql(u8, category, "multi-gpu") or std.mem.eql(u8, category, "cpu-kernels")) {
        return .tier_c_cuda;
    }
    if (std.mem.eql(u8, category, "offload-memory")) {
        // SSD/mmap page-cache techniques still apply when models exceed physical UMA; PCIe VRAM/RAM splits do not.
        if (containsIgnoreCase(id, "mmap") or containsIgnoreCase(id, "ssd") or containsIgnoreCase(id, "page-cache")) {
            return .tier_a_uma;
        }
        return .tier_c_cuda;
    }

    // Hard CUDA ISA / PTX / SASS / TMA / WGMMA / PDL exclusions
    const cuda_only_tokens = [_][]const u8{
        "sass-",
        "sm120-",
        "sm90-",
        "sm100-",
        "ptx-",
        "cubin",
        "wgmma",
        "tcgen05",
        "tmem",
        "tma-",
        "nvlink",
        "nccl",
        "pdl-",
        "wddm",
        "setmaxnreg",
    };
    for (cuda_only_tokens) |tok| {
        if (containsIgnoreCase(id, tok)) return .tier_c_cuda;
    }
    if (containsIgnoreCase(frontmatter, "SASS control") or containsIgnoreCase(frontmatter, "NVLink")) {
        return .tier_c_cuda;
    }

    const tier_a_cats = [_][]const u8{
        "methodology",
        "speculative",
        "quant-calibration",
        "model-specific",
        "kv-cache",
        "numerics",
        "sampling",
        "prefill-batching",
        "serving-system",
    };
    for (tier_a_cats) |cat| {
        if (std.mem.eql(u8, category, cat)) {
            if (containsIgnoreCase(id, "cuda-graph")) return .tier_b_port;
            return .tier_a_uma;
        }
    }

    return .tier_b_port;
}

pub fn searchKb(
    arena: std.mem.Allocator,
    io: std.Io,
    kb_root: []const u8,
    query: []const u8,
    include_tier_c: bool,
    limit: usize,
) ![]CardHit {
    var terms: std.ArrayList([]const u8) = .empty;
    var tok_it = std.mem.tokenizeAny(u8, query, " \t\r\n,;");
    while (tok_it.next()) |t| try terms.append(arena, t);

    var hits: std.ArrayList(CardHit) = .empty;

    // 1. Scan first-party `kb/metal4-nax/*.md`
    const native_dir = try std.fs.path.join(arena, &.{ kb_root, "metal4-nax" });
    scanCategoryDir(arena, io, native_dir, "metal4-nax", true, terms.items, include_tier_c, &hits) catch {};

    // 2. Scan upstream `kb/upstream/techniques/<cat>/*.md`
    const upstream_root = try std.fs.path.join(arena, &.{ kb_root, "upstream", "techniques" });
    const cwd = std.Io.Dir.cwd();
    if (cwd.openDir(io, upstream_root, .{ .iterate = true })) |up_dir_val| {
        var up_dir = up_dir_val;
        defer up_dir.close(io);
        var cat_it = up_dir.iterate();
        while (try cat_it.next(io)) |entry| {
            if (entry.kind != .directory) continue;
            const cat_name = try arena.dupe(u8, entry.name);
            const cat_path = try std.fs.path.join(arena, &.{ upstream_root, cat_name });
            scanCategoryDir(arena, io, cat_path, cat_name, false, terms.items, include_tier_c, &hits) catch continue;
        }
    } else |_| {}

    std.mem.sort(CardHit, hits.items, {}, struct {
        fn desc(_: void, a: CardHit, b: CardHit) bool {
            if (a.score != b.score) return a.score > b.score;
            return std.mem.lessThan(u8, a.id, b.id);
        }
    }.desc);

    const take = @min(limit, hits.items.len);
    return hits.items[0..take];
}

fn scanCategoryDir(
    arena: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    category: []const u8,
    is_native: bool,
    terms: []const []const u8,
    include_tier_c: bool,
    hits: *std.ArrayList(CardHit),
) !void {
    const cwd = std.Io.Dir.cwd();
    var dir = try cwd.openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".md") or std.mem.eql(u8, entry.name, "README.md")) continue;

        const full_path = try std.fs.path.join(arena, &.{ dir_path, entry.name });
        const content = cwd.readFileAlloc(io, full_path, arena, .limited(256 << 10)) catch continue;

        const fm = extractFrontmatter(content) orelse continue;
        const id = extractYamlScalar(fm, "id:") orelse entry.name[0 .. entry.name.len - 3];
        const name = extractYamlScalar(fm, "name:") orelse id;
        const summary = extractYamlScalar(fm, "summary:") orelse "";

        const tier = classifyCard(is_native, category, id, fm);
        if (tier == .tier_c_cuda and !include_tier_c) continue;

        var score: i32 = if (is_native) 15 else if (tier == .tier_a_uma) 5 else 0;
        if (terms.len > 0) {
            var matched_any = false;
            for (terms) |term| {
                var term_score: i32 = 0;
                if (containsIgnoreCase(id, term)) term_score += 24;
                if (containsIgnoreCase(name, term)) term_score += 18;
                if (containsIgnoreCase(category, term)) term_score += 12;
                if (containsIgnoreCase(summary, term)) term_score += 10;
                if (term_score == 0 and containsIgnoreCase(content, term)) term_score += 4;
                if (term_score > 0) matched_any = true;
                score += term_score;
            }
            if (!matched_any) continue;
        }

        const has_neg = containsIgnoreCase(fm, "status: rejected") or containsIgnoreCase(fm, "status: reverted");
        try hits.append(arena, .{
            .id = try arena.dupe(u8, id),
            .name = try arena.dupe(u8, name),
            .category = category,
            .summary = try arena.dupe(u8, summary),
            .path = full_path,
            .tier = tier,
            .has_negative_result = has_neg,
            .score = score,
        });
    }
}

fn extractFrontmatter(content: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, content, "---\n")) return null;
    const end = std.mem.indexOfPos(u8, content, 4, "\n---") orelse return null;
    return content[4..end];
}

fn extractYamlScalar(fm: []const u8, key: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, fm, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, key)) {
            const raw = std.mem.trim(u8, line[key.len..], " \t\r\"'");
            return raw;
        }
    }
    return null;
}

pub fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (needle.len > haystack.len) return false;
    const end = haystack.len - needle.len + 1;
    outer: for (0..end) |i| {
        for (0..needle.len) |j| {
            if (std.ascii.toLower(haystack[i + j]) != std.ascii.toLower(needle[j])) {
                continue :outer;
            }
        }
        return true;
    }
    return false;
}
