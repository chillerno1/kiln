//! Zero-dependency repository privacy, PII, and secret scanner (`kiln check-privacy`).
//! Keeps local home paths, mDNS/Tailscale machine identifiers, API keys, private keys,
//! and non-noreply git commit identities out of tracked files and commit history.
//!
//! Written with programmatic token scanners so this file contains zero literal private
//! strings and passes its own working-tree scan.
const std = @import("std");

pub const Rule = enum {
    user_home_path,
    mdns_host,
    tailscale_ip,
    tailnet_domain,
    secret_private_key,
    secret_api_token,
    commit_identity,

    pub fn label(self: Rule) []const u8 {
        return switch (self) {
            .user_home_path => "user-home-path",
            .mdns_host => "mdns-host",
            .tailscale_ip => "tailscale-ip",
            .tailnet_domain => "tailnet-domain",
            .secret_private_key => "secret-private-key",
            .secret_api_token => "secret-api-token",
            .commit_identity => "commit-identity",
        };
    }
};

pub const Finding = struct {
    where: []const u8,
    rule: Rule,
    snippet: []const u8,
};

pub const ScanReport = struct {
    files_scanned: usize = 0,
    commits_scanned: usize = 0,
    findings: []Finding = &.{},
};

const allowed_home_placeholders = [_][]const u8{
    "Shared",
    "runner",
    "user",
    "USER",
    "you",
    "ubuntu",
    "alice",
    "bob",
};

fn isIdentChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '-' or ch == '.';
}

fn isWordChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch) or ch == '_';
}

fn isAllowedHomeUser(name: []const u8) bool {
    for (allowed_home_placeholders) |allow| {
        if (std.mem.eql(u8, name, allow)) return true;
    }
    return false;
}

/// Scans a single line of text and appends any privacy/secret violations to `out`.
pub fn scanLine(
    arena: std.mem.Allocator,
    where: []const u8,
    line: []const u8,
    out: *std.ArrayList(Finding),
) !void {
    try checkHomePaths(arena, where, line, out);
    try checkMdnsAndTailnet(arena, where, line, out);
    try checkTailscaleIp(arena, where, line, out);
    try checkSecrets(arena, where, line, out);
}

fn appendFinding(
    arena: std.mem.Allocator,
    where: []const u8,
    rule: Rule,
    match_text: []const u8,
    out: *std.ArrayList(Finding),
) !void {
    const clipped = match_text[0..@min(match_text.len, 96)];
    try out.append(arena, .{
        .where = try arena.dupe(u8, where),
        .rule = rule,
        .snippet = try arena.dupe(u8, clipped),
    });
}

fn checkHomePaths(
    arena: std.mem.Allocator,
    where: []const u8,
    line: []const u8,
    out: *std.ArrayList(Finding),
) !void {
    const prefixes = [_][]const u8{ "/Users/", "/home/" };
    for (prefixes) |pfx| {
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, line, pos, pfx)) |idx| {
            pos = idx + pfx.len;
            // Require path boundary before leading `/` (exclude URL subpaths like `api/users/foo`).
            if (idx > 0 and (std.ascii.isAlphanumeric(line[idx - 1]) or line[idx - 1] == '_')) {
                continue;
            }
            if (pos >= line.len or !(std.ascii.isAlphabetic(line[pos]) or line[pos] == '_')) {
                continue;
            }
            var end = pos + 1;
            while (end < line.len and isIdentChar(line[end])) : (end += 1) {}
            const user = line[pos..end];
            if (!isAllowedHomeUser(user)) {
                try appendFinding(arena, where, .user_home_path, line[idx..end], out);
            }
        }
    }
}

fn checkMdnsAndTailnet(
    arena: std.mem.Allocator,
    where: []const u8,
    line: []const u8,
    out: *std.ArrayList(Finding),
) !void {
    // 1. Tailnet domain `*.ts.net`
    {
        const sfx = ".ts.net";
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, line, pos, sfx)) |idx| {
            pos = idx + sfx.len;
            if (pos < line.len and isIdentChar(line[pos])) continue;
            if (idx == 0 or !std.ascii.isAlphanumeric(line[idx - 1])) continue;
            var start = idx;
            while (start > 0 and (std.ascii.isAlphanumeric(line[start - 1]) or line[start - 1] == '-' or line[start - 1] == '.')) {
                start -= 1;
            }
            try appendFinding(arena, where, .tailnet_domain, line[start..pos], out);
        }
    }

    // 2. mDNS local hostnames (hyphenated `<name>.<local|lan>`, or `@` / `//` host contexts)
    const suffixes = [_][]const u8{ ".local", ".lan" };
    for (suffixes) |sfx| {
        var pos: usize = 0;
        while (std.mem.indexOfPos(u8, line, pos, sfx)) |idx| {
            pos = idx + sfx.len;
            if (pos < line.len and (isWordChar(line[pos]) or line[pos] == '-' or line[pos] == '.')) {
                continue;
            }
            if (idx == 0 or !std.ascii.isAlphanumeric(line[idx - 1])) continue;
            var start = idx;
            var has_hyphen = false;
            while (start > 0 and (std.ascii.isAlphanumeric(line[start - 1]) or line[start - 1] == '-')) {
                start -= 1;
                if (line[start] == '-') has_hyphen = true;
            }
            if (start == idx or !std.ascii.isAlphanumeric(line[start])) continue;
            // Ignore struct/member access like `foo.bar.local` or `_foo.local`
            if (start > 0 and (line[start - 1] == '.' or line[start - 1] == '_')) continue;
            const has_host_ctx = (start > 0 and line[start - 1] == '@') or
                (start >= 2 and line[start - 2] == '/' and line[start - 1] == '/');
            if (has_hyphen or has_host_ctx) {
                try appendFinding(arena, where, .mdns_host, line[start..pos], out);
            }
        }
    }
}

fn parseOctet(line: []const u8, idx: *usize) ?u8 {
    const start = idx.*;
    var val: u16 = 0;
    var digits: usize = 0;
    while (idx.* < line.len and std.ascii.isDigit(line[idx.*])) : (idx.* += 1) {
        digits += 1;
        if (digits > 3) return null;
        val = val * 10 + (line[idx.*] - '0');
    }
    if (digits == 0 or val > 255) return null;
    if (digits > 1 and line[start] == '0') return null;
    return @intCast(val);
}

fn checkTailscaleIp(
    arena: std.mem.Allocator,
    where: []const u8,
    line: []const u8,
    out: *std.ArrayList(Finding),
) !void {
    const pfx = "100.";
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, line, pos, pfx)) |idx| {
        pos = idx + pfx.len;
        if (idx > 0 and (std.ascii.isDigit(line[idx - 1]) or line[idx - 1] == '.')) continue;
        var cur = pos;
        const b2 = parseOctet(line, &cur) orelse continue;
        if (b2 < 64 or b2 > 127) continue;
        if (cur >= line.len or line[cur] != '.') continue;
        cur += 1;
        _ = parseOctet(line, &cur) orelse continue;
        if (cur >= line.len or line[cur] != '.') continue;
        cur += 1;
        _ = parseOctet(line, &cur) orelse continue;
        if (cur < line.len and (std.ascii.isDigit(line[cur]) or line[cur] == '.')) continue;
        try appendFinding(arena, where, .tailscale_ip, line[idx..cur], out);
    }
}

fn countRun(s: []const u8, comptime mode: enum { alnum, alnum_under, alnum_slug, upper_alnum }) usize {
    var n: usize = 0;
    for (s) |ch| {
        const ok = switch (mode) {
            .alnum => std.ascii.isAlphanumeric(ch),
            .alnum_under => std.ascii.isAlphanumeric(ch) or ch == '_',
            .alnum_slug => std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '-',
            .upper_alnum => std.ascii.isUpper(ch) or std.ascii.isDigit(ch),
        };
        if (!ok) break;
        n += 1;
    }
    return n;
}

fn checkSecrets(
    arena: std.mem.Allocator,
    where: []const u8,
    line: []const u8,
    out: *std.ArrayList(Finding),
) !void {
    // 1. PEM private key header (split across two checks so this source file never triggers itself)
    const pem_open = "-----" ++ "BEGIN ";
    const pem_close = "PRIVATE " ++ "KEY-----";
    if (std.mem.indexOf(u8, line, pem_open)) |open_idx| {
        if (std.mem.indexOfPos(u8, line, open_idx + pem_open.len, pem_close)) |close_idx| {
            try appendFinding(arena, where, .secret_private_key, line[open_idx .. close_idx + pem_close.len], out);
        }
    }

    // 2. Token prefixes: `sk-`, `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_`, `github_pat_`, `hf_`, `AKIA`/`ASIA`, `xox*-`
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        if (i > 0 and isWordChar(line[i - 1])) continue;
        const tail = line[i..];

        if (std.mem.startsWith(u8, tail, "sk-")) {
            const run = countRun(tail[3..], .alnum_slug);
            if (run >= 24) {
                try appendFinding(arena, where, .secret_api_token, tail[0 .. 3 + run], out);
                i += 2 + run;
                continue;
            }
        }
        if (tail.len >= 40 and std.mem.startsWith(u8, tail, "gh") and tail[3] == '_' and
            (tail[2] == 'p' or tail[2] == 'o' or tail[2] == 'u' or tail[2] == 's' or tail[2] == 'r'))
        {
            const run = countRun(tail[4..], .alnum);
            if (run >= 36) {
                try appendFinding(arena, where, .secret_api_token, tail[0 .. 4 + run], out);
                i += 3 + run;
                continue;
            }
        }
        if (std.mem.startsWith(u8, tail, "github_pat_")) {
            const run = countRun(tail[11..], .alnum_under);
            if (run >= 40) {
                try appendFinding(arena, where, .secret_api_token, tail[0 .. 11 + run], out);
                i += 10 + run;
                continue;
            }
        }
        if (std.mem.startsWith(u8, tail, "hf_")) {
            const run = countRun(tail[3..], .alnum);
            if (run >= 30) {
                try appendFinding(arena, where, .secret_api_token, tail[0 .. 3 + run], out);
                i += 2 + run;
                continue;
            }
        }
        if (std.mem.startsWith(u8, tail, "AKIA") or std.mem.startsWith(u8, tail, "ASIA")) {
            const run = countRun(tail[4..], .upper_alnum);
            if (run == 16 and (4 + run == tail.len or !isWordChar(tail[4 + run]))) {
                try appendFinding(arena, where, .secret_api_token, tail[0..20], out);
                i += 19;
                continue;
            }
        }
        if (tail.len >= 15 and std.mem.startsWith(u8, tail, "xox") and tail[4] == '-' and
            (tail[3] == 'a' or tail[3] == 'b' or tail[3] == 'p' or tail[3] == 'r' or tail[3] == 's'))
        {
            const run = countRun(tail[5..], .alnum_slug);
            if (run >= 10) {
                try appendFinding(arena, where, .secret_api_token, tail[0 .. 5 + run], out);
                i += 4 + run;
                continue;
            }
        }
    }
}

/// Validates that a git commit email is a GitHub noreply identity (`@users.noreply.github.com`,
/// or `noreply@github.com` when `is_committer` is true for web merges).
pub fn isAllowedCommitEmail(email: []const u8, is_committer: bool) bool {
    const trimmed = std.mem.trim(u8, email, " \t\r\n");
    if (is_committer and std.ascii.eqlIgnoreCase(trimmed, "noreply@github.com")) {
        return true;
    }
    const domain = "@users.noreply.github.com";
    if (trimmed.len <= domain.len) return false;
    const local = trimmed[0 .. trimmed.len - domain.len];
    const dom = trimmed[trimmed.len - domain.len ..];
    if (!std.ascii.eqlIgnoreCase(dom, domain)) return false;

    const login_part = if (std.mem.indexOfScalar(u8, local, '+')) |plus| blk: {
        if (plus == 0) return false;
        for (local[0..plus]) |ch| if (!std.ascii.isDigit(ch)) return false;
        break :blk local[plus + 1 ..];
    } else local;

    const core_login = if (std.mem.endsWith(u8, login_part, "[bot]"))
        login_part[0 .. login_part.len - 5]
    else
        login_part;
    if (core_login.len == 0) return false;
    for (core_login) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '-')) return false;
    }
    return true;
}

fn runGit(arena: std.mem.Allocator, io: std.Io, repo_dir: []const u8, argv: []const []const u8) ![]u8 {
    const res = try std.process.run(arena, io, .{
        .argv = argv,
        .cwd = .{ .path = repo_dir },
        .stdout_limit = .limited(64 << 20),
        .stderr_limit = .limited(1 << 20),
    });
    switch (res.term) {
        .exited => |code| if (code != 0) return error.GitCommandFailed,
        else => return error.GitCommandFailed,
    }
    return res.stdout;
}

pub const ScanOptions = struct {
    repo_dir: []const u8 = ".",
    scan_tree: bool = true,
    check_commits: bool = true,
    commit_range: ?[]const u8 = null,
};

pub fn scanRepository(arena: std.mem.Allocator, io: std.Io, opts: ScanOptions) !ScanReport {
    var findings: std.ArrayList(Finding) = .empty;
    var files_scanned: usize = 0;
    var commits_scanned: usize = 0;

    if (opts.scan_tree) {
        const raw_list = try runGit(arena, io, opts.repo_dir, &.{ "git", "ls-files", "-z" });
        const cwd = std.Io.Dir.cwd();
        var it = std.mem.splitScalar(u8, raw_list, 0);
        while (it.next()) |rel_path| {
            if (rel_path.len == 0) continue;
            const path_where = try std.fmt.allocPrint(arena, "{s} (path)", .{rel_path});
            try scanLine(arena, path_where, rel_path, &findings);

            // Vendored CC0 upstream knowledge-base cards are third-party docs; scan paths only.
            if (std.mem.startsWith(u8, rel_path, "kb/upstream/")) continue;

            const full_path = if (std.mem.eql(u8, opts.repo_dir, "."))
                rel_path
            else
                try std.fs.path.join(arena, &.{ opts.repo_dir, rel_path });

            const data = cwd.readFileAlloc(io, full_path, arena, .limited(8 << 20)) catch continue;
            const probe_len = @min(data.len, 8192);
            if (std.mem.indexOfScalar(u8, data[0..probe_len], 0) != null) continue; // binary blob

            files_scanned += 1;
            var lines = std.mem.splitScalar(u8, data, '\n');
            var line_no: usize = 1;
            while (lines.next()) |line_raw| : (line_no += 1) {
                const line = std.mem.trimEnd(u8, line_raw, "\r");
                const where = try std.fmt.allocPrint(arena, "{s}:{d}", .{ rel_path, line_no });
                try scanLine(arena, where, line, &findings);
            }
        }
    }

    if (opts.check_commits or opts.commit_range != null) {
        const rev_arg = opts.commit_range orelse "HEAD";
        const raw_log = try runGit(arena, io, opts.repo_dir, &.{
            "git",
            "log",
            "--format=%H%x1f%ae%x1f%ce%x1f%B%x1e",
            rev_arg,
        });
        var rec_it = std.mem.splitScalar(u8, raw_log, 0x1e);
        while (rec_it.next()) |rec_raw| {
            const rec = std.mem.trim(u8, rec_raw, " \t\r\n");
            if (rec.len == 0) continue;
            var fld_it = std.mem.splitScalar(u8, rec, 0x1f);
            const sha = fld_it.next() orelse continue;
            const author_email = fld_it.next() orelse continue;
            const committer_email = fld_it.next() orelse continue;
            const body = fld_it.rest();
            const short_sha = sha[0..@min(sha.len, 12)];
            commits_scanned += 1;

            if (!isAllowedCommitEmail(author_email, false)) {
                const where = try std.fmt.allocPrint(arena, "commit {s} (author)", .{short_sha});
                try appendFinding(arena, where, .commit_identity, author_email, &findings);
            }
            if (!isAllowedCommitEmail(committer_email, true)) {
                const where = try std.fmt.allocPrint(arena, "commit {s} (committer)", .{short_sha});
                try appendFinding(arena, where, .commit_identity, committer_email, &findings);
            }

            var msg_lines = std.mem.splitScalar(u8, body, '\n');
            var msg_no: usize = 1;
            while (msg_lines.next()) |mline| : (msg_no += 1) {
                const where = try std.fmt.allocPrint(arena, "commit {s} message:{d}", .{ short_sha, msg_no });
                try scanLine(arena, where, std.mem.trimEnd(u8, mline, "\r"), &findings);
            }
        }

        if (opts.commit_range) |rng| {
            const raw_diff = try runGit(arena, io, opts.repo_dir, &.{
                "git",
                "diff",
                "--no-color",
                "--no-ext-diff",
                "-U0",
                rng,
                "--",
                ":!kb/upstream/**",
            });
            var cur_file: []const u8 = "(diff)";
            var diff_lines = std.mem.splitScalar(u8, raw_diff, '\n');
            while (diff_lines.next()) |dline_raw| {
                const dline = std.mem.trimEnd(u8, dline_raw, "\r");
                if (std.mem.startsWith(u8, dline, "+++ b/")) {
                    cur_file = dline[6..];
                } else if (dline.len > 1 and dline[0] == '+' and !std.mem.startsWith(u8, dline, "+++")) {
                    const where = try std.fmt.allocPrint(arena, "{s} (diff {s})", .{ cur_file, rng });
                    try scanLine(arena, where, dline[1..], &findings);
                }
            }
        }
    }

    return .{
        .files_scanned = files_scanned,
        .commits_scanned = commits_scanned,
        .findings = findings.items,
    };
}
