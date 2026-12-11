//! Standalone zero-Metal CLI entrypoint for `zig build check-privacy` (runs on any CI runner + git pre-push hook).
const std = @import("std");
const privacy = @import("harness/privacy.zig");

pub fn main(init: std.process.Init) void {
    const arena = init.arena.allocator();
    const io = init.io;
    const args = init.minimal.args.toSlice(arena) catch {
        std.process.exit(2);
    };

    var stdout_buf: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &stdout_buf);
    const out = &stdout.interface;

    const ok = runCli(arena, io, args[1..], out) catch |err| {
        std.debug.print("kiln check-privacy: {s}\n", .{@errorName(err)});
        std.process.exit(2);
    };
    out.flush() catch {};
    if (!ok) std.process.exit(1);
}

/// Shared implementation invoked by both `kiln check-privacy` and `zig build check-privacy`.
/// Returns `true` when 0 findings are detected.
pub fn runCli(
    arena: std.mem.Allocator,
    io: std.Io,
    tail: []const [:0]const u8,
    out: *std.Io.Writer,
) !bool {
    var opts: privacy.ScanOptions = .{};
    var i: usize = 0;
    while (i < tail.len) : (i += 1) {
        const arg = tail[i];
        if (std.mem.eql(u8, arg, "--no-tree")) {
            opts.scan_tree = false;
        } else if (std.mem.eql(u8, arg, "--no-commits")) {
            opts.check_commits = false;
        } else if (std.mem.eql(u8, arg, "--range")) {
            i += 1;
            if (i >= tail.len) return error.MissingFlagValue;
            opts.commit_range = tail[i];
        } else if (std.mem.eql(u8, arg, "--repo")) {
            i += 1;
            if (i >= tail.len) return error.MissingFlagValue;
            opts.repo_dir = tail[i];
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kiln check-privacy [--range A..B] [--no-tree] [--no-commits] [--repo DIR]\n");
            return true;
        } else {
            return error.UnknownFlag;
        }
    }

    const report = try privacy.scanRepository(arena, io, opts);
    for (report.findings) |f| {
        try out.print("{s}: [{s}] {s}\n", .{ f.where, f.rule.label(), f.snippet });
    }
    try out.print(
        "kiln check-privacy: {d} finding(s) across {d} file(s) and {d} commit(s)\n",
        .{ report.findings.len, report.files_scanned, report.commits_scanned },
    );
    return report.findings.len == 0;
}
