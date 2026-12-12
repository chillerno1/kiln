//! Standalone zero-Metal CLI entrypoint for `zig build check-docs` (runs on any CI runner + git pre-push hook).
const std = @import("std");
const docs = @import("harness/docs.zig");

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
        std.debug.print("kiln check-docs: {s}\n", .{@errorName(err)});
        std.process.exit(2);
    };
    out.flush() catch {};
    if (!ok) std.process.exit(1);
}

/// Shared implementation invoked by both `kiln check-docs` and `zig build check-docs`.
/// Returns `true` when 0 findings are detected.
pub fn runCli(
    arena: std.mem.Allocator,
    io: std.Io,
    tail: []const [:0]const u8,
    out: *std.Io.Writer,
) !bool {
    var opts: docs.CheckOptions = .{};
    var i: usize = 0;
    while (i < tail.len) : (i += 1) {
        const arg = tail[i];
        if (std.mem.eql(u8, arg, "--repo")) {
            i += 1;
            if (i >= tail.len) return error.MissingFlagValue;
            opts.repo_dir = tail[i];
        } else if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            try out.writeAll("Usage: kiln check-docs [--repo DIR]\n");
            return true;
        } else {
            return error.UnknownFlag;
        }
    }

    const report = try docs.checkRepository(arena, io, opts);
    for (report.findings) |f| {
        try out.print("{s}: [{s}] {s}\n", .{ f.where, f.rule.label(), f.detail });
    }
    try out.print(
        "kiln check-docs: {d} finding(s) across {d} markdown file(s), {d} link(s), and {d} CLI invocation(s)\n",
        .{ report.findings.len, report.files_scanned, report.links_checked, report.commands_checked },
    );
    return report.findings.len == 0;
}
