//! Zero-copy POSIX mmap wrapper with 16 KiB Apple Silicon page alignment
//! checks and per-mapping madvise hints (random for PLE/Engram hash tables,
//! sequential for streamed weight shards, willneed for warm startup).
const std = @import("std");

pub const apple_page_bytes: usize = 16384;

pub const AccessHint = enum {
    normal,
    random,
    sequential,
    willneed,
};

const MADV_NORMAL: c_int = 0;
const MADV_RANDOM: c_int = 1;
const MADV_SEQUENTIAL: c_int = 2;
const MADV_WILLNEED: c_int = 3;

extern "c" fn madvise(addr: *anyopaque, len: usize, advice: c_int) c_int;

pub const MmapRegion = struct {
    bytes: []align(std.heap.page_size_min) u8,

    pub fn openReadOnly(path: []const u8, hint: AccessHint) !MmapRegion {
        if (path.len == 0 or path.len >= std.fs.max_path_bytes) return error.InvalidPath;
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        @memcpy(path_buf[0..path.len], path);
        path_buf[path.len] = 0;
        const path_z: [*:0]const u8 = path_buf[0..path.len :0];

        const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
        if ((st.mode & std.c.S.IFMT) != std.c.S.IFREG or st.size <= 0) return error.InvalidFile;
        const len = std.math.cast(usize, st.size) orelse return error.FileTooLarge;

        const ptr = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (ptr == std.c.MAP_FAILED) return error.MapFailed;

        const aligned: [*]align(std.heap.page_size_min) u8 = @ptrCast(@alignCast(ptr));
        const region: MmapRegion = .{ .bytes = aligned[0..len] };
        region.advise(0, len, hint);
        return region;
    }

    pub fn deinit(self: MmapRegion) void {
        _ = std.c.munmap(@ptrCast(self.bytes.ptr), self.bytes.len);
    }

    /// Applies an madvise hint to a page-rounded subrange of the mapping.
    pub fn advise(self: MmapRegion, offset: usize, len: usize, hint: AccessHint) void {
        if (len == 0 or offset >= self.bytes.len) return;
        const page = apple_page_bytes;
        const page_start = offset & ~(page - 1);
        const end = @min(self.bytes.len, offset +| len);
        if (end <= page_start) return;
        const c_hint: c_int = switch (hint) {
            .normal => MADV_NORMAL,
            .random => MADV_RANDOM,
            .sequential => MADV_SEQUENTIAL,
            .willneed => MADV_WILLNEED,
        };
        _ = madvise(@ptrCast(self.bytes.ptr + page_start), end - page_start, c_hint);
    }

    /// Returns a sub-slice suitable for zero-copy Metal `wrapNoCopy` (16 KiB aligned start & length).
    pub fn pageAlignedSlice(self: MmapRegion, offset: usize, len: usize) ![]u8 {
        if ((offset % apple_page_bytes) != 0 or (len % apple_page_bytes) != 0) {
            return error.UnalignedPageWindow;
        }
        if (offset > self.bytes.len or len > self.bytes.len - offset) {
            return error.OutOfBounds;
        }
        if ((@intFromPtr(self.bytes.ptr + offset) % apple_page_bytes) != 0) {
            return error.UnalignedBasePointer;
        }
        return self.bytes[offset..][0..len];
    }
};
