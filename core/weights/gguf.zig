//! Read-only zero-copy GGUF v3 parser. Tensor descriptors and metadata slices borrow the file mapping.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const DType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    bf16 = 30,

    pub fn tensorBytes(self: DType, elements: usize, row_width: usize) !usize {
        return switch (self) {
            .f32 => std.math.mul(usize, elements, 4),
            .f16, .bf16 => std.math.mul(usize, elements, 2),
            .q8_0 => blk: {
                if (row_width % 32 != 0) return error.InvalidGguf;
                break :blk std.math.mul(usize, elements / 32, 34);
            },
            .q4_0 => blk: {
                if (row_width % 32 != 0) return error.InvalidGguf;
                break :blk std.math.mul(usize, elements / 32, 18);
            },
            .q4_1 => blk: {
                if (row_width % 32 != 0) return error.InvalidGguf;
                break :blk std.math.mul(usize, elements / 32, 20);
            },
            .q5_0 => blk: {
                if (row_width % 32 != 0) return error.InvalidGguf;
                break :blk std.math.mul(usize, elements / 32, 22);
            },
            .q5_1 => blk: {
                if (row_width % 32 != 0) return error.InvalidGguf;
                break :blk std.math.mul(usize, elements / 32, 24);
            },
            .q4_k => blk: {
                if (row_width % 256 != 0) return error.InvalidGguf;
                break :blk std.math.mul(usize, elements / 256, 144);
            },
            .q5_k => blk: {
                if (row_width % 256 != 0) return error.InvalidGguf;
                break :blk std.math.mul(usize, elements / 256, 176);
            },
            .q6_k => blk: {
                if (row_width % 256 != 0) return error.InvalidGguf;
                break :blk std.math.mul(usize, elements / 256, 210);
            },
        };
    }
};

pub const Kind = enum(u32) {
    uint8 = 0,
    int8 = 1,
    uint16 = 2,
    int16 = 3,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    uint64 = 10,
    int64 = 11,
    float64 = 12,
};

pub const Value = union(Kind) {
    uint8: u8,
    int8: i8,
    uint16: u16,
    int16: i16,
    uint32: u32,
    int32: i32,
    float32: f32,
    bool: bool,
    string: []const u8,
    array: Array,
    uint64: u64,
    int64: i64,
    float64: f64,
};

pub const Array = struct {
    kind: Kind,
    count: usize,
    /// Serialized elements, excluding the element type and count.
    bytes: []const u8,

    pub fn iterator(self: Array) Iterator {
        return .{ .reader = .{ .rest = self.bytes }, .kind = self.kind, .remaining = self.count };
    }

    pub const Iterator = struct {
        reader: Reader,
        kind: Kind,
        remaining: usize,

        pub fn next(self: *Iterator) ?Value {
            if (self.remaining == 0) return null;
            self.remaining -= 1;
            return self.reader.value(self.kind, 0) catch unreachable;
        }
    };
};

const ParseError = error{InvalidGguf};

const Reader = struct {
    rest: []const u8,

    fn take(self: *Reader, n: u64) ParseError![]const u8 {
        if (n > self.rest.len) return error.InvalidGguf;
        const bytes = self.rest[0..@intCast(n)];
        self.rest = self.rest[bytes.len..];
        return bytes;
    }

    fn int(self: *Reader, comptime T: type) ParseError!T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn string(self: *Reader) ParseError![]const u8 {
        return self.take(try self.int(u64));
    }

    fn kind(self: *Reader) ParseError!Kind {
        return std.enums.fromInt(Kind, try self.int(u32)) orelse error.InvalidGguf;
    }

    fn value(self: *Reader, tag: Kind, depth: usize) ParseError!Value {
        return switch (tag) {
            .uint8 => .{ .uint8 = try self.int(u8) },
            .int8 => .{ .int8 = try self.int(i8) },
            .uint16 => .{ .uint16 = try self.int(u16) },
            .int16 => .{ .int16 = try self.int(i16) },
            .uint32 => .{ .uint32 = try self.int(u32) },
            .int32 => .{ .int32 = try self.int(i32) },
            .float32 => .{ .float32 = @bitCast(try self.int(u32)) },
            .bool => .{ .bool = switch (try self.int(u8)) {
                0 => false,
                1 => true,
                else => return error.InvalidGguf,
            } },
            .string => .{ .string = try self.string() },
            .uint64 => .{ .uint64 = try self.int(u64) },
            .int64 => .{ .int64 = try self.int(i64) },
            .float64 => .{ .float64 = @bitCast(try self.int(u64)) },
            .array => blk: {
                if (depth == 32) return error.InvalidGguf;
                const element = try self.kind();
                const count = try self.int(u64);
                const start = self.rest;
                const stride: u64 = switch (element) {
                    .uint8, .int8 => 1,
                    .uint16, .int16 => 2,
                    .uint32, .int32, .float32 => 4,
                    .uint64, .int64, .float64 => 8,
                    .bool, .string, .array => 0,
                };
                if (stride != 0) {
                    _ = try self.take(std.math.mul(u64, count, stride) catch return error.InvalidGguf);
                } else {
                    if (count > start.len) return error.InvalidGguf;
                    for (0..@intCast(count)) |_| _ = try self.value(element, depth + 1);
                }
                break :blk .{ .array = .{
                    .kind = element,
                    .count = @intCast(count),
                    .bytes = start[0 .. start.len - self.rest.len],
                } };
            },
        };
    }
};

pub const Tensor = struct {
    offset: usize,
    byte_len: usize,
    dtype: DType,
    ndim: u8,
    /// Dimensions stored in row-major order (`shape[0]` = outer rows, `shape[ndim - 1]` = contiguous inner width).
    shape: [4]usize,

    pub fn dimensions(self: *const Tensor) []const usize {
        return self.shape[0..self.ndim];
    }
};

pub fn alignForward(offset: usize, alignment: usize) !usize {
    return (try std.math.add(usize, offset, alignment - 1)) & ~(alignment - 1);
}

pub const GgufFile = struct {
    mapping: []align(std.heap.page_size_min) const u8,
    owns_mapping: bool = true,
    metadata: std.StringArrayHashMapUnmanaged(Value) = .empty,
    tensors: std.StringArrayHashMapUnmanaged(Tensor) = .empty,
    alignment: usize = 32,
    data_start: usize = 0,
    allocator: Allocator,

    pub fn open(allocator: Allocator, path: []const u8) !GgufFile {
        if (std.mem.indexOfScalar(u8, path, 0) != null) return error.InvalidPath;
        const path_z = try allocator.dupeSentinel(u8, path, 0);
        defer allocator.free(path_z);
        const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true });
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        var stat: std.c.Stat = undefined;
        if (std.c.fstat(fd, &stat) != 0) return error.StatFailed;
        if (stat.mode & std.c.S.IFMT != std.c.S.IFREG or stat.size < 24) return error.InvalidGguf;
        const len = std.math.cast(usize, stat.size) orelse return error.InvalidGguf;
        const ptr = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
        if (ptr == std.c.MAP_FAILED) return error.MapFailed;
        const bytes: [*]align(std.heap.page_size_min) const u8 = @ptrCast(@alignCast(ptr));
        var self: GgufFile = .{ .mapping = bytes[0..len], .owns_mapping = true, .allocator = allocator };
        errdefer self.deinit();
        try self.parse();
        return self;
    }

    pub fn fromAlignedSlice(allocator: Allocator, bytes: []align(std.heap.page_size_min) const u8) !GgufFile {
        if (bytes.len < 24) return error.InvalidGguf;
        var self: GgufFile = .{ .mapping = bytes, .owns_mapping = false, .allocator = allocator };
        errdefer self.deinit();
        try self.parse();
        return self;
    }

    pub fn deinit(self: *GgufFile) void {
        self.tensors.deinit(self.allocator);
        self.metadata.deinit(self.allocator);
        if (self.owns_mapping) {
            _ = std.c.munmap(self.mapping.ptr, self.mapping.len);
        }
        self.* = undefined;
    }

    pub fn get(self: *const GgufFile, name: []const u8) ?Tensor {
        return self.tensors.get(name);
    }

    pub fn getValue(self: *const GgufFile, key: []const u8, comptime tag: Kind) ?@FieldType(Value, @tagName(tag)) {
        const val = self.metadata.get(key) orelse return null;
        return if (val == tag) @field(val, @tagName(tag)) else null;
    }

    pub fn getU32(self: *const GgufFile, key: []const u8) ?u32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .uint32 => |v| v,
            .int32 => |v| std.math.cast(u32, v),
            .uint64 => |v| std.math.cast(u32, v),
            .int64 => |v| std.math.cast(u32, v),
            else => null,
        };
    }

    pub fn getF32(self: *const GgufFile, key: []const u8) ?f32 {
        const val = self.metadata.get(key) orelse return null;
        return switch (val) {
            .float32 => |v| v,
            .float64 => |v| @floatCast(v),
            else => null,
        };
    }

    pub fn getBytes(self: *const GgufFile, name: []const u8) ?[]const u8 {
        const tensor = self.get(name) orelse return null;
        return self.mapping[self.data_start + tensor.offset ..][0..tensor.byte_len];
    }

    /// Dequantizes a single row of a 2D `q8_0` or `f32` tensor into `dst` (`f32` slice of length `cols`).
    pub fn dequantRowF32(self: *const GgufFile, name: []const u8, row: usize, dst: []f32) !void {
        const tensor = self.get(name) orelse return error.MissingGgufTensor;
        if (tensor.ndim != 2 or row >= tensor.shape[0] or dst.len != tensor.shape[1]) {
            return error.InvalidGgufShape;
        }
        const raw = self.getBytes(name).?;
        switch (tensor.dtype) {
            .f32 => {
                const row_bytes = raw[row * dst.len * 4 ..][0 .. dst.len * 4];
                for (dst, 0..) |*out, i| {
                    out.* = @bitCast(std.mem.readInt(u32, row_bytes[i * 4 ..][0..4], .little));
                }
            },
            .q8_0 => {
                const blocks_per_row = dst.len / 32;
                const row_bytes = raw[row * blocks_per_row * 34 ..][0 .. blocks_per_row * 34];
                for (0..blocks_per_row) |b| {
                    const blk = row_bytes[b * 34 ..][0..34];
                    const scale_f16: f16 = @bitCast(std.mem.readInt(u16, blk[0..2], .little));
                    const scale: f32 = @floatCast(scale_f16);
                    for (0..32) |j| {
                        const q: i8 = @bitCast(blk[2 + j]);
                        dst[b * 32 + j] = scale * @as(f32, @floatFromInt(q));
                    }
                }
            },
            else => return error.UnsupportedGgufTensorType,
        }
    }

    fn parse(self: *GgufFile) !void {
        var r: Reader = .{ .rest = self.mapping };
        if (!std.mem.eql(u8, try r.take(4), "GGUF") or try r.int(u32) != 3)
            return error.InvalidGguf;
        const tensor_count = try r.int(u64);
        const metadata_count = try r.int(u64);
        if (metadata_count > r.rest.len / 13) return error.InvalidGguf;
        for (0..@intCast(metadata_count)) |_| {
            const key = try r.string();
            if (key.len == 0 or self.metadata.contains(key)) return error.InvalidGguf;
            const tag = try r.kind();
            try self.metadata.put(self.allocator, key, try r.value(tag, 0));
        }
        if (self.metadata.contains("general.alignment")) {
            self.alignment = self.getValue("general.alignment", .uint32) orelse return error.InvalidGguf;
            if (!std.math.isPowerOfTwo(self.alignment)) return error.InvalidGguf;
        }
        if (tensor_count > r.rest.len / 32) return error.InvalidGguf;
        for (0..@intCast(tensor_count)) |_| {
            const name = try r.string();
            const ndim = try r.int(u32);
            if (name.len == 0 or self.tensors.contains(name) or ndim == 0 or ndim > 4)
                return error.InvalidGguf;
            var shape: [4]usize = @splat(0);
            var elements: usize = 1;
            var i = ndim;
            while (i > 0) {
                i -= 1;
                shape[i] = std.math.cast(usize, try r.int(u64)) orelse return error.InvalidGguf;
                if (shape[i] == 0) return error.InvalidGguf;
                elements = try std.math.mul(usize, elements, shape[i]);
            }
            const dtype = std.enums.fromInt(DType, try r.int(u32)) orelse return error.UnsupportedGgufTensorType;
            const offset = std.math.cast(usize, try r.int(u64)) orelse return error.InvalidGguf;
            if (offset % self.alignment != 0) return error.InvalidGguf;
            try self.tensors.put(self.allocator, name, .{
                .offset = offset,
                .byte_len = try dtype.tensorBytes(elements, shape[ndim - 1]),
                .dtype = dtype,
                .ndim = @intCast(ndim),
                .shape = shape,
            });
        }
        const end = self.mapping.len - r.rest.len;
        self.data_start = try alignForward(end, self.alignment);
        if (tensor_count == 0 and self.data_start > self.mapping.len) self.data_start = end;
        if (self.data_start > self.mapping.len) return error.InvalidGguf;
        const data_len = self.mapping.len - self.data_start;
        const ordered = try self.allocator.dupe(Tensor, self.tensors.values());
        defer self.allocator.free(ordered);
        std.mem.sort(Tensor, ordered, {}, struct {
            fn less(_: void, a: Tensor, b: Tensor) bool {
                return a.offset < b.offset;
            }
        }.less);
        var previous_end: usize = 0;
        for (ordered) |tensor| {
            if (tensor.offset < previous_end or tensor.offset > data_len or
                tensor.byte_len > data_len - tensor.offset) return error.InvalidGguf;
            previous_end = tensor.offset + tensor.byte_len;
        }
    }
};
