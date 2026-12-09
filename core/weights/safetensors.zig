//! Zero-copy Safetensors header parser and bounds-checked tensor view lookup.
const std = @import("std");

pub const max_ndim: usize = 6;
pub const max_header_bytes: u64 = 128 * 1024 * 1024;

pub const DType = enum(u8) {
    F32,
    BF16,
    F16,
    U32,
    I32,
    U16,
    I16,
    U8,
    I8,
    F64,
    I64,
    U64,
    BOOL,
    F8_E4M3,
    F8_E5M2,

    pub fn fromString(s: []const u8) !DType {
        return std.meta.stringToEnum(DType, s) orelse error.UnsupportedDType;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .BOOL, .U8, .I8, .F8_E4M3, .F8_E5M2 => 1,
            .BF16, .F16, .U16, .I16 => 2,
            .F32, .U32, .I32 => 4,
            .F64, .I64, .U64 => 8,
        };
    }
};

pub const TensorView = struct {
    dtype: DType,
    ndim: u8,
    shape: [max_ndim]usize = @splat(0),
    data: []const u8,

    pub fn shapeSlice(self: *const TensorView) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn numel(self: *const TensorView) usize {
        var prod: usize = 1;
        for (self.shape[0..self.ndim]) |dim| prod *= dim;
        return prod;
    }
};

pub const SafetensorsView = struct {
    tensors: std.StringHashMapUnmanaged(TensorView) = .empty,

    pub fn parse(allocator: std.mem.Allocator, bytes: []const u8) !SafetensorsView {
        if (bytes.len < 8) return error.UnexpectedEof;
        const header_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
        if (header_len_u64 == 0 or header_len_u64 > max_header_bytes) return error.InvalidHeaderLength;
        const header_len: usize = @intCast(header_len_u64);
        if (bytes.len < 8 + header_len) return error.UnexpectedEof;

        const header_json = bytes[8 .. 8 + header_len];
        const payload = bytes[8 + header_len ..];

        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, header_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidHeaderJson;

        var result: SafetensorsView = .{};
        errdefer result.deinit(allocator);

        var it = parsed.value.object.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            if (entry.value_ptr.* != .object) return error.InvalidTensorEntry;
            const obj = entry.value_ptr.*.object;

            const dtype_val = obj.get("dtype") orelse return error.InvalidTensorEntry;
            if (dtype_val != .string) return error.InvalidTensorEntry;
            const dtype = try DType.fromString(dtype_val.string);

            const shape_val = obj.get("shape") orelse return error.InvalidTensorEntry;
            if (shape_val != .array or shape_val.array.items.len > max_ndim) return error.InvalidTensorEntry;
            var shape: [max_ndim]usize = @splat(0);
            var elems: usize = 1;
            for (shape_val.array.items, 0..) |dim_v, i| {
                if (dim_v != .integer or dim_v.integer < 0) return error.InvalidTensorEntry;
                const d: usize = @intCast(dim_v.integer);
                shape[i] = d;
                elems = try std.math.mul(usize, elems, d);
            }

            const offsets_val = obj.get("data_offsets") orelse return error.InvalidTensorEntry;
            if (offsets_val != .array or offsets_val.array.items.len != 2) return error.InvalidDataOffsets;
            const start_v = offsets_val.array.items[0];
            const end_v = offsets_val.array.items[1];
            if (start_v != .integer or end_v != .integer or start_v.integer < 0 or end_v.integer < start_v.integer) {
                return error.InvalidDataOffsets;
            }
            const start: usize = @intCast(start_v.integer);
            const end: usize = @intCast(end_v.integer);
            if (end > payload.len) return error.InvalidDataOffsets;

            const expected_bytes = try std.math.mul(usize, elems, dtype.byteSize());
            if (end - start != expected_bytes) return error.ByteLengthMismatch;

            const owned_name = try allocator.dupe(u8, key);
            errdefer allocator.free(owned_name);
            const gop = try result.tensors.getOrPut(allocator, owned_name);
            if (gop.found_existing) return error.DuplicateTensorName;
            gop.value_ptr.* = .{
                .dtype = dtype,
                .ndim = @intCast(shape_val.array.items.len),
                .shape = shape,
                .data = payload[start..end],
            };
        }
        return result;
    }

    pub fn deinit(self: *SafetensorsView, allocator: std.mem.Allocator) void {
        var it = self.tensors.keyIterator();
        while (it.next()) |key| allocator.free(key.*);
        self.tensors.deinit(allocator);
        self.* = .{};
    }

    pub fn get(self: *const SafetensorsView, name: []const u8) ?TensorView {
        return self.tensors.get(name);
    }
};
