//! Standardized `.kiln` zero-copy weight container (`KILNW001`).
//! Layout:
//!   [0..8]               Magic: "KILNW001"
//!   [8..16]              u64 little-endian JSON manifest byte length (`H`)
//!   [16..16+H]           UTF-8 JSON manifest (source fingerprint, quant metadata, tensor offsets)
//!   [16+H..data_start]   Zero padding to 16,384-byte Apple Silicon page boundary
//!   [data_start..EOF]    64/256-byte-aligned tensor payload, padded to a 16,384-byte multiple
//!                        so `MetalCtx.wrapNoCopy` maps the entire payload in <1 ms with zero copies.
const std = @import("std");
const mmap_mod = @import("mmap.zig");

pub const magic: [8]u8 = "KILNW001".*;
pub const page_align: usize = mmap_mod.apple_page_bytes;
pub const default_tensor_align: usize = 64;

pub inline fn alignUp(value: usize, alignment: usize) usize {
    std.debug.assert(std.math.isPowerOfTwo(alignment));
    return (value + alignment - 1) & ~(alignment - 1);
}

pub const TensorEntry = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    offset: u64,
    byte_len: u64,
};

pub const Manifest = struct {
    engine: []const u8,
    source_fingerprint: u64,
    payload_bytes: u64,
    tensors: []const TensorEntry,
};

pub const ParsedHeader = struct {
    json_bytes: []const u8,
    payload_offset: usize,
    payload_bytes: usize,
};

/// Validates a mapped `.kiln` container buffer and returns the JSON header slice
/// and the 16 KiB page-aligned payload window ready for `MetalCtx.wrapNoCopy`.
pub fn parseContainerBytes(file_bytes: []const u8) !ParsedHeader {
    if (file_bytes.len < 16) return error.TruncatedKilnHeader;
    if (!std.mem.eql(u8, file_bytes[0..8], &magic)) return error.InvalidKilnMagic;

    const header_len_u64 = std.mem.readInt(u64, file_bytes[8..16], .little);
    if (header_len_u64 == 0 or header_len_u64 > (128 << 20)) return error.InvalidKilnHeaderLength;
    const header_len: usize = @intCast(header_len_u64);
    if (file_bytes.len < 16 + header_len) return error.TruncatedKilnHeader;

    const payload_offset = alignUp(16 + header_len, page_align);
    if (payload_offset > file_bytes.len) return error.TruncatedKilnPayload;
    const payload_bytes = file_bytes.len - payload_offset;
    if ((payload_bytes % page_align) != 0) return error.UnalignedKilnPayload;

    return .{
        .json_bytes = file_bytes[16 .. 16 + header_len],
        .payload_offset = payload_offset,
        .payload_bytes = payload_bytes,
    };
}

/// Serializes an in-memory `.kiln` container (header + page-aligned payload) for tests & packers.
pub fn buildContainerAlloc(
    allocator: std.mem.Allocator,
    manifest_json: []const u8,
    raw_payload: []const u8,
) ![]align(page_align) u8 {
    if (manifest_json.len == 0) return error.InvalidKilnHeaderLength;
    const payload_offset = alignUp(16 + manifest_json.len, page_align);
    const padded_payload_len = alignUp(@max(raw_payload.len, 1), page_align);
    const total_len = payload_offset + padded_payload_len;

    const out = try allocator.alignedAlloc(u8, .fromByteUnits(page_align), total_len);
    @memset(out, 0);
    @memcpy(out[0..8], &magic);
    std.mem.writeInt(u64, out[8..16], manifest_json.len, .little);
    @memcpy(out[16 .. 16 + manifest_json.len], manifest_json);
    @memcpy(out[payload_offset .. payload_offset + raw_payload.len], raw_payload);
    return out;
}
