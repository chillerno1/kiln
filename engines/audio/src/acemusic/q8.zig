//! Parallel SIMD BF16 -> Aligned Q8_0 (`int8` quants + `f16` block-32 scales) Weight Packer
//! and Multi-Row Metal 4.0 Dispatch Helpers for ACE-Music-V1-Flash Looped LM & DSpark Drafter.
const std = @import("std");
const metal = @import("../metal.zig");
const st = @import("../safetensors.zig");
const common = @import("common.zig");

const Span = common.ArenaBuilder.Span;

pub const Q8Matrix = struct {
    quants: Span, // [rows, cols] i8
    scales: Span, // [rows, cols / 32] f16
    rows: u32,
    cols: u32,

    pub const Slices = struct {
        quants: metal.BufferSlice,
        scales: metal.BufferSlice,
    };

    pub fn reserve(builder: *common.ArenaBuilder, rows: u32, cols: u32) Q8Matrix {
        std.debug.assert(cols % 32 == 0);
        const r: usize = rows;
        const c: usize = cols;
        return .{
            .quants = builder.reserveTyped(i8, r * c),
            .scales = builder.reserveTyped(f16, r * (c / 32)),
            .rows = rows,
            .cols = cols,
        };
    }

    pub fn slices(self: Q8Matrix, buf: *metal.MetalBuf) Slices {
        return .{
            .quants = self.quants.slice(buf),
            .scales = self.scales.slice(buf),
        };
    }

    pub fn rowSlices(self: Q8Matrix, buf: *metal.MetalBuf, first_row: u32, row_count: u32) Slices {
        std.debug.assert(first_row + row_count <= self.rows);
        const c: usize = self.cols;
        const blocks_per_row: usize = c / 32;
        return .{
            .quants = .{
                .buf = buf,
                .offset = self.quants.offset + @as(usize, first_row) * c,
                .byte_len = @as(usize, row_count) * c,
            },
            .scales = .{
                .buf = buf,
                .offset = self.scales.offset + @as(usize, first_row) * blocks_per_row * @sizeOf(f16),
                .byte_len = @as(usize, row_count) * blocks_per_row * @sizeOf(f16),
            },
        };
    }
};

const PackJob = struct {
    src_bf16: []align(1) const u16,
    dst_q: []i8,
    dst_s: []align(1) f16,
    rows: usize,
    cols: usize,

    const rows_per_chunk: usize = 64;

    fn run(self: PackJob, chunk_idx: usize) void {
        const r_start = chunk_idx * rows_per_chunk;
        const r_end = @min(self.rows, r_start + rows_per_chunk);
        const blocks_per_row = self.cols / 32;

        for (r_start..r_end) |r| {
            const row_in = self.src_bf16[r * self.cols ..][0..self.cols];
            const row_q = self.dst_q[r * self.cols ..][0..self.cols];
            const row_s = self.dst_s[r * blocks_per_row ..][0..blocks_per_row];

            for (0..blocks_per_row) |b| {
                const blk_in = row_in[b * 32 ..][0..32];
                const lo_u16: @Vector(16, u16) = blk_in[0..16].*;
                const hi_u16: @Vector(16, u16) = blk_in[16..32].*;
                const v0: @Vector(16, f32) = @bitCast(@as(@Vector(16, u32), lo_u16) << @splat(16));
                const v1: @Vector(16, f32) = @bitCast(@as(@Vector(16, u32), hi_u16) << @splat(16));

                const amax = @max(@reduce(.Max, @abs(v0)), @reduce(.Max, @abs(v1)));
                const sc_f16: f16 = @floatCast(amax / 127.0);
                row_s[b] = sc_f16;
                const sc_actual: f32 = @floatCast(sc_f16);
                const inv: @Vector(16, f32) = @splat(if (sc_actual > 0.0) (1.0 / sc_actual) else 0.0);
                const lo: @Vector(16, f32) = @splat(-127.0);
                const hi: @Vector(16, f32) = @splat(127.0);

                const q0_f = @min(hi, @max(lo, @round(v0 * inv)));
                const q1_f = @min(hi, @max(lo, @round(v1 * inv)));
                const q0: @Vector(16, i8) = @intFromFloat(q0_f);
                const q1: @Vector(16, i8) = @intFromFloat(q1_f);
                row_q[b * 32 ..][0..16].* = q0;
                row_q[b * 32 + 16 ..][0..16].* = q1;
            }
        }
    }
};

pub fn packBf16BytesRange(
    dst_buf: *metal.MetalBuf,
    mat: Q8Matrix,
    row_offset: u32,
    row_count: u32,
    bf16_bytes: []const u8,
) void {
    const r_off: usize = row_offset;
    const r_cnt: usize = row_count;
    const cols: usize = mat.cols;
    std.debug.assert(r_off + r_cnt <= mat.rows);
    std.debug.assert(bf16_bytes.len == r_cnt * cols * @sizeOf(u16));
    if (r_cnt == 0) return;

    const blocks_per_row = cols / 32;
    const q_all = std.mem.bytesAsSlice(i8, dst_buf.bytes()[mat.quants.offset..][0..mat.quants.byte_len]);
    const s_all = std.mem.bytesAsSlice(f16, dst_buf.bytes()[mat.scales.offset..][0..mat.scales.byte_len]);

    const job: PackJob = .{
        .src_bf16 = std.mem.bytesAsSlice(u16, bf16_bytes),
        .dst_q = q_all[r_off * cols ..][0 .. r_cnt * cols],
        .dst_s = s_all[r_off * blocks_per_row ..][0 .. r_cnt * blocks_per_row],
        .rows = r_cnt,
        .cols = cols,
    };
    const chunks = (r_cnt + PackJob.rows_per_chunk - 1) / PackJob.rows_per_chunk;
    if (chunks <= 1) {
        job.run(0);
    } else {
        common.parallelFor(chunks, job, PackJob.run);
    }
}

pub fn packTensor(dst_buf: *metal.MetalBuf, mat: Q8Matrix, tensor: st.Tensor) void {
    packBf16BytesRange(dst_buf, mat, 0, mat.rows, tensor.bytes);
}

pub fn packSpan(dst_buf: *metal.MetalBuf, mat: Q8Matrix, src_buf: *metal.MetalBuf, src_span: Span) void {
    packBf16BytesRange(dst_buf, mat, 0, mat.rows, src_buf.bytes()[src_span.offset..][0..src_span.byte_len]);
}

pub fn packConcatSpans(
    comptime N: usize,
    dst_buf: *metal.MetalBuf,
    mat: Q8Matrix,
    src_buf: *metal.MetalBuf,
    spans: [N]Span,
    row_counts: [N]u32,
) void {
    var cur_row: u32 = 0;
    inline for (0..N) |i| {
        const bytes = src_buf.bytes()[spans[i].offset..][0..spans[i].byte_len];
        packBf16BytesRange(dst_buf, mat, cur_row, row_counts[i], bytes);
        cur_row += row_counts[i];
    }
    std.debug.assert(cur_row == mat.rows);
}

pub fn packConcatTensors(
    comptime N: usize,
    dst_buf: *metal.MetalBuf,
    mat: Q8Matrix,
    tensors: [N]st.Tensor,
    row_counts: [N]u32,
) void {
    var cur_row: u32 = 0;
    inline for (0..N) |i| {
        packBf16BytesRange(dst_buf, mat, cur_row, row_counts[i], tensors[i].bytes);
        cur_row += row_counts[i];
    }
    std.debug.assert(cur_row == mat.rows);
}
