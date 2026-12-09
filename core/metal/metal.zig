//! Unified Metal 4.0 runtime wrapper for kiln engines.
//! Enforces single-command-buffer recording discipline, bounds-checked BufferSlice
//! offsets, errdefer-safe discard(), and static pipeline resource gating.
const std = @import("std");

const ContextHandle = opaque {};
const BufferHandle = opaque {};

pub const KernelId = enum(c_int) { _ };
pub const Grid = [3]u32;

pub const PipelineInfo = extern struct {
    max_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_threadgroup_memory_len: u32,
    _pad0: u32 = 0,

    /// Static build/pipeline resource gate: verifies the compiled PSO supports
    /// the intended threadgroup size and 32-lane Apple GPU SIMD width.
    pub fn checkGate(self: PipelineInfo, required_threads: u32, max_sram_bytes: u32) !void {
        if (self.thread_execution_width != 32) return error.UnexpectedSimdWidth;
        if (self.max_threads_per_threadgroup < required_threads) return error.PipelineRegisterPressureTooHigh;
        if (self.static_threadgroup_memory_len > max_sram_bytes) return error.PipelineThreadgroupMemoryExceeded;
    }
};

pub const MetalBuf = struct {
    handle: *BufferHandle,

    pub fn deinit(self: MetalBuf) void {
        kiln_metal_buf_free(self.handle);
    }

    pub fn bytes(self: MetalBuf) []align(64) u8 {
        const raw: [*]align(64) u8 = @ptrCast(@alignCast(kiln_metal_buf_ptr(self.handle)));
        return raw[0..self.len()];
    }

    pub fn len(self: MetalBuf) usize {
        return kiln_metal_buf_len(self.handle);
    }

    pub fn asSlice(self: MetalBuf, comptime T: type) []T {
        return std.mem.bytesAsSlice(T, self.bytes());
    }
};

/// Borrowed byte window into an owning MetalBuf (which must remain at a stable
/// address and stay alive until GPU completion).
pub const BufferSlice = struct {
    buf: *const MetalBuf,
    offset: usize = 0,
    byte_len: usize,

    pub fn whole(buf: *const MetalBuf) BufferSlice {
        return .{ .buf = buf, .offset = 0, .byte_len = buf.len() };
    }

    pub fn subslice(self: BufferSlice, offset: usize, byte_len: usize) error{BufferSliceOutOfBounds}!BufferSlice {
        if (!self.inBounds() or offset > self.byte_len or byte_len > self.byte_len - offset) {
            return error.BufferSliceOutOfBounds;
        }
        return .{ .buf = self.buf, .offset = self.offset + offset, .byte_len = byte_len };
    }

    pub fn inBounds(self: BufferSlice) bool {
        const size = self.buf.len();
        return self.offset <= size and self.byte_len <= size - self.offset;
    }

    pub fn ptr(self: BufferSlice) [*]u8 {
        return self.buf.bytes()[self.offset..][0..self.byte_len].ptr;
    }

    pub fn setOn(self: BufferSlice, ctx: MetalCtx, slot: u32) void {
        ctx.setBuf(self.buf, self.offset, slot);
    }
};

pub const MetalCtx = struct {
    handle: *ContextHandle,

    pub fn init(metallib_path: [:0]const u8) !MetalCtx {
        return .{ .handle = kiln_metal_init(metallib_path) orelse return error.MetalInitFailed };
    }

    pub fn deinit(self: MetalCtx) void {
        kiln_metal_free(self.handle);
    }

    pub fn deviceName(self: MetalCtx) []const u8 {
        return std.mem.span(kiln_metal_device_name(self.handle));
    }

    pub fn workingSetSize(self: MetalCtx) u64 {
        return kiln_metal_working_set_size(self.handle);
    }

    pub fn maxBufferLen(self: MetalCtx) u64 {
        return kiln_metal_max_buffer_len(self.handle);
    }

    pub fn getKernel(self: MetalCtx, name: [:0]const u8) !KernelId {
        const id = kiln_metal_get_kernel(self.handle, name);
        if (id < 0) return error.MetalPipelineFailed;
        return @fromBackingInt(@intCast(id));
    }

    pub fn pipelineInfo(self: MetalCtx, kernel: KernelId) !PipelineInfo {
        var info: PipelineInfo = undefined;
        if (!kiln_metal_pipeline_info(self.handle, @backingInt(kernel), &info)) {
            return error.MetalPipelineInfoFailed;
        }
        return info;
    }

    pub fn allocShared(self: MetalCtx, len: usize) !MetalBuf {
        return .{ .handle = kiln_metal_alloc_shared(self.handle, len) orelse return error.MetalAllocationFailed };
    }

    /// Wraps a 16 KiB page-aligned mmap region zero-copy into Metal unified memory.
    pub fn wrapNoCopy(self: MetalCtx, memory: []u8) !MetalBuf {
        return .{ .handle = kiln_metal_wrap_nocopy(self.handle, memory.ptr, memory.len) orelse return error.MetalWrapFailed };
    }

    pub fn begin(self: MetalCtx, concurrent: bool) !void {
        if (!kiln_metal_begin(self.handle, concurrent)) return error.MetalBeginFailed;
    }

    pub fn discard(self: MetalCtx) void {
        kiln_metal_discard(self.handle);
    }

    pub fn barrier(self: MetalCtx) void {
        kiln_metal_barrier(self.handle);
    }

    pub fn setBuf(self: MetalCtx, buf: ?*const MetalBuf, offset: usize, slot: u32) void {
        kiln_metal_set_buf(self.handle, if (buf) |b| b.handle else null, offset, slot);
    }

    pub fn setBytes(self: MetalCtx, data: []const u8, slot: u32) void {
        std.debug.assert(data.len > 0 and data.len <= 4096);
        kiln_metal_set_bytes(self.handle, data.ptr, data.len, slot);
    }

    pub fn setParams(self: MetalCtx, comptime T: type, params: *const T, slot: u32) void {
        self.setBytes(std.mem.asBytes(params), slot);
    }

    pub fn dispatchThreadgroups(self: MetalCtx, kernel: KernelId, groups: Grid, threads: Grid) void {
        kiln_metal_dispatch_threadgroups(
            self.handle,
            @backingInt(kernel),
            groups[0],
            groups[1],
            groups[2],
            threads[0],
            threads[1],
            threads[2],
        );
    }

    pub fn commitWait(self: MetalCtx) !f64 {
        const ms = kiln_metal_commit_wait(self.handle);
        return if (ms < 0) error.MetalCommandFailed else ms;
    }

    pub fn commitAsync(self: MetalCtx) !void {
        if (!kiln_metal_commit_async(self.handle)) return error.MetalSubmitFailed;
    }

    pub fn waitAsync(self: MetalCtx) !f64 {
        const ms = kiln_metal_wait_async(self.handle);
        return if (ms < 0) error.MetalCommandFailed else ms;
    }
};

extern "c" fn kiln_metal_init([*:0]const u8) ?*ContextHandle;
extern "c" fn kiln_metal_free(*ContextHandle) void;
extern "c" fn kiln_metal_device_name(*ContextHandle) [*:0]const u8;
extern "c" fn kiln_metal_working_set_size(*ContextHandle) u64;
extern "c" fn kiln_metal_max_buffer_len(*ContextHandle) u64;
extern "c" fn kiln_metal_get_kernel(*ContextHandle, [*:0]const u8) c_int;
extern "c" fn kiln_metal_pipeline_info(*ContextHandle, c_int, *PipelineInfo) bool;
extern "c" fn kiln_metal_alloc_shared(*ContextHandle, usize) ?*BufferHandle;
extern "c" fn kiln_metal_wrap_nocopy(*ContextHandle, *anyopaque, usize) ?*BufferHandle;
extern "c" fn kiln_metal_buf_ptr(*BufferHandle) *anyopaque;
extern "c" fn kiln_metal_buf_len(*BufferHandle) usize;
extern "c" fn kiln_metal_buf_free(*BufferHandle) void;
extern "c" fn kiln_metal_begin(*ContextHandle, bool) bool;
extern "c" fn kiln_metal_discard(*ContextHandle) void;
extern "c" fn kiln_metal_barrier(*ContextHandle) void;
extern "c" fn kiln_metal_set_buf(*ContextHandle, ?*BufferHandle, usize, u32) void;
extern "c" fn kiln_metal_set_bytes(*ContextHandle, *const anyopaque, usize, u32) void;
extern "c" fn kiln_metal_dispatch_threadgroups(*ContextHandle, c_int, u32, u32, u32, u32, u32, u32) void;
extern "c" fn kiln_metal_commit_wait(*ContextHandle) f64;
extern "c" fn kiln_metal_commit_async(*ContextHandle) bool;
extern "c" fn kiln_metal_wait_async(*ContextHandle) f64;
