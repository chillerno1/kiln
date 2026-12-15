pub const Q4MetalCtx = opaque {};
pub const Q4MetalBuf = opaque {};

pub const Q4BwProbeParams = extern struct {
    n_vec4: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const Q4GemmProbeParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    flags: u32 = 0,
};

pub const Q4EmbedParams = extern struct {
    n_tokens: u32,
    hidden_size: u32,
    hc_count: u32,
    mode: u32,
};

pub const Q4RmsNormParams = extern struct {
    rows: u32,
    dim: u32,
    group_size: u32,
    eps: f32,
};

pub const Q4QmmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    mode: u32,
    group_size: u32,
    flags: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4HcDownActParams = extern struct {
    rows: u32,
    lowrank: u32,
    hc_count: u32,
    use_combine: u32,
};

pub const Q4HcCombineParams = extern struct {
    rows: u32,
    hidden_size: u32,
    hc_count: u32,
    _pad0: u32 = 0,
};

pub const Q4HcInjectParams = extern struct {
    rows: u32,
    hidden_size: u32,
    hc_count: u32,
    _pad0: u32 = 0,
};

pub const Q4PleGateParams = extern struct {
    rows: u32,
    hidden_size: u32,
    hc_count: u32,
    inv_sqrt_d: f32,
};

pub const Q4PleConvParams = extern struct {
    n_tokens: u32,
    channels: u32,
    kernel_size: u32,
    dilation: u32,
    state_len: u32,
    single_slot_id: u32,
    is_batched_slots: u32,
    _pad0: u32 = 0,
};

pub const Q4GdnConvParams = extern struct {
    n_tokens: u32,
    channels: u32,
    kernel_size: u32,
    state_len: u32,
    single_slot_id: u32,
    is_batched_slots: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4GdnStepParams = extern struct {
    n_tokens: u32,
    n_k: u32,
    n_v: u32,
    dk: u32,
    dv: u32,
    single_slot_id: u32,
    is_batched_slots: u32,
    q_inv_scale: f32,
};

pub const Q4GdnNormGateParams = extern struct {
    rows: u32,
    n_v: u32,
    dv: u32,
    eps: f32,
};

pub const Q4QsaPrepParams = extern struct {
    n_tokens: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    kv_block_tokens: u32,
    max_blocks_per_seq: u32,
    rope_theta: f32,
    eps: f32,
    kv_mode: u32 = 0,
    mrope: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4QsaIdxParams = extern struct {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    rotary_dim: u32,
    compress_ratio: u32,
    block_topk: u32,
    max_blocks_per_seq: u32,
    rope_theta: f32,
    eps: f32,
    flags: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const Q4QsaAttnParams = extern struct {
    n_tokens: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_block_tokens: u32,
    max_blocks_per_seq: u32,
    compress_ratio: u32,
    max_sel_blocks: u32,
    token_budget: u32,
    scale: f32,
    kv_mode: u32 = 0,
    flags: u32 = 0,
};

pub const Q4QsaRangeParams = extern struct {
    n_tokens: u32,
    row_offset: u32,
    sub_rows: u32,
    num_ranges: u32,
    total_logical_blks: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    kv_block_tokens: u32,
    max_blocks_per_seq: u32,
    max_sel_blocks: u32,
    kv_mode: u32 = 0,
    scale: f32,
    flags: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4MoeRouteParams = extern struct {
    rows: u32,
    hidden_size: u32,
    n_experts: u32,
    top_k: u32,
};

pub const Q4MoeParams = extern struct {
    rows: u32,
    hidden_size: u32,
    inter_size: u32,
    n_experts: u32,
    top_k: u32,
    mode: u32,
    group_size: u32,
    flags: u32 = 0,
};

pub const Q4MoeTileDesc = extern struct {
    expert_id: u32,
    start: u32,
    count: u32,
    _pad0: u32 = 0,
};

pub const Q4MoeSortParams = extern struct {
    rows: u32,
    top_k: u32,
    n_experts: u32,
    max_tiles: u32,
};

pub const Q4SharedGateAddParams = extern struct {
    rows: u32,
    hidden_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4ArgmaxParams = extern struct {
    rows: u32,
    vocab_size: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4XsumParams = extern struct {
    rows: u32,
    K: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4DecodeExpertEntry = extern struct {
    expert: u16,
    count: u16,
    slots: [16]u8,
};

pub const Q4DecodeExpertMap = extern struct {
    count: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
    entries: [128]Q4DecodeExpertEntry,
};

pub const Q4TapCopyParams = extern struct {
    rows: u32,
    hidden_size: u32,
    num_taps: u32,
    tap_idx: u32,
};

pub const Q4GdnReplayParams = extern struct {
    n_layers: u32,
    n_k: u32,
    n_v: u32,
    dk: u32,
    dv: u32,
    slot_id: u32,
    max_slots: u32,
    commit_len: u32,
    max_verify: u32,
    conv_dim: u32,
    q_inv_scale: f32,
    _pad0: u32 = 0,
};

pub const Q4PleRollbackParams = extern struct {
    channels: u32,
    state_len: u32,
    slot_id: u32,
    commit_len: u32,
};

pub const Q4DflashConvParams = extern struct {
    rows: u32,
    hidden_size: u32,
    block_size: u32,
    num_groups: u32,
    group_size: u32,
    eps: f32,
    has_residual: u32,
    _pad0: u32 = 0,
};

pub const Q4DflashAttnParams = extern struct {
    n_tokens: u32,
    block_size: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    window_size: u32,
    ctx_len: u32,
    slot_id: u32,
    num_splits: u32,
    rope_theta: f32,
    eps: f32,
    scale: f32,
};

pub const Q4Topk16Params = extern struct {
    rows: u32,
    vocab_size: u32,
    top_k: u32,
    num_chunks: u32,
};

pub const Q4DflashWalkParams = extern struct {
    n_slots: u32,
    top_k: u32,
    rank: u32,
    anchor_token: u32,
};

/// 3-D interleaved M-RoPE span (mirrors `Q4MropeSpan` in `kernel_abi.h`).
pub const Q4MropeSpan = extern struct {
    kv_start: u32 = 0,
    grid: u32 = 0,
    rope_start: u32 = 0,
    delta_after: i32 = 0,
};
pub const Q4_MROPE_MAX_SPANS: u32 = 64;
pub const Q4_MROPE_ROW: u32 = Q4_MROPE_MAX_SPANS + 1;
pub const Q4_IDX_FLAG_MROPE: u32 = 2;

pub const Q4VisPatchParams = extern struct {
    n_patches: u32,
    hidden: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4VisLnParams = extern struct {
    rows: u32,
    dim: u32,
    add_residual: u32,
    eps: f32,
};

pub const Q4VisRopeParams = extern struct {
    n_patches: u32,
    n_heads: u32,
    head_dim: u32,
    pad_dim: u32,
    grid_w: u32,
    theta: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4VisAttnParams = extern struct {
    n_tokens: u32,
    n_heads: u32,
    head_dim: u32,
    pad_dim: u32,
    scale: f32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

pub const Q4VisGeluParams = extern struct {
    n_elems: u32,
    mode: u32,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

pub const Q4VisInjectParams = extern struct {
    n_tokens: u32,
    hidden_size: u32,
    hc_count: u32,
    _pad0: u32 = 0,
};

/// Shared `kiln_gemm_*_nax` params (mirrors `KilnGemmParams` in `core/metal/kiln_abi.h`).
pub const KilnGemmParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    flags: u32,
};
pub const KILN_GEMM_BIAS: u32 = 1;

pub const Q4PipelineInfo = extern struct {
    max_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_threadgroup_memory_len: u32,
    _pad0: u32 = 0,

    pub fn checkGate(self: Q4PipelineInfo, required_threads: u32, max_sram_bytes: u32) !void {
        if (self.thread_execution_width != 32) return error.UnexpectedSimdWidth;
        if (self.max_threads_per_threadgroup < required_threads) return error.PipelineRegisterPressureTooHigh;
        if (self.static_threadgroup_memory_len > max_sram_bytes) return error.PipelineThreadgroupMemoryExceeded;
    }
};

extern "c" fn kiln_metal_init(metallib_path: [*:0]const u8) ?*Q4MetalCtx;
extern "c" fn kiln_metal_free(ctx: *Q4MetalCtx) void;
extern "c" fn kiln_metal_device_name(ctx: *Q4MetalCtx) [*:0]const u8;
extern "c" fn kiln_metal_working_set_size(ctx: *Q4MetalCtx) u64;
extern "c" fn kiln_metal_get_kernel(ctx: *Q4MetalCtx, fn_name: [*:0]const u8) c_int;
extern "c" fn kiln_metal_pipeline_info(ctx: *Q4MetalCtx, kernel_id: c_int, out_info: *Q4PipelineInfo) bool;
extern "c" fn kiln_metal_alloc_shared(ctx: *Q4MetalCtx, byte_len: usize) ?*Q4MetalBuf;
extern "c" fn kiln_metal_wrap_nocopy(ctx: *Q4MetalCtx, page_aligned_ptr: *anyopaque, page_aligned_len: usize) ?*Q4MetalBuf;
extern "c" fn kiln_metal_buf_ptr(buf: *Q4MetalBuf) ?*anyopaque;
extern "c" fn kiln_metal_buf_len(buf: *Q4MetalBuf) usize;
extern "c" fn kiln_metal_buf_free(buf: *Q4MetalBuf) void;
extern "c" fn kiln_metal_begin(ctx: *Q4MetalCtx, concurrent: bool) bool;
extern "c" fn kiln_metal_barrier(ctx: *Q4MetalCtx) void;
extern "c" fn kiln_metal_set_buf(ctx: *Q4MetalCtx, buf: ?*Q4MetalBuf, offset: usize, index: u32) void;
extern "c" fn kiln_metal_set_bytes(ctx: *Q4MetalCtx, data: *const anyopaque, len: usize, index: u32) void;
extern "c" fn kiln_metal_dispatch_threadgroups(
    ctx: *Q4MetalCtx,
    kernel_id: c_int,
    grid_tgs_x: u32,
    grid_tgs_y: u32,
    grid_tgs_z: u32,
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
) void;
extern "c" fn kiln_metal_commit_wait(ctx: *Q4MetalCtx) f64;
extern "c" fn kiln_metal_commit_async(ctx: *Q4MetalCtx) bool;
extern "c" fn kiln_metal_wait_async(ctx: *Q4MetalCtx) f64;

pub inline fn q4_metal_init(metallib_path: [*:0]const u8) ?*Q4MetalCtx {
    return kiln_metal_init(metallib_path);
}
pub inline fn q4_metal_free(ctx: *Q4MetalCtx) void {
    kiln_metal_free(ctx);
}
pub inline fn q4_metal_device_name(ctx: *Q4MetalCtx) [*:0]const u8 {
    return kiln_metal_device_name(ctx);
}
pub inline fn q4_metal_recommended_working_set(ctx: *Q4MetalCtx) u64 {
    return kiln_metal_working_set_size(ctx);
}
pub inline fn q4_metal_get_kernel(ctx: *Q4MetalCtx, fn_name: [*:0]const u8) c_int {
    return kiln_metal_get_kernel(ctx, fn_name);
}
pub inline fn q4_metal_pipeline_info(ctx: *Q4MetalCtx, kernel_id: c_int, out_info: *Q4PipelineInfo) bool {
    return kiln_metal_pipeline_info(ctx, kernel_id, out_info);
}
pub fn checkPipelineGate(ctx: *Q4MetalCtx, kernel_id: c_int, required_threads: u32, max_sram_bytes: u32) !Q4PipelineInfo {
    var info: Q4PipelineInfo = undefined;
    if (!kiln_metal_pipeline_info(ctx, kernel_id, &info)) return error.MetalPipelineInfoFailed;
    try info.checkGate(required_threads, max_sram_bytes);
    return info;
}
pub inline fn q4_metal_alloc_shared(ctx: *Q4MetalCtx, byte_len: usize) ?*Q4MetalBuf {
    return kiln_metal_alloc_shared(ctx, @max(byte_len, 64));
}
pub inline fn q4_metal_wrap_nocopy(ctx: *Q4MetalCtx, page_aligned_ptr: *anyopaque, page_aligned_len: usize) ?*Q4MetalBuf {
    return kiln_metal_wrap_nocopy(ctx, page_aligned_ptr, page_aligned_len);
}
pub inline fn q4_metal_buf_ptr(buf: *Q4MetalBuf) ?*anyopaque {
    return kiln_metal_buf_ptr(buf);
}
pub inline fn q4_metal_buf_len(buf: *Q4MetalBuf) usize {
    return kiln_metal_buf_len(buf);
}
pub inline fn q4_metal_buf_free(buf: *Q4MetalBuf) void {
    kiln_metal_buf_free(buf);
}
pub inline fn q4_metal_begin(ctx: *Q4MetalCtx, concurrent: c_int) void {
    _ = kiln_metal_begin(ctx, concurrent != 0);
}
pub inline fn q4_metal_barrier(ctx: *Q4MetalCtx) void {
    kiln_metal_barrier(ctx);
}
pub inline fn q4_metal_set_buf(ctx: *Q4MetalCtx, buf: ?*Q4MetalBuf, offset: usize, index: u32) void {
    kiln_metal_set_buf(ctx, buf, offset, index);
}
pub inline fn q4_metal_set_bytes(ctx: *Q4MetalCtx, data: *const anyopaque, len: usize, index: u32) void {
    kiln_metal_set_bytes(ctx, data, len, index);
}
pub inline fn q4_metal_dispatch_threadgroups(
    ctx: *Q4MetalCtx,
    kernel_id: c_int,
    grid_tgs_x: u32,
    grid_tgs_y: u32,
    grid_tgs_z: u32,
    tg_x: u32,
    tg_y: u32,
    tg_z: u32,
) void {
    kiln_metal_dispatch_threadgroups(ctx, kernel_id, grid_tgs_x, grid_tgs_y, grid_tgs_z, tg_x, tg_y, tg_z);
}
pub inline fn q4_metal_commit_wait(ctx: *Q4MetalCtx) f64 {
    return kiln_metal_commit_wait(ctx);
}
pub inline fn q4_metal_commit_async(ctx: *Q4MetalCtx) void {
    _ = kiln_metal_commit_async(ctx);
}
pub inline fn q4_metal_wait_async(ctx: *Q4MetalCtx) f64 {
    return kiln_metal_wait_async(ctx);
}
