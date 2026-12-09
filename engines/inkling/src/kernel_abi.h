#ifndef INKMAX_KERNEL_ABI_H
#define INKMAX_KERNEL_ABI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
typedef uint32_t u32_t;
typedef int32_t  i32_t;
typedef float    f32_t;
#else
#include <stdint.h>
typedef uint32_t u32_t;
typedef int32_t  i32_t;
typedef float    f32_t;
#endif

// Shared parameter structs passed via setBytes (<= 256 bytes, 16-byte safe fields)
// between Zig engine and shaders/inkmax.metal.

typedef struct {
    u32_t L;           // number of tokens in batch (1..4096)
    u32_t hidden;      // 2304
    f32_t eps;         // 1e-6
    u32_t _pad;
} InkEmbedParams;

typedef struct {
    u32_t rows;        // M (number of token rows)
    u32_t out_dim;     // N
    u32_t in_dim;      // K
    u32_t mode;        // 0=bf16, 1=f32, 2=affine_q8_gs64, 3=affine_q4_gs64, 4=nvfp4_gs16
} InkGemmParams;

typedef struct {
    u32_t rows;        // L
    u32_t hidden;      // 2304
    u32_t n_blocks;    // number of completed blocks in `blocks_buf` (0..6)
    u32_t n_queries;   // 1, 3, or 4
    f32_t scale;       // 1 / sqrt(2304)
    u32_t block_stride;// elements between consecutive completed blocks in blocks_buf (max_L * 2304)
    u32_t _pad0;
    u32_t _pad1;
} InkAttnResParams;

typedef struct {
    u32_t rows;        // L
    u32_t hidden;      // 2304
    u32_t rank;        // 64
    u32_t count;       // 3 (for q,k,v) or 1 (for mlp)
    u32_t msg_offset;  // 0 (for q,k,v) or 3 (for mlp) into messages [L, 4, 2304]
    u32_t ctrl_offset; // 0 (for q,k,v) or 3 (for mlp) into loop_down/loop_gain_forget
    f32_t eps;         // 1e-6
    u32_t _pad0;
} InkLoopGateParams;

typedef struct {
    u32_t rows;        // L
    u32_t dim;         // 2304 or 128
    f32_t eps;         // 1e-6
    u32_t input_is_f32;// 1 if input is float32, 0 if bfloat16
    u32_t in_stride;   // 0 -> dim; >0 -> custom input row stride (e.g. 3*2304)
    u32_t in_offset;   // input column offset (e.g. 0, 2304, 4608)
    u32_t _pad0;
    u32_t _pad1;
} InkRmsNormParams;

typedef struct {
    u32_t rows;        // L
    u32_t channels;    // 1024 or 2304
    f32_t scale;       // 1/sqrt(5) for short_conv, 1/3 for dynamic_conv
    u32_t has_residual;// 1 if adding residual, 0 otherwise
    u32_t out_is_f32;  // 1 if output buffer is float32, 0 if bfloat16
    u32_t save_window; // 1 if saving full [L+3, C] window for verify rollback
    u32_t n_heads;     // 8 (used by dynamic_conv)
    u32_t in_stride;   // row stride of input x (allows slicing directly out of in_proj / k_proj!)
    u32_t in_offset;   // column offset in input x
    u32_t dyn_offset;  // column offset for dynamic conv taps (1024 in k_proj/v_proj)
    u32_t _pad0;
    u32_t _pad1;
} InkConvParams;

typedef struct {
    u32_t rows;        // L
    u32_t pos_offset;  // KV position before these L tokens
    u32_t is_sliding;  // 1 for sliding, 0 for full
    f32_t qk_clip;     // 22.627417
    f32_t r_clip;      // 8.0
    f32_t log_floor;   // 8192.0
    f32_t log_alpha;   // 0.1
    u32_t q_in_stride; // stride of raw q source (e.g. 8600 for sliding in_proj, 6552 for full q_proj, or 3072 if sliced)
    u32_t r_in_offset; // offset of raw r in q_source (5120 for sliding unlooped, 3072 for full/sliced)
    u32_t kv_cap;      // capacity (tokens) of KV cache buffer for this visit (1024 for sliding, max_seq for full)
    u32_t kv_write_pos;// write start index in KV buffer (ring pos or linear offset)
    u32_t kv_mode;     // 0=bf16, 1=q8, 2=q4
} InkQkvPrepParams;

typedef struct {
    u32_t rows;        // L (queries)
    u32_t total_seq;   // total keys after appending these L tokens (pos_offset + L)
    u32_t kv_cap;      // ring/linear capacity in tokens
    u32_t is_sliding;  // 1 if sliding window=1024 (ring buffer), 0 if full linear KV
    f32_t scale;       // 1 / sqrt(128)
    u32_t gate_stride; // stride of gate_sink source buffer
    u32_t gate_offset; // column offset of gate [3072]
    u32_t sink_offset; // column offset of sink [24]
    u32_t kv_mode;     // 0=bf16, 1=q8, 2=q4
    u32_t _pad0;
    u32_t _pad1;
    u32_t _pad2;
} InkAttnParams;

typedef struct {
    u32_t rows;        // L
    u32_t hidden;      // 2304
    u32_t inter;       // 1152
    u32_t n_experts;   // 128
    u32_t top_k;       // 8
    u32_t mode;        // 4=nvfp4_gs16 (layers 0..19), 3=affine_q4_gs64 (layers 20..23)
    f32_t route_scale; // 8.0
    f32_t gate_cap;    // 4.0
    f32_t up_cap;      // 25.0
    u32_t _pad0;
    u32_t _pad1;
    u32_t _pad2;
} InkMoeParams;

typedef struct {
    u32_t rows;           // L
    u32_t vocab_size;     // 201024
    u32_t unpadded_vocab; // 200058
    f32_t softcap;        // 30.0
} InkLogitParams;

#endif // INKMAX_KERNEL_ABI_H
