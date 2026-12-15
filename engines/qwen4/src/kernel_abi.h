#ifndef QWEN4MAX_KERNEL_ABI_H
#define QWEN4MAX_KERNEL_ABI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

typedef struct Q4BwProbeParams {
    uint32_t n_vec4;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} Q4BwProbeParams;

typedef struct Q4GemmProbeParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit 0: bit_locked deterministic mode
} Q4GemmProbeParams;

typedef struct Q4EmbedParams {
    uint32_t n_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t mode; // 0=bf16, 2=q8_gs64
} Q4EmbedParams;

typedef struct Q4RmsNormParams {
    uint32_t rows;
    uint32_t dim;
    uint32_t group_size; // 0 or dim = full row; 2048 = per-stream HC norm
    float eps;
} Q4RmsNormParams;

typedef struct Q4QmmParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t mode;       // 0=bf16, 2=q8_gs64, 3=q8_gs128, 4=q6_gs64, 5=q4_gs64
    uint32_t group_size; // 64 or 128
    uint32_t flags;      // bit 0: bit_locked
    uint32_t _pad0;
    uint32_t _pad1;
} Q4QmmParams;

typedef struct Q4HcDownActParams {
    uint32_t rows;
    uint32_t lowrank;     // 256
    uint32_t hc_count;    // 4
    uint32_t use_combine; // 1 = emit inject[rows, 4], 0 = final mixer
} Q4HcDownActParams;

typedef struct Q4HcCombineParams {
    uint32_t rows;
    uint32_t hidden_size; // 2048
    uint32_t hc_count;    // 4
    uint32_t _pad0;
} Q4HcCombineParams;

typedef struct Q4HcInjectParams {
    uint32_t rows;
    uint32_t hidden_size; // 2048
    uint32_t hc_count;    // 4
    uint32_t _pad0;
} Q4HcInjectParams;

typedef struct Q4PleGateParams {
    uint32_t rows;
    uint32_t hidden_size; // 2048
    uint32_t hc_count;    // 4
    float inv_sqrt_d;     // 1 / sqrt(2048)
} Q4PleGateParams;

typedef struct Q4PleConvParams {
    uint32_t n_tokens;
    uint32_t channels;        // 8192
    uint32_t kernel_size;     // 4
    uint32_t dilation;        // 3
    uint32_t state_len;       // 9 = (k - 1) * d
    uint32_t single_slot_id;  // used when is_batched_slots == 0 (contiguous prefill)
    uint32_t is_batched_slots;// 1 = each row r uses slot_ids[r] (1 tok/slot decode), 0 = single_slot_id prefill
    uint32_t _pad0;
} Q4PleConvParams;

typedef struct Q4GdnConvParams {
    uint32_t n_tokens;
    uint32_t channels;        // 8192
    uint32_t kernel_size;     // 4
    uint32_t state_len;       // 3
    uint32_t single_slot_id;
    uint32_t is_batched_slots;// 1 = 1 token per slot_ids[r]; 0 = contiguous n_tokens for single_slot_id
    uint32_t _pad0;
    uint32_t _pad1;
} Q4GdnConvParams;

typedef struct Q4GdnStepParams {
    uint32_t n_tokens;        // T (for single_slot prefill) or C (for batched_slots decode)
    uint32_t n_k;             // 16
    uint32_t n_v;             // 32
    uint32_t dk;              // 128
    uint32_t dv;              // 128
    uint32_t single_slot_id;
    uint32_t is_batched_slots;// 1 = each row r is a distinct slot_ids[r]; 0 = sequential T steps on single_slot_id
    float q_inv_scale;        // 1 / sqrt(128)
} Q4GdnStepParams;

typedef struct Q4GdnNormGateParams {
    uint32_t rows;
    uint32_t n_v;             // 32
    uint32_t dv;              // 128
    float eps;                // 1e-6
} Q4GdnNormGateParams;

typedef struct Q4QsaPrepParams {
    uint32_t n_tokens;
    uint32_t n_heads;           // 16
    uint32_t n_kv_heads;        // 2
    uint32_t head_dim;          // 256
    uint32_t rotary_dim;        // 64
    uint32_t kv_block_tokens;   // 16
    uint32_t max_blocks_per_seq;
    float rope_theta;           // 1e7
    float eps;                  // 1e-6
    uint32_t kv_mode;           // 0=bf16 (M1), 1=q8, 2=q4
    uint32_t mrope;             // 1 = resolve 3-D interleaved M-RoPE positions via the slot span table
    uint32_t _pad1;
} Q4QsaPrepParams;

typedef struct Q4QsaIdxParams {
    uint32_t n_tokens;
    uint32_t n_heads;            // 4
    uint32_t head_dim;           // 128
    uint32_t rotary_dim;         // 64
    uint32_t compress_ratio;     // 4
    uint32_t block_topk;         // 512
    uint32_t max_blocks_per_seq; // stride of block_tables per slot
    float rope_theta;            // 1e7
    float eps;                   // 1e-6
    uint32_t flags;              // bit 0: bit_locked (skip ascending block-ID sort), bit 1: M-RoPE span table
    uint32_t _pad1;
    uint32_t _pad2;
} Q4QsaIdxParams;

// 3-D interleaved M-RoPE (mrope_section [11, 11, 10]) per-slot span table.
// Row `slot` holds `Q4_MROPE_ROW` uint4 entries: entry 0 = {n_spans, 0, 0, 0}, entries 1..n_spans =
// image token runs sorted by `kv_start`. Text tokens (and slots without spans) use t = h = w = kv_pos,
// so text-only rotations stay bit-identical to the 1-D NeoX path.
typedef struct Q4MropeSpan {
    uint32_t kv_start;   // KV index of the first `<|image_pad|>` token
    uint32_t grid;       // merged grid: gh | (gw << 16)
    uint32_t rope_start; // temporal rope position of the image (h/w start from it too)
    int32_t delta_after; // rope_pos - kv_pos for text tokens after this span
} Q4MropeSpan;

#define Q4_MROPE_MAX_SPANS 64u
#define Q4_MROPE_ROW (Q4_MROPE_MAX_SPANS + 1u)

// Vision tower (Qwen3-VL ViT, 27 blocks, hidden 1152, 16 heads x 72) kernel params.
typedef struct Q4VisPatchParams {
    uint32_t n_patches;
    uint32_t hidden;        // 1152
    uint32_t _pad0;
    uint32_t _pad1;
} Q4VisPatchParams;

typedef struct Q4VisLnParams {
    uint32_t rows;
    uint32_t dim;           // 1152
    uint32_t add_residual;  // 1: x += t (bf16) before the norm and write x back
    float eps;              // 1e-6
} Q4VisLnParams;

typedef struct Q4VisRopeParams {
    uint32_t n_patches;
    uint32_t n_heads;       // 16
    uint32_t head_dim;      // 72
    uint32_t pad_dim;       // 96 (zero-padded Q/K/V row stride per head)
    uint32_t grid_w;        // patch grid width (unmerged)
    float theta;            // 10000
    uint32_t _pad0;
    uint32_t _pad1;
} Q4VisRopeParams;

typedef struct Q4VisAttnParams {
    uint32_t n_tokens;
    uint32_t n_heads;       // 16
    uint32_t head_dim;      // 72
    uint32_t pad_dim;       // 96
    float scale;            // 72^-0.5
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} Q4VisAttnParams;

typedef struct Q4VisGeluParams {
    uint32_t n_elems;
    uint32_t mode;          // 0 = tanh approximation (ViT MLP), 1 = exact erf (merger)
    uint32_t _pad0;
    uint32_t _pad1;
} Q4VisGeluParams;

typedef struct Q4VisInjectParams {
    uint32_t n_tokens;
    uint32_t hidden_size;   // 2048
    uint32_t hc_count;      // 4 (target hyper streams) or 1 (MTP embedding)
    uint32_t _pad0;
} Q4VisInjectParams;

typedef struct Q4QsaAttnParams {
    uint32_t n_tokens;
    uint32_t n_heads;            // 16
    uint32_t n_kv_heads;         // 2
    uint32_t head_dim;           // 256
    uint32_t kv_block_tokens;    // 16
    uint32_t max_blocks_per_seq;
    uint32_t compress_ratio;     // 4
    uint32_t max_sel_blocks;     // 513 (512 topk + 1 partial tail)
    uint32_t token_budget;       // 2048
    float scale;                 // 1 / sqrt(256) = 0.0625
    uint32_t kv_mode;            // 0=bf16, 1=q8, 2=q4
    uint32_t flags;              // bit 0: bit_locked
} Q4QsaAttnParams;

typedef struct Q4QsaRangeParams {
    uint32_t n_tokens;           // total M in step
    uint32_t row_offset;         // starting row of current sub-batch wave
    uint32_t sub_rows;           // query rows in current wave (<= 512)
    uint32_t num_ranges;         // R (4)
    uint32_t total_logical_blks; // (max_pos >> 2) + 1
    uint32_t n_heads;            // 16
    uint32_t n_kv_heads;         // 2
    uint32_t head_dim;           // 256
    uint32_t kv_block_tokens;    // 16
    uint32_t max_blocks_per_seq;
    uint32_t max_sel_blocks;     // 513
    uint32_t kv_mode;            // 0=bf16, 1=q8, 2=q4
    float scale;                 // 1 / sqrt(256) = 0.0625
    uint32_t flags;              // bit 0: bit_locked, bit 1: force_dense
    uint32_t _pad0;
    uint32_t _pad1;
} Q4QsaRangeParams;

typedef struct Q4MoeRouteParams {
    uint32_t rows;
    uint32_t hidden_size; // 2048
    uint32_t n_experts;   // 256
    uint32_t top_k;       // 8
} Q4MoeRouteParams;

typedef struct Q4MoeParams {
    uint32_t rows;
    uint32_t hidden_size; // 2048
    uint32_t inter_size;  // 512
    uint32_t n_experts;   // 256
    uint32_t top_k;       // 8
    uint32_t mode;        // 0=bf16, 5=q4_gs64
    uint32_t group_size;  // 64
    uint32_t flags;       // bit 0: bit_locked
} Q4MoeParams;

typedef struct Q4MoeTileDesc {
    uint32_t expert_id;
    uint32_t start;
    uint32_t count; // 1..32
    uint32_t _pad0;
} Q4MoeTileDesc;

typedef struct Q4MoeSortParams {
    uint32_t rows;
    uint32_t top_k;       // 8
    uint32_t n_experts;   // 256
    uint32_t max_tiles;
} Q4MoeSortParams;

typedef struct Q4SharedGateAddParams {
    uint32_t rows;
    uint32_t hidden_size; // 2048
    uint32_t _pad0;
    uint32_t _pad1;
} Q4SharedGateAddParams;

typedef struct Q4ArgmaxParams {
    uint32_t rows;
    uint32_t vocab_size; // 248320
    uint32_t _pad0;
    uint32_t _pad1;
} Q4ArgmaxParams;

typedef struct Q4XsumParams {
    uint32_t rows;
    uint32_t K;
    uint32_t _pad0;
    uint32_t _pad1;
} Q4XsumParams;

typedef struct Q4DecodeExpertEntry {
    uint16_t expert;
    uint16_t count;
    uint8_t slots[16]; // each entry is rk = row * top_k + k (0..127 for M <= 16)
} Q4DecodeExpertEntry;

typedef struct Q4DecodeExpertMap {
    uint32_t count;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
    Q4DecodeExpertEntry entries[128];
} Q4DecodeExpertMap;

typedef struct Q4TapCopyParams {
    uint32_t rows;        // M
    uint32_t hidden_size; // 2048
    uint32_t num_taps;    // 5
    uint32_t tap_idx;     // 0..4
} Q4TapCopyParams;

typedef struct Q4GdnReplayParams {
    uint32_t n_layers;    // 30
    uint32_t n_k;         // 16
    uint32_t n_v;         // 32
    uint32_t dk;          // 128
    uint32_t dv;          // 128
    uint32_t slot_id;
    uint32_t max_slots;
    uint32_t commit_len;  // 1..7 (replay tokens 0..commit_len-1)
    uint32_t max_verify;  // 8 (per-layer trace row stride)
    uint32_t conv_dim;    // 8192
    float q_inv_scale;    // 1 / sqrt(128)
    uint32_t _pad0;
} Q4GdnReplayParams;

typedef struct Q4PleRollbackParams {
    uint32_t channels;    // 8192
    uint32_t state_len;   // 9
    uint32_t slot_id;
    uint32_t commit_len;  // 1..8
} Q4PleRollbackParams;

typedef struct Q4DflashConvParams {
    uint32_t rows;        // M (bs * block_size)
    uint32_t hidden_size; // 2048
    uint32_t block_size;  // 8
    uint32_t num_groups;  // 128
    uint32_t group_size;  // 16
    float eps;            // 1e-6
    uint32_t has_residual;// 0 or 1
    uint32_t _pad0;
} Q4DflashConvParams;

typedef struct Q4DflashAttnParams {
    uint32_t n_tokens;    // M (block_size = 8)
    uint32_t block_size;  // 8
    uint32_t n_heads;     // 16
    uint32_t n_kv_heads;  // 2
    uint32_t head_dim;    // 128
    uint32_t window_size; // 2048
    uint32_t ctx_len;     // P (committed context tokens in draft ring)
    uint32_t slot_id;
    uint32_t num_splits;  // 16
    float rope_theta;     // 1e7
    float eps;            // 1e-6
    float scale;          // 1 / sqrt(128)
} Q4DflashAttnParams;

typedef struct Q4Topk16Params {
    uint32_t rows;        // 7
    uint32_t vocab_size;  // 248320
    uint32_t top_k;       // 16
    uint32_t num_chunks;  // 256
} Q4Topk16Params;

typedef struct Q4DflashWalkParams {
    uint32_t n_slots;     // 7 (block_size - 1)
    uint32_t top_k;       // 16
    uint32_t rank;        // 256
    uint32_t anchor_token;// bonus token id
} Q4DflashWalkParams;

#endif // QWEN4MAX_KERNEL_ABI_H
