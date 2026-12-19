#ifndef KILN_GLIMMER_ABI_H
#define KILN_GLIMMER_ABI_H

#include "kiln_abi.h"
#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

#if defined(__cplusplus) && !defined(__METAL_VERSION__)
extern "C" {
#endif

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t flags; // bit 0 = residual add to C
} GlimmerGemmParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t hidden_size;
    uint32_t apply_norm; // 1 = weightless RMSNorm (target), 0 = raw lookup (DFlash2)
    float eps;
} GlimmerEmbedParams;

typedef struct {
    uint32_t rows;
    uint32_t dim;
    uint32_t centered; // 1 = (1.0 + w) per-layer norms, 0 = plain w (final norm / DFlash2)
    float eps;
} GlimmerRmsNormParams;

typedef struct {
    uint32_t rows;
    uint32_t dim;
    uint32_t do_next_norm; // 1 = also compute next pre-norm into normed_out
    uint32_t capture_tap;  // 1 = copy updated residual into tap_out[row, tap_slot, :]
    uint32_t tap_slot;
    uint32_t num_taps;
    float post_eps; // 1e-8
    float next_eps; // 1e-5
} GlimmerPostNormResParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_heads;     // 32
    uint32_t n_kv_heads;  // 2
    uint32_t head_dim;    // 128
    uint32_t is_local;    // 1 = RoPE + sliding ring, 0 = NoPE + global cache
    uint32_t ring_cap;    // 2080 (>= window_size + 16 so speculative rollback never clobbers)
    uint32_t kv_mode;     // 0 = BF16, 1 = Q8_0 (group 32)
    float eps;            // 1e-5
    float qk_scale;       // 3.87
    float rope_theta;     // 500000.0
} GlimmerQkRopeKvParams;

typedef struct {
    uint32_t n_tokens;     // M (1..16 for decode/verify, or chunk for prefill)
    uint32_t n_heads;      // 32
    uint32_t n_kv_heads;   // 2
    uint32_t head_dim;     // 128
    uint32_t is_local;     // 1 = ring_cap window, 0 = global [0..q_pos]
    uint32_t window_size;  // 2048
    uint32_t ring_cap;     // 2080
    uint32_t num_splits;   // Split-K partitions
    uint32_t kv_mode;      // 0 = BF16, 1 = Q8_0
    float scale;           // 1 / sqrt(128) (qk_scale already applied to Q)
} GlimmerAttnParams;

typedef struct {
    uint32_t n_elems;
} GlimmerElemParams;

typedef struct {
    uint32_t rows;
    uint32_t vocab_size;
    float output_multiplier;      // 0.19611613513818404
    float final_logit_softcap;    // 20.0 (0 = disabled)
} GlimmerSoftcapParams;

typedef struct {
    uint32_t rows;
    uint32_t vocab_size;
    uint32_t num_chunks; // 256
    uint32_t top_k;      // 16
    float output_multiplier;
    float final_logit_softcap;
} GlimmerTopkParams;

// DFlash2 parameter structs
typedef struct {
    uint32_t rows;
    uint32_t hidden_size; // 6656
    uint32_t block_size;  // 16
    uint32_t num_groups;  // 416
    uint32_t group_size;  // 16
    float eps;            // 1e-5
} GlimmerDflashConvParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t block_size;  // 16
    uint32_t n_heads;     // 32
    uint32_t n_kv_heads;  // 8
    uint32_t head_dim;    // 128
    uint32_t window_size; // 2048
    uint32_t ctx_len;
    uint32_t num_splits;
    float rope_theta;     // 500000.0
    float eps;            // 1e-5
    float scale;          // 1 / sqrt(128)
} GlimmerDflashAttnParams;

typedef struct {
    uint32_t n_slots;      // 15
    uint32_t top_k;        // 16
    uint32_t rank;         // 256
    uint32_t anchor_token;
} GlimmerDflashWalkParams;

// Vision Tower parameter structs (ViT-G/14: 50L, H=1536, 16x96, I=8960, merge 2x2 -> 6144 -> 4096 -> 6656)
typedef struct {
    uint32_t n_patches;
    uint32_t hidden; // 1536
} GlimmerVisPatchParams;

typedef struct {
    uint32_t rows;
    uint32_t dim;
    uint32_t add_residual;
    float eps; // 1e-5
} GlimmerVisLnParams;

typedef struct {
    uint32_t n_patches;
    uint32_t n_heads;   // 16
    uint32_t head_dim;  // 96
    float theta;        // 10000.0
} GlimmerVisRopeParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_heads;   // 16
    uint32_t head_dim;  // 96
    uint32_t n_segments;
    float scale;        // 1 / sqrt(96)
} GlimmerVisAttnParams;

typedef struct {
    uint32_t n_rows;
    uint32_t dim;
    uint32_t direction; // 0 = gather dst[i] = src[idx[i]], 1 = scatter dst[idx[i]] = src[i]
} GlimmerVisPermuteParams;

typedef struct {
    uint32_t n_merged;
    uint32_t dim; // 1536
} GlimmerVisShuffleParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t hidden_size; // 6656
} GlimmerVisInjectParams;

#if defined(__cplusplus) && !defined(__METAL_VERSION__)
}
#endif

#endif
