#ifndef KILN_JEV_ABI_H
#define KILN_JEV_ABI_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
typedef uint uint32_t;
#else
#include <stdint.h>
#endif

#include "kiln_abi.h"

typedef struct {
    uint32_t T;
    uint32_t dim;
} JevEmbedParams;

typedef struct {
    uint32_t rows;
    uint32_t dim;
    float eps;
    uint32_t _pad;
} JevNormParams;

typedef struct {
    uint32_t count;
    uint32_t dim;
} JevGatherParams;

typedef struct {
    uint32_t T;
    uint32_t q_rows;
    uint32_t past_len;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    uint32_t q_stride;
    uint32_t kv_stride;
    uint32_t q_uses_logit_idx;
    uint32_t _pad0;
} JevRopeKvParams;

typedef struct {
    uint32_t q_rows;
    uint32_t total_kv;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t head_dim;
    float scale;
    uint32_t use_logit_idx_for_mask;
    uint32_t _pad0;
} JevSdpaParams;

typedef struct {
    uint32_t rows;
    uint32_t ffn_dim;
} JevSwigluParams;

#endif
