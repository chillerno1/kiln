#ifndef KILN_CLEF_ABI_H
#define KILN_CLEF_ABI_H

#include "kiln_abi.h"
#ifndef __METAL_VERSION__
#include <stdint.h>
#endif

typedef struct {
    uint32_t n_tokens;
    uint32_t d_model;
    uint32_t vocab_size;
    uint32_t _pad0;
} ClefEmbedParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t d_model;
    float eps;
    uint32_t _pad0;
} ClefNormParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t _pad0;
} ClefGdnConvParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_k;
    uint32_t n_v;
    uint32_t dk;
    uint32_t dv;
    float q_inv_scale;
    float eps;
    uint32_t _pad0;
} ClefGdnScanParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_v;
    uint32_t dv;
    float eps;
} ClefGdnNormGateParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    float eps;
    float rope_theta;
    uint32_t _pad0;
} ClefFullAttnPrepParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float scale;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} ClefFullAttnSdpaParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t ffn_dim;
    uint32_t _pad0;
    uint32_t _pad1;
} ClefSwigluParams;

typedef struct {
    uint32_t n_tokens;
    uint32_t d_model;
    float rms_eps;
    float ln_eps;
} ClefFinalNormParams;

#endif
