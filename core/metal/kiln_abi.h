#ifndef KILN_ABI_H
#define KILN_ABI_H

// Shared C / Metal 4.0 / Zig (addTranslateC) ABI structs for kiln.
// Keep fields explicitly sized (unsigned int / float) and 16-byte aligned where practical.

#define KILN_GEMM_DECODE_COLS 4u
#define KILN_GEMM_BIAS        1u
#define KILN_GEMM_BIAS_F32    2u
#define KILN_GEMM_RESIDUAL    4u

#define KILN_RMSNORM_UNIT_OFFSET 1u // Qwen / Gemma zero-centered (1.0f + w[i]) convention

typedef struct {
    unsigned int n_vec4;
    unsigned int _pad0;
    unsigned int _pad1;
    unsigned int _pad2;
} KilnBwProbeParams;

typedef struct {
    unsigned int M;
    unsigned int N;
    unsigned int K;
    unsigned int flags;
} KilnGemmParams;

typedef struct {
    unsigned int rows;
    unsigned int K;
    unsigned int group_size;
    unsigned int _pad0;
} KilnI8QuantParams;

typedef struct {
    unsigned int rows;
    unsigned int dim;
    float eps;
    unsigned int flags;
} KilnRmsNormParams;

typedef struct {
    unsigned int rows;
    unsigned int vocab_size;
    unsigned int num_chunks;
    float softcap; // <= 0.0f disables tanh softcapping
} KilnArgmaxParams;

#endif
