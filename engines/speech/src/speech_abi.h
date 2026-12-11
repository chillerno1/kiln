#ifndef KILN_SPEECH_ABI_H
#define KILN_SPEECH_ABI_H

// Shared C / Metal 4.0 / Zig (addTranslateC) kernel parameter structs for `engines/speech`.

typedef struct {
    unsigned int num_samples;
    unsigned int num_frames;
    unsigned int win_length;    // 400 (25 ms @ 16 kHz)
    unsigned int hop_length;    // 160 (10 ms @ 16 kHz)
    unsigned int n_fft;         // 512 (power-of-2 radix-2 FFT; 400-sample window zero-padded to 512, or 400 DFT)
    unsigned int n_freq;        // n_fft / 2 + 1 (257)
    unsigned int n_mels;        // 80 or 128
    float log_floor;            // 1e-10f
} SpeechStftMelParams;

typedef struct {
    unsigned int start_bin;
    unsigned int count;
    unsigned int weight_offset;
    unsigned int _pad0;
} SpeechSparseMelFilter;

typedef struct {
    unsigned int num_frames;
    unsigned int n_mels;
    unsigned int voice_bin_lo;  // Mel bin ~ 120 Hz
    unsigned int voice_bin_hi;  // Mel bin ~ 3800 Hz
} SpeechVadParams;

typedef struct {
    unsigned int batch;
    unsigned int in_frames;
    unsigned int out_frames;
    unsigned int in_channels;
    unsigned int out_channels;
    unsigned int kernel_size;
    unsigned int stride;
    unsigned int padding;
    unsigned int activation;    // 0 = none, 1 = gelu, 2 = silu
    unsigned int _pad0;
    unsigned int _pad1;
    unsigned int _pad2;
} SpeechConv1dParams;

typedef struct {
    unsigned int rows;
    unsigned int dim;
    float eps;
    unsigned int _pad0;
} SpeechLayerNormParams;

typedef struct {
    unsigned int batch;
    unsigned int seq_len;
    unsigned int channels;      // hidden dim after GLU (d_model)
    unsigned int kernel_size;   // 9 or 31 (FastConformer / Conformer depthwise conv)
} SpeechDwConvSwishParams;

typedef struct {
    unsigned int batch;
    unsigned int q_len;
    unsigned int kv_len;
    unsigned int num_heads;
    unsigned int head_dim;
    unsigned int causal;        // 0 = bidirectional encoder, 1 = causal decoder
    float scale;
    unsigned int _pad0;
} SpeechBatchedMhaParams;

typedef struct {
    unsigned int rows;
    unsigned int dim;
    float eps;
    unsigned int _pad0;
} SpeechL2NormParams;

typedef struct {
    unsigned int count;
    float alpha;
    unsigned int mode; // 0 = erf-gelu, 1 = silu, 2 = relu
    unsigned int _pad0;
} SpeechElemwiseParams;

typedef struct {
    unsigned int batch;
    unsigned int seq_len;
    unsigned int num_heads;
    unsigned int head_dim;
    float scale;
    unsigned int _pad0;
    unsigned int _pad1;
    unsigned int _pad2;
} SpeechRelPosMhaParams;

typedef struct {
    unsigned int batch;
    unsigned int seq_len;
    unsigned int channels;
    unsigned int kernel_size;
} SpeechParakeetConvParams;

typedef struct {
    unsigned int in_c;
    unsigned int out_c;
    unsigned int in_h;
    unsigned int in_w;
    unsigned int out_h;
    unsigned int out_w;
    unsigned int kh;
    unsigned int kw;
    unsigned int stride;
    unsigned int padding;
    unsigned int groups;
    unsigned int relu;
} SpeechConv2dParams;

#endif
