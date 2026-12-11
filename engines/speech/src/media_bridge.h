#ifndef KILN_SPEECH_MEDIA_BRIDGE_H
#define KILN_SPEECH_MEDIA_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float *page_aligned_samples; // Allocated with posix_memalign(16384, aligned_byte_len) for Metal wrapNoCopy
    size_t num_samples;          // Exact 16 kHz mono float32 sample count
    size_t aligned_byte_len;     // Multiple of 16,384 bytes (>= num_samples * sizeof(float))
    uint32_t source_sample_rate; // Original track nominal sample rate (Hz), if reported
    uint32_t source_channels;    // Original track channel count, if reported
    double duration_seconds;     // num_samples / 16000.0
} KilnDecodedAudio;

// Hardware-accelerated macOS AVAssetReader + CoreAudio linear PCM 16 kHz mono float32 decoder.
// Accepts video (.mp4, .mov, .m4v) and audio (.m4a, .wav, .mp3, .aac, .flac, .caf) containers.
// Returns true on success; caller releases `out->page_aligned_samples` via kiln_media_free_audio().
bool kiln_media_decode_16k_mono(
    const char *file_path,
    KilnDecodedAudio *out,
    char *err_buf,
    size_t err_buf_cap
);

void kiln_media_free_audio(KilnDecodedAudio *audio);

// Encodes 16 kHz mono float32 PCM into an MPEG-4 AAC (.m4a / .mp4) file via AVAssetWriter
// so automated tests verify full container demuxing without binary fixtures in git.
bool kiln_media_write_aac_m4a(
    const char *file_path,
    const float *samples_16k,
    size_t num_samples,
    char *err_buf,
    size_t err_buf_cap
);

// Apple Silicon AMX-accelerated row-major FP32 GEMM: C[M, N] = A[M, K] * B[K, N].
void kiln_speech_sgemm_nn(
    int m,
    int n,
    int k,
    const float *a,
    const float *b,
    float *c
);

#ifdef __cplusplus
}
#endif

#endif
