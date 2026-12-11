// ============================================================================
// speech.metal — Metal 4.0 (NAX) Audio Front-End, FastConformer, Whisper & Diarizer Kernels
// Target: Apple Silicon Metal 4.0 (MTLGPUFamilyMetal4, Unified Memory)
// ============================================================================

#include "kiln_abi.h"
#include "speech_abi.h"
#include "include/kiln_roofline.h"
#include "include/kiln_nax_gemm.h"
#include "include/kiln_reduce.h"

using namespace metal;

inline int speech_reflect_index(int idx, int n) {
    if (n <= 1) return 0;
    if (idx < 0) idx = -idx;
    if (idx >= n) idx = 2 * n - 2 - idx;
    return clamp(idx, 0, n - 1);
}

inline float speech_gelu(float x) {
    const float k0 = 0.7978845608028654f; // sqrt(2 / pi)
    const float k1 = 0.044715f;
    return 0.5f * x * (1.0f + precise::tanh(k0 * (x + k1 * x * x * x)));
}

inline float speech_silu(float x) {
    return x / (1.0f + precise::exp(-x));
}

// ============================================================================
// Rung 0 Baseline (Control): Unfused 2-Pass HBM STFT Power + Dense Mel Project
// ============================================================================

// Pass 1 (Control): Direct 512-pt DFT power spectrum written to HBM [num_frames, 257].
// Grid: (ceil(n_freq / 32), num_frames, 1), TG: (32, 4, 1) = 128 threads.
kernel void speech_stft_power_unfused_f32(
    const device float* pcm [[buffer(0)]],
    const device float* hann_win [[buffer(1)]],
    device float* power_out [[buffer(2)]],
    constant SpeechStftMelParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint bin = gid.x;
    const uint frame = gid.y;
    if (bin >= p.n_freq || frame >= p.num_frames) return;

    const int center = int(frame * p.hop_length);
    const int half_win = int(p.win_length >> 1);
    const float two_pi_over_n = -6.28318530717958647692f * float(bin) / float(p.n_fft);

    float re = 0.0f;
    float im = 0.0f;
    for (uint j = 0; j < p.win_length; ++j) {
        const int s_idx = speech_reflect_index(center + int(j) - half_win, int(p.num_samples));
        const float x = pcm[s_idx] * hann_win[j];
        float c, s;
        s = sincos(two_pi_over_n * float(j), c);
        re = fma(x, c, re);
        im = fma(x, s, im);
    }
    power_out[size_t(frame) * p.n_freq + bin] = fma(re, re, im * im);
}

// Pass 2 (Control): Dense Mel projection [num_frames, 257] x [n_mels, 257]^T -> log10 BF16.
// Grid: (ceil(n_mels / 32), ceil(num_frames / 4), 1), TG: (32, 4, 1) = 128 threads.
kernel void speech_mel_dense_log10_bf16(
    const device float* power_in [[buffer(0)]],
    const device float* mel_dense [[buffer(1)]],
    device bfloat* mel_out [[buffer(2)]],
    constant SpeechStftMelParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint m = gid.x;
    const uint frame = gid.y;
    if (m >= p.n_mels || frame >= p.num_frames) return;

    const device float* p_row = power_in + size_t(frame) * p.n_freq;
    const device float* w_row = mel_dense + size_t(m) * p.n_freq;
    float acc = 0.0f;
    for (uint b = 0; b < p.n_freq; ++b) {
        acc = fma(p_row[b], w_row[b], acc);
    }
    mel_out[size_t(frame) * p.n_mels + m] = bfloat(precise::log10(max(acc, p.log_floor)));
}

// ============================================================================
// Rung 1 Candidate: Fused Single-Dispatch In-SRAM 512-Pt Radix-2 FFT + Sparse Mel
// ============================================================================
// 1 threadgroup (256 threads) = 1 STFT frame (4 KiB SRAM, zero [T, 257] HBM round-trip).
template <typename Out>
inline void speech_fused_stft_logmel_impl(
    const device float* pcm,
    const device float* hann_win,
    const device SpeechSparseMelFilter* filters,
    const device float* filter_weights,
    device Out* mel_out,
    constant SpeechStftMelParams& p,
    uint frame,
    uint tid,
    threadgroup float* s_re,
    threadgroup float* s_im
) {
    if (frame >= p.num_frames) return;

    const int center = int(frame * p.hop_length);
    const int half_win = int(p.win_length >> 1);
    const int n_samp = int(p.num_samples);

    // Load 2 samples per thread into 9-bit bit-reversed positions for 512-pt Radix-2 FFT.
    #pragma unroll
    for (uint k = 0; k < 2u; ++k) {
        const uint idx = tid + (k << 8);
        float val = 0.0f;
        if (idx < p.win_length) {
            const int s_idx = speech_reflect_index(center + int(idx) - half_win, n_samp);
            val = pcm[s_idx] * hann_win[idx];
        }
        const uint rev = reverse_bits(idx) >> 23;
        s_re[rev] = val;
        s_im[rev] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 9 iterative Cooley-Tukey Radix-2 butterfly stages (256 butterflies/stage = 1 per thread).
    #pragma unroll
    for (uint stage = 0; stage < 9u; ++stage) {
        const uint half_m = 1u << stage;
        const uint m = half_m << 1;
        const uint base = (tid >> stage) * m;
        const uint j = tid & (half_m - 1u);
        const float angle = -3.14159265358979323846f * float(j) / float(half_m);
        float wr, wi;
        wi = sincos(angle, wr);

        const uint u = base + j;
        const uint v = u + half_m;
        const float ur = s_re[u];
        const float ui = s_im[u];
        const float vr = s_re[v];
        const float vi = s_im[v];

        const float tr = fma(wr, vr, -wi * vi);
        const float ti = fma(wr, vi,  wi * vr);
        s_re[u] = ur + tr;
        s_im[u] = ui + ti;
        s_re[v] = ur - tr;
        s_im[v] = ui - ti;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Collapse complex spectrum into 257-bin power spectrum in s_re[0..256].
    const float pr = s_re[tid];
    const float pi = s_im[tid];
    float nyq_power = 0.0f;
    if (tid == 0u) {
        const float nr = s_re[256];
        const float ni = s_im[256];
        nyq_power = fma(nr, nr, ni * ni);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_re[tid] = fma(pr, pr, pi * pi);
    if (tid == 0u) s_re[256] = nyq_power;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Sparse Slaney Mel inner product + log10 floor.
    if (tid < p.n_mels) {
        const SpeechSparseMelFilter f = filters[tid];
        float acc = 0.0f;
        for (uint c = 0; c < f.count; ++c) {
            acc = fma(s_re[f.start_bin + c], filter_weights[f.weight_offset + c], acc);
        }
        mel_out[size_t(frame) * p.n_mels + tid] = Out(precise::log10(max(acc, p.log_floor)));
    }
}

kernel void speech_fused_stft_logmel_bf16(
    const device float* pcm [[buffer(0)]],
    const device float* hann_win [[buffer(1)]],
    const device SpeechSparseMelFilter* filters [[buffer(2)]],
    const device float* filter_weights [[buffer(3)]],
    device bfloat* mel_out [[buffer(4)]],
    constant SpeechStftMelParams& p [[buffer(5)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_re[512];
    threadgroup float s_im[512];
    speech_fused_stft_logmel_impl<bfloat>(pcm, hann_win, filters, filter_weights, mel_out, p, group_x, tid, s_re, s_im);
}

kernel void speech_fused_stft_logmel_f32(
    const device float* pcm [[buffer(0)]],
    const device float* hann_win [[buffer(1)]],
    const device SpeechSparseMelFilter* filters [[buffer(2)]],
    const device float* filter_weights [[buffer(3)]],
    device float* mel_out [[buffer(4)]],
    constant SpeechStftMelParams& p [[buffer(5)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup float s_re[512];
    threadgroup float s_im[512];
    speech_fused_stft_logmel_impl<float>(pcm, hann_win, filters, filter_weights, mel_out, p, group_x, tid, s_re, s_im);
}

// ============================================================================
// GPU Voice Activity Detection Frame Statistics (Voice-Band Log-Energy + Contrast)
// ============================================================================
// Grid: (ceil(num_frames / 256), 1, 1), TG: (256, 1, 1).
kernel void speech_vad_frame_stats(
    const device bfloat* mel_in [[buffer(0)]],
    device float2* stats_out [[buffer(1)]],
    constant SpeechVadParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.num_frames) return;
    const device bfloat* row = mel_in + size_t(gid) * p.n_mels;

    float total_sum = 0.0f;
    float voice_sum = 0.0f;
    float voice_peak = -10.0f;
    uint voice_cnt = 0u;

    for (uint m = 0; m < p.n_mels; ++m) {
        const float v = float(row[m]);
        total_sum += v;
        if (m >= p.voice_bin_lo && m < p.voice_bin_hi) {
            voice_sum += v;
            voice_peak = max(voice_peak, v);
            voice_cnt += 1u;
        }
    }
    const float mean_all = total_sum / float(max(p.n_mels, 1u));
    const float mean_voice = voice_sum / float(max(voice_cnt, 1u));
    stats_out[gid] = float2(mean_voice, (voice_peak - mean_all));
}

// ============================================================================
// Encoder / Conformer / Whisper Stem, Norm, Depthwise-Conv GLU & Batched MHA
// ============================================================================

// Batched 1D Convolution + Bias + GELU/SiLU for Whisper stem & FastConformer subsampling.
// Input:  [batch, in_frames, in_channels] (BF16)
// Weight: [out_channels, kernel_size, in_channels] (BF16)
// Bias:   [out_channels] (F32)
// Output: [batch, out_frames, out_channels] (BF16)
// Grid: (ceil(out_channels / 32), out_frames, batch), TG: (32, 4, 1) = 128 threads.
kernel void speech_conv1d_subsampling_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* weight [[buffer(1)]],
    const device float* bias [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant SpeechConv1dParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint oc = gid.x;
    const uint of = gid.y;
    const uint b = gid.z;
    if (oc >= p.out_channels || of >= p.out_frames || b >= p.batch) return;

    const device bfloat* x_batch = x + size_t(b) * p.in_frames * p.in_channels;
    const device bfloat* w_oc = weight + size_t(oc) * p.kernel_size * p.in_channels;

    float acc = bias[oc];
    const int in_start = int(of * p.stride) - int(p.padding);
    for (uint k = 0; k < p.kernel_size; ++k) {
        const int inf = in_start + int(k);
        if (inf >= 0 && uint(inf) < p.in_frames) {
            const device bfloat* xr = x_batch + size_t(inf) * p.in_channels;
            const device bfloat* wr = w_oc + size_t(k) * p.in_channels;
            for (uint ic = 0; ic < p.in_channels; ++ic) {
                acc = fma(float(xr[ic]), float(wr[ic]), acc);
            }
        }
    }
    if (p.activation == 1u) acc = speech_gelu(acc);
    else if (p.activation == 2u) acc = speech_silu(acc);

    y[(size_t(b) * p.out_frames + of) * p.out_channels + oc] = bfloat(acc);
}

// Single-pass SIMD LayerNorm (FP32 accumulators -> BF16): 1 SIMDgroup per row, 4 rows/TG.
// Grid: (ceil(rows / 4), 1, 1), TG: (128, 1, 1).
kernel void speech_layernorm_bf16(
    const device bfloat* x [[buffer(0)]],
    const device float* gamma [[buffer(1)]],
    const device float* beta [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant SpeechLayerNormParams& p [[buffer(4)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group_x * 4u + simd;
    if (row >= p.rows) return;

    const device bfloat* xr = x + size_t(row) * p.dim;
    device bfloat* yr = y + size_t(row) * p.dim;

    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        const float v = float(xr[i]);
        sum += v;
        sum_sq = fma(v, v, sum_sq);
    }
    const float mean = simd_sum(sum) / float(p.dim);
    const float var = max(simd_sum(sum_sq) / float(p.dim) - mean * mean, 0.0f);
    const float inv_std = rsqrt(var + p.eps);

    for (uint i = lane; i < p.dim; i += 32u) {
        const float norm = (float(xr[i]) - mean) * inv_std;
        yr[i] = bfloat(fma(norm, gamma[i], beta[i]));
    }
}

// FastConformer Fused GLU + 1D Depthwise Conv + Bias + Swish:
// glu_in: [batch, seq_len, 2 * channels] (BF16) -> gated u[t, c] = a[t, c] * sigmoid(b[t, c])
// dw_weight: [channels, kernel_size] (BF16), dw_bias: [channels] (F32)
// out: [batch, seq_len, channels] (BF16)
// Grid: (ceil(channels / 32), seq_len, batch), TG: (32, 4, 1) = 128 threads.
kernel void speech_dwconv_glu_swish_bf16(
    const device bfloat* glu_in [[buffer(0)]],
    const device bfloat* dw_weight [[buffer(1)]],
    const device float* dw_bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant SpeechDwConvSwishParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || t >= p.seq_len || b >= p.batch) return;

    const int pad = int(p.kernel_size >> 1);
    const size_t stride2c = size_t(p.channels) * 2u;
    const device bfloat* xb = glu_in + size_t(b) * p.seq_len * stride2c;
    const device bfloat* wc = dw_weight + size_t(c) * p.kernel_size;

    float acc = dw_bias[c];
    for (uint k = 0; k < p.kernel_size; ++k) {
        const int tt = int(t) + int(k) - pad;
        if (tt >= 0 && uint(tt) < p.seq_len) {
            const device bfloat* row = xb + size_t(tt) * stride2c;
            const float val = float(row[c]);
            const float gate = 1.0f / (1.0f + precise::exp(-float(row[c + p.channels])));
            acc = fma(val * gate, float(wc[k]), acc);
        }
    }
    out[(size_t(b) * p.seq_len + t) * p.channels + c] = bfloat(speech_silu(acc));
}

// Batched Multi-Head Attention (FP32 online softmax, zero intermediate [B, H, Sq, Skv] buffer):
// Q: [batch, q_len, num_heads * head_dim] (BF16)
// K: [batch, kv_len, num_heads * head_dim] (BF16)
// V: [batch, kv_len, num_heads * head_dim] (BF16)
// O: [batch, q_len, num_heads * head_dim] (BF16)
// 1 SIMDgroup (32 lanes) computes 1 (batch, head, query_row) vector for head_dim <= 128.
// Grid: (q_len, num_heads, batch), TG: (32, 4, 1) -> adjust grid.x = ceil(q_len / 4), TG: (128, 1, 1).
kernel void speech_batched_mha_bf16(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant SpeechBatchedMhaParams& p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint q_idx = group.x * 4u + simd;
    const uint h = group.y;
    const uint b = group.z;
    if (q_idx >= p.q_len || h >= p.num_heads || b >= p.batch) return;

    const uint D = p.head_dim;
    const size_t H_D = size_t(p.num_heads) * D;
    const device bfloat* q_ptr = Q + (size_t(b) * p.q_len + q_idx) * H_D + size_t(h) * D;
    const device bfloat* k_base = K + size_t(b) * p.kv_len * H_D + size_t(h) * D;
    const device bfloat* v_base = V + size_t(b) * p.kv_len * H_D + size_t(h) * D;
    device bfloat* o_ptr = O + (size_t(b) * p.q_len + q_idx) * H_D + size_t(h) * D;

    // Cache query slice (up to 4 elements per lane for D <= 128) in registers.
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        const uint d = lane + r * 32u;
        if (d < D) q_reg[r] = float(q_ptr[d]);
    }

    const uint max_t = (p.causal != 0u) ? min(q_idx + 1u, p.kv_len) : p.kv_len;
    float m_prev = -INFINITY;
    float l_prev = 0.0f;

    for (uint t = 0; t < max_t; ++t) {
        const device bfloat* kt = k_base + size_t(t) * H_D;
        float dot_part = 0.0f;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const uint d = lane + r * 32u;
            if (d < D) dot_part = fma(q_reg[r], float(kt[d]), dot_part);
        }
        const float score = simd_sum(dot_part) * p.scale;
        const float m_new = max(m_prev, score);
        const float alpha = (m_prev == -INFINITY) ? 0.0f : precise::exp(m_prev - m_new);
        const float w = precise::exp(score - m_new);
        l_prev = fma(l_prev, alpha, w);
        m_prev = m_new;

        const device bfloat* vt = v_base + size_t(t) * H_D;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const uint d = lane + r * 32u;
            if (d < D) o_acc[r] = fma(o_acc[r], alpha, w * float(vt[d]));
        }
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        const uint d = lane + r * 32u;
        if (d < D) o_ptr[d] = bfloat(o_acc[r] * inv_l);
    }
}

// ============================================================================
// Rung 3 Hill-Climb: Metal 4.0 NAX Cooperative-Tensor FlashAttention-2
// Hoists Q[64, D] into SRAM once per query block and streams K[BK, D], V[BK, D]
// tiles through SRAM across all 4 SIMDgroups (64 query rows/TG, <= 24 KiB SRAM),
// running Q*K^T and P*V on Apple M5 Ultra NAX `matmul2d` cooperative tensors.
// ============================================================================
namespace speech_flash {
constant constexpr uint BQ = 16u;
constant constexpr uint SIMDS = 4u;
constant constexpr uint TG_Q = BQ * SIMDS; // 64 query rows per threadgroup

template <uint D, uint BK>
inline void flash_mha_nax_impl(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device bfloat* O,
    constant SpeechBatchedMhaParams& p,
    uint3 group,
    uint tid,
    uint simd,
    threadgroup bfloat* s_q,
    threadgroup bfloat* s_k,
    threadgroup bfloat* s_v
) {
    const uint h = group.y;
    const uint b = group.z;
    if (h >= p.num_heads || b >= p.batch) return;

    const uint tg_q_base = group.x * TG_Q;
    const uint qrow = tg_q_base + simd * BQ;
    const size_t H_D = size_t(p.num_heads) * D;

    using QTile = tensor<threadgroup bfloat, extents<int, int(D), int(BQ)>, tensor_inline>;
    using KVTile = tensor<threadgroup bfloat, extents<int, int(D), int(BK)>, tensor_inline>;

    constexpr auto qk_desc = matmul2d_descriptor(
        int(BQ), int(BK), int(D), false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc = matmul2d_descriptor(
        int(BQ), int(D), int(BK), false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    using QK = matmul2d<qk_desc, execution_simdgroup>;
    using PV = matmul2d<pv_desc, execution_simdgroup>;
    using Prob = decltype(PV{}.template get_left_input_cooperative_tensor<bfloat, bfloat, float>());
    using OutFrag = decltype(PV{}.template get_destination_cooperative_tensor<Prob, KVTile, float>());

    const device bfloat* q_bh = Q + size_t(b) * p.q_len * H_D + size_t(h) * D;
    const device bfloat* k_bh = K + size_t(b) * p.kv_len * H_D + size_t(h) * D;
    const device bfloat* v_bh = V + size_t(b) * p.kv_len * H_D + size_t(h) * D;

    // Hoist Q[tg_q_base .. tg_q_base + 64, D] into SRAM once (zero-padded on ragged tail).
    for (uint i = tid * 4u; i < TG_Q * D; i += (32u * SIMDS * 4u)) {
        const uint qr = i / D;
        const uint qd = i % D;
        const bool valid = (tg_q_base + qr) < p.q_len;
        const size_t off = size_t(tg_q_base + qr) * H_D + qd;
        *reinterpret_cast<threadgroup bfloat4*>(s_q + i) =
            valid ? *reinterpret_cast<const device bfloat4*>(q_bh + off) : bfloat4(bfloat(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    QTile qt(s_q + simd * BQ * D, extents<int, int(D), int(BQ)>());

    float2 row_max = float2(-INFINITY);
    float2 row_sum = float2(0.0f);
    OutFrag acc = PV{}.template get_destination_cooperative_tensor<Prob, KVTile, float>();
    #pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const float scale_log2e = p.scale * 1.4426950408889634f; // M_LOG2E
    const uint tg_max_q = min(p.q_len, tg_q_base + TG_Q);
    const uint max_kv = (p.causal != 0u) ? min(tg_max_q, p.kv_len) : p.kv_len;

    for (uint start = 0u; start < max_kv; start += BK) {
        const uint count = min(BK, max_kv - start);

        for (uint i = tid * 4u; i < BK * D; i += (32u * SIMDS * 4u)) {
            const uint kr = i / D;
            const uint kd = i % D;
            const bool valid = (kr < count);
            const size_t off = size_t(start + kr) * H_D + kd;
            *reinterpret_cast<threadgroup bfloat4*>(s_k + i) =
                valid ? *reinterpret_cast<const device bfloat4*>(k_bh + off) : bfloat4(bfloat(0.0f));
            *reinterpret_cast<threadgroup bfloat4*>(s_v + i) =
                valid ? *reinterpret_cast<const device bfloat4*>(v_bh + off) : bfloat4(bfloat(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (qrow < p.q_len) {
            KVTile kt(s_k, extents<int, int(D), int(BK)>());
            KVTile vt(s_v, extents<int, int(D), int(BK)>());
            auto scores = QK{}.template get_destination_cooperative_tensor<QTile, KVTile, float>();
            #pragma unroll
            for (uint16_t i = 0; i < scores.get_capacity(); ++i) scores[i] = 0.0f;
            QK{}.run(qt, kt, scores);

            float2 top = row_max;
            #pragma unroll
            for (uint16_t i = 0; i < scores.get_capacity(); ++i) {
                const auto sidx = scores.get_multidimensional_index(i);
                const uint col = uint(sidx[0]);
                const uint row = qrow + uint(sidx[1]);
                const bool valid = (col < count) && (p.causal == 0u || (start + col) <= row);
                scores[i] = valid ? (scores[i] * scale_log2e) : -INFINITY;
                const uint r = (i % 8u) / 4u;
                top[r] = max(top[r], scores[i]);
            }
            top = max(top, simd_shuffle_xor(top, 1));
            top = max(top, simd_shuffle_xor(top, 8));

            const float2 carry = float2(
                (row_max.x == -INFINITY) ? 0.0f : fast::exp2(row_max.x - top.x),
                (row_max.y == -INFINITY) ? 0.0f : fast::exp2(row_max.y - top.y)
            );
            row_max = top;

            Prob prob = PV{}.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
            float2 l_sum = float2(0.0f);
            #pragma unroll
            for (uint16_t i = 0; i < scores.get_capacity(); ++i) {
                const uint r = (i % 8u) / 4u;
                const float w = (scores[i] == -INFINITY || top[r] == -INFINITY) ? 0.0f : fast::exp2(scores[i] - top[r]);
                prob[i] = bfloat(w);
                l_sum[r] += float(prob[i]);
            }
            l_sum += simd_shuffle_xor(l_sum, 1);
            l_sum += simd_shuffle_xor(l_sum, 8);
            row_sum = row_sum * carry + l_sum;

            #pragma unroll
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                acc[i] *= carry[(i % 8u) / 4u];
            }
            PV{}.run(prob, vt, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qrow < p.q_len) {
        #pragma unroll
        for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
            const auto oidx = acc.get_multidimensional_index(i);
            const uint d = uint(oidx[0]);
            const uint row = qrow + uint(oidx[1]);
            const uint r = (i % 8u) / 4u;
            if (row < p.q_len && d < D) {
                const float denom = row_sum[r];
                const float val = (denom > 0.0f) ? (acc[i] / denom) : 0.0f;
                O[(size_t(b) * p.q_len + row) * H_D + size_t(h) * D + d] = bfloat(val);
            }
        }
    }
}
} // namespace speech_flash

// Grid: (ceil(q_len / 64), num_heads, batch), TG: (128, 1, 1), SRAM: 24 KiB for both D=64 (BK=32) & D=128 (BK=16).
kernel void speech_flash_mha_nax_d64_bf16(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant SpeechBatchedMhaParams& p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat s_q[64 * 64];
    threadgroup bfloat s_k[32 * 64];
    threadgroup bfloat s_v[32 * 64];
    speech_flash::flash_mha_nax_impl<64u, 32u>(Q, K, V, O, p, group, tid, simd, s_q, s_k, s_v);
}

kernel void speech_flash_mha_nax_d128_bf16(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant SpeechBatchedMhaParams& p [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat s_q[64 * 128];
    threadgroup bfloat s_k[16 * 128];
    threadgroup bfloat s_v[16 * 128];
    speech_flash::flash_mha_nax_impl<128u, 16u>(Q, K, V, O, p, group, tid, simd, s_q, s_k, s_v);
}

// ============================================================================
// Diarization Embedding L2-Normalization (Feeds NAX E * E^T Cosine Affinity)
// ============================================================================
// Grid: (ceil(rows / 4), 1, 1), TG: (128, 1, 1).
kernel void speech_l2_normalize_f32(
    const device float* x [[buffer(0)]],
    device float* y [[buffer(1)]],
    constant SpeechL2NormParams& p [[buffer(2)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint row = group_x * 4u + simd;
    if (row >= p.rows) return;

    const device float* xr = x + size_t(row) * p.dim;
    device float* yr = y + size_t(row) * p.dim;
    float sq = 0.0f;
    for (uint i = lane; i < p.dim; i += 32u) {
        const float v = xr[i];
        sq = fma(v, v, sq);
    }
    const float inv_norm = rsqrt(simd_sum(sq) + p.eps);
    for (uint i = lane; i < p.dim; i += 32u) {
        yr[i] = xr[i] * inv_norm;
    }
}

// ============================================================================
// Exact Activation, Scaled Residual, FastConformer RelPos-MHA & BN-Folded Conv
// ============================================================================

// Abramowitz & Stegun 7.1.26 erf(x) (max error <= 1.5e-7, Trap #16 safe: no sign() intrinsic!).
inline float speech_erf_exact(float x) {
    const float ax = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    const float y = 1.0f - poly * precise::exp(-ax * ax);
    return (x >= 0.0f) ? y : -y;
}

inline float speech_gelu_exact(float x) {
    return 0.5f * x * (1.0f + speech_erf_exact(x * 0.7071067811865475f));
}

// In-place activation on BF16 tensor [count]: mode 0 = exact GELU, 1 = SiLU, 2 = ReLU.
kernel void speech_activation_inplace_bf16(
    device bfloat* x [[buffer(0)]],
    constant SpeechElemwiseParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    float v = float(x[gid]);
    if (p.mode == 0u) v = speech_gelu_exact(v);
    else if (p.mode == 1u) v = speech_silu(v);
    else v = max(v, 0.0f);
    x[gid] = bfloat(v);
}

// Scaled residual accumulate: y[i] = bfloat(float(y[i]) + alpha * float(x[i])).
kernel void speech_add_scaled_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant SpeechElemwiseParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.count) return;
    y[gid] = bfloat(fma(p.alpha, float(x[gid]), float(y[gid])));
}

// Parakeet FastConformer Relative-Positional Multi-Head Self-Attention (Transformer-XL / Shaw):
// score(q, t) = ((Q[b,q,h] + bias_u[h]) . K[b,t,h] + (Q[b,q,h] + bias_v[h]) . R_k[(S - 1) - q + t, h]) * scale
// Masks t >= valid_lens[b] and zeroes O[b, q >= valid_lens[b]].
// Grid: (ceil(seq_len / 4), num_heads, batch), TG: (128, 1, 1).
kernel void speech_parakeet_relpos_mha_bf16(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    const device bfloat* R_k [[buffer(3)]],
    const device float* bias_u [[buffer(4)]],
    const device float* bias_v [[buffer(5)]],
    const device uint* valid_lens [[buffer(6)]],
    device bfloat* O [[buffer(7)]],
    constant SpeechRelPosMhaParams& p [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint simd [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint q_idx = group.x * 4u + simd;
    const uint h = group.y;
    const uint b = group.z;
    if (q_idx >= p.seq_len || h >= p.num_heads || b >= p.batch) return;

    const uint D = p.head_dim;
    const size_t H_D = size_t(p.num_heads) * D;
    device bfloat* o_ptr = O + (size_t(b) * p.seq_len + q_idx) * H_D + size_t(h) * D;

    const uint vlen = min(valid_lens[b], p.seq_len);
    if (q_idx >= vlen) {
        for (uint d = lane; d < D; d += 32u) o_ptr[d] = bfloat(0.0f);
        return;
    }

    const device bfloat* q_ptr = Q + (size_t(b) * p.seq_len + q_idx) * H_D + size_t(h) * D;
    const device bfloat* k_base = K + size_t(b) * p.seq_len * H_D + size_t(h) * D;
    const device bfloat* v_base = V + size_t(b) * p.seq_len * H_D + size_t(h) * D;
    const device float* bu_ptr = bias_u + size_t(h) * D;
    const device float* bv_ptr = bias_v + size_t(h) * D;

    float qu_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qv_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        const uint d = lane + r * 32u;
        if (d < D) {
            const float qf = float(q_ptr[d]);
            qu_reg[r] = qf + bu_ptr[d];
            qv_reg[r] = qf + bv_ptr[d];
        }
    }

    float m_prev = -INFINITY;
    float l_prev = 0.0f;
    const uint center_pos = p.seq_len - 1u;

    for (uint t = 0; t < vlen; ++t) {
        const uint pos_idx = center_pos + t - q_idx;
        const device bfloat* kt = k_base + size_t(t) * H_D;
        const device bfloat* rt = R_k + size_t(pos_idx) * H_D + size_t(h) * D;

        float dot_part = 0.0f;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const uint d = lane + r * 32u;
            if (d < D) {
                dot_part = fma(qu_reg[r], float(kt[d]), dot_part);
                dot_part = fma(qv_reg[r], float(rt[d]), dot_part);
            }
        }
        const float score = simd_sum(dot_part) * p.scale;
        const float m_new = max(m_prev, score);
        const float alpha = (m_prev == -INFINITY) ? 0.0f : precise::exp(m_prev - m_new);
        const float w = precise::exp(score - m_new);
        l_prev = fma(l_prev, alpha, w);
        m_prev = m_new;

        const device bfloat* vt = v_base + size_t(t) * H_D;
        #pragma unroll
        for (uint r = 0; r < 4u; ++r) {
            const uint d = lane + r * 32u;
            if (d < D) o_acc[r] = fma(o_acc[r], alpha, w * float(vt[d]));
        }
    }

    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    #pragma unroll
    for (uint r = 0; r < 4u; ++r) {
        const uint d = lane + r * 32u;
        if (d < D) o_ptr[d] = bfloat(o_acc[r] * inv_l);
    }
}

// Parakeet Conformer Conv Module: GLU([B, S, 2*C]) + mask + DepthwiseConv1d(k=9) + Folded BatchNorm1d + SiLU.
// Grid: (ceil(channels / 32), ceil(seq_len / 4), batch), TG: (32, 4, 1).
kernel void speech_parakeet_conv_glu_dw_bn_silu_bf16(
    const device bfloat* glu_in [[buffer(0)]],
    const device bfloat* dw_weight [[buffer(1)]],
    const device float* bn_gamma [[buffer(2)]],
    const device float* bn_beta [[buffer(3)]],
    const device uint* valid_lens [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant SpeechParakeetConvParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= p.channels || t >= p.seq_len || b >= p.batch) return;

    const uint vlen = min(valid_lens[b], p.seq_len);
    if (t >= vlen) {
        out[(size_t(b) * p.seq_len + t) * p.channels + c] = bfloat(0.0f);
        return;
    }

    const int pad = int(p.kernel_size >> 1);
    const size_t stride2c = size_t(p.channels) * 2u;
    const device bfloat* xb = glu_in + size_t(b) * p.seq_len * stride2c;
    const device bfloat* wc = dw_weight + size_t(c) * p.kernel_size;

    float acc = 0.0f;
    for (uint k = 0; k < p.kernel_size; ++k) {
        const int tt = int(t) + int(k) - pad;
        if (tt >= 0 && uint(tt) < vlen) {
            const device bfloat* row = xb + size_t(tt) * stride2c;
            const float a = float(row[c]);
            const float g = 1.0f / (1.0f + precise::exp(-float(row[c + p.channels])));
            acc = fma(a * g, float(wc[k]), acc);
        }
    }
    const float bn_out = fma(acc, bn_gamma[c], bn_beta[c]);
    out[(size_t(b) * p.seq_len + t) * p.channels + c] = bfloat(speech_silu(bn_out));
}

// Parakeet 2D Conv Subsampling Stem ([in_c, in_h, in_w] -> [out_c, out_h, out_w] F32, standard & depthwise).
// Grid: (ceil(out_w / 16), ceil(out_h / 4), out_c), TG: (16, 4, 1).
kernel void speech_conv2d_f32(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    const device float* b [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant SpeechConv2dParams& p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint ow = gid.x;
    const uint oh = gid.y;
    const uint oc = gid.z;
    if (ow >= p.out_w || oh >= p.out_h || oc >= p.out_c) return;

    const uint in_per_group = p.in_c / p.groups;
    const uint out_per_group = p.out_c / p.groups;
    const uint grp = oc / out_per_group;
    const uint ic_start = grp * in_per_group;
    const device float* w_oc = w + size_t(oc) * in_per_group * p.kh * p.kw;

    float acc = b[oc];
    for (uint ic_off = 0; ic_off < in_per_group; ++ic_off) {
        const device float* x_ic = x + size_t(ic_start + ic_off) * p.in_h * p.in_w;
        const device float* w_ic = w_oc + size_t(ic_off) * p.kh * p.kw;
        for (uint kh = 0; kh < p.kh; ++kh) {
            const int ih = int(oh * p.stride) + int(kh) - int(p.padding);
            if (ih >= 0 && uint(ih) < p.in_h) {
                for (uint kw = 0; kw < p.kw; ++kw) {
                    const int iw = int(ow * p.stride) + int(kw) - int(p.padding);
                    if (iw >= 0 && uint(iw) < p.in_w) {
                        acc = fma(x_ic[size_t(ih) * p.in_w + uint(iw)], w_ic[kh * p.kw + kw], acc);
                    }
                }
            }
        }
    }
    if (p.relu != 0u) acc = max(acc, 0.0f);
    y[(size_t(oc) * p.out_h + oh) * p.out_w + ow] = acc;
}

// Transpose [C, T, F] F32 -> [T, C * F] BF16 matching PyTorch `x.transpose(1, 2).reshape(1, T, C * F)`.
// Grid: (ceil((C * F) / 64), ceil(T / 2), 1), TG: (64, 2, 1).
kernel void speech_ctf_to_tcf_bf16(
    const device float* x [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant SpeechConv2dParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint cf = gid.x;
    const uint t = gid.y;
    const uint total_cf = p.in_c * p.in_w;
    if (cf >= total_cf || t >= p.in_h) return;

    const uint c = cf / p.in_w;
    const uint f = cf % p.in_w;
    y[size_t(t) * total_cf + cf] = bfloat(x[(size_t(c) * p.in_h + t) * p.in_w + f]);
}
