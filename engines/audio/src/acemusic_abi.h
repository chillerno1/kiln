#ifndef AM_ACEMUSIC_ABI_H
#define AM_ACEMUSIC_ABI_H

#define AM_ACE_GDN_ROWS 8u
#define AM_ACE_MAX_SPLITS 64u
#define AM_ACE_TOPK_GROUPS 64u
#define AM_ACE_TOPK_MAX_K 128u
#define AM_ACE_MAX_VERIFY 8u
#define AM_ACE_NUM_TAPS 5u
#define AM_ACE_NUM_GDN_VISITS 24u

typedef struct {
    unsigned int n_tokens;
    unsigned int d_model;
    unsigned int vocab_size;
    unsigned int pad0;
} AMAceEmbedParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int d_model;
    float eps;
    unsigned int unit_offset;
} AMAceNormParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int d_model;
    unsigned int pos_offset;
    unsigned int is_first_visit;
    unsigned int initial_rows;
    float ortho_eps;
} AMAceLoopParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int channels;
    unsigned int has_state;
    unsigned int reverse;
    unsigned int valid_len;
    unsigned int pad0;
} AMAceGdnConvParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int n_k;
    unsigned int n_v;
    unsigned int dk;
    unsigned int dv;
    unsigned int has_state;
    unsigned int reverse;
    unsigned int valid_len;
    float eps;
    float q_inv_scale;
} AMAceGdnScanParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int n_v;
    unsigned int dv;
    float eps;
} AMAceGdnGateParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int n_heads;
    unsigned int n_kv_heads;
    unsigned int head_dim;
    unsigned int rotary_dim;
    unsigned int pos_offset;
    unsigned int kv_stride;
    float eps;
    float rope_theta;
} AMAceAttnPrepParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int kv_len;
    unsigned int pos_offset;
    unsigned int n_heads;
    unsigned int n_kv_heads;
    unsigned int head_dim;
    unsigned int causal;
    float scale;
} AMAceSdpaParams;

typedef struct {
    unsigned int audio_start;
    unsigned int valid_len;
    unsigned int n_heads;
    unsigned int head_dim;
    float attn_scale;
} AMAceRefinerParams;

typedef struct {
    unsigned int count;
} AMAceElemParams;

typedef struct {
    unsigned int total_size;
    unsigned int channels;
    unsigned int bins;
    unsigned int is_1d;
} AMAceSnakeParams;

typedef struct {
    unsigned int batch;
    unsigned int height;
    unsigned int width;
    unsigned int in_channels;
    unsigned int out_channels;
    unsigned int kernel_h;
    unsigned int kernel_w;
    unsigned int low_h;
    unsigned int low_w;
    unsigned int has_bias;
    unsigned int out_stride;
    unsigned int out_col_offset;
    unsigned int snake;
    unsigned int stride_h;
    unsigned int stride_w;
} AMAceConv2dParams;

typedef struct {
    unsigned int frames;
    unsigned int half_channels;
} AMAceSplitStereoParams;

typedef struct {
    unsigned int total_frames;
} AMAceIrfftParams;

typedef struct {
    unsigned int channels;
    unsigned int samples;
    unsigned int stft_frames;
    unsigned int fft_size;
    unsigned int hop_size;
} AMAceIstftOlaParams;

typedef struct {
    unsigned int model_frames;
    unsigned int text_len;
    unsigned int d_model;
    unsigned int patch_stride;
} AMAceDitSeqParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int kv_len;
    unsigned int pos_offset;
    unsigned int n_heads;
    unsigned int n_kv_heads;
    unsigned int head_dim;
    unsigned int causal;
    unsigned int has_gate;
    unsigned int num_splits;
    unsigned int split_kv;
    float scale;
    unsigned int pad0;
} AMAceSdpaSplitParams;

typedef struct {
    unsigned int M;
    unsigned int N;
    unsigned int K;
    unsigned int flags;
    unsigned int n0;
    unsigned int n1;
} AMAceQ8LinearParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int d_model;
    unsigned int tap_slot;
    unsigned int num_taps;
} AMAceTapCopyParams;

typedef struct {
    unsigned int n_tokens;
    unsigned int n_k;
    unsigned int n_v;
    unsigned int dk;
    unsigned int dv;
    unsigned int gdn_visit_idx;
    unsigned int num_gdn_visits;
    float eps;
    float q_inv_scale;
    unsigned int pad0;
} AMAceGdnVerifyParams;

typedef struct {
    unsigned int num_gdn_visits;
    unsigned int accepted_step;
    unsigned int committed_rows;
    unsigned int channels;
    unsigned int state_elems;
    unsigned int max_verify_rows;
} AMAceGdnCommitParams;

typedef struct {
    unsigned int slot_idx;
    unsigned int vocab_offset;
    unsigned int vocab_count;
    unsigned int rank;
} AMAceMarkovParams;

typedef struct {
    unsigned int n_rows;
    unsigned int row_offset;
    unsigned int vocab_stride;
    unsigned int vocab_first;
    unsigned int vocab_count;
    unsigned int is_music_stage;
    unsigned int stop_lo;
    unsigned int stop_hi;
    unsigned int music_first;
    unsigned int music_last;
    unsigned int limit;
    unsigned int hist_len;
    unsigned int window;
    unsigned int do_sample;
    float penalty;
    float inv_temp;
    float top_p;
    unsigned int pad0;
} AMAceTopkParams;

#endif
