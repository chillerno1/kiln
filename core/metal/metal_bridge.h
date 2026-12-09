#ifndef KILN_METAL_BRIDGE_H
#define KILN_METAL_BRIDGE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KilnMetalCtx KilnMetalCtx;
typedef struct KilnMetalBuf KilnMetalBuf;

typedef struct {
    uint32_t max_threads_per_threadgroup;
    uint32_t thread_execution_width;
    uint32_t static_threadgroup_memory_len;
    uint32_t _pad0;
} KilnPipelineInfo;

KilnMetalCtx *kiln_metal_init(const char *metallib_path);
void kiln_metal_free(KilnMetalCtx *ctx);
const char *kiln_metal_device_name(KilnMetalCtx *ctx);
uint64_t kiln_metal_working_set_size(KilnMetalCtx *ctx);
uint64_t kiln_metal_max_buffer_len(KilnMetalCtx *ctx);

int kiln_metal_get_kernel(KilnMetalCtx *ctx, const char *name);
bool kiln_metal_pipeline_info(KilnMetalCtx *ctx, int kernel_id, KilnPipelineInfo *out_info);

KilnMetalBuf *kiln_metal_alloc_shared(KilnMetalCtx *ctx, size_t len);
// Caller must keep the page-aligned region alive through GPU completion and buffer release.
KilnMetalBuf *kiln_metal_wrap_nocopy(KilnMetalCtx *ctx, void *page_aligned_ptr, size_t page_aligned_len);
void *kiln_metal_buf_ptr(KilnMetalBuf *buf);
size_t kiln_metal_buf_len(KilnMetalBuf *buf);
void kiln_metal_buf_free(KilnMetalBuf *buf);

// Contexts are single-threaded with one active compute encoder and one submission in flight.
// begin requires IDLE; discard abandons recording without submitting.
bool kiln_metal_begin(KilnMetalCtx *ctx, bool concurrent);
void kiln_metal_discard(KilnMetalCtx *ctx);
void kiln_metal_barrier(KilnMetalCtx *ctx);
void kiln_metal_set_buf(KilnMetalCtx *ctx, KilnMetalBuf *buf, size_t offset, uint32_t slot);
void kiln_metal_set_bytes(KilnMetalCtx *ctx, const void *data, size_t len, uint32_t slot);
void kiln_metal_dispatch_threadgroups(
    KilnMetalCtx *ctx,
    int kernel_id,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
);

// Completion calls return hardware GPU execution milliseconds (GPUEndTime - GPUStartTime), or -1.0 on error.
double kiln_metal_commit_wait(KilnMetalCtx *ctx);
bool kiln_metal_commit_async(KilnMetalCtx *ctx);
double kiln_metal_wait_async(KilnMetalCtx *ctx);

#ifdef __cplusplus
}
#endif

#endif
