#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "metal_bridge.h"

typedef enum { KILN_IDLE = 0, KILN_RECORDING = 1, KILN_PENDING = 2 } KilnCommandState;

@interface KilnContextObj : NSObject {
@public
    id<MTLDevice> device;
    id<MTLLibrary> library;
    id<MTLCommandQueue> queue;
    NSMutableArray<id<MTLComputePipelineState>> *pipelines;
    NSMutableDictionary<NSString *, NSNumber *> *kernelIds;
    __unsafe_unretained id<MTLComputePipelineState> *psoTable;
    size_t psoCount;
    size_t psoCap;
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> encoder;
    KilnCommandState state;
    bool concurrent;
    int lastKernel;
    char deviceName[256];
}
@end

@implementation KilnContextObj
@end

static inline KilnContextObj *kiln_ctx(KilnMetalCtx *handle) {
    return (__bridge KilnContextObj *)handle;
}

static inline id<MTLBuffer> kiln_buf(KilnMetalBuf *handle) {
    return (__bridge id<MTLBuffer>)handle;
}

KilnMetalCtx *kiln_metal_init(const char *metallib_path) {
    @autoreleasepool {
        if (!metallib_path) return NULL;
        KilnContextObj *ctx = [KilnContextObj new];
        ctx->device = MTLCreateSystemDefaultDevice();
        if (!ctx->device) return NULL;
        ctx->queue = [ctx->device newCommandQueue];
        if (!ctx->queue || ![ctx->device supportsFamily:MTLGPUFamilyMetal4]) {
            fprintf(stderr, "kiln: device does not support MTLGPUFamilyMetal4\n");
            return NULL;
        }
        NSString *path = [NSString stringWithUTF8String:metallib_path];
        if (!path) return NULL;
        NSError *error = nil;
        ctx->library = [ctx->device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
        if (!ctx->library) {
            fprintf(stderr, "kiln: failed to load metallib %s: %s\n",
                metallib_path, error ? error.localizedDescription.UTF8String : "unknown");
            return NULL;
        }
        ctx->pipelines = [[NSMutableArray alloc] initWithCapacity:64];
        ctx->kernelIds = [[NSMutableDictionary alloc] initWithCapacity:64];
        ctx->psoCap = 64;
        ctx->psoCount = 0;
        ctx->psoTable = (__unsafe_unretained id<MTLComputePipelineState> *)calloc(
            ctx->psoCap, sizeof(id<MTLComputePipelineState>)
        );
        if (!ctx->psoTable) return NULL;
        ctx->state = KILN_IDLE;
        ctx->lastKernel = -1;
        snprintf(ctx->deviceName, sizeof(ctx->deviceName), "%s", ctx->device.name.UTF8String);
        return (__bridge_retained KilnMetalCtx *)ctx;
    }
}

void kiln_metal_free(KilnMetalCtx *handle) {
    if (!handle) return;
    @autoreleasepool {
        KilnContextObj *ctx = (__bridge_transfer KilnContextObj *)handle;
        if (ctx->state == KILN_RECORDING) [ctx->encoder endEncoding];
        if (ctx->state == KILN_PENDING) [ctx->command waitUntilCompleted];
        if (ctx->psoTable) {
            free((void *)ctx->psoTable);
            ctx->psoTable = NULL;
        }
    }
}

const char *kiln_metal_device_name(KilnMetalCtx *handle) {
    return handle ? kiln_ctx(handle)->deviceName : "";
}

uint64_t kiln_metal_working_set_size(KilnMetalCtx *handle) {
    return handle ? kiln_ctx(handle)->device.recommendedMaxWorkingSetSize : 0;
}

uint64_t kiln_metal_max_buffer_len(KilnMetalCtx *handle) {
    return handle ? kiln_ctx(handle)->device.maxBufferLength : 0;
}

int kiln_metal_get_kernel(KilnMetalCtx *handle, const char *name) {
    if (!handle || !name) return -1;
    @autoreleasepool {
        KilnContextObj *ctx = kiln_ctx(handle);
        NSString *key = [NSString stringWithUTF8String:name];
        if (!key) return -1;
        NSNumber *cached = ctx->kernelIds[key];
        if (cached) return cached.intValue;
        id<MTLFunction> function = [ctx->library newFunctionWithName:key];
        if (!function) {
            fprintf(stderr, "kiln: Metal kernel '%s' not found\n", name);
            return -1;
        }
        NSError *error = nil;
        id<MTLComputePipelineState> pipeline = [ctx->device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) {
            fprintf(stderr, "kiln: Metal pipeline '%s' failed: %s\n",
                name, error ? error.localizedDescription.UTF8String : "unknown");
            return -1;
        }
        if (ctx->psoCount >= ctx->psoCap) {
            size_t newCap = ctx->psoCap * 2;
            __unsafe_unretained id<MTLComputePipelineState> *grown =
                (__unsafe_unretained id<MTLComputePipelineState> *)realloc(
                    (void *)ctx->psoTable, newCap * sizeof(id<MTLComputePipelineState>)
                );
            if (!grown) return -1;
            ctx->psoTable = grown;
            ctx->psoCap = newCap;
        }
        int index = (int)ctx->psoCount;
        [ctx->pipelines addObject:pipeline];
        ctx->kernelIds[key] = @(index);
        ctx->psoTable[ctx->psoCount++] = pipeline;
        return index;
    }
}

bool kiln_metal_pipeline_info(KilnMetalCtx *handle, int kernel_id, KilnPipelineInfo *out_info) {
    if (!handle || !out_info) return false;
    KilnContextObj *ctx = kiln_ctx(handle);
    if (kernel_id < 0 || (size_t)kernel_id >= ctx->psoCount) return false;
    id<MTLComputePipelineState> pso = ctx->psoTable[kernel_id];
    out_info->max_threads_per_threadgroup = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
    out_info->thread_execution_width = (uint32_t)pso.threadExecutionWidth;
    out_info->static_threadgroup_memory_len = (uint32_t)pso.staticThreadgroupMemoryLength;
    out_info->_pad0 = 0;
    return true;
}

KilnMetalBuf *kiln_metal_alloc_shared(KilnMetalCtx *handle, size_t len) {
    if (!handle) return NULL;
    @autoreleasepool {
        id<MTLDevice> device = kiln_ctx(handle)->device;
        if (!len || len > device.maxBufferLength) return NULL;
        id<MTLBuffer> buf = [device newBufferWithLength:len options:MTLResourceStorageModeShared];
        if (!buf) return NULL;
        return (__bridge_retained KilnMetalBuf *)buf;
    }
}

KilnMetalBuf *kiln_metal_wrap_nocopy(KilnMetalCtx *handle, void *ptr, size_t len) {
    if (!handle) return NULL;
    @autoreleasepool {
        const size_t page = (size_t)getpagesize();
        id<MTLDevice> device = kiln_ctx(handle)->device;
        if (!ptr || !len || len > device.maxBufferLength || ((uintptr_t)ptr % page) != 0 || (len % page) != 0) {
            return NULL;
        }
        id<MTLBuffer> buf = [device newBufferWithBytesNoCopy:ptr
                                                      length:len
                                                     options:MTLResourceStorageModeShared
                                                 deallocator:nil];
        if (!buf) return NULL;
        return (__bridge_retained KilnMetalBuf *)buf;
    }
}

void *kiln_metal_buf_ptr(KilnMetalBuf *buf) {
    return buf ? kiln_buf(buf).contents : NULL;
}

size_t kiln_metal_buf_len(KilnMetalBuf *buf) {
    return buf ? kiln_buf(buf).length : 0;
}

void kiln_metal_buf_free(KilnMetalBuf *buf) {
    if (buf) CFRelease(buf);
}

bool kiln_metal_begin(KilnMetalCtx *handle, bool concurrent) {
    if (!handle) return false;
    @autoreleasepool {
        KilnContextObj *ctx = kiln_ctx(handle);
        if (ctx->state != KILN_IDLE) return false;
        id<MTLCommandBuffer> command = [ctx->queue commandBuffer];
        if (!command) return false;
        id<MTLComputeCommandEncoder> encoder = concurrent
            ? [command computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
            : [command computeCommandEncoder];
        if (!encoder) return false;
        ctx->command = command;
        ctx->encoder = encoder;
        ctx->concurrent = concurrent;
        ctx->lastKernel = -1;
        ctx->state = KILN_RECORDING;
        return true;
    }
}

void kiln_metal_discard(KilnMetalCtx *handle) {
    if (!handle) return;
    @autoreleasepool {
        KilnContextObj *ctx = kiln_ctx(handle);
        if (ctx->state != KILN_RECORDING) return;
        [ctx->encoder endEncoding];
        ctx->encoder = nil;
        ctx->command = nil;
        ctx->state = KILN_IDLE;
    }
}

void kiln_metal_barrier(KilnMetalCtx *handle) {
    if (!handle) return;
    KilnContextObj *ctx = kiln_ctx(handle);
    if (ctx->state == KILN_RECORDING && ctx->concurrent) {
        [ctx->encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void kiln_metal_set_buf(KilnMetalCtx *handle, KilnMetalBuf *buf, size_t offset, uint32_t slot) {
    if (!handle) return;
    KilnContextObj *ctx = kiln_ctx(handle);
    if (ctx->state != KILN_RECORDING) return;
    [ctx->encoder setBuffer:(buf ? kiln_buf(buf) : nil)
                     offset:(buf ? offset : 0)
                    atIndex:slot];
}

void kiln_metal_set_bytes(KilnMetalCtx *handle, const void *data, size_t len, uint32_t slot) {
    if (!handle || !data || !len) return;
    KilnContextObj *ctx = kiln_ctx(handle);
    if (ctx->state != KILN_RECORDING) return;
    [ctx->encoder setBytes:data length:len atIndex:slot];
}

void kiln_metal_dispatch_threadgroups(
    KilnMetalCtx *handle,
    int kernel_id,
    uint32_t gx, uint32_t gy, uint32_t gz,
    uint32_t tx, uint32_t ty, uint32_t tz
) {
    if (!handle) return;
    KilnContextObj *ctx = kiln_ctx(handle);
    if (ctx->state != KILN_RECORDING || !gx || !gy || !gz || !tx || !ty || !tz) return;
    if (kernel_id < 0 || (size_t)kernel_id >= ctx->psoCount) return;
    if (ctx->lastKernel != kernel_id) {
        [ctx->encoder setComputePipelineState:ctx->psoTable[kernel_id]];
        ctx->lastKernel = kernel_id;
    }
    [ctx->encoder dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
                 threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
}

static bool kiln_submit(KilnContextObj *ctx) {
    if (ctx->state != KILN_RECORDING) return false;
    [ctx->encoder endEncoding];
    ctx->encoder = nil;
    [ctx->command commit];
    ctx->state = KILN_PENDING;
    return true;
}

static double kiln_complete(id<MTLCommandBuffer> command) {
    if (!command) return -1.0;
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        fprintf(stderr, "kiln: Metal command buffer error: %s\n",
            command.error ? command.error.localizedDescription.UTF8String : "unknown");
        return -1.0;
    }
    return (command.GPUEndTime - command.GPUStartTime) * 1000.0;
}

static double kiln_wait_pending(KilnContextObj *ctx) {
    if (ctx->state != KILN_PENDING) return -1.0;
    double ms = kiln_complete(ctx->command);
    ctx->command = nil;
    ctx->state = KILN_IDLE;
    return ms;
}

double kiln_metal_commit_wait(KilnMetalCtx *handle) {
    if (!handle) return -1.0;
    @autoreleasepool {
        KilnContextObj *ctx = kiln_ctx(handle);
        if (!kiln_submit(ctx)) return -1.0;
        return kiln_wait_pending(ctx);
    }
}

bool kiln_metal_commit_async(KilnMetalCtx *handle) {
    if (!handle) return false;
    @autoreleasepool {
        return kiln_submit(kiln_ctx(handle));
    }
}

double kiln_metal_wait_async(KilnMetalCtx *handle) {
    if (!handle) return -1.0;
    @autoreleasepool {
        return kiln_wait_pending(kiln_ctx(handle));
    }
}
