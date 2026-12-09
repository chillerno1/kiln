//! Universal engine plugin contracts for kiln:
//!   1. `StreamEngine`: Autoregressive token/reasoning/tool-call engines (OpenAI `/v1/chat/completions`)
//!   2. `StepJobBackend`: Bounded-step media/artifact engines (`/v1/jobs`, SSE stage progress, cancellation)
const std = @import("std");
const MetalCtx = @import("../metal/metal.zig").MetalCtx;

pub const Modality = enum {
    text,
    vision_language,
    audio_diffusion,
    audio_autoregressive,
    image_diffusion,
    speech_asr,
    embedding,
};

pub const Capabilities = struct {
    streaming_sse: bool = true,
    reasoning_split: bool = false,
    tool_calls: bool = false,
    continuous_batching: bool = false,
    speculative_decode: bool = false,
    prefix_cache: bool = false,
    loras: bool = false,
    step_cancellation: bool = true,
};

pub const EngineDescriptor = struct {
    id: []const u8,
    family: []const u8,
    modality: Modality,
    version: []const u8 = "0.1.0",
    available: bool = true,
    max_context_tokens: ?u32 = null,
    output_mime: []const u8 = "application/json",
    supports: Capabilities = .{},
};

pub const ResourceEstimate = struct {
    weight_bytes: u64,
    scratch_bytes: u64,
    estimated_units: u64 = 1,
    /// Optional peak footprint when retaining multi-tower caches (e.g. YuE2 AR+Flow+VAE).
    cached_peak_bytes: ?u64 = null,
};

pub const RuntimeContext = struct {
    metal: MetalCtx,
    allocator: std.mem.Allocator,
    io: std.Io,
};

// ============================================================================
// 1. Token-Streaming / OpenAI Engine Contract (`qwen4`, `inkling2`, VLMs)
// ============================================================================

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
};

pub const ChatRequest = struct {
    model: []const u8,
    messages: []const ChatMessage,
    max_tokens: u32 = 256,
    temperature: f32 = 0.0,
    top_p: f32 = 1.0,
    stream: bool = false,
};

pub const StreamStats = struct {
    prompt_tokens: u32 = 0,
    completion_tokens: u32 = 0,
    ttft_ms: f64 = 0,
    prefill_tps: f64 = 0,
    decode_tps: f64 = 0,
    gpu_ms: f64 = 0,
};

pub const TokenSink = struct {
    ctx: *anyopaque,
    on_text_fn: *const fn (ctx: *anyopaque, chunk: []const u8) anyerror!bool,

    pub fn emit(self: TokenSink, chunk: []const u8) !bool {
        return self.on_text_fn(self.ctx, chunk);
    }
};

pub const StreamEngine = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        describe: *const fn (*const anyopaque) EngineDescriptor,
        estimate: *const fn (*const anyopaque, ChatRequest) anyerror!ResourceEstimate,
        load: *const fn (*anyopaque, RuntimeContext) anyerror!void,
        isLoaded: *const fn (*const anyopaque) bool,
        residentBytes: *const fn (*const anyopaque) u64,
        unload: *const fn (*anyopaque) void,
        generate: *const fn (*anyopaque, RuntimeContext, ChatRequest, TokenSink) anyerror!StreamStats,
    };

    pub fn describe(self: StreamEngine) EngineDescriptor {
        return self.vtable.describe(self.ptr);
    }
    pub fn estimate(self: StreamEngine, req: ChatRequest) !ResourceEstimate {
        return self.vtable.estimate(self.ptr, req);
    }
    pub fn load(self: StreamEngine, ctx: RuntimeContext) !void {
        return self.vtable.load(self.ptr, ctx);
    }
    pub fn isLoaded(self: StreamEngine) bool {
        return self.vtable.isLoaded(self.ptr);
    }
    pub fn residentBytes(self: StreamEngine) u64 {
        return self.vtable.residentBytes(self.ptr);
    }
    pub fn unload(self: StreamEngine) void {
        self.vtable.unload(self.ptr);
    }
    pub fn generate(self: StreamEngine, ctx: RuntimeContext, req: ChatRequest, sink: TokenSink) !StreamStats {
        return self.vtable.generate(self.ptr, ctx, req, sink);
    }
};

// ============================================================================
// 2. Bounded-Step Artifact Job Contract (`sa3`, `yue2`, image DiT, OCR, ASR)
// ============================================================================

pub const JobRequest = struct {
    model: []const u8,
    prompt: []const u8,
    seed: ?u64 = null,
    steps: ?u32 = null,
    options_json: ?[]const u8 = null,
};

pub const JobProgress = struct {
    stage: []const u8,
    completed_units: u64,
    total_units: u64,
    gpu_ms: f64 = 0,
    wall_ms: f64 = 0,
};

pub const JobArtifact = struct {
    mime_type: []const u8,
    bytes: []const u8,
    gpu_ms: f64 = 0,
    wall_ms: f64 = 0,
};

pub const StepOutcome = union(enum) {
    working: JobProgress,
    completed: JobArtifact,
    cancelled,
};

pub const StepJob = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        advance: *const fn (*anyopaque, RuntimeContext) anyerror!StepOutcome,
        cancel: *const fn (*anyopaque) void,
        deinit: *const fn (*anyopaque) void,
    };

    pub fn advance(self: StepJob, ctx: RuntimeContext) !StepOutcome {
        return self.vtable.advance(self.ptr, ctx);
    }
    pub fn cancel(self: StepJob) void {
        self.vtable.cancel(self.ptr);
    }
    pub fn deinit(self: StepJob) void {
        self.vtable.deinit(self.ptr);
    }
};

pub const StepJobBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        describe: *const fn (*const anyopaque) EngineDescriptor,
        estimate: *const fn (*const anyopaque, JobRequest) anyerror!ResourceEstimate,
        load: *const fn (*anyopaque, RuntimeContext) anyerror!void,
        setCacheEnabled: ?*const fn (*anyopaque, bool) void = null,
        isLoaded: *const fn (*const anyopaque) bool,
        residentBytes: *const fn (*const anyopaque) u64,
        unload: *const fn (*anyopaque) void,
        startJob: *const fn (*anyopaque, RuntimeContext, JobRequest) anyerror!StepJob,
    };

    pub fn describe(self: StepJobBackend) EngineDescriptor {
        return self.vtable.describe(self.ptr);
    }
    pub fn estimate(self: StepJobBackend, req: JobRequest) !ResourceEstimate {
        return self.vtable.estimate(self.ptr, req);
    }
    pub fn load(self: StepJobBackend, ctx: RuntimeContext) !void {
        return self.vtable.load(self.ptr, ctx);
    }
    pub fn isLoaded(self: StepJobBackend) bool {
        return self.vtable.isLoaded(self.ptr);
    }
    pub fn residentBytes(self: StepJobBackend) u64 {
        return self.vtable.residentBytes(self.ptr);
    }
    pub fn unload(self: StepJobBackend) void {
        self.vtable.unload(self.ptr);
    }
    pub fn startJob(self: StepJobBackend, ctx: RuntimeContext, req: JobRequest) !StepJob {
        return self.vtable.startJob(self.ptr, ctx, req);
    }
};

pub const AnyEngine = union(enum) {
    stream: StreamEngine,
    job: StepJobBackend,

    pub fn describe(self: AnyEngine) EngineDescriptor {
        return switch (self) {
            .stream => |e| e.describe(),
            .job => |e| e.describe(),
        };
    }

    pub fn isLoaded(self: AnyEngine) bool {
        return switch (self) {
            .stream => |e| e.isLoaded(),
            .job => |e| e.isLoaded(),
        };
    }

    pub fn residentBytes(self: AnyEngine) u64 {
        return switch (self) {
            .stream => |e| e.residentBytes(),
            .job => |e| e.residentBytes(),
        };
    }

    pub fn load(self: AnyEngine, ctx: RuntimeContext) !void {
        return switch (self) {
            .stream => |e| e.load(ctx),
            .job => |e| e.load(ctx),
        };
    }

    pub fn unload(self: AnyEngine) void {
        switch (self) {
            .stream => |e| e.unload(),
            .job => |e| e.unload(),
        }
    }

    pub fn setCacheEnabled(self: AnyEngine, enabled: bool) void {
        switch (self) {
            .stream => {},
            .job => |e| if (e.vtable.setCacheEnabled) |fn_ptr| fn_ptr(e.ptr, enabled),
        }
    }
};
