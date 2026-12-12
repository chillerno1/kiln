//! Public root module for `kiln` shared Metal 4.0 inference & optimization infrastructure.
pub const abi = @import("kiln_abi");
pub const metal = @import("metal/metal.zig");
pub const gemm = @import("metal/gemm.zig");

pub const mmap = @import("weights/mmap.zig");
pub const container = @import("weights/container.zig");
pub const safetensors = @import("weights/safetensors.zig");
pub const gguf = @import("weights/gguf.zig");

pub const spec = @import("decode/spec.zig");
pub const sampler = @import("decode/sampler.zig");
pub const kv = @import("kv/kv.zig");

pub const engine = @import("serve/engine.zig");
pub const residency = @import("serve/residency.zig");
pub const server = @import("serve/server.zig");

pub const bench = @import("harness/bench.zig");
pub const kb = @import("harness/kb.zig");
pub const privacy = @import("harness/privacy.zig");
pub const docs = @import("harness/docs.zig");
