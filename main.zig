//! CLI entrypoint at repository root so Zig 0.17.1 module root encompasses both `core/` and `engines/`.
const main_impl = @import("core/main.zig");
pub const main = main_impl.main;
