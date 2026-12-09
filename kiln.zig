//! Root workspace module for `kiln` — re-exporting shared `core/` primitives and `engines/`.
pub const core = @import("core/root.zig");
pub const engines = @import("engines/registry.zig");

test {
    _ = @import("core/tests.zig");
}
