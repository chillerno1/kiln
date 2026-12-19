//! Root workspace module for `kiln` — re-exporting shared `core/` primitives and `engines/`.
pub const core = @import("core/root.zig");
pub const engines = @import("engines/registry.zig");
pub const jev = @import("engines/jev/src/main.zig");
pub const clef = @import("engines/clef/src/main.zig");
pub const speech = @import("engines/speech/src/main.zig");
pub const glimmer = @import("engines/glimmer/src/main.zig");

test {
    const opts = @import("test_options");
    if (opts.run_core) _ = @import("core/tests.zig");
    if (opts.run_jev) _ = @import("engines/jev/src/main.zig");
    if (opts.run_clef) _ = @import("engines/clef/src/main.zig");
    if (opts.run_speech) _ = @import("engines/speech/src/tests.zig");
    if (opts.run_glimmer) _ = @import("engines/glimmer/src/main.zig");
}
