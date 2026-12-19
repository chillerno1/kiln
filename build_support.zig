//! Reusable Zig 0.17.1 + Metal 4.0 (NAX) build helpers for `kiln` and its model engines.
const std = @import("std");

pub const MetalLibOptions = struct {
    name: []const u8,
    root_shader: std.Build.LazyPath,
    include_dirs: []const std.Build.LazyPath = &.{},
};

pub const MetalLibArtifact = struct {
    metallib: std.Build.LazyPath,
    install_step: *std.Build.Step,
};

/// Compiles a `.metal` root shader into `<name>.metallib` targeting Metal 4.0 (macOS 27+)
/// with `-MMD -MF` header dependency tracking and installs it into `zig-out/bin/`.
pub fn addMetal4Library(b: *std.Build, opts: MetalLibOptions) MetalLibArtifact {
    const metal = b.addSystemCommand(&.{
        "xcrun",
        "--sdk",
        "macosx",
        "metal",
        "-O3",
        "-std=metal4.0",
        "-mmacosx-version-min=27.0",
    });
    for (opts.include_dirs) |inc| {
        metal.addArg("-I");
        metal.addDirectoryArg(inc);
    }
    metal.addArgs(&.{ "-MMD", "-MF" });
    const dep_name = b.fmt("{s}.d", .{opts.name});
    _ = metal.addDepFileOutputArg2(dep_name, .{});
    metal.addArg("-c");
    metal.addFileArg(opts.root_shader);
    metal.addArg("-o");
    const air_name = b.fmt("{s}.air", .{opts.name});
    const air = metal.addOutputFileArg(air_name);

    const link = b.addSystemCommand(&.{ "xcrun", "--sdk", "macosx", "metallib" });
    link.addFileArg(air);
    link.addArg("-o");
    const lib_name = b.fmt("{s}.metallib", .{opts.name});
    const metallib = link.addOutputFileArg(lib_name);
    const install_lib = b.addInstallBinFile(metallib, lib_name);
    b.getInstallStep().dependOn(&install_lib.step);

    return .{
        .metallib = metallib,
        .install_step = &install_lib.step,
    };
}

pub fn addYue2SamplerCpp(b: *std.Build, mod: *std.Build.Module) void {
    mod.link_libcpp = true;
    mod.addCSourceFile(.{
        .file = b.path("engines/audio/src/yue2/sampling_order.cpp"),
        .flags = &.{ "-O3", "-std=c++17" },
    });
}

pub fn addSpeechMediaObjc(b: *std.Build, mod: *std.Build.Module) void {
    mod.addIncludePath(b.path("engines/speech/src"));
    mod.addCSourceFile(.{
        .file = b.path("engines/speech/src/media_bridge.m"),
        .flags = &.{ "-O3", "-fobjc-arc", "-Wno-deprecated-declarations" },
    });
    mod.linkFramework("AVFoundation", .{});
    mod.linkFramework("CoreMedia", .{});
    mod.linkFramework("AudioToolbox", .{});
    mod.linkFramework("Accelerate", .{});
}

/// Zero-dependency ImageIO/CoreGraphics image decoder for Qwen4 multimodal (`image_url`) requests.
pub fn addQwen4ImageObjc(b: *std.Build, mod: *std.Build.Module) void {
    mod.addIncludePath(b.path("engines/qwen4/src"));
    mod.addCSourceFile(.{
        .file = b.path("engines/qwen4/src/image_bridge.m"),
        .flags = &.{ "-O3", "-fobjc-arc", "-Wno-deprecated-declarations" },
    });
    mod.linkFramework("ImageIO", .{});
    mod.linkFramework("CoreGraphics", .{});
    mod.linkFramework("Foundation", .{});
}

/// Creates a Zig module wired to the unified Objective-C Metal 4.0 bridge (`core/metal/metal_bridge.m`),
/// `kiln_abi`, `Metal.framework`, and `Foundation.framework`.
pub fn createMetalModule(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    strip: bool,
    root_source_file: std.Build.LazyPath,
    abi_mod: *std.Build.Module,
) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = root_source_file,
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    mod.addIncludePath(b.path("core/metal"));
    mod.addIncludePath(b.path("engines/audio/src"));
    mod.addIncludePath(b.path("engines/inkling/src"));
    mod.addIncludePath(b.path("engines/qwen4/src"));
    mod.addIncludePath(b.path("engines/jev/src"));
    mod.addIncludePath(b.path("engines/clef/src"));
    mod.addIncludePath(b.path("engines/speech/src"));
    mod.addIncludePath(b.path("engines/glimmer/src"));
    mod.addCSourceFile(.{
        .file = b.path("core/metal/metal_bridge.m"),
        .flags = &.{ "-O3", "-fobjc-arc", "-Wno-deprecated-declarations" },
    });
    mod.linkFramework("Metal", .{});
    mod.linkFramework("Foundation", .{});
    mod.linkFramework("Accelerate", .{});
    mod.addImport("kiln_abi", abi_mod);
    return mod;
}
