const std = @import("std");
const support = @import("build_support.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug symbols and local paths") orelse (optimize != .debug);

    // 1. Precompile all 8 Metal 4.0 shader libraries (core + audio + inkling + qwen4 + jev + clef + speech + glimmer)
    const core_metallib = support.addMetal4Library(b, .{
        .name = "kiln",
        .root_shader = b.path("shaders/kiln.metal"),
        .include_dirs = &.{
            b.path("core/metal"),
            b.path("shaders"),
            b.path("shaders/include"),
        },
    });

    const audio_metallib = support.addMetal4Library(b, .{
        .name = "kiln_audio",
        .root_shader = b.path("engines/audio/shaders/audiomax.metal"),
        .include_dirs = &.{
            b.path("engines/audio/src"),
            b.path("engines/audio/shaders"),
        },
    });

    const inkling_metallib = support.addMetal4Library(b, .{
        .name = "kiln_inkling",
        .root_shader = b.path("engines/inkling/shaders/inkling.metal"),
        .include_dirs = &.{
            b.path("engines/inkling/src"),
            b.path("engines/inkling/shaders"),
        },
    });

    const qwen4_metallib = support.addMetal4Library(b, .{
        .name = "kiln_qwen4",
        .root_shader = b.path("engines/qwen4/shaders/qwen4.metal"),
        .include_dirs = &.{
            b.path("core/metal"),
            b.path("shaders"),
            b.path("shaders/include"),
            b.path("engines/qwen4/src"),
            b.path("engines/qwen4/shaders"),
        },
    });

    const jev_metallib = support.addMetal4Library(b, .{
        .name = "kiln_jev",
        .root_shader = b.path("engines/jev/shaders/jev.metal"),
        .include_dirs = &.{
            b.path("core/metal"),
            b.path("shaders"),
            b.path("shaders/include"),
            b.path("engines/jev/src"),
            b.path("engines/jev/shaders"),
        },
    });

    const clef_metallib = support.addMetal4Library(b, .{
        .name = "kiln_clef",
        .root_shader = b.path("engines/clef/shaders/clef.metal"),
        .include_dirs = &.{
            b.path("core/metal"),
            b.path("shaders"),
            b.path("shaders/include"),
            b.path("engines/clef/src"),
            b.path("engines/clef/shaders"),
        },
    });

    const speech_metallib = support.addMetal4Library(b, .{
        .name = "kiln_speech",
        .root_shader = b.path("engines/speech/shaders/speech.metal"),
        .include_dirs = &.{
            b.path("core/metal"),
            b.path("shaders"),
            b.path("shaders/include"),
            b.path("engines/speech/src"),
            b.path("engines/speech/shaders"),
        },
    });

    const glimmer_metallib = support.addMetal4Library(b, .{
        .name = "kiln_glimmer",
        .root_shader = b.path("engines/glimmer/shaders/glimmer.metal"),
        .include_dirs = &.{
            b.path("core/metal"),
            b.path("shaders"),
            b.path("shaders/include"),
            b.path("engines/glimmer/src"),
            b.path("engines/glimmer/shaders"),
        },
    });

    // 2. C ABI translations
    const kiln_abi = b.addTranslateC(.{
        .root_source_file = b.path("core/metal/kiln_abi.h"),
        .target = target,
        .optimize = optimize,
    }).createModule();

    const audio_abi = b.addTranslateC(.{
        .root_source_file = b.path("engines/audio/src/audiomax_abi.h"),
        .target = target,
        .optimize = optimize,
    }).createModule();

    const jev_abi_tc = b.addTranslateC(.{
        .root_source_file = b.path("engines/jev/src/jev_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    jev_abi_tc.addIncludePath(b.path("core/metal"));
    const jev_abi = jev_abi_tc.createModule();

    const clef_abi_tc = b.addTranslateC(.{
        .root_source_file = b.path("engines/clef/src/clef_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    clef_abi_tc.addIncludePath(b.path("core/metal"));
    const clef_abi = clef_abi_tc.createModule();

    const speech_abi = b.addTranslateC(.{
        .root_source_file = b.path("engines/speech/src/speech_abi.h"),
        .target = target,
        .optimize = optimize,
    }).createModule();

    const glimmer_abi_tc = b.addTranslateC(.{
        .root_source_file = b.path("engines/glimmer/src/glimmer_abi.h"),
        .target = target,
        .optimize = optimize,
    });
    glimmer_abi_tc.addIncludePath(b.path("core/metal"));
    const glimmer_abi = glimmer_abi_tc.createModule();

    // 3. Single unified `kiln` executable hosting all engine families
    const exe_mod = support.createMetalModule(
        b,
        target,
        optimize,
        strip,
        b.path("main.zig"),
        kiln_abi,
    );
    exe_mod.addImport("kernel_abi", audio_abi);
    exe_mod.addImport("jev_abi", jev_abi);
    exe_mod.addImport("clef_abi", clef_abi);
    exe_mod.addImport("speech_abi", speech_abi);
    exe_mod.addImport("glimmer_abi", glimmer_abi);
    support.addYue2SamplerCpp(b, exe_mod);
    support.addSpeechMediaObjc(b, exe_mod);
    support.addQwen4ImageObjc(b, exe_mod);

    const exe = b.addExecutable(.{
        .name = "kiln",
        .root_module = exe_mod,
    });
    exe.step.dependOn(core_metallib.install_step);
    exe.step.dependOn(audio_metallib.install_step);
    exe.step.dependOn(inkling_metallib.install_step);
    exe.step.dependOn(qwen4_metallib.install_step);
    exe.step.dependOn(jev_metallib.install_step);
    exe.step.dependOn(clef_metallib.install_step);
    exe.step.dependOn(speech_metallib.install_step);
    exe.step.dependOn(glimmer_metallib.install_step);
    b.installArtifact(exe);

    const run_step = b.step("run", "Run kiln CLI");
    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    run_step.dependOn(&run_cmd.step);

    const bench_hw_step = b.step("bench-hw", "Run live Metal 4.0 NAX hardware roofline probes");
    const bench_hw_cmd = b.addRunArtifact(exe);
    bench_hw_cmd.step.dependOn(b.getInstallStep());
    bench_hw_cmd.addArg("bench-hw");
    bench_hw_step.dependOn(&bench_hw_cmd.step);

    // Zero-Metal repository privacy, secret, and noreply-identity gate (runs on any CI runner + pre-push hook)
    {
        const priv_mod = b.createModule(.{
            .root_source_file = b.path("core/privacy_cli.zig"),
            .target = target,
            .optimize = optimize,
        });
        const priv_exe = b.addExecutable(.{
            .name = "kiln-check-privacy",
            .root_module = priv_mod,
        });
        const priv_run = b.addRunArtifact(priv_exe);
        priv_run.stdio = .inherit;
        priv_run.addPassthruArgs();
        const priv_step = b.step("check-privacy", "Scan tracked files and git history for PII, secrets, and non-noreply authors");
        priv_step.dependOn(&priv_run.step);
    }

    // Zero-Metal repository documentation link, registry, and CLI parity gate (runs on any CI runner + pre-push hook)
    {
        const docs_mod = b.createModule(.{
            .root_source_file = b.path("core/docs_cli.zig"),
            .target = target,
            .optimize = optimize,
        });
        const docs_exe = b.addExecutable(.{
            .name = "kiln-check-docs",
            .root_module = docs_mod,
        });
        const docs_run = b.addRunArtifact(docs_exe);
        docs_run.stdio = .inherit;
        docs_run.addPassthruArgs();
        const docs_step = b.step("check-docs", "Verify markdown links, engine/model doc parity, and CLI flag accuracy");
        docs_step.dependOn(&docs_run.step);
    }

    // 4. Comprehensive Test Suites (`zig build test` runs core + qwen4 + inkling + glimmer + jev + clef + speech + audio)
    const all_tests = b.step("test", "Run core and all engine unit + live Metal 4.0 GPU tests");

    // 4a. Core test suite
    {
        const core_opts = b.addOptions();
        core_opts.addOptionPath("metallib", core_metallib.metallib);
        core_opts.addOption(bool, "run_core", true);
        core_opts.addOption(bool, "run_jev", false);
        core_opts.addOption(bool, "run_clef", false);
        core_opts.addOption(bool, "run_speech", false);
        core_opts.addOption(bool, "run_glimmer", false);
        const mod = support.createMetalModule(b, target, optimize, false, b.path("kiln.zig"), kiln_abi);
        mod.addImport("jev_abi", jev_abi);
        mod.addImport("clef_abi", clef_abi);
        mod.addImport("speech_abi", speech_abi);
        mod.addImport("glimmer_abi", glimmer_abi);
        support.addSpeechMediaObjc(b, mod);
        support.addQwen4ImageObjc(b, mod);
        mod.addOptions("test_options", core_opts);
        const run_t = b.addRunArtifact(b.addTest(.{ .name = "test-core", .root_module = mod }));
        run_t.step.dependOn(core_metallib.install_step);
        run_t.stdio = .inherit;
        const s = b.step("test-core", "Run kiln core unit and Metal 4.0 NAX tests");
        s.dependOn(&run_t.step);
        all_tests.dependOn(s);
    }

    // 4b. Qwen4 test suite (29 unit + Metal 4.0 NAX kernel parity tests)
    {
        const mod = support.createMetalModule(b, target, optimize, false, b.path("engines/qwen4/src/main.zig"), kiln_abi);
        support.addQwen4ImageObjc(b, mod);
        const run_t = b.addRunArtifact(b.addTest(.{ .name = "test-qwen4", .root_module = mod }));
        run_t.step.dependOn(qwen4_metallib.install_step);
        run_t.stdio = .inherit;
        const s = b.step("test-qwen4", "Run Qwen4-35B-A3B unit and GPU kernel parity tests");
        s.dependOn(&run_t.step);
        all_tests.dependOn(s);
    }

    // 4c. Inkling 2 test suite (15 unit tests)
    {
        const mod = support.createMetalModule(b, target, optimize, false, b.path("engines/inkling/src/main.zig"), kiln_abi);
        const run_t = b.addRunArtifact(b.addTest(.{ .name = "test-inkling", .root_module = mod }));
        run_t.step.dependOn(inkling_metallib.install_step);
        run_t.stdio = .inherit;
        const s = b.step("test-inkling", "Run Inkling 2 Mini unit tests");
        s.dependOn(&run_t.step);
        all_tests.dependOn(s);
    }

    // 4c2. Muse Glimmer 1.5 test suite (unit + live Metal 4.0 NAX kernel parity tests)
    {
        const glimmer_opts = b.addOptions();
        glimmer_opts.addOptionPath("metallib", glimmer_metallib.metallib);
        glimmer_opts.addOption(bool, "run_core", false);
        glimmer_opts.addOption(bool, "run_jev", false);
        glimmer_opts.addOption(bool, "run_clef", false);
        glimmer_opts.addOption(bool, "run_speech", false);
        glimmer_opts.addOption(bool, "run_glimmer", true);
        const mod = support.createMetalModule(b, target, optimize, false, b.path("kiln.zig"), kiln_abi);
        mod.addImport("jev_abi", jev_abi);
        mod.addImport("clef_abi", clef_abi);
        mod.addImport("speech_abi", speech_abi);
        mod.addImport("glimmer_abi", glimmer_abi);
        support.addSpeechMediaObjc(b, mod);
        support.addQwen4ImageObjc(b, mod);
        mod.addOptions("test_options", glimmer_opts);
        const run_t = b.addRunArtifact(b.addTest(.{ .name = "test-glimmer", .root_module = mod }));
        run_t.step.dependOn(glimmer_metallib.install_step);
        run_t.stdio = .inherit;
        const s = b.step("test-glimmer", "Run Muse-Glimmer-1.5-30B unit and Metal 4.0 GPU parity tests");
        s.dependOn(&run_t.step);
        all_tests.dependOn(s);
    }

    // 4d. Jevos decision engine test suite
    {
        const jev_opts = b.addOptions();
        jev_opts.addOptionPath("metallib", jev_metallib.metallib);
        jev_opts.addOption(bool, "run_core", false);
        jev_opts.addOption(bool, "run_jev", true);
        jev_opts.addOption(bool, "run_clef", false);
        jev_opts.addOption(bool, "run_speech", false);
        jev_opts.addOption(bool, "run_glimmer", false);
        const mod = support.createMetalModule(b, target, optimize, false, b.path("kiln.zig"), kiln_abi);
        mod.addImport("jev_abi", jev_abi);
        mod.addImport("clef_abi", clef_abi);
        mod.addImport("speech_abi", speech_abi);
        mod.addImport("glimmer_abi", glimmer_abi);
        support.addSpeechMediaObjc(b, mod);
        support.addQwen4ImageObjc(b, mod);
        mod.addOptions("test_options", jev_opts);
        const run_t = b.addRunArtifact(b.addTest(.{ .name = "test-jev", .root_module = mod }));
        run_t.step.dependOn(jev_metallib.install_step);
        run_t.stdio = .inherit;
        const s = b.step("test-jev", "Run Jevos decision engine unit and Metal 4.0 GPU tests");
        s.dependOn(&run_t.step);
        all_tests.dependOn(s);
    }

    // 4e. Cloudflare Clef decision engine test suite
    {
        const clef_opts = b.addOptions();
        clef_opts.addOptionPath("metallib", clef_metallib.metallib);
        clef_opts.addOption(bool, "run_core", false);
        clef_opts.addOption(bool, "run_jev", false);
        clef_opts.addOption(bool, "run_clef", true);
        clef_opts.addOption(bool, "run_speech", false);
        clef_opts.addOption(bool, "run_glimmer", false);
        const mod = support.createMetalModule(b, target, optimize, false, b.path("kiln.zig"), kiln_abi);
        mod.addImport("jev_abi", jev_abi);
        mod.addImport("clef_abi", clef_abi);
        mod.addImport("speech_abi", speech_abi);
        mod.addImport("glimmer_abi", glimmer_abi);
        support.addSpeechMediaObjc(b, mod);
        support.addQwen4ImageObjc(b, mod);
        mod.addOptions("test_options", clef_opts);
        const run_t = b.addRunArtifact(b.addTest(.{ .name = "test-clef", .root_module = mod }));
        run_t.step.dependOn(clef_metallib.install_step);
        run_t.stdio = .inherit;
        const s = b.step("test-clef", "Run Cloudflare Clef decision engine unit and Metal 4.0 GPU parity tests");
        s.dependOn(&run_t.step);
        all_tests.dependOn(s);
    }

    // 4f. Speech ASR & Diarization test suite (Parakeet-TDT, Whisper-Turbo, AVAssetReader, Eigen-Gap Diarizer)
    {
        const speech_opts = b.addOptions();
        speech_opts.addOptionPath("metallib", speech_metallib.metallib);
        speech_opts.addOption(bool, "run_core", false);
        speech_opts.addOption(bool, "run_jev", false);
        speech_opts.addOption(bool, "run_clef", false);
        speech_opts.addOption(bool, "run_speech", true);
        speech_opts.addOption(bool, "run_glimmer", false);
        const mod = support.createMetalModule(b, target, optimize, false, b.path("kiln.zig"), kiln_abi);
        mod.addImport("jev_abi", jev_abi);
        mod.addImport("clef_abi", clef_abi);
        mod.addImport("speech_abi", speech_abi);
        mod.addImport("glimmer_abi", glimmer_abi);
        support.addSpeechMediaObjc(b, mod);
        support.addQwen4ImageObjc(b, mod);
        mod.addOptions("test_options", speech_opts);
        const run_t = b.addRunArtifact(b.addTest(.{ .name = "test-speech", .root_module = mod }));
        run_t.step.dependOn(speech_metallib.install_step);
        run_t.stdio = .inherit;
        const s = b.step("test-speech", "Run Speech ASR & Diarization unit, AVAssetReader, and Metal 4.0 GPU tests");
        s.dependOn(&run_t.step);
        all_tests.dependOn(s);
    }

    // 4d. Audio test suites (core kernels, LoRA/DoRA, HTTP server, YuE2 foundation & Q8)
    {
        const audio_opts = b.addOptions();
        audio_opts.addOptionPath("metallib", audio_metallib.metallib);
        const yue2_mod = b.createModule(.{
            .root_source_file = b.path("engines/audio/src/yue2.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        yue2_mod.addImport("kernel_abi", audio_abi);
        support.addYue2SamplerCpp(b, yue2_mod);

        const audio_suites = .{
            .{ "test-audio-core", "Run Audio NPZ and GPU kernel tests", "engines/audio/src/tests.zig", true, false, false },
            .{ "test-audio-server", "Run Audio multi-model HTTP and JobRunner tests", "engines/audio/src/server_tests.zig", false, true, false },
            .{ "test-audio-yue2-q8", "Run YuE2 Q8 split-plane projection tests", "engines/audio/src/yue2/q8_tests.zig", false, false, true },
        };
        const audio_step = b.step("test-audio", "Run Audio engine unit, kernel, and server tests");
        inline for (audio_suites) |suite| {
            const mod = support.createMetalModule(b, target, optimize, false, b.path(suite[2]), kiln_abi);
            mod.addImport("kernel_abi", audio_abi);
            mod.addOptions("test_options", audio_opts);
            if (suite[3]) mod.linkFramework("Accelerate", .{});
            if (suite[4]) support.addYue2SamplerCpp(b, mod);
            if (suite[5]) mod.addImport("yue2", yue2_mod);
            const run_t = b.addRunArtifact(b.addTest(.{ .name = suite[0], .root_module = mod }));
            run_t.step.dependOn(audio_metallib.install_step);
            run_t.stdio = .inherit;
            audio_step.dependOn(&run_t.step);
        }
        all_tests.dependOn(audio_step);
    }
}
