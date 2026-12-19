//! Zero-dependency repository documentation integrity scanner (`kiln check-docs`).
//! Validates:
//!   1. Relative markdown links and local asset/file paths across tracked `.md` files.
//!   2. Engine & served model registry parity across `README.md` and `engines/README.md`.
//!   3. Top-level CLI subcommand, model-directory flag, and shell code-block flag parity.
const std = @import("std");

pub const Rule = enum {
    broken_link,
    missing_engine_doc,
    missing_model_doc,
    missing_cli_doc,
    missing_flag_doc,
    unknown_cli_command,
    unknown_cli_flag,

    pub fn label(self: Rule) []const u8 {
        return switch (self) {
            .broken_link => "broken-link",
            .missing_engine_doc => "missing-engine-doc",
            .missing_model_doc => "missing-model-doc",
            .missing_cli_doc => "missing-cli-doc",
            .missing_flag_doc => "missing-flag-doc",
            .unknown_cli_command => "unknown-cli-command",
            .unknown_cli_flag => "unknown-cli-flag",
        };
    }
};

pub const Finding = struct {
    where: []const u8,
    rule: Rule,
    detail: []const u8,
};

pub const CheckOptions = struct {
    repo_dir: []const u8 = ".",
};

pub const CheckReport = struct {
    files_scanned: usize = 0,
    links_checked: usize = 0,
    commands_checked: usize = 0,
    findings: []Finding = &.{},
};

pub const required_engines = [_][]const u8{
    "qwen4",
    "inkling",
    "audio",
    "jev",
    "clef",
    "speech",
    "glimmer",
};

pub const required_models = [_][]const u8{
    "Qwen4-35B-A3B",
    "inkling-2-mini",
    "Muse-Glimmer-1.5-30B",
    "stable-audio-3-medium",
    "stable-audio-3-sm-music",
    "yue2-rs-ftw-4.6b",
    "ace-music-v1-flash",
    "jevos-v4",
    "clef-flash",
    "parakeet-tdt-0.6b-v3",
    "whisper-large-v3-turbo",
};

pub const required_cli_commands = [_][]const u8{
    "info",
    "bench-hw",
    "kb",
    "check-privacy",
    "check-docs",
    "serve",
    "qwen4",
    "inkling",
    "audio",
    "jev",
    "clef",
    "speech",
    "glimmer",
};

pub const required_readme_flags = [_][]const u8{
    "--qwen4-model",
    "--qwen4-vision-model",
    "--inkling-model",
    "--glimmer-model",
    "--audio-models-dir",
    "--models-dir",
    "--yue2-dir",
    "--acemusic-dir",
    "--jev-model",
    "--clef-model",
    "--speech-models-dir",
};

const cli_checked_docs = [_][]const u8{
    "README.md",
    "engines/README.md",
    "CONTRIBUTING.md",
};

// Authoritative flag lists mirrored from `core/main.zig`, `core/*_cli.zig`, and `engines/*/src/main.zig`.
const flags_help = [_][]const u8{ "--help", "-h" };

const flags_bench_hw = [_][]const u8{ "--runs", "--help", "-h" };
const flags_kb = [_][]const u8{ "--all", "--limit", "--kb-dir", "--help", "-h" };
const flags_check_privacy = [_][]const u8{ "--no-tree", "--no-commits", "--range", "--repo", "--help", "-h" };
const flags_check_docs = [_][]const u8{ "--repo", "--help", "-h" };

const flags_serve = [_][]const u8{
    "--host",
    "--port",
    "--memory-cap-mib",
    "--qwen4-model",
    "--qwen4-draft-model",
    "--qwen4-ctx",
    "--qwen4-max-batch",
    "--qwen4-prefix-cache",
    "--qwen4-kv",
    "--qwen4-spec",
    "--qwen4-prefill-mode",
    "--qwen4-prefill-chunk",
    "--qwen4-temperature",
    "--qwen4-top-p",
    "--qwen4-top-k",
    "--qwen4-presence-penalty",
    "--qwen4-effort",
    "--qwen4-vision-model",
    "--qwen4-max-image-tokens",
    "--inkling-model",
    "--inkling-model-id",
    "--inkling-ctx",
    "--inkling-kv",
    "--inkling-prefix-cache",
    "--glimmer-model",
    "--glimmer-draft-model",
    "--glimmer-model-name",
    "--glimmer-ctx",
    "--glimmer-kv",
    "--glimmer-spec",
    "--glimmer-prefill-chunk",
    "--glimmer-prefix-cache",
    "--glimmer-temperature",
    "--glimmer-top-p",
    "--glimmer-top-k",
    "--glimmer-effort",
    "--glimmer-vision-model",
    "--glimmer-max-image-tokens",
    "--audio-models-dir",
    "--yue2-dir",
    "--acemusic-dir",
    "--loras-dir",
    "--codec-precision",
    "--yue2-quant",
    "--jev-model",
    "--jev-ctx",
    "--jev-state-cache",
    "--jev-state-cache-tokens",
    "--clef-model",
    "--clef-ctx",
    "--speech",
    "--speech-models-dir",
    "--parakeet-dir",
    "--whisper-dir",
    "--help",
    "-h",
};

const flags_qwen4_inspect = [_][]const u8{ "--model", "--help", "-h" };
const flags_qwen4_generate = [_][]const u8{
    "--model",
    "--draft-model",
    "--prompt",
    "--max-tokens",
    "--ctx",
    "--effort",
    "--spec",
    "--spec-depth",
    "--tap-shift",
    "--mtp-pos-offset",
    "--kv-mode",
    "--prefill-mode",
    "--prefill-chunk",
    "--verify-parity",
    "--raw",
    "--bit-locked",
    "--rebuild-cache",
    "--help",
    "-h",
};
const flags_qwen4_serve = [_][]const u8{
    "--model",
    "--draft-model",
    "--model-name",
    "--host",
    "--port",
    "--max-batch",
    "--batch",
    "--ctx",
    "--kv-mode",
    "--prefill-mode",
    "--prefill-chunk",
    "--spec",
    "--spec-depth",
    "--prefix-cache",
    "--temperature",
    "--top-p",
    "--top-k",
    "--presence-penalty",
    "--effort",
    "--default-effort",
    "--bit-locked",
    "--rebuild-cache",
    "--vision-model",
    "--max-image-tokens",
    "--help",
    "-h",
};
const flags_qwen4_bench_batch = [_][]const u8{
    "--model",
    "--batch",
    "--ctx",
    "--steps",
    "--kv-mode",
    "--prefill-mode",
    "--prefill-chunk",
    "--rebuild-cache",
    "--help",
    "-h",
};
const flags_qwen4_profile = [_][]const u8{
    "--model",
    "--ctx",
    "--kv-mode",
    "--prefill-mode",
    "--rebuild-cache",
    "--help",
    "-h",
};

const flags_inkling_shared = [_][]const u8{
    "--help",
    "-h",
    "--model",
    "-m",
    "--golden-dir",
    "--ledger",
    "--tag",
    "--runs",
    "-p",
    "--prompt",
    "--max-tokens",
    "-n",
    "--ctx",
    "--kv",
    "--draft-depth",
    "-d",
    "--think",
    "--no-think",
    "--effort",
    "--host",
    "--port",
    "--raw",
    "--chat",
    "--model-id",
    "--prefix-cache",
};

const flags_audio_info = [_][]const u8{
    "--models-dir",
    "--loras-dir",
    "--yue2-dir",
    "--yue2-quant",
    "--acemusic-dir",
    "--help",
    "-h",
};
const flags_audio_generate = [_][]const u8{
    "--models-dir",
    "--loras-dir",
    "--lora",
    "--yue2-dir",
    "--yue2-quant",
    "--acemusic-dir",
    "--lyrics",
    "--cot",
    "--dual-cfg-audio",
    "--dual-cfg-lyrics",
    "--prompt",
    "--model",
    "--negative-prompt",
    "--seconds",
    "--steps",
    "--cfg",
    "--apg",
    "--seed",
    "--sigma-max",
    "--init-audio",
    "--init-noise-level",
    "--inpaint-audio",
    "--inpaint-start",
    "--inpaint-end",
    "--codec-precision",
    "-o",
    "--help",
    "-h",
};
const flags_audio_verify = [_][]const u8{
    "--models-dir",
    "--codec-precision",
    "--golden-dir",
    "--help",
    "-h",
};
const flags_audio_bench = [_][]const u8{
    "--models-dir",
    "--codec-precision",
    "--runs",
    "--ledger",
    "--help",
    "-h",
};
const flags_audio_serve = [_][]const u8{
    "--models-dir",
    "--loras-dir",
    "--yue2-dir",
    "--yue2-quant",
    "--acemusic-dir",
    "--codec-precision",
    "--host",
    "--port",
    "--memory-cap-mib",
    "--help",
    "-h",
};

const flags_jev_serve = [_][]const u8{
    "--model",
    "--model-dir",
    "--host",
    "--port",
    "--ctx",
    "--state-cache",
    "--state-cache-tokens",
    "--name",
    "--help",
    "-h",
};
const flags_jev_decide = [_][]const u8{
    "--model",
    "--model-dir",
    "--output",
    "--ctx",
    "--name",
    "--help",
    "-h",
};
const flags_jev_bench = [_][]const u8{
    "--model",
    "--model-dir",
    "--runs",
    "--ctx",
    "--help",
    "-h",
};

const flags_clef_serve = [_][]const u8{
    "--model",
    "--model-dir",
    "--host",
    "--port",
    "--ctx",
    "--name",
    "--help",
    "-h",
};
const flags_clef_decide = [_][]const u8{
    "--model",
    "--model-dir",
    "--output",
    "--ctx",
    "--name",
    "--help",
    "-h",
};
const flags_clef_bench = [_][]const u8{
    "--model",
    "--model-dir",
    "--runs",
    "--ctx",
    "--help",
    "-h",
};

const flags_speech_info = [_][]const u8{
    "--models-dir",
    "--parakeet-dir",
    "--whisper-dir",
    "--titanet-gguf",
    "--help",
    "-h",
};
const flags_speech_bench = [_][]const u8{ "--pairs", "--help", "-h" };
const flags_speech_transcribe = [_][]const u8{
    "--no-diarize",
    "--model",
    "--speakers",
    "--compute",
    "--format",
    "-o",
    "--output",
    "--models-dir",
    "--parakeet-dir",
    "--whisper-dir",
    "--titanet-gguf",
    "--help",
    "-h",
};
const flags_speech_serve = [_][]const u8{
    "--host",
    "--port",
    "--models-dir",
    "--parakeet-dir",
    "--whisper-dir",
    "--titanet-gguf",
    "--help",
    "-h",
};

const flags_glimmer_shared = [_][]const u8{
    "--model",
    "--draft-model",
    "--model-name",
    "--host",
    "--port",
    "--ctx",
    "--kv",
    "--spec",
    "--prefill-chunk",
    "--prefix-cache",
    "--vision-model",
    "--max-image-tokens",
    "--temperature",
    "--top-p",
    "--top-k",
    "--effort",
    "--prompt",
    "--system",
    "--image",
    "--max-tokens",
    "--raw",
    "--chat",
    "--verify-spec",
    "--tokens",
    "--golden",
    "--dump-logits",
    "--runs",
    "--prompt-len",
    "--seed",
    "--help",
    "-h",
};

const boolean_flags = [_][]const u8{
    "--help",
    "-h",
    "--all",
    "--no-tree",
    "--no-commits",
    "--verify-parity",
    "--raw",
    "--bit-locked",
    "--rebuild-cache",
    "--think",
    "--no-think",
    "--no-diarize",
    "--chat",
    "--verify-spec",
};

fn containsSlice(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn appendFinding(
    arena: std.mem.Allocator,
    where: []const u8,
    rule: Rule,
    detail: []const u8,
    out: *std.ArrayList(Finding),
) !void {
    try out.append(arena, .{
        .where = try arena.dupe(u8, where),
        .rule = rule,
        .detail = try arena.dupe(u8, detail),
    });
}

fn pathExists(io: std.Io, path: []const u8) bool {
    const cwd = std.Io.Dir.cwd();
    if (cwd.openFile(io, path, .{})) |f| {
        f.close(io);
        return true;
    } else |_| {}
    if (cwd.openDir(io, path, .{})) |d| {
        d.close(io);
        return true;
    } else |_| {}
    return false;
}

fn isFenceLine(trimmed: []const u8) ?u8 {
    if (std.mem.startsWith(u8, trimmed, "```")) return '`';
    if (std.mem.startsWith(u8, trimmed, "~~~")) return '~';
    return null;
}

fn isExternalTarget(target: []const u8) bool {
    return std.mem.startsWith(u8, target, "http://") or
        std.mem.startsWith(u8, target, "https://") or
        std.mem.startsWith(u8, target, "mailto:") or
        std.mem.startsWith(u8, target, "data:") or
        std.mem.startsWith(u8, target, "tel:") or
        std.mem.startsWith(u8, target, "#");
}

fn extractLinkPath(raw: []const u8) []const u8 {
    var s = std.mem.trim(u8, raw, " \t");
    if (s.len == 0) return "";
    if (s[0] == '<') {
        if (std.mem.indexOfScalar(u8, s[1..], '>')) |end| {
            s = s[1 .. 1 + end];
        }
    } else {
        // Strip optional title separated by whitespace (`./foo.md "Title"`).
        var end: usize = 0;
        while (end < s.len and s[end] != ' ' and s[end] != '\t') : (end += 1) {}
        s = s[0..end];
    }
    if (std.mem.indexOfScalar(u8, s, '#')) |hash| s = s[0..hash];
    if (std.mem.indexOfScalar(u8, s, '?')) |q| s = s[0..q];
    return s;
}

/// Scans a single markdown document for broken relative file/directory links.
/// Ignores fenced code blocks, inline code spans, external URLs, and pure `#anchor` links.
pub fn scanMarkdownLinks(
    arena: std.mem.Allocator,
    io: std.Io,
    repo_dir: []const u8,
    rel_file: []const u8,
    content: []const u8,
    findings: *std.ArrayList(Finding),
) !usize {
    const parent_rel = std.fs.path.dirname(rel_file) orelse "";
    var links_checked: usize = 0;
    var in_fence: ?u8 = null;

    var lines = std.mem.splitScalar(u8, content, '\n');
    var line_no: usize = 1;
    while (lines.next()) |line_raw| : (line_no += 1) {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        const trimmed = std.mem.trimStart(u8, line, " \t");
        if (isFenceLine(trimmed)) |fc| {
            if (in_fence) |open_fc| {
                if (open_fc == fc) in_fence = null;
            } else {
                in_fence = fc;
            }
            continue;
        }
        if (in_fence != null) continue;

        var i: usize = 0;
        var in_code = false;
        while (i < line.len) {
            if (line[i] == '`') {
                in_code = !in_code;
                i += 1;
                continue;
            }
            if (!in_code and i + 1 < line.len and line[i] == ']' and line[i + 1] == '(') {
                const start = i + 2;
                var j = start;
                var depth: usize = 1;
                while (j < line.len and depth > 0) : (j += 1) {
                    if (line[j] == '\\' and j + 1 < line.len) {
                        j += 1;
                        continue;
                    }
                    if (line[j] == '(') depth += 1 else if (line[j] == ')') depth -= 1;
                }
                if (depth == 0) {
                    const raw_target = line[start .. j - 1];
                    const clean = extractLinkPath(raw_target);
                    if (clean.len > 0 and !isExternalTarget(clean)) {
                        links_checked += 1;
                        const resolved = if (std.mem.startsWith(u8, clean, "/"))
                            try std.fs.path.resolve(arena, &.{ repo_dir, clean[1..] })
                        else if (parent_rel.len > 0)
                            try std.fs.path.resolve(arena, &.{ repo_dir, parent_rel, clean })
                        else
                            try std.fs.path.resolve(arena, &.{ repo_dir, clean });

                        if (!pathExists(io, resolved)) {
                            const where = try std.fmt.allocPrint(arena, "{s}:{d}", .{ rel_file, line_no });
                            const detail = try std.fmt.allocPrint(arena, "target \"{s}\" does not exist", .{clean});
                            try appendFinding(arena, where, .broken_link, detail, findings);
                        }
                    }
                    i = j;
                    continue;
                }
            }
            i += 1;
        }
    }
    return links_checked;
}

/// Checks that every required engine, model ID, CLI command, and key flag appears in the given doc text.
pub fn checkRequiredMentions(
    arena: std.mem.Allocator,
    rel_file: []const u8,
    content: []const u8,
    check_cli: bool,
    findings: *std.ArrayList(Finding),
) !void {
    for (required_engines) |eng| {
        if (std.mem.indexOf(u8, content, eng) == null) {
            const detail = try std.fmt.allocPrint(arena, "missing engine reference \"{s}\"", .{eng});
            try appendFinding(arena, rel_file, .missing_engine_doc, detail, findings);
        }
    }
    for (required_models) |model| {
        if (std.mem.indexOf(u8, content, model) == null) {
            const detail = try std.fmt.allocPrint(arena, "missing served model ID \"{s}\"", .{model});
            try appendFinding(arena, rel_file, .missing_model_doc, detail, findings);
        }
    }
    if (check_cli) {
        for (required_cli_commands) |cmd| {
            if (std.mem.indexOf(u8, content, cmd) == null) {
                const detail = try std.fmt.allocPrint(arena, "missing CLI subcommand \"{s}\"", .{cmd});
                try appendFinding(arena, rel_file, .missing_cli_doc, detail, findings);
            }
        }
        for (required_readme_flags) |flag| {
            if (std.mem.indexOf(u8, content, flag) == null) {
                const detail = try std.fmt.allocPrint(arena, "missing CLI flag \"{s}\"", .{flag});
                try appendFinding(arena, rel_file, .missing_flag_doc, detail, findings);
            }
        }
    }
}

fn isShellFenceLang(lang: []const u8) bool {
    const trimmed = std.mem.trim(u8, lang, " \t");
    if (trimmed.len == 0) return true;
    return std.ascii.eqlIgnoreCase(trimmed, "sh") or
        std.ascii.eqlIgnoreCase(trimmed, "bash") or
        std.ascii.eqlIgnoreCase(trimmed, "zsh") or
        std.ascii.eqlIgnoreCase(trimmed, "shell") or
        std.ascii.eqlIgnoreCase(trimmed, "console");
}

const Token = struct {
    text: []const u8,
    quoted: bool,
};

fn tokenizeShellSegment(arena: std.mem.Allocator, seg: []const u8) ![]Token {
    var tokens: std.ArrayList(Token) = .empty;
    var i: usize = 0;
    while (i < seg.len) {
        while (i < seg.len and (seg[i] == ' ' or seg[i] == '\t')) : (i += 1) {}
        if (i >= seg.len) break;
        if (seg[i] == '#') break;

        var buf: std.ArrayList(u8) = .empty;
        var quoted = false;
        while (i < seg.len and seg[i] != ' ' and seg[i] != '\t') {
            const ch = seg[i];
            if (ch == '\'' or ch == '"') {
                quoted = true;
                const quote = ch;
                i += 1;
                while (i < seg.len and seg[i] != quote) : (i += 1) {
                    if (quote == '"' and seg[i] == '\\' and i + 1 < seg.len) {
                        i += 1;
                    }
                    try buf.append(arena, seg[i]);
                }
                if (i < seg.len and seg[i] == quote) i += 1;
            } else if (ch == '\\' and i + 1 < seg.len) {
                i += 1;
                try buf.append(arena, seg[i]);
                i += 1;
            } else {
                try buf.append(arena, ch);
                i += 1;
            }
        }
        if (buf.items.len > 0 or quoted) {
            try tokens.append(arena, .{ .text = buf.items, .quoted = quoted });
        }
    }
    return tokens.items;
}

fn isEnvAssignment(tok: []const u8) bool {
    const eq = std.mem.indexOfScalar(u8, tok, '=') orelse return false;
    if (eq == 0) return false;
    if (tok[0] == '-') return false;
    for (tok[0..eq]) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '_')) return false;
    }
    return true;
}

fn isKilnBinaryToken(tok: []const u8) bool {
    return std.mem.eql(u8, tok, "kiln") or std.mem.endsWith(u8, tok, "/kiln");
}

fn isEngineCommand(cmd: []const u8) bool {
    return containsSlice(&required_engines, cmd);
}

fn lookupAllowedFlags(cmd: []const u8, subcmd: ?[]const u8) ?[]const []const u8 {
    if (std.mem.eql(u8, cmd, "info")) return &flags_help;
    if (std.mem.eql(u8, cmd, "bench-hw")) return &flags_bench_hw;
    if (std.mem.eql(u8, cmd, "kb")) return &flags_kb;
    if (std.mem.eql(u8, cmd, "check-privacy")) return &flags_check_privacy;
    if (std.mem.eql(u8, cmd, "check-docs")) return &flags_check_docs;
    if (std.mem.eql(u8, cmd, "serve")) return &flags_serve;

    const sub = subcmd orelse return null;
    if (std.mem.eql(u8, cmd, "qwen4")) {
        if (std.mem.eql(u8, sub, "bench-hw")) return &flags_help;
        if (std.mem.eql(u8, sub, "inspect")) return &flags_qwen4_inspect;
        if (std.mem.eql(u8, sub, "generate")) return &flags_qwen4_generate;
        if (std.mem.eql(u8, sub, "serve")) return &flags_qwen4_serve;
        if (std.mem.eql(u8, sub, "bench-batch")) return &flags_qwen4_bench_batch;
        if (std.mem.eql(u8, sub, "profile")) return &flags_qwen4_profile;
        return null;
    }
    if (std.mem.eql(u8, cmd, "inkling")) {
        if (std.mem.eql(u8, sub, "verify") or
            std.mem.eql(u8, sub, "profile") or
            std.mem.eql(u8, sub, "bench") or
            std.mem.eql(u8, sub, "run") or
            std.mem.eql(u8, sub, "serve"))
        {
            return &flags_inkling_shared;
        }
        return null;
    }
    if (std.mem.eql(u8, cmd, "audio")) {
        if (std.mem.eql(u8, sub, "info")) return &flags_audio_info;
        if (std.mem.eql(u8, sub, "generate")) return &flags_audio_generate;
        if (std.mem.eql(u8, sub, "verify")) return &flags_audio_verify;
        if (std.mem.eql(u8, sub, "bench")) return &flags_audio_bench;
        if (std.mem.eql(u8, sub, "serve")) return &flags_audio_serve;
        return null;
    }
    if (std.mem.eql(u8, cmd, "jev")) {
        if (std.mem.eql(u8, sub, "serve")) return &flags_jev_serve;
        if (std.mem.eql(u8, sub, "decide")) return &flags_jev_decide;
        if (std.mem.eql(u8, sub, "bench")) return &flags_jev_bench;
        return null;
    }
    if (std.mem.eql(u8, cmd, "clef")) {
        if (std.mem.eql(u8, sub, "serve")) return &flags_clef_serve;
        if (std.mem.eql(u8, sub, "decide")) return &flags_clef_decide;
        if (std.mem.eql(u8, sub, "bench")) return &flags_clef_bench;
        return null;
    }
    if (std.mem.eql(u8, cmd, "speech")) {
        if (std.mem.eql(u8, sub, "info")) return &flags_speech_info;
        if (std.mem.eql(u8, sub, "verify")) return &flags_help;
        if (std.mem.eql(u8, sub, "bench")) return &flags_speech_bench;
        if (std.mem.eql(u8, sub, "transcribe")) return &flags_speech_transcribe;
        if (std.mem.eql(u8, sub, "serve")) return &flags_speech_serve;
        return null;
    }
    if (std.mem.eql(u8, cmd, "glimmer")) {
        if (std.mem.eql(u8, sub, "serve") or
            std.mem.eql(u8, sub, "generate") or
            std.mem.eql(u8, sub, "verify") or
            std.mem.eql(u8, sub, "bench") or
            std.mem.eql(u8, sub, "tokenize") or
            std.mem.eql(u8, sub, "info"))
        {
            return &flags_glimmer_shared;
        }
        return null;
    }
    return null;
}

fn validateKilnCommandTokens(
    arena: std.mem.Allocator,
    where: []const u8,
    tokens: []const Token,
    findings: *std.ArrayList(Finding),
) !bool {
    var idx: usize = 0;
    while (idx < tokens.len and (std.mem.eql(u8, tokens[idx].text, "$") or isEnvAssignment(tokens[idx].text))) : (idx += 1) {}
    if (idx >= tokens.len or !isKilnBinaryToken(tokens[idx].text)) return false;
    idx += 1;
    if (idx >= tokens.len) return true;

    const cmd = tokens[idx].text;
    if (std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h") or std.mem.startsWith(u8, cmd, "<")) {
        return true;
    }
    if (!containsSlice(&required_cli_commands, cmd)) {
        const detail = try std.fmt.allocPrint(arena, "unknown kiln command \"{s}\"", .{cmd});
        try appendFinding(arena, where, .unknown_cli_command, detail, findings);
        return true;
    }
    idx += 1;

    var subcmd: ?[]const u8 = null;
    if (isEngineCommand(cmd)) {
        if (idx >= tokens.len) return true;
        const sub = tokens[idx].text;
        if (std.mem.eql(u8, sub, "--help") or std.mem.eql(u8, sub, "-h") or std.mem.startsWith(u8, sub, "<")) {
            return true;
        }
        subcmd = sub;
        idx += 1;
    }

    const allowed = lookupAllowedFlags(cmd, subcmd) orelse {
        const detail = try std.fmt.allocPrint(arena, "unknown subcommand \"{s}\" for `kiln {s}`", .{ subcmd orelse "", cmd });
        try appendFinding(arena, where, .unknown_cli_command, detail, findings);
        return true;
    };

    var expect_value = false;
    while (idx < tokens.len) : (idx += 1) {
        const tok = tokens[idx];
        if (expect_value) {
            expect_value = false;
            continue;
        }
        if (tok.quoted) continue;
        if (std.mem.eql(u8, tok.text, "--")) break;
        if (tok.text.len < 2 or tok.text[0] != '-') continue;
        // Ignore negative numeric literals like `-1` or `-0.5`.
        if (tok.text[1] != '-' and std.ascii.isDigit(tok.text[1])) continue;

        const eq_pos = std.mem.indexOfScalar(u8, tok.text, '=');
        const flag_name = if (eq_pos) |eq| tok.text[0..eq] else tok.text;

        if (!containsSlice(allowed, flag_name)) {
            const label = if (subcmd) |sub|
                try std.fmt.allocPrint(arena, "unknown flag \"{s}\" for `kiln {s} {s}`", .{ flag_name, cmd, sub })
            else
                try std.fmt.allocPrint(arena, "unknown flag \"{s}\" for `kiln {s}`", .{ flag_name, cmd });
            try appendFinding(arena, where, .unknown_cli_flag, label, findings);
            continue;
        }

        if (eq_pos == null and !containsSlice(&boolean_flags, flag_name)) {
            expect_value = true;
        }
    }
    return true;
}

fn splitShellSegments(arena: std.mem.Allocator, line: []const u8) ![][]const u8 {
    var segs: std.ArrayList([]const u8) = .empty;
    var start: usize = 0;
    var quote: ?u8 = null;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const ch = line[i];
        if (quote) |q| {
            if (q == '"' and ch == '\\' and i + 1 < line.len) {
                i += 1;
                continue;
            }
            if (ch == q) quote = null;
            continue;
        }
        if (ch == '\'' or ch == '"') {
            quote = ch;
            continue;
        }
        if (ch == ';') {
            try segs.append(arena, line[start..i]);
            start = i + 1;
        } else if (i + 1 < line.len and ((ch == '&' and line[i + 1] == '&') or (ch == '|' and line[i + 1] == '|'))) {
            try segs.append(arena, line[start..i]);
            i += 1;
            start = i + 1;
        } else if (ch == '|') {
            try segs.append(arena, line[start..i]);
            start = i + 1;
        }
    }
    if (start <= line.len) {
        try segs.append(arena, line[start..]);
    }
    return segs.items;
}

/// Scans shell fenced code blocks in markdown and verifies every `kiln` CLI invocation
/// uses valid commands, subcommands, and `--flags`.
pub fn scanKilnCommandsInMarkdown(
    arena: std.mem.Allocator,
    rel_file: []const u8,
    content: []const u8,
    findings: *std.ArrayList(Finding),
) !usize {
    var commands_checked: usize = 0;
    var in_fence: ?u8 = null;
    var fence_is_shell = false;

    var joined: std.ArrayList(u8) = .empty;
    var cmd_start_line: usize = 0;

    var lines = std.mem.splitScalar(u8, content, '\n');
    var line_no: usize = 1;
    while (lines.next()) |line_raw| : (line_no += 1) {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        const trimmed = std.mem.trim(u8, line, " \t");

        if (isFenceLine(trimmed)) |fc| {
            if (in_fence) |open_fc| {
                if (open_fc == fc) {
                    if (fence_is_shell and joined.items.len > 0) {
                        commands_checked += try checkLogicalShellLine(arena, rel_file, cmd_start_line, joined.items, findings);
                        joined.clearRetainingCapacity();
                    }
                    in_fence = null;
                    fence_is_shell = false;
                }
            } else {
                in_fence = fc;
                fence_is_shell = isShellFenceLang(trimmed[3..]);
                joined.clearRetainingCapacity();
            }
            continue;
        }

        if (in_fence == null or !fence_is_shell) continue;

        if (joined.items.len == 0) {
            if (trimmed.len == 0 or trimmed[0] == '#') continue;
            cmd_start_line = line_no;
        }

        const has_cont = trimmed.len > 0 and trimmed[trimmed.len - 1] == '\\';
        const piece = if (has_cont) std.mem.trimEnd(u8, trimmed[0 .. trimmed.len - 1], " \t") else trimmed;
        if (joined.items.len > 0 and piece.len > 0) {
            try joined.append(arena, ' ');
        }
        try joined.appendSlice(arena, piece);

        if (!has_cont) {
            commands_checked += try checkLogicalShellLine(arena, rel_file, cmd_start_line, joined.items, findings);
            joined.clearRetainingCapacity();
        }
    }
    return commands_checked;
}

fn checkLogicalShellLine(
    arena: std.mem.Allocator,
    rel_file: []const u8,
    line_no: usize,
    logical_line: []const u8,
    findings: *std.ArrayList(Finding),
) !usize {
    var checked: usize = 0;
    const segs = try splitShellSegments(arena, logical_line);
    const where = try std.fmt.allocPrint(arena, "{s}:{d}", .{ rel_file, line_no });
    for (segs) |seg| {
        const tokens = try tokenizeShellSegment(arena, seg);
        if (tokens.len == 0) continue;
        if (try validateKilnCommandTokens(arena, where, tokens, findings)) {
            checked += 1;
        }
    }
    return checked;
}

fn runGit(arena: std.mem.Allocator, io: std.Io, repo_dir: []const u8, argv: []const []const u8) ![]u8 {
    const res = try std.process.run(arena, io, .{
        .argv = argv,
        .cwd = .{ .path = repo_dir },
        .stdout_limit = .limited(16 << 20),
        .stderr_limit = .limited(1 << 20),
    });
    switch (res.term) {
        .exited => |code| if (code != 0) return error.GitCommandFailed,
        else => return error.GitCommandFailed,
    }
    return res.stdout;
}

fn readDocFile(arena: std.mem.Allocator, io: std.Io, repo_dir: []const u8, rel_path: []const u8) ![]u8 {
    const full_path = if (std.mem.eql(u8, repo_dir, "."))
        rel_path
    else
        try std.fs.path.join(arena, &.{ repo_dir, rel_path });
    return std.Io.Dir.cwd().readFileAlloc(io, full_path, arena, .limited(8 << 20));
}

pub fn checkRepository(arena: std.mem.Allocator, io: std.Io, opts: CheckOptions) !CheckReport {
    var findings: std.ArrayList(Finding) = .empty;
    var files_scanned: usize = 0;
    var links_checked: usize = 0;
    var commands_checked: usize = 0;

    // 1. Relative links across all tracked first-party `.md` files.
    const raw_list = try runGit(arena, io, opts.repo_dir, &.{ "git", "ls-files", "-z" });
    var it = std.mem.splitScalar(u8, raw_list, 0);
    while (it.next()) |rel_path| {
        if (rel_path.len == 0) continue;
        if (!std.mem.endsWith(u8, rel_path, ".md")) continue;
        // Skip vendored third-party CC0 upstream corpus (upstream-relative links like `../AGENTS.md`).
        if (std.mem.startsWith(u8, rel_path, "kb/upstream/")) continue;

        const data = readDocFile(arena, io, opts.repo_dir, rel_path) catch continue;
        files_scanned += 1;
        links_checked += try scanMarkdownLinks(arena, io, opts.repo_dir, rel_path, data, &findings);
    }

    // 2. Engine, model, and CLI/flag parity in `README.md` and `engines/README.md`.
    if (readDocFile(arena, io, opts.repo_dir, "README.md")) |readme_data| {
        try checkRequiredMentions(arena, "README.md", readme_data, true, &findings);
    } else |_| {
        try appendFinding(arena, "README.md", .broken_link, "README.md could not be read", &findings);
    }

    if (readDocFile(arena, io, opts.repo_dir, "engines/README.md")) |engines_readme| {
        try checkRequiredMentions(arena, "engines/README.md", engines_readme, false, &findings);
    } else |_| {
        try appendFinding(arena, "engines/README.md", .broken_link, "engines/README.md could not be read", &findings);
    }

    // 3. Validate `kiln` CLI invocations inside fenced shell blocks of key docs.
    for (cli_checked_docs) |doc_rel| {
        const data = readDocFile(arena, io, opts.repo_dir, doc_rel) catch continue;
        commands_checked += try scanKilnCommandsInMarkdown(arena, doc_rel, data, &findings);
    }

    return .{
        .files_scanned = files_scanned,
        .links_checked = links_checked,
        .commands_checked = commands_checked,
        .findings = findings.items,
    };
}
