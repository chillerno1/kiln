//! Architecture constants, runtime KV modes, and `config.json` loader for Muse Glimmer 1.5 30B.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const ImagePlacement = struct {
    token_start: u32,
    vis_row_start: u32,
    n_tokens: u32,
};

pub const KvCacheMode = enum(u32) {
    bf16 = 0,
    q8 = 1,

    pub fn fromString(s: []const u8) ?KvCacheMode {
        if (std.ascii.eqlIgnoreCase(s, "bf16") or std.ascii.eqlIgnoreCase(s, "f16")) return .bf16;
        if (std.ascii.eqlIgnoreCase(s, "q8") or std.ascii.eqlIgnoreCase(s, "q8_0")) return .q8;
        return null;
    }

    pub fn label(self: KvCacheMode) []const u8 {
        return switch (self) {
            .bf16 => "bf16",
            .q8 => "q8",
        };
    }
};

pub const SpecMode = enum {
    off,
    dflash2,

    pub fn fromString(s: []const u8) ?SpecMode {
        if (std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "none")) return .off;
        if (std.ascii.eqlIgnoreCase(s, "dflash2") or std.ascii.eqlIgnoreCase(s, "dflash") or std.ascii.eqlIgnoreCase(s, "auto")) return .dflash2;
        return null;
    }
};

/// Canonical Muse-Glimmer-1.5-30B full-precision BF16 architecture constants.
pub const Arch = struct {
    pub const vocab_size: u32 = 202_048;
    pub const hidden_size: u32 = 6656;
    pub const intermediate_size: u32 = 19_968;
    pub const num_layers: u32 = 52;
    pub const num_heads: u32 = 32;
    pub const num_kv_heads: u32 = 2;
    pub const head_dim: u32 = 128;
    pub const q_dim: u32 = num_heads * head_dim; // 4096
    pub const kv_dim: u32 = num_kv_heads * head_dim; // 256
    pub const sliding_window: u32 = 2048;
    /// Extra 32-slot slack in sliding ring so 16-token speculative verify + rollback
    /// never overwrites valid ring entries at `[seq_len - 2047 .. seq_len - 1]`.
    pub const ring_cap: u32 = sliding_window + 32; // 2080
    pub const num_local_layers: u32 = 39;
    pub const num_global_layers: u32 = 13;
    pub const max_position_embeddings: u32 = 1_048_576;

    pub const rms_norm_eps: f32 = 1e-5;
    pub const post_norm_eps: f32 = 1e-8;
    pub const rope_theta: f32 = 500_000.0;
    pub const qk_scale_factor: f32 = 3.87;
    pub const output_multiplier: f32 = 0.19611613513818404;
    pub const final_logit_softcapping: f32 = 20.0;

    pub const bos_token_id: u32 = 200_000;
    pub const eos_token_id: u32 = 200_001;
    pub const eom_token_id: u32 = 200_007;
    pub const eot_token_id: u32 = 200_008;
    pub const pad_token_id: u32 = 200_018;
    pub const start_token_id: u32 = 200_022;
    pub const message_token_id: u32 = 200_023;
    pub const image_start_token_id: u32 = 200_080;
    pub const image_end_token_id: u32 = 200_081;
    pub const vid_start_token_id: u32 = 200_082;
    pub const vid_end_token_id: u32 = 200_083;
    pub const vid_sep_token_id: u32 = 200_087;
    pub const image_token_id: u32 = 200_090;
    pub const video_token_id: u32 = 200_091;
    pub const patch_token_id: u32 = 200_092;

    pub const default_model_id: []const u8 = "Muse-Glimmer-1.5-30B";

    pub inline fn isLocalLayer(layer_idx: usize) bool {
        return (layer_idx & 3) != 3;
    }

    pub inline fn localLayerSlot(layer_idx: usize) usize {
        std.debug.assert(isLocalLayer(layer_idx));
        return (layer_idx / 4) * 3 + (layer_idx % 4);
    }

    pub inline fn globalLayerSlot(layer_idx: usize) usize {
        std.debug.assert(!isLocalLayer(layer_idx));
        return layer_idx / 4;
    }
};

/// Canonical DFlash-2 assistant (`meta-models/Muse-Glimmer-1.5-30B-assistant`) constants.
pub const DFlash2Arch = struct {
    pub const num_layers: u32 = 5;
    pub const hidden_size: u32 = Arch.hidden_size; // 6656
    pub const inter_size: u32 = Arch.intermediate_size; // 19968
    pub const num_heads: u32 = 32;
    pub const num_kv_heads: u32 = 8;
    pub const head_dim: u32 = 128;
    pub const q_dim: u32 = num_heads * head_dim; // 4096
    pub const kv_dim: u32 = num_kv_heads * head_dim; // 1024
    pub const window_size: u32 = 2048;
    pub const block_size: u32 = 16;
    pub const num_proposals: u32 = block_size - 1; // 15
    pub const mask_token_id: u32 = 201_818;
    pub const num_taps: u32 = 5;
    /// Output hidden states captured AFTER target layers [1, 13, 25, 37, 49] (HF-style).
    pub const target_layer_ids = [num_taps]u32{ 1, 13, 25, 37, 49 };
    pub const conv_kernel_size: u32 = 2;
    pub const conv_group_size: u32 = 16;
    pub const conv_num_groups: u32 = hidden_size / conv_group_size; // 416
    pub const conv_proj_out: u32 = 2 * conv_kernel_size * conv_num_groups; // 1664
    pub const selector_rank: u32 = 256;
    pub const selector_top_k: u32 = 16;
    pub const rope_theta: f32 = 500_000.0;
    pub const rms_norm_eps: f32 = 1e-5;

    pub fn tapSlotForLayer(layer_idx: usize) ?u32 {
        inline for (target_layer_ids, 0..) |lid, slot| {
            if (layer_idx == lid) return @intCast(slot);
        }
        return null;
    }
};

/// Canonical Muse-Glimmer-1.5 ViT-G/14 perception encoder constants.
pub const VisionArch = struct {
    pub const num_layers: u32 = 50;
    pub const hidden_size: u32 = 1536;
    pub const intermediate_size: u32 = 8960;
    pub const num_heads: u32 = 16;
    pub const head_dim: u32 = hidden_size / num_heads; // 96
    pub const patch_size: u32 = 14;
    pub const patch_temporal: u32 = 2;
    pub const patch_dim: u32 = patch_temporal * 3 * patch_size * patch_size; // 1176
    pub const merge_size: u32 = 2;
    pub const out_hidden_size: u32 = hidden_size * merge_size * merge_size; // 6144
    pub const projector_hidden_size: u32 = 4096;
    pub const pos_emb_height: u32 = 32;
    pub const pos_emb_width: u32 = 32;
    pub const pos_emb_rows: u32 = pos_emb_height * pos_emb_width; // 1024
    pub const window_patches: u32 = pos_emb_height; // 32 (window_size = 32 * 14 = 448 px)
    pub const layer_norm_eps: f32 = 1e-5;
    pub const rope_theta: f32 = 10_000.0;
    pub const default_max_image_tokens: u32 = 4096;

    pub inline fn isFullAttentionLayer(layer_idx: usize) bool {
        return (layer_idx & 3) == 3 or layer_idx == num_layers - 1;
    }
};

pub const ParsedConfig = struct {
    vocab_size: u32 = Arch.vocab_size,
    hidden_size: u32 = Arch.hidden_size,
    intermediate_size: u32 = Arch.intermediate_size,
    num_layers: u32 = Arch.num_layers,
    num_heads: u32 = Arch.num_heads,
    num_kv_heads: u32 = Arch.num_kv_heads,
    head_dim: u32 = Arch.head_dim,
    sliding_window: u32 = Arch.sliding_window,
    max_position_embeddings: u32 = Arch.max_position_embeddings,
    rms_norm_eps: f32 = Arch.rms_norm_eps,
    post_norm_eps: f32 = Arch.post_norm_eps,
    rope_theta: f32 = Arch.rope_theta,
    qk_scale_factor: f32 = Arch.qk_scale_factor,
    output_multiplier: f32 = Arch.output_multiplier,
    final_logit_softcapping: f32 = Arch.final_logit_softcapping,
    use_ij_pos_encoding: bool = true,
    has_vision: bool = false,
};

pub fn parseConfigJson(allocator: Allocator, json_bytes: []const u8) !ParsedConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;
    const root = parsed.value.object;

    var cfg: ParsedConfig = .{};
    const text_obj = if (root.get("text_config")) |tc|
        (if (tc == .object) tc.object else root)
    else
        root;

    if (text_obj.get("vocab_size")) |v| if (v == .integer) {
        cfg.vocab_size = @intCast(v.integer);
    };
    if (text_obj.get("hidden_size")) |v| if (v == .integer) {
        cfg.hidden_size = @intCast(v.integer);
    };
    if (text_obj.get("intermediate_size")) |v| if (v == .integer) {
        cfg.intermediate_size = @intCast(v.integer);
    };
    if (text_obj.get("num_hidden_layers")) |v| if (v == .integer) {
        cfg.num_layers = @intCast(v.integer);
    };
    if (text_obj.get("num_attention_heads")) |v| if (v == .integer) {
        cfg.num_heads = @intCast(v.integer);
    };
    if (text_obj.get("num_key_value_heads")) |v| if (v == .integer) {
        cfg.num_kv_heads = @intCast(v.integer);
    };
    if (text_obj.get("head_dim")) |v| if (v == .integer) {
        cfg.head_dim = @intCast(v.integer);
    };
    if (text_obj.get("sliding_window")) |v| if (v == .integer) {
        cfg.sliding_window = @intCast(v.integer);
    };
    if (text_obj.get("max_position_embeddings")) |v| if (v == .integer) {
        cfg.max_position_embeddings = @intCast(v.integer);
    };
    if (text_obj.get("rms_norm_eps")) |v| cfg.rms_norm_eps = jsonFloat(v, cfg.rms_norm_eps);
    if (text_obj.get("post_norm_eps")) |v| cfg.post_norm_eps = jsonFloat(v, cfg.post_norm_eps);
    if (text_obj.get("qk_scale_factor")) |v| cfg.qk_scale_factor = jsonFloat(v, cfg.qk_scale_factor);
    if (text_obj.get("output_multiplier")) |v| cfg.output_multiplier = jsonFloat(v, cfg.output_multiplier);
    if (text_obj.get("final_logit_softcapping")) |v| cfg.final_logit_softcapping = jsonFloat(v, cfg.final_logit_softcapping);
    if (text_obj.get("rope_parameters")) |rp| {
        if (rp == .object) {
            if (rp.object.get("rope_theta")) |rt| cfg.rope_theta = jsonFloat(rt, cfg.rope_theta);
        }
    } else if (text_obj.get("rope_theta")) |rt| {
        cfg.rope_theta = jsonFloat(rt, cfg.rope_theta);
    }

    if (root.get("vision_config")) |vc| {
        if (vc == .object) {
            cfg.has_vision = true;
            if (vc.object.get("use_ij_pos_encoding")) |ij| {
                if (ij == .bool) cfg.use_ij_pos_encoding = ij.bool;
            } else {
                cfg.use_ij_pos_encoding = false;
            }
        }
    }

    // Validate exact Muse-Glimmer-30B geometry against our static Metal 4.0 schedule.
    if (cfg.hidden_size != Arch.hidden_size or
        cfg.intermediate_size != Arch.intermediate_size or
        cfg.num_layers != Arch.num_layers or
        cfg.num_heads != Arch.num_heads or
        cfg.num_kv_heads != Arch.num_kv_heads or
        cfg.head_dim != Arch.head_dim or
        cfg.vocab_size != Arch.vocab_size or
        cfg.sliding_window != Arch.sliding_window)
    {
        return error.UnsupportedGlimmerConfig;
    }

    return cfg;
}

fn jsonFloat(v: std.json.Value, fallback: f32) f32 {
    return switch (v) {
        .float => @floatCast(v.float),
        .integer => @floatFromInt(v.integer),
        else => fallback,
    };
}

test "Arch layer schedule matches 3:1 sliding/global pattern" {
    var local_count: usize = 0;
    var global_count: usize = 0;
    for (0..Arch.num_layers) |l| {
        if (Arch.isLocalLayer(l)) {
            try std.testing.expectEqual(local_count, Arch.localLayerSlot(l));
            local_count += 1;
        } else {
            try std.testing.expectEqual(global_count, Arch.globalLayerSlot(l));
            global_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, Arch.num_local_layers), local_count);
    try std.testing.expectEqual(@as(usize, Arch.num_global_layers), global_count);
    try std.testing.expectEqual(@as(?u32, 0), DFlash2Arch.tapSlotForLayer(1));
    try std.testing.expectEqual(@as(?u32, 4), DFlash2Arch.tapSlotForLayer(49));
    try std.testing.expectEqual(@as(?u32, null), DFlash2Arch.tapSlotForLayer(0));
}
