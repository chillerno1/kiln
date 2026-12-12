//! Native Metal 4.0 (NAX) `ace-music-v1-flash` backend for Kiln (`engines/audio/`).
//! Loads raw Hugging Face `.safetensors` + `tokenizer.json` directly with zero Python or GGUF conversion,
//! supporting both resident multi-tower caching and budget-constrained sequential tower handoff.
const std = @import("std");
const api = @import("backend.zig");
const wav = @import("wav.zig");
const common = @import("acemusic/common.zig");
const lm = @import("acemusic/lm.zig");
const dit = @import("acemusic/dit.zig");
const decoder = @import("acemusic/decoder.zig");

pub const id = "ace-music-v1-flash";
const checkpoint_dir = "ACE-Music-V1-Flash";

pub const components = [_][]const u8{
    "config.json",
    "lm/model.safetensors",
    "lm/tokenizer.json",
    "lm/loop/config.json",
    "lm/loop/weights.safetensors",
    "dit/config.json",
    "dit/weights.safetensors",
    "dit/tokenizer/tokenizer.json",
    "decoder/config.json",
    "decoder/weights.safetensors",
};

const defaults: api.Defaults = .{
    .seconds = 30,
    .steps = 15,
    .cfg = 1.0,
    .apg = 2.5,
};

const max_text_bytes = 16 << 10;
const lm_tokens_per_tick: usize = 16;

const Location = struct {
    dir: []const u8,
    nested: bool = false,

    fn rootAlloc(self: Location, allocator: std.mem.Allocator) ![]u8 {
        return if (self.nested)
            std.fs.path.join(allocator, &.{ self.dir, checkpoint_dir })
        else
            allocator.dupe(u8, self.dir);
    }

    fn filePath(self: Location, allocator: std.mem.Allocator, rel: []const u8) ![]u8 {
        return if (self.nested)
            std.fs.path.join(allocator, &.{ self.dir, checkpoint_dir, rel })
        else
            std.fs.path.join(allocator, &.{ self.dir, rel });
    }
};

const Resident = struct {
    allocator: std.mem.Allocator,
    model_root: []u8,
    kernels: common.Kernels,

    lm_engine: ?*lm.Engine = null,
    dit_engine: ?*dit.Engine = null,
    decoder_engine: ?*decoder.Engine = null,

    fn releaseLm(self: *Resident) void {
        if (self.lm_engine) |e| {
            e.deinit();
            self.lm_engine = null;
        }
    }

    fn releaseDit(self: *Resident) void {
        if (self.dit_engine) |e| {
            e.deinit();
            self.dit_engine = null;
        }
    }

    fn releaseDecoder(self: *Resident) void {
        if (self.decoder_engine) |e| {
            e.deinit();
            self.decoder_engine = null;
        }
    }

    fn releaseTowers(self: *Resident) void {
        self.releaseLm();
        self.releaseDit();
        self.releaseDecoder();
    }

    fn bytes(self: *const Resident) u64 {
        var total: u64 = self.model_root.len + 4096;
        if (self.lm_engine) |e| total += e.residentBytes();
        if (self.dit_engine) |e| total += e.residentBytes();
        if (self.decoder_engine) |e| total += e.residentBytes();
        return total;
    }
};

pub const Backend = struct {
    location: Location,
    missing: [components.len][]const u8 = undefined,
    missing_count: usize = 0,
    loaded: ?Resident = null,
    active: ?*Job = null,
    cache_enabled: bool = true,

    pub fn discover(allocator: std.mem.Allocator, io: std.Io, models_dir: []const u8, acemusic_dir: []const u8) !Backend {
        if (acemusic_dir.len != 0) {
            const direct = try probe(allocator, io, .{ .dir = acemusic_dir });
            if (direct.missing_count == 0) return direct;
            const nested = try probe(allocator, io, .{ .dir = acemusic_dir, .nested = true });
            return if (nested.missing_count < direct.missing_count) nested else direct;
        }
        const nested = try probe(allocator, io, .{ .dir = models_dir, .nested = true });
        if (nested.missing_count == 0) return nested;
        const direct = try probe(allocator, io, .{ .dir = models_dir });
        return if (direct.missing_count < nested.missing_count) direct else nested;
    }

    fn probe(allocator: std.mem.Allocator, io: std.Io, location: Location) !Backend {
        var self: Backend = .{ .location = location };
        for (components) |rel| {
            if (location.dir.len != 0) {
                const path = try location.filePath(allocator, rel);
                defer allocator.free(path);
                if (std.Io.Dir.cwd().statFile(io, path, .{})) |stat| {
                    if (stat.kind == .file and stat.size > 0) continue;
                } else |_| {}
            }
            self.missing[self.missing_count] = rel;
            self.missing_count += 1;
        }
        return self;
    }

    pub fn backend(self: *Backend) api.AudioBackend {
        return .{ .ptr = self, .vtable = &.{
            .describe = describe,
            .estimate = estimate,
            .load = load,
            .isLoaded = isLoaded,
            .residentBytes = residentBytes,
            .setCacheEnabled = setCacheEnabled,
            .unload = unload,
            .startJob = startJob,
        } };
    }

    fn describe(ptr: *const anyopaque) api.ModelDescriptor {
        const self: *const Backend = @ptrCast(@alignCast(ptr));
        return .{
            .id = id,
            .family = .autoregressive,
            .version = "V1-Flash",
            .sample_rate = common.sample_rate,
            .channels = common.channels,
            .max_seconds = common.max_seconds,
            .duration_semantics = .max_eos,
            .accepted_input_roles = &.{ .prompt, .lyrics },
            .supports = .{
                .lyrics = true,
                .cot = true,
                .steps = true,
                .cfg = true,
                .apg = true,
                .progress_events = true,
            },
            .defaults = defaults,
            .available = self.missing_count == 0,
            .missing_components = self.missing[0..self.missing_count],
        };
    }

    fn estimate(ptr: *const anyopaque, request: api.Request) !api.ResourceEstimate {
        const opts = try Options.init(request, describe(ptr));
        return opts.resources();
    }

    fn load(ptr: *anyopaque, ctx: api.Context) !void {
        const self: *Backend = @ptrCast(@alignCast(ptr));
        if (self.loaded != null) return;
        if (self.missing_count != 0) return error.ModelUnavailable;

        const root = try self.location.rootAlloc(ctx.allocator);
        errdefer ctx.allocator.free(root);
        const kernels = try common.Kernels.load(ctx.metal);

        self.loaded = .{
            .allocator = ctx.allocator,
            .model_root = root,
            .kernels = kernels,
        };
    }

    fn isLoaded(ptr: *const anyopaque) bool {
        const self: *const Backend = @ptrCast(@alignCast(ptr));
        return self.loaded != null;
    }

    fn residentBytes(ptr: *const anyopaque) u64 {
        const self: *const Backend = @ptrCast(@alignCast(ptr));
        const idle = if (self.loaded) |*r| r.bytes() else 0;
        return idle + if (self.active) |job| job.bytes() else 0;
    }

    fn setCacheEnabled(ptr: *anyopaque, enabled: bool) void {
        const self: *Backend = @ptrCast(@alignCast(ptr));
        std.debug.assert(self.active == null);
        self.cache_enabled = enabled;
        if (!enabled) {
            if (self.loaded) |*r| r.releaseTowers();
        }
    }

    fn unload(ptr: *anyopaque) void {
        const self: *Backend = @ptrCast(@alignCast(ptr));
        if (self.active) |job| Job.cancel(job);
        if (self.loaded) |*r| {
            r.releaseTowers();
            r.allocator.free(r.model_root);
            self.loaded = null;
        }
    }

    fn startJob(ptr: *anyopaque, ctx: api.Context, request: api.Request) !api.AudioJob {
        const self: *Backend = @ptrCast(@alignCast(ptr));
        if (self.loaded == null) return error.ModelUnavailable;
        if (self.active != null) return error.ModelBusy;

        const opts = try Options.init(request, describe(ptr));
        var seed: u64 = request.seed orelse 0;
        if (request.seed == null) {
            var rand_u32: u32 = 0;
            ctx.io.random(std.mem.asBytes(&rand_u32));
            seed = rand_u32;
        }

        const res = opts.resources();
        const keep_towers = self.cache_enabled and res.cached_peak_bytes.? <= ctx.metal.workingSetSize();
        if (!keep_towers) self.loaded.?.releaseTowers();

        const job = try ctx.allocator.create(Job);
        job.* = .{
            .owner = self,
            .keep_towers = keep_towers,
            .ctx = ctx,
            .options = opts,
            .total_units = res.estimated_units,
            .started = .now(ctx.io, .awake),
            .timings = .{
                .seed = seed,
                .sample_rate = common.sample_rate,
                .channels = common.channels,
            },
        };
        self.active = job;
        return .{ .ptr = job, .vtable = &.{
            .advance = Job.advance,
            .cancel = Job.cancel,
            .deinit = Job.deinit,
        } };
    }
};

const Options = struct {
    prompt: []const u8,
    lyrics: []const u8,
    use_abc: bool,
    seconds: f64,
    steps: u32,
    cfg: f32,
    apg_threshold: ?f32,
    music_limit: u32,

    fn init(request: api.Request, descriptor: api.ModelDescriptor) !Options {
        @setFloatMode(.strict);
        try request.validate(descriptor);
        const o = request.options;
        const prompt_trimmed = std.mem.trim(u8, request.prompt, " \t\r\n");
        if (prompt_trimmed.len == 0) return error.EmptyPrompt;
        const lyrics = std.mem.trim(u8, o.lyrics orelse "", " \t\r\n");
        if (request.prompt.len > max_text_bytes or lyrics.len > max_text_bytes) return error.PromptTooLong;
        if (!std.unicode.utf8ValidateSlice(request.prompt)) return error.InvalidPromptUtf8;
        if (!std.unicode.utf8ValidateSlice(lyrics)) return error.InvalidLyricsUtf8;

        const seconds = o.seconds orelse defaults.seconds;
        const music_limit: u32 = @intFromFloat(@floor(seconds * @as(f64, common.frame_rate)));
        if (music_limit < 2) return error.InvalidDuration;

        const steps = o.steps orelse defaults.steps.?;
        if (steps < 1 or steps > 100) return error.InvalidSteps;

        const cfg = o.cfg orelse defaults.cfg.?;
        if (!std.math.isFinite(cfg) or cfg < 1.0 or cfg > 20.0) return error.InvalidCfg;

        if (o.apg) |apg| {
            if (!std.math.isFinite(apg) or apg < 0.0 or apg > 20.0) return error.InvalidApg;
        }

        const use_abc = switch (o.cot orelse .full) {
            .off => false,
            .full, .melody => true,
        };

        return .{
            .prompt = prompt_trimmed,
            .lyrics = lyrics,
            .use_abc = use_abc,
            .seconds = seconds,
            .steps = steps,
            .cfg = cfg,
            .apg_threshold = o.apg,
            .music_limit = music_limit,
        };
    }

    fn resources(self: Options) api.ResourceEstimate {
        const idle_bytes: u64 = 1 << 20;
        const lm_weights: u64 = 3950 << 20;
        const lm_state: u64 = 410 << 20;
        const dit_weights: u64 = 5760 << 20;
        const dit_state: u64 = 268 << 20;
        const dec_weights: u64 = 380 << 20;
        const dec_state: u64 = 340 << 20;

        const frames: u64 = self.music_limit;
        const pcm_samples: u64 = frames * common.samples_per_frame * common.channels;
        const job_host_bytes: u64 = frames * 128 * @sizeOf(f32) +
            pcm_samples * (@sizeOf(f32) + @sizeOf(i16)) + (8 << 20);

        const lm_peak = lm_weights + lm_state;
        const dit_peak = dit_weights + dit_state + frames * 128 * @sizeOf(f32);
        const dec_peak = dec_weights + dec_state + job_host_bytes;

        const windows: u64 = if (frames <= common.window_frames)
            1
        else
            1 + ((frames - common.window_frames + common.window_hop_frames - 1) / common.window_hop_frames);
        const nfe_per_win: u64 = self.steps + 1;
        const plan_ticks: u64 = 12;
        const abc_ticks: u64 = if (self.use_abc) 32 else 0;
        const music_ticks: u64 = (frames + lm_tokens_per_tick - 1) / lm_tokens_per_tick;
        const dec_ticks: u64 = windows;

        return .{
            .weight_bytes = idle_bytes,
            .scratch_bytes = @max(lm_peak, @max(dit_peak, dec_peak)),
            .cached_peak_bytes = idle_bytes + lm_weights + lm_state + dit_weights + dit_state + dec_weights + dec_state + job_host_bytes,
            .estimated_units = plan_ticks + abc_ticks + music_ticks + windows * nfe_per_win + dec_ticks + 2,
        };
    }
};

const Job = struct {
    owner: *Backend,
    keep_towers: bool,
    ctx: api.Context,
    options: Options,
    stage: enum { plan, abc, music, dit, decode, wav, terminal } = .plan,

    // LM state
    user_prompt: ?[]u8 = null,
    chat_prompt: ?[]u8 = null,
    plan_text: ?[]u8 = null,
    plan_meta: lm.PlanMetadata = .{},
    plan_attempt: u32 = 0,
    plan_forced_duration: bool = false,
    lm_prefilled: bool = false,
    stage_tokens: std.ArrayList(u32) = .empty,
    music_codes: std.ArrayList(u16) = .empty,
    lm_step: u64 = 0,

    // DiT state
    dit_prepared: ?dit.PreparedCondition = null,
    win_plan: dit.WindowPlan = .{},
    cur_win: usize = 0,
    win_initialized: bool = false,
    time_grid: [102]f32 = undefined,
    dit_step: u32 = 0,
    dit_awaiting_midpoint: bool = false,
    win_noise: []f32 = &.{},
    win_state: []f32 = &.{},
    win_mid_state: []f32 = &.{},
    win_momentum: []f32 = &.{},
    win_vel_cur: []f32 = &.{},
    win_hist_times: [3]f64 = undefined,
    win_hist_vels: [3][]f32 = .{ &.{}, &.{}, &.{} },
    win_hist_len: usize = 0,
    full_latents: []f32 = &.{},
    window_latents: [64][]f32 = @splat(&.{}),

    // Decode state
    dec_win_idx: usize = 0,
    pending_l: []f32 = &.{},
    pending_r: []f32 = &.{},
    committed_samples: usize = 0,
    pcm: []f32 = &.{},

    completed_units: u64 = 0,
    total_units: u64,
    started: std.Io.Clock.Timestamp,
    timings: api.Timings,

    fn bytes(self: *const Job) u64 {
        var total: u64 = @sizeOf(Job);
        total += self.stage_tokens.capacity * @sizeOf(u32);
        total += self.music_codes.capacity * @sizeOf(u16);
        total += (self.win_noise.len + self.win_state.len + self.win_mid_state.len +
            self.win_momentum.len + self.win_vel_cur.len + self.full_latents.len +
            self.pending_l.len + self.pending_r.len + self.pcm.len) * @sizeOf(f32);
        for (self.win_hist_vels) |v| total += v.len * @sizeOf(f32);
        for (self.window_latents) |w| total += w.len * @sizeOf(f32);
        return total;
    }

    fn ensureLm(self: *Job) !*lm.Engine {
        const res = &(self.owner.loaded orelse return error.ModelUnavailable);
        if (res.lm_engine) |e| return e;
        const t0: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
        const eng = try lm.Engine.load(self.ctx.allocator, self.ctx.io, self.ctx.metal, res.model_root);
        res.lm_engine = eng;
        self.timings.tower_load_ms += api.elapsedMs(t0, self.ctx.io);
        return eng;
    }

    fn ensureDit(self: *Job) !*dit.Engine {
        const res = &(self.owner.loaded orelse return error.ModelUnavailable);
        if (res.dit_engine) |e| return e;
        const t0: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
        const eng = try dit.Engine.load(self.ctx.allocator, self.ctx.io, self.ctx.metal, res.model_root);
        res.dit_engine = eng;
        self.timings.tower_load_ms += api.elapsedMs(t0, self.ctx.io);
        return eng;
    }

    fn ensureDecoder(self: *Job) !*decoder.Engine {
        const res = &(self.owner.loaded orelse return error.ModelUnavailable);
        if (res.decoder_engine) |e| return e;
        const t0: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
        const eng = try decoder.Engine.load(self.ctx.allocator, self.ctx.io, self.ctx.metal, res.model_root);
        res.decoder_engine = eng;
        self.timings.tower_load_ms += api.elapsedMs(t0, self.ctx.io);
        return eng;
    }

    fn advance(ptr: *anyopaque, _: api.Context) !api.StepResult {
        const self: *Job = @ptrCast(@alignCast(ptr));
        if (self.stage == .terminal) return .cancelled;
        errdefer self.stop();

        const t0: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
        const active_stage = self.stage;
        switch (active_stage) {
            .plan => try self.advancePlan(),
            .abc => try self.advanceAbc(),
            .music => try self.advanceMusic(),
            .dit => try self.advanceDit(),
            .decode => try self.advanceDecode(),
            .wav => return self.finishWav(t0),
            .terminal => return .cancelled,
        }
        const dt = api.elapsedMs(t0, self.ctx.io);
        switch (active_stage) {
            .plan, .abc => self.timings.score_ms += dt,
            .music => self.timings.music_ms += dt,
            .dit => self.timings.sample_ms += dt,
            .decode => self.timings.decode_ms += dt,
            else => {},
        }
        self.timings.wall_ms = api.elapsedMs(self.started, self.ctx.io);
        self.completed_units +|= 1;
        if (self.completed_units >= self.total_units) self.total_units = self.completed_units + 1;

        return .{ .working = .{
            .stage = @tagName(active_stage),
            .completed_units = self.completed_units,
            .total_units = self.total_units,
            .timings = self.timings,
        } };
    }

    fn advancePlan(self: *Job) !void {
        const alloc = self.ctx.allocator;
        const res = &self.owner.loaded.?;
        const eng = try self.ensureLm();

        if (self.user_prompt == null) {
            self.user_prompt = try lm.prepareUserPrompt(alloc, self.options.prompt, self.options.lyrics);
        }
        if (self.chat_prompt == null) {
            self.chat_prompt = try lm.buildChatPrompt(alloc, self.user_prompt.?, self.options.use_abc);
        }

        if (!self.lm_prefilled) {
            const prompt_ids = try eng.tokenizer.encodeAlloc(alloc, self.chat_prompt.?);
            defer alloc.free(prompt_ids);
            var full_prefix: std.ArrayList(u32) = .empty;
            defer full_prefix.deinit(alloc);
            try full_prefix.appendSlice(alloc, prompt_ids);
            try full_prefix.appendSlice(alloc, self.stage_tokens.items);

            try eng.prefillAndScore(self.ctx.metal, &res.kernels, full_prefix.items, .plan, &self.timings.gpu_ms);
            self.lm_prefilled = true;
            self.lm_step = 0;
        }

        const sampling = lm.StageSampling.defaults(.plan, self.options.music_limit);
        const retry_seed = self.timings.seed +% (@as(u64, self.plan_attempt) *% lm.cot_retry_seed_stride);

        var closed = false;
        for (0..lm_tokens_per_tick) |_| {
            if (self.stage_tokens.items.len >= sampling.max_tokens) break;
            const tok = try eng.sampleNext(.plan, sampling, self.stage_tokens.items, retry_seed, self.lm_step);
            self.lm_step += 1;
            try self.stage_tokens.append(alloc, tok);
            if (tok == eng.think_end_id) {
                closed = true;
                break;
            }
            if (eng.isMusicStop(tok)) break;
            if (self.stage_tokens.items.len >= sampling.max_tokens) break;
            try eng.stepAndScore(self.ctx.metal, &res.kernels, tok, .plan, &self.timings.gpu_ms);
        }

        if (!closed and self.stage_tokens.items.len < sampling.max_tokens) return;

        const raw_plan = try eng.tokenizer.decodeAlloc(alloc, self.stage_tokens.items);
        defer alloc.free(raw_plan);

        if (closed and !self.plan_forced_duration) {
            if (try lm.givenDurationPlanPrefix(alloc, raw_plan, self.options.seconds)) |forced| {
                defer alloc.free(forced);
                const forced_ids = try eng.tokenizer.encodeAlloc(alloc, forced);
                defer alloc.free(forced_ids);
                self.stage_tokens.clearRetainingCapacity();
                try self.stage_tokens.appendSlice(alloc, forced_ids);
                self.plan_forced_duration = true;
                self.lm_prefilled = false;
                return;
            }
        }

        const parsed_meta = if (closed) lm.parseCotMetadata(alloc, raw_plan) else error.UnclosedCotPlan;
        if (parsed_meta) |meta| {
            self.plan_meta.deinit(alloc);
            self.plan_meta = meta;
            const end_pos = (std.mem.indexOf(u8, raw_plan, "</think>") orelse return error.UnclosedCotPlan) + "</think>".len;
            if (self.plan_text) |old| alloc.free(old);
            self.plan_text = try alloc.dupe(u8, raw_plan[0..end_pos]);

            self.stage_tokens.clearRetainingCapacity();
            self.lm_prefilled = false;
            self.stage = if (self.options.use_abc) .abc else .music;
            return;
        } else |err| {
            self.plan_attempt += 1;
            if (self.plan_attempt >= 5) return err;
            self.stage_tokens.clearRetainingCapacity();
            self.plan_forced_duration = false;
            self.lm_prefilled = false;
        }
    }

    fn advanceAbc(self: *Job) !void {
        const alloc = self.ctx.allocator;
        const res = &self.owner.loaded.?;
        const eng = try self.ensureLm();

        if (!self.lm_prefilled) {
            const prefix_str = try std.fmt.allocPrint(alloc, "{s}{s}\n<abc>\n", .{ self.chat_prompt.?, self.plan_text.? });
            defer alloc.free(prefix_str);
            const prefix_ids = try eng.tokenizer.encodeAlloc(alloc, prefix_str);
            defer alloc.free(prefix_ids);
            try eng.prefillAndScore(self.ctx.metal, &res.kernels, prefix_ids, .abc, &self.timings.gpu_ms);
            self.lm_prefilled = true;
            self.lm_step = 0;
        }

        const sampling = lm.StageSampling.defaults(.abc, self.options.music_limit);
        var saw_close = false;
        for (0..lm_tokens_per_tick * 2) |_| {
            if (self.stage_tokens.items.len >= sampling.max_tokens) break;
            const tok = try eng.sampleNext(.abc, sampling, self.stage_tokens.items, self.timings.seed, self.lm_step);
            self.lm_step += 1;
            try self.stage_tokens.append(alloc, tok);

            // Check tail of decoded text for `</abc>`
            const tail_slice = self.stage_tokens.items[self.stage_tokens.items.len -| 8 ..];
            const tail_txt = try eng.tokenizer.decodeAlloc(alloc, tail_slice);
            defer alloc.free(tail_txt);
            if (std.mem.indexOf(u8, tail_txt, "</abc>") != null) {
                saw_close = true;
                break;
            }
            if (self.stage_tokens.items.len >= sampling.max_tokens) break;
            try eng.stepAndScore(self.ctx.metal, &res.kernels, tok, .abc, &self.timings.gpu_ms);
        }

        if (!saw_close and self.stage_tokens.items.len < sampling.max_tokens) return;

        const full_abc = try eng.tokenizer.decodeAlloc(alloc, self.stage_tokens.items);
        defer alloc.free(full_abc);

        var next_prefix: []u8 = undefined;
        if (std.mem.indexOf(u8, full_abc, "</abc>")) |close_idx| {
            const clean_score = full_abc[0 .. close_idx + "</abc>".len];
            next_prefix = try std.fmt.allocPrint(alloc, "{s}{s}\n<abc>\n{s}\n\n", .{ self.chat_prompt.?, self.plan_text.?, clean_score });
        } else {
            const recovered = lm.completedAbcPrefix(full_abc);
            if (recovered.len > 0) {
                next_prefix = try std.fmt.allocPrint(alloc, "{s}{s}\n<abc>\n{s}\n</abc>\n\n", .{ self.chat_prompt.?, self.plan_text.?, recovered });
            } else {
                const chat_no_abc = try lm.buildChatPrompt(alloc, self.user_prompt.?, false);
                defer alloc.free(chat_no_abc);
                next_prefix = try std.fmt.allocPrint(alloc, "{s}{s}\n\n", .{ chat_no_abc, self.plan_text.? });
            }
        }
        if (self.chat_prompt) |old| alloc.free(old);
        self.chat_prompt = next_prefix; // holds complete music-stage prefix!
        if (self.plan_text) |old| {
            alloc.free(old);
            self.plan_text = null;
        }
        self.stage_tokens.clearRetainingCapacity();
        self.lm_prefilled = false;
        self.stage = .music;
    }

    fn advanceMusic(self: *Job) !void {
        const alloc = self.ctx.allocator;
        const res = &self.owner.loaded.?;
        const eng = try self.ensureLm();

        if (!self.lm_prefilled) {
            const music_prefix = if (self.plan_text) |pt|
                try std.fmt.allocPrint(alloc, "{s}{s}\n\n", .{ self.chat_prompt.?, pt })
            else
                try alloc.dupe(u8, self.chat_prompt.?);
            defer alloc.free(music_prefix);

            const prefix_ids = try eng.tokenizer.encodeAlloc(alloc, music_prefix);
            defer alloc.free(prefix_ids);
            try eng.prefillAndScore(self.ctx.metal, &res.kernels, prefix_ids, .music, &self.timings.gpu_ms);
            self.lm_prefilled = true;
            self.lm_step = 0;
        }

        const sampling = lm.StageSampling.defaults(.music, self.options.music_limit);
        const music_seed = self.timings.seed +% 1;
        var hit_stop = false;

        for (0..lm_tokens_per_tick) |_| {
            if (self.music_codes.items.len >= self.options.music_limit) break;
            const tok = try eng.sampleNext(.music, sampling, self.stage_tokens.items, music_seed, self.lm_step);
            self.lm_step += 1;
            if (eng.isMusicStop(tok)) {
                hit_stop = true;
                break;
            }
            try self.stage_tokens.append(alloc, tok);
            try self.music_codes.append(alloc, @intCast(tok - eng.music_first));
            if (self.music_codes.items.len >= self.options.music_limit) break;
            try eng.stepAndScore(self.ctx.metal, &res.kernels, tok, .music, &self.timings.gpu_ms);
        }

        if (!hit_stop and self.music_codes.items.len < self.options.music_limit) return;
        if (self.music_codes.items.len == 0) return error.EmptyMusicTokens;

        if (!self.keep_towers) res.releaseLm();

        const total_frames = self.music_codes.items.len;
        self.win_plan = dit.WindowPlan.build(total_frames, common.default_redo_frames);
        self.full_latents = try alloc.alloc(f32, total_frames * 128);
        if (self.win_plan.count > 1) {
            for (0..self.win_plan.count) |w| {
                self.window_latents[w] = try alloc.alloc(f32, self.win_plan.specs[w].frames() * 128);
            }
        }
        const max_mf = common.window_frames;
        self.win_noise = try alloc.alloc(f32, max_mf * 128);
        self.win_state = try alloc.alloc(f32, max_mf * 128);
        self.win_mid_state = try alloc.alloc(f32, max_mf * 128);
        self.win_momentum = try alloc.alloc(f32, max_mf * 128);
        self.win_vel_cur = try alloc.alloc(f32, max_mf * 128);
        for (&self.win_hist_vels) |*hv| hv.* = try alloc.alloc(f32, max_mf * 128);

        self.cur_win = 0;
        self.win_initialized = false;
        self.stage = .dit;
    }

    fn advanceDit(self: *Job) !void {
        const res = &self.owner.loaded.?;
        const eng = try self.ensureDit();

        if (self.dit_prepared == null) {
            const enc_t0: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
            const cond: dit.Condition = .{
                .caption = self.plan_meta.caption orelse self.options.prompt,
                .lyrics = self.options.lyrics,
                .duration_seconds = self.options.seconds,
                .bpm = self.plan_meta.bpm,
                .timesignature = self.plan_meta.timesignature,
                .keyscale = self.plan_meta.keyscale,
                .vocal_language = self.plan_meta.language,
            };
            self.dit_prepared = try eng.prepareCondition(
                self.ctx.metal,
                &res.kernels,
                cond,
                self.options.cfg > 1.0,
                &self.timings.gpu_ms,
            );
            const tc = std.mem.bytesAsSlice(u16, eng.io_buf.bytes()[eng.text_cond.offset..][0 .. @as(usize, self.dit_prepared.?.text_len) * 2048 * 2]);
            for (tc) |b| if (!std.math.isFinite( @import("gemm.zig").bf16Float(b) )) return error.NonFiniteDitTextCond;
            self.timings.encode_ms += api.elapsedMs(enc_t0, self.ctx.io);
            return;
        }

        const spec = self.win_plan.specs[self.cur_win];
        const mf = spec.modelFrames();
        const vec_len = mf * 128;

        if (!self.win_initialized) {
            const prep_t0: std.Io.Clock.Timestamp = .now(self.ctx.io, .awake);
            try eng.prepareWindow(
                self.ctx.metal,
                &res.kernels,
                self.music_codes.items[spec.start..spec.end],
                spec,
                self.timings.seed,
                self.win_noise[0..vec_len],
                &self.timings.gpu_ms,
            );
            @memcpy(self.win_state[0..vec_len], self.win_noise[0..vec_len]);
            @memset(self.win_momentum[0..vec_len], 0);
            dit.buildTimeGrid(self.options.steps, eng.settings.shift, self.time_grid[0 .. self.options.steps + 1]);
            self.dit_step = 0;
            self.dit_awaiting_midpoint = false;
            self.win_hist_len = 0;
            self.win_initialized = true;
            self.timings.prep_ms += api.elapsedMs(prep_t0, self.ctx.io);
            return;
        }

        const ref_slice = self.full_latents[spec.start * 128 .. (spec.start + spec.overlap) * 128];
        const t_cur = self.time_grid[self.dit_step];
        const t_next = self.time_grid[self.dit_step + 1];
        const h = t_cur - t_next;

        if (self.dit_awaiting_midpoint) {
            try eng.evaluateVelocity(
                self.ctx.metal,
                &res.kernels,
                self.dit_prepared.?,
                spec,
                self.win_mid_state[0..vec_len],
                self.win_noise[0..vec_len],
                ref_slice,
                t_cur - h * 0.5,
                0,
                self.options.steps,
                true,
                self.options.cfg,
                self.options.apg_threshold,
                self.win_momentum[0..vec_len],
                self.win_vel_cur[0..vec_len],
                &self.timings.gpu_ms,
            );
            for (0..vec_len) |i| {
                self.win_state[i] -= h * self.win_vel_cur[i];
            }
            self.dit_awaiting_midpoint = false;
            self.dit_step += 1;
        } else {
            try eng.evaluateVelocity(
                self.ctx.metal,
                &res.kernels,
                self.dit_prepared.?,
                spec,
                self.win_state[0..vec_len],
                self.win_noise[0..vec_len],
                ref_slice,
                t_cur,
                self.dit_step,
                self.options.steps,
                false,
                self.options.cfg,
                self.options.apg_threshold,
                self.win_momentum[0..vec_len],
                self.win_vel_cur[0..vec_len],
                &self.timings.gpu_ms,
            );

            // Push `(t_cur, win_vel_cur)` to front of 3-entry AB3 history (`history = [(current, value), *history[:2]]`).
            const new_hist_len = @min(self.win_hist_len + 1, 3);
            if (new_hist_len >= 3) {
                self.win_hist_times[2] = self.win_hist_times[1];
                self.win_hist_times[1] = self.win_hist_times[0];
                const recycled = self.win_hist_vels[2];
                self.win_hist_vels[2] = self.win_hist_vels[1];
                self.win_hist_vels[1] = self.win_hist_vels[0];
                self.win_hist_vels[0] = recycled;
            } else if (new_hist_len == 2) {
                self.win_hist_times[1] = self.win_hist_times[0];
                const recycled = self.win_hist_vels[1];
                self.win_hist_vels[1] = self.win_hist_vels[0];
                self.win_hist_vels[0] = recycled;
            }
            self.win_hist_times[0] = t_cur;
            @memcpy(self.win_hist_vels[0][0..vec_len], self.win_vel_cur[0..vec_len]);
            self.win_hist_len = new_hist_len;

            if (self.dit_step == 0) {
                const half_h = h * 0.5;
                for (0..vec_len) |i| {
                    self.win_mid_state[i] = self.win_state[i] - half_h * self.win_vel_cur[i];
                }
                self.dit_awaiting_midpoint = true;
                return;
            }

            var w_ab: [3]f64 = .{ 0, 0, 0 };
            dit.abWeights(self.win_hist_times[0..self.win_hist_len], t_cur, t_next, &w_ab);
            const w0: f32 = @floatCast(w_ab[0]);
            const w1: f32 = @floatCast(w_ab[1]);
            const w2: f32 = @floatCast(w_ab[2]);

            if (self.win_hist_len == 2) {
                const v0 = self.win_hist_vels[0];
                const v1 = self.win_hist_vels[1];
                for (0..vec_len) |i| {
                    self.win_state[i] -= h * (w0 * v0[i] + w1 * v1[i]);
                }
            } else {
                const v0 = self.win_hist_vels[0];
                const v1 = self.win_hist_vels[1];
                const v2 = self.win_hist_vels[2];
                for (0..vec_len) |i| {
                    self.win_state[i] -= h * (w0 * v0[i] + w1 * v1[i] + w2 * v2[i]);
                }
            }
            self.dit_step += 1;
        }

        if (self.dit_step < self.options.steps) return;

        // Window complete: splice locked/redo overlap into `win_out` and update `full_latents`.
        const win_frames = spec.frames();
        const tmp_win = if (self.win_plan.count > 1)
            self.window_latents[self.cur_win]
        else
            try self.ctx.allocator.alloc(f32, win_frames * 128);
        defer if (self.win_plan.count == 1) self.ctx.allocator.free(tmp_win);

        dit.Engine.finalizeWindowLatent(spec, self.win_state[0..vec_len], ref_slice, tmp_win);
        for (tmp_win) |v| if (!std.math.isFinite(v)) return error.NonFiniteDitLatent;
        @memcpy(self.full_latents[spec.start * 128 .. spec.end * 128], tmp_win);

        self.cur_win += 1;
        self.win_initialized = false;
        if (self.cur_win < self.win_plan.count) return;

        if (!self.keep_towers) res.releaseDit();

        const total_pcm_frames = self.music_codes.items.len * common.samples_per_frame;
        self.pcm = try self.ctx.allocator.alloc(f32, 2 * total_pcm_frames);
        if (self.win_plan.count > 1) {
            const max_overlap_pcm = common.window_context_frames * common.samples_per_frame;
            self.pending_l = try self.ctx.allocator.alloc(f32, max_overlap_pcm);
            self.pending_r = try self.ctx.allocator.alloc(f32, max_overlap_pcm);
        }
        self.dec_win_idx = 0;
        self.committed_samples = 0;
        self.stage = .decode;
    }

    fn advanceDecode(self: *Job) !void {
        const alloc = self.ctx.allocator;
        const res = &self.owner.loaded.?;
        const eng = try self.ensureDecoder();
        const total_pcm_frames = self.music_codes.items.len * common.samples_per_frame;
        const dst_l = self.pcm[0..total_pcm_frames];
        const dst_r = self.pcm[total_pcm_frames .. 2 * total_pcm_frames];

        if (self.win_plan.count == 1) {
            const decoded = try eng.decodeLatentAlloc(
                alloc,
                self.ctx.metal,
                &res.kernels,
                self.full_latents,
                self.music_codes.items.len,
                0,
                &self.timings.gpu_ms,
            );
            defer alloc.free(decoded);
            @memcpy(self.pcm, decoded);
            self.committed_samples = total_pcm_frames;
            if (!self.keep_towers) res.releaseDecoder();
            self.stage = .wav;
            return;
        }

        // Multi-window decode + `Timeline` linear crossfade (`timeline.py` lines 89-107).
        const spec = self.win_plan.specs[self.dec_win_idx];
        const win_lat = self.window_latents[self.dec_win_idx];
        const pcm_start = self.committed_samples - spec.start * common.samples_per_frame;
        const win_pcm = try eng.decodeLatentAlloc(
            alloc,
            self.ctx.metal,
            &res.kernels,
            win_lat,
            spec.frames(),
            pcm_start,
            &self.timings.gpu_ms,
        );
        defer alloc.free(win_pcm);

        const cont_len = win_pcm.len / 2;
        const cont_l = win_pcm[0..cont_len];
        const cont_r = win_pcm[cont_len .. 2 * cont_len];

        const prev_pending: usize = if (self.dec_win_idx == 0) 0 else common.window_context_frames * common.samples_per_frame;
        const fade = @min(prev_pending, cont_len);
        if (fade > 0) {
            const denom: f32 = if (fade > 1) @floatFromInt(fade - 1) else 1.0;
            for (0..fade) |i| {
                const w: f32 = if (fade > 1) @as(f32, @floatFromInt(i)) / denom else 1.0;
                const omw = 1.0 - w;
                cont_l[i] = omw * self.pending_l[i] + w * cont_l[i];
                cont_r[i] = omw * self.pending_r[i] + w * cont_r[i];
            }
        }

        const stable_end = (if (spec.final) spec.end else (spec.end -| common.window_context_frames)) * common.samples_per_frame;
        const publish = @min(cont_len, stable_end -| self.committed_samples);
        @memcpy(dst_l[self.committed_samples .. self.committed_samples + publish], cont_l[0..publish]);
        @memcpy(dst_r[self.committed_samples .. self.committed_samples + publish], cont_r[0..publish]);
        self.committed_samples += publish;

        const rem = cont_len - publish;
        if (rem > 0) {
            @memcpy(self.pending_l[0..rem], cont_l[publish..cont_len]);
            @memcpy(self.pending_r[0..rem], cont_r[publish..cont_len]);
        }

        self.dec_win_idx += 1;
        if (self.dec_win_idx < self.win_plan.count) return;

        if (!self.keep_towers) res.releaseDecoder();
        self.stage = .wav;
    }

    fn finishWav(self: *Job, t0: std.Io.Clock.Timestamp) !api.StepResult {
        const frames = self.committed_samples;
        const wav_bytes = try wav.encodeWavBytes(self.ctx.allocator, self.pcm, .{
            .sample_rate = common.sample_rate,
            .channels = common.channels,
        });
        errdefer self.ctx.allocator.free(wav_bytes);

        self.timings.wav_ms = api.elapsedMs(t0, self.ctx.io);
        self.timings.wall_ms = api.elapsedMs(self.started, self.ctx.io);
        self.timings.frames = frames;
        const audio_seconds = @as(f64, @floatFromInt(frames)) / @as(f64, common.sample_rate);
        self.timings.realtime_x = if (self.timings.wall_ms > 0) (audio_seconds * 1000.0) / self.timings.wall_ms else 0;
        self.completed_units +|= 1;
        const done_units = self.completed_units;
        self.stop();

        return .{ .completed = .{
            .wav = wav_bytes,
            .timings = self.timings,
            .completed_units = done_units,
            .final_stage = "wav",
        } };
    }

    fn stop(self: *Job) void {
        const alloc = self.ctx.allocator;
        if (self.user_prompt) |s| alloc.free(s);
        if (self.chat_prompt) |s| alloc.free(s);
        if (self.plan_text) |s| alloc.free(s);
        self.user_prompt = null;
        self.chat_prompt = null;
        self.plan_text = null;
        self.plan_meta.deinit(alloc);

        self.stage_tokens.deinit(alloc);
        self.stage_tokens = .empty;
        self.music_codes.deinit(alloc);
        self.music_codes = .empty;

        if (self.win_noise.len > 0) alloc.free(self.win_noise);
        if (self.win_state.len > 0) alloc.free(self.win_state);
        if (self.win_mid_state.len > 0) alloc.free(self.win_mid_state);
        if (self.win_momentum.len > 0) alloc.free(self.win_momentum);
        if (self.win_vel_cur.len > 0) alloc.free(self.win_vel_cur);
        self.win_noise = &.{};
        self.win_state = &.{};
        self.win_mid_state = &.{};
        self.win_momentum = &.{};
        self.win_vel_cur = &.{};

        for (&self.win_hist_vels) |*hv| {
            if (hv.len > 0) alloc.free(hv.*);
            hv.* = &.{};
        }
        for (&self.window_latents) |*wl| {
            if (wl.len > 0) alloc.free(wl.*);
            wl.* = &.{};
        }
        if (self.full_latents.len > 0) alloc.free(self.full_latents);
        if (self.pending_l.len > 0) alloc.free(self.pending_l);
        if (self.pending_r.len > 0) alloc.free(self.pending_r);
        if (self.pcm.len > 0) alloc.free(self.pcm);
        self.full_latents = &.{};
        self.pending_l = &.{};
        self.pending_r = &.{};
        self.pcm = &.{};

        if (!self.keep_towers) {
            if (self.owner.loaded) |*r| r.releaseTowers();
        }
        if (self.owner.active == self) self.owner.active = null;
        self.stage = .terminal;
    }

    fn cancel(ptr: *anyopaque) void {
        const self: *Job = @ptrCast(@alignCast(ptr));
        self.stop();
    }

    fn deinit(ptr: *anyopaque) void {
        const self: *Job = @ptrCast(@alignCast(ptr));
        self.stop();
        self.ctx.allocator.destroy(self);
    }
};
