//! Unified zero-dependency HTTP/1.1 multi-modal server for kiln.
//! Exposes `/health`, `/v1/status`, `/v1/models`, OpenAI `/v1/chat/completions`,
//! and artifact job execution `/v1/jobs` over a single serialized GPU-owner mutex
//! and global UMA `ResidencyManager`.
const std = @import("std");
const eng = @import("engine.zig");
const residency_mod = @import("residency.zig");
const MetalCtx = @import("../metal/metal.zig").MetalCtx;

const net = std.Io.net;
const Request = std.http.Server.Request;

pub const max_request_body_bytes: usize = 32 << 20;

pub const Daemon = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    metal: MetalCtx,
    residency: *residency_mod.ResidencyManager,
    gpu_mutex: std.Io.Mutex = .init,

    pub fn serve(self: *Daemon, address: net.IpAddress) !void {
        var listener = try address.listen(self.io, .{ .reuse_address = true });
        defer listener.deinit(self.io);
        std.debug.print(
            "kiln listening on {f} ({s}, budget {d:.2} GiB)\n",
            .{
                listener.socket.address,
                self.metal.deviceName(),
                @as(f64, @floatFromInt(self.residency.budget_bytes)) / (1 << 30),
            },
        );
        while (true) {
            const stream = listener.accept(self.io) catch |err| switch (err) {
                error.ConnectionAborted => continue,
                else => return err,
            };
            self.handleConnection(stream);
        }
    }

    pub fn handleConnection(self: *Daemon, stream: net.Stream) void {
        defer stream.close(self.io);
        var read_buf: [16 << 10]u8 = undefined;
        var write_buf: [8 << 10]u8 = undefined;
        var reader = stream.reader(self.io, &read_buf);
        var writer = stream.writer(self.io, &write_buf);
        var http = std.http.Server.init(&reader.interface, &writer.interface);
        var request = http.receiveHead() catch return;
        self.route(&request) catch |err| {
            std.debug.print("kiln http error: {s}\n", .{@errorName(err)});
        };
    }

    fn route(self: *Daemon, request: *Request) !void {
        var split = std.mem.splitScalar(u8, request.head.target, '?');
        const path = split.first();

        if (request.head.method == .GET) {
            if (std.mem.eql(u8, path, "/health")) {
                return respondJson(self.allocator, request, .ok, .{
                    .status = "ok",
                    .engine = "kiln",
                    .version = "0.1.0",
                });
            }
            if (std.mem.eql(u8, path, "/v1/models")) {
                self.gpu_mutex.lockUncancelable(self.io);
                defer self.gpu_mutex.unlock(self.io);
                var list: [residency_mod.max_engines]eng.EngineDescriptor = undefined;
                return respondJson(self.allocator, request, .ok, .{
                    .object = "list",
                    .data = self.residency.describeAll(&list),
                });
            }
            if (std.mem.eql(u8, path, "/v1/status")) {
                self.gpu_mutex.lockUncancelable(self.io);
                defer self.gpu_mutex.unlock(self.io);
                var residents: [residency_mod.max_engines]residency_mod.ResidencySnapshot = undefined;
                return respondJson(self.allocator, request, .ok, .{
                    .device = self.metal.deviceName(),
                    .recommended_working_set_bytes = self.metal.workingSetSize(),
                    .memory_budget_bytes = self.residency.budget_bytes,
                    .resident_bytes = self.residency.totalResidentBytes(),
                    .resident_models = self.residency.snapshotResidency(&residents),
                });
            }
            return respondJson(self.allocator, request, .not_found, .{ .@"error" = "NotFound" });
        }

        if (request.head.method == .POST) {
            if (std.mem.eql(u8, path, "/v1/chat/completions")) {
                return self.handleChat(request);
            }
            if (std.mem.eql(u8, path, "/v1/jobs")) {
                return self.handleSyncJob(request);
            }
            return respondJson(self.allocator, request, .not_found, .{ .@"error" = "NotFound" });
        }

        return respondJson(self.allocator, request, .method_not_allowed, .{ .@"error" = "MethodNotAllowed" });
    }

    fn handleChat(self: *Daemon, request: *Request) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const body = try readBody(arena.allocator(), request);

        const ParsedReq = struct {
            model: []const u8,
            messages: []const eng.ChatMessage,
            max_tokens: u32 = 256,
            temperature: f32 = 0.0,
            top_p: f32 = 1.0,
        };
        const parsed = std.json.parseFromSliceLeaky(ParsedReq, arena.allocator(), body, .{
            .ignore_unknown_fields = true,
        }) catch return respondJson(self.allocator, request, .bad_request, .{ .@"error" = "InvalidJson" });

        const chat_req: eng.ChatRequest = .{
            .model = parsed.model,
            .messages = parsed.messages,
            .max_tokens = parsed.max_tokens,
            .temperature = parsed.temperature,
            .top_p = parsed.top_p,
        };

        self.gpu_mutex.lockUncancelable(self.io);
        defer self.gpu_mutex.unlock(self.io);

        const idx = self.residency.findIndex(chat_req.model) orelse
            return respondJson(self.allocator, request, .not_found, .{ .@"error" = "UnknownModel" });
        const entry = self.residency.entries[idx].engine;
        const stream_eng = switch (entry) {
            .stream => |s| s,
            .job => return respondJson(self.allocator, request, .bad_request, .{ .@"error" = "ModelRequiresJobEndpoint" }),
        };

        const est = try stream_eng.estimate(chat_req);
        const ctx: eng.RuntimeContext = .{ .metal = self.metal, .allocator = self.allocator, .io = self.io };
        _ = try self.residency.acquire(idx, ctx, est);
        defer self.residency.release(idx);

        var out_text: std.ArrayList(u8) = .empty;
        const Accum = struct {
            alloc: std.mem.Allocator,
            buf: *std.ArrayList(u8),
            fn onText(raw: *anyopaque, chunk: []const u8) !bool {
                const acc: *@This() = @ptrCast(@alignCast(raw));
                try acc.buf.appendSlice(acc.alloc, chunk);
                return true;
            }
        };
        var accum: Accum = .{ .alloc = arena.allocator(), .buf = &out_text };
        const stats = try stream_eng.generate(ctx, chat_req, .{
            .ctx = &accum,
            .on_text_fn = Accum.onText,
        });

        return respondJson(self.allocator, request, .ok, .{
            .object = "chat.completion",
            .model = chat_req.model,
            .choices = &.{.{
                .index = 0,
                .message = .{ .role = "assistant", .content = out_text.items },
                .finish_reason = "stop",
            }},
            .usage = .{
                .prompt_tokens = stats.prompt_tokens,
                .completion_tokens = stats.completion_tokens,
                .total_tokens = stats.prompt_tokens + stats.completion_tokens,
            },
        });
    }

    fn handleSyncJob(self: *Daemon, request: *Request) !void {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();
        const body = try readBody(arena.allocator(), request);

        const ParsedJob = struct {
            model: []const u8,
            prompt: []const u8,
            seed: ?u64 = null,
            steps: ?u32 = null,
        };
        const parsed = std.json.parseFromSliceLeaky(ParsedJob, arena.allocator(), body, .{
            .ignore_unknown_fields = true,
        }) catch return respondJson(self.allocator, request, .bad_request, .{ .@"error" = "InvalidJson" });

        const job_req: eng.JobRequest = .{
            .model = parsed.model,
            .prompt = parsed.prompt,
            .seed = parsed.seed,
            .steps = parsed.steps,
        };

        self.gpu_mutex.lockUncancelable(self.io);
        defer self.gpu_mutex.unlock(self.io);

        const idx = self.residency.findIndex(job_req.model) orelse
            return respondJson(self.allocator, request, .not_found, .{ .@"error" = "UnknownModel" });
        const entry = self.residency.entries[idx].engine;
        const job_backend = switch (entry) {
            .job => |j| j,
            .stream => return respondJson(self.allocator, request, .bad_request, .{ .@"error" = "ModelRequiresChatEndpoint" }),
        };

        const est = try job_backend.estimate(job_req);
        const ctx: eng.RuntimeContext = .{ .metal = self.metal, .allocator = self.allocator, .io = self.io };
        _ = try self.residency.acquire(idx, ctx, est);
        defer self.residency.release(idx);

        const job = try job_backend.startJob(ctx, job_req);
        defer job.deinit();

        while (true) {
            switch (try job.advance(ctx)) {
                .working => continue,
                .cancelled => return respondJson(self.allocator, request, .conflict, .{ .@"error" = "Cancelled" }),
                .completed => |artifact| {
                    defer self.allocator.free(artifact.bytes);
                    return request.respond(artifact.bytes, .{
                        .status = .ok,
                        .extra_headers = &.{
                            .{ .name = "content-type", .value = artifact.mime_type },
                        },
                    });
                },
            }
        }
    }
};

fn readBody(allocator: std.mem.Allocator, request: *Request) ![]const u8 {
    var transfer_buf: [8192]u8 = undefined;
    const body_reader = request.readerExpectContinue(&transfer_buf) catch return error.ReadFailed;
    return body_reader.allocRemaining(allocator, .limited(max_request_body_bytes));
}

fn respondJson(allocator: std.mem.Allocator, request: *Request, status: std.http.Status, payload: anytype) !void {
    var out: std.Io.Writer.Allocating = .init(allocator);
    defer out.deinit();
    try std.json.Stringify.value(payload, .{}, &out.writer);
    try out.writer.writeByte('\n');
    try request.respond(out.written(), .{
        .status = status,
        .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
        },
    });
}
