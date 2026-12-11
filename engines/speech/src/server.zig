//! HTTP/1.1 + SSE Speech & Diarization Server (`engines/speech`).
//! Exposes:
//!   - `POST /v1/speech/jobs` (`?sync=true` direct response, or `202 Accepted` async job)
//!   - `GET  /v1/speech/jobs/<id>` (status), `/events` (SSE), `/result` (transcript), `DELETE` (cancel)
//!   - `POST /v1/audio/transcriptions` (OpenAI-compatible `multipart/form-data` + zero-copy JSON `file_path`)
//!   - `GET  /v1/speech/status`, `GET /v1/models`, `GET /health`
//! Supports multi-GB `.mp4`/`.mov` video streams by spooling large bodies directly to disk for `AVAssetReader`
//! instead of buffering multi-gigabyte video payloads in heap memory.
const std = @import("std");
const pipeline_mod = @import("pipeline.zig");
const models = @import("models.zig");
const SpeechPipeline = pipeline_mod.SpeechPipeline;
const ResponseFormat = pipeline_mod.ResponseFormat;

pub const JobStatus = enum {
    queued,
    running,
    completed,
    failed,
    cancelled,
};

pub const JobRecord = struct {
    id: [24]u8,
    id_len: usize,
    status: JobStatus = .queued,
    stage: []const u8 = "queued",
    format: ResponseFormat = .diarized_json,
    result_bytes: ?[]u8 = null,
    error_msg: ?[]u8 = null,
    speakers: u32 = 0,
    duration_seconds: f64 = 0,
    total_gpu_ms: f64 = 0,
    total_wall_ms: f64 = 0,

    pub fn idSlice(self: *const JobRecord) []const u8 {
        return self.id[0..self.id_len];
    }

    pub fn deinit(self: *JobRecord, allocator: std.mem.Allocator) void {
        if (self.result_bytes) |b| allocator.free(b);
        if (self.error_msg) |e| allocator.free(e);
        self.* = undefined;
    }
};

pub const max_jobs: usize = 64;

pub const SpeechServer = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    pipeline: *SpeechPipeline,
    jobs_mutex: std.Io.Mutex = .init,
    next_job_seq: u64 = 1,
    jobs: [max_jobs]?JobRecord = @splat(null),

    pub fn init(allocator: std.mem.Allocator, io: std.Io, pipeline: *SpeechPipeline) SpeechServer {
        return .{
            .allocator = allocator,
            .io = io,
            .pipeline = pipeline,
        };
    }

    pub fn deinit(self: *SpeechServer) void {
        self.jobs_mutex.lockUncancelable(self.io);
        defer self.jobs_mutex.unlock(self.io);
        for (&self.jobs) |*slot| {
            if (slot.*) |*rec| {
                rec.deinit(self.allocator);
                slot.* = null;
            }
        }
    }

    /// Dedicated-port listener (`kiln speech serve`), streaming arbitrarily large video uploads safely.
    pub fn serveDedicated(self: *SpeechServer, host: []const u8, port: u16) !void {
        const addr = try std.Io.net.IpAddress.parse(host, port);
        var listener = try addr.listen(self.io, .{ .reuse_address = true });
        defer listener.deinit(self.io);

        std.debug.print("kiln speech server listening on {f}\n", .{listener.socket.address});
        while (true) {
            const stream = listener.accept(self.io) catch |err| switch (err) {
                error.ConnectionAborted => continue,
                else => return err,
            };
            const t = std.Thread.spawn(.{}, handleDedicatedConn, .{ self, stream }) catch {
                stream.close(self.io);
                continue;
            };
            t.detach();
        }
    }

    fn handleDedicatedConn(self: *SpeechServer, stream: std.Io.net.Stream) void {
        defer stream.close(self.io);
        self.handleSocket(stream.socket.handle, null);
    }

    /// Entry point usable both from `serveDedicated` (`pre_read == null`) and `engines/gateway.zig`
    /// (`pre_read` holds already-received initial bytes from the socket, allowing multi-GB `.mp4`
    /// uploads to stream straight to an unlinked temp file without a 96 MiB memory cap!).
    pub fn handleSocket(self: *SpeechServer, fd: std.c.fd_t, pre_read: ?[]const u8) void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        var head_buf: std.ArrayList(u8) = .empty;
        if (pre_read) |pr| {
            head_buf.appendSlice(aa, pr) catch return;
        }

        var tmp: [16384]u8 = undefined;
        var header_end: ?usize = findHeaderEnd(head_buf.items);
        while (header_end == null) {
            if (head_buf.items.len > (64 << 10)) {
                writeResponse(fd, 431, "Request Header Fields Too Large", "application/json", "{\"error\":\"HeadersTooLarge\"}\n");
                return;
            }
            const n = std.c.recv(fd, &tmp, tmp.len, 0);
            if (n <= 0) return;
            head_buf.appendSlice(aa, tmp[0..@intCast(n)]) catch return;
            header_end = findHeaderEnd(head_buf.items);
        }

        const he = header_end.?;
        const headers_raw = head_buf.items[0 .. he - 4];
        const content_len = parseHeaderUsize(headers_raw, "Content-Length");
        const content_type = parseHeaderValue(headers_raw, "Content-Type") orelse "";
        if (parseHeaderValue(headers_raw, "Expect")) |exp| {
            if (std.ascii.eqlIgnoreCase(exp, "100-continue")) {
                const cont = "HTTP/1.1 100 Continue\r\n\r\n";
                _ = std.c.write(fd, cont.ptr, cont.len);
            }
        }

        const line_end = std.mem.indexOf(u8, headers_raw, "\r\n") orelse headers_raw.len;
        var req_parts = std.mem.tokenizeScalar(u8, headers_raw[0..line_end], ' ');
        const method = req_parts.next() orelse return;
        const full_target = req_parts.next() orelse return;
        const q_pos = std.mem.indexOfScalar(u8, full_target, '?');
        const path = if (q_pos) |q| full_target[0..q] else full_target;
        const query = if (q_pos) |q| full_target[q + 1 ..] else "";

        // If body exceeds 16 MiB (e.g. a 500 MB - 4 GB `.mp4` video upload) and is raw binary (`application/octet-stream` / `video/*` / `audio/*`),
        // stream straight to disk without allocating `content_len` in RAM!
        const is_raw_media_upload = content_len > 0 and
            !std.ascii.startsWithIgnoreCase(content_type, "application/json") and
            !std.ascii.startsWithIgnoreCase(content_type, "multipart/form-data");

        if (is_raw_media_upload and (std.mem.eql(u8, path, "/v1/speech/jobs") or std.mem.eql(u8, path, "/v1/audio/transcriptions"))) {
            const spooled_path = self.spoolSocketBodyToTempFile(aa, fd, head_buf.items[he..], content_len, ".m4a") catch {
                writeResponse(fd, 500, "Internal Server Error", "application/json", "{\"error\":\"UploadSpoolFailed\"}\n");
                return;
            };
            defer std.Io.Dir.cwd().deleteFile(self.io, spooled_path) catch {};

            const req = parseQueryTranscribeRequest(query, spooled_path, self.pipeline);
            self.executeTranscribeHttp(fd, path, query, req);
            return;
        }

        // For JSON or multipart requests, read up to `content_len` (multipart videos up to 4 GiB stream their file payload to temp disk below).
        if (content_len > (2048 << 20)) {
            writeResponse(fd, 413, "Payload Too Large", "application/json", "{\"error\":\"PayloadExceeds2GiBLimit\"}\n");
            return;
        }

        while (head_buf.items.len < he + content_len) {
            const want = @min(tmp.len, (he + content_len) - head_buf.items.len);
            const n = std.c.recv(fd, &tmp, want, 0);
            if (n <= 0) return;
            head_buf.appendSlice(aa, tmp[0..@intCast(n)]) catch {
                writeResponse(fd, 413, "Payload Too Large", "application/json", "{\"error\":\"OutOfMemory\"}\n");
                return;
            };
        }
        const body = head_buf.items[he .. he + content_len];
        self.dispatchPreRead(aa, fd, method, path, query, content_type, body);
    }

    pub fn dispatchPreRead(
        self: *SpeechServer,
        aa: std.mem.Allocator,
        fd: std.c.fd_t,
        method: []const u8,
        path: []const u8,
        query: []const u8,
        content_type: []const u8,
        body: []const u8,
    ) void {
        if (std.mem.eql(u8, method, "GET")) {
            if (std.mem.eql(u8, path, "/health")) {
                writeResponse(fd, 200, "OK", "application/json", "{\"status\":\"ok\",\"engine\":\"kiln-speech\",\"version\":\"0.1.0\"}\n");
                return;
            }
            if (std.mem.eql(u8, path, "/v1/speech/status") or std.mem.eql(u8, path, "/v1/models")) {
                var out: std.Io.Writer.Allocating = .init(aa);
                self.writeStatusJson(&out.writer) catch return;
                writeResponse(fd, 200, "OK", "application/json", out.written());
                return;
            }
            if (std.mem.startsWith(u8, path, "/v1/speech/jobs/")) {
                const rest = path["/v1/speech/jobs/".len..];
                self.handleGetJob(aa, fd, rest);
                return;
            }
        }

        if (std.mem.eql(u8, method, "DELETE") and std.mem.startsWith(u8, path, "/v1/speech/jobs/")) {
            const job_id = path["/v1/speech/jobs/".len..];
            self.handleCancelJob(fd, job_id);
            return;
        }

        if (std.mem.eql(u8, method, "POST") and
            (std.mem.eql(u8, path, "/v1/speech/jobs") or std.mem.eql(u8, path, "/v1/audio/transcriptions")))
        {
            var temp_media_to_clean: ?[]const u8 = null;
            defer if (temp_media_to_clean) |tp| {
                std.Io.Dir.cwd().deleteFile(self.io, tp) catch {};
            };

            const req = if (std.ascii.startsWithIgnoreCase(content_type, "multipart/form-data"))
                self.parseMultipartRequest(aa, content_type, body, &temp_media_to_clean) catch |err| {
                    var ebuf: [256]u8 = undefined;
                    const msg = std.fmt.bufPrint(&ebuf, "{{\"error\":\"{s}\"}}\n", .{@errorName(err)}) catch "{\"error\":\"BadMultipart\"}\n";
                    writeResponse(fd, 400, "Bad Request", "application/json", msg);
                    return;
                }
            else
                self.parseJsonRequest(aa, query, body) catch |err| {
                    var ebuf: [256]u8 = undefined;
                    const msg = std.fmt.bufPrint(&ebuf, "{{\"error\":\"{s}\"}}\n", .{@errorName(err)}) catch "{\"error\":\"BadJson\"}\n";
                    writeResponse(fd, 400, "Bad Request", "application/json", msg);
                    return;
                };

            // Note: If `temp_media_to_clean` is set and async mode was requested, execute synchronously before temp unlink
            // or force sync when `path == /v1/audio/transcriptions`.
            const force_sync = std.mem.eql(u8, path, "/v1/audio/transcriptions") or (temp_media_to_clean != null) or (req.wav_bytes != null);
            const eff_query = if (force_sync and !queryHasSync(query)) "sync=true" else query;
            self.executeTranscribeHttp(fd, path, eff_query, req);
            return;
        }

        writeResponse(fd, 404, "Not Found", "application/json", "{\"error\":\"UnknownSpeechRoute\"}\n");
    }

    fn executeTranscribeHttp(
        self: *SpeechServer,
        fd: std.c.fd_t,
        path: []const u8,
        query: []const u8,
        req: pipeline_mod.TranscribeRequest,
    ) void {
        if (!self.pipeline.isModelAvailable(req.model)) {
            writeResponse(
                fd,
                409,
                "Conflict",
                "application/json",
                "{\"error\":\"SpeechCheckpointNotConfigured\",\"hint\":\"Pass --speech-models-dir with parakeet-tdt-0.6b-v3 or whisper-large-v3-turbo, or use model=kiln-speech-probe\"}\n",
            );
            return;
        }

        const is_sync = std.mem.eql(u8, path, "/v1/audio/transcriptions") or queryHasSync(query);
        if (is_sync) {
            var artifact = self.pipeline.transcribe(req) catch |err| {
                var ebuf: [256]u8 = undefined;
                const msg = std.fmt.bufPrint(&ebuf, "{{\"error\":\"{s}\"}}\n", .{@errorName(err)}) catch "{\"error\":\"TranscribeFailed\"}\n";
                writeResponse(fd, 422, "Unprocessable Entity", "application/json", msg);
                return;
            };
            defer artifact.deinit(self.allocator);

            const payload = artifact.formatResponse(self.allocator, req.response_format) catch {
                writeResponse(fd, 500, "Internal Server Error", "application/json", "{\"error\":\"FormatFailed\"}\n");
                return;
            };
            defer self.allocator.free(payload);

            writeResponse(fd, 200, "OK", req.response_format.mimeType(), payload);
            return;
        }

        // Async `202 Accepted` job submission (`POST /v1/speech/jobs` with durable local `file_path`).
        const fp = req.file_path orelse {
            writeResponse(fd, 400, "Bad Request", "application/json", "{\"error\":\"AsyncJobsRequireFilePath\"}\n");
            return;
        };
        const owned_fp = self.allocator.dupe(u8, fp) catch return;

        self.jobs_mutex.lockUncancelable(self.io);
        const seq = self.next_job_seq;
        self.next_job_seq += 1;
        const slot_idx = @as(usize, @intCast(seq % max_jobs));
        if (self.jobs[slot_idx]) |*old| old.deinit(self.allocator);

        var rec: JobRecord = .{
            .id = @splat(0),
            .id_len = 0,
            .status = .queued,
            .stage = "queued",
            .format = req.response_format,
        };
        const id_str = std.fmt.bufPrint(&rec.id, "spjob-{d:0>6}", .{seq}) catch unreachable;
        rec.id_len = id_str.len;
        self.jobs[slot_idx] = rec;
        self.jobs_mutex.unlock(self.io);

        var async_req = req;
        async_req.file_path = owned_fp;
        const worker = std.Thread.spawn(.{}, runAsyncJobThread, .{ self, slot_idx, seq, async_req, owned_fp }) catch {
            self.allocator.free(owned_fp);
            writeResponse(fd, 503, "Service Unavailable", "application/json", "{\"error\":\"WorkerSpawnFailed\"}\n");
            return;
        };
        worker.detach();

        var resp_buf: [512]u8 = undefined;
        const resp = std.fmt.bufPrint(
            &resp_buf,
            "{{\"job_id\":\"{s}\",\"status\":\"queued\",\"status_url\":\"/v1/speech/jobs/{s}\",\"events_url\":\"/v1/speech/jobs/{s}/events\",\"result_url\":\"/v1/speech/jobs/{s}/result\"}}\n",
            .{ id_str, id_str, id_str, id_str },
        ) catch return;
        writeResponse(fd, 202, "Accepted", "application/json", resp);
    }

    fn runAsyncJobThread(
        self: *SpeechServer,
        slot_idx: usize,
        seq: u64,
        req: pipeline_mod.TranscribeRequest,
        owned_fp: []u8,
    ) void {
        defer self.allocator.free(owned_fp);

        var expected_id_buf: [24]u8 = undefined;
        const expected_id = std.fmt.bufPrint(&expected_id_buf, "spjob-{d:0>6}", .{seq}) catch return;

        self.jobs_mutex.lockUncancelable(self.io);
        if (self.jobs[slot_idx]) |*rec| {
            if (!std.mem.eql(u8, rec.idSlice(), expected_id) or rec.status == .cancelled) {
                self.jobs_mutex.unlock(self.io);
                return;
            }
            rec.status = .running;
            rec.stage = "transcribing";
        }
        self.jobs_mutex.unlock(self.io);

        var art = self.pipeline.transcribe(req) catch |err| {
            const emsg = self.allocator.dupe(u8, @errorName(err)) catch null;
            self.jobs_mutex.lockUncancelable(self.io);
            defer self.jobs_mutex.unlock(self.io);
            if (self.jobs[slot_idx]) |*rec| {
                if (std.mem.eql(u8, rec.idSlice(), expected_id)) {
                    rec.status = .failed;
                    rec.stage = "failed";
                    rec.error_msg = emsg;
                } else if (emsg) |e| self.allocator.free(e);
            } else if (emsg) |e| self.allocator.free(e);
            return;
        };
        defer art.deinit(self.allocator);

        const formatted = art.formatResponse(self.allocator, req.response_format) catch null;

        self.jobs_mutex.lockUncancelable(self.io);
        defer self.jobs_mutex.unlock(self.io);
        if (self.jobs[slot_idx]) |*rec| {
            if (std.mem.eql(u8, rec.idSlice(), expected_id) and rec.status != .cancelled) {
                rec.status = if (formatted != null) .completed else .failed;
                rec.stage = if (formatted != null) "done" else "failed";
                rec.result_bytes = formatted;
                rec.speakers = art.num_speakers;
                rec.duration_seconds = art.duration_seconds;
                rec.total_gpu_ms = art.timings.total_gpu_ms;
                rec.total_wall_ms = art.timings.total_wall_ms;
                return;
            }
        }
        if (formatted) |f| self.allocator.free(f);
    }

    fn handleGetJob(self: *SpeechServer, aa: std.mem.Allocator, fd: std.c.fd_t, rest: []const u8) void {
        const slash = std.mem.indexOfScalar(u8, rest, '/');
        const job_id = if (slash) |s| rest[0..s] else rest;
        const sub = if (slash) |s| rest[s + 1 ..] else "";

        if (std.mem.eql(u8, sub, "events")) {
            self.streamJobSse(fd, job_id);
            return;
        }

        self.jobs_mutex.lockUncancelable(self.io);
        defer self.jobs_mutex.unlock(self.io);

        const rec = self.findJobLocked(job_id) orelse {
            writeResponse(fd, 404, "Not Found", "application/json", "{\"error\":\"JobNotFound\"}\n");
            return;
        };

        if (std.mem.eql(u8, sub, "result")) {
            if (rec.status != .completed or rec.result_bytes == null) {
                writeResponse(fd, 409, "Conflict", "application/json", "{\"error\":\"JobNotCompleted\"}\n");
                return;
            }
            writeResponse(fd, 200, "OK", rec.format.mimeType(), rec.result_bytes.?);
            return;
        }

        var out: std.Io.Writer.Allocating = .init(aa);
        std.json.Stringify.value(.{
            .job_id = rec.idSlice(),
            .status = @tagName(rec.status),
            .stage = rec.stage,
            .speakers = rec.speakers,
            .duration_seconds = rec.duration_seconds,
            .total_gpu_ms = rec.total_gpu_ms,
            .total_wall_ms = rec.total_wall_ms,
            .@"error" = rec.error_msg,
        }, .{}, &out.writer) catch return;
        out.writer.writeByte('\n') catch return;
        writeResponse(fd, 200, "OK", "application/json", out.written());
    }

    fn streamJobSse(self: *SpeechServer, fd: std.c.fd_t, job_id: []const u8) void {
        const hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        _ = std.c.write(fd, hdr.ptr, hdr.len);

        var polls: usize = 0;
        while (polls < 6000) : (polls += 1) {
            self.jobs_mutex.lockUncancelable(self.io);
            const rec_opt = self.findJobLocked(job_id);
            if (rec_opt == null) {
                self.jobs_mutex.unlock(self.io);
                const msg = "event: error\ndata: {\"error\":\"JobNotFound\"}\n\n";
                _ = std.c.write(fd, msg.ptr, msg.len);
                return;
            }
            const rec = rec_opt.?;
            const status = rec.status;
            var line_buf: [512]u8 = undefined;
            const line = std.fmt.bufPrint(
                &line_buf,
                "event: {s}\ndata: {{\"job_id\":\"{s}\",\"status\":\"{s}\",\"stage\":\"{s}\",\"speakers\":{d},\"gpu_ms\":{d:.2}}}\n\n",
                .{
                    if (status == .completed) "completed" else if (status == .failed or status == .cancelled) "error" else "progress",
                    rec.idSlice(),
                    @tagName(status),
                    rec.stage,
                    rec.speakers,
                    rec.total_gpu_ms,
                },
            ) catch {
                self.jobs_mutex.unlock(self.io);
                return;
            };
            self.jobs_mutex.unlock(self.io);

            if (std.c.write(fd, line.ptr, line.len) <= 0) return;
            if (status == .completed or status == .failed or status == .cancelled) return;
            self.io.sleep(.fromMilliseconds(25), .awake) catch return;
        }
    }

    fn handleCancelJob(self: *SpeechServer, fd: std.c.fd_t, job_id: []const u8) void {
        self.jobs_mutex.lockUncancelable(self.io);
        defer self.jobs_mutex.unlock(self.io);
        const rec = self.findJobLocked(job_id) orelse {
            writeResponse(fd, 404, "Not Found", "application/json", "{\"error\":\"JobNotFound\"}\n");
            return;
        };
        if (rec.status == .queued or rec.status == .running) {
            rec.status = .cancelled;
            rec.stage = "cancelled";
        }
        writeResponse(fd, 200, "OK", "application/json", "{\"cancelled\":true}\n");
    }

    fn findJobLocked(self: *SpeechServer, job_id: []const u8) ?*JobRecord {
        for (&self.jobs) |*slot| {
            if (slot.*) |*rec| {
                if (std.mem.eql(u8, rec.idSlice(), job_id)) return rec;
            }
        }
        return null;
    }

    pub fn writeStatusJson(self: *const SpeechServer, w: *std.Io.Writer) !void {
        const diar_mode: []const u8 = if (self.pipeline.discovery.titanet_has_gguf)
            "titanet-large-192d-eigen-gap-spectral-nax"
        else
            "eigen-gap-spectral-nax";
        const Item = struct {
            id: []const u8,
            object: []const u8 = "model",
            modality: []const u8 = "speech_asr",
            available: bool,
            diarization: []const u8,
        };
        const list = [_]Item{
            .{ .id = "parakeet-tdt-0.6b-v3", .available = self.pipeline.isModelAvailable(.parakeet_tdt_0_6b_v3), .diarization = diar_mode },
            .{ .id = "whisper-large-v3-turbo", .available = self.pipeline.isModelAvailable(.whisper_large_v3_turbo), .diarization = diar_mode },
            .{ .id = "kiln-speech-probe", .available = self.pipeline.isModelAvailable(.kiln_speech_probe), .diarization = "eigen-gap-spectral-nax" },
        };
        try std.json.Stringify.value(.{
            .object = "list",
            .engine = "kiln-speech",
            .device = self.pipeline.ctx.deviceName(),
            .titanet_neural_diarization = self.pipeline.discovery.titanet_has_gguf,
            .data = list,
        }, .{ .whitespace = .indent_2 }, w);
        try w.writeByte('\n');
    }

    fn parseJsonRequest(
        self: *const SpeechServer,
        aa: std.mem.Allocator,
        query: []const u8,
        body: []const u8,
    ) !pipeline_mod.TranscribeRequest {
        const JsonBody = struct {
            model: ?[]const u8 = null,
            file_path: ?[]const u8 = null,
            language: ?[]const u8 = null,
            diarize: ?bool = null,
            num_speakers: ?u32 = null,
            response_format: ?[]const u8 = null,
            compute: ?[]const u8 = null,
        };
        if (body.len == 0) return error.EmptyRequestBody;
        const parsed = try std.json.parseFromSliceLeaky(JsonBody, aa, body, .{ .ignore_unknown_fields = true });
        const fp = parsed.file_path orelse return error.MissingFilePath;

        var req = parseQueryTranscribeRequest(query, fp, self.pipeline);
        if (parsed.model) |m| req.model = models.ModelKind.fromString(m) orelse return error.UnknownSpeechModel;
        if (parsed.language) |l| req.language = l;
        if (parsed.diarize) |d| req.diarize_enabled = d;
        if (parsed.num_speakers) |n| if (n > 0) {
            req.num_speakers = n;
        };
        if (parsed.response_format) |rf| req.response_format = ResponseFormat.fromString(rf) orelse return error.UnknownResponseFormat;
        if (parsed.compute) |cm| {
            if (std.ascii.eqlIgnoreCase(cm, "bf16")) req.compute_mode = .bf16_flash_nax else req.compute_mode = .w8a8_flash_nax;
        }
        return req;
    }

    fn parseMultipartRequest(
        self: *const SpeechServer,
        aa: std.mem.Allocator,
        content_type: []const u8,
        body: []const u8,
        temp_file_out: *?[]const u8,
    ) !pipeline_mod.TranscribeRequest {
        const b_idx = std.mem.indexOf(u8, content_type, "boundary=") orelse return error.MissingMultipartBoundary;
        var boundary_raw = std.mem.trim(u8, content_type[b_idx + "boundary=".len ..], " \t\"");
        if (std.mem.indexOfScalar(u8, boundary_raw, ';')) |semi| boundary_raw = std.mem.trim(u8, boundary_raw[0..semi], " \t\"");
        if (boundary_raw.len == 0) return error.EmptyMultipartBoundary;

        const delim = try std.fmt.allocPrint(aa, "--{s}", .{boundary_raw});
        var req: pipeline_mod.TranscribeRequest = .{
            .model = defaultAvailableModel(self.pipeline),
            .response_format = .json, // OpenAI `/v1/audio/transcriptions` default
        };

        var file_bytes: ?[]const u8 = null;
        var file_name: []const u8 = "upload.m4a";

        var pos: usize = std.mem.indexOf(u8, body, delim) orelse return error.MalformedMultipart;
        while (pos < body.len) {
            pos += delim.len;
            if (pos + 2 <= body.len and std.mem.eql(u8, body[pos .. pos + 2], "--")) break;
            if (pos + 2 <= body.len and std.mem.eql(u8, body[pos .. pos + 2], "\r\n")) pos += 2;

            const next_delim = std.mem.indexOfPos(u8, body, pos, delim) orelse body.len;
            var part = body[pos..next_delim];
            if (std.mem.endsWith(u8, part, "\r\n")) part = part[0 .. part.len - 2];
            pos = next_delim;

            const ph_end = std.mem.indexOf(u8, part, "\r\n\r\n") orelse continue;
            const p_head = part[0..ph_end];
            const p_val = part[ph_end + 4 ..];

            const name = extractQuotedAttr(p_head, "name=") orelse continue;
            if (std.mem.eql(u8, name, "file")) {
                if (extractQuotedAttr(p_head, "filename=")) |fn_attr| file_name = fn_attr;
                file_bytes = p_val;
            } else if (std.mem.eql(u8, name, "model")) {
                req.model = models.ModelKind.fromString(std.mem.trim(u8, p_val, " \t\r\n")) orelse return error.UnknownSpeechModel;
            } else if (std.mem.eql(u8, name, "language")) {
                req.language = std.mem.trim(u8, p_val, " \t\r\n");
            } else if (std.mem.eql(u8, name, "response_format")) {
                req.response_format = ResponseFormat.fromString(std.mem.trim(u8, p_val, " \t\r\n")) orelse return error.UnknownResponseFormat;
            } else if (std.mem.eql(u8, name, "diarize")) {
                const v = std.mem.trim(u8, p_val, " \t\r\n");
                req.diarize_enabled = std.ascii.eqlIgnoreCase(v, "true") or std.mem.eql(u8, v, "1");
            } else if (std.mem.eql(u8, name, "num_speakers")) {
                const v = std.mem.trim(u8, p_val, " \t\r\n");
                const n = std.fmt.parseInt(u32, v, 10) catch 0;
                if (n > 0) req.num_speakers = n;
            } else if (std.mem.eql(u8, name, "file_path")) {
                req.file_path = std.mem.trim(u8, p_val, " \t\r\n");
            }
        }

        if (req.file_path == null) {
            const fb = file_bytes orelse return error.MissingMultipartFile;
            // Fast in-memory RIFF WAV path; otherwise spool container (`.mp4`/`.mov`/`.m4a`/`.mp3`) to temp file for `AVAssetReader`.
            if (fb.len >= 12 and std.mem.eql(u8, fb[0..4], "RIFF") and std.mem.eql(u8, fb[8..12], "WAVE")) {
                req.wav_bytes = fb;
            } else {
                const ext = std.fs.path.extension(file_name);
                const safe_ext = if (ext.len > 0 and ext.len <= 8) ext else ".m4a";
                const tmp_dir = if (std.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
                const clean_tmp = std.mem.trimEnd(u8, tmp_dir, "/");
                const stamp = std.Io.Clock.awake.now(self.io).toNanoseconds();
                const tmp_path = try std.fmt.allocPrint(aa, "{s}/kiln-mp-{d}{s}", .{ clean_tmp, stamp, safe_ext });
                try std.Io.Dir.cwd().writeFile(self.io, .{ .sub_path = tmp_path, .data = fb });
                temp_file_out.* = tmp_path;
                req.file_path = tmp_path;
            }
        }
        return req;
    }

    pub fn spoolSocketBodyToTempFile(
        self: *const SpeechServer,
        aa: std.mem.Allocator,
        fd: std.c.fd_t,
        already_read: []const u8,
        content_len: usize,
        ext: []const u8,
    ) ![]const u8 {
        const tmp_dir = if (std.c.getenv("TMPDIR")) |p| std.mem.span(p) else "/tmp";
        const clean_tmp = std.mem.trimEnd(u8, tmp_dir, "/");
        const stamp = std.Io.Clock.awake.now(self.io).toNanoseconds();
        const tmp_path = try std.fmt.allocPrint(aa, "{s}/kiln-stream-{d}{s}", .{ clean_tmp, stamp, ext });

        var file = try std.Io.Dir.cwd().createFile(self.io, tmp_path, .{});
        defer file.close(self.io);
        var wbuf: [65536]u8 = undefined;
        var fw = file.writer(self.io, &wbuf);

        const initial = @min(already_read.len, content_len);
        if (initial > 0) try fw.interface.writeAll(already_read[0..initial]);

        var written: usize = initial;
        var chunk: [65536]u8 = undefined;
        while (written < content_len) {
            const want = @min(chunk.len, content_len - written);
            const n = std.c.recv(fd, &chunk, want, 0);
            if (n <= 0) return error.UnexpectedEof;
            const got: usize = @intCast(n);
            try fw.interface.writeAll(chunk[0..got]);
            written += got;
        }
        try fw.interface.flush();
        return tmp_path;
    }
};

fn defaultAvailableModel(p: *const SpeechPipeline) models.ModelKind {
    if (p.isModelAvailable(.parakeet_tdt_0_6b_v3)) return .parakeet_tdt_0_6b_v3;
    if (p.isModelAvailable(.whisper_large_v3_turbo)) return .whisper_large_v3_turbo;
    return .kiln_speech_probe;
}

fn parseQueryTranscribeRequest(query: []const u8, file_path: []const u8, p: *const SpeechPipeline) pipeline_mod.TranscribeRequest {
    var req: pipeline_mod.TranscribeRequest = .{
        .model = defaultAvailableModel(p),
        .file_path = file_path,
    };
    var pairs = std.mem.splitScalar(u8, query, '&');
    while (pairs.next()) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=') orelse continue;
        const k = kv[0..eq];
        const v = kv[eq + 1 ..];
        if (std.mem.eql(u8, k, "model")) {
            if (models.ModelKind.fromString(v)) |mk| req.model = mk;
        } else if (std.mem.eql(u8, k, "format") or std.mem.eql(u8, k, "response_format")) {
            if (ResponseFormat.fromString(v)) |rf| req.response_format = rf;
        } else if (std.mem.eql(u8, k, "diarize")) {
            req.diarize_enabled = std.ascii.eqlIgnoreCase(v, "true") or std.mem.eql(u8, v, "1");
        } else if (std.mem.eql(u8, k, "speakers") or std.mem.eql(u8, k, "num_speakers")) {
            const n = std.fmt.parseInt(u32, v, 10) catch 0;
            if (n > 0) req.num_speakers = n;
        }
    }
    return req;
}

fn queryHasSync(query: []const u8) bool {
    var pairs = std.mem.splitScalar(u8, query, '&');
    while (pairs.next()) |kv| {
        if (std.mem.eql(u8, kv, "sync=true") or std.mem.eql(u8, kv, "sync=1")) return true;
    }
    return false;
}

fn extractQuotedAttr(header: []const u8, key: []const u8) ?[]const u8 {
    const pos = std.mem.indexOf(u8, header, key) orelse return null;
    const after = header[pos + key.len ..];
    if (after.len > 0 and after[0] == '"') {
        const end_q = std.mem.indexOfScalar(u8, after[1..], '"') orelse return null;
        return after[1 .. 1 + end_q];
    }
    const end_s = std.mem.indexOfAny(u8, after, ";\r\n ") orelse after.len;
    return after[0..end_s];
}

pub fn findHeaderEnd(buf: []const u8) ?usize {
    if (std.mem.indexOf(u8, buf, "\r\n\r\n")) |p| return p + 4;
    return null;
}

pub fn parseHeaderValue(headers: []const u8, target_name: []const u8) ?[]const u8 {
    var lines = std.mem.splitSequence(u8, headers, "\r\n");
    _ = lines.next();
    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        if (std.ascii.eqlIgnoreCase(name, target_name)) {
            return std.mem.trim(u8, line[colon + 1 ..], " \t");
        }
    }
    return null;
}

pub fn parseHeaderUsize(headers: []const u8, target_name: []const u8) usize {
    const v = parseHeaderValue(headers, target_name) orelse return 0;
    return std.fmt.parseInt(usize, v, 10) catch 0;
}

pub fn writeResponse(fd: std.c.fd_t, code: u16, status_text: []const u8, mime: []const u8, body: []const u8) void {
    var hdr_buf: [320]u8 = undefined;
    const hdr = std.fmt.bufPrint(
        &hdr_buf,
        "HTTP/1.1 {d} {s}\r\nContent-Type: {s}\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n",
        .{ code, status_text, mime, body.len },
    ) catch return;
    _ = std.c.write(fd, hdr.ptr, hdr.len);
    var sent: usize = 0;
    while (sent < body.len) {
        const n = std.c.write(fd, body.ptr + sent, body.len - sent);
        if (n <= 0) break;
        sent += @intCast(n);
    }
}
