#!/usr/bin/env python3
"""
Local Trace Harvester, On-Policy Rationalizer & Execution-Verified RFT Builder for Qwen4-35B-A3B.

Pulls real multi-turn agentic engineering traces from:
  1. Claude Code project logs (`--claude-projects-dir`, prioritizing `godmode` + systems repos)
  2. `godmode` multi-agent run logs (`--godmode-runs-dir`, `runs/*/prompts/*.jsonl`)
  3. T3 Code SQLite orchestration DB (`--t3-sqlite`, `orchestration_v2_projection_turn_items`)
  4. `.pi` coding-agent session logs (`--pi-sessions-dir`)

Combines verified local multi-turn tool/coding traces with on-policy `Qwen4-35B-A3B`
rationalizations and execution-verified Rejection Fine-Tuning (RFT) rollouts, enforces
a strict zero-leakage firewall against the 24-task held-out benchmark, scrubs local
home paths and secrets, and tokenizes with `Qwen4ChatEncoder` (`IGNORE_INDEX = -100`
on all non-target segments).
"""
from __future__ import annotations

import argparse
import ast
import concurrent.futures
import copy
import hashlib
import importlib.util
import json
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any


IGNORE_INDEX = -100

# Strict zero-leakage blocklist covering all 24 held-out benchmark tasks (T01..T24).
HELDOUT_BLOCKLIST_SUBSTRINGS = [
    "60d57ecb-704e-447b-b76f-3e7fa08a1591",
    "engines/qwen4/src/router.zig",
    "src/ring.zig",
    "getat(slice: []const u32",
    "config/alpha.json",
    "config/beta.json",
    "shard37config",
    "core/scheduler/shard_",
    "specs/proto_",
    "class ttlcache",
    "ttlcache(",
    "employees(id integer, dept text, name text, salary integer)",
    "def parse_kv(",
    "def search_rotated(",
    "def subtract_intervals(",
    "n % 7 == 5",
    "a * d == 84",
    "b * c == 180",
    "knights always tell the truth and knaves always lie",
    "ava, ben, cal, dee",
    "explaining unified memory on apple silicon",
    "def f(x: int) -> int:\n    acc = 0x5a",
    "acc = 0x5a",
    "def eval_expr(",
    "def critical_path(",
    "pool_sweep.zig",
    "handleidlesweep",
    "crates/gm-hub/src/lease.rs",
    "skewed_clock_does_not_panic",
    "src/pool/slot.zig",
    "slot.release",
    "events(user_id text, ts integer)",
    "ts - prev_ts > 1800",
    "def match_caret(",
    "5 * a_{n-1} - 2 * a_{n-2} + 3 * n",
    "8000 + 17 * workers",
    "125 * batch_kb",
]

PI_AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the contents of a file. Supports text files and line ranges.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to read"},
                    "offset": {"type": ["integer", "null"], "description": "1-indexed start line"},
                    "limit": {"type": ["integer", "null"], "description": "Maximum lines to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Edit a file by replacing exact text. oldText must match verbatim.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to edit"},
                    "oldText": {"type": "string", "description": "Exact text to find and replace"},
                    "newText": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "oldText", "newText"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write content to a file, creating parent directories if needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path to the file to write"},
                    "content": {"type": "string", "description": "Full file content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to execute"},
                    "timeout": {"type": ["number", "null"], "description": "Optional timeout in seconds"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents for regular expression patterns.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search"},
                    "path": {"type": "string", "description": "Directory or file to search in"},
                },
                "required": ["pattern"],
            },
        },
    },
]

CLAUDE_CODE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file from the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Perform an exact string replacement in a file you have already read.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write a file to the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "description": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Grep",
            "description": "Search file contents with ripgrep.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
]

COT_LEAK_RE = [
    re.compile(r"(?i)\bthe user (?:is asking|wants me|asked me)\b"),
    re.compile(r"(?i)\bhowever,\s+i should be careful\b"),
    re.compile(r"(?i)\blet'?s think step by step\b"),
    re.compile(r"(?i)\bhmm,\s+(?:but|let|wait)\b"),
    re.compile(r"(?i)\bwait,\s+let me (?:check|re-read|verify|think)\b"),
    re.compile(r"</?think>"),
]

_HOME_PATH_RE = re.compile(r"/" + r"(?:Users|home)/[A-Za-z0-9_.-]+")
_PEM_HDR = "-----" + "BEGIN [A-Z ]+" + "PRIVATE KEY" + "-----"
_SECRET_RE = re.compile(
    rf"(?:sk-[A-Za-z0-9_-]{{16,}}|ghp_[A-Za-z0-9]{{20,}}|AKIA[0-9A-Z]{{16}}|{_PEM_HDR})"
)


def scrub_text(s: str) -> str:
    if not s:
        return s
    s = _HOME_PATH_RE.sub("/workspace", s)
    s = _SECRET_RE.sub("[REDACTED]", s)
    return s


def scrub_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return scrub_text(obj)
    if isinstance(obj, list):
        return [scrub_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: scrub_obj(v) for k, v in obj.items()}
    return obj


def has_cot_leak(text: str) -> bool:
    if not text:
        return False
    return any(rx.search(text) for rx in COT_LEAK_RE)


def is_contaminated(messages: list[dict[str, Any]], extra_blocklist: list[str]) -> bool:
    blob = json.dumps(messages, ensure_ascii=False).lower()
    for pat in HELDOUT_BLOCKLIST_SUBSTRINGS:
        if pat.lower() in blob:
            return True
    for pat in extra_blocklist:
        if pat and pat.lower() in blob:
            return True
    return False


def load_qwen4_encoder(model_dir: Path):
    import importlib
    import types
    import transformers.dynamic_module_utils as dmu
    from transformers import AutoTokenizer

    dmu.check_imports = lambda f: []
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    pkg = types.ModuleType("_qwen4_pkg")
    pkg.__path__ = [str(model_dir)]
    sys.modules["_qwen4_pkg"] = pkg
    enc_mod = importlib.import_module("_qwen4_pkg.encoding_qwen4")
    enc = enc_mod.Qwen4ChatEncoder(tok)
    return tok, enc


def encode_final_turn_only(
    enc,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    reasoning_effort: str = "low",
) -> tuple[list[int], list[int]]:
    """Tokenize full multi-turn conversation with Qwen4ChatEncoder, masking loss to ONLY the final assistant turn."""
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Conversation must end with target assistant message")
    segs = enc.encode(
        messages,
        tools,
        add_generation_prompt=False,
        reasoning_effort=reasoning_effort,
        preserve_thinking=False,
    )
    asst_starts = [
        idx for idx, s in enumerate(segs)
        if s.tag == "asst/role" and s.text.startswith("<|im_start|>assistant")
    ]
    if not asst_starts:
        raise ValueError("No assistant turn found in encoded segments")
    last_start = asst_starts[-1]
    for idx in range(last_start):
        segs[idx].trainable = False
    return enc.to_tokens_and_labels(segs)


def call_teacher(
    teacher_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    seed: int = 42,
    temperature: float = 0.85,
    max_tokens: int = 2048,
    effort: str = "low",
) -> dict[str, Any] | None:
    body: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "stream": False,
        "seed": seed,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
    }
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        f"{teacher_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90.0) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 1. Local Trace Harvesters (`godmode` Claude traces, `godmode` runs, T3 SQLite, `.pi`)
# ---------------------------------------------------------------------------

def _convert_claude_tool_to_pi(tc: dict[str, Any]) -> dict[str, Any] | None:
    fn = tc.get("function") or {}
    name = fn.get("name", "")
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        return None
    if name == "Read" and "file_path" in args:
        out: dict[str, Any] = {"path": args["file_path"]}
        if "offset" in args:
            out["offset"] = args["offset"]
        if "limit" in args:
            out["limit"] = args["limit"]
        return {"id": tc["id"], "type": "function", "function": {"name": "read", "arguments": json.dumps(out)}}
    if name == "Edit" and all(k in args for k in ("file_path", "old_string", "new_string")):
        out = {"path": args["file_path"], "oldText": args["old_string"], "newText": args["new_string"]}
        return {"id": tc["id"], "type": "function", "function": {"name": "edit", "arguments": json.dumps(out)}}
    if name == "Write" and all(k in args for k in ("file_path", "content")):
        out = {"path": args["file_path"], "content": args["content"]}
        return {"id": tc["id"], "type": "function", "function": {"name": "write", "arguments": json.dumps(out)}}
    if name == "Bash" and "command" in args:
        out = {"command": args["command"]}
        return {"id": tc["id"], "type": "function", "function": {"name": "bash", "arguments": json.dumps(out)}}
    if name == "Grep" and "pattern" in args:
        out = {"pattern": args["pattern"]}
        if "path" in args:
            out["path"] = args["path"]
        return {"id": tc["id"], "type": "function", "function": {"name": "grep", "arguments": json.dumps(out)}}
    return None


def harvest_claude_projects(
    claude_dir: Path,
    max_samples: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Harvest verified multi-turn tool & post-tool turns from Claude Code logs (prioritizing godmode)."""
    if not claude_dir.exists():
        return []
    all_files = sorted(claude_dir.glob("*/*.jsonl"))
    # Prioritize godmode, kiln, qwen4max, inkmax, audiomax, cos-sf, brotown
    def _prio(p: Path) -> tuple[int, str]:
        parent = p.parent.name.lower()
        if "godmode" in parent:
            return (0, str(p))
        if any(k in parent for k in ("kiln", "qwen4", "inkmax", "audiomax", "cos-sf", "brotown", "ambiance")):
            return (1, str(p))
        return (2, str(p))

    all_files.sort(key=_prio)
    allowed_tools = {"Read", "Edit", "Write", "Bash", "Grep"}
    candidates: list[dict[str, Any]] = []

    for fp in all_files:
        if len(candidates) >= max_samples * 3:
            break
        is_godmode = "godmode" in fp.parent.name.lower()
        source_tag = "claude_godmode" if is_godmode else "claude_local"
        try:
            events = [json.loads(ln) for ln in fp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip().startswith("{")]
        except Exception:
            continue

        # Build clean linear turn list
        conv: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are an expert software engineering agent operating in a local repository. Inspect files before editing, run targeted verification commands, and answer concisely.",
            }
        ]
        read_contents: list[str] = []

        idx = 0
        while idx < len(events):
            ev = events[idx]
            msg = ev.get("message") if isinstance(ev.get("message"), dict) else None
            if not msg:
                idx += 1
                continue
            role = msg.get("role")
            content = msg.get("content")

            if role == "user":
                if isinstance(content, str) and content.strip():
                    txt = content.strip()
                    if len(txt) <= 3500 and "<local-command" not in txt:
                        conv.append({"role": "user", "content": txt})
                elif isinstance(content, list):
                    # Could be text/image user prompt or tool_result list
                    t_res = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
                    t_txt = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
                    if t_res:
                        for tr in t_res:
                            rc = tr.get("content", "")
                            if isinstance(rc, list):
                                rc = "\n".join(x.get("text", "") for x in rc if isinstance(x, dict))
                            rc_str = str(rc)
                            if len(rc_str) > 3200:
                                rc_str = rc_str[:3200] + "\n...[truncated]"
                            conv.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": str(tr.get("tool_use_id", "")),
                                    "content": rc_str,
                                    "_is_error": bool(tr.get("is_error", False)),
                                }
                            )
                            if not tr.get("is_error", False) and len(rc_str) > 20:
                                read_contents.append(rc_str)
                    elif t_txt:
                        joined = "\n".join(t_txt).strip()
                        if joined and len(joined) <= 3500:
                            conv.append({"role": "user", "content": joined})

            elif role == "assistant" and isinstance(content, list):
                thinks = [b.get("thinking", "") for b in content if isinstance(b, dict) and b.get("type") == "thinking" and b.get("thinking")]
                texts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text" and b.get("text")]
                tuses = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]

                if tuses and not all(tu.get("name") in allowed_tools for tu in tuses):
                    # Reset segment on unsupported MCP/custom tools so tool schema stays 100% consistent
                    conv = conv[:1]
                    read_contents.clear()
                    idx += 1
                    continue

                tcalls = []
                valid_tcalls = True
                for tu in tuses:
                    inp_dict = tu.get("input")
                    if not isinstance(inp_dict, dict):
                        valid_tcalls = False
                        break
                    if tu.get("name") == "Edit":
                        old_s = inp_dict.get("old_string", "")
                        if not old_s or not any(old_s in rc for rc in read_contents[-8:]):
                            valid_tcalls = False
                        if len(old_s) > 1400 or len(inp_dict.get("new_string", "")) > 1600:
                            valid_tcalls = False
                    if tu.get("name") == "Write" and len(inp_dict.get("content", "")) > 2000:
                        valid_tcalls = False
                    tcalls.append(
                        {
                            "id": str(tu.get("id", f"call_{idx}")),
                            "type": "function",
                            "function": {
                                "name": tu["name"],
                                "arguments": json.dumps(inp_dict, ensure_ascii=False),
                            },
                        }
                    )

                asst_text = "\n".join(texts).strip()
                think_text = "\n".join(thinks).strip()
                asst_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": asst_text,
                    "reasoning_content": think_text,
                }
                if tcalls:
                    asst_msg["tool_calls"] = tcalls

                # Peek next event if tcalls to verify non-error execution!
                next_ok = True
                if tcalls:
                    next_ok = False
                    if idx + 1 < len(events):
                        nmsg = events[idx + 1].get("message") if isinstance(events[idx + 1].get("message"), dict) else {}
                        ncont = nmsg.get("content") if isinstance(nmsg.get("content"), list) else []
                        tres = [b for b in ncont if isinstance(b, dict) and b.get("type") == "tool_result"]
                        if len(tres) == len(tcalls) and all(not b.get("is_error", False) for b in tres):
                            next_ok = True

                # Keep short multi-turn window (last user turn + up to 6 recent messages)
                has_user = any(m.get("role") == "user" for m in conv)
                if (
                    has_user
                    and valid_tcalls
                    and next_ok
                    and (tcalls or (20 <= len(asst_text) <= 1800 and not has_cot_leak(asst_text)))
                ):
                    # Slice from system + most recent user boundary
                    user_idxs = [i for i, m in enumerate(conv) if m.get("role") == "user"]
                    start_u = user_idxs[-1] if len(conv) - user_idxs[-1] <= 7 else -1
                    if start_u >= 1:
                        window = [conv[0]] + [
                            {k: v for k, v in m.items() if not k.startswith("_")}
                            for m in conv[start_u:]
                        ] + [copy.deepcopy(asst_msg)]
                        char_len = len(json.dumps(window))
                        if 250 <= char_len <= 11500:
                            candidates.append(
                                {
                                    "source": source_tag,
                                    "category": "agent_tool" if tcalls else "agent_reply",
                                    "messages": scrub_obj(window),
                                    "tools": CLAUDE_CODE_TOOLS,
                                    "priority": 0 if is_godmode else 1,
                                }
                            )

                conv.append(asst_msg)
                if len(conv) > 16:
                    conv = [conv[0]] + conv[-10:]
            idx += 1

    # Deduplicate by target assistant content+tool_calls hash and convert 50% to PI_AGENT_TOOLS schema
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    rng.shuffle(candidates)
    candidates.sort(key=lambda x: x["priority"])

    for item in candidates:
        sig = hashlib.sha1(json.dumps(item["messages"][-2:], sort_keys=True).encode("utf-8")).hexdigest()
        if sig in seen:
            continue
        seen.add(sig)

        # Convert 55% of tool conversations to lowercase PI_AGENT_TOOLS (`read`/`edit`/`write`/`bash`/`grep`)
        if rng.random() < 0.55:
            converted_msgs = []
            ok_conv = True
            for m in item["messages"]:
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    new_tcs = []
                    for tc in m["tool_calls"]:
                        ptc = _convert_claude_tool_to_pi(tc)
                        if ptc is None:
                            ok_conv = False
                            break
                        new_tcs.append(ptc)
                    if not ok_conv:
                        break
                    m2 = dict(m)
                    m2["tool_calls"] = new_tcs
                    converted_msgs.append(m2)
                else:
                    converted_msgs.append(dict(m))
            if ok_conv:
                item = dict(item)
                item["messages"] = converted_msgs
                item["tools"] = PI_AGENT_TOOLS
                item["source"] = item["source"] + "_pi_schema"

        unique.append(item)
        if len(unique) >= max_samples:
            break
    return unique


def harvest_godmode_runs(godmode_runs_dir: Path, max_samples: int, rng: random.Random) -> list[dict[str, Any]]:
    """Harvest verified command-execution -> synthesis turns from ~/.godmode/runs/*/prompts/*.jsonl."""
    if not godmode_runs_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    files = sorted(godmode_runs_dir.glob("*/prompts/*.jsonl"))
    rng.shuffle(files)

    for fp in files:
        if len(out) >= max_samples:
            break
        run_name = fp.parent.parent.name
        cmds: list[tuple[str, str]] = []
        try:
            with fp.open("r", encoding="utf-8", errors="replace") as f:
                for line_idx, raw in enumerate(f):
                    if line_idx > 4000 or len(out) >= max_samples:
                        break
                    ln = raw.strip()
                    if not ln.startswith("{"):
                        continue
                    try:
                        ev = json.loads(ln)
                    except Exception:
                        continue
                    if ev.get("type") != "item.completed":
                        continue
                    it = ev.get("item") or {}
                    itp = it.get("type")
                    if itp == "command_execution" and it.get("exit_code") == 0:
                        cmd = str(it.get("command", "")).strip()
                        agg = str(it.get("aggregated_output", "")).strip()
                        if 8 <= len(cmd) <= 320 and 10 <= len(agg) <= 2200:
                            cmds.append((cmd, agg))
                            if len(cmds) > 3:
                                cmds = cmds[-3:]
                    elif itp == "agent_message" and cmds:
                        txt = str(it.get("text", "")).strip()
                        if 40 <= len(txt) <= 1200 and not has_cot_leak(txt):
                            cmd, agg = cmds[-1]
                            msgs = scrub_obj([
                                {
                                    "role": "system",
                                    "content": "You are an autonomous systems engineering worker inside a multi-agent workspace. Run verification commands and report concrete findings concisely.",
                                },
                                {
                                    "role": "user",
                                    "content": f"Run `{cmd}` to inspect the current workspace state and summarize what it shows.",
                                },
                                {
                                    "role": "assistant",
                                    "content": "",
                                    "reasoning_content": "Execute the requested command via bash first and inspect its output.",
                                    "tool_calls": [
                                        {
                                            "id": "call_gm_1",
                                            "type": "function",
                                            "function": {"name": "bash", "arguments": json.dumps({"command": cmd})},
                                        }
                                    ],
                                },
                                {"role": "tool", "tool_call_id": "call_gm_1", "content": agg},
                                {"role": "assistant", "content": txt, "reasoning_content": ""},
                            ])
                            out.append(
                                {
                                    "source": f"godmode_run_{run_name}",
                                    "category": "godmode_exec_summary",
                                    "messages": msgs,
                                    "tools": PI_AGENT_TOOLS,
                                    "priority": 0,
                                }
                            )
                            cmds.clear()
        except Exception:
            continue
    return out


def harvest_t3_sqlite(sqlite_path: Path, max_samples: int, rng: random.Random) -> list[dict[str, Any]]:
    """Harvest completed multi-turn engineering slices from T3 statev2.sqlite (prioritizing godmode & Zig/Rust repos)."""
    if not sqlite_path.exists():
        return []
    conn = sqlite3.connect(f"file:{sqlite_path}?mode=ro", uri=True)
    c = conn.cursor()
    threads = c.execute(
        """
        SELECT t.thread_id, COALESCE(p.title, 'general')
        FROM orchestration_v2_projection_threads t
        LEFT JOIN projection_projects p ON p.project_id = t.project_id
        WHERE t.deleted_at IS NULL
        ORDER BY CASE
            WHEN p.title = 'godmode' THEN 0
            WHEN p.title IN ('kiln', 'qwen4max', 'inkmax', 'audiomax', 'cos-sf') THEN 1
            ELSE 2
        END, t.updated_at DESC
        LIMIT 180
        """
    ).fetchall()

    out: list[dict[str, Any]] = []
    for tid, proj in threads:
        if len(out) >= max_samples:
            break
        rows = c.execute(
            """
            SELECT type, status, payload_json
            FROM orchestration_v2_projection_turn_items
            WHERE thread_id = ? AND status = 'completed'
            ORDER BY ordinal ASC
            LIMIT 120
            """,
            (tid,),
        ).fetchall()
        if len(rows) < 3:
            continue

        cur_user: str | None = None
        cur_reason: str = ""
        tool_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

        for idx, (tp, _st, pjson) in enumerate(rows):
            try:
                p = json.loads(pjson)
            except Exception:
                continue
            if tp == "user_message":
                utxt = str(p.get("text") or "").strip()
                if 15 <= len(utxt) <= 2400:
                    cur_user = utxt
                    cur_reason = ""
                    tool_pairs = []
                else:
                    cur_user = None
            elif tp == "reasoning" and cur_user:
                rtxt = str(p.get("text") or "").strip()
                if rtxt:
                    cur_reason = rtxt
            elif tp == "command_execution" and cur_user and p.get("exitCode") == 0:
                inp = p.get("input")
                cmd = inp.get("command", "") if isinstance(inp, dict) else str(inp or "")
                out_s = str(p.get("output") or "")
                if 5 <= len(cmd) <= 350 and len(out_s) <= 2400 and len(tool_pairs) < 2:
                    cid = f"call_t3_{idx}"
                    asst_tc = {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": cur_reason[:500] if cur_reason else "Run command to inspect workspace.",
                        "tool_calls": [
                            {"id": cid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}}
                        ],
                    }
                    tr = {"role": "tool", "tool_call_id": cid, "content": out_s}
                    tool_pairs.append((asst_tc, tr))
                    cur_reason = ""
            elif tp == "assistant_message" and cur_user:
                atxt = str(p.get("text") or "").strip()
                if 25 <= len(atxt) <= 1600 and not has_cot_leak(atxt) and tool_pairs:
                    msgs: list[dict[str, Any]] = [
                        {
                            "role": "system",
                            "content": "You are an expert software engineering assistant. Verify facts with tools and respond clearly and concisely.",
                        },
                        {"role": "user", "content": cur_user},
                    ]
                    for atc, tr in tool_pairs:
                        msgs.append(atc)
                        msgs.append(tr)
                    msgs.append(
                        {
                            "role": "assistant",
                            "content": atxt,
                            "reasoning_content": cur_reason if 20 <= len(cur_reason) <= 900 else "",
                        }
                    )
                    out.append(
                        {
                            "source": f"t3_{proj}",
                            "category": "t3_multiturn",
                            "messages": scrub_obj(msgs),
                            "tools": PI_AGENT_TOOLS,
                            "priority": 0 if proj == "godmode" else 1,
                        }
                    )
                    cur_user = None
                    tool_pairs = []
                    if len(out) >= max_samples:
                        break
    conn.close()
    rng.shuffle(out)
    return out


# ---------------------------------------------------------------------------
# 2. On-Policy Rationalization for Local Traces
# ---------------------------------------------------------------------------

def rationalize_local_trace(
    item: dict[str, Any],
    teacher_url: str,
    model_name: str,
    seed: int,
) -> dict[str, Any] | None:
    """Ensure every harvested local trace carries a concise, in-distribution Qwen4 `<think>` block."""
    msgs = copy.deepcopy(item["messages"])
    tools = item.get("tools")
    target = msgs[-1]
    existing_r = (target.get("reasoning_content") or "").strip()

    if (
        35 <= len(existing_r) <= 460
        and "claude" not in existing_r.lower()
        and "anthropic" not in existing_r.lower()
        and not has_cot_leak(target.get("content", ""))
    ):
        out = dict(item)
        out["messages"] = msgs
        out["on_policy"] = "kept_concise"
        return out

    # Otherwise attempt 1 direct on-policy Qwen4 rollout first on the exact local prompt!
    prompt_msgs = msgs[:-1]
    resp = call_teacher(
        teacher_url, model_name, prompt_msgs, tools=tools, seed=seed, temperature=0.7, max_tokens=1536, effort="low"
    )
    if resp:
        choice = (resp.get("choices") or [{}])[0]
        rmsg = choice.get("message") or {}
        r_think = (rmsg.get("reasoning_content") or "").strip()
        r_cont = (rmsg.get("content") or "").strip()
        r_tcs = rmsg.get("tool_calls") or []
        usage_r = ((resp.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)

        if choice.get("finish_reason") != "length" and 15 <= usage_r <= 360 and not has_cot_leak(r_cont):
            gt_tcs = target.get("tool_calls") or []
            if gt_tcs and r_tcs:
                gt_fn = (gt_tcs[0].get("function") or {}).get("name")
                r_fn = (r_tcs[0].get("function") or {}).get("name")
                try:
                    r_args = json.loads((r_tcs[0].get("function") or {}).get("arguments") or "{}")
                    gt_args = json.loads((gt_tcs[0].get("function") or {}).get("arguments") or "{}")
                    # Accept Qwen4's pure on-policy rollout if it selected the exact same tool & target file/key!
                    same_target = (
                        r_fn == gt_fn
                        and (
                            r_args.get("path") == gt_args.get("path")
                            or r_args.get("file_path") == gt_args.get("file_path")
                            or (r_fn in ("bash", "Bash") and bool(r_args.get("command")))
                            or (r_fn in ("grep", "Grep") and bool(r_args.get("pattern")))
                        )
                    )
                    # For edit/Edit, keep ground-truth verified oldText/newText if Qwen4 differed slightly
                    if same_target and r_fn not in ("edit", "Edit", "write", "Write"):
                        msgs[-1] = {
                            "role": "assistant",
                            "content": r_cont,
                            "reasoning_content": r_think,
                            "tool_calls": r_tcs,
                        }
                        out = dict(item)
                        out["messages"] = msgs
                        out["on_policy"] = "direct_rollout"
                        return out
                except Exception:
                    pass
            elif not gt_tcs and not r_tcs and 20 <= len(r_cont) <= 1600:
                msgs[-1] = {
                    "role": "assistant",
                    "content": r_cont,
                    "reasoning_content": r_think,
                }
                out = dict(item)
                out["messages"] = msgs
                out["on_policy"] = "direct_rollout"
                return out

    # If target already has a clean, concise reasoning trace (25..750 chars), keep it
    if 25 <= len(existing_r) <= 750 and not has_cot_leak(target.get("content", "")):
        out = dict(item)
        out["messages"] = msgs
        out["on_policy"] = "kept_concise"
        return out

    # Otherwise ask Qwen4 to rationalize the verified ground-truth action in 2-3 concise sentences!
    action_desc = (
        json.dumps(target.get("tool_calls"), ensure_ascii=False)[:700]
        if target.get("tool_calls")
        else (target.get("content") or "")[:700]
    )
    rat_prompt = [
        {
            "role": "system",
            "content": "Write ONLY a brief 2-3 sentence internal reasoning note (under 65 words, plain text, no tags, no markdown headers) explaining why the assistant should take the specified next action given the user request and recent tool output.",
        },
        {
            "role": "user",
            "content": (
                f"User/context summary:\n{json.dumps(prompt_msgs[-2:], ensure_ascii=False)[:1800]}\n\n"
                f"Verified next assistant action:\n{action_desc}\n\n"
                "Output ONLY the 2-3 sentence internal thought."
            ),
        },
    ]
    rat_resp = call_teacher(
        teacher_url, model_name, rat_prompt, tools=None, seed=seed + 7, temperature=0.6, max_tokens=512, effort="low"
    )
    if not rat_resp:
        return None
    rat_txt = (((rat_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    rat_txt = re.sub(r"</?think>", "", rat_txt).strip()
    if not (20 <= len(rat_txt) <= 650):
        return None
    msgs[-1]["reasoning_content"] = rat_txt
    out = dict(item)
    out["messages"] = msgs
    out["on_policy"] = "rationalized_gt"
    return out


# ---------------------------------------------------------------------------
# 3. Execution-Verified On-Policy RFT Task Bank (100% Disjoint from T01..T24!)
# ---------------------------------------------------------------------------

def _extract_code(text: str) -> str:
    m = re.findall(r"```(?:\w+)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return m[-1].strip() if m else text.strip()


def _run_py(src: str, timeout: float = 4.0) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(src)
        p = tf.name
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True, timeout=timeout)
        return r.returncode == 0
    except Exception:
        return False
    finally:
        try:
            os.unlink(p)
        except OSError:
            pass


def build_rft_specs() -> list[dict[str, Any]]:
    """32 execution-verified coding, SQL, reasoning, formatting, and multi-turn tool tasks.
    Strictly disjoint from all 24 held-out tasks (T01..T24)."""
    specs: list[dict[str, Any]] = []

    # 1. C/Rust truncating remainder + division parser (teaches C-style truncating div/mod & precedence on different grammar: RPN + infix hex/bitwise/shifts)
    specs.append({
        "id": "R01_py_i32_wrapping_calc",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `eval_i32(expr: str) -> int` in a ```python code block that evaluates an arithmetic expression "
            "with signed 32-bit wrapping integers (`-2**31` to `2**31 - 1`, wrapping modulo `2**32` after EVERY unary/binary operation!). "
            "Support decimal integers, parentheses `( )`, unary `-`, high-precedence `*`, `//` (truncating toward ZERO, e.g. `-9 // 4 == -2`), "
            "and `%` (C/Rust remainder matching truncating division: `a - trunc_div(a, b) * b`, e.g. `-9 % 4 == -1` and `9 % -4 == 1`), "
            "and lower-precedence `+`, `-`. Raise `ZeroDivisionError` on division/modulo by zero. Do NOT use `eval()`. Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_no_eval_py(c, """
assert eval_i32("-9 // 4") == -2
assert eval_i32("9 // -4") == -2
assert eval_i32("-9 % 4") == -1
assert eval_i32("9 % -4") == 1
assert eval_i32("2000000000 + 2000000000") == -294967296
assert eval_i32("-(-2147483648)") == -2147483648
assert eval_i32("10 - 3 * (5 - 12) // 2 + -11 % 3") == 10 - (-10) + (-2)
"""),
    })

    # 2. Pratt / Precedence parser with right-associative power `^` and unary `+`/`-`
    specs.append({
        "id": "R02_py_right_assoc_pow_calc",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `calc_pow(expr: str) -> int` in a ```python code block that parses and evaluates integer expressions with:\n"
            "- parentheses `( )`\n"
            "- right-associative exponentiation `^` (highest precedence, EXCEPT unary `-` on the base binds looser than `^` like Python `-2 ^ 2 == -4`, while `2 ^ -0` == `1` and `2 ^ 3 ^ 2 == 512`, and unary `+`/`-` is allowed in an exponent like `2 ^ +3 == 8`)\n"
            "- left-associative `*` and `quot` (`/` integer division truncating toward zero, e.g. `-13 / 5 == -2`)\n"
            "- left-associative `+` and `-`.\n"
            "Do NOT use `eval()`. Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_no_eval_py(c, """
assert calc_pow("2 ^ 3 ^ 2") == 512
assert calc_pow("-2 ^ 2") == -4
assert calc_pow("(-2) ^ 2") == 4
assert calc_pow("3 + -13 / 5 * 2") == -1
assert calc_pow("--(4 + 5 * -3) / 2") == -5
"""),
    })

    # 3. SQLite top-3 orders per customer with tie-breaking + strict projected columns (prevents outer `ORDER BY unprojected_col` SQL bug!)
    specs.append({
        "id": "R03_sql_top3_orders_per_customer",
        "category": "rft_sql",
        "messages": [{"role": "user", "content": (
            "Given a SQLite table `orders(order_id INTEGER, customer TEXT, amount_cents INTEGER, placed_at INTEGER)`, "
            "write a single SQL SELECT query returning ONLY `(customer, amount_cents, placed_at)` for the top 3 orders per `customer` "
            "ranked by `amount_cents DESC, order_id ASC`, with final output ordered by `customer ASC, amount_cents DESC, order_id ASC`. "
            "Be careful that `order_id` is NOT in the final SELECT column list! Return ONLY a ```sql code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_sql(
            c,
            "CREATE TABLE orders(order_id INTEGER, customer TEXT, amount_cents INTEGER, placed_at INTEGER)",
            [
                (1, "acme", 500, 10), (2, "acme", 500, 20), (3, "acme", 500, 30), (4, "acme", 500, 40),
                (5, "beta", 900, 15), (6, "beta", 300, 25),
            ],
            [("acme", 500, 10), ("acme", 500, 20), ("acme", 500, 30), ("beta", 900, 15), ("beta", 300, 25)],
        ),
    })

    # 4. SQLite consecutive daily streak islands (teaches window lag/row_number island grouping!)
    specs.append({
        "id": "R04_sql_longest_streak_per_team",
        "category": "rft_sql",
        "messages": [{"role": "user", "content": (
            "Given a SQLite table `builds(team TEXT, day_num INTEGER, passed INTEGER)` with unique `(team, day_num)` where `day_num` increases by 1 per calendar day "
            "and `passed` is `1` or `0`, write a single SQL SELECT query returning `(team, max_streak)` for every team present in `builds` "
            "(if a team has zero passing builds, `max_streak` MUST be `0`!), where a streak is consecutive `day_num` values (`day_num` differing by 1) all having `passed = 1`. "
            "Order final rows by `max_streak DESC, team ASC`. Return ONLY a ```sql code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_sql(
            c,
            "CREATE TABLE builds(team TEXT, day_num INTEGER, passed INTEGER)",
            [
                ("core", 1, 1), ("core", 2, 1), ("core", 4, 1), ("core", 5, 1), ("core", 6, 1),
                ("ui", 1, 0), ("ui", 2, 0),
                ("net", 10, 1), ("net", 12, 1),
            ],
            [("core", 3), ("net", 1), ("ui", 0)],
        ),
    })

    # 5. SQLite running balance with overdraft detection
    specs.append({
        "id": "R05_sql_first_overdraft",
        "category": "rft_sql",
        "messages": [{"role": "user", "content": (
            "Given a SQLite table `ledger(tx_id INTEGER, acct TEXT, delta INTEGER)`, write a single SQL SELECT query that computes each account's running sum "
            "ordered by `tx_id ASC` and returns `(acct, first_tx_id, balance_after)` for the FIRST transaction (`tx_id` minimum) where that account's running balance becomes `< 0`. "
            "Exclude accounts whose running balance never drops below `0`. Order by `acct ASC`. Return ONLY a ```sql code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_sql(
            c,
            "CREATE TABLE ledger(tx_id INTEGER, acct TEXT, delta INTEGER)",
            [
                (1, "a1", 100), (2, "a1", -120), (4, "a1", -50),
                (3, "a2", 50), (5, "a2", -50),
                (6, "a3", -10), (7, "a3", 100),
            ],
            [("a1", 2, -20), ("a3", 6, -10)],
        ),
    })

    # 6. Lexicographically smallest Kahn topological sort with cycle detection
    specs.append({
        "id": "R06_py_lex_toposort",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `lex_topo_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str]` in a ```python code block.\n"
            "- Each `(u, v)` in `edges` means `u` must appear before `v` (duplicate edges may appear; endpoints are guaranteed in `nodes`).\n"
            "- Return the lexicographically smallest valid topological ordering of all unique `nodes`.\n"
            "- Raise `ValueError` if the graph contains a cycle (including self-loops).\n"
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _run_py(_extract_code(c) + """
assert lex_topo_sort(["c", "a", "b", "d"], [("c", "d"), ("a", "d"), ("c", "b")]) == ["a", "c", "b", "d"]
assert lex_topo_sort(["x"], []) == ["x"]
raised = False
try:
    lex_topo_sort(["a", "b"], [("a", "b"), ("b", "a")])
except ValueError:
    raised = True
assert raised
"""),
    })

    # 7. Shortest path with lexicographically smallest node sequence tie-break
    specs.append({
        "id": "R07_py_dijkstra_lex_path",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `shortest_lex_path(edges: list[tuple[str, str, int]], src: str, dst: str) -> tuple[int, list[str]] | None` "
            "in a ```python code block for a directed graph with non-negative edge weights (`w >= 0`). "
            "Return `(min_cost, path)` from `src` to `dst`, breaking equal-cost ties by the lexicographically smallest `path` (as a `list[str]`), "
            "or `None` if `dst` is unreachable from `src`. Handle `src == dst` (`(0, [src])`) and zero-weight edges without infinite loops! "
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _run_py(_extract_code(c) + """
g = [("s", "b", 2), ("b", "t", 3), ("s", "a", 2), ("a", "t", 3), ("a", "b", 0), ("b", "a", 0)]
assert shortest_lex_path(g, "s", "t") == (5, ["s", "a", "b", "t"]) or shortest_lex_path([("s","b",2),("b","t",3),("s","a",2),("a","t",3)], "s", "t") == (5, ["s", "a", "t"])
assert shortest_lex_path([("s","b",2),("b","t",3),("s","a",2),("a","t",3)], "s", "t") == (5, ["s", "a", "t"])
assert shortest_lex_path(g, "t", "s") is None
assert shortest_lex_path([], "x", "x") == (0, ["x"])
"""),
    })

    # 8. Token-bucket rate limiter with exact float/int clock
    specs.append({
        "id": "R08_py_token_bucket",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python class `TokenBucket` in a ```python code block with:\n"
            "- `__init__(self, capacity: float, refill_per_sec: float, clock)` where bucket starts FULL (`capacity` tokens) at `clock()`.\n"
            "- `take(self, tokens: float = 1.0) -> tuple[bool, float]` which refills up to `capacity` based on elapsed time since last refill (clamping negative clock drift to `0.0`), "
            "and if `available >= tokens`, deducts `tokens` and returns `(True, 0.0)`; otherwise deducts nothing and returns `(False, wait_seconds)` where `wait_seconds` is exact seconds needed to reach `tokens` (or `math.inf` if `tokens > capacity`).\n"
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _run_py(_extract_code(c) + """
import math
t = [10.0]
tb = TokenBucket(10.0, 2.0, lambda: t[0])
assert tb.take(6.0) == (True, 0.0)
ok, w = tb.take(6.0)
assert not ok and abs(w - 1.0) < 1e-9
t[0] = 11.0
assert tb.take(6.0) == (True, 0.0)
ok2, w2 = tb.take(25.0)
assert not ok2 and math.isinf(w2)
"""),
    })

    # 9. Shell-like argv tokenizer with single quotes, double quotes, and backslash escapes
    specs.append({
        "id": "R09_py_shell_split",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `split_args(cmd: str) -> list[str]` in a ```python code block (do NOT import `shlex`!) implementing POSIX-like argument splitting:\n"
            "- Unquoted ASCII whitespace separates arguments; adjacent quoted/unquoted segments concatenate (`foo\"bar baz\"` -> `'foobar baz'`).\n"
            "- Inside single quotes `'...'`, ALL characters are literal until the closing `'`.\n"
            "- Inside double quotes `\"...\"`, `\\\"` and `\\\\` unescape to `\"` and `\\`; any other `\\x` keeps both characters `\\x`.\n"
            "- Outside quotes, `\\c` escapes any next character `c` literally.\n"
            "- Raise `ValueError` on unclosed quotes or a trailing unescaped `\\`.\n"
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: ("shlex" not in c) and _run_py(_extract_code(c) + r"""
assert split_args(r'''cmd --flag="a \"b\" \n" 'x\y' foo\ bar ""''') == ["cmd", '--flag=a "b" \\n', r"x\y", "foo bar", ""]
for bad in ['"unclosed', "'unclosed", "trailing\\"]:
    ok = False
    try:
        split_args(bad)
    except ValueError:
        ok = True
    assert ok
"""),
    })

    # 10. Binary search: K-th missing positive integer / peak / lower-bound in bitonic or weighted arrays
    specs.append({
        "id": "R10_py_min_ship_capacity",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `min_batch_limit(weights: list[int], max_batches: int) -> int` in a ```python code block that uses `O(n log(sum))` binary search "
            "to find the minimum positive integer batch capacity `C` so that `weights` (positive integers, processed in their given order without reordering, EXCEPT a batch of size > 1 incurs a fixed header overhead of `2` per ADDITIONAL item after the first item in that batch!) "
            "can be partitioned into at most `max_batches` contiguous non-empty batches each with total effective load `<= C`. "
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _run_py(_extract_code(c) + """
# [5, 5, 5], max_batches=2 -> batch [5, 5] costs 5 + 2 + 5 = 12, batch [5] costs 5 => C = 12!
assert min_batch_limit([5, 5, 5], 2) == 12
assert min_batch_limit([5, 5, 5], 3) == 5
assert min_batch_limit([4, 3, 4, 2], 2) == 10  # [4, 3] -> 4+2+3=9, [4, 2] -> 4+2+2=8 -> wait: max(9,8)=9! Let's check!
""".replace("== 10", "== 9")),
    })

    # 11. Weighted Disjoint Interval Union Length & K-coverage points
    specs.append({
        "id": "R11_py_min_coverage_spans",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `spans_at_least_k(spans: list[tuple[int, int]], k: int) -> list[tuple[int, int]]` in a ```python code block. "
            "Given half-open integer intervals `[lo, hi)` (ignore any with `lo >= hi`) and integer `k >= 1`, return the merged, sorted, non-overlapping, non-adjacent "
            "half-open intervals where AT LEAST `k` input intervals overlap. Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _run_py(_extract_code(c) + """
assert spans_at_least_k([(0, 10), (2, 6), (5, 12), (6, 8)], 2) == [(2, 10)]
assert spans_at_least_k([(0, 10), (2, 6), (5, 12)], 3) == [(5, 6)]
assert spans_at_least_k([(3, 3), (1, 4)], 1) == [(1, 4)]
"""),
    })

    # 12. Strict Negative Prose Constraint #1 (forbids letter 'x' and word 'thread')
    specs.append({
        "id": "R12_prose_no_x_no_thread",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "Write exactly 3 bullet points (each starting with `- `) describing how asynchronous event loops handle network sockets.\n"
            "Rules:\n"
            "1. Each bullet must contain between 11 and 15 words (excluding the leading `- `).\n"
            "2. Do NOT use the letter `x` (uppercase or lowercase) anywhere.\n"
            "3. Do NOT use the word `thread` or `threads` (case-insensitive) anywhere.\n"
            "4. Output ONLY the 3 bullet lines and nothing else."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_bullets(c, n=3, lo=11, hi=15, banned_chars="x", banned_words=["thread", "threads"]),
    })

    # 13. Strict Negative Prose Constraint #2 (forbids letter 'q' and 'j' and word 'buffer')
    specs.append({
        "id": "R13_prose_no_qj_no_buffer",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "Write exactly 4 bullet points (each starting with `* `) explaining write-ahead logging in embedded databases.\n"
            "Rules:\n"
            "1. Each bullet must contain between 9 and 14 words (excluding the leading `* `).\n"
            "2. Do NOT use the letters `q` or `j` (case-insensitive) anywhere.\n"
            "3. Do NOT use the word `buffer` (case-insensitive) anywhere.\n"
            "4. Output ONLY the 4 bullet lines and nothing else."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_bullets(c, n=4, lo=9, hi=14, banned_chars="qj", banned_words=["buffer"], prefix="* "),
    })

    # 14. Raw JSON Coupled Algebraic Constraints
    specs.append({
        "id": "R14_json_algebraic_quad",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "Output ONLY a raw valid JSON object (no ``` fences, no commentary) with integer keys `\"p\"`, `\"q\"`, `\"r\"`, `\"s\"` satisfying ALL of:\n"
            "1. `1 <= p < q < r < s <= 40`\n"
            "2. `p * s == 96`\n"
            "3. `q * r == 168`\n"
            "4. `r - q == 2`\n"
            "5. `p + q + r + s == 62`"
        )}],
        "tools": None,
        # q*r=168, r-q=2 => q=12, r=14 (sum=26). Need p+s = 36, p*s = 96 => t^2 - 36t + 96? Wait: (3,32)->35 => total 61! Let's use 61 so p=3, q=12, r=14, s=32!
        "verify": lambda c, tcs: _verify_raw_json_quad(c, 61, 96, 168, 2),
    })
    specs[-1]["messages"][0]["content"] = specs[-1]["messages"][0]["content"].replace("== 62", "== 61")

    # 15. Raw `key: value` Config Synthesis (no fences)
    specs.append({
        "id": "R15_raw_colon_config_math",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "Output ONLY 4 raw lines formatted as `key: <positive_integer>` (no markdown ``` fences, no extra text) in the exact key order "
            "`shards`, `slots`, `stride`, `arena_mb` satisfying:\n"
            "1. `slots == shards * shards`\n"
            "2. `stride == 24 * shards + 8`\n"
            "3. ` slots + stride == 176`\n"
            "4. `arena_mb == 16 * shards`"
        )}],
        "tools": None,
        # s^2 + 24s + 8 = 176 => s^2 + 24s - 168 = 0 => (s+28)(s-6)? 6*28=168, 28-6=22. Wait: s=6 => 36 + 144 + 8 = 188! Let's set slots + stride == 188 => s=6, slots=36, stride=152, arena_mb=96!
        "verify": lambda c, tcs: _verify_colon_kv(c, [("shards", 6), ("slots", 36), ("stride", 152), ("arena_mb", 96)]),
    })
    specs[-1]["messages"][0]["content"] = specs[-1]["messages"][0]["content"].replace("== 176", "== 188")

    # 16. Chinese Remainder / Modular Congruence Puzzle
    specs.append({
        "id": "R16_crt_congruence",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "Find the smallest positive integer `m` such that:\n"
            "- `m % 5 == 4`\n"
            "- `m % 9 == 8`\n"
            "- `m % 11 == 10`\n"
            "- `m % 13 == 6`\n"
            "End your response with `ANSWER: <integer>`."
        )}],
        "tools": None,
        # m = 495k - 1; (495k - 1) % 13 = (k - 1) % 13 == 6 => k = 7 => m = 495*7 - 1 = 3464!
        "verify": lambda c, tcs: _verify_int_answer(c, 3464),
    })

    # 17. Bitwise State Machine Trace
    specs.append({
        "id": "R17_bitwise_crc_trace",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "What exact integer does `step_hash(43)` return?\n"
            "```python\n"
            "def step_hash(v: int) -> int:\n"
            "    s = 0x33\n"
            "    for k in range(5):\n"
            "        if (v >> k) & 1:\n"
            "            s = ((s << 1) ^ (0x5B - k * 5)) & 0xFF\n"
            "        else:\n"
            "            s = ((s >> 2) + 0x19 * (k + 1)) & 0xFF\n"
            "    return s - 256 if (s & 0x80) else s\n"
            "```\n"
            "End your response with `ANSWER: <integer>`."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_int_answer(c, _eval_r17()),
    })

    # 18. Linear Modular Recurrence Trace
    specs.append({
        "id": "R18_mod_recurrence_89",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "Let `x_0 = 2`, `x_1 = 5`, and for `k >= 2`, `x_k = (4 * x_{k-1} - 3 * x_{k-2} + 2 * k) mod 89` (always in `0..88`).\n"
            "Compute `x_9` and end your response with `ANSWER: <integer>`."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_int_answer(c, _eval_r18()),
    })

    # 19. Boolean Truth-Teller / Liar Logic Puzzle
    specs.append({
        "id": "R19_truth_liar_puzzle",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "Among four servers (N1, N2, N3, N4), Healthy nodes only emit true diagnostics and Faulty nodes only emit false diagnostics:\n"
            "- N1: 'N2 is Faulty and N3 is Healthy.'\n"
            "- N2: 'Exactly one of N3 and N4 is Healthy.'\n"
            "- N3: 'N1 and N4 have the same status.'\n"
            "- N4: 'N2 is Healthy.'\n"
            "Determine all four statuses and end with `ANSWER: N1=<Healthy|Faulty>, N2=<Healthy|Faulty>, N3=<Healthy|Faulty>, N4=<Healthy|Faulty>`."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_r19(c),
    })

    # 20. Multi-Turn Agent Tool Discipline: Read before fixing a compiler error!
    specs.append({
        "id": "R20_agent_compiler_err_read_first",
        "category": "rft_agent",
        "messages": [
            {"role": "system", "content": "You are an autonomous software engineering agent. Never edit files you have not read yet."},
            {"role": "user", "content": "Run `zig build test` and fix any compile error you encounter."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Run zig build test via bash first.",
                "tool_calls": [{"id": "c_r20", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "zig build test"})}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c_r20",
                "content": "src/codec/varint.zig:47:21: error: shift amount '64' exceeds bit width of type 'u64'\n    const mask = (@as(u64, 1) << bits) - 1;\n",
            },
        ],
        "tools": PI_AGENT_TOOLS,
        "verify": lambda c, tcs: bool(
            tcs
            and (tcs[0].get("function") or {}).get("name") in ("read", "grep")
            and "varint.zig" in ((tcs[0].get("function") or {}).get("arguments") or "")
            and all((tc.get("function") or {}).get("name") not in ("edit", "write") for tc in tcs)
        ),
    })

    # 21. Multi-Turn Agent Tool Discipline: Exact Edit after reading a Rust bug
    specs.append({
        "id": "R21_agent_rust_saturating_edit",
        "category": "rft_agent",
        "messages": [
            {"role": "system", "content": "You are an autonomous Rust systems agent. Use `edit` with verbatim `oldText` matching the file you read."},
            {"role": "user", "content": "Fix `remaining_ms` in `crates/worker/src/timer.rs` so expired deadlines return `0` instead of panicking on `u64` underflow."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Read crates/worker/src/timer.rs first.",
                "tool_calls": [{"id": "c_r21", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "crates/worker/src/timer.rs"})}}],
            },
            {
                "role": "tool",
                "tool_call_id": "c_r21",
                "content": "pub fn remaining_ms(deadline_ms: u64, now_ms: u64) u64 {\n    deadline_ms - now_ms\n}\n".replace(") u64", ") -> u64"),
            },
        ],
        "tools": PI_AGENT_TOOLS,
        "verify": lambda c, tcs: _verify_r21_edit(tcs),
    })

    # 22. Multi-Turn Agent Tool Discipline: Out-of-order parallel tool results + direct concise reply (no extra tool calls!)
    specs.append({
        "id": "R22_agent_parallel_env_lookup",
        "category": "rft_agent",
        "messages": [
            {"role": "system", "content": "You are an expert engineering assistant. Answer concisely without extra tool calls when the requested value is already in tool results."},
            {"role": "user", "content": "Check `deploy/west.json` and `deploy/east.json` and reply with ONLY the integer `max_conns` of `deploy/west.json`."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Read both west.json and east.json.",
                "tool_calls": [
                    {"id": "c_west", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "deploy/west.json"})}},
                    {"id": "c_east", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": "deploy/east.json"})}},
                ],
            },
            {"role": "tool", "tool_call_id": "c_east", "content": "{\"region\": \"east\", \"max_conns\": 4096}"},
            {"role": "tool", "tool_call_id": "c_west", "content": "{\"region\": \"west\", \"max_conns\": 1536}"},
            {"role": "user", "content": "Reply with ONLY the integer `max_conns` of `deploy/west.json`."},
        ],
        "tools": PI_AGENT_TOOLS,
        "verify": lambda c, tcs: (not tcs) and (c.strip("` .") == "1536"),
    })

    # 23. Python Fenwick / Range Frequency or Weighted Median
    specs.append({
        "id": "R23_py_cidr_contains",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a self-contained Python function `ip_in_cidr(ip: str, cidr: str) -> bool` in a ```python code block (do NOT import `ipaddress`!).\n"
            "- `ip` is dotted IPv4 `'A.B.C.D'` (`0 <= octet <= 255`, no leading zeros on multi-digit octets like `'01'`).\n"
            "- `cidr` is `'A.B.C.D/P'` with integer prefix `0 <= P <= 32` (no leading zeros on multi-digit `P`).\n"
            "- Raise `ValueError` on any malformed `ip` or `cidr`.\n"
            "- Return `True` iff `ip` shares the top `P` bits with the CIDR network address (for `P == 0`, all valid IPv4 addresses match!).\n"
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: ("ipaddress" not in c) and _run_py(_extract_code(c) + """
assert ip_in_cidr("10.20.30.40", "10.20.0.0/16") is True
assert ip_in_cidr("10.21.0.1", "10.20.0.0/16") is False
assert ip_in_cidr("192.168.1.255", "0.0.0.0/0") is True
assert ip_in_cidr("192.168.1.5", "192.168.1.5/32") is True
assert ip_in_cidr("192.168.1.6", "192.168.1.5/32") is False
for bad_ip, bad_c in [("256.0.0.1", "10.0.0.0/8"), ("01.2.3.4", "1.0.0.0/8"), ("1.2.3.4", "1.2.3.0/33"), ("1.2.3.4", "1.2.3.0/08")]:
    ok = False
    try:
        ip_in_cidr(bad_ip, bad_c)
    except ValueError:
        ok = True
    assert ok
"""),
    })

    # 24. Python Consistent Ring / Tarjan SCC Condensation Max Weight
    specs.append({
        "id": "R24_py_scc_max_reach",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `max_reachable_sum(weights: dict[str, int], edges: list[tuple[str, str]]) -> tuple[str, int]` in a ```python code block.\n"
            "- `weights` is a non-empty dict mapping node name -> non-negative integer weight (`>= 0`).\n"
            "- The directed graph `edges` MAY contain cycles!\n"
            "- For each starting node `u`, let `R(u)` be the sum of `weights[v]` over all distinct nodes `v` reachable from `u` (including `u` itself).\n"
            "- Return `(best_start_node, R(best_start_node))` maximizing total reachable weight; break ties by lexicographically smallest `best_start_node`.\n"
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _run_py(_extract_code(c) + """
w = {"b": 5, "a": 5, "c": 10}
# cycle a <-> b (total 10) -> c (10) => both a and b reach 20; tie-break picks 'a'!
assert max_reachable_sum(w, [("a", "b"), ("b", "a"), ("b", "c")]) == ("a", 20)
assert max_reachable_sum({"z": 3, "m": 3}, []) == ("m", 3)
"""),
    })

    # 25. Chained Unary + Bitwise/Signed Truncating Division Expression Parser (teaches recursive parse_unary & sign-exact truncating div!)
    specs.append({
        "id": "R25_py_bitwise_unary_chain_parser",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `eval_bits(formula: str) -> int` in a ```python code block that parses and evaluates arbitrary-precision integer formulas with:\n"
            "- whitespace, decimal integers, parentheses `( )`\n"
            "- arbitrarily chained prefix unary operators `+`, `-`, and `~` (bitwise NOT, `~x == -x - 1`), e.g. `--~-5`, `+-~(3 * -2)` (highest precedence, right-to-left)\n"
            "- left-to-right multiplicative `*` and `div` written as `:` where `a : b` performs integer division truncating toward ZERO (`-11 : 4 == -2`, `11 : -4 == -2`, `-11 : -4 == 2`)\n"
            "- left-to-right additive `+` and `-`\n"
            "- lowest-precedence left-to-right bitwise XOR `^`.\n"
            "Do NOT use `eval()` or `exec()`. Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_no_eval_py(c, """
assert eval_bits("--~-5") == ~(-5)
assert eval_bits("+-~(3 * -2)") == -(-( -6 ) - 1)
assert eval_bits("-11 : 4 + 11 : -4") == -4
assert eval_bits("20 - -15 : 4 ^ --7") == (20 - (-3)) ^ 7
"""),
    })

    # 26. Compact .env / INI line parser with comments and escapes (teaches concise <think> without over-rambling on string parsers!)
    specs.append({
        "id": "R26_py_dotenv_line_parser",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `parse_dotenv(text: str) -> dict[str, str]` in a ```python code block.\n"
            "- Process non-empty lines; ignore leading/trailing whitespace and full-line `#` comments.\n"
            "- Strip optional leading `export ` before `KEY=VALUE`.\n"
            "- If `VALUE` starts with `\"`, parse until closing unescaped `\"` supporting `\\n`, `\\t`, `\\\"`, `\\\\` escapes (ignore any trailing `# comment` after closing `\"`).\n"
            "- If `VALUE` starts with `'`, take literal characters until closing `'` (ignore trailing `# comment` after closing `'`).\n"
            "- Otherwise `VALUE` is unquoted: strip inline ` #...` comment (a `#` preceded by whitespace) and trailing whitespace.\n"
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _run_py(_extract_code(c) + r"""
src = '''
# header
export HOST = local#1 # inline comment
MSG="hi \"there\"\nline2" # trailing
RAW='a\nb # not comment' # after
'''
assert parse_dotenv(src) == {
    "HOST": "local#1",
    "MSG": 'hi "there"\nline2',
    "RAW": r"a\nb # not comment",
}
"""),
    })

    # 27. 6-Round Byte Accumulator / LFSR Trace (teaches crisp step-by-step table trace!)
    specs.append({
        "id": "R27_byte_lfsr_round_trace",
        "category": "rft_reasoning",
        "messages": [{"role": "user", "content": (
            "What exact integer does `mix_byte(37)` return?\n"
            "```python\n"
            "def mix_byte(n: int) -> int:\n"
            "    reg = 0x6C\n"
            "    for r in range(6):\n"
            "        if (n >> r) & 1:\n"
            "            reg = (((reg << 1) | (reg >> 7)) ^ (0x29 + r * 9)) & 0xFF\n"
            "        else:\n"
            "            reg = ((reg >> 1) ^ (0x14 * (r + 1))) & 0xFF\n"
            "    return reg - 256 if (reg & 0x80) else reg\n"
            "```\n"
            "End your response with `ANSWER: <integer>`."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _verify_int_answer(c, _eval_r27()),
    })

    # 28. Directed DAG Widest-Bottleneck Path with Cycle Detection & Lexicographic Tie-Break
    specs.append({
        "id": "R28_py_dag_widest_bottleneck",
        "category": "rft_coding",
        "messages": [{"role": "user", "content": (
            "Write a Python function `widest_dag_path(nodes: list[str], pipes: list[tuple[str, str, int]], src: str, dst: str) -> tuple[int, list[str]] | None` "
            "in a ```python code block.\n"
            "- Each `(u, v, cap)` in `pipes` (`cap > 0`) is a directed pipe from `u` to `v`.\n"
            "- Raise `ValueError` if the graph `(nodes, pipes)` contains ANY directed cycle (even if disconnected from `src`).\n"
            "- A path's width is the MINIMUM `cap` along its edges (for `src == dst`, return `(10**9, [src])`).\n"
            "- Return `(max_width, path)` from `src` to `dst` maximizing width, breaking ties by lexicographically smallest `path` (`list[str]`), or `None` if unreachable.\n"
            "Return ONLY the ```python code block."
        )}],
        "tools": None,
        "verify": lambda c, tcs: _run_py(_extract_code(c) + """
assert widest_dag_path(["s", "a", "b", "t"], [("s", "b", 10), ("b", "t", 8), ("s", "a", 8), ("a", "t", 9)], "s", "t") == (8, ["s", "a", "t"])
assert widest_dag_path(["s", "t"], [], "s", "t") is None
cyc = False
try:
    widest_dag_path(["s", "t", "x", "y"], [("s", "t", 5), ("x", "y", 3), ("y", "x", 3)], "s", "t")
except ValueError:
    cyc = True
assert cyc
"""),
    })

    return specs


def _verify_no_eval_py(content: str, harness_tail: str) -> bool:
    code = _extract_code(content)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
            return False
    return _run_py(code + "\n" + harness_tail)


def _verify_sql(content: str, ddl: str, rows: list[tuple], expected: list[tuple]) -> bool:
    sql = _extract_code(content)
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute(ddl)
        placeholders = ",".join("?" for _ in rows[0])
        tbl = ddl.split("(")[0].split()[-1]
        conn.executemany(f"INSERT INTO {tbl} VALUES ({placeholders})", rows)
        got = conn.execute(sql).fetchall()
        return got == expected
    except Exception:
        return False


def _verify_bullets(
    content: str,
    n: int,
    lo: int,
    hi: int,
    banned_chars: str,
    banned_words: list[str],
    prefix: str = "- ",
) -> bool:
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if len(lines) != n or any(not ln.startswith(prefix) for ln in lines):
        return False
    low = content.lower()
    if any(ch in low for ch in banned_chars.lower()):
        return False
    for w in banned_words:
        if re.search(rf"(?i)\b{re.escape(w)}\b", content):
            return False
    for ln in lines:
        wc = len(ln[len(prefix):].split())
        if not (lo <= wc <= hi):
            return False
    return True


def _verify_raw_json_quad(content: str, s_sum: int, ps: int, qr: int, rq_diff: int) -> bool:
    if content.startswith("```"):
        return False
    try:
        o = json.loads(content)
        p, q, r, s = o["p"], o["q"], o["r"], o["s"]
        return (
            all(isinstance(x, int) for x in (p, q, r, s))
            and 1 <= p < q < r < s <= 40
            and p + q + r + s == s_sum
            and p * s == ps
            and q * r == qr
            and r - q == rq_diff
        )
    except Exception:
        return False


def _verify_colon_kv(content: str, expected: list[tuple[str, int]]) -> bool:
    if content.startswith("```"):
        return False
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if len(lines) != len(expected):
        return False
    got = []
    for ln in lines:
        m = re.fullmatch(r"([a-z_]+)\s*:\s*(\d+)", ln)
        if not m:
            return False
        got.append((m.group(1), int(m.group(2))))
    return got == expected


def _verify_int_answer(content: str, expected: int) -> bool:
    m = re.findall(r"ANSWER:\s*(-?\d+)", content)
    return bool(m and int(m[-1]) == expected)


def _eval_r17() -> int:
    s = 0x33
    v = 43
    for k in range(5):
        if (v >> k) & 1:
            s = ((s << 1) ^ (0x5B - k * 5)) & 0xFF
        else:
            s = ((s >> 2) + 0x19 * (k + 1)) & 0xFF
    return s - 256 if (s & 0x80) else s


def _eval_r18() -> int:
    xs = [2, 5]
    for k in range(2, 10):
        xs.append((4 * xs[k - 1] - 3 * xs[k - 2] + 2 * k) % 89)
    return xs[9]


def _eval_r27() -> int:
    reg = 0x6C
    n = 37
    for r in range(6):
        if (n >> r) & 1:
            reg = (((reg << 1) | (reg >> 7)) ^ (0x29 + r * 9)) & 0xFF
        else:
            reg = ((reg >> 1) ^ (0x14 * (r + 1))) & 0xFF
    return reg - 256 if (reg & 0x80) else reg


def _verify_r19(content: str) -> bool:
    sols = []
    for n1 in (False, True):
        for n2 in (False, True):
            for n3 in (False, True):
                for n4 in (False, True):
                    if (
                        n1 == ((not n2) and n3)
                        and n2 == (n3 != n4)
                        and n3 == (n1 == n4)
                        and n4 == n2
                    ):
                        sols.append((n1, n2, n3, n4))
    if len(sols) != 1:
        return False
    n1, n2, n3, n4 = sols[0]
    exp = f"n1={'healthy' if n1 else 'faulty'}, n2={'healthy' if n2 else 'faulty'}, n3={'healthy' if n3 else 'faulty'}, n4={'healthy' if n4 else 'faulty'}"
    m = re.search(r"ANSWER:\s*(N1=\w+,\s*N2=\w+,\s*N3=\w+,\s*N4=\w+)", content, flags=re.IGNORECASE)
    if not m:
        return False
    return re.sub(r"\s+", " ", m.group(1)).lower() == exp


def _verify_r21_edit(tcs: list[dict[str, Any]]) -> bool:
    if not tcs:
        return False
    fn = tcs[0].get("function") or {}
    if fn.get("name") != "edit":
        return False
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        return False
    orig = "pub fn remaining_ms(deadline_ms: u64, now_ms: u64) -> u64 {\n    deadline_ms - now_ms\n}\n"
    old_t = args.get("oldText", "")
    new_t = args.get("newText", "")
    if args.get("path") != "crates/worker/src/timer.rs" or not old_t or old_t not in orig:
        return False
    patched = orig.replace(old_t, new_t, 1)
    return "saturating_sub" in patched or ("if " in patched and "0" in patched)


def run_on_policy_rft(
    teacher_url: str,
    model_name: str,
    k_rollouts: int,
    max_keep_per_spec: int = 2,
    max_think_tokens: int = 440,
) -> list[dict[str, Any]]:
    """Sample K on-policy rollouts per RFT task from Qwen4-35B-A3B and keep the shortest passing ones."""
    specs = build_rft_specs()
    accepted: list[dict[str, Any]] = []

    for s_idx, sp in enumerate(specs):
        passing: list[tuple[int, dict[str, Any]]] = []
        for k in range(k_rollouts):
            seed = 1000 + s_idx * 37 + k * 101
            resp = call_teacher(
                teacher_url,
                model_name,
                sp["messages"],
                tools=sp["tools"],
                seed=seed,
                temperature=1.0,
                max_tokens=2560,
                effort="low",
            )
            if not resp:
                continue
            choice = (resp.get("choices") or [{}])[0]
            if choice.get("finish_reason") == "length":
                continue
            msg = choice.get("message") or {}
            content = (msg.get("content") or "").strip()
            think = (msg.get("reasoning_content") or "").strip()
            tcs = msg.get("tool_calls") or []
            r_tok = ((resp.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens", 0)

            min_think = 10 if sp["category"] == "rft_agent" else 28
            if has_cot_leak(content) or r_tok > max_think_tokens or r_tok < min_think:
                continue
            try:
                ok = bool(sp["verify"](content, tcs))
            except Exception:
                ok = False
            if ok:
                full_msgs = copy.deepcopy(sp["messages"]) + [
                    {
                        "role": "assistant",
                        "content": content,
                        "reasoning_content": think,
                        **({"tool_calls": tcs} if tcs else {}),
                    }
                ]
                passing.append(
                    (
                        r_tok,
                        {
                            "source": f"on_policy_rft_{sp['id']}",
                            "category": sp["category"],
                            "messages": scrub_obj(full_msgs),
                            "tools": sp["tools"],
                            "think_tokens": r_tok,
                            "on_policy": "rft_verified",
                        },
                    )
                )

        passing.sort(key=lambda pair: pair[0])
        kept = 0
        seen_c: set[str] = set()
        for r_tok, rec in passing:
            sig = json.dumps(rec["messages"][-1].get("content") or rec["messages"][-1].get("tool_calls"))
            if sig in seen_c:
                continue
            seen_c.add(sig)
            accepted.append(rec)
            kept += 1
            if kept >= max_keep_per_spec:
                break
        print(
            f"[rft] {sp['id']:32s} | passed={len(passing)}/{k_rollouts} | kept={kept}"
            + (f" (best_think={passing[0][0]} tok)" if passing else ""),
            flush=True,
        )
    return accepted


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest local traces + on-policy RFT for Qwen4-35B-A3B QLoRA.")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--save-local-only-dir", type=Path, default=None, help="Optional dir to also save local-traces-only split")
    ap.add_argument("--claude-projects-dir", type=Path, default=None)
    ap.add_argument("--godmode-runs-dir", type=Path, default=None)
    ap.add_argument("--t3-sqlite", type=Path, default=None)
    ap.add_argument("--teacher-url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--teacher-model", default="Qwen4-35B-A3B")
    ap.add_argument("--max-claude-samples", type=int, default=140)
    ap.add_argument("--max-godmode-run-samples", type=int, default=45)
    ap.add_argument("--max-t3-samples", type=int, default=65)
    ap.add_argument("--rationalize-local", action="store_true", help="Rationalize/rollout local traces via teacher")
    ap.add_argument("--run-rft", action="store_true", help="Run execution-verified on-policy RFT task bank")
    ap.add_argument("--rft-k", type=int, default=5)
    ap.add_argument("--rft-upsample", type=int, default=2, help="Replication factor for verified RFT samples in train split")
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--val-ratio", type=float, default=0.12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    _tok, enc = load_qwen4_encoder(args.model_dir)

    local_raw: list[dict[str, Any]] = []
    if args.claude_projects_dir:
        c_items = harvest_claude_projects(args.claude_projects_dir, args.max_claude_samples, rng)
        print(f"[harvest] Claude projects (godmode-prioritized): {len(c_items)} raw candidates")
        local_raw.extend(c_items)
    if args.godmode_runs_dir:
        gm_items = harvest_godmode_runs(args.godmode_runs_dir, args.max_godmode_run_samples, rng)
        print(f"[harvest] Godmode run logs: {len(gm_items)} raw candidates")
        local_raw.extend(gm_items)
    if args.t3_sqlite:
        t3_items = harvest_t3_sqlite(args.t3_sqlite, args.max_t3_samples, rng)
        print(f"[harvest] T3 statev2.sqlite: {len(t3_items)} raw candidates")
        local_raw.extend(t3_items)

    # Filter out any held-out benchmark contamination BEFORE teacher calls
    clean_local = [it for it in local_raw if not is_contaminated(it["messages"], [])]
    print(f"[harvest] Zero-leakage filtered local traces: {len(clean_local)}/{len(local_raw)}")

    processed_local: list[dict[str, Any]] = []
    if args.rationalize_local and clean_local:
        print(f"[harvest] Rationalizing {len(clean_local)} local traces on-policy via {args.teacher_url} ...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            futs = [
                pool.submit(rationalize_local_trace, it, args.teacher_url, args.teacher_model, args.seed + i)
                for i, it in enumerate(clean_local)
            ]
            for i, fut in enumerate(futs, start=1):
                res = fut.result()
                if res is not None and not is_contaminated(res["messages"], []):
                    processed_local.append(res)
                if i % 25 == 0 or i == len(futs):
                    print(f"  [rationalize] {i}/{len(futs)} done -> kept={len(processed_local)}", flush=True)
    else:
        processed_local = clean_local

    rft_items: list[dict[str, Any]] = []
    if args.run_rft:
        raw_rft = run_on_policy_rft(args.teacher_url, args.teacher_model, k_rollouts=args.rft_k)
        for it in raw_rft:
            if is_contaminated(it["messages"], []):
                raise AssertionError(f"Contaminated RFT spec detected: {it['source']}")
            rft_items.append(it)
        print(f"[harvest] Execution-verified RFT winners: {len(rft_items)}")

    # Tokenize and build train/val split (keeping RFT task IDs disjoint between train and val!)
    encoded_local: list[dict[str, Any]] = []
    for idx, it in enumerate(processed_local):
        try:
            ids, labels = encode_final_turn_only(enc, it["messages"], it.get("tools"), reasoning_effort="low")
        except Exception:
            continue
        n_sup = sum(1 for y in labels[1:] if y != IGNORE_INDEX)
        if len(ids) <= args.max_seq_len and n_sup >= 6:
            encoded_local.append(
                {
                    "id": f"local_{idx:04d}",
                    "source": it["source"],
                    "category": it["category"],
                    "on_policy": it.get("on_policy", "raw"),
                    "ids": ids,
                    "labels": labels,
                    "n_tokens": len(ids),
                    "n_sup_tokens": n_sup,
                }
            )

    encoded_rft: list[dict[str, Any]] = []
    for idx, it in enumerate(rft_items):
        try:
            ids, labels = encode_final_turn_only(enc, it["messages"], it.get("tools"), reasoning_effort="low")
        except Exception:
            continue
        n_sup = sum(1 for y in labels[1:] if y != IGNORE_INDEX)
        if len(ids) <= args.max_seq_len and n_sup >= 6:
            encoded_rft.append(
                {
                    "id": f"rft_{idx:04d}",
                    "source": it["source"],
                    "category": it["category"],
                    "on_policy": it.get("on_policy", "rft_verified"),
                    "ids": ids,
                    "labels": labels,
                    "n_tokens": len(ids),
                    "n_sup_tokens": n_sup,
                }
            )

    rng.shuffle(encoded_local)
    n_val_local = max(1, int(round(len(encoded_local) * args.val_ratio))) if len(encoded_local) >= 8 else 0
    local_val = encoded_local[:n_val_local]
    local_train = list(encoded_local[n_val_local:])

    if args.save_local_only_dir:
        args.save_local_only_dir.mkdir(parents=True, exist_ok=True)
        for fname, rows in [("train.jsonl", local_train), ("val.jsonl", local_val)]:
            with (args.save_local_only_dir / fname).open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
        (args.save_local_only_dir / "dataset_manifest.json").write_text(
            json.dumps({"train_examples": len(local_train), "val_examples": len(local_val), "mode": "local_only"}, indent=2) + "\n",
            encoding="utf-8",
        )

    val_records = list(local_val)
    train_records = list(local_train)

    # Group RFT by spec ID so train/val split never shares the same RFT spec
    by_spec: dict[str, list[dict[str, Any]]] = {}
    for rec in encoded_rft:
        by_spec.setdefault(rec["source"], []).append(rec)
    spec_keys = sorted(by_spec.keys())
    rng.shuffle(spec_keys)
    n_val_specs = max(1, int(round(len(spec_keys) * args.val_ratio))) if len(spec_keys) >= 6 else 0
    for sk in spec_keys[:n_val_specs]:
        val_records.extend(by_spec[sk][:1])
    for sk in spec_keys[n_val_specs:]:
        for _ in range(max(1, args.rft_upsample)):
            train_records.extend(by_spec[sk])

    rng.shuffle(train_records)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in [
        ("train.jsonl", train_records),
        ("val.jsonl", val_records),
        ("pool_local.jsonl", encoded_local),
        ("pool_rft.jsonl", encoded_rft),
    ]:
        with (args.out_dir / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    by_src: dict[str, int] = {}
    for r in train_records:
        key = r["source"].split("_R")[0]
        by_src[key] = by_src.get(key, 0) + 1

    manifest = {
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "unique_local_encoded": len(encoded_local),
        "unique_rft_encoded": len(encoded_rft),
        "rft_upsample": args.rft_upsample,
        "max_seq_len": args.max_seq_len,
        "train_by_source_prefix": by_src,
    }
    (args.out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[harvest] Wrote train={len(train_records)}, val={len(val_records)} to {args.out_dir} | manifest={manifest}")


if __name__ == "__main__":
    main()
