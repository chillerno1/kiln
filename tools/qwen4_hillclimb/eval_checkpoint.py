#!/usr/bin/env python3
"""
Automated Merge + Temporary Kiln Server + Multi-Seed Held-Out Evaluator for Qwen4-35B-A3B.

Workflow:
  1. Merges a trained QLoRA adapter directory (`adapters.safetensors`) into a zero-copy
     selective `oQ8` checkpoint directory via `merge_oq8.py` (with configurable `--alpha-mult`).
  2. Boots a temporary standalone `kiln qwen4 serve` instance on `--port` (default `18081`)
     matching production serving settings (`--kv-mode q8 --spec dflash2 --effort low --temperature 1.0`).
  3. Runs the held-out evaluation script across `--seeds` (default `42,123` -> 48 trials).
  4. Shuts down the temporary server cleanly and optionally deletes the 20 GiB `qwen4max.weights`
     cache unless `--keep-weights-cache` is specified.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from merge_oq8 import merge_lora_to_oq8


def wait_for_server(port: int, proc: subprocess.Popen, timeout_s: float = 180.0) -> None:
    url = f"http://127.0.0.1:{port}/v1/models"
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"kiln qwen4 serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("data"):
                        return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"Timed out waiting for kiln server on port {port}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge QLoRA -> selective oQ8 -> evaluate in Kiln.")
    ap.add_argument("--name", required=True, help="Evaluation run name")
    ap.add_argument("--kiln-bin", type=Path, required=True, help="Path to ReleaseFast kiln binary")
    ap.add_argument("--base-model", type=Path, required=True, help="Base Qwen4-35B-A3B-oQ4e-mtp dir")
    ap.add_argument("--adapter-dir", type=Path, required=True, help="Trained adapter subdir (e.g. .../best)")
    ap.add_argument("--candidate-dir", type=Path, required=True, help="Destination merged checkpoint dir")
    ap.add_argument("--eval-script", type=Path, required=True, help="Held-out benchmark script")
    ap.add_argument("--alpha-mult", type=float, default=1.0)
    ap.add_argument("--port", type=int, default=18081)
    ap.add_argument("--spec", choices=["dflash2", "mtp", "off"], default="dflash2")
    ap.add_argument("--seeds", default="42,123")
    ap.add_argument("--keep-weights-cache", action="store_true")
    args = ap.parse_args()

    merge_report = merge_lora_to_oq8(
        base_dir=args.base_model,
        adapter_dir=args.adapter_dir,
        out_dir=args.candidate_dir,
        alpha_mult=args.alpha_mult,
        clean_weights_cache=True,
    )

    log_path = args.candidate_dir / f"kiln_serve_{args.name}.log"
    cmd = [
        str(args.kiln_bin.resolve()),
        "qwen4",
        "serve",
        "--model",
        str(args.candidate_dir.resolve()),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--max-batch",
        "2",
        "--ctx",
        "32768",
        "--kv-mode",
        "q8",
        "--spec",
        args.spec,
        "--prefix-cache",
        "16",
        "--effort",
        "low",
        "--temperature",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
    ]

    print(f"[eval_checkpoint] Launching temporary Kiln server on :{args.port} (log: {log_path})")
    log_f = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(args.kiln_bin.resolve().parent.parent.parent),
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    try:
        t_boot = time.monotonic()
        wait_for_server(args.port, proc, timeout_s=210.0)
        print(f"[eval_checkpoint] Server ready on :{args.port} in {time.monotonic() - t_boot:.2f}s (packed qwen4max.weights + loaded GPU trunk)")

        eval_cmd = [
            sys.executable,
            str(args.eval_script.resolve()),
            "--name",
            args.name,
            "--base-url",
            f"http://127.0.0.1:{args.port}/v1",
            "--model",
            "Qwen4-35B-A3B",
            "--seeds",
            args.seeds,
        ]
        subprocess.run(eval_cmd, check=True)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)
        log_f.close()

        if not args.keep_weights_cache:
            w_cache = args.candidate_dir / "qwen4max.weights"
            if w_cache.exists() and not w_cache.is_symlink():
                w_cache.unlink()
                print(f"[eval_checkpoint] Removed temporary 20 GiB cache {w_cache}")
        print(f"[eval_checkpoint] Completed evaluation {args.name} | merge={merge_report}")


if __name__ == "__main__":
    main()
