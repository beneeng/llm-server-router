#!/usr/bin/env python3
"""Peak memory and run time of an upscaler at growing output sizes.

Starts the model's backend on port 6399 (the router is not involved; do not load
other models meanwhile) and sends one request per RUN, "SCALE:OUTPUT_MEGAPIXELS":

    caffeinate -di scripts/measure_upscale.py --model hat-l --photo photo.png 4:4 4:64

Reports the process' physical footprint (includes Metal memory, unlike RSS). The
backend is killed when it passes --abort-gb, free memory drops under --min-free-gb
or swap grows. Use it to set `memory_gb` and `--max-megapixels`.

Run with the tool venv python.
"""
from __future__ import annotations

import argparse
import base64
import io
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

import bench_draft_variants as variants  # noqa: E402
from bench_openai import footprint_gb, thermal_level, wait_until_cool  # noqa: E402

from mlx_server.config import load_config  # noqa: E402

PORT = 6399


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--photo", type=Path, required=True, help="resized to each run's input size")
    parser.add_argument("--abort-gb", type=float, default=90)
    parser.add_argument("--min-free-gb", type=float, default=10)
    parser.add_argument("--save", type=Path, help="directory for the results")
    parser.add_argument("runs", nargs="+", help="SCALE:OUTPUT_MEGAPIXELS")
    args = parser.parse_args()

    model = load_config().model_by_name(args.model)
    if model is None:
        sys.exit(f"unknown model {args.model}")
    model = model.model_copy(update={"port": PORT})
    argv = [*model.server_args(), "--max-megapixels", "1000"]
    photo = Image.open(args.photo).convert("RGB")
    wait_until_cool()

    proc = subprocess.Popen(argv, env=os.environ | model.process_env())
    stop, tripped, peak = threading.Event(), [], [0.0]

    def watch() -> None:
        while not stop.wait(0.2):
            used = footprint_gb(proc.pid)
            peak[0] = max(peak[0], used)
            free = psutil.virtual_memory().available / 2**30
            if used > args.abort_gb or free < args.min_free_gb:
                tripped.append(f"footprint {used:.1f} GB, {free:.1f} GB free")
                proc.kill()
                return

    threading.Thread(target=watch, daemon=True).start()
    threading.Thread(target=variants._swap_watchdog, daemon=True,
                     args=(proc, psutil.swap_memory().used / 2**30, stop, tripped)).start()
    try:
        started = time.time()
        while True:
            if proc.poll() is not None:
                sys.exit(f"backend exited with code {proc.returncode}")
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                time.sleep(0.5)
        print(f"RESULT loaded in {time.time() - started:.1f}s, footprint {footprint_gb(proc.pid):.1f} GB", flush=True)

        for run in args.runs:
            scale, megapixels = (float(x) for x in run.split(":"))
            factor = (megapixels * 1e6 / scale**2 / (photo.width * photo.height)) ** 0.5
            low = photo.resize((round(photo.width * factor), round(photo.height * factor)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            low.save(buf, format="PNG")
            peak[0] = footprint_gb(proc.pid)
            started = time.time()
            response = httpx.post(f"http://127.0.0.1:{PORT}/v1/images/upscale", timeout=None, json={
                "images": [base64.b64encode(buf.getvalue()).decode()],
                "scale": int(scale) if scale.is_integer() else scale})
            seconds = time.time() - started
            if response.status_code != 200:
                print(f"RESULT {run}: HTTP {response.status_code} {response.text[:300]}", flush=True)
                continue
            item = response.json()["data"][0]
            print(f"RESULT {run}: {low.width}x{low.height} -> {item['width']}x{item['height']}"
                  f" in {seconds:.1f}s, peak {peak[0]:.1f} GB, after {footprint_gb(proc.pid):.1f} GB,"
                  f" thermal {thermal_level()}", flush=True)
            if args.save:
                args.save.mkdir(parents=True, exist_ok=True)
                name = f"{args.model}-{item['width']}x{item['height']}"
                (args.save / f"{name}.png").write_bytes(base64.b64decode(item["b64_json"]))
                low.save(args.save / f"{name}-input.png")
    except httpx.TransportError as e:
        print(f"RESULT request failed: {e}", flush=True)
    finally:
        stop.set()
        variants._stop(proc)
        if tripped:
            print(f"RESULT GUARD tripped: {tripped[0]}", flush=True)


if __name__ == "__main__":
    main()
