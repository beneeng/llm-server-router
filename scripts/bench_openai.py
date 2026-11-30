#!/usr/bin/env python3
"""Engine-agnostic speed benchmark: streams from any OpenAI-compatible backend.

`bench_speculative.py` reads mlx-vlm's `timings` object, which MTPLX does not
send. Here everything is timed at the client, so numbers are comparable across
engines and versions. The backend is started cold on its own port with the
argv this repo would use; the router is not involved. **Stop the router first**
(`mlx stop`): it does not know about this process and would happily load a second
large model next to it.

    # Flash-Next on the installed MTPLX vs a trial env
    scripts/bench_openai.py --model qwen3.8-flash-next-mtplx --label v2.12.3
    scripts/bench_openai.py --model qwen3.8-flash-next-mtplx --label v2.13.3 \\
        --binary ~/.local/share/mlx/venvs/mtplx-next/bin/mtplx

Run with the tool venv python (see CLAUDE.md, "Automated tests").
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import httpx
import psutil

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

import bench_draft_variants as variants  # noqa: E402
import bench_speculative  # noqa: E402

from mlx_server.config import ModelConfig, load_config  # noqa: E402

PORT = 6399


@dataclass
class Result:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    ttft_s: float | None = None
    decode_tok_s: float | None = None
    total_s: float | None = None


def collect_stream(lines: Iterable[str], clock: Callable[[], float] = time.perf_counter) -> Result:
    """Fold chat-completion SSE lines into one Result.

    `clock` is read once at the start and once per data line. The first token is
    the first non-empty delta on any channel (reasoning, content or tool call).
    """
    result = Result()
    calls: dict[int, dict] = {}
    start = clock()
    first = last = None
    for line in lines:
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        now = clock()
        data = json.loads(payload)
        if data.get("error"):
            raise RuntimeError(f"backend error: {data['error']}")
        usage = data.get("usage")
        if usage:
            result.prompt_tokens = usage.get("prompt_tokens")
            result.completion_tokens = usage.get("completion_tokens")
            result.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        for choice in data.get("choices") or []:
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            deltas = delta.get("tool_calls") or []
            result.content += text
            result.reasoning += thought
            for part in deltas:
                call = calls.setdefault(part.get("index", 0), {"name": "", "arguments": ""})
                function = part.get("function") or {}
                call["name"] += function.get("name") or ""
                call["arguments"] += function.get("arguments") or ""
            if text or thought or deltas:
                first = now if first is None else first
                last = now
            result.finish_reason = choice.get("finish_reason") or result.finish_reason
        result.total_s = now - start
    result.tool_calls = [calls[i] for i in sorted(calls)]
    if first is not None:
        result.ttft_s = first - start
        if result.completion_tokens and last > first:
            result.decode_tok_s = (result.completion_tokens - 1) / (last - first)
    return result


def request_body(model: ModelConfig, request: dict) -> dict:
    """What the router would send: model defaults, source id, backend rewrite."""
    body = {**(model.defaults.as_request_fields() if model.defaults else {}), **request}
    body["model"] = model.source
    model.resolve_backend().transform_request(body, model)
    return body


def chat(model: ModelConfig, request: dict, *, port: int = PORT, timeout: float = 900.0) -> Result:
    body = request_body(model, request)
    body.update(stream=True, stream_options={"include_usage": True})
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    with httpx.stream("POST", url, json=body, timeout=timeout) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.read()[:400]!r}")
        return collect_stream(response.iter_lines())


def thermal_level() -> int:
    """macOS thermal pressure: 0 nominal, 1 moderate, 2 heavy, 3+ trapping/sleeping."""
    out = subprocess.run(["/usr/bin/notifyutil", "-g", "com.apple.system.thermalpressurelevel"],
                         capture_output=True, text=True, check=True).stdout
    return int(out.split()[-1])


def wait_until_cool(timeout: float = 900.0, level: Callable[[], int] = thermal_level,
                    sleep: Callable[[float], None] = time.sleep,
                    clock: Callable[[], float] = time.monotonic) -> int:
    """Block until thermal pressure is nominal; return the level reached."""
    deadline = clock() + timeout
    while (current := level()) > 0 and clock() < deadline:
        sleep(10.0)
    return current


def footprint_gb(pid: int) -> float:
    """Physical footprint (what Activity Monitor shows), including Metal memory.

    RSS misses most GPU allocations: it showed 42 GB for an 84 GB model.
    """
    buf = (ctypes.c_uint64 * 64)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:
        return 0.0
    return buf[9] / 2**30  # rusage_info_v2.ri_phys_footprint (16-byte uuid, then 7 counters)


@contextlib.contextmanager
def backend(model: ModelConfig, *, label: str, binary: str | None = None,
            extra: list[str] | None = None, min_free_gb: float, port: int = PORT,
            startup_timeout: float = 600.0):
    """Run the model's backend on `port` under the memory and swap guards.

    Waits for nominal thermal pressure first, so variants start from the same
    state. Yields a dict holding the server's peak footprint in GB ("peak_gb")
    and the thermal level at start ("start_thermal").
    """
    deadline = time.time() + variants.GUARD_WAIT_SECONDS
    while (refusal := variants.memory_guard(model, min_free_gb)) and time.time() < deadline:
        time.sleep(5.0)
    if refusal:
        raise RuntimeError(f"refusing to start {model.name}: {refusal}")

    model = model.model_copy(update={"port": port})
    argv = model.server_args()
    if binary:
        argv[0] = str(Path(binary).expanduser())
    argv += extra or []
    env = os.environ | model.resolve_backend().env_vars(model)
    env["APC_ENABLED"] = "0"
    env.pop("APC_DISK_PATH", None)

    log_path = variants.LOG_DIR / f"bench-{label}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"=== {label}: {model.name} (log: {log_path})", file=sys.stderr, flush=True)
    start_thermal = wait_until_cool()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
        stop, tripped = threading.Event(), []
        stats = {"peak_gb": 0.0, "start_thermal": start_thermal}

        def watch_memory() -> None:
            while not stop.wait(1.0):
                stats["peak_gb"] = max(stats["peak_gb"], footprint_gb(proc.pid))

        threading.Thread(target=watch_memory, daemon=True).start()
        threading.Thread(target=variants._swap_watchdog, daemon=True,
                         args=(proc, psutil.swap_memory().used / 2**30, stop, tripped)).start()
        try:
            variants._wait_for_port(port, proc, startup_timeout)
            yield stats
        finally:
            stop.set()
            variants._stop(proc)
            if tripped:
                raise RuntimeError(f"swap grew {tripped[0]:.1f} GB, backend was killed")


def long_prompt(approx_tokens: int, nonce: str) -> str:
    """About `approx_tokens` tokens of real source code, unique per `nonce`."""
    root = Path(__file__).resolve().parent.parent
    sources = sorted(root.glob("mlx_server/**/*.py")) + sorted(root.glob("tests/*.py"))
    text = "\n\n".join(f"### {p.relative_to(root)}\n{p.read_text(errors='ignore')}" for p in sources)
    budget = int(approx_tokens * 3.5)
    copies = [f"## snapshot {i} of run {nonce}\n{text}" for i in range(budget // len(text) + 1)]
    body = f"run {nonce}\n" + "\n\n".join(copies)
    return body[:budget] + "\n\nSummarize what the code above does in four sentences."


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def speed_suite(model: ModelConfig, label: str, contexts: list[int], repeat: int) -> list[dict]:
    greedy = {"temperature": 0.0, "enable_thinking": False}
    rows: list[dict] = []

    def record(name: str, result: Result) -> None:
        digest = hashlib.sha256((result.reasoning + result.content).encode()).hexdigest()[:12]
        row = {"prompt": name, "digest": digest, "thermal_after": thermal_level(),
               **{k: v for k, v in asdict(result).items()
                  if k not in ("content", "reasoning", "tool_calls")}}
        rows.append(row)
        print(f"[{label}] {name:<22} prompt {result.prompt_tokens!s:>7}  ttft {result.ttft_s or 0:6.2f}s  "
              f"{result.decode_tok_s or 0:6.1f} tok/s  {result.completion_tokens!s:>5} tok",
              file=sys.stderr, flush=True)

    chat(model, {"messages": _user("Say OK."), "max_tokens": 16, **greedy})  # warmup
    for _ in range(repeat):
        for name, prompt in bench_speculative.PROMPTS:
            record(name, chat(model, {"messages": _user(prompt), "max_tokens": 384, **greedy}))
    for size in contexts:
        wait_until_cool(timeout=420)  # long prompts heat the machine; start each one equal
        prompt = long_prompt(size, nonce=f"{label}-{size}-{time.time_ns()}")
        record(f"long-{size}", chat(model, {"messages": _user(prompt), "max_tokens": 384, **greedy}))

    # Multi-turn with thinking, the way an agent client replays the history: a
    # long answer, then a short follow-up. A high ttft on turn 2 means the
    # conversation was read again instead of being restored from the cache.
    history = _user(long_prompt(8000, nonce=f"{label}-turns-{time.time_ns()}").rsplit("\n\n", 1)[0]
                    + "\n\nReview this code in great detail, module by module.")
    wait_until_cool(timeout=420)
    first = chat(model, {"messages": history, "max_tokens": 6000, "enable_thinking": True,
                         "temperature": 0.7})
    record("turn-1-long-answer", first)
    answer = {"role": "assistant", "content": first.content}
    if first.reasoning:
        answer["reasoning_content"] = first.reasoning
    history += [answer, {"role": "user", "content": "Name the single most important finding."}]
    record("turn-2-follow-up", chat(model, {"messages": history, "max_tokens": 300,
                                            "enable_thinking": True, "temperature": 0.7}))
    return rows


def long_suite(model: ModelConfig, label: str, contexts: list[int], repeat: int) -> list[dict]:
    """Prefill and long decode only, on prompts that are identical across runs.

    For A/B between versions or engines: start each variant cold and without a
    persistent cache, alternate the order (A B B A) and compare per prompt.
    """
    greedy = {"temperature": 0.0, "enable_thinking": False}
    rows: list[dict] = []
    chat(model, {"messages": _user("Say OK."), "max_tokens": 16, **greedy})  # warmup
    for rep in range(repeat):
        for size in contexts:
            thermal_before = wait_until_cool(timeout=420)
            prompt = long_prompt(size, nonce=f"fixed-{size}-{rep}").rsplit("\n\n", 1)[0]
            prompt += "\n\nReview this code in great detail, module by module."
            result = chat(model, {"messages": _user(prompt), "max_tokens": 1500, **greedy})
            row = {"prompt": f"long-{size}-{rep}", "thermal_before": thermal_before,
                   "thermal_after": thermal_level(),
                   "prefill_tok_s": result.prompt_tokens / result.ttft_s,
                   **{k: v for k, v in asdict(result).items()
                      if k not in ("content", "reasoning", "tool_calls")}}
            rows.append(row)
            print(f"[{label}] {row['prompt']:<16} prefill {row['prefill_tok_s']:7.0f} tok/s  "
                  f"decode {result.decode_tok_s:6.1f} tok/s  thermal {thermal_before}->{row['thermal_after']}",
                  file=sys.stderr, flush=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model name from models.yaml")
    parser.add_argument("--label", required=True)
    parser.add_argument("--binary", help="replace argv[0], e.g. the mtplx binary of a trial env")
    parser.add_argument("--context", type=int, action="append", metavar="TOKENS")
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--suite", choices=("speed", "long"), default="speed")
    parser.add_argument("--out", default="/tmp/bench_openai.jsonl")
    args = parser.parse_args()

    cfg = load_config()
    model = cfg.model_by_name(args.model)
    if model is None:
        parser.error(f"unknown model {args.model!r}")
    # a warm SSD session cache from an earlier run would flatter the later one
    extra = ["--ssd-session-cache", "off"] if model.backend == "mtplx" else []
    with backend(model, label=args.label, binary=args.binary, extra=extra,
                 min_free_gb=cfg.min_free_memory_gb) as stats:
        suite = long_suite if args.suite == "long" else speed_suite
        rows = suite(model, args.label, args.context or [8000, 32000], args.repeat)
    record = {"label": args.label, "model": model.name, "peak_footprint_gb": stats["peak_gb"],
              "start_thermal": stats["start_thermal"],
              "recorded_at": time.time(), "rows": rows}
    with open(args.out, "a") as fh:
        fh.write(json.dumps(record) + "\n")
    print(f"peak footprint {stats['peak_gb']:.1f} GB, started at thermal level "
          f"{stats['start_thermal']}, appended to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
