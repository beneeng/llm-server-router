#!/usr/bin/env python3
"""A/B models on the tasks in ab_tasks.py: pass rate, time and tokens per task.

Each variant gets one cold backend (see bench_openai.py: stop the router first).
Sampling comes from the model's `defaults`, so this measures the setup as served.

    scripts/ab_models.py --repeat 3 \\
        --variant "inkling-medium=inkling-2-mini-mtplx:medium" \\
        --variant "qwen27b=qwen3.8-27b-mtplx"
    scripts/ab_models.py --compare /tmp/ab_models.jsonl

The optional `:effort` suffix is sent as `reasoning_effort`.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))

import ab_tasks  # noqa: E402
import bench_openai  # noqa: E402

from mlx_server.config import load_config  # noqa: E402


def task_request(task, repeat: int, effort: str | None, max_tokens: int) -> dict:
    # one seed per repeat: mlx-vlm otherwise uses a fixed one and repeats are copies
    request = {"messages": [{"role": "user", "content": task.prompt}],
               "max_tokens": max_tokens, "enable_thinking": True, "seed": repeat}
    if effort:
        request["reasoning_effort"] = effort
    if task.tools:
        request["tools"] = task.tools
    return request


def run_variant(model, label: str, effort: str | None, args, min_free_gb: float) -> None:
    extra = ["--ssd-session-cache", "off"] if model.backend == "mtplx" else []
    with bench_openai.backend(model, label=label, extra=extra, min_free_gb=min_free_gb) as stats:
        bench_openai.chat(model, {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 16})
        for repeat in range(args.repeat):
            for task in ab_tasks.TASKS:
                request = task_request(task, repeat, effort, args.max_tokens)
                try:
                    result = bench_openai.chat(model, request, timeout=args.timeout)
                    ok, why = task.check(result)
                except Exception as exc:  # a failed request is a result, too
                    result, ok, why = bench_openai.Result(), False, f"request failed: {exc}"
                row = {"label": label, "model": model.name, "task": task.id, "category": task.category,
                       "repeat": repeat, "passed": ok, "why": why, "recorded_at": time.time(),
                       "peak_gb": stats["peak_gb"], "thermal_after": bench_openai.thermal_level(),
                       **asdict(result)}
                with open(args.out, "a") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{label}] {repeat} {task.id:<18} {'PASS' if ok else 'FAIL'} "
                      f"{result.total_s or 0:6.1f}s {result.completion_tokens or 0:>6} tok  {why[:90]!r}",
                      file=sys.stderr, flush=True)


def rescore(rows: list[dict]) -> int:
    """Re-run the current checkers on the saved answers, in place.

    Returns how many verdicts flipped. Failed requests have no answer to judge.
    """
    tasks = {task.id: task for task in ab_tasks.TASKS}
    changed = 0
    for row in rows:
        if row["why"].startswith("request failed"):
            continue
        answer = bench_openai.Result(content=row["content"], tool_calls=row["tool_calls"])
        ok, why = tasks[row["task"]].check(answer)
        changed += ok != row["passed"]
        row["passed"], row["why"] = ok, why
    return changed


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def compare(path: Path) -> None:
    rows = _load(path)
    labels = list(dict.fromkeys(r["label"] for r in rows))
    categories = list(dict.fromkeys(r["category"] for r in rows))
    header = f"{'variant':<18}" + "".join(f"{c:>13}" for c in categories) + (
        f"{'total':>9}{'s/task':>9}{'median s':>10}{'tok/task':>10}{'tok/s':>8}{'cut off':>8}{'peak GB':>9}")
    print(header + "\n" + "-" * len(header))
    for label in labels:
        mine = [r for r in rows if r["label"] == label]
        cells = ""
        for category in categories:
            group = [r for r in mine if r["category"] == category]
            cells += f"{f'{sum(r['passed'] for r in group)}/{len(group)}':>13}"
        speeds = [r["decode_tok_s"] for r in mine if r["decode_tok_s"] and (r["completion_tokens"] or 0) > 200]
        seconds = [r["total_s"] or 0 for r in mine]
        print(f"{label:<18}{cells}{f'{sum(r['passed'] for r in mine)}/{len(mine)}':>9}"
              f"{statistics.fmean(seconds):>9.1f}{statistics.median(seconds):>10.1f}"
              f"{statistics.fmean(r['completion_tokens'] or 0 for r in mine):>10.0f}"
              f"{statistics.median(speeds) if speeds else 0:>8.1f}"
              f"{sum(r['finish_reason'] == 'length' for r in mine):>8}"
              f"{max(r['peak_gb'] for r in mine):>9.1f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", action="append", metavar="LABEL=MODEL[:EFFORT]")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--out", type=Path, default=Path("/tmp/ab_models.jsonl"))
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--rescore", type=Path, help="re-judge saved answers with the current checkers")
    args = parser.parse_args()

    if args.rescore:
        rows = _load(args.rescore)
        print(f"{rescore(rows)} of {len(rows)} verdicts changed")
        args.rescore.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        compare(args.rescore)
        return 0
    if args.compare:
        compare(args.compare)
        return 0
    if not args.variant:
        parser.error("--variant is required unless --compare is given")
    cfg = load_config()
    failed = False
    for raw in args.variant:
        label, _, target = raw.partition("=")
        name, _, effort = target.partition(":")
        model = cfg.model_by_name(name)
        if model is None:
            parser.error(f"unknown model {name!r}")
        try:
            run_variant(model, label, effort or None, args, cfg.min_free_memory_gb)
        except Exception as exc:  # keep going: one broken variant must not lose the others
            print(f"[{label}] ABORTED: {exc}", file=sys.stderr)
            failed = True
    compare(args.out)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
