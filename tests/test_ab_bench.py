"""Tests for the engine-agnostic benchmark and the A/B task checkers.

The checkers decide which model "wins", so each one is verified against a
correct and a wrong answer before any model is measured.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import ab_tasks  # noqa: E402
import bench_openai  # noqa: E402


# ── stream accumulation ──────────────────────────────────────────────────────

def _chunk(delta=None, finish=None, usage=None) -> str:
    body: dict = {"choices": [] if delta is None and finish is None
                  else [{"delta": delta or {}, "finish_reason": finish}]}
    if usage:
        body["usage"] = usage
    return "data: " + json.dumps(body)


def test_collect_stream_times_from_first_token_of_any_channel():
    lines = [
        _chunk({"role": "assistant"}),          # no token yet
        _chunk({"reasoning_content": "hm "}),   # first token at t=2
        _chunk({"content": "Hal"}),
        _chunk({"content": "lo"}, finish="stop"),
        _chunk(usage={"prompt_tokens": 10, "completion_tokens": 21}),
        "data: [DONE]",
    ]
    clock = iter([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).__next__
    r = bench_openai.collect_stream(lines, clock=clock)
    assert r.content == "Hallo" and r.reasoning == "hm "
    assert r.finish_reason == "stop"
    assert r.ttft_s == 2.0
    # 20 tokens after the first one, between t=2 and the last token at t=4
    assert r.decode_tok_s == pytest.approx(10.0)
    assert r.prompt_tokens == 10 and r.completion_tokens == 21


def test_collect_stream_joins_split_tool_call_arguments_per_index():
    def tc(index, name=None, args=""):
        fn = {"arguments": args}
        if name:
            fn["name"] = name
        return _chunk({"tool_calls": [{"index": index, "function": fn}]})

    lines = [tc(0, "read_file", '{"pa'), tc(1, "read_file", '{"path":"b"}'),
             tc(0, args='th":"a"}'), _chunk({}, finish="tool_calls"), "data: [DONE]"]
    r = bench_openai.collect_stream(lines, clock=iter(range(20)).__next__)
    assert r.tool_calls == [
        {"name": "read_file", "arguments": '{"path":"a"}'},
        {"name": "read_file", "arguments": '{"path":"b"}'},
    ]


def test_collect_stream_raises_on_an_error_event():
    with pytest.raises(RuntimeError, match="insufficient_memory"):
        bench_openai.collect_stream(
            ['data: {"error": {"message": "insufficient_memory"}}'], clock=lambda: 0.0)


def test_long_prompt_reaches_the_requested_size_and_differs_per_nonce():
    a = bench_openai.long_prompt(120_000, nonce="a")
    assert len(a) >= 120_000 * 3
    assert a != bench_openai.long_prompt(120_000, nonce="b")
    # the nonce sits at the front, so no prefix cache can be shared between runs
    assert a[:40] != bench_openai.long_prompt(120_000, nonce="b")[:40]


def test_request_body_applies_model_defaults_and_backend_transform():
    from mlx_server.config import ModelConfig

    m = ModelConfig(name="q", source="repo/q", backend="mlx-vlm", mtp=True,
                    defaults={"temperature": 1.0, "top_k": 20, "thinking_token_budget": 5})
    body = bench_openai.request_body(m, {"messages": [], "temperature": 0.0})
    assert body["model"] == "repo/q"
    assert body["temperature"] == 0.0 and body["top_k"] == 20  # caller wins
    assert "thinking_token_budget" not in body                 # same rewrite as the router


# ── task checkers ────────────────────────────────────────────────────────────

def _answer(content="", tool_calls=None):
    return bench_openai.Result(content=content, tool_calls=tool_calls or [])


CODE_TASKS = [t for t in ab_tasks.TASKS if t.category == "code"]


def test_task_ids_are_unique_and_every_category_is_covered():
    ids = [t.id for t in ab_tasks.TASKS]
    assert len(ids) == len(set(ids))
    assert {t.category for t in ab_tasks.TASKS} == {"code", "extract-de", "tools"}
    assert len(CODE_TASKS) >= 6


@pytest.mark.parametrize("task", CODE_TASKS, ids=lambda t: t.id)
def test_code_checker_accepts_the_reference_solution(task):
    reference = ab_tasks.REFERENCE_SOLUTIONS[task.id]
    ok, why = task.check(_answer(f"Hier:\n```python\n{reference}\n```\n"))
    assert ok, why


@pytest.mark.parametrize("task", CODE_TASKS, ids=lambda t: t.id)
def test_code_checker_rejects_a_stub(task):
    ok, _ = task.check(_answer(f"```python\ndef {task.entry}(*a, **k):\n    return None\n```"))
    assert not ok


def test_code_is_sandboxed_from_home_network_and_writes(tmp_path):
    probes = {
        "home": f"import os\nos.listdir({str(Path.home())!r})",
        "write": f"open({str(tmp_path / 'x')!r}, 'w').write('x')",
        "network": "import socket\nsocket.create_connection(('1.1.1.1', 80), 2)",
    }
    for name, code in probes.items():
        ok, why = ab_tasks.run_python(code)
        # the exception itself, not just any "not permitted" text on stderr
        assert not ok and why.splitlines()[-1].startswith("PermissionError"), (name, why)


def test_sandboxed_interpreter_starts_without_noise():
    # /usr/bin/python3 is an xcrun shim that tries to write a cache file and
    # prints an error under the sandbox, burying the real failure reason
    assert ab_tasks.run_python("assert 1 + 1 == 2") == (True, "")
    ok, why = ab_tasks.run_python("assert False, 'boom'")
    assert not ok and why.startswith("Traceback") and why.endswith("AssertionError: boom"), why


def test_code_that_hangs_fails_instead_of_blocking():
    ok, why = ab_tasks.run_python("while True: pass", timeout=1.0)
    assert not ok and "timeout" in why


def _task(task_id):
    return next(t for t in ab_tasks.TASKS if t.id == task_id)


@pytest.mark.parametrize("task_id", [t.id for t in ab_tasks.TASKS if t.category == "extract-de"])
def test_extraction_checker(task_id):
    task = _task(task_id)
    good = ab_tasks.REFERENCE_JSON[task_id]
    assert task.check(_answer("```json\n" + json.dumps(good, ensure_ascii=False) + "\n```"))[0]
    assert task.check(_answer(json.dumps(good, ensure_ascii=False)))[0]
    wrong = dict(good)
    wrong[next(iter(wrong))] = "falsch"
    assert not task.check(_answer(json.dumps(wrong, ensure_ascii=False)))[0]
    assert not task.check(_answer("keine Ahnung"))[0]


@pytest.mark.parametrize("task_id", [t.id for t in ab_tasks.TASKS if t.category == "tools"])
def test_tool_checker(task_id):
    task = _task(task_id)
    good_calls, good_text = ab_tasks.REFERENCE_TOOL_ANSWERS[task_id]
    calls = [{"name": n, "arguments": json.dumps(a)} for n, a in good_calls]
    assert task.check(_answer(good_text, calls))[0]
    assert not task.check(_answer("", [{"name": "delete_file", "arguments": "{}"}]))[0]


# ── machine state ────────────────────────────────────────────────────────────

def test_wait_until_cool_returns_once_the_machine_is_nominal():
    levels = iter([2, 1, 0])
    naps = []
    assert bench_openai.wait_until_cool(level=levels.__next__, sleep=naps.append) == 0
    assert len(naps) == 2


def test_wait_until_cool_gives_up_and_reports_the_level():
    now = iter(range(0, 1000, 100))
    got = bench_openai.wait_until_cool(timeout=250, level=lambda: 2, sleep=lambda s: None,
                                       clock=now.__next__)
    assert got == 2


def test_thermal_level_reads_the_real_machine():
    assert bench_openai.thermal_level() in range(0, 5)


def test_footprint_counts_memory_the_process_actually_holds():
    import os

    before = bench_openai.footprint_gb(os.getpid())
    block = bytearray(os.urandom(1024)) * (300 * 1024)   # 300 MiB, written to
    after = bench_openai.footprint_gb(os.getpid())
    assert after - before > 0.25
    del block


def test_rescore_replaces_verdicts_from_saved_answers_but_keeps_request_failures():
    import ab_models

    good = ab_tasks.REFERENCE_SOLUTIONS["merge-intervals"]
    rows = [
        {"task": "merge-intervals", "content": f"```python\n{good}\n```", "tool_calls": [],
         "passed": False, "why": "stale"},
        {"task": "merge-intervals", "content": "", "tool_calls": [], "passed": False,
         "why": "request failed: HTTP 500"},
    ]
    changed = ab_models.rescore(rows)
    assert rows[0]["passed"] is True and rows[0]["why"] == ""
    assert rows[1]["why"] == "request failed: HTTP 500"
    assert changed == 1


@pytest.mark.parametrize("empty,accepted", [('[""]', True), ("[]", True), ("None", False)])
def test_csv_checker_leaves_the_unspecified_empty_line_open(empty, accepted):
    # the prompt does not say what an empty record yields; the csv module says []
    reference = ab_tasks.REFERENCE_SOLUTIONS["csv-line"].replace("def split_csv(", "def _split(")
    code = f"{reference}\ndef split_csv(line):\n    return {empty} if line == '' else _split(line)\n"
    ok, why = _task("csv-line").check(_answer(f"```python\n{code}\n```"))
    assert ok is accepted, why


def test_every_repeat_gets_its_own_seed():
    # mlx-vlm falls back to one fixed seed, which makes repeats identical copies
    import ab_models

    task = _task("csv-line")
    requests = [ab_models.task_request(task, repeat, "medium", 100) for repeat in range(3)]
    assert len({r["seed"] for r in requests}) == 3
    assert requests[0]["reasoning_effort"] == "medium" and requests[0]["max_tokens"] == 100
    assert "reasoning_effort" not in ab_models.task_request(task, 0, None, 100)
    assert ab_models.task_request(_task("exact-write"), 0, None, 100)["tools"]
