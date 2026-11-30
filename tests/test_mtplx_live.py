"""Opt-in checks of a real MTPLX model: loads weights, so skipped by default.

Stop the router first (`mlx stop`), then:

    MLX_LIVE_MTPLX=inkling-2-mini-mtplx \\
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_mtplx_live.py -v -s

Covers what an MTPLX bump or a new pack can break for this repo's clients:
channel separation, thinking controls, tool round trips, images, the metrics
endpoint the dashboard polls, and the footprint behind `memory_gb`.
"""
from __future__ import annotations

import base64
import json
import os
import sqlite3
import struct
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import bench_openai  # noqa: E402

from mlx_server.config import load_config  # noqa: E402
from mlx_server.metrics_poller import _poll  # noqa: E402
from mlx_server.metrics_store import MetricsStore  # noqa: E402

NAME = os.environ.get("MLX_LIVE_MTPLX")
pytestmark = pytest.mark.skipif(not NAME, reason="set MLX_LIVE_MTPLX=<model name> to load a real model")

LEAKS = ("<|", "<think>", "</think>", "<tool_call>")


@pytest.fixture(scope="module")
def served():
    cfg = load_config()
    model = cfg.model_by_name(NAME)
    assert model is not None, NAME
    with bench_openai.backend(model, label=f"live-{NAME}", extra=["--ssd-session-cache", "off"],
                              min_free_gb=cfg.min_free_memory_gb) as stats:
        yield model.model_copy(update={"port": bench_openai.PORT}), stats


def ask(model, content, **request):
    request.setdefault("max_tokens", 4000)
    return bench_openai.chat(model, {"messages": [{"role": "user", "content": content}], **request})


def assert_clean(result):
    for marker in LEAKS:
        assert marker not in result.content, result.content[:300]
        assert marker not in result.reasoning, result.reasoning[:300]


def test_reasoning_and_answer_arrive_on_separate_channels(served):
    model, _ = served
    r = ask(model, "What is 84 * 3 / 2? Think briefly, then answer.", enable_thinking=True)
    assert r.finish_reason == "stop" and "126" in r.content
    assert r.reasoning.strip()
    assert_clean(r)


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh"])
def test_every_reasoning_effort_is_accepted(served, effort):
    model, _ = served
    r = ask(model, "Which weekday follows Tuesday?", enable_thinking=True, reasoning_effort=effort)
    assert r.finish_reason == "stop" and "Wednesday" in r.content
    print(f"{effort}: {r.completion_tokens} tokens, {len(r.reasoning)} reasoning chars")
    assert_clean(r)


def test_thinking_can_be_switched_off_the_way_pi_does_it(served):
    model, _ = served
    r = ask(model, "Reply with the single word: ready", enable_thinking=False)
    assert "ready" in r.content.lower()
    print(f"thinking off: {len(r.reasoning)} reasoning chars")
    assert_clean(r)


def test_tool_call_round_trip(served):
    model, _ = served
    tools = [{"type": "function", "function": {
        "name": "get_build_number", "description": "Current build number of a project.",
        "parameters": {"type": "object", "properties": {"project": {"type": "string"}},
                       "required": ["project"]}}}]
    messages = [{"role": "developer", "content": "Be terse."},
                {"role": "user", "content": "What is the current build number of project 'atlas'?"}]
    first = bench_openai.chat(model, {"messages": messages, "tools": tools, "max_tokens": 4000,
                                      "enable_thinking": True})
    assert first.finish_reason == "tool_calls", first
    (call,) = first.tool_calls
    assert call["name"] == "get_build_number"
    assert json.loads(call["arguments"]) == {"project": "atlas"}
    assert_clean(first)
    messages += [
        {"role": "assistant", "content": first.content, "reasoning_content": first.reasoning,
         "tool_calls": [{"id": "call_1", "type": "function", "function": call}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "build 48213"},
    ]
    second = bench_openai.chat(model, {"messages": messages, "tools": tools, "max_tokens": 4000,
                                       "enable_thinking": True})
    assert "48213" in second.content.replace(",", "").replace(".", ""), second
    assert_clean(second)


def _solid_png(rgb: tuple[int, int, int], size: int = 96) -> str:
    def block(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = (b"\x00" + bytes(rgb) * size) * size
    png = (b"\x89PNG\r\n\x1a\n" + block(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
           + block(b"IDAT", zlib.compress(rows)) + block(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


@pytest.mark.parametrize("colour,rgb", [("red", (220, 20, 20)), ("blue", (20, 40, 220))])
def test_image_input_is_seen(served, colour, rgb):
    model, _ = served
    r = ask(model, [{"type": "text", "text": "Which colour fills this image? One word."},
                    {"type": "image_url", "image_url": {"url": _solid_png(rgb)}}],
            enable_thinking=False)
    assert colour in r.content.lower(), r.content


def test_dashboard_poller_stores_this_servers_metrics(served, tmp_path):
    model, _ = served
    ask(model, "Count from one to twenty in words.", enable_thinking=False)
    store = MetricsStore(tmp_path / "m.db")
    assert _poll(model, store) > 0
    store.flush()
    row = sqlite3.connect(tmp_path / "m.db").execute(
        "SELECT prompt_tokens, completion_tokens, decode_tok_s, ttft_s, peak_memory_gb, finish_reason "
        "FROM requests ORDER BY ts DESC LIMIT 1").fetchone()
    print("metrics row:", row)
    assert all(value is not None for value in row), row


def test_long_context_stays_within_the_configured_memory(served):
    model, stats = served
    prompt = bench_openai.long_prompt(110_000, nonce="live-memory")
    r = ask(model, prompt, enable_thinking=False, max_tokens=600)
    print(f"{r.prompt_tokens} prompt tokens, ttft {r.ttft_s:.1f}s, decode {r.decode_tok_s:.1f} tok/s, "
          f"peak footprint {stats['peak_gb']:.1f} GB (memory_gb {model.memory_gb})")
    assert r.prompt_tokens > 80_000 and r.content.strip()
    assert stats["peak_gb"] <= model.memory_gb
