"""Opt-in checks against the running router: lazy-starts real models.

    mlx start
    MLX_LIVE_ROUTER=1 \\
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_router_live.py -v -s
"""
from __future__ import annotations

import os

import httpx
import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("MLX_LIVE_ROUTER"),
                                reason="set MLX_LIVE_ROUTER=1 with the router running")

URL = "http://127.0.0.1:6300/v1/chat/completions"


def complete(model: str, content: str, **fields) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": content}], **fields}
    response = httpx.post(URL, json=body, timeout=600)
    assert response.status_code == 200, response.text[:500]
    return response.json()


def test_inkling_lazy_starts_and_answers_through_the_router():
    answer = complete("inkling-2-mini-mtplx", "What is 84 * 3 / 2? Answer with the number.",
                      max_tokens=4000)
    message = answer["choices"][0]["message"]
    assert "126" in message["content"], message
    assert "<think>" not in message["content"]


def test_reasoning_effort_reaches_the_qwen_template():
    """Qwen's template words the system hint per effort, so the prompt size shows
    which effort the server really rendered (omitted means xhigh)."""
    tokens = {
        effort: complete("qwen3.8-27b-mtplx", "Say OK.", max_tokens=1, enable_thinking=True,
                         **({"reasoning_effort": effort} if effort else {}))["usage"]["prompt_tokens"]
        for effort in (None, "xhigh", "medium", "low")
    }
    print("prompt tokens per effort:", tokens)
    assert tokens[None] == tokens["xhigh"]
    assert tokens["medium"] != tokens["xhigh"]


def test_qwen_samples_differ_by_seed():
    def sample(seed: int) -> str:
        answer = complete("qwen3.8-27b-mtplx", "Invent a name for a lighthouse and describe it.",
                          max_tokens=80, enable_thinking=False, temperature=1.0, seed=seed)
        return answer["choices"][0]["message"]["content"]

    assert len({sample(seed) for seed in (1, 2, 3)}) > 1
