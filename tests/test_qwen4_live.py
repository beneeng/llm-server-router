"""Opt-in checks of qwen4-35b-a3b (oMLX) through the running router.

    mlx start
    MLX_LIVE_ROUTER=1 \\
        ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_qwen4_live.py -v -s

Another Qwen4 build (e.g. an uncensored one) can be checked the same way:
MLX_LIVE_MODEL=<name> MLX_LIVE_URL=http://127.0.0.1:6399/v1/chat/completions
(a standalone server, see scripts/probe_qwen4_variant.py).

The first request lazy-starts the model (up to ~2 min). What matters for callers:
an image in a user message is really read, `enable_thinking` per request works
(jundot/omlx #6038 would break it if a default reasoning_effort were set), and
`response_format: json_schema` is enforced.
"""
from __future__ import annotations

import base64
import io
import json
import os

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont

pytestmark = pytest.mark.skipif(not os.environ.get("MLX_LIVE_ROUTER"),
                                reason="set MLX_LIVE_ROUTER=1 with the router running")

URL = os.environ.get("MLX_LIVE_URL", "http://127.0.0.1:6300/v1/chat/completions")
MODEL = os.environ.get("MLX_LIVE_MODEL", "qwen4-35b-a3b")


def complete(messages: list[dict], **fields) -> dict:
    body = {"model": MODEL, "messages": messages, **fields}
    response = httpx.post(URL, json=body, timeout=900)
    assert response.status_code == 200, response.text[:500]
    return response.json()


def ask(text: str, **fields) -> dict:
    return complete([{"role": "user", "content": text}], **fields)


def reasoning_of(answer: dict) -> str:
    message = answer["choices"][0]["message"]
    return message.get("reasoning_content") or message.get("reasoning") or ""


def data_url_with_word(word: str, size=(1600, 1200)) -> str:
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=220)
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    draw.text((80, size[1] // 2 - 120), word, fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def test_text_answer():
    answer = ask("What is 84 * 3 / 2? Answer with the number.", max_tokens=3000)
    assert "126" in answer["choices"][0]["message"]["content"]


def test_image_in_a_user_message_is_read():
    word = "KIWI7314"
    answer = complete([{"role": "user", "content": [
        {"type": "text", "text": "Which text is written in the image? Reply with the text only."},
        {"type": "image_url", "image_url": {"url": data_url_with_word(word)}},
    ]}], max_tokens=3000, enable_thinking=False)
    # a 1600x1200 picture is thousands of tokens; a dropped image would be ~30
    assert answer["usage"]["prompt_tokens"] > 1000, answer["usage"]
    assert word in answer["choices"][0]["message"]["content"].replace(" ", "")


def test_enable_thinking_is_honoured_per_request():
    off = ask("Name one prime number above 100.", max_tokens=2000, enable_thinking=False)
    on = ask("Name one prime number above 100.", max_tokens=4000, enable_thinking=True)
    assert not reasoning_of(off).strip(), "enable_thinking=false still produced reasoning"
    assert reasoning_of(on).strip(), "enable_thinking=true produced no reasoning"


def test_json_schema_is_enforced():
    schema = {"type": "object", "properties": {"city": {"type": "string"},
                                               "population_millions": {"type": "number"}},
              "required": ["city", "population_millions"], "additionalProperties": False}
    answer = ask("Give the largest city of Germany and its population in millions.",
                 max_tokens=3000, enable_thinking=False,
                 response_format={"type": "json_schema",
                                  "json_schema": {"name": "city", "schema": schema, "strict": True}})
    data = json.loads(answer["choices"][0]["message"]["content"])
    assert set(data) == {"city", "population_millions"}
    assert isinstance(data["population_millions"], (int, float))


WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}


@pytest.mark.parametrize("fields", [
    {"enable_thinking": False},
    {"enable_thinking": True},
    {"enable_thinking": True, "reasoning_effort": "high"},  # what Pi sends
    {"reasoning_effort": "low"},
    {"reasoning_effort": "medium"},  # opencode style, oMLX maps it
])
def test_tool_call_round_trip(fields):
    messages = [{"role": "user", "content": "What is the weather in Berlin? Use the tool."}]
    first = complete(messages, tools=[WEATHER], max_tokens=4000, **fields)
    message = first["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    assert calls, message
    assert calls[0]["function"]["name"] == "get_weather"
    assert "berlin" in json.loads(calls[0]["function"]["arguments"])["city"].lower()
    messages += [{"role": "assistant", "content": message.get("content") or None, "tool_calls": calls},
                 {"role": "tool", "tool_call_id": calls[0]["id"], "content": "18 degrees, sunny"}]
    second = complete(messages, tools=[WEATHER], max_tokens=4000, **fields)
    text = second["choices"][0]["message"].get("content") or ""
    assert "18" in text, second["choices"][0]["message"]
