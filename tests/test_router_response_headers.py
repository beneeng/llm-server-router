"""A non-streaming reply must not carry the backend's framing headers.

oMLX answers longer requests with `transfer-encoding: chunked` (its keep-alive
comments make the body chunked). The router re-sends the decoded body with its own
content-length, so passing the backend's framing on produced both headers at once.
curl and Python tolerate that, Node's undici rejects it ("fetch failed").

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_router_response_headers.py -v
"""
from __future__ import annotations

import gzip

import httpx
from fastapi.testclient import TestClient

from mlx_server import router
from mlx_server.config import ModelConfig, ServerConfig


class _Memory:
    before_stop = None

    async def ensure_model_ready(self, name: str) -> None: ...

    def mark_busy(self, name: str) -> None: ...

    def mark_idle(self, name: str) -> None: ...


def _post(monkeypatch, backend_response: httpx.Response):
    cfg = ServerConfig(models=[ModelConfig(name="small", source="org/small", backend="mlx-lm")])
    monkeypatch.setattr(router, "_cfg", cfg)
    monkeypatch.setattr(router, "_mem", _Memory())
    real = httpx.AsyncClient
    monkeypatch.setattr(
        router.httpx, "AsyncClient",
        lambda *a, **k: real(transport=httpx.MockTransport(
            lambda r: httpx.Response(200) if r.method == "HEAD" else backend_response), **k),
    )
    return TestClient(router.app).post(
        "/v1/chat/completions", json={"model": "small", "messages": []})


def test_chunked_backend_reply_is_not_forwarded_with_its_framing(monkeypatch):
    body = b'{"choices":[{"finish_reason":"stop"}]}'
    backend = httpx.Response(200, content=body, headers={
        "transfer-encoding": "chunked", "content-length": "9999", "connection": "keep-alive",
        "keep-alive": "timeout=5", "x-omlx-request-id": "abc", "content-type": "application/json"})
    r = _post(monkeypatch, backend)
    assert r.content == body
    names = [k.lower() for k, _ in r.headers.multi_items()]
    for hop in ("transfer-encoding", "connection", "keep-alive"):
        assert hop not in names
    assert names.count("content-length") == 1
    assert r.headers["content-length"] == str(len(body))
    # other headers still reach the client
    assert r.headers["x-omlx-request-id"] == "abc"
    assert r.headers["content-type"] == "application/json"


def test_decoded_body_is_not_labelled_as_encoded(monkeypatch):
    body = b'{"ok":true}'
    backend = httpx.Response(200, stream=httpx.ByteStream(gzip.compress(body)), headers={
        "content-encoding": "gzip", "content-type": "application/json"})
    r = _post(monkeypatch, backend)
    assert r.content == body
    assert "content-encoding" not in r.headers
