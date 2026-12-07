"""A backend that dies during a request (stopped, evicted, crashed) must be reported,
not just cut the client's connection.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_router_backend_death.py -v
"""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from mlx_server import router
from mlx_server.config import ModelConfig, ServerConfig


class _Memory:
    before_stop = None

    def __init__(self):
        self.busy = 0

    async def ensure_model_ready(self, name: str) -> None: ...

    def mark_busy(self, name: str) -> None:
        self.busy += 1

    def mark_idle(self, name: str) -> None:
        self.busy -= 1


def _router(monkeypatch, handler) -> _Memory:
    memory = _Memory()
    cfg = ServerConfig(models=[ModelConfig(name="small", source="org/small", backend="mlx-lm")])
    monkeypatch.setattr(router, "_cfg", cfg)
    monkeypatch.setattr(router, "_mem", memory)
    real = httpx.AsyncClient
    monkeypatch.setattr(
        router.httpx, "AsyncClient",
        lambda *a, **k: real(transport=httpx.MockTransport(
            lambda r: httpx.Response(200) if r.method == "HEAD" else handler(r)), **k),
    )
    return memory


def _dies_after(*chunks: bytes, error: type[Exception] = httpx.RemoteProtocolError):
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for chunk in chunks:
                yield chunk
            raise error("peer closed connection without sending complete message body")

    return lambda request: httpx.Response(200, stream=Stream())


def _events(text: str) -> list:
    """The stream as an SSE client reads it: events separated by blank lines."""
    return [block[6:] for block in text.split("\n\n") if block.startswith("data: ")]


def _post(**body):
    return TestClient(router.app).post("/v1/images/upscale", json={"model": "small", **body})


@pytest.mark.parametrize("error", [httpx.RemoteProtocolError, httpx.ReadError])
def test_stream_ends_with_an_error_event(monkeypatch, error):
    memory = _router(monkeypatch, _dies_after(b'data: {"type":"progress"}\n\n', error=error))
    r = _post(stream=True)
    events = _events(r.text)
    assert events[0] == '{"type":"progress"}' and events[-1] == "[DONE]"
    failure = json.loads(events[1])
    assert failure["type"] == "error" and "small" in failure["message"]
    assert failure["error"]["type"] == "service_unavailable"
    assert memory.busy == 0


def test_error_event_stays_readable_after_half_an_event(monkeypatch):
    _router(monkeypatch, _dies_after(b'data: {"type":"progress"}\n\ndata: {"type":"pro'))
    events = _events(_post(stream=True).text)
    assert json.loads(events[-2])["type"] == "error"


def test_request_without_stream_gets_a_503_with_the_reason(monkeypatch):
    def die(request):
        raise httpx.RemoteProtocolError("Server disconnected without sending a response")

    memory = _router(monkeypatch, die)
    r = _post()
    assert r.status_code == 503
    assert "died during the request" in r.json()["error"]["message"]
    assert memory.busy == 0
