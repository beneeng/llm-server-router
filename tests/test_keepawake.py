"""The Mac stays awake for as long as a proxied request is running, however long.

No real caffeinate, backend or model. Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_keepawake.py -v
"""
from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from mlx_server import keepawake, router
from mlx_server.config import ModelConfig, ServerConfig


class _Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def awake(monkeypatch):
    """keepawake with a fake clock and assertion, and without its thread."""
    state = {"held": False}
    clock = _Clock()
    monkeypatch.setattr(keepawake.time, "monotonic", clock)
    monkeypatch.setattr(keepawake, "_in_flight", 0)
    monkeypatch.setattr(keepawake, "_last_activity", 0.0)
    monkeypatch.setattr(keepawake, "_thread", object())
    monkeypatch.setattr(keepawake, "_start_assertion", lambda: state.update(held=True))
    monkeypatch.setattr(keepawake, "_stop_assertion", lambda: state.update(held=False))

    def held() -> bool:
        keepawake._tick()
        return state["held"]

    return clock, held


def test_a_running_request_holds_the_mac_awake_beyond_the_grace_period(awake):
    clock, held = awake
    keepawake.begin()
    clock.now += 3600
    assert held()
    keepawake.end()
    clock.now += keepawake.GRACE_SECONDS - 1
    assert held()          # the grace period starts when the request ends
    clock.now += 2
    assert not held()


def test_overlapping_requests(awake):
    clock, held = awake
    keepawake.begin()
    keepawake.begin()
    keepawake.end()
    clock.now += 3600
    assert held()
    keepawake.end()
    clock.now += 3600
    assert not held()


# ── the router counts exactly the proxied requests ───────────────────────────

class _Memory:
    before_stop = None

    def __init__(self, seen: list, error: Exception | None = None):
        self.seen = seen
        self.error = error

    async def ensure_model_ready(self, name: str) -> None:
        self.seen.append(("load", keepawake._in_flight))
        if self.error:
            raise self.error

    def mark_busy(self, name: str) -> None: ...
    def mark_idle(self, name: str) -> None: ...


def _router(monkeypatch, handler, load_error=None) -> list:
    seen: list = []
    cfg = ServerConfig(models=[ModelConfig(name="small", source="org/small", backend="mlx-lm")])
    monkeypatch.setattr(router, "_cfg", cfg)
    monkeypatch.setattr(router, "_mem", _Memory(seen, load_error))
    real = httpx.AsyncClient

    def backend(request):
        if request.method == "HEAD":
            return httpx.Response(200)
        seen.append(("backend", keepawake._in_flight))
        return handler(request)

    monkeypatch.setattr(router.httpx, "AsyncClient",
                        lambda *a, **k: real(transport=httpx.MockTransport(backend), **k))
    return seen


def _post(**body):
    return TestClient(router.app, raise_server_exceptions=False).post(
        "/v1/chat/completions", json={"model": "small", "messages": [], **body})


def test_counted_while_loading_and_while_the_backend_works(awake, monkeypatch):
    seen = _router(monkeypatch, lambda r: httpx.Response(200, json={}))
    assert _post().status_code == 200
    assert seen == [("load", 1), ("backend", 1)]
    assert keepawake._in_flight == 0


def test_counted_until_the_last_streamed_chunk(awake, monkeypatch):
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(3):
                await asyncio.sleep(0)
                yield f"data: {keepawake._in_flight}\n\n".encode()

    _router(monkeypatch, lambda r: httpx.Response(200, stream=Stream()))
    assert _post(stream=True).text == "data: 1\n\n" * 3
    assert keepawake._in_flight == 0


@pytest.mark.parametrize("handler, load_error", [
    (lambda r: (_ for _ in ()).throw(httpx.ConnectError("down")), None),
    (lambda r: (_ for _ in ()).throw(RuntimeError("unexpected")), None),
    (lambda r: httpx.Response(200), RuntimeError("no memory")),
])
def test_released_after_failures(awake, monkeypatch, handler, load_error):
    _router(monkeypatch, handler, load_error)
    assert _post().status_code >= 500
    assert keepawake._in_flight == 0


def test_released_when_the_client_is_gone_before_the_stream_starts(awake, monkeypatch):
    """The stream generator never runs then; the counter must not stay up forever."""
    _router(monkeypatch, lambda r: httpx.Response(200, text="data: x\n\n"))
    body = b'{"model":"small","stream":true}'
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
             "query_string": b"", "headers": [(b"content-type", b"application/json")], "http_version": "1.1",
             "scheme": "http", "server": ("t", 80), "client": ("c", 1), "root_path": "",
             "asgi": {"version": "3.0", "spec_version": "2.4"}}

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        raise OSError("client disconnected")

    with pytest.raises(Exception):
        asyncio.run(router.app(scope, receive, send))
    assert keepawake._in_flight == 0


def test_model_list_does_not_keep_the_mac_awake(awake, monkeypatch):
    _router(monkeypatch, lambda r: httpx.Response(200))
    clock, held = awake
    assert TestClient(router.app).get("/v1/models").status_code == 200
    assert not held()
