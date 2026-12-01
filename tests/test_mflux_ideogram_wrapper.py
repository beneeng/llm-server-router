"""Ideogram 4 wrapper: per-step SSE progress and abort, driven with a fake model
(no mflux, no weights). That the real mflux class calls the step callbacks is
checked against the installed image env by tests/test_mflux_image_env.py.

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_mflux_ideogram_wrapper.py -v
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import http.client
import json
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import mflux_ideogram_wrapper as wrapper  # noqa: E402

PRESET_STEPS = {"V4_TURBO_12": 12, "V4_DEFAULT_20": 20, "V4_QUALITY_48": 48, None: 20}


class FakeRegistry:
    def __init__(self):
        self.callbacks = []

    def register(self, cb):
        self.callbacks.append(cb)


class FakeIdeogram:
    """Mimics Ideogram4.generate_image: a preset decides the step count unless one is given.

    With `gate`, every step after the first waits until the test releases it.
    """

    def __init__(self, error=None, gate: threading.Event | None = None):
        self.callbacks = FakeRegistry()
        self.calls: list[dict] = []
        self.steps_run = 0
        self.error = error
        self.gate = gate

    def generate_image(self, seed, prompt, num_inference_steps=None, preset=None, **kw):
        self.calls.append({"seed": seed, "steps": num_inference_steps, "preset": preset})
        if self.error:
            raise self.error
        steps = num_inference_steps or PRESET_STEPS[preset]
        config = SimpleNamespace(num_inference_steps=steps, init_time_step=0)
        for cb in self.callbacks.callbacks:
            cb.call_before_loop(seed=seed, prompt=prompt, latents=None, config=config)
        for t in range(steps):
            if t > 0 and self.gate is not None:
                assert self.gate.wait(5), "test never released the gate"
            for cb in self.callbacks.callbacks:
                cb.call_in_loop(t=t, seed=seed, prompt=prompt, latents=None, config=config, time_steps=None)
            self.steps_run += 1
        return SimpleNamespace(image=Image.new("RGB", (16, 16), (seed % 256, 0, 0)))


@pytest.fixture
def executor(monkeypatch):
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(wrapper, "_mlx_executor", pool)
    yield pool
    pool.shutdown(wait=True)


def use(monkeypatch, model: FakeIdeogram) -> FakeIdeogram:
    monkeypatch.setattr(wrapper, "_model", model)
    return model


def post(body: dict, sse=True):
    return TestClient(wrapper.app).post(f"/v1/images/generations{'?sse=true' if sse else ''}", json=body)


def events(text: str) -> list[dict]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


@pytest.mark.parametrize("steps,preset", [(12, "V4_TURBO_12"), (20, "V4_DEFAULT_20"), (48, "V4_QUALITY_48")])
def test_sse_reports_every_step_of_a_preset(executor, monkeypatch, steps, preset):
    model = use(monkeypatch, FakeIdeogram())
    got = events(post({"prompt": "p", "steps": steps}).text)
    progress = [e for e in got if e["type"] == "progress"]
    assert model.calls[0]["preset"] == preset
    assert [e["step"] for e in progress] == list(range(1, steps + 1))
    assert {e["total"] for e in progress} == {steps}
    assert got[-1]["type"] == "done" and len(got[-1]["data"]) == 1


def test_sse_progress_spans_all_images_of_a_batch(executor, monkeypatch):
    model = use(monkeypatch, FakeIdeogram())
    got = events(post({"prompt": "p", "steps": 3, "n": 2, "seed": 4}).text)
    assert [(e["step"], e["total"]) for e in got if e["type"] == "progress"] == [(i, 6) for i in range(1, 7)]
    assert [c["seed"] for c in model.calls] == [4, 5]
    assert len(got[-1]["data"]) == 2


def test_sse_failure_becomes_an_error_event(executor, monkeypatch):
    use(monkeypatch, FakeIdeogram(error=RuntimeError("out of memory")))
    got = events(post({"prompt": "p"}).text)
    assert [e["type"] for e in got] == ["error"]
    assert "out of memory" in got[0]["message"]


@pytest.mark.parametrize("sse", [True, False])
@pytest.mark.parametrize("error", [None, RuntimeError("boom")])
def test_callbacks_are_removed_after_every_request(executor, monkeypatch, sse, error):
    model = use(monkeypatch, FakeIdeogram(error=error))
    try:
        post({"prompt": "p", "steps": 2}, sse=sse)
    except RuntimeError:
        pass  # the non-SSE path lets the failure reach the server
    executor.submit(lambda: None).result()
    assert model.callbacks.callbacks == []


def test_json_request_returns_the_image(executor, monkeypatch):
    use(monkeypatch, FakeIdeogram())
    r = post({"prompt": "p", "steps": 2}, sse=False)
    assert r.status_code == 200 and len(r.json()["data"]) == 1


class FakeRequest:
    def __init__(self, disconnected=lambda: False):
        self._disconnected = disconnected

    async def is_disconnected(self):
        return self._disconnected()


@pytest.mark.parametrize("how", ["close", "cancel"])
def test_closing_the_sse_stream_stops_the_generation(executor, monkeypatch, how):
    """Starlette drops the stream on a disconnect, often before the watcher notices it."""
    gate = threading.Event()
    model = use(monkeypatch, FakeIdeogram(gate=gate))

    async def run():
        request = wrapper.ImageGenRequest(prompt="p", steps=20)
        response = await wrapper.generate_images(request, FakeRequest(), sse=True)
        stream = response.body_iterator
        first = await anext(stream)
        if how == "close":
            await stream.aclose()
        else:
            reader = asyncio.ensure_future(anext(stream))
            await asyncio.sleep(0.01)
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        gate.set()
        await asyncio.get_running_loop().run_in_executor(executor, lambda: None)
        return first

    first = asyncio.run(run())
    assert '"step": 1' in first
    assert model.steps_run == 1
    assert model.callbacks.callbacks == []


def test_a_disconnected_json_request_stops_the_generation(executor, monkeypatch):
    gate = threading.Event()
    model = use(monkeypatch, FakeIdeogram(gate=gate))

    def disconnected():
        # Report the disconnect, then let the model reach its next step.
        threading.Timer(0.05, gate.set).start()
        return True

    async def run():
        request = wrapper.ImageGenRequest(prompt="p", steps=20)
        return await wrapper.generate_images(request, FakeRequest(disconnected), sse=False)

    response = asyncio.run(run())
    assert json.loads(response.body)["data"] == []
    assert model.steps_run <= 1


def test_a_real_client_disconnect_stops_the_generation(executor, monkeypatch):
    """Over a real server, the way the router drops a cancelled request."""
    gate = threading.Event()
    model = use(monkeypatch, FakeIdeogram(gate=gate))
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(wrapper.app, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 5
        while not server.started:
            assert time.time() < deadline, "server did not start"
            time.sleep(0.01)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("POST", "/v1/images/generations?sse=true", body=json.dumps({"prompt": "p", "steps": 20}),
                           headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        assert b'"step": 1' in response.readline()
        response.close()
        connection.close()
        time.sleep(0.8)  # longer than the disconnect watcher's interval
        gate.set()
        executor.submit(lambda: None).result(timeout=5)
    finally:
        gate.set()
        server.should_exit = True
        thread.join(5)
    assert model.steps_run == 1
