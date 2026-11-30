"""scripts/previz_to_video.py against a recorded fake router."""
from __future__ import annotations

import base64
import importlib.util
import json
from pathlib import Path

import httpx
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "previz_to_video.py"


def _load():
    spec = importlib.util.spec_from_file_location("previz_to_video", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


previz = _load()


class Router:
    def __init__(self, optional=("input_reference:image",), controls=("layout", "depth"),
                 final="completed"):
        self.requests: list[httpx.Request] = []
        self.final = final
        self.polls = 0
        self.capabilities = {
            "model": "ltx", "default_size": "768x448", "default_seconds": 4, "default_fps": 24,
            "frames": {"offset": 1, "step": 8, "max": 481},
            "control_types": list(controls),
            "modes": {"control": {"required": ["control_reference:video"],
                                  "optional": list(optional)}},
        }

    def __call__(self, request: httpx.Request) -> httpx.Response:
        request.read()
        self.requests.append(request)
        path = request.url.path
        if path == "/v1/videos/capabilities":
            return httpx.Response(200, json=self.capabilities)
        if path == "/v1/images/edits":
            return httpx.Response(200, json={"data": [
                {"b64_json": base64.b64encode(b"styled-png").decode()}
            ]})
        if path == "/v1/videos" and request.method == "POST":
            return httpx.Response(200, json={"id": "video_1", "status": "queued"})
        if path == "/v1/videos/video_1":
            self.polls += 1
            if self.polls < 3:
                return httpx.Response(200, json={
                    "status": "in_progress", "stage": "generating", "progress": 40,
                })
            error = {"code": "engine_failed", "message": "boom"}
            return httpx.Response(200, json={
                "status": self.final, "stage": None, "progress": 100,
                "error": error if self.final == "failed" else None,
            })
        if path == "/v1/videos/video_1/content":
            return httpx.Response(200, content=b"mp4")
        return httpx.Response(404, json={"error": {"message": f"no route {path}"}})

    def sent(self, path: str) -> httpx.Request:
        [found] = [r for r in self.requests if r.url.path == path and r.method == "POST"]
        return found


@pytest.fixture
def renders(monkeypatch):
    """Replace Blender with a fake that writes the three files."""
    calls: list[list[str]] = []

    def run(command, **kwargs):
        calls.append([str(c) for c in command])
        out = Path(command[command.index("--out") + 1])
        for name in ("clay.mp4", "depth.mp4", "first_frame.png"):
            (out / name).write_bytes(name.encode())

    monkeypatch.setattr(previz.subprocess, "run", run)
    monkeypatch.setattr(previz, "POLL_SECONDS", 0)
    return calls


def _run(router: Router, tmp_path: Path, *extra: str, style: bool = True) -> int:
    argv = ["--model", "ltx", "--prompt", "a lighthouse", "--out", str(tmp_path / "out"),
            "--demo", "--blender", "/x/blender", *extra]
    if style:
        argv += ["--style-prompt", "oil painting", "--image-model", "flux"]
    client = httpx.Client(transport=httpx.MockTransport(router), base_url="http://router")
    return previz.main(argv, client=client)


def _multipart(request: httpx.Request) -> dict[str, bytes]:
    boundary = request.headers["content-type"].split("boundary=")[1].encode()
    parts = {}
    for chunk in request.content.split(b"--" + boundary)[1:-1]:
        head, body = chunk.split(b"\r\n\r\n", 1)
        parts[head.split(b'name="')[1].split(b'"')[0].decode()] = body[:-2]
    return parts


def test_render_style_submit_and_download(renders, tmp_path):
    router = Router()

    assert _run(router, tmp_path, "--seconds", "3", "--seed", "7") == 0

    [render] = renders
    assert render[:3] == ["/x/blender", "-b", "--factory-startup"]
    # The clip is rendered on the model's frame grid: 3 s at 24 fps -> 73.
    for name, value in (("--frames", "73"), ("--fps", "24"), ("--size", "768x448")):
        assert render[render.index(name) + 1] == value

    edit = json.loads(router.sent("/v1/images/edits").content)
    assert edit["edit_mode"] is True  # without it the image is not used as source
    assert (edit["model"], edit["width"], edit["height"]) == ("flux", 768, 448)
    assert base64.b64decode(edit["images"][0]) == b"first_frame.png"

    job = _multipart(router.sent("/v1/videos"))
    assert job["control_reference"] == b"clay.mp4"
    assert job["input_reference"] == b"styled-png"
    assert (job["control_type"], job["num_frames"], job["size"], job["seed"]) == (
        b"layout", b"73", b"768x448", b"7",
    )
    assert (tmp_path / "out" / "video.mp4").read_bytes() == b"mp4"


def test_depth_control_sends_the_depth_pass(renders, tmp_path):
    router = Router()
    assert _run(router, tmp_path, "--control", "depth", style=False) == 0
    job = _multipart(router.sent("/v1/videos"))
    assert job["control_reference"] == b"depth.mp4" and "input_reference" not in job


def test_models_without_a_start_image_get_it_as_reference(renders, tmp_path):
    router = Router(optional=("input_references:image",))
    assert _run(router, tmp_path, "--control", "depth") == 0
    assert _multipart(router.sent("/v1/videos"))["input_references"] == b"styled-png"


def test_a_given_first_frame_skips_the_image_model(renders, tmp_path):
    frame = tmp_path / "mine.png"
    frame.write_bytes(b"mine")
    router = Router()
    assert _run(router, tmp_path, "--first-frame", str(frame), style=False) == 0
    assert _multipart(router.sent("/v1/videos"))["input_reference"] == b"mine"


def test_blend_files_and_the_bpy_module_can_render(renders, tmp_path):
    scene = tmp_path / "s.blend"
    scene.write_bytes(b"blend")
    router = Router()
    client = httpx.Client(transport=httpx.MockTransport(router), base_url="http://router")
    argv = ["--model", "ltx", "--prompt", "p", "--out", str(tmp_path / "o"), "--blend",
            str(scene), "--bpy-python", "/x/python", "--control", "depth", "--render-only"]

    assert previz.main(argv, client=client) == 0

    [render] = renders
    assert render[0] == "/x/python" and render[1].endswith("render_passes.py")
    assert render[render.index("--blend") + 1] == str(scene)
    assert not any(r.method == "POST" for r in router.requests)


@pytest.mark.parametrize("router, extra, style, hint", [
    (Router(controls=("depth",)), (), True, "layout"),
    (Router(), (), False, "first frame"),  # layout without a styled frame stays grey
    (Router(optional=()), ("--control", "depth"), True, "start image"),
])
def test_impossible_requests_stop_before_rendering(renders, tmp_path, router, extra, style, hint):
    with pytest.raises(SystemExit, match=hint):
        _run(router, tmp_path, *extra, style=style)
    assert renders == []


def test_failed_job_returns_an_error(renders, tmp_path, capsys):
    assert _run(Router(final="failed"), tmp_path) == 1
    assert "boom" in capsys.readouterr().out


def test_router_errors_are_shown(renders, tmp_path):
    def refuse(request):
        return httpx.Response(507, json={"error": {"message": "disk full"}})

    client = httpx.Client(transport=httpx.MockTransport(refuse), base_url="http://router")
    argv = ["--model", "ltx", "--prompt", "p", "--out", str(tmp_path), "--demo"]
    with pytest.raises(SystemExit, match="disk full"):
        previz.main(argv, client=client)
