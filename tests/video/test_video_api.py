"""The /v1/videos endpoints, through the real router app."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import time
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from conftest import wait_for
from fake_hub import FakeHub
from mlx_server import router
from mlx_server.config import ModelConfig, ServerConfig
from mlx_server.video import downloads, service
from mlx_server.video.scheduler import Scheduler


def _ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", *args], check=True)


@pytest.fixture(scope="session")
def media(tmp_path_factory) -> dict[str, bytes]:
    d = tmp_path_factory.mktemp("media")
    source = ["-f", "lavfi", "-i", "testsrc=size=64x48:rate=8:duration=1"]
    for name in ("a.png", "a.jpg"):
        _ffmpeg(*source, "-frames:v", "1", str(d / name))
    # Homebrew's ffmpeg has no webp encoder (decoding works).
    Image.new("RGB", (64, 48), "red").save(d / "a.webp")
    for name in ("a.mp4", "a.mov", "a.webm"):
        _ffmpeg(*source, "-pix_fmt", "yuv420p", str(d / name))
    files = {p.suffix[1:]: p.read_bytes() for p in d.iterdir()}
    sound = d / "sound"  # apart, so the suffix keys above stay unambiguous
    sound.mkdir()
    tone = ["-f", "lavfi", "-i", "sine=sample_rate=44100:duration=2"]
    for name in ("a.wav", "a.mp3", "a.flac", "a.ogg", "a.aac", "a.m4a"):
        _ffmpeg(*tone, "-ac", "2", *(["-c:a", "libopus"] if name == "a.ogg" else []), str(sound / name))
    files |= {p.suffix[1:]: p.read_bytes() for p in sound.iterdir()}
    # A song with cover art has a video stream too.
    _ffmpeg(*tone, "-i", str(d / "a.png"), "-map", "0:a", "-map", "1:v", "-c:v", "copy",
            "-disposition:v", "attached_pic", str(sound / "cover.mp3"))
    _ffmpeg(*source, *tone, "-pix_fmt", "yuv420p", "-shortest", str(sound / "both.mp4"))
    files["cover.mp3"] = (sound / "cover.mp3").read_bytes()
    files["video+audio"] = (sound / "both.mp4").read_bytes()
    files["txt"] = b"not media at all"
    files["m3u8"] = b"#EXTM3U\n#EXTINF:1,\n/etc/hosts\n#EXT-X-ENDLIST\n"
    return files


@pytest.fixture
def cfg(fake_backend) -> ServerConfig:
    video = ModelConfig(
        name="vid", source="org/vid", backend="fake-video", memory_gb=5,
        video={
            "family": "basic",
            "loras": {"depth-ctl": {"path": "o/r:d.safetensors"}},
            "control_loras": {"depth": "depth-ctl"},
        },
    )
    return ServerConfig(
        max_total_memory_gb=None, min_free_memory_gb=0, video_ttl_hours=1,
        video_max_queued=3, video_upload_limit_mb=1,
        models=[video, ModelConfig(name="llm", source="s", backend="mlx-lm")],
    )


@pytest.fixture
def hub(tmp_path) -> FakeHub:
    return FakeHub(tmp_path / "hub")


@pytest.fixture
def scheduler(store, runner_argv):
    s = Scheduler(store, runner_argv=runner_argv)
    yield s
    s.stop_all(timeout=5)


@pytest.fixture
def client(monkeypatch, cfg, hub, scheduler, store):
    monkeypatch.setattr(router, "_cfg", cfg)
    monkeypatch.setattr(router, "_mem", None)
    monkeypatch.setattr(router, "_video_scheduler_instance", scheduler)
    monkeypatch.setattr(router, "_video_hub_instance", hub)
    monkeypatch.setattr(service, "default_store", lambda: store)
    return TestClient(router.app)


def _submit(client, fields=None, files=None, **kw):
    data = {"model": "vid", "prompt": "a red fox", **(fields or {})}
    if files is None:
        return client.post("/v1/videos", json=data, **kw)
    return client.post("/v1/videos", data=data, files=files, **kw)


def _message(resp) -> str:
    return resp.json()["error"]["message"]


def _finish(store, job_id, status="completed"):
    store.update(job_id, status="in_progress")
    if status == "completed":
        d = store.job_dir(job_id)
        (d / "output.mp4").write_bytes(b"video-bytes")
        (d / "thumbnail.jpg").write_bytes(b"jpeg-bytes")
        store.update(job_id, status="completed", progress=100, output={
            "width": 128, "height": 96, "fps": 8, "frames": 16, "duration": 2.0,
        })
    else:
        store.update(job_id, status="failed", error={"code": "engine_failed", "message": "boom"})


def _nothing_left(store) -> bool:
    return not store.root.exists() or list(store.root.iterdir()) == []


# ── create ─────────────────────────────────────────────────────────────────

def test_empty_list(client):
    assert client.get("/v1/videos").json() == {
        "object": "list", "data": [], "first_id": None, "last_id": None, "has_more": False,
    }


def test_text_to_video_job_object(client, store):
    resp = _submit(client, {"seed": 7})

    assert resp.status_code == 200, resp.text
    body = resp.json()
    created = body.pop("created_at")
    job_id = body.pop("id")
    assert isinstance(created, int) and job_id.startswith("video_")
    assert body == {
        "object": "video", "model": "vid", "status": "queued", "progress": 0,
        "stage": None, "mode": "t2v", "prompt": "a red fox", "seconds": "1.125",
        "size": "64x48", "fps": 8.0, "num_frames": 9, "seed": 7, "error": None,
        "completed_at": None, "expires_at": None,
    }
    assert store.get(job_id).request.memory_wait_timeout_s == 3600
    assert client.get(f"/v1/videos/{job_id}").json()["id"] == job_id


@pytest.mark.parametrize("files, extra, mode, stored", [
    ([("input_reference", "png")], {}, "i2v", {"first_frame": ".png"}),
    ([("input_reference", "jpg")], {}, "i2v", {"first_frame": ".jpg"}),
    ([("input_reference", "webp")], {}, "i2v", {"first_frame": ".webp"}),
    ([("input_reference", "mp4")], {}, "v2v", {"source_video": ".mp4"}),
    ([("input_reference", "webm")], {}, "v2v", {"source_video": ".webm"}),
    ([("input_reference", "mov"), ("mask_reference", "png")], {}, "v2v",
     {"source_video": ".mp4", "mask": ".png"}),
    ([("input_reference", "png"), ("last_frame", "jpg")], {}, "flf2v",
     {"first_frame": ".png", "last_frame": ".jpg"}),
    ([("control_reference", "mp4"), ("input_reference", "png")], {"control_type": "depth"},
     "control", {"control_video": ".mp4", "first_frame": ".png"}),
])
def test_uploads_select_the_mode(client, store, media, files, extra, mode, stored):
    upload = [(field, (f"x.{kind}", media[kind])) for field, kind in files]

    resp = _submit(client, extra, files=upload)

    assert resp.status_code == 200, resp.text
    assert resp.json()["mode"] == mode
    inputs = store.get(resp.json()["id"]).request.inputs
    for name, suffix in stored.items():
        path = store.job_dir(resp.json()["id"]) / getattr(inputs, name)
        assert path.suffix == suffix and path.stat().st_size > 0


def test_several_reference_images_keep_their_order(client, store, media):
    files = [("input_references", ("1", media["png"])), ("input_references", ("2", media["jpg"]))]
    job_id = _submit(client, files=files).json()["id"]

    refs = store.get(job_id).request.inputs.reference_images

    assert [r.rsplit(".", 1)[1] for r in refs] == ["png", "jpg"]


def test_file_type_comes_from_the_content_not_the_name(client, media):
    resp = _submit(client, files=[("input_reference", ("clip.mp4", media["png"]))])
    assert resp.json()["mode"] == "i2v"


@pytest.mark.parametrize("seconds, status", [("0.5", 200), ("2", 400)])
def test_inputs_that_must_cover_the_clip_are_checked_for_length(
    client, media, seconds, status
):
    # The test clip lasts one second; the fake engine needs v2v sources to be
    # at least as long as the requested output.
    resp = _submit(
        client, {"seconds": seconds}, files=[("input_reference", ("v", media["mp4"]))]
    )
    assert resp.status_code == status, resp.text


@pytest.mark.parametrize("field, kind", [
    ("input_reference", "txt"),
    ("input_reference", "m3u8"),
    ("last_frame", "mp4"),
    ("input_references", "mp4"),
    ("control_reference", "png"),
])
def test_wrong_media_is_rejected(client, store, media, field, kind):
    files = [(field, ("f", media[kind]))]
    if field == "last_frame":
        files.append(("input_reference", ("s", media["png"])))

    resp = _submit(client, files=files)

    assert resp.status_code == 400, resp.text
    assert field in _message(resp)
    assert _nothing_left(store)


@pytest.mark.parametrize("fields, files, hint", [
    ({"bogus": "1"}, [("input_reference", "png")], "bogus"),
    ({}, [("bogus_file", "png")], "bogus_file"),
    ({}, [("input_reference", "png"), ("input_reference", "png")], "input_reference"),
    ({"input_reference": "/etc/passwd"}, [("last_frame", "png")], "input_reference"),
    ({"size": "65x48"}, [("input_reference", "png")], "size"),
])
def test_bad_multipart_requests(client, store, media, fields, files, hint):
    upload = [(f, ("f", media[k])) for f, k in files]
    resp = _submit(client, fields, files=upload)
    assert resp.status_code == 400, resp.text
    assert hint in _message(resp)
    assert _nothing_left(store)


@pytest.mark.parametrize("payload, status, hint", [
    ({"prompt": "x"}, 400, "model"),
    ({"model": "nope", "prompt": "x"}, 404, "nope"),
    ({"model": "llm", "prompt": "x"}, 400, "video"),
    ({"model": "vid"}, 400, "prompt"),
    ({"model": "vid", "prompt": "x", "input_reference": "http://x/y.png"}, 400, "multipart"),
    ({"model": ["vid"], "prompt": "x"}, 400, "model"),
    ([1], 400, "object"),
])
def test_bad_json_requests(client, payload, status, hint):
    resp = client.post("/v1/videos", json=payload)
    assert resp.status_code == status, resp.text
    assert hint in _message(resp)


def test_malformed_json_and_other_content_types(client):
    bad = client.post("/v1/videos", content=b"{", headers={"content-type": "application/json"})
    assert bad.status_code == 400
    form = client.post("/v1/videos", data={"model": "vid", "prompt": "x"})
    assert form.status_code == 415


@pytest.mark.parametrize("method, path", [("post", "/v1/videos"), ("delete", "/v1/videos/{id}")])
def test_cross_origin_browser_requests_are_refused(client, store, method, path):
    job_id = _submit(client).json()["id"]
    kwargs = {"json": {"model": "vid", "prompt": "x"}} if method == "post" else {}

    resp = getattr(client, method)(
        path.format(id=job_id), headers={"origin": "https://evil.example"}, **kwargs
    )

    assert resp.status_code == 403
    assert [j.id for j in store.list()] == [job_id]


def test_same_origin_is_allowed(client):
    assert _submit(client, headers={"origin": "http://testserver"}).status_code == 200


def test_upload_limit(client, store):
    files = [("input_reference", ("big", b"x" * (1024 * 1024 + 1)))]
    resp = _submit(client, files=files)
    assert resp.status_code == 413
    assert _nothing_left(store)


def test_body_without_a_length_is_refused(client):
    resp = client.post(
        "/v1/videos", content=iter([b"{}"]), headers={"content-type": "application/json"}
    )
    assert resp.status_code == 411


def test_queue_limit(client, store):
    ids = [_submit(client).json()["id"] for _ in range(3)]
    assert _submit(client).status_code == 429

    _finish(store, ids[0])

    assert _submit(client).status_code == 200


def test_model_larger_than_the_memory_cap_is_refused(client, cfg):
    cfg.max_total_memory_gb = 4
    resp = _submit(client)
    assert resp.status_code == 400
    assert "max_total_memory_gb" in _message(resp)


@pytest.mark.parametrize("setup, status, kind", [
    ({"free": 0}, 507, "insufficient_disk"),
    ({"gated": ("org/weights",)}, 403, "gated"),
    ({"offline": True}, 503, "unavailable"),
])
def test_download_problems_surface_at_submit(
    client, store, hub, fake_backend, setup, status, kind
):
    fake_backend.repos = ("org/weights",)
    for key, value in setup.items():
        setattr(hub, key, value)

    resp = _submit(client)

    assert resp.status_code == status, resp.text
    assert resp.json()["error"]["type"] == kind
    assert _nothing_left(store)


def test_submitting_downloads_nothing(client, hub, fake_backend):
    fake_backend.repos = ("org/weights",)
    assert _submit(client).status_code == 200
    assert hub.cached(downloads.Download("org/weights")) is None


# ── read ───────────────────────────────────────────────────────────────────

def test_list_is_newest_first_and_pages(client):
    ids = []
    for _ in range(3):
        ids.append(_submit(client).json()["id"])
        time.sleep(0.01)

    page = client.get("/v1/videos", params={"limit": 2}).json()
    assert [j["id"] for j in page["data"]] == ids[:0:-1]
    assert (page["first_id"], page["last_id"], page["has_more"]) == (ids[2], ids[1], True)

    rest = client.get("/v1/videos", params={"limit": 2, "after": ids[1]}).json()
    assert [j["id"] for j in rest["data"]] == [ids[0]] and not rest["has_more"]

    oldest = client.get("/v1/videos", params={"order": "asc"}).json()
    assert [j["id"] for j in oldest["data"]] == ids


@pytest.mark.parametrize("params", [
    {"limit": 0}, {"limit": 101}, {"order": "up"}, {"after": "video_" + "0" * 32},
])
def test_bad_list_parameters(client, params):
    assert client.get("/v1/videos", params=params).status_code == 400


@pytest.mark.parametrize("path", ["", "/content"])
def test_unknown_job_is_404(client, path):
    for job_id in ("video_" + "0" * 32, "nonsense"):
        assert client.get(f"/v1/videos/{job_id}{path}").status_code == 404
    assert client.delete(f"/v1/videos/video_{'0' * 32}").status_code == 404


def test_completed_job_reports_the_actual_output(client, store):
    job_id = _submit(client).json()["id"]
    _finish(store, job_id)

    body = client.get(f"/v1/videos/{job_id}").json()

    assert (body["size"], body["seconds"], body["num_frames"]) == ("128x96", "2", 16)
    assert body["expires_at"] == body["completed_at"] + 3600


def test_failed_job_reports_the_error(client, store):
    job_id = _submit(client).json()["id"]
    _finish(store, job_id, "failed")

    body = client.get(f"/v1/videos/{job_id}").json()

    assert body["error"] == {"code": "engine_failed", "message": "boom"}
    assert client.get(f"/v1/videos/{job_id}/content").status_code == 409


def test_error_messages_do_not_reveal_the_home_directory(client, store):
    job_id = _submit(client).json()["id"]
    store.update(job_id, status="failed", error={
        "code": "engine_failed", "message": f"missing {Path.home()}/models/x.safetensors",
    })

    error = client.get(f"/v1/videos/{job_id}").json()["error"]

    assert error["message"] == "missing ~/models/x.safetensors"


def test_content(client, store):
    job_id = _submit(client).json()["id"]
    assert client.get(f"/v1/videos/{job_id}/content").status_code == 409
    _finish(store, job_id)

    video = client.get(f"/v1/videos/{job_id}/content")
    thumb = client.get(f"/v1/videos/{job_id}/content", params={"variant": "thumbnail"})

    assert (video.content, video.headers["content-type"]) == (b"video-bytes", "video/mp4")
    assert (thumb.content, thumb.headers["content-type"]) == (b"jpeg-bytes", "image/jpeg")
    bad = client.get(f"/v1/videos/{job_id}/content", params={"variant": "spritesheet"})
    assert bad.status_code == 400


# ── delete ─────────────────────────────────────────────────────────────────

def test_delete_removes_a_job(client, store):
    job_id = _submit(client).json()["id"]

    resp = client.delete(f"/v1/videos/{job_id}")

    assert resp.json() == {"id": job_id, "object": "video.deleted", "deleted": True}
    assert _nothing_left(store)


def test_delete_cancels_a_running_job_first(client, store, scheduler):
    job_id = _submit(client, {"extra_params": json.dumps({"behavior": "hang"})}).json()["id"]
    scheduler.tick()
    wait_for(lambda: scheduler.waiting_for_memory())
    store.grant_memory(job_id, 5)
    wait_for((store.job_dir(job_id) / "engine.ready").exists)
    engine_dir = store.job_dir(job_id)

    resp = client.delete(f"/v1/videos/{job_id}")

    assert resp.status_code == 200, resp.text
    assert not engine_dir.exists()


# ── audio uploads ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind, suffix", [
    ("wav", ".wav"), ("mp3", ".mp3"), ("flac", ".flac"), ("ogg", ".ogg"), ("aac", ".aac"),
    ("m4a", ".mp4"), ("cover.mp3", ".mp3"), ("video+audio", ".mp4"),
])
def test_audio_uploads(client, store, media, kind, suffix):
    resp = _submit(client, {"mode": "a2v"}, files=[("input_audio", ("song", media[kind]))])

    assert resp.status_code == 200, resp.text
    assert resp.json()["mode"] == "a2v"
    stored = store.get(resp.json()["id"]).request.inputs.audio
    assert stored == f"inputs/audio{suffix}"
    assert (store.job_dir(resp.json()["id"]) / stored).stat().st_size > 0


def test_audio_with_a_first_frame(client, store, media):
    files = [("input_audio", ("a", media["wav"])), ("input_reference", ("s", media["png"]))]

    resp = _submit(client, {"mode": "a2v"}, files=files)

    assert resp.status_code == 200, resp.text
    inputs = store.get(resp.json()["id"]).request.inputs
    assert (inputs.audio, inputs.first_frame) == ("inputs/audio.wav", "inputs/first_frame.png")


@pytest.mark.parametrize("fields, files, hint", [
    ({"mode": "a2v"}, [("input_audio", "mp4")], "no audio stream"),
    ({"mode": "a2v"}, [("input_audio", "png")], "no audio stream"),
    ({"mode": "a2v"}, [("input_audio", "txt")], "input_audio"),
    ({"mode": "a2v"}, [("input_audio", "m3u8")], "input_audio"),
    ({"mode": "a2v"}, [("input_reference", "png")], "needs audio"),
    ({"mode": "a2v"}, [("input_audio", "wav"), ("input_audio", "wav")], "given twice"),
    ({"mode": "a2v"}, [("input_audio", "wav"), ("input_reference", "mp4")], "source_video"),
    ({}, [("input_audio", "wav")], "does not use audio"),
    ({}, [("input_audio", "wav"), ("input_reference", "png")], "does not use audio"),
    ({}, [("input_reference", "wav")], "input_reference"),
])
def test_refused_audio_uploads(client, store, media, fields, files, hint):
    upload = [(f, ("f", media[k])) for f, k in files]

    resp = _submit(client, fields, files=upload)

    assert resp.status_code == 400, resp.text
    assert hint in _message(resp)
    assert _nothing_left(store)


# ── capabilities ───────────────────────────────────────────────────────────

def test_capabilities(client):
    listing = client.get("/v1/videos/capabilities").json()
    assert [m["model"] for m in listing["data"]] == ["vid"]

    one = client.get("/v1/videos/capabilities", params={"model": "vid"}).json()

    assert one == listing["data"][0]
    assert one["modes"]["flf2v"]["required"] == ["input_reference:image", "last_frame:image"]
    assert one["modes"]["control"]["required"] == ["control_reference:video"]
    assert one["modes"]["a2v"]["required"] == ["input_audio:audio"]
    assert one["modes"]["a2v"]["optional"] == ["input_reference:image"]
    assert "strength" in one["modes"]["v2v"]["fields"]
    assert one["control_types"] == ["depth"]  # layout has no LoRA configured
    assert one["frames"] == {"offset": 1, "step": 8, "max": 241}
    assert one["loras"] == ["depth-ctl"]


@pytest.mark.parametrize("model, status", [("llm", 400), ("nope", 404)])
def test_capabilities_of_a_non_video_model(client, model, status):
    resp = client.get("/v1/videos/capabilities", params={"model": model})
    assert resp.status_code == status


# ── end to end ─────────────────────────────────────────────────────────────

def test_submit_to_download_through_the_running_router(client, media, monkeypatch):
    monkeypatch.setattr(service, "LOOP_SECONDS", 0.05)
    with client:  # runs the lifespan, and with it the job loop
        resp = _submit(client, files=[("input_reference", ("s.png", media["png"]))])
        job_id = resp.json()["id"]

        def done():
            body = client.get(f"/v1/videos/{job_id}").json()
            return body if body["status"] in ("completed", "failed") else None

        body = wait_for(done, what="completion")

        assert body["status"] == "completed", body
        assert (body["size"], body["progress"]) == ("64x48", 100)
        video = client.get(f"/v1/videos/{job_id}/content").content
    assert video[4:8] == b"ftyp"


def test_previz_script_against_the_real_api(client, cfg, store, tmp_path, monkeypatch):
    """The workflow script and the API agree on capabilities, fields and files.
    Only Blender is faked (it writes real media)."""
    spec = importlib.util.spec_from_file_location(
        "previz_to_video", Path(__file__).resolve().parents[2] / "scripts" / "previz_to_video.py"
    )
    previz = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previz)
    monkeypatch.setattr(previz, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(service, "LOOP_SECONDS", 0.05)

    def blender(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        frames = command[command.index("--frames") + 1]
        for name in ("clay.mp4", "depth.mp4"):
            _ffmpeg("-f", "lavfi", "-i", "testsrc=size=64x48:rate=8", "-frames:v", frames,
                    "-pix_fmt", "yuv420p", str(out / name))
        _ffmpeg("-f", "lavfi", "-i", "testsrc=size=64x48", "-frames:v", "1",
                str(out / "first_frame.png"))

    # Replace the script's own view of subprocess only: the helpers here and the
    # API still need the real one.
    monkeypatch.setattr(previz, "subprocess", types.SimpleNamespace(run=blender))
    frame = tmp_path / "start.png"
    Image.new("RGB", (64, 48), "blue").save(frame)

    with client:
        code = previz.main([
            "--model", "vid", "--prompt", "a fox", "--demo", "--blender", "/x/blender",
            "--control", "depth", "--first-frame", str(frame), "--seconds", "2",
            "--out", str(tmp_path / "out"),
        ], client=client)

    assert code == 0
    [job] = store.list()
    assert (job.request.mode, job.request.control_type) == ("control", "depth")
    assert job.request.num_frames == 17
    assert job.request.inputs.first_frame and job.request.inputs.control_video
    assert (tmp_path / "out" / "video.mp4").read_bytes()[4:8] == b"ftyp"


@pytest.mark.parametrize("with_audio", [True, False])
def test_probe_reports_whether_a_video_has_sound(tmp_path, with_audio):
    from mlx_server.video.media import probe

    out = tmp_path / "v.mp4"
    sound = ["-f", "lavfi", "-i", "sine=duration=1"] if with_audio else []
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=64x48:rate=8:duration=1", *sound,
            "-pix_fmt", "yuv420p", str(out))

    info = probe(out)

    assert info.has_audio is with_audio and (info.width, info.height) == (64, 48)
