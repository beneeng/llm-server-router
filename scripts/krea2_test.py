#!/usr/bin/env python3
"""Download + smoke-test the Krea 2 entries from ~/.config/mlx/models.yaml.

Run it yourself with the tool venv python (the one that can import mlx_server):

    ~/.local/share/uv/tools/mlx-server/bin/python scripts/krea2_test.py --check
    ~/.local/share/uv/tools/mlx-server/bin/python scripts/krea2_test.py
    ~/.local/share/uv/tools/mlx-server/bin/python scripts/krea2_test.py --models kroma
    ~/.local/share/uv/tools/mlx-server/bin/python scripts/krea2_test.py --no-lora

Per model, in order:

1. Gating check. `krea/Krea-2-Turbo` (and `black-forest-labs/flux-3-image-klein`) are
   gated `auto`: HF_TOKEN must belong to a user who accepted the terms. A 403 here
   means "click Agree on the model page first", nothing else will work.
2. Download. Only the files mflux 0.24 actually loads for Krea 2 Turbo: the native
   single-file transformer (`turbo.safetensors`), vae/, text_encoder/, tokenizer/. It
   deliberately skips the redundant diffusers shards the Turbo repo also carries.
3. `kroma` only: assemble `~/.local/share/mlx/models/kroma/` as a Krea-layout tree out
   of symlinks. mflux rejects a bare .safetensors as --model-path and resolves
   vae/text_encoder/tokenizer relative to that root, so Kroma needs the base repo's
   sidecars around it. Its weights are linked as `turbo.safetensors`, the name
   Krea2WeightDefinition._select_transformer_variant probes first.
4. Run. The wrapper is started directly on --port (6399), the router stays untouched on
   6300. --no-lora strips the LoRA flags for an A/B baseline; the LoRA is baked in at
   load time, so that genuinely needs its own process.
5. Stop. --keep leaves the server up so you can generate by hand:

    curl -X POST http://127.0.0.1:6399/v1/images/generations \
      -H 'Content-Type: application/json' \
      -d '{"model":"krea2-turbo","prompt":"...","seed":1337,"size":"1024x1024"}' \
      | python3 -c "import sys,json,base64;open('out.png','wb').write(base64.b64decode(json.load(sys.stdin)['data'][0]['b64_json']))"

To put the alias on 6300 afterwards you must restart the router - the config is read
once at startup: mlx stop && mlx start.
"""
from __future__ import annotations

import argparse
import base64
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).parent.parent))

from mlx_server.config import load_config  # noqa: E402

KREA_TURBO = "krea/Krea-2-Turbo"
KROMA = "lodestones/Kroma"
KROMA_FILE = "kroma-v0.3.1-turbo-opd.safetensors"
KROMA_ROOT = Path("~/.local/share/mlx/models/kroma").expanduser()
LOG_PATH = Path("~/.local/share/mlx/logs/krea2_test.log").expanduser()

# What mflux 0.24's Krea2WeightDefinition.get_download_patterns() asks for on Turbo.
TURBO_PATTERNS = [
    "turbo.safetensors",
    "vae/*.safetensors",
    "vae/*.json",
    "text_encoder/*.safetensors",
    "text_encoder/*.json",
    "tokenizer/**",
]


def _headers() -> dict:
    token = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def check_gating(repo: str) -> tuple[bool, bool]:
    """Return (is_gated, we_can_download_it)."""
    import json
    import urllib.request

    try:
        req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}", headers=_headers())
        gated = bool(json.load(urllib.request.urlopen(req, timeout=30)).get("gated"))
    except Exception as exc:  # noqa: BLE001 - no answer just means "try to download"
        print(f"  ⚠️  gating probe failed for {repo}: {exc}")
        return False, True
    probe = httpx.head(
        f"https://huggingface.co/{repo}/resolve/main/model_index.json",
        headers=_headers(), follow_redirects=True, timeout=30,
    )
    if gated and probe.status_code != 200:
        print(f"  ❌ {repo}: gated, HTTP {probe.status_code} → accept at https://huggingface.co/{repo}")
    elif gated:
        print(f"  ✅ {repo}: gated, terms accepted")
    else:
        print(f"  ✅ {repo}: not gated")
    return gated, probe.status_code == 200


def download(repo: str, allow: list[str]) -> Path:
    print(f"  downloading {repo} … large, this prints nothing until it is done")
    return Path(snapshot_download(repo, allow_patterns=allow))


def build_kroma_tree(turbo_snapshot: Path, kroma_snapshot: Path) -> None:
    """Kroma weights as turbo.safetensors + the base repo's sidecars, all symlinked."""
    KROMA_ROOT.mkdir(parents=True, exist_ok=True)
    links = {"turbo.safetensors": kroma_snapshot / KROMA_FILE}
    links.update({sub: turbo_snapshot / sub for sub in ("vae", "text_encoder", "tokenizer")})
    for name, target in links.items():
        dst = KROMA_ROOT / name
        if dst.is_symlink():
            dst.unlink()
        elif dst.exists():
            print(f"  keeping existing {name} (already a real file/dir)")
            continue
        if not target.exists():
            raise SystemExit(f"missing {target}; run without --skip-download")
        dst.symlink_to(target)
    print(f"  {KROMA_ROOT}:")
    for p in sorted(KROMA_ROOT.iterdir()):
        print(f"    {p.name} -> {os.readlink(p) if p.is_symlink() else '(real)'}")


def _strip_lora(argv: list[str]) -> list[str]:
    out, skipping = [], False
    for tok in argv:
        if tok in ("--lora-paths", "--lora-scales"):
            skipping = True
            continue
        if skipping and not tok.startswith("--"):
            continue
        skipping = False
        out.append(tok)
    return out


def start(argv: list[str], port: int, timeout: float) -> subprocess.Popen:
    if httpx.get(f"http://127.0.0.1:{port}/", timeout=1.0).status_code == 200:
        raise SystemExit(f"something already answers on {port} - pass another --port")
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log = open(LOG_PATH, "wb")
    print(f"  starting on {port}, log: {LOG_PATH} (load takes minutes)")
    proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"  backend exited with {proc.returncode}. Last 40 log lines:\n")
            print("\n".join(LOG_PATH.read_text(errors="replace").splitlines()[-40:]))
            raise SystemExit(1)
        try:
            if httpx.get(f"http://127.0.0.1:{port}/", timeout=2.0).status_code == 200:
                print("  health OK")
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(2.0)
    proc.terminate()
    raise SystemExit(f"not healthy within {timeout:.0f}s - see {LOG_PATH}")


def generate(port: int, prompt: str, seed: int, size: str, steps: int | None, out_dir: Path) -> None:
    body: dict = {"prompt": prompt, "seed": seed, "size": size}
    if steps:
        body["steps"] = steps
    t0 = time.time()
    r = httpx.post(f"http://127.0.0.1:{port}/v1/images/generations", json=body, timeout=1800)
    secs = time.time() - t0
    if r.status_code != 200:
        print(f"  HTTP {r.status_code}: {r.text[:600]}")
        return
    png = out_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-seed{seed}.png"
    png.write_bytes(base64.b64decode(r.json()["data"][0]["b64_json"]))
    print(f"  {secs:6.1f}s → {png} ({png.stat().st_size / 1e6:.1f} MB)")


def repos_for(model) -> list[str]:
    """Repos whose terms have to be accepted before this entry can load anything."""
    return [KREA_TURBO] if model.backend == "krea2" and model.source == "krea2" else [model.source]


def main() -> None:
    ap = argparse.ArgumentParser(description="download and smoke-test the Krea 2 entries")
    ap.add_argument("--models", default="krea2-turbo", help="comma-separated aliases from models.yaml")
    ap.add_argument("--port", type=int, default=6399, help="test port; the router stays on 6300")
    ap.add_argument("--prompt", default="a photorealistic portrait of a woman in natural light, 85mm")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--size", default="1024x1024")
    ap.add_argument("--steps", type=int, default=None, help="override mflux's per-model default")
    ap.add_argument("--no-lora", action="store_true", help="strip --lora-* (separate cold run)")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--check", action="store_true", help="only check gating and paths, run nothing")
    ap.add_argument("--load-timeout", type=float, default=2400)
    ap.add_argument("--keep", action="store_true", help="leave the last backend running")
    ap.add_argument("--out", default=str(Path("~/.local/share/mlx/test-output").expanduser()))
    args = ap.parse_args()

    cfg = load_config()
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        model = cfg.model_by_name(name)
        if model is None:
            print(f"!! no model {name!r}; image aliases: "
                  f"{[m.name for m in cfg.models if m.backend in ('krea2', 'moss-image', 'qwen-image-21', 'mflux2', 'flux3-klein')]}")
            continue
        print(f"\n=== {name} (backend {model.backend}, configured port {model.port}) ===")

        for repo in repos_for(model):
            check_gating(repo)
        if args.check:
            continue

        if not args.skip_download:
            if model.source == "krea2":  # the kroma entry: --model is an alias, weights come from a path
                base = download(KREA_TURBO, TURBO_PATTERNS)
                kroma = download(KROMA, [KROMA_FILE])
                build_kroma_tree(base, kroma)
            elif "/" in model.source:
                download(model.source, TURBO_PATTERNS)

        argv = [str(a) for a in model.server_args()]
        argv[argv.index("--port") + 1] = str(args.port)
        if args.no_lora:
            argv = _strip_lora(argv)
            print("  LoRA stripped for this baseline run")
        print(f"  argv: {' '.join(argv)}")

        proc = start(argv, args.port, args.load_timeout)
        generate(args.port, args.prompt, args.seed, args.size, args.steps, out_dir)
        if args.keep:
            print(f"  left running (pid {proc.pid}); stop with: kill {proc.pid}")
        else:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    main()
