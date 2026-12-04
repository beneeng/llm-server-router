"""Find the stage at which a Krea 2 text-to-image request turns non-finite (black image).

Run under the image env with the router stopped:
    ~/.local/share/mlx/venvs/image/bin/python scripts/diag_krea2_nan.py CASES.json [options]

CASES.json: [{"prompt", "seed", "width", "height", "steps", "black"}, ...]
Mirrors `Krea2.generate_image` so every intermediate can be checked.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import mlx.core as mx
from mflux.models.common.config.config import Config
from mflux.models.common.vae.vae_util import VAEUtil
from mflux.models.krea2.latent_creator.krea2_latent_creator import Krea2LatentCreator
from mflux.models.krea2.model.krea2_sampler import Krea2Sampler
from mflux.models.krea2.model.krea2_transformer.timestep_embedder import Krea2TimestepMLP
from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer

from _mflux_krea2_model import Krea2Unified


def stat(x: mx.array) -> str:
    f = x.astype(mx.float32)
    bad = int((~mx.isfinite(f)).sum())
    peak = float(mx.where(mx.isfinite(f), mx.abs(f), 0).max())
    return f"nonfinite={bad}/{f.size} absmax={peak:.4g}"


def finite(x: mx.array) -> bool:
    return bool(mx.isfinite(x.astype(mx.float32)).all())


def trace_forward(tr: Krea2Transformer, latents, ts, embeds) -> None:
    """The uncompiled forward, evaluated and reported stage by stage."""
    def show(name, x):
        mx.eval(x)
        print(f"      {name}: {stat(x)}", flush=True)
        return x

    bs, _, h, w = latents.shape
    h_, w_ = h // tr.patch, w // tr.patch
    img = show("first", tr.first(Krea2Transformer._patchify(latents, tr.patch)))
    t = tr.tmlp(Krea2TimestepMLP.timestep_embedding(ts, tr.tdim)[:, None, :].astype(img.dtype))
    tvec = show("tproj", tr.tproj(t))
    ctx = show("txtfusion", tr.txtfusion(tr._unpack_context(embeds), mask=None))
    ctx = show("txtmlp", tr.txtmlp(ctx))
    x = mx.concatenate([ctx, img], axis=1)
    gh, gw = mx.meshgrid(mx.arange(h_, dtype=mx.float32), mx.arange(w_, dtype=mx.float32), indexing="ij")
    imgids = mx.stack([mx.zeros_like(gh), gh, gw], axis=-1).reshape(1, h_ * w_, 3)
    pos = mx.concatenate([mx.zeros((bs, ctx.shape[1], 3)), mx.broadcast_to(imgids, (bs, h_ * w_, 3))], axis=1)
    freqs = tr.pe_embedder(pos)
    for i, block in enumerate(tr.blocks):
        x = show(f"block[{i}] (txt_len={ctx.shape[1]})", block(x, tvec, freqs, None))
        if not finite(x):
            return
    show("last", tr.last(x, t))


def run(model, case: dict, args) -> dict:
    scheduler = Krea2Unified._resolve_scheduler(args.scheduler)
    config = Config(model_config=model.model_config, num_inference_steps=case["steps"], height=case["height"],
                    width=case["width"], guidance=1.0, scheduler=scheduler)
    sigmas = config.scheduler.sigmas
    latents = Krea2LatentCreator.create_noise(case["seed"], config.height, config.width)
    model.prompt_cache.clear()
    embeds, _ = model._encode_prompts(prompt=case["prompt"], negative_prompt=None, guidance=1.0)
    mx.eval(latents, embeds)
    result = {"seed": case["seed"], "tokens": embeds.shape[1], "fail": None}
    if not finite(embeds):
        result["fail"] = "text_encoder"
        return result
    if args.compile:
        predict = Krea2Unified._predict(model.transformer, embeds, None, 1.0)
    else:
        def predict(latents, timestep):
            return model.transformer(latents, timestep, embeds)
    stepper = Krea2Sampler.make_stepper(scheduler, sigmas, case["seed"])
    for t in config.time_steps:
        ts = sigmas[t].reshape(1)
        v = predict(latents=latents, timestep=ts)
        mx.eval(v)
        if not finite(v):
            result["fail"] = f"velocity step {t}"
            if args.trace:
                print(f"    trace step {t}, input latents {stat(latents)}")
                trace_forward(model.transformer, latents, ts, embeds)
            return result
        latents = stepper.step(t, latents, v, latents - sigmas[t] * v)
        mx.eval(latents)
        if not finite(latents):
            result["fail"] = f"sampler step {t}"
            return result
    decoded = VAEUtil.decode(vae=model.vae, latent=latents, tiling_config=model.tiling_config)
    mx.eval(decoded)
    if not finite(decoded):
        result["fail"] = "vae"
        print(f"    latents into vae: {stat(latents)}")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cases", type=Path)
    p.add_argument("--only", choices=("black", "ok", "all"), default="black")
    p.add_argument("--limit", type=int, default=10)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--quantize", type=int, default=8, help="0 = no quantization")
    p.add_argument("--scheduler", default=None, choices=("er_sde", "euler"))
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--float32", action="store_true", help="transformer weights in float32 (needs --quantize 0)")
    p.add_argument("--trace", action="store_true", help="per-block report of the first failing forward")
    args = p.parse_args()

    cases = json.loads(args.cases.read_text())
    if args.only != "all":
        cases = [c for c in cases if c["black"] == (args.only == "black")]
    cases = cases[: args.limit]

    model = Krea2Unified(quantize=args.quantize or None)
    if args.float32:
        from mlx.utils import tree_map
        model.transformer.update(tree_map(
            lambda a: a.astype(mx.float32) if a.dtype == mx.bfloat16 else a, model.transformer.parameters()))
    print(f"mlx {mx.__version__} quantize={args.quantize} scheduler={args.scheduler or 'er_sde'}"
          f" compile={args.compile} float32={args.float32}", flush=True)
    failed = 0
    for case in cases:
        for _ in range(args.repeat):
            r = run(model, case, args)
            failed += r["fail"] is not None
            print(f"  {r} {case['width']}x{case['height']} black_before={case['black']}", flush=True)
    print(f"failed {failed}/{len(cases) * args.repeat}")


if __name__ == "__main__":
    main()
