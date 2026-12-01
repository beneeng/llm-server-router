"""MOSS-Image server (mflux `MOSSImage`): text-to-image only.

`--model` is an mflux alias (`moss-image` = OpenMOSS-Team/MOSS-Image-SFT,
`moss-image-base`) or a repo id. Requests with `images` or on
/v1/images/edits get a 400. Request handling lives in `_mflux_image_app.py`.
"""
from __future__ import annotations

import argparse

from _mflux_image_app import FamilySpec, main


def _add_args(parser: argparse.ArgumentParser) -> None:
    # Default None = MOSSImage.DEFAULT_BAKE_LORA (False in mflux 0.24).
    parser.add_argument("--bake-lora", action=argparse.BooleanOptionalAction, default=None,
                        help="Fuse LoRA weights into the base weights at load time")


def _init_kwargs(args: argparse.Namespace) -> dict:
    return {} if args.bake_lora is None else {"bake_lora": args.bake_lora}


SPEC = FamilySpec(
    label="moss-image",
    description="mflux MOSS-Image generation server (text-to-image only)",
    model_class="mflux.models.moss_image.variants.txt2img.moss_image:MOSSImage",
    supports_edit=False,
    extra_fields=frozenset({"uncond_skip_layers", "step_cache_ratio"}),
    add_args=_add_args,
    init_kwargs=_init_kwargs,
)

if __name__ == "__main__":
    main(SPEC)
