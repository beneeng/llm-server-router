"""Qwen-Image 2.1 server (mflux `QwenImage21`): text-to-image and img2img edits.

`--model` is an mflux alias (`qwen-image-2.1`, `qwen-image-2.1-turbo`) or a
repo id. mflux validates steps/guidance/scheduler per variant
(`Qwen21TurboScheduler.check_generate`); its ValueError becomes a 400, as does
passing `step_cache_ratio` and its deprecated alias `teacache_ratio` with
different values. Request handling lives in `_mflux_image_app.py`.
"""
from __future__ import annotations

import argparse

from _mflux_image_app import FamilySpec, main


def _add_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--small-text-encoder", action="store_true",
                        help="Use the smaller text encoder (less memory)")


def _init_kwargs(args: argparse.Namespace) -> dict:
    return {"small_text_encoder": True} if args.small_text_encoder else {}


SPEC = FamilySpec(
    label="qwen-image-21",
    description="mflux Qwen-Image 2.1 generation and editing server",
    model_class="mflux.models.qwen21.variants.txt2img.qwen_image_21:QwenImage21",
    supports_edit=True,
    extra_fields=frozenset({"scheduler", "step_cache_ratio", "teacache_ratio"}),
    add_args=_add_args,
    init_kwargs=_init_kwargs,
)

if __name__ == "__main__":
    main(SPEC)
