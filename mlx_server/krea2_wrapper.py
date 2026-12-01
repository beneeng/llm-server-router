"""Krea 2 image server (mflux `Krea2`): text-to-image and img2img edits.

`--model` is an mflux alias (`krea-2` = krea/Krea-2-Turbo, `krea-2-raw`) or a
repo id. Both Krea repos are gated on Hugging Face. Request handling and the
SSE format live in `_mflux_image_app.py`.
"""
from __future__ import annotations

from _mflux_image_app import FamilySpec, main
from _mflux_sliders import KREA2

SPEC = FamilySpec(
    label="krea2",
    description="mflux Krea 2 image generation server",
    model_class="mflux.models.krea2.variants.txt2img.krea2:Krea2",
    supports_edit=True,
    extra_fields=frozenset({"scheduler", "pid_decode", "pid_degrade_sigma"}),
    slider_family=KREA2,
)

if __name__ == "__main__":
    main(SPEC)
