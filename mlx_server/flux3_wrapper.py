"""FLUX 3 Image Klein server (mflux): text-to-image and editing with 1-10 references.

`--model` is an mflux alias (`flux3-image-klein` = distilled, 16 steps;
`flux3-image-klein-base` = undistilled, 50 steps, takes guidance) or a repo id.
Both HF repos are gated. The checkpoint has no negative prompt and no
img2img strength. Request handling lives in `_mflux_image_app.py`, the model
class in `_mflux_flux3_model.py`.
"""
from __future__ import annotations

from _mflux_image_app import FamilySpec, main

SPEC = FamilySpec(
    label="flux3-klein",
    description="mflux FLUX 3 Image Klein generation and editing server",
    model_class="_mflux_flux3_model:Flux3KleinUnified",
    supports_edit=True,
    max_reference_images=10,
    supports_negative_prompt=False,
)

if __name__ == "__main__":
    main(SPEC)
