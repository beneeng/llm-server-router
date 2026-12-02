"""Krea 2 image server (mflux `Krea2`): text-to-image and in-context edits.

An edit needs an edit toggle (Identity/General Edit LoRA, see `_mflux_krea2_edit.py`);
there is no img2img. `--model` is an mflux alias (`krea-2` = krea/Krea-2-Turbo,
`krea-2-raw`) or a repo id. Both Krea repos are gated on Hugging Face. Request
handling and the SSE format live in `_mflux_image_app.py`.
"""
from __future__ import annotations

from _mflux_image_app import FamilySpec, main
from _mflux_krea2_edit import MAX_REFERENCES
from _mflux_sliders import KREA2

SPEC = FamilySpec(
    label="krea2",
    description="mflux Krea 2 image generation server",
    model_class="_mflux_krea2_model:Krea2Unified",
    supports_edit=True,
    in_context_edit=True,
    max_reference_images=MAX_REFERENCES,
    extra_fields=frozenset({"scheduler", "pid_decode", "pid_degrade_sigma"}),
    slider_family=KREA2,
)

if __name__ == "__main__":
    main(SPEC)
