"""In-context editing for Krea 2 (Identity Edit / General Edit LoRAs).

Port of the two ComfyUI nodes in lbouaraba/comfyui-krea2edit (v2.0.0), which the
krea2_identity_edit_v2 / krea2_general_edit_v2 LoRAs were trained with. The
LoRA weights alone do nothing useful; the model also needs

1. the source image as clean in-context tokens: `[text | source | target]`, the
   source at RoPE frame 1, the target at frame 0, h/w aligned (or shifted
   beside the canvas), only the target tokens read out, and `ref_boost` as an
   additive attention bias `log(boost)` from target rows to source columns;
2. the instruction encoded together with the source image by Qwen3-VL
   ("grounding"), tapped at the same 12 layers as the plain prompt.

This file holds the parts that need no mflux (shapes, positions, bias, geometry),
so they can be tested without it; mflux and the model are only imported inside the
functions that need them. The model class that uses it is in _mflux_krea2_model.py.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REF_POSITIONS = ("aligned", "beside")

# Qwen3-VL's own preprocessing (preprocessor_config.json of the Qwen3-VL repos); the Krea
# repo ships none.
_PATCH, _TEMPORAL_PATCH, _MERGE = 16, 2, 2

# A source plus a target sequence doubles the tokens; the author recommends 2 MP or less.
MAX_PIXELS = 2_100_000

TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
    "{}<|im_end|>\n<|im_start|>assistant\n"
)


@dataclass(frozen=True)
class EditParams:
    ref_boost: float = 1.0
    grounding_px: int = 768
    ref_position: str = "aligned"

    def __post_init__(self):
        if not (self.ref_boost > 0 and math.isfinite(self.ref_boost)):
            raise ValueError("ref_boost must be a positive number")
        if self.grounding_px < 0:
            raise ValueError("grounding_px must not be negative")
        if self.ref_position not in REF_POSITIONS:
            raise ValueError(f"ref_position must be one of {', '.join(REF_POSITIONS)}")


# ── geometry ─────────────────────────────────────────────────────────────────

def target_size(width: int, height: int) -> tuple[int, int]:
    """The render size for a source image: the largest multiple of 16 (VAE 8 x patch 2) inside it."""
    w, h = width // 16 * 16, height // 16 * 16
    if w < 16 or h < 16:
        raise ValueError(f"the reference image is too small ({width}x{height}), at least 16x16 is needed")
    if w * h > MAX_PIXELS:
        raise ValueError(f"the reference image is too large ({w}x{h}); edits take at most "
                         f"{MAX_PIXELS / 1e6:.1f} megapixels because the source doubles the sequence")
    return w, h


def center_crop_box(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[int, int, int, int]:
    """Crop box (left, top, right, bottom) with the target's aspect ratio, centered (the node's `crop` fit)."""
    scale = max(dst_w / src_w, dst_h / src_h)
    cw, ch = min(src_w, round(dst_w / scale)), min(src_h, round(dst_h / scale))
    left, top = (src_w - cw) // 2, (src_h - ch) // 2
    return left, top, left + cw, top + ch


def grounding_size(width: int, height: int, grounding_px: int) -> tuple[int, int]:
    """Size the vision encoder sees: longest side capped at grounding_px (0 = native)."""
    if grounding_px and max(width, height) > grounding_px:
        s = grounding_px / max(width, height)
        return max(1, round(width * s)), max(1, round(height * s))
    return width, height


# ── positions and attention bias ─────────────────────────────────────────────

def image_ids(frame: float, h: int, w: int, *, shift_w: float = 0.0) -> np.ndarray:
    """(h*w, 3) RoPE ids (frame, row, column) of one token grid."""
    ids = np.zeros((h, w, 3), dtype=np.float32)
    ids[..., 0] = frame
    ids[..., 1] = np.arange(h, dtype=np.float32)[:, None]
    ids[..., 2] = np.arange(w, dtype=np.float32)[None, :] + shift_w
    return ids.reshape(h * w, 3)


def source_ids(h: int, w: int, ref_position: str) -> np.ndarray:
    """Ids of the source tokens (frame 1). `beside` puts them right of the target canvas (w columns)."""
    if ref_position == "aligned":
        return image_ids(1, h, w)
    if ref_position == "beside":
        return image_ids(1, h, w, shift_w=float(w))
    raise ValueError(f"unknown ref_position {ref_position!r}")


def sequence_ids(txt_len: int, h: int, w: int, ref_position: str) -> np.ndarray:
    """(txt_len + 2*h*w, 3) ids of `[text | source | target]`: text at the origin, target at frame 0."""
    text = np.zeros((txt_len, 3), dtype=np.float32)
    return np.concatenate([text, source_ids(h, w, ref_position), image_ids(0, h, w)], axis=0)


def attention_bias(txt_len: int, src_len: int, tgt_len: int, ref_boost: float) -> np.ndarray | None:
    """Additive logit bias (1, 1, L, L): target rows -> source columns get log(ref_boost). None at boost 1."""
    if ref_boost == 1.0:
        return None
    total = txt_len + src_len + tgt_len
    bias = np.zeros((1, 1, total, total), dtype=np.float32)
    bias[:, :, txt_len + src_len:, txt_len:txt_len + src_len] = math.log(max(ref_boost, 1e-4))
    return bias


# ── Qwen3-VL grounding ───────────────────────────────────────────────────────

class Grounder:
    """Encodes `prompt + source image` through the Krea 2 text encoder's own Qwen3-VL.

    The language layers are the model's `text_encoder` (shared, so a quantized one stays
    quantized); only the vision tower (`visual.*` of the same checkpoint) is loaded here, on
    first use.
    """

    def __init__(self, text_encoder: Any, text_encoder_dir: Path, tokenizer_dir: Path):
        self._te = text_encoder
        self._dir = Path(text_encoder_dir)
        self._tokenizer_dir = Path(tokenizer_dir)
        self._visual = None
        self._rotary = None
        self._tokenizer = None
        self._processor = None
        self._cfg: dict = json.loads((self._dir / "config.json").read_text())

    def _load(self) -> None:
        if self._visual is not None:
            return
        import inspect

        import mlx.core as mx
        from mflux.models.common_models.qwen3_vl.qwen3_vl_multimodal import Qwen3VLMultimodal
        from mflux.models.common_models.qwen3_vl.qwen3_vl_rope import Qwen3VLRotaryEmbedding
        from mflux.models.common_models.qwen3_vl.qwen3_vl_vision_model import Qwen3VLVisionModel
        from transformers import AutoTokenizer
        from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

        vision = {k: v for k, v in self._cfg["vision_config"].items()
                  if k in inspect.signature(Qwen3VLVisionModel).parameters}
        visual = Qwen3VLVisionModel(**vision, preserve_input_dtype=True)
        Qwen3VLMultimodal.use_reference_activations(visual)
        raw = mx.load(str(self._dir / "model.safetensors"))
        weights = [(k[len("visual."):], Qwen3VLMultimodal.vision_weight(k, v))
                   for k, v in raw.items() if k.startswith("visual.")]
        # `inv_freq` is a computed buffer, not a checkpoint tensor; anything else missing is an error.
        from mlx.utils import tree_flatten
        expected = {k for k, _ in tree_flatten(visual.parameters())}
        missing = sorted(k for k in expected - {k for k, _ in weights} if not k.endswith("inv_freq"))
        if missing:
            raise ValueError(f"{len(missing)} vision weights missing from the checkpoint, e.g. {missing[0]}")
        visual.load_weights(weights, strict=False)
        mx.eval(visual.parameters())
        text = self._cfg["text_config"]
        rope = text["rope_parameters"]
        if not rope.get("mrope_interleaved") or rope.get("rope_type") != "default":
            raise ValueError(f"unexpected text encoder rope parameters: {rope}")
        self._rotary = Qwen3VLRotaryEmbedding(
            dim=text["head_dim"], base=rope["rope_theta"], mrope_section=rope["mrope_section"])
        self._tokenizer = AutoTokenizer.from_pretrained(str(self._tokenizer_dir), local_files_only=True)
        self._processor = Qwen2VLImageProcessorPil(
            patch_size=_PATCH, temporal_patch_size=_TEMPORAL_PATCH, merge_size=_MERGE,
            image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
            size={"shortest_edge": 65536, "longest_edge": 16777216})
        self._visual = visual

    def encode(self, prompt: str, image: Any, grounding_px: int) -> Any:
        """(1, seq, 12 * 2560) conditioning for the transformer, the image's tokens included."""
        import mlx.core as mx
        from mflux.models.common_models.qwen3_vl.qwen3_vl_multimodal import Qwen3VLMultimodal
        from mflux.models.krea2.model.krea2_text_encoder.text_encoder import KREA2_TAP_LAYERS, Krea2TextEncoder
        from PIL import Image

        self._load()
        te, visual = self._te, self._visual
        image = image.convert("RGB")
        gw, gh = grounding_size(image.width, image.height, grounding_px)
        if (gw, gh) != image.size:
            image = image.resize((gw, gh), Image.BOX)  # area averaging, as the node's "area" resize

        inputs = self._processor(images=[image], return_tensors="np")
        grid = inputs["image_grid_thw"]
        count = int(grid[0].prod()) // _MERGE**2
        text = TEMPLATE.format(prompt).replace("<|image_pad|>", "<|image_pad|>" * count, 1)
        ids = mx.array(self._tokenizer(text, return_tensors="np")["input_ids"])
        image_token_id = self._cfg["image_token_id"]

        hidden = te.embed_tokens(ids)
        indices = mx.array(np.flatnonzero(np.asarray(ids[0]) == image_token_id), dtype=mx.int32)
        features, deepstack = visual(mx.array(inputs["pixel_values"]).astype(hidden.dtype),
                                     mx.array(grid), return_deepstack=True)
        if features.shape[0] != indices.size:
            raise ValueError("vision feature count does not match the image placeholders")
        hidden[:, indices] = features.astype(hidden.dtype)[None]

        positions = Qwen3VLMultimodal.mrope_positions(ids, mx.array(grid), image_token_id, _MERGE)
        rope = self._rotary(hidden, positions)
        seq = hidden.shape[1]
        idx = mx.arange(seq)
        mask = (idx[:, None] >= idx[None, :])[None, None]
        taps = set(KREA2_TAP_LAYERS)
        states = {0: hidden} if 0 in taps else {}
        for i, layer in enumerate(te.layers):
            hidden, _ = layer(hidden, attention_mask=mask, position_embeddings=rope)
            if i < len(deepstack):
                hidden[:, indices] += deepstack[i].astype(hidden.dtype)[None]
            if i + 1 in taps:
                states[i + 1] = hidden
            if i + 1 >= max(taps):
                break
        stacked = mx.stack([states[k] for k in KREA2_TAP_LAYERS], axis=2)
        b, s, n, h = stacked.shape
        end = Krea2TextEncoder._template_end(ids)
        embeds = stacked.reshape(b, s, n * h)[:, end:, :]
        mx.eval(embeds)
        return embeds
