"""In-context editing for Krea 2 (Identity Edit / General Edit LoRAs).

Port of the two ComfyUI nodes in lbouaraba/comfyui-krea2edit (v2.0.0), which the
krea2_identity_edit_v2 / krea2_general_edit_v2 LoRAs were trained with. The
LoRA weights alone do nothing useful; the model also needs

1. the source image as clean in-context tokens: `[text | source | target]`, the
   source at RoPE frame 1, the target at frame 0, h/w aligned (or shifted
   beside the canvas), only the target tokens read out, and `ref_boost` as an
   additive attention bias `log(boost)` from target rows to source columns.
   With two references it is `[text | ref1 | ref2 | target]` at frames 1 and 2;
   `ref_boost` belongs to the last, `ref_boost_a` to the first;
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
from typing import Any, Sequence

import numpy as np

REF_POSITIONS = ("aligned", "beside")
FIT_MODES = ("fit", "crop")

# With several references the sequence is `[text | ref1 .. refN | target]`, reference i at RoPE
# frame i+1. `ref_boost` applies to the last reference and `ref_boost_a` to all earlier ones
# (comfyui-krea2edit: "scene first, subject second"). At most this many are supported.
MAX_REFERENCES = 2

# Qwen3-VL's own preprocessing (preprocessor_config.json of the Qwen3-VL repos); the Krea
# repo ships none.
_PATCH, _TEMPORAL_PATCH, _MERGE = 16, 2, 2

# A source plus a target sequence doubles the tokens; the author recommends 2 MP or less.
MAX_PIXELS = 2_100_000

_TEMPLATE_HEAD = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, "
    "texture, quantity, text, spatial relationships of the objects and background:"
    "<|im_end|>\n<|im_start|>user\n"
)
_TEMPLATE_TAIL = "{}<|im_end|>\n<|im_start|>assistant\n"
_IMAGE_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"

# The template for one reference image.
TEMPLATE = _TEMPLATE_HEAD + _IMAGE_BLOCK + _TEMPLATE_TAIL


def template(image_count: int) -> str:
    """Grounding template with one vision block per reference image, in reference order."""
    if image_count < 1:
        raise ValueError("the grounding template needs at least one image")
    return _TEMPLATE_HEAD + _IMAGE_BLOCK * image_count + _TEMPLATE_TAIL


def expand_image_pads(text: str, counts: Sequence[int]) -> str:
    """Grow the i-th `<|image_pad|>` placeholder to counts[i] pads (the image's token count)."""
    parts = text.split("<|image_pad|>")
    if len(parts) != len(counts) + 1:
        raise ValueError(f"{len(parts) - 1} image placeholders for {len(counts)} images")
    return parts[0] + "".join("<|image_pad|>" * n + rest for n, rest in zip(counts, parts[1:]))


@dataclass(frozen=True)
class EditParams:
    ref_boost: float = 1.0
    grounding_px: int = 768
    ref_position: str = "aligned"
    # Boost of every reference but the last (1.0 = none) and its placement; only matter with 2+ references.
    ref_boost_a: float = 1.0
    ref_position_a: str = "aligned"
    fit_mode: str = "fit"
    # NAG, a negative prompt without CFG (see _mflux_krea2_nag.py): `nag_phi` is its scale and switches it on
    # (None = off), `nag_tau` the norm limit, `nag_alpha` the blend with the plain attention.
    nag_phi: float | None = None
    nag_tau: float = 2.5
    nag_alpha: float = 0.25

    def __post_init__(self):
        for name in ("ref_boost", "ref_boost_a"):
            value = getattr(self, name)
            if not (value > 0 and math.isfinite(value)):
                raise ValueError(f"{name} must be a positive number")
        if self.grounding_px < 0:
            raise ValueError("grounding_px must not be negative")
        for name in ("ref_position", "ref_position_a"):
            if getattr(self, name) not in REF_POSITIONS:
                raise ValueError(f"{name} must be one of {', '.join(REF_POSITIONS)}")
        if self.fit_mode not in FIT_MODES:
            raise ValueError(f"fit_mode must be one of {', '.join(FIT_MODES)}")
        if self.nag_phi is not None and not (self.nag_phi > 0 and math.isfinite(self.nag_phi)):
            raise ValueError("nag_phi must be a positive number")
        if not (self.nag_tau > 0 and math.isfinite(self.nag_tau)):
            raise ValueError("nag_tau must be a positive number")
        if not 0 <= self.nag_alpha <= 1:
            raise ValueError("nag_alpha must be between 0 and 1")

    @property
    def nag(self) -> bool:
        return self.nag_phi is not None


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


def parse_ref_crops(value, count: int) -> list[tuple[float, float, float, float] | None]:
    """One crop box per reference from the request's `ref_crop`.

    A box is `[left, top, right, bottom]` as fractions of the image (0..1, left < right, top < bottom).
    `ref_crop` is one box (with one image) or a list with one box or null per image.
    """
    def box(v, where):
        if v is None:
            return None
        if (not isinstance(v, (list, tuple)) or len(v) != 4
                or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v)):
            raise ValueError(f"{where} must be [left, top, right, bottom] as numbers")
        l, t, r, b = (float(x) for x in v)
        if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
            raise ValueError(f"{where} needs 0 <= left < right <= 1 and 0 <= top < bottom <= 1")
        return l, t, r, b

    if value is None:
        return [None] * count
    if isinstance(value, (list, tuple)) and value and all(not isinstance(x, (list, tuple, type(None))) for x in value):
        value = [value]  # a single flat box
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise ValueError(f"ref_crop needs one box (or null) per reference image ({count})")
    return [box(v, f"ref_crop[{i}]") for i, v in enumerate(value)]


def crop_pixels(box: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    """A fractional crop box as pixel box (left, top, right, bottom), at least 1 px wide and high."""
    l, t, r, b = box
    left, top = min(round(l * width), width - 1), min(round(t * height), height - 1)
    return left, top, max(round(r * width), left + 1), max(round(b * height), top + 1)


def center_crop_box(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[int, int, int, int]:
    """Crop box (left, top, right, bottom) with the target's aspect ratio, centered (the node's `crop` fit)."""
    scale = max(dst_w / src_w, dst_h / src_h)
    cw, ch = min(src_w, round(dst_w / scale)), min(src_h, round(dst_h / scale))
    left, top = (src_w - cw) // 2, (src_h - ch) // 2
    return left, top, left + cw, top + ch


_FIT_CROP_TOLERANCE = 0.08


def fit_geometry(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[tuple[int, int, int, int], tuple[int, int]]:
    """The node's `fit`: ((left, top, right, bottom) crop box, (width, height) to resize it to).

    An image within 8% of the target's aspect fills the target grid exactly (minimal centre crop).
    A genuinely different aspect ratio is scaled to fit inside the target, keeps its ratio and lands
    on the 16 px token grid (crop-to-grid, no squash); the model sees it centred, see `RefGrid`.
    """
    scale = min(dst_h / src_h, dst_w / src_w)
    if src_h * scale >= dst_h * (1 - _FIT_CROP_TOLERANCE) and src_w * scale >= dst_w * (1 - _FIT_CROP_TOLERANCE):
        return center_crop_box(src_w, src_h, dst_w, dst_h), (dst_w, dst_h)
    new_h = min(max(16, int(src_h * scale) // 16 * 16), max(16, dst_h // 16 * 16))
    new_w = min(max(16, int(src_w * scale) // 16 * 16), max(16, dst_w // 16 * 16))
    crop_h = min(src_h, max(1, round(new_h / scale)))
    crop_w = min(src_w, max(1, round(new_w / scale)))
    left, top = (src_w - crop_w) // 2, (src_h - crop_h) // 2
    return (left, top, left + crop_w, top + crop_h), (new_w, new_h)


@dataclass(frozen=True)
class RefGrid:
    """Token grid of one reference (h x w tokens) and its offset on the target's grid (0 when it fills it)."""
    h: int
    w: int
    off_h: float = 0.0
    off_w: float = 0.0


def ref_grid(width: int, height: int, target_w: int, target_h: int) -> RefGrid:
    """Grid and centring offset of a reference encoded at width x height on a target_w x target_h canvas."""
    h, w = height // 16, width // 16
    return RefGrid(h, w, max(0.0, (target_h // 16 - h) / 2), max(0.0, (target_w // 16 - w) / 2))


def grounding_size(width: int, height: int, grounding_px: int) -> tuple[int, int]:
    """Size the vision encoder sees: longest side capped at grounding_px (0 = native)."""
    if grounding_px and max(width, height) > grounding_px:
        s = grounding_px / max(width, height)
        return max(1, round(width * s)), max(1, round(height * s))
    return width, height


# ── positions and attention bias ─────────────────────────────────────────────

def image_ids(frame: float, h: int, w: int, *, shift_w: float = 0.0, off_h: float = 0.0) -> np.ndarray:
    """(h*w, 3) RoPE ids (frame, row, column) of one token grid."""
    ids = np.zeros((h, w, 3), dtype=np.float32)
    ids[..., 0] = frame
    ids[..., 1] = (np.arange(h, dtype=np.float32) + off_h)[:, None]
    ids[..., 2] = np.arange(w, dtype=np.float32)[None, :] + shift_w
    return ids.reshape(h * w, 3)


def source_ids(h: int, w: int, ref_position: str) -> np.ndarray:
    """Ids of the source tokens (frame 1). `beside` puts them right of the target canvas (w columns)."""
    return reference_ids([RefGrid(h, w)], w, [ref_position])[0]


def reference_ids(refs: Sequence[RefGrid], canvas_w: int, positions: Sequence[str]) -> list[np.ndarray]:
    """Ids of every reference: frame i+1, rows/columns at the grid's offset.

    `aligned` keeps the offset (token (r, c) sits on target token (r + off_h, c + off_w)). `beside`
    moves the reference's columns to the right of the canvas, and of the references before it, which
    drops the horizontal offset; the vertical layout stays.
    """
    out, x0 = [], float(canvas_w)
    for i, (ref, position) in enumerate(zip(refs, positions)):
        if position not in REF_POSITIONS:
            raise ValueError(f"unknown ref_position {position!r}")
        ids = image_ids(i + 1, ref.h, ref.w, off_h=ref.off_h)
        ids[:, 2] += ref.off_w
        if position == "beside":
            ids[:, 2] = ids[:, 2] - ids[:, 2].min() + x0
            x0 = float(ids[:, 2].max()) + 1.0
        out.append(ids)
    return out


def sequence_ids(txt_len: int, h: int, w: int, ref_position: str, *, refs: Sequence[RefGrid] | None = None,
                 ref_position_a: str = "aligned") -> np.ndarray:
    """Ids of `[text | ref1 .. refN | target]` for an h x w token canvas: text at the origin, target at frame 0.

    Without `refs` there is one reference that fills the canvas. `ref_position` places the last
    reference, `ref_position_a` the earlier ones.
    """
    refs = list(refs) if refs is not None else [RefGrid(h, w)]
    positions = [ref_position_a] * (len(refs) - 1) + [ref_position]
    text = np.zeros((txt_len, 3), dtype=np.float32)
    return np.concatenate([text, *reference_ids(refs, w, positions), image_ids(0, h, w)], axis=0)


def target_bias_rows(bias: np.ndarray | None, txt_len: int, src_len: int | Sequence[int]) -> np.ndarray | None:
    """The target rows of an attention bias (the rows NAG's negative side needs), or None."""
    if bias is None:
        return None
    start = txt_len + (src_len if isinstance(src_len, int) else sum(src_len))
    return bias[:, :, start:, :]


def attention_bias(txt_len: int, src_len: int | Sequence[int], tgt_len: int, ref_boost: float,
                   ref_boost_a: float = 1.0) -> np.ndarray | None:
    """Additive logit bias (1, 1, L, L): target rows -> reference columns get log(boost). None when all are 1.

    `src_len` is the token count of each reference (an int for one). The last reference gets
    `ref_boost`, every earlier one `ref_boost_a`.
    """
    lens = [src_len] if isinstance(src_len, int) else list(src_len)
    boosts = [ref_boost_a] * (len(lens) - 1) + [ref_boost]
    if all(b == 1.0 for b in boosts):
        return None
    total = txt_len + sum(lens) + tgt_len
    rows = txt_len + sum(lens)
    bias = np.zeros((1, 1, total, total), dtype=np.float32)
    start = txt_len
    for length, boost in zip(lens, boosts):
        if boost != 1.0:
            bias[:, :, rows:, start:start + length] = math.log(max(boost, 1e-4))
        start += length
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
        """(1, seq, 12 * 2560) conditioning for the transformer, the image's tokens included.

        `image` is one PIL image or a list of them; the list order is the reference order.
        """
        import mlx.core as mx
        from mflux.models.common_models.qwen3_vl.qwen3_vl_multimodal import Qwen3VLMultimodal
        from mflux.models.krea2.model.krea2_text_encoder.text_encoder import KREA2_TAP_LAYERS, Krea2TextEncoder
        from PIL import Image

        self._load()
        te, visual = self._te, self._visual
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        prepared = []
        for img in images:
            img = img.convert("RGB")
            gw, gh = grounding_size(img.width, img.height, grounding_px)
            if (gw, gh) != img.size:
                img = img.resize((gw, gh), Image.BOX)  # area averaging, as the node's "area" resize
            prepared.append(img)

        inputs = self._processor(images=prepared, return_tensors="np")
        grid = inputs["image_grid_thw"]
        text = expand_image_pads(template(len(prepared)), [int(row.prod()) // _MERGE**2 for row in grid]).format(prompt)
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
