"""Slider and toggle LoRAs: adapters a request picks per call.

A slider's strength is chosen by the request (negative included); a toggle is
switched on or off by the request and has a fixed strength from the config. To
the bank a toggle is a slider at that strength.

Runs in the isolated `image` venv next to the wrappers. mlx and mflux are only
imported inside the functions that need them, so the request rules can be used
and tested without either.

The server's sliders and toggles arrive as one `--sliders <json>` list (built from
models.yaml), so a request can only name ids, never a file. A file is loaded on first use and its
layers are cached; they are put on the transformer only for the duration of a
generation that uses them. Without active sliders the model is untouched.

`SliderBank` uses private parts of mflux's LoRALoader: the public
`load_and_apply_lora` only warns about keys it cannot place, which would give a
slider that silently does less than its file says. tests/test_mflux_image_env.py
and tests/test_mflux_sliders_env.py check those parts after a pin bump.
"""
from __future__ import annotations

import argparse
import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Slider:
    id: str
    path: Path
    min: float = 0.0
    max: float = 0.0
    trigger: str | None = None
    # Set for a toggle: the fixed strength while it is on (min and max are then unused).
    scale: float | None = None
    # Toggles of one group that are on together run at `scale_shared`.
    group: str | None = None
    scale_shared: float | None = None
    # Set for an in-context edit LoRA (see _mflux_krea2_edit.py).
    ref_boost: float | None = None
    grounding_px: int | None = None

    @property
    def kind(self) -> str:
        return "slider" if self.scale is None else "toggle"

    @property
    def is_edit(self) -> bool:
        return self.ref_boost is not None


@dataclass(frozen=True)
class SliderFamily:
    mapping: str                              # mflux LoRA mapping, "module.path:ClassName"
    transformers: tuple[str, ...] = ("transformer",)   # model attributes a slider applies to
    json_captions: bool = False               # prompts may be JSON captions


KREA2 = SliderFamily("mflux.models.krea2.weights.krea2_lora_mapping:Krea2LoRAMapping")
FLUX2 = SliderFamily("mflux.models.flux2.weights.flux2_lora_mapping:Flux2LoRAMapping")
IDEOGRAM4 = SliderFamily(
    "mflux.models.ideogram4.weights.ideogram4_lora_mapping:Ideogram4LoRAMapping",
    # Both, as mflux does for a LoRA given at startup.
    transformers=("conditional_transformer", "unconditional_transformer"),
    json_captions=True,
)


class SliderRequestError(ValueError):
    """The request is wrong (HTTP 400)."""


class SliderLoadError(RuntimeError):
    """A configured slider file cannot be used (HTTP 500). Not a ValueError on purpose."""


@dataclass(frozen=True)
class EditSettings:
    ref_boost: float
    grounding_px: int


@dataclass(frozen=True)
class Selection:
    active: tuple[tuple[Slider, float], ...]  # non-zero sliders and toggles that are on, in configuration order
    prompt: str                               # with the triggers of the active ones
    edit: EditSettings | None = None          # set when an edit toggle is on (the larger value of each field)


def load_sliders(text: str) -> dict[str, Slider]:
    """Parse the `--sliders` JSON and check the files, before any model is loaded."""
    result = {}
    for spec in json.loads(text):
        if "scale" in spec:
            edit = spec.get("edit")
            slider = Slider(spec["id"], Path(spec["path"]), trigger=spec.get("trigger"), scale=spec["scale"],
                            group=spec.get("group"), scale_shared=spec.get("scale_shared"),
                            ref_boost=edit["ref_boost"] if edit else None,
                            grounding_px=edit["grounding_px"] if edit else None)
        else:
            slider = Slider(spec["id"], Path(spec["path"]), spec["min"], spec["max"], spec.get("trigger"))
        if not slider.path.is_file():
            raise SliderLoadError(f"{slider.kind} {slider.id!r}: file not found: {slider.path}")
        result[slider.id] = slider
    return result


def add_sliders_argument(parser: argparse.ArgumentParser) -> None:
    def parse(text: str) -> dict[str, Slider]:
        try:
            return load_sliders(text)
        except SliderLoadError as e:
            raise argparse.ArgumentTypeError(str(e)) from e

    parser.add_argument("--sliders", type=parse, default=None,
                        help="JSON list of slider and toggle LoRAs selectable per request (from models.yaml)")


def prepare(raw: Any, prompt: str, sliders: dict[str, Slider] | None,
            family: SliderFamily | None, *, toggles: Any = None) -> Selection:
    """Validate a request's `sliders` and `toggles` values and add the triggers to its prompt.

    `sliders` is the model's registry of both kinds, sliders first.
    """
    fields = (("sliders", "slider", raw, "numbers"), ("toggles", "toggle", toggles, "true or false"))
    for field, kind, value, what in fields:
        if value is not None and not isinstance(value, dict):
            raise SliderRequestError(f"{field} must be an object mapping {kind} ids to {what}")
    if not raw and not toggles:
        return Selection((), prompt)

    registry = sliders or {}
    ids = {kind: [i for i, s in registry.items() if s.kind == kind] for _, kind, _, _ in fields}
    for field, kind, value, _ in fields:
        if not value:
            continue
        if family is None or not ids[kind]:
            raise SliderRequestError(f"this model has no {field}")
        unknown = sorted(set(value) - set(ids[kind]))
        if unknown:
            other = "toggle" if kind == "slider" else "slider"
            hints = [f"{u!r} is a {other}, use {other}s" for u in unknown if u in ids[other]]
            raise SliderRequestError(
                f"unknown {field}: {', '.join(unknown)}. Available: {', '.join(ids[kind])}"
                + (f" ({'; '.join(hints)})" if hints else ""))

    active = []
    for item in registry.values():
        if item.kind == "slider":
            if item.id not in (raw or {}):
                continue
            value = raw[item.id]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise SliderRequestError(f"slider {item.id!r} must be a number")
            if not item.min <= value <= item.max:  # also false for NaN
                raise SliderRequestError(f"slider {item.id!r} must be between {item.min} and {item.max}")
            if value != 0:
                active.append((item, float(value)))
        else:
            if item.id not in (toggles or {}):
                continue
            value = toggles[item.id]
            if not isinstance(value, bool):
                raise SliderRequestError(f"toggle {item.id!r} must be true or false")
            if value:
                active.append((item, float(item.scale)))
    active = _share_strength(active)
    edits = [s for s, _ in active if s.is_edit]
    edit = EditSettings(max(s.ref_boost for s in edits), max(s.grounding_px for s in edits)) if edits else None
    return Selection(tuple(active), _with_triggers(prompt, [s for s, _ in active], family), edit)


def _share_strength(active: list[tuple[Slider, float]]) -> list[tuple[Slider, float]]:
    """Toggles of one group that are on together run at their shared strength."""
    counts: dict[str, int] = {}
    for item, _ in active:
        if item.scale is not None and item.group:
            counts[item.group] = counts.get(item.group, 0) + 1
    return [(item, item.scale_shared if item.scale_shared is not None and counts.get(item.group, 0) > 1 else value)
            for item, value in active]


def _with_triggers(prompt: str, active: list[Slider], family: SliderFamily) -> str:
    missing: dict[str, Slider] = {}  # trigger -> first slider or toggle that needs it
    for slider in active:
        trigger = slider.trigger
        if trigger and not re.search(rf"(?<!\w){re.escape(trigger)}(?!\w)", prompt):
            missing.setdefault(trigger, slider)
    if not missing:
        return prompt
    if family.json_captions and _is_json_object(prompt):
        needed = ", ".join(f"{t!r} ({s.kind} {s.id!r})" for t, s in missing.items())
        raise SliderRequestError(
            f"include the trigger {needed} in the JSON caption; appending it would break the JSON")
    return " ".join([prompt.rstrip(), *missing])


def _is_json_object(text: str) -> bool:
    try:
        return isinstance(json.loads(text.strip()), dict)
    except ValueError:
        return False


# ── adapters ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class _Adapter:
    transformer: str       # model attribute
    path: str              # module path inside that transformer
    layer: Any             # mflux LoRALinear or LoKrLinear
    base_scale: float      # layer.scale at strength 1 (a LoKr keeps its alpha there)


class SliderBank:
    """The sliders of one loaded model. Use only on the thread that owns the model.

    Cached layers point at the model's own linear layers, so a bank must be
    dropped together with its model.
    """

    def __init__(self, model: Any, sliders: dict[str, Slider], family: SliderFamily):
        self._model = model
        self._sliders = sliders
        self._family = family
        self._cache: dict[str, list[_Adapter]] = {}

    @contextmanager
    def apply(self, active: tuple[tuple[Slider, float], ...]) -> Iterator[None]:
        """Run the block with these sliders on the model, then restore it exactly."""
        if not active:
            yield
            return
        from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader

        # Everything is loaded before the first layer is swapped.
        loaded = [(self._load(slider), value) for slider, value in active]
        stacks: dict[tuple[str, str], list[Any]] = {}
        for adapters, value in loaded:
            for adapter in adapters:
                adapter.layer.scale = adapter.base_scale * value
                stacks.setdefault((adapter.transformer, adapter.path), []).append(adapter.layer)

        originals: list[tuple[Any, str, Any]] = []
        try:
            for (name, path), layers in stacks.items():
                transformer = getattr(self._model, name)
                current = LoRALoader._get_target_module(transformer, path)
                base, static = _split(current)
                originals.append((transformer, path, current))
                LoRALoader._replace_target_module(
                    transformer, path, FusedLoRALinear(base_linear=base, loras=[*static, *layers]))
            yield
        finally:
            for transformer, path, module in reversed(originals):
                LoRALoader._replace_target_module(transformer, path, module)

    def _load(self, slider: Slider) -> list[_Adapter]:
        if slider.id not in self._cache:
            try:
                adapters = self._read(slider)
            except Exception as e:
                # mflux's messages name the file, not its directory; keep paths out of responses.
                reason = str(e).replace(str(slider.path), slider.path.name)
                raise SliderLoadError(f"slider {slider.id!r} cannot be loaded: {reason}") from e
            self._cache[slider.id] = adapters
            print(f"[sliders] loaded {slider.id!r}: {len(adapters)} layers", flush=True)
        return self._cache[slider.id]

    def _read(self, slider: Slider) -> list[_Adapter]:
        """Let mflux build the layers of one file, take them off the model again."""
        import importlib

        import mlx.core as mx
        from mflux.models.common.lora.mapping.lora_loader import LoRALoader
        from mflux.models.common.lora.mapping.peft_lora_metadata import PeftLoRAMetadata

        module_name, class_name = self._family.mapping.split(":")
        mapping = getattr(importlib.import_module(module_name), class_name).get_mapping()
        patterns = LoRALoader._build_pattern_mappings(mapping)
        weights, metadata = mx.load(str(slider.path), return_metadata=True)
        dora = [k for k in weights if "dora_scale" in k or "lora_magnitude_vector" in k]
        if dora:
            raise ValueError(f"DoRA adapters are not supported as sliders ({dora[0]})")

        role = f"slider:{slider.id}"
        adapters: list[_Adapter] = []
        for name in self._family.transformers:
            transformer = getattr(self._model, name)
            before = {path: module for path, module in transformer.named_modules() if path}
            harvested: list[_Adapter] = []
            try:
                # A role plus bake_lora=False also makes mflux refuse files that would
                # change base weights in place (.diff patches).
                applied, matched, failed = LoRALoader._apply_lora_with_mapping(
                    transformer, dict(weights), 1.0, patterns, role=role, bake_lora=False,
                    adapter_configs=PeftLoRAMetadata.configs(metadata))
            finally:
                for path, original, current in _replaced(transformer, before):
                    layer = current.loras[-1] if hasattr(current, "loras") else current
                    if getattr(layer, "_mflux_lora_role", None) == role:
                        harvested.append(_Adapter(name, path, layer, layer.scale))
                    LoRALoader._replace_target_module(transformer, path, original)
            if failed:
                raise ValueError(f"{len(failed)} layers do not fit this model, e.g. {failed[0]}")
            unmatched = sorted(set(weights) - matched)
            if unmatched:
                raise ValueError(
                    f"{len(unmatched)} keys do not match this model, e.g. {', '.join(unmatched[:3])}")
            if not applied or len(harvested) != applied:
                raise ValueError(f"applied {applied} layers but collected {len(harvested)}")
            for adapter in harvested:
                _check_shapes(adapter, _split(before[adapter.path])[0])
            adapters.extend(harvested)

        # The factors only: evaluating whole layers would also pull in lazy base weights.
        mx.eval([array for a in adapters for array in _factors(a.layer)])
        return adapters


def _replaced(transformer: Any, before: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """(path, original, current) of the outermost modules that were swapped out."""
    after = dict(transformer.named_modules())
    result: list[tuple[str, Any, Any]] = []
    for path in sorted(before, key=lambda p: p.count(".")):
        if any(path.startswith(f"{parent}.") for parent, _, _ in result):
            continue
        current = after.get(path)
        if current is not before[path]:
            result.append((path, before[path], current))
    return result


def _split(module: Any) -> tuple[Any, list[Any]]:
    """(base linear, adapters already on it) of a layer, e.g. from a startup LoRA."""
    from mflux.models.common.lora.layer.fused_linear_lora_layer import FusedLoRALinear
    from mflux.models.common.lora.layer.linear_lokr_layer import LoKrLinear
    from mflux.models.common.lora.layer.linear_lora_layer import LoRALinear

    if isinstance(module, FusedLoRALinear):
        return module.base_linear, list(module.loras)
    if isinstance(module, (LoRALinear, LoKrLinear)):
        return module.linear, [module]
    return module, []


def _factors(layer: Any) -> list[Any]:
    names = ("lora_A", "lora_B", "lokr_w1", "lokr_w2")
    return [array for n in names if (array := getattr(layer, n, None)) is not None]


def _check_shapes(adapter: _Adapter, base: Any) -> None:
    """mflux does not check shapes unless it bakes; a misfit would fail mid-generation."""
    import mlx.nn as nn
    from mflux.models.common.lora.layer.dense_weight import is_fp8_linear

    where = f"{adapter.transformer}.{adapter.path}"
    if not (isinstance(base, (nn.Linear, nn.QuantizedLinear)) or is_fp8_linear(base)) or base.weight.ndim != 2:
        raise ValueError(f"{where} is not a linear layer")
    out_dims = base.weight.shape[0]
    # A quantized weight packs `bits` per value into uint32 words; the scales give the real width
    # (exact for every bit size, unlike 32 // bits).
    in_dims = (base.scales.shape[-1] * base.group_size if isinstance(base, nn.QuantizedLinear)
               else base.weight.shape[1])

    layer = adapter.layer
    if hasattr(layer, "lora_A"):
        a, b = layer.lora_A.shape, layer.lora_B.shape
        fits = len(a) == len(b) == 2 and a[0] == in_dims and b[1] == out_dims and a[1] == b[0]
        got = f"A {a}, B {b}"
    else:
        w1, w2 = layer.lokr_w1.shape, layer.lokr_w2.shape
        fits = len(w1) == len(w2) == 2 and w1[0] * w2[0] == out_dims
        # A quantized width is only known up to the group size.
        width = w1[1] * w2[1] if fits else 0
        if isinstance(base, nn.QuantizedLinear):
            fits = fits and 0 <= in_dims - width < base.group_size
        else:
            fits = fits and width == in_dims
        got = f"w1 {w1}, w2 {w2}"
    if not fits:
        raise ValueError(f"{where}: adapter shapes ({got}) do not fit a {in_dims} -> {out_dims} layer")
