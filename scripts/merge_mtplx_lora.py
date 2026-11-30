#!/usr/bin/env python3
"""Merge a PEFT LoRA adapter into specific BF16 tensors of a local MTPLX pack.

Produces a new pack directory: an APFS clone of the source pack (cheap, only
touched blocks cost real disk) with the targeted tensors patched in place.
Every other file is untouched. This only ever edits the clone, never the
source pack.

    scripts/merge_mtplx_lora.py \\
        --pack ~/.cache/huggingface/hub/models--Youssofal--Inkling-2-Mini-MTPLX-Optimized-Quality/snapshots/<rev> \\
        --adapter ~/workspace/downloads/inkling-cyber-lora \\
        --weights-file model-00001-of-00001.safetensors \\
        --tensor-template model.llm.layers.{layer}.attn.wo_ud.weight \\
        --scale 1.55 \\
        --out ~/.local/share/mlx/mtplx-packs/inkling-2-mini-cyber

Only BF16 tensors of unchanged shape can be patched: the clone keeps the
file's exact byte layout, so patched tensors must have the same dtype and
shape as the base.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np


def read_safetensors_header(path: Path) -> tuple[dict, int]:
    """Return (header dict without __metadata__, byte offset where tensor data starts)."""
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def bf16_bytes_to_f32(raw: bytes) -> np.ndarray:
    """Exact: BF16 is the top 16 bits of an FP32, zero-extend and reinterpret."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << 16
    return u32.view("<f4").copy()


def f32_to_bf16_bytes(values: np.ndarray) -> bytes:
    """Round-to-nearest-even truncation to BF16, as raw little-endian bytes."""
    u32 = values.astype("<f4").view("<u4")
    # round to nearest even: add half an LSB of the truncated mantissa, but not
    # for exact ties that are already even — the standard rounding-bias trick.
    rounding_bias = ((u32 >> 16) & 1) + 0x7FFF
    rounded = (u32.astype(np.uint64) + rounding_bias).astype(np.uint32)
    return (rounded >> 16).astype("<u2").tobytes()


def merge_scale(lora_alpha: float, r: int, scale: float) -> float:
    return scale * (lora_alpha / r)


def clone_pack(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; remove it first")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # -c: APFS copy-on-write clone (cheap, falls back to a plain copy off-APFS).
    # -L: dereference symlinks — the HF cache snapshot dir is all symlinks into
    # ~/.cache/huggingface/.../blobs/; cloning the links verbatim would point
    # the destination at a blobs/ directory that doesn't exist relative to it.
    subprocess.run(["cp", "-RcL", str(source), str(destination)], check=True)
    # HF cache blobs are read-only (mode 444); the clone inherits that, but we
    # are about to patch one file and write new ones (SHA256SUMS, provenance).
    for path in destination.rglob("*"):
        if path.is_file():
            path.chmod(0o644)


def layer_indices(adapter_header: dict, tensor_key_prefix: str) -> list[int]:
    pattern = re.compile(re.escape(tensor_key_prefix) + r"layers\.(\d+)\.")
    layers = sorted({int(m.group(1)) for k in adapter_header for m in [pattern.search(k)] if m})
    if not layers:
        raise ValueError(f"no layer indices found under prefix {tensor_key_prefix!r}")
    return layers


def patch_tensor(weights_path: Path, data_start: int, header_entry: dict,
                 base_f32: np.ndarray, lora_a: np.ndarray, lora_b: np.ndarray,
                 total_scale: float) -> dict:
    """Add total_scale * (B @ A) to one BF16 tensor, in place, and report the delta size."""
    delta = total_scale * (lora_b.astype(np.float64) @ lora_a.astype(np.float64))
    merged = base_f32.astype(np.float64) + delta
    shape = header_entry["shape"]
    out_bytes = f32_to_bf16_bytes(merged.reshape(shape).astype(np.float32))
    start, end = header_entry["data_offsets"]
    expected = end - start
    if len(out_bytes) != expected:
        raise ValueError(f"size mismatch writing patched tensor: {len(out_bytes)} vs {expected}")
    with open(weights_path, "r+b") as fh:
        fh.seek(data_start + start)
        fh.write(out_bytes)
    return {
        "max_abs_delta": float(np.abs(delta).max()),
        "mean_abs_delta": float(np.abs(delta).mean()),
    }


def update_sha256sums(pack_dir: Path, changed_file: str) -> None:
    sums_path = pack_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return
    digest = hashlib.sha256((pack_dir / changed_file).read_bytes()).hexdigest()
    lines = sums_path.read_text().splitlines()
    out = []
    replaced = False
    for line in lines:
        if line.endswith(f"  {changed_file}"):
            out.append(f"{digest}  {changed_file}")
            replaced = True
        else:
            out.append(line)
    if not replaced:
        out.append(f"{digest}  {changed_file}")
    sums_path.write_text("\n".join(out) + "\n")


def merge(pack: Path, adapter: Path, weights_file: str, tensor_template: str,
         scale: float, out: Path) -> dict:
    adapter_header, adapter_data_start = read_safetensors_header(adapter / "adapter_model.safetensors")
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    lora_alpha, r = adapter_config["lora_alpha"], adapter_config["r"]
    total_scale = merge_scale(lora_alpha, r, scale)

    prefix = "base_model.model.model.language_model."
    layers = layer_indices(adapter_header, prefix)

    clone_pack(pack, out)
    weights_path = out / weights_file
    header, data_start = read_safetensors_header(weights_path)

    with open(adapter / "adapter_model.safetensors", "rb") as fh:
        adapter_blob = fh.read()

    def adapter_tensor(key: str) -> np.ndarray:
        entry = adapter_header[key]
        start, end = entry["data_offsets"]
        raw = adapter_blob[adapter_data_start + start: adapter_data_start + end]
        assert entry["dtype"] == "F32", entry["dtype"]
        return np.frombuffer(raw, dtype="<f4").reshape(entry["shape"]).copy()

    report = {"total_scale": total_scale, "layers": [], "weights_file": weights_file}
    with open(weights_path, "rb") as fh:
        blob_for_read = None  # patched lazily per tensor below via direct seeks
    for layer in layers:
        key = tensor_template.format(layer=layer)
        if key not in header:
            raise KeyError(f"target tensor {key!r} not found in {weights_path}")
        entry = header[key]
        if entry["dtype"] != "BF16":
            raise ValueError(f"{key} is {entry['dtype']}, only BF16 targets are supported")
        start, end = entry["data_offsets"]
        with open(weights_path, "rb") as fh:
            fh.seek(data_start + start)
            raw = fh.read(end - start)
        base_f32 = bf16_bytes_to_f32(raw).reshape(entry["shape"])
        lora_a = adapter_tensor(f"{prefix}layers.{layer}.self_attn.o_proj.linear.lora_A.weight")
        lora_b = adapter_tensor(f"{prefix}layers.{layer}.self_attn.o_proj.linear.lora_B.weight")
        stats = patch_tensor(weights_path, data_start, entry, base_f32, lora_a, lora_b, total_scale)
        report["layers"].append({"layer": layer, "tensor": key, **stats})

    update_sha256sums(out, weights_file)
    (out / "CYBER_MERGE.json").write_text(json.dumps({
        "merged_from_pack": str(pack),
        "adapter_source": "sergiogmn/Inkling-2-Mini-Cyber-LoRA",
        "adapter_sha256": hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "scale_flag": scale,
        "lora_alpha": lora_alpha,
        "r": r,
        "total_scale_on_BA": total_scale,
        "layers_patched": layers,
        "report": report,
    }, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--weights-file", default="model-00001-of-00001.safetensors")
    parser.add_argument("--tensor-template", default="model.llm.layers.{layer}.attn.wo_ud.weight")
    parser.add_argument("--scale", type=float, default=1.55,
                        help="matches the released GGUF splice; 1.0 is plain PEFT scaling")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = merge(args.pack.expanduser(), args.adapter.expanduser(), args.weights_file,
                   args.tensor_template, args.scale, args.out.expanduser())
    print(f"patched {len(report['layers'])} tensors at total scale {report['total_scale']:.3f} "
          f"into {args.out}", file=sys.stderr)
    for row in report["layers"]:
        print(f"  layer {row['layer']:>2}: max|delta|={row['max_abs_delta']:.4g} "
              f"mean|delta|={row['mean_abs_delta']:.4g}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
