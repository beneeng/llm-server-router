"""Tests for scripts/merge_mtplx_lora.py, against tiny synthetic safetensors
packs (no real weights downloaded)."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import merge_mtplx_lora as merge_mod  # noqa: E402


def write_safetensors(path: Path, tensors: dict[str, np.ndarray], dtypes: dict[str, str]) -> None:
    offset = 0
    header = {}
    blobs = []
    for name, array in tensors.items():
        dtype = dtypes[name]
        raw = array.tobytes() if dtype != "BF16" else merge_mod.f32_to_bf16_bytes(array)
        header[name] = {"dtype": dtype, "shape": list(array.shape),
                        "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    header["__metadata__"] = {"format": "pt"}
    encoded = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(encoded)))
        fh.write(encoded)
        for raw in blobs:
            fh.write(raw)


@pytest.fixture
def fake_pack(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    rng = np.random.default_rng(0)
    weights = {
        "model.llm.layers.4.attn.wo_ud.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "model.llm.layers.5.attn.wo_ud.weight": rng.normal(size=(6, 8)).astype(np.float32),
        "untouched.tensor": rng.normal(size=(3, 3)).astype(np.float32),
    }
    dtypes = {"model.llm.layers.4.attn.wo_ud.weight": "BF16",
             "model.llm.layers.5.attn.wo_ud.weight": "BF16",
             "untouched.tensor": "F32"}
    write_safetensors(pack / "model-00001-of-00001.safetensors", weights, dtypes)
    (pack / "SHA256SUMS").write_text("deadbeef  model-00001-of-00001.safetensors\n"
                                     "deadbeef  untouched.tensor\n")
    (pack / "other.json").write_text('{"ok": true}\n')
    return pack, weights


@pytest.fixture
def fake_adapter(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    rng = np.random.default_rng(1)
    prefix = "base_model.model.model.language_model."
    tensors = {}
    for layer in (4, 5):
        tensors[f"{prefix}layers.{layer}.self_attn.o_proj.linear.lora_A.weight"] = (
            rng.normal(size=(2, 8)).astype(np.float32))
        tensors[f"{prefix}layers.{layer}.self_attn.o_proj.linear.lora_B.weight"] = (
            rng.normal(size=(6, 2)).astype(np.float32))
    dtypes = {k: "F32" for k in tensors}
    write_safetensors(adapter / "adapter_model.safetensors", tensors, dtypes)
    (adapter / "adapter_config.json").write_text(json.dumps({"lora_alpha": 32, "r": 16}))
    return adapter, tensors


def test_bf16_roundtrip_is_close_to_exact():
    values = np.array([0.0, 1.0, -1.0, 3.14159, 1e-6, -123.456], dtype=np.float32)
    restored = merge_mod.bf16_bytes_to_f32(merge_mod.f32_to_bf16_bytes(values))
    assert np.allclose(restored, values, rtol=0.01)


def test_merge_scale_matches_the_documented_1_55_splice():
    assert merge_mod.merge_scale(lora_alpha=32, r=16, scale=1.55) == pytest.approx(3.1)


def test_merge_patches_only_the_targeted_tensors(fake_pack, fake_adapter, tmp_path):
    pack, weights = fake_pack
    adapter, tensors = fake_adapter
    out = tmp_path / "merged"

    merge_mod.merge(pack, adapter, "model-00001-of-00001.safetensors",
                    "model.llm.layers.{layer}.attn.wo_ud.weight", scale=1.55, out=out)

    header, data_start = merge_mod.read_safetensors_header(out / "model-00001-of-00001.safetensors")
    with open(out / "model-00001-of-00001.safetensors", "rb") as fh:
        blob = fh.read()

    def read_tensor(name):
        entry = header[name]
        start, end = entry["data_offsets"]
        raw = blob[data_start + start: data_start + end]
        if entry["dtype"] == "BF16":
            return merge_mod.bf16_bytes_to_f32(raw).reshape(entry["shape"])
        return np.frombuffer(raw, dtype="<f4").reshape(entry["shape"])

    prefix = "base_model.model.model.language_model."
    for layer in (4, 5):
        key = f"model.llm.layers.{layer}.attn.wo_ud.weight"
        a = tensors[f"{prefix}layers.{layer}.self_attn.o_proj.linear.lora_A.weight"]
        b = tensors[f"{prefix}layers.{layer}.self_attn.o_proj.linear.lora_B.weight"]
        expected = weights[key] + 3.1 * (b @ a)
        assert np.allclose(read_tensor(key), expected, rtol=0.02, atol=1e-3)

    # untouched tensor is byte-for-byte identical (F32, no BF16 rounding at all)
    assert np.array_equal(read_tensor("untouched.tensor"), weights["untouched.tensor"])

    # the source pack itself was never written to
    source_header, source_data_start = merge_mod.read_safetensors_header(
        pack / "model-00001-of-00001.safetensors")
    with open(pack / "model-00001-of-00001.safetensors", "rb") as fh:
        source_blob = fh.read()
    entry = source_header["model.llm.layers.4.attn.wo_ud.weight"]
    start, end = entry["data_offsets"]
    original = merge_mod.bf16_bytes_to_f32(
        source_blob[source_data_start + start: source_data_start + end]).reshape(entry["shape"])
    assert np.allclose(original, weights["model.llm.layers.4.attn.wo_ud.weight"], rtol=0.01)


def test_merge_updates_sha256sums_for_the_changed_file_only(fake_pack, fake_adapter, tmp_path):
    pack, _ = fake_pack
    adapter, _ = fake_adapter
    out = tmp_path / "merged"

    merge_mod.merge(pack, adapter, "model-00001-of-00001.safetensors",
                    "model.llm.layers.{layer}.attn.wo_ud.weight", scale=1.55, out=out)

    sums = (out / "SHA256SUMS").read_text()
    assert "deadbeef  untouched.tensor" in sums
    assert "deadbeef  model-00001-of-00001.safetensors" not in sums
    assert len(sums.splitlines()) == 2


def test_merge_writes_provenance(fake_pack, fake_adapter, tmp_path):
    pack, _ = fake_pack
    adapter, _ = fake_adapter
    out = tmp_path / "merged"

    merge_mod.merge(pack, adapter, "model-00001-of-00001.safetensors",
                    "model.llm.layers.{layer}.attn.wo_ud.weight", scale=1.55, out=out)

    provenance = json.loads((out / "CYBER_MERGE.json").read_text())
    assert provenance["layers_patched"] == [4, 5]
    assert provenance["total_scale_on_BA"] == pytest.approx(3.1)
    assert (out / "other.json").read_text() == '{"ok": true}\n'  # untouched file survived the clone


def test_merge_refuses_to_overwrite_an_existing_destination(fake_pack, fake_adapter, tmp_path):
    pack, _ = fake_pack
    adapter, _ = fake_adapter
    out = tmp_path / "merged"
    out.mkdir()

    with pytest.raises(FileExistsError):
        merge_mod.merge(pack, adapter, "model-00001-of-00001.safetensors",
                        "model.llm.layers.{layer}.attn.wo_ud.weight", scale=1.55, out=out)


def test_merge_dereferences_symlinks_like_the_hf_cache_snapshot_layout(fake_adapter, tmp_path):
    # ~/.cache/huggingface/.../snapshots/<rev>/ is a directory of symlinks into
    # a sibling blobs/ dir; cloning the links verbatim would point the output
    # at a blobs/ path that doesn't exist relative to the new location.
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    rng = np.random.default_rng(2)
    weights = {"model.llm.layers.4.attn.wo_ud.weight": rng.normal(size=(6, 8)).astype(np.float32),
              "model.llm.layers.5.attn.wo_ud.weight": rng.normal(size=(6, 8)).astype(np.float32)}
    write_safetensors(blobs / "the-blob", weights,
                      {name: "BF16" for name in weights})
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model-00001-of-00001.safetensors").symlink_to(blobs / "the-blob")

    adapter, tensors = fake_adapter
    out = tmp_path / "merged"
    merge_mod.merge(snapshot, adapter, "model-00001-of-00001.safetensors",
                    "model.llm.layers.{layer}.attn.wo_ud.weight", scale=1.0, out=out)

    merged = out / "model-00001-of-00001.safetensors"
    assert not merged.is_symlink()
    header, data_start = merge_mod.read_safetensors_header(merged)
    assert header["model.llm.layers.4.attn.wo_ud.weight"]["shape"] == [6, 8]


def test_merge_works_on_a_read_only_source_like_the_hf_cache(fake_pack, fake_adapter, tmp_path):
    # ~/.cache/huggingface/.../blobs/* are mode 444; a clone inherits that and
    # must still be patchable.
    pack, _ = fake_pack
    adapter, _ = fake_adapter
    (pack / "model-00001-of-00001.safetensors").chmod(0o444)
    out = tmp_path / "merged"

    merge_mod.merge(pack, adapter, "model-00001-of-00001.safetensors",
                    "model.llm.layers.{layer}.attn.wo_ud.weight", scale=1.55, out=out)

    assert (out / "model-00001-of-00001.safetensors").stat().st_mode & 0o200


def test_merge_rejects_a_non_bf16_target(fake_pack, fake_adapter, tmp_path):
    pack, weights = fake_pack
    adapter, _ = fake_adapter
    out = tmp_path / "merged"

    with pytest.raises(ValueError, match="BF16"):
        merge_mod.merge(pack, adapter, "model-00001-of-00001.safetensors",
                        "untouched.tensor", scale=1.55, out=out)
