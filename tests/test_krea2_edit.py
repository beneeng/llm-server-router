"""Krea 2 in-context edit: geometry, RoPE ids and attention bias (pure numpy, no mflux).

The formulas follow comfyui-krea2edit v2.0.0 (`_imgids`, `_place_refs`, `_ref_attn_bias`).

Run with:
    ~/.local/share/uv/tools/mlx-server/bin/python -m pytest tests/test_krea2_edit.py -v
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "mlx_server"))

import _mflux_krea2_edit as edit  # noqa: E402


@pytest.mark.parametrize("size,expected", [((1024, 1024), (1024, 1024)), ((100, 70), (96, 64)),
                                           ((16, 16), (16, 16)), ((1000, 1500), (992, 1488))])
def test_target_size_snaps_down_to_16(size, expected):
    assert edit.target_size(*size) == expected


@pytest.mark.parametrize("size", [(15, 100), (100, 8), (2000, 2000)])
def test_target_size_rejects_tiny_and_huge(size):
    with pytest.raises(ValueError):
        edit.target_size(*size)


def test_crop_box_is_centered_and_has_the_target_aspect():
    left, top, right, bottom = edit.center_crop_box(200, 100, 64, 64)
    assert (right - left, bottom - top) == (100, 100) and (left, top) == (50, 0)
    assert edit.center_crop_box(64, 64, 64, 64) == (0, 0, 64, 64)


@pytest.mark.parametrize("src,dst", [((300, 120), (96, 64)), ((120, 300), (64, 96)), ((97, 63), (96, 64))])
def test_crop_box_stays_inside_and_matches_the_ratio(src, dst):
    l, t, r, b = edit.center_crop_box(*src, *dst)
    assert 0 <= l < r <= src[0] and 0 <= t < b <= src[1]
    assert abs((r - l) / (b - t) - dst[0] / dst[1]) < 0.03


def test_grounding_size_caps_the_longest_side():
    assert edit.grounding_size(1536, 768, 768) == (768, 384)
    assert edit.grounding_size(500, 300, 768) == (500, 300)
    assert edit.grounding_size(1536, 768, 0) == (1536, 768)


def test_ids_layout_text_source_target():
    ids = edit.sequence_ids(txt_len=3, h=2, w=4, ref_position="aligned")
    assert ids.shape == (3 + 8 + 8, 3)
    assert (ids[:3] == 0).all()
    src, tgt = ids[3:11], ids[11:]
    assert (src[:, 0] == 1).all() and (tgt[:, 0] == 0).all()
    assert (src[:, 1:] == tgt[:, 1:]).all()                      # aligned: same row/column
    assert list(tgt[:5, 2]) == [0, 1, 2, 3, 0] and list(tgt[:5, 1]) == [0, 0, 0, 0, 1]


def test_beside_moves_the_source_right_of_the_canvas():
    ids = edit.sequence_ids(0, 2, 4, "beside")
    src, tgt = ids[:8], ids[8:]
    assert src[:, 2].min() == 4 and src[:, 2].max() == 7           # columns 4..7, canvas is 0..3
    assert (src[:, 1] == tgt[:, 1]).all()                          # vertical layout unchanged


def test_unknown_position_is_rejected():
    with pytest.raises(ValueError):
        edit.source_ids(2, 2, "bag of features")


def test_no_bias_at_boost_one():
    assert edit.attention_bias(2, 4, 4, 1.0) is None


def test_bias_only_raises_target_rows_on_source_columns():
    bias = edit.attention_bias(txt_len=2, src_len=3, tgt_len=4, ref_boost=4.0)
    assert bias.shape == (1, 1, 9, 9)
    expected = np.zeros((9, 9), dtype=np.float32)
    expected[5:, 2:5] = math.log(4.0)
    assert np.array_equal(bias[0, 0], expected)


def test_boost_below_one_lowers_the_attention():
    assert edit.attention_bias(0, 2, 2, 0.5)[0, 0, 2, 0] == pytest.approx(math.log(0.5))


@pytest.mark.parametrize("kw", [{"ref_boost": 0}, {"ref_boost": -1}, {"ref_boost": float("nan")},
                                {"ref_boost": float("inf")}, {"grounding_px": -1}, {"ref_position": "x"}])
def test_params_are_validated(kw):
    with pytest.raises(ValueError):
        edit.EditParams(**kw)


def test_template_has_one_image_between_user_and_prompt():
    text = edit.TEMPLATE.format("make it blue")
    assert text.count("<|image_pad|>") == 1
    assert "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>make it blue<|im_end|>" in text
