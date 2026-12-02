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


# ── several references ───────────────────────────────────────────────────────

def test_template_grows_one_vision_block_per_image():
    assert edit.template(1) == edit.TEMPLATE
    two = edit.template(2).format("x")
    assert two.count("<|vision_start|><|image_pad|><|vision_end|>") == 2
    assert "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|><|vision_start|>" in two
    with pytest.raises(ValueError):
        edit.template(0)


def test_pads_are_expanded_per_image_in_order():
    text = edit.expand_image_pads(edit.template(2), [2, 3]).format("hi")
    assert text.count("<|image_pad|>") == 5
    assert "<|vision_start|><|image_pad|><|image_pad|><|vision_end|><|vision_start|>" + "<|image_pad|>" * 3 in text
    with pytest.raises(ValueError):
        edit.expand_image_pads(edit.template(2), [2])


def test_two_references_sit_at_frames_one_and_two():
    ids = edit.sequence_ids(1, 2, 2, "aligned", refs=[edit.RefGrid(2, 2), edit.RefGrid(2, 2)])
    assert ids.shape == (1 + 4 + 4 + 4, 3)
    assert set(ids[1:5, 0]) == {1} and set(ids[5:9, 0]) == {2} and set(ids[9:, 0]) == {0}


def test_positions_are_per_reference_the_last_one_uses_ref_position():
    refs = [edit.RefGrid(2, 2), edit.RefGrid(2, 2)]
    ids = edit.sequence_ids(0, 2, 2, "beside", refs=refs, ref_position_a="aligned")
    first, second = ids[:4], ids[4:8]
    assert list(first[:, 2]) == [0, 1, 0, 1]                      # aligned onto the canvas
    assert second[:, 2].min() == 2 and second[:, 2].max() == 3    # beside: right of the canvas


def test_two_beside_references_do_not_overlap():
    refs = [edit.RefGrid(1, 2), edit.RefGrid(1, 2)]
    ids = edit.sequence_ids(0, 1, 2, "beside", refs=refs, ref_position_a="beside")
    assert list(ids[0:2, 2]) == [2, 3] and list(ids[2:4, 2]) == [4, 5]


def test_a_centred_grid_keeps_its_offset_when_aligned_and_loses_the_column_offset_beside():
    ref = edit.RefGrid(2, 2, off_h=1.5, off_w=3.0)
    aligned = edit.sequence_ids(0, 5, 8, "aligned", refs=[ref])[:4]
    assert list(aligned[:, 1]) == [1.5, 1.5, 2.5, 2.5] and list(aligned[:, 2]) == [3, 4, 3, 4]
    beside = edit.sequence_ids(0, 5, 8, "beside", refs=[ref])[:4]
    assert list(beside[:, 2]) == [8, 9, 8, 9] and list(beside[:, 1]) == [1.5, 1.5, 2.5, 2.5]


def test_bias_boosts_the_last_reference_with_ref_boost_and_earlier_ones_with_ref_boost_a():
    bias = edit.attention_bias(txt_len=1, src_len=[2, 3], tgt_len=2, ref_boost=1.7, ref_boost_a=3.5)
    assert bias.shape == (1, 1, 8, 8)
    expected = np.zeros((8, 8), dtype=np.float32)
    expected[6:, 1:3] = math.log(3.5)       # first reference (the character)
    expected[6:, 3:6] = math.log(1.7)       # last reference (the layout)
    assert np.array_equal(bias[0, 0], expected)


def test_bias_skips_a_reference_at_boost_one_and_is_none_when_all_are_one():
    bias = edit.attention_bias(0, [2, 2], 2, ref_boost=1.0, ref_boost_a=2.0)
    assert bias[0, 0, 4, 0] == pytest.approx(math.log(2.0)) and bias[0, 0, 4, 2] == 0
    assert edit.attention_bias(0, [2, 2], 2, 1.0, 1.0) is None


@pytest.mark.parametrize("src,dst,box,size", [
    ((1000, 600), (1024, 576), (0, 13, 1000, 576), (1024, 576)),      # within 8%: fills the canvas
    ((600, 900), (1024, 576), (0, 0, 600, 900), (384, 576)),          # portrait on a wide canvas: own ratio
    ((1024, 1024), (1024, 576), (0, 0, 1024, 1024), (576, 576)),
])
def test_fit_keeps_a_different_aspect_ratio_and_lands_on_the_token_grid(src, dst, box, size):
    got_box, got_size = edit.fit_geometry(*src, *dst)
    assert got_size == size
    assert got_size[0] % 16 == 0 and got_size[1] % 16 == 0
    left, top, right, bottom = got_box
    assert 0 <= left < right <= src[0] and 0 <= top < bottom <= src[1]
    if size == dst:
        assert abs((right - left) / (bottom - top) - dst[0] / dst[1]) < 0.02
    else:                                                              # no squash: the crop has the new ratio
        assert abs((right - left) / (bottom - top) - size[0] / size[1]) < 0.02


def test_ref_grid_centres_a_smaller_grid_on_the_canvas():
    grid = edit.ref_grid(368, 576, 1024, 576)
    assert (grid.h, grid.w, grid.off_h, grid.off_w) == (36, 23, 0.0, (64 - 23) / 2)
    full = edit.ref_grid(1024, 576, 1024, 576)
    assert (full.off_h, full.off_w) == (0.0, 0.0)


@pytest.mark.parametrize("kw", [{"ref_boost_a": 0}, {"ref_boost_a": float("nan")}, {"ref_position_a": "x"},
                                {"fit_mode": "stretch"}])
def test_new_params_are_validated(kw):
    with pytest.raises(ValueError):
        edit.EditParams(**kw)


# ── NAG parameters ───────────────────────────────────────────────────────────

def test_nag_is_off_unless_phi_is_set():
    assert not edit.EditParams().nag
    p = edit.EditParams(nag_phi=4.0)
    assert p.nag and (p.nag_tau, p.nag_alpha) == (2.5, 0.25)


@pytest.mark.parametrize("kw", [{"nag_phi": 0}, {"nag_phi": -1}, {"nag_phi": float("nan")}, {"nag_phi": 1, "nag_tau": 0},
                                {"nag_phi": 1, "nag_alpha": 1.5}, {"nag_phi": 1, "nag_alpha": -0.1}])
def test_nag_params_are_validated(kw):
    with pytest.raises(ValueError):
        edit.EditParams(**kw)


def test_target_rows_of_a_bias_are_what_the_negative_side_reads():
    bias = edit.attention_bias(txt_len=1, src_len=[2], tgt_len=3, ref_boost=2.0)
    rows = edit.target_bias_rows(bias, 1, [2])
    assert rows.shape == (1, 1, 3, 6)
    assert np.array_equal(rows[0, 0], bias[0, 0, 3:, :])
    assert edit.target_bias_rows(None, 1, [2]) is None
