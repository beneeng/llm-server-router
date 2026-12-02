"""Runs inside the image env (real mlx and mflux, tiny random model, no weights).

usage: probe.py MLX_SERVER_DIR
Prints one JSON line {check: "ok" | error text}.
"""
import json
import sys
import traceback

sys.path.insert(0, sys.argv[1])

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

import _mflux_krea2_edit as edit  # noqa: E402
import _mflux_krea2_model as model  # noqa: E402
from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer  # noqa: E402

H = W = 8      # latent size; tokens 4x4
TXT = 5


def tiny():
    mx.random.seed(0)
    tr = Krea2Transformer(features=64, tdim=16, txtdim=8, heads=4, kvheads=2, layers=2, txtlayers=2,
                          txtheads=2, txtkvheads=2)
    mx.eval(tr.parameters())
    return tr


def inputs(seed=1):
    k = mx.random.key(seed)
    k1, k2, k3 = mx.random.split(k, 3)
    latents = mx.random.normal((1, 16, H, W), key=k1)
    source = mx.random.normal((1, 16, H, W), key=k2)
    context = mx.random.normal((1, TXT, 2 * 8), key=k3)
    return latents, source, context, mx.array([0.5])


def ids_for(txt=TXT, pos="aligned"):
    return mx.array(edit.sequence_ids(txt, H // 2, W // 2, pos))


def check_masked_source_equals_plain_forward():
    # Target rows that cannot see the source and sit at frame 0 must reproduce the stock forward.
    tr = tiny()
    latents, source, context, t = inputs()
    n = (H // 2) * (W // 2)
    bias = np.zeros((1, 1, TXT + 2 * n, TXT + 2 * n), dtype=np.float32)
    bias[:, :, TXT + n:, TXT:TXT + n] = -1e9
    got = model.edit_forward(tr, latents, t, context, source, ids_for(), mx.array(bias))
    want = tr(latents, t, context)
    mx.eval(got, want)
    assert got.shape == want.shape == latents.shape, (got.shape, want.shape)
    diff = float(mx.max(mx.abs(got - want)))
    assert diff < 1e-3, f"max diff {diff}"


def check_source_changes_the_output():
    tr = tiny()
    latents, source, context, t = inputs()
    a = model.edit_forward(tr, latents, t, context, source, ids_for(), None)
    b = model.edit_forward(tr, latents, t, context, source * 0, ids_for(), None)
    mx.eval(a, b)
    assert float(mx.max(mx.abs(a - b))) > 1e-4


def check_boost_and_position_change_the_output():
    tr = tiny()
    latents, source, context, t = inputs()
    n = (H // 2) * (W // 2)
    base = model.edit_forward(tr, latents, t, context, source, ids_for(), None)
    boost = mx.array(edit.attention_bias(TXT, n, n, 4.0))
    boosted = model.edit_forward(tr, latents, t, context, source, ids_for(), boost)
    beside = model.edit_forward(tr, latents, t, context, source, ids_for(pos="beside"), None)
    mx.eval(base, boosted, beside)
    assert float(mx.max(mx.abs(base - boosted))) > 1e-4
    assert float(mx.max(mx.abs(base - beside))) > 1e-4


def check_wrong_ids_length_is_rejected():
    tr = tiny()
    latents, source, context, t = inputs()
    try:
        model.edit_forward(tr, latents, t, context, source, ids_for(txt=TXT + 1), None)
    except ValueError as e:
        assert "position ids" in str(e)
    else:
        raise AssertionError("no error")


def check_odd_latent_size_is_padded_and_cropped():
    tr = tiny()
    latents = mx.random.normal((1, 16, 6, 10))
    source = mx.random.normal((1, 16, 6, 10))
    _, _, context, t = inputs()
    ids = mx.array(edit.sequence_ids(TXT, 3, 5, "aligned"))
    out = model.edit_forward(tr, latents, t, context, source, ids, None)
    mx.eval(out)
    assert out.shape == latents.shape


def check_two_references_with_their_own_grids():
    # [text | ref1 | ref2 | target]: a smaller, centred second grid works, the order and the boosts matter,
    # and one reference in a list is the same as the bare array.
    tr = tiny()
    latents, source, context, t = inputs()
    small = mx.random.normal((1, 16, H, W // 2), key=mx.random.key(7))            # 4 x 2 tokens
    grids = [edit.RefGrid(4, 4), edit.RefGrid(4, 2, 0.0, 1.0)]
    ids = mx.array(edit.sequence_ids(TXT, 4, 4, "aligned", refs=grids))
    bias = mx.array(edit.attention_bias(TXT, [16, 8], 16, 1.7, 3.5))
    both = model.edit_forward(tr, latents, t, context, [source, small], ids, bias)
    swapped_ids = mx.array(edit.sequence_ids(TXT, 4, 4, "aligned", refs=grids[::-1]))
    swapped = model.edit_forward(tr, latents, t, context, [small, source], swapped_ids, None)
    flat = model.edit_forward(tr, latents, t, context, [source, small], ids, None)
    one = model.edit_forward(tr, latents, t, context, [source], ids_for(), None)
    bare = model.edit_forward(tr, latents, t, context, source, ids_for(), None)
    mx.eval(both, swapped, flat, one, bare)
    assert both.shape == latents.shape
    assert float(mx.max(mx.abs(one - bare))) < 1e-6
    assert float(mx.max(mx.abs(both - flat))) > 1e-4, "the boosts changed nothing"
    assert float(mx.max(mx.abs(flat - swapped))) > 1e-4, "the reference order changed nothing"
    assert float(mx.max(mx.abs(flat - one))) > 1e-4, "the second reference changed nothing"


CHECKS = [v for k, v in sorted(globals().items()) if k.startswith("check_")]

if __name__ == "__main__":
    report = {}
    for fn in CHECKS:
        try:
            fn()
            report[fn.__name__[len("check_"):]] = "ok"
        except Exception:
            report[fn.__name__[len("check_"):]] = traceback.format_exc()[-1500:]
    print(json.dumps(report))
