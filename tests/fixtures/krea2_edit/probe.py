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


def check_nag_formula_matches_a_numpy_reference():
    import _mflux_krea2_nag as nag
    rng = np.random.default_rng(3)
    pos = rng.normal(size=(2, 5, 12)).astype(np.float32)
    neg = rng.normal(size=(2, 5, 12)).astype(np.float32)
    for phi, tau, alpha in [(4.0, 2.5, 0.25), (1.0, 1.0, 1.0), (10.0, 1.5, 0.5)]:
        guided = pos + phi * (pos - neg)
        ratio = np.abs(guided).sum(-1, keepdims=True) / np.abs(pos).sum(-1, keepdims=True)
        want = alpha * guided * (np.minimum(ratio, tau) / ratio) + (1 - alpha) * pos
        got = np.array(nag.nag_combine(mx.array(pos), mx.array(neg), phi, tau, alpha))
        assert np.allclose(got, want, atol=1e-5), (phi, tau, alpha, float(np.abs(got - want).max()))
    # The norm limit holds: a huge phi cannot make a token's L1 norm more than tau times the positive one.
    big = np.array(nag.nag_combine(mx.array(pos), mx.array(neg), 1000.0, 2.0, 1.0))
    assert (np.abs(big).sum(-1) <= 2.0 * np.abs(pos).sum(-1) * 1.0001).all()


def _nag_inputs(neg_txt=TXT):
    tr = tiny()
    latents, source, context, t = inputs()
    small = mx.random.normal((1, 16, H, W // 2), key=mx.random.key(7))
    grids = [edit.RefGrid(4, 4), edit.RefGrid(4, 2, 0.0, 1.0)]
    ids = mx.array(edit.sequence_ids(TXT, 4, 4, "aligned", refs=grids))
    bias = edit.attention_bias(TXT, [16, 8], 16, 1.7, 3.5)
    neg_rows = edit.target_bias_rows(edit.attention_bias(neg_txt, [16, 8], 16, 1.7, 3.5), neg_txt, [16, 8])
    return tr, latents, t, context, [source, small], ids, mx.array(bias), mx.array(neg_rows)


def check_nag_with_the_same_text_on_both_sides_is_the_plain_forward():
    # z_neg == z_pos makes `guided` equal z_pos, so nothing changes: the positive side must match edit_forward.
    import _mflux_krea2_nag as nag
    tr, latents, t, context, sources, ids, bias, neg_rows = _nag_inputs()
    plain = model.edit_forward(tr, latents, t, context, sources, ids, bias)
    same = nag.edit_forward_nag(tr, latents, t, context, context, sources, ids, bias, neg_rows, 4.0, 2.5, 0.25)
    mx.eval(plain, same)
    assert same.shape == plain.shape
    diff = float(mx.max(mx.abs(plain - same)))
    assert diff < 1e-3, f"max diff {diff}"


def check_nag_with_another_text_changes_the_output_and_alpha_zero_does_not():
    import _mflux_krea2_nag as nag
    tr, latents, t, context, sources, ids, bias, neg_rows = _nag_inputs(neg_txt=3)
    other = mx.random.normal((1, 3, 2 * 8), key=mx.random.key(11))
    plain = model.edit_forward(tr, latents, t, context, sources, ids, bias)
    guided = nag.edit_forward_nag(tr, latents, t, context, other, sources, ids, bias, neg_rows, 4.0, 2.5, 0.25)
    off = nag.edit_forward_nag(tr, latents, t, context, other, sources, ids, bias, neg_rows, 4.0, 2.5, 0.0)
    mx.eval(plain, guided, off)
    assert float(mx.max(mx.abs(guided - plain))) > 1e-4, "NAG changed nothing"
    assert float(mx.max(mx.abs(off - plain))) < 1e-3, "alpha 0 must be the plain forward"
    assert not bool(mx.any(mx.isnan(guided))), "NaN in the guided output"


def check_text_mlp_avoids_the_compiled_gelu():
    # MLX's compiled nn.gelu_approx turned txtmlp into NaN (black images) in a long-running process.
    from mlx import nn
    tr = tiny()
    x = mx.random.normal((1, TXT, 8), key=mx.random.key(5)) * 3
    mlp = tr.txtmlp
    want = mlp.linear_out(nn.gelu_approx(mlp.linear_in(mlp.norm(x))))
    mx.eval(want)

    def forbidden(_):
        raise AssertionError("txtmlp called the compiled nn.gelu_approx")

    original, nn.gelu_approx = nn.gelu_approx, forbidden
    try:
        got = mlp(x)
        mx.eval(got)
    finally:
        nn.gelu_approx = original
    diff = float(mx.max(mx.abs(got - want)))
    assert diff < 1e-5, f"max diff {diff}"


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
