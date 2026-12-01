"""Runs inside the image env (real mlx and mflux, no weights); see test_mflux_sliders_env.py.

SliderBank on tiny transformers whose module paths match the real mflux LoRA
mappings. The oracle is mflux's own public loader on an identical model.

argv: <mlx_server dir> <work dir> [real Krea 2 slider files...]
Prints one JSON object {check name: "ok" | traceback} as its last line.
"""
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, sys.argv[1])
WORK = Path(sys.argv[2])
REAL_FILES = sys.argv[3:]

import mlx.core as mx
from mlx import nn

import _mflux_sliders as S
from mflux.models.common.lora.mapping.lora_loader import LoRALoader
from mflux.models.ideogram4.model.ideogram4_transformer.fp8_linear import Fp8Linear
from mflux.models.ideogram4.weights.ideogram4_lora_mapping import Ideogram4LoRAMapping
from mflux.models.krea2.weights.krea2_lora_mapping import Krea2LoRAMapping

DIM = 128
KREA_PATHS = ["blocks.0.attn.wq", "blocks.0.attn.wo", "blocks.1.attn.wq", "blocks.1.attn.wo"]
IDEO_PATHS = ["layers.0.attention.o", "layers.1.attention.o"]


class Holder(nn.Module):
    def __init__(self, **children):
        super().__init__()
        for name, child in children.items():
            setattr(self, name, child)


class TinyKrea(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = [Holder(attn=Holder(wq=nn.Linear(DIM, DIM), wo=nn.Linear(DIM, DIM, bias=False)))
                       for _ in range(2)]

    def __call__(self, x):
        for b in self.blocks:
            x = x + b.attn.wo(b.attn.wq(x))
        return x


class TinyIdeogram(nn.Module):
    def __init__(self, layers=2):
        super().__init__()
        self.layers = []
        for _ in range(layers):
            linear = Fp8Linear(DIM, DIM)
            # Random finite fp8 codes with small magnitudes.
            linear.weight = mx.to_fp8(mx.random.normal((DIM, DIM)) * 0.1)
            linear.weight_scale = mx.ones((DIM,))
            self.layers.append(Holder(attention=Holder(o=linear)))

    def __call__(self, x):
        for layer in self.layers:
            x = x + layer.attention.o(x)
        return x


class KreaModel:
    def __init__(self, bits=None):
        mx.random.seed(1)
        self.transformer = TinyKrea()
        self.transformer.set_dtype(mx.bfloat16)
        if bits:
            nn.quantize(self.transformer, bits=bits, group_size=64)
        mx.eval(self.transformer.parameters())

    def run(self):
        return mx.concatenate([self.transformer(X)])


class IdeogramModel:
    def __init__(self, unconditional_layers=2):
        mx.random.seed(2)
        self.conditional_transformer = TinyIdeogram()
        self.unconditional_transformer = TinyIdeogram(unconditional_layers)

    def run(self):
        return mx.concatenate([self.conditional_transformer(X), self.unconditional_transformer(X)])


mx.random.seed(0)
X = mx.random.normal((1, 5, DIM)).astype(mx.bfloat16)
mx.eval(X)


# ── slider files ─────────────────────────────────────────────────────────────

def rnd(*shape, scale=0.05):
    return mx.random.normal(shape) * scale


def save(name, weights, metadata=None):
    path = WORK / f"{name}.safetensors"
    mx.save_safetensors(str(path), weights, metadata=metadata or {})
    return S.Slider(name, path, -10.0, 10.0)


def peft(name, paths=KREA_PATHS, rank=3, alpha=None, prefix="diffusion_model."):
    mx.random.seed(sum(map(ord, name)))
    w = {}
    for p in paths:
        w[f"{prefix}{p}.lora_A.weight"] = rnd(rank, DIM)
        w[f"{prefix}{p}.lora_B.weight"] = rnd(DIM, rank)
    meta = {"lora_adapter_metadata": json.dumps({"r": rank, "lora_alpha": alpha})} if alpha else None
    return save(name, w, meta)


def kohya(name, rank=8, alpha=2.0):
    mx.random.seed(sum(map(ord, name)))
    w = {}
    for p in KREA_PATHS:
        stem = "lora_unet_" + p.replace(".", "_")
        w[f"{stem}.lora_down.weight"] = rnd(rank, DIM)
        w[f"{stem}.lora_up.weight"] = rnd(DIM, rank)
        w[f"{stem}.alpha"] = mx.array(alpha)
    return save(name, w)


def lokr(name, paths=KREA_PATHS, factorized=False, prefix="diffusion_model."):
    mx.random.seed(sum(map(ord, name)))
    w = {}
    for p in paths:
        w[f"{prefix}{p}.lokr_w1"] = rnd(8, 8, scale=0.2)
        if factorized:
            w[f"{prefix}{p}.lokr_w2_a"] = rnd(16, 4, scale=0.2)
            w[f"{prefix}{p}.lokr_w2_b"] = rnd(4, 16, scale=0.2)
            w[f"{prefix}{p}.alpha"] = mx.array(2.0)
        else:
            w[f"{prefix}{p}.lokr_w2"] = rnd(16, 16, scale=0.2)
    return save(name, w)


# ── helpers ──────────────────────────────────────────────────────────────────

def tree(model, names):
    return [(n, path, id(m)) for n in names for path, m in getattr(model, n).named_modules()]


def close(a, b, what):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    assert mx.allclose(a, b, rtol=2e-2, atol=2e-2).item(), f"{what}: max diff {mx.abs(a - b).max().item()}"


def oracle(make, family, loras):
    """The same model with mflux's public loader applying (slider, value) pairs unbaked."""
    model = make()
    mapping = {S.KREA2: Krea2LoRAMapping, S.IDEOGRAM4: Ideogram4LoRAMapping}[family].get_mapping()
    for name in family.transformers:
        LoRALoader.load_and_apply_lora(mapping, getattr(model, name), [str(s.path) for s, _ in loras],
                                       [v for _, v in loras], bake_lora=False)
    return model.run()


def check_against_oracle(make, family, sliders, values=(1.0, -1.5), static=()):
    def prepared():
        model = make()
        for s, v in static:
            LoRALoader.load_and_apply_lora(Krea2LoRAMapping.get_mapping(), model.transformer,
                                           [str(s.path)], [v], bake_lora=False)
        return model

    model = prepared()
    bank = S.SliderBank(model, {s.id: s for s in sliders}, family)
    baseline = model.run()
    before = tree(model, family.transformers)
    for value in (*values, values[0]):  # again: cached layers must not accumulate
        active = tuple((s, value) for s in sliders)
        with bank.apply(active):
            got = model.run()
        expected = oracle(make, family, [*static, *active])
        assert not mx.allclose(got.astype(mx.float32), baseline.astype(mx.float32), atol=1e-3).item(), \
            "the slider changed nothing"
        close(got, expected, f"value {value}")
        assert mx.array_equal(model.run(), baseline).item(), "output differs after the scope"
        assert tree(model, family.transformers) == before, "modules were not restored"
    with bank.apply(()):
        assert mx.array_equal(model.run(), baseline).item()


def expect_load_error(model, family, slider, word):
    bank = S.SliderBank(model, {slider.id: slider}, family)
    before = tree(model, family.transformers)
    try:
        with bank.apply(((slider, 1.0),)):
            pass
    except S.SliderLoadError as e:
        assert word in str(e), str(e)
        assert str(slider.path.parent) not in str(e), "path leaked"
    else:
        raise AssertionError("loaded without an error")
    assert tree(model, family.transformers) == before, "modules were not restored"
    assert not bank._cache


# ── checks ───────────────────────────────────────────────────────────────────

CHECKS = {}


def check(fn):
    CHECKS[fn.__name__] = fn
    return fn


def _formats(bits):
    make = lambda: KreaModel(bits)
    check_against_oracle(make, S.KREA2, [peft("peft")])
    check_against_oracle(make, S.KREA2, [peft("peft_alpha", alpha=12)])
    check_against_oracle(make, S.KREA2, [kohya("kohya")])


@check
def lora_formats_plain():
    _formats(None)


@check
def lora_formats_q4():
    _formats(4)


@check
def lora_formats_q6():
    _formats(6)


@check
def lora_formats_q8():
    _formats(8)


@check
def peft_metadata_alpha_is_used():
    # lora_alpha = 4 * rank must act four times as strong as no alpha.
    with_alpha, without = peft("alpha_x", rank=3, alpha=12), peft("alpha_x_none", rank=3)
    mx.save_safetensors(str(without.path), dict(mx.load(str(with_alpha.path))))
    model = KreaModel()
    bank = S.SliderBank(model, {}, S.KREA2)
    a, b = bank._read(with_alpha), bank._read(without)
    close(a[0].layer.lora_B, 4 * b[0].layer.lora_B, "lora_B")


@check
def lokr_plain_q4_q8():
    for bits in (None, 4, 8):
        make = lambda: KreaModel(bits)
        check_against_oracle(make, S.KREA2, [lokr("lokr_full")])
        check_against_oracle(make, S.KREA2, [lokr("lokr_fact", factorized=True)])


@check
def lokr_on_q6_is_a_load_error():  # mflux computes the quantized input width wrongly
    expect_load_error(KreaModel(6), S.KREA2, lokr("lokr_q6"), "cannot be loaded")


@check
def stacked_sliders():
    check_against_oracle(KreaModel, S.KREA2, [peft("a"), kohya("b"), lokr("c")])
    check_against_oracle(lambda: KreaModel(8), S.KREA2, [peft("a"), peft("b", paths=KREA_PATHS[:2])])


@check
def on_top_of_a_live_static_adapter():
    check_against_oracle(KreaModel, S.KREA2, [peft("s1")], static=[(peft("static"), 0.7)])
    check_against_oracle(KreaModel, S.KREA2, [lokr("s2")],
                         static=[(peft("static"), 0.7), (kohya("static2"), 0.3)])


@check
def ideogram_two_fp8_transformers():
    check_against_oracle(IdeogramModel, S.IDEOGRAM4, [peft("ideo", paths=IDEO_PATHS)])
    check_against_oracle(IdeogramModel, S.IDEOGRAM4, [lokr("ideo_lokr", paths=IDEO_PATHS)])
    model = IdeogramModel()
    bank = S.SliderBank(model, {}, S.IDEOGRAM4)
    read = bank._read(peft("ideo", paths=IDEO_PATHS))
    assert sorted((a.transformer, a.path) for a in read) == sorted(
        (t, p) for t in S.IDEOGRAM4.transformers for p in IDEO_PATHS)


@check
def second_transformer_failing_restores_both():
    expect_load_error(IdeogramModel(unconditional_layers=1), S.IDEOGRAM4,
                      peft("ideo_partial", paths=IDEO_PATHS), "do not fit")


def _broken(name, **extra):
    good = peft(f"{name}_base")
    return save(name, {**mx.load(str(good.path)), **extra})


@check
def unmatched_keys_are_rejected():
    expect_load_error(KreaModel(), S.KREA2, _broken("unmatched", **{"text_encoder.x.lora_A.weight": rnd(2, 2)}),
                      "do not match")


@check
def foreign_family_file_is_rejected():
    expect_load_error(KreaModel(), S.KREA2, peft("foreign", paths=IDEO_PATHS), "cannot be loaded")


@check
def missing_target_is_rejected():
    expect_load_error(KreaModel(), S.KREA2, peft("missing", paths=[*KREA_PATHS, "blocks.7.attn.wq"]),
                      "do not fit")


@check
def dora_is_rejected():
    expect_load_error(KreaModel(), S.KREA2, _broken(
        "dora", **{"diffusion_model.blocks.0.attn.wq.dora_scale": rnd(DIM, 1)}), "DoRA")


@check
def diff_patches_never_touch_base_weights():
    model = KreaModel()
    baseline = model.run()
    # Krea's mapping has no .diff patterns, so such a file is unmatched either way.
    expect_load_error(model, S.KREA2, _broken(
        "diff", **{"diffusion_model.blocks.0.attn.wq.diff": rnd(DIM)}), "cannot be loaded")
    assert mx.array_equal(model.run(), baseline).item()


@check
def shape_mismatch_is_rejected():
    for name, a, b in (("wrong_in", rnd(3, DIM // 2), rnd(DIM, 3)),
                       ("wrong_out", rnd(3, DIM), rnd(DIM // 2, 3)),
                       ("wrong_rank", rnd(3, DIM), rnd(DIM, 4))):
        for bits in (None, 8):
            slider = save(name, {"diffusion_model.blocks.0.attn.wq.lora_A.weight": a,
                                 "diffusion_model.blocks.0.attn.wq.lora_B.weight": b})
            expect_load_error(KreaModel(bits), S.KREA2, slider, "do not fit")
    bad = save("lokr_shape", {"diffusion_model.blocks.0.attn.wq.lokr_w1": rnd(4, 16),
                              "diffusion_model.blocks.0.attn.wq.lokr_w2": rnd(64, 4)})
    expect_load_error(KreaModel(), S.KREA2, bad, "do not fit")  # right element count, wrong shape


@check
def corrupt_file_is_a_load_error():
    path = WORK / "corrupt.safetensors"
    path.write_bytes(b"not a safetensors file")
    expect_load_error(KreaModel(), S.KREA2, S.Slider("corrupt", path, -1, 1), "cannot be loaded")


@check
def one_broken_slider_leaves_the_model_untouched():
    good, bad = peft("good"), _broken("bad", **{"nope.lora_A.weight": rnd(2, 2)})
    model = KreaModel()
    bank = S.SliderBank(model, {}, S.KREA2)
    baseline, before = model.run(), tree(model, ("transformer",))
    try:
        with bank.apply(((good, 1.0), (bad, 1.0))):
            raise AssertionError("entered the scope")
    except S.SliderLoadError:
        pass
    assert tree(model, ("transformer",)) == before and mx.array_equal(model.run(), baseline).item()
    with bank.apply(((good, 1.0),)):  # the bank stays usable
        assert not mx.array_equal(model.run(), baseline).item()


@check
def an_error_inside_the_scope_restores_the_model():
    slider = peft("err")
    model = KreaModel()
    bank = S.SliderBank(model, {}, S.KREA2)
    baseline, before = model.run(), tree(model, ("transformer",))
    try:
        with bank.apply(((slider, 2.0),)):
            raise KeyError("boom")
    except KeyError:
        pass
    assert tree(model, ("transformer",)) == before and mx.array_equal(model.run(), baseline).item()


@check
def files_are_read_once():
    slider = peft("cached")
    model = KreaModel()
    bank = S.SliderBank(model, {}, S.KREA2)
    with bank.apply(((slider, 1.0),)):
        first = model.run()
    slider.path.unlink()
    with bank.apply(((slider, 1.0),)):
        assert mx.array_equal(model.run(), first).item()


@check
def fresh_compiled_functions_see_the_swap():
    slider = peft("compiled")
    model = KreaModel()
    bank = S.SliderBank(model, {}, S.KREA2)
    compiled = lambda: mx.compile(lambda x: model.transformer(x))(X)
    baseline = compiled()
    with bank.apply(((slider, 2.0),)):
        inside, eager = compiled(), model.run()
    close(inside, eager, "compiled vs eager")
    assert not mx.array_equal(inside, baseline).item()
    assert mx.array_equal(compiled(), baseline).item()


@check
def real_krea2_files():
    if not REAL_FILES:
        return
    from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer

    class Model:
        transformer = Krea2Transformer()  # lazy random weights, never evaluated

    nn.quantize(Model.transformer, bits=8,
                class_predicate=lambda _, m: isinstance(m, nn.Linear) and m.weight.shape[-1] % 64 == 0)
    bank = S.SliderBank(Model, {}, S.KREA2)
    before = tree(Model, ("transformer",))
    for file in REAL_FILES:
        slider = S.Slider(Path(file).stem, Path(file), -5, 5)
        with bank.apply(((slider, 1.0),)):
            assert tree(Model, ("transformer",)) != before
        assert tree(Model, ("transformer",)) == before
        print(file, len(bank._cache[slider.id]), "layers")


report = {}
for name, fn in CHECKS.items():
    try:
        fn()
        report[name] = "ok"
    except Exception:
        report[name] = traceback.format_exc()
print(json.dumps(report))
