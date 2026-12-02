"""Real-weights checks for the Krea 2 edit path (image env, needs krea/Krea-2-Turbo in the HF cache).

usage: real_probe.py MLX_SERVER_DIR MODE [LORA_FILE ...]
  MODE reference: the grounded encode against transformers' Qwen3-VL (unquantized, torch CPU)
  MODE smoke:     a 2-step edit through Krea2Unified with the LoRA files on (quantize 8)
Prints one JSON line.
"""
import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, sys.argv[1])
MODE = sys.argv[2]
LORAS = sys.argv[3:]

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import _mflux_krea2_edit as edit  # noqa: E402


def _image(w=320, h=224):
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (h // 16, w // 16, 3), dtype=np.uint8)
    return Image.fromarray(base).resize((w, h), Image.BICUBIC)


def _model(quantize):
    from mflux.models.common.config.model_config import ModelConfig

    import _mflux_krea2_model as m
    return m.Krea2Unified(model_config=ModelConfig.from_name("krea-2"), quantize=quantize)


def reference():
    import torch
    from mflux.models.krea2.model.krea2_text_encoder.text_encoder import KREA2_TAP_LAYERS, Krea2TextEncoder
    from transformers import Qwen3VLModel

    model = _model(None)
    root = model._weights_root()
    grounder = model._get_grounder()
    img = _image()
    prompt = "put the person on a beach, full body"
    mine = np.asarray(grounder.encode(prompt, img, 768).astype(mx.float32))

    # Same ids and pixels as the grounder builds, through transformers' model.
    grounder._load()
    gw, gh = edit.grounding_size(img.width, img.height, 768)
    inputs = grounder._processor(images=[img.convert("RGB")], return_tensors="np")
    grid = inputs["image_grid_thw"]
    count = int(grid[0].prod()) // 4
    text = edit.TEMPLATE.format(prompt).replace("<|image_pad|>", "<|image_pad|>" * count, 1)
    ids = grounder._tokenizer(text, return_tensors="np")["input_ids"]

    def tapped(dtype):
        ref = Qwen3VLModel.from_pretrained(str(root / "text_encoder"), dtype=dtype, local_files_only=True).eval()
        with torch.no_grad():
            out = ref(input_ids=torch.tensor(ids), pixel_values=torch.tensor(inputs["pixel_values"]).to(dtype),
                      image_grid_thw=torch.tensor(grid), output_hidden_states=True,
                      mm_token_type_ids=torch.tensor((ids == 151655).astype(np.int64)))
        stacked = torch.stack([out.hidden_states[k] for k in KREA2_TAP_LAYERS], dim=2).float()
        b, s, n, h = stacked.shape
        end = Krea2TextEncoder._template_end(mx.array(ids))
        return stacked.reshape(b, s, n * h)[:, end:, :].numpy(), n, h, int(end)

    def cosines(a, c, n, h):
        res = []
        for k in range(n):
            x, y = a[0, :, k * h:(k + 1) * h], c[0, :, k * h:(k + 1) * h]
            res.append((x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-9))
        return np.stack(res)  # (taps, tokens)

    bf16, n, h, end = tapped(torch.bfloat16)
    fp32, *_ = tapped(torch.float32)
    assert mine.shape == bf16.shape == fp32.shape, (mine.shape, bf16.shape, fp32.shape)
    mine_vs, hf16_vs = cosines(mine, fp32, n, h), cosines(bf16, fp32, n, h)
    image_tokens = slice(0, count)
    return {"shape": list(mine.shape), "image_tokens": count, "end": end,
            "mine_vs_fp32_min_per_tap": [round(float(x), 3) for x in mine_vs.min(axis=1)],
            "hf_bf16_vs_fp32_min_per_tap": [round(float(x), 3) for x in hf16_vs.min(axis=1)],
            "mine_vs_fp32_mean": round(float(mine_vs.mean()), 4), "hf_bf16_vs_fp32_mean": round(float(hf16_vs.mean()), 4),
            "mine_vs_hf_bf16_mean": round(float(cosines(mine, bf16, n, h).mean()), 4)}


def smoke():
    from mflux.models.common.config.model_config import ModelConfig  # noqa: F401

    import _mflux_sliders as sl
    model = _model(8)
    bank = sl.SliderBank(model, {Path(p).stem: sl.Slider(Path(p).stem, Path(p), scale=1.0) for p in LORAS}, sl.KREA2)
    active = tuple((s, 0.6) for s in bank._sliders.values())
    img = _image(256, 192)
    path = "/tmp/krea2_edit_smoke_in.png"
    img.save(path)
    with bank.apply(active):
        result = model.generate_image(seed=1, prompt="the same scene in warm evening light", num_inference_steps=2,
                                      height=192, width=256, image_path=path,
                                      edit_params=edit.EditParams(ref_boost=2.0))
    out = np.asarray(result.image).astype(np.float32)
    return {"size": list(result.image.size), "std": float(out.std()), "mean": float(out.mean()),
            "nan": bool(np.isnan(out).any())}


if __name__ == "__main__":
    try:
        print(json.dumps({"ok": globals()[MODE]()}))
    except Exception:
        print(json.dumps({"error": traceback.format_exc()[-3000:]}))
