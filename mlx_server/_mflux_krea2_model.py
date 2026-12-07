"""One loaded Krea 2 that serves text-to-image and in-context edits.

mflux's `Krea2` has no edit that fits the Identity/General Edit LoRAs (its image input
is img2img from a noised init latent). `generate_image(edit=EditParams(...))` renders
with the source image as in-context tokens and a Qwen3-VL grounded prompt instead,
see _mflux_krea2_edit.py. Without `edit` it is plain mflux. The edit LoRAs themselves
are applied around the call by the slider bank (`bank.apply`), through the same
modules this code runs.

Imports mflux at module level: only load it in the image env.
"""
from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
from mflux.models.common.config.config import Config
from mflux.models.common.vae.vae_util import VAEUtil
from mflux.models.krea2.latent_creator.krea2_latent_creator import Krea2LatentCreator
from mflux.models.krea2.model.krea2_sampler import Krea2Sampler
from mflux.models.krea2.model.krea2_transformer.text_mlp import Krea2TextMLP
from mflux.models.krea2.model.krea2_transformer.timestep_embedder import Krea2TimestepMLP
from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer
from mflux.models.krea2.variants.txt2img.krea2 import Krea2
from mflux.utils.exceptions import StopImageGenerationException
from mflux.utils.image_util import ImageUtil
from PIL import Image

import _mflux_krea2_edit as edit
from _mflux_krea2_nag import edit_forward_nag

# mflux caches every prompt's embeddings for the model's lifetime, which grows without bound in a server.
_PROMPT_CACHE_LIMIT = 16


def _text_mlp_forward(self: Krea2TextMLP, x: mx.array) -> mx.array:
    """mflux's `Krea2TextMLP.__call__` with `nn.gelu_approx` written out.

    `nn.gelu_approx` is an `mx.compile(shapeless=True)` function. With mlx 0.32.5 (M5 Max, 8-bit
    weights) this MLP returned NaN for some prompts once the process had rendered a few images,
    which shows as a black picture: 50 of 58 recorded cases, 0 with the formula below. The cause
    inside MLX is not known. Re-check with scripts/diag_krea2_nan.py before removing this.
    """
    h = self.linear_in(self.norm(x))
    return self.linear_out(0.5 * h * (1 + mx.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h**3))))


Krea2TextMLP.__call__ = _text_mlp_forward


def edit_forward(
    transformer: Krea2Transformer,
    latents: mx.array,
    timestep: mx.array,
    context: mx.array,
    source: mx.array | list[mx.array],
    ids: mx.array,
    bias: mx.array | None,
) -> mx.array:
    """`Krea2Transformer.__call__` with the source tokens in front of the target (only the target is returned).

    `source` is the clean source latent (a list for several references, in reference order; each
    on its own grid), `ids` the RoPE ids of the whole `[text | source(s) | target]` sequence, `bias`
    the optional additive attention bias.
    """
    tr = transformer
    sources = source if isinstance(source, (list, tuple)) else [source]
    bs, _, h_orig, w_orig = latents.shape
    x = Krea2Transformer._pad_to_multiple(latents, tr.patch)
    h_, w_ = x.shape[-2] // tr.patch, x.shape[-1] // tr.patch

    tgt_tokens = tr.first(Krea2Transformer._patchify(x, tr.patch))
    src_parts = [tr.first(Krea2Transformer._patchify(Krea2Transformer._pad_to_multiple(s, tr.patch), tr.patch))
                 for s in sources]
    t = tr.tmlp(Krea2TimestepMLP.timestep_embedding(timestep, tr.tdim)[:, None, :].astype(tgt_tokens.dtype))
    tvec = tr.tproj(t)

    context = tr.txtmlp(tr.txtfusion(tr._unpack_context(context), mask=None))
    txt_len, src_len, tgt_len = context.shape[1], sum(p.shape[1] for p in src_parts), tgt_tokens.shape[1]
    combined = mx.concatenate([context, *src_parts, tgt_tokens], axis=1)

    expected = txt_len + src_len + tgt_len
    if ids.shape[0] != expected:
        raise ValueError(f"position ids cover {ids.shape[0]} tokens but the sequence has {expected}")
    freqs = tr.pe_embedder(mx.broadcast_to(ids[None], (bs, expected, 3)))
    mask = bias.astype(combined.dtype) if bias is not None else None
    for block in tr.blocks:
        combined = block(combined, tvec, freqs, mask)

    out = tr.last(combined, t)[:, txt_len + src_len:, :]
    out = out.reshape(bs, h_, w_, tr.channels, tr.patch, tr.patch).transpose(0, 3, 1, 4, 2, 5)
    out = out.reshape(bs, tr.channels, h_ * tr.patch, w_ * tr.patch)
    return out[:, :, :h_orig, :w_orig]


class Krea2Unified(Krea2):
    def __init__(self, quantize=None, model_path=None, model_config=None, lora_paths=None, lora_scales=None,
                 bake_lora=True):
        super().__init__(quantize=quantize, model_path=model_path, model_config=model_config,
                         lora_paths=lora_paths, lora_scales=lora_scales, bake_lora=bake_lora)
        self._model_path = model_path
        self._grounder: edit.Grounder | None = None

    def generate_image(self, seed, prompt, num_inference_steps=8, height=1024, width=1024, guidance=1.0,
                       negative_prompt=None, image_path=None, image_strength=None, scheduler=None,
                       pid_decode=False, pid_degrade_sigma=0.0, edit_params: edit.EditParams | None = None):
        if len(self.prompt_cache) > _PROMPT_CACHE_LIMIT:
            self.prompt_cache.clear()
        if edit_params is None:
            if image_path is not None or image_strength is not None:
                raise ValueError("a reference image needs an edit toggle (img2img is not supported)")
            return super().generate_image(
                seed=seed, prompt=prompt, num_inference_steps=num_inference_steps, height=height, width=width,
                guidance=guidance, negative_prompt=negative_prompt, scheduler=scheduler,
                pid_decode=pid_decode, pid_degrade_sigma=pid_degrade_sigma)
        if image_path is None:
            raise ValueError("an edit needs a reference image")
        return self._edit(seed, prompt, num_inference_steps, height, width, guidance, negative_prompt,
                          image_path, scheduler, pid_decode, pid_degrade_sigma, edit_params)

    # ── edit ────────────────────────────────────────────────────────────────

    def _edit(self, seed, prompt, steps, height, width, guidance, negative_prompt, image_path, scheduler,
              pid_decode, pid_degrade_sigma, params: edit.EditParams):
        resolved = Krea2._resolve_scheduler(scheduler)
        config = Config(model_config=self.model_config, num_inference_steps=steps, height=height, width=width,
                        guidance=guidance, scheduler=resolved)
        paths = [image_path] if isinstance(image_path, (str, Path)) else list(image_path)
        if not 1 <= len(paths) <= edit.MAX_REFERENCES:
            raise ValueError(f"an edit takes 1 to {edit.MAX_REFERENCES} reference images, got {len(paths)}")
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(_flatten_alpha(im))
        encoded = [self._encode_source(image, height, width, params.fit_mode) for image in images]
        source = [latents for latents, _ in encoded]
        grids = [grid for _, grid in encoded]

        grounder = self._get_grounder()
        embeds = grounder.encode(prompt, images, params.grounding_px)
        if params.nag and guidance != 1.0:
            raise ValueError("NAG replaces the negative branch of CFG: it needs guidance 1")
        if params.nag and not negative_prompt:
            raise ValueError("NAG needs a negative prompt")
        neg_embeds = None
        if guidance != 1.0 or params.nag:
            # The negative is grounded too: empty prompt (NAG: the negative prompt), same images (as in training).
            neg_embeds = grounder.encode(negative_prompt or "", images, params.grounding_px)
        latents = Krea2LatentCreator.create_noise(seed, height, width)

        ids, bias = self._layout(embeds.shape[1], height, width, grids, params)
        neg_ids = neg_bias = None
        if neg_embeds is not None:
            neg_ids, neg_bias = self._layout(neg_embeds.shape[1], height, width, grids, params)
            if params.nag:
                # NAG only reads the target rows of the negative side's bias; its ids are the text's own.
                n_src = [g.h * g.w for g in grids]
                rows = edit.target_bias_rows(
                    edit.attention_bias(neg_embeds.shape[1], n_src, (height // 16) * (width // 16),
                                        params.ref_boost, params.ref_boost_a), neg_embeds.shape[1], n_src)
                neg_bias = mx.array(rows) if rows is not None else None
        mx.eval(latents, embeds, *source, ids)

        sigmas = config.scheduler.sigmas
        stepper = Krea2Sampler.make_stepper(resolved, sigmas, seed)
        ctx = self.callbacks.start(seed=seed, prompt=prompt, config=config)
        ctx.before_loop(latents)
        for t in config.time_steps:
            try:
                ts = sigmas[t].reshape(1)
                if params.nag:
                    v = edit_forward_nag(self.transformer, latents, ts, embeds, neg_embeds, source, ids, bias,
                                         neg_bias, params.nag_phi, params.nag_tau, params.nag_alpha)
                else:
                    v = edit_forward(self.transformer, latents, ts, embeds, source, ids, bias)
                if neg_embeds is not None and not params.nag:
                    v_neg = edit_forward(self.transformer, latents, ts, neg_embeds, source, neg_ids, neg_bias)
                    v = v_neg + guidance * (v - v_neg)
                denoised = latents - sigmas[t] * v
                latents = stepper.step(t, latents, v, denoised)
                ctx.in_loop(t, latents, denoised=denoised)
                mx.eval(latents)
            except KeyboardInterrupt:  # noqa: PERF203
                ctx.interruption(t, latents)
                raise StopImageGenerationException(f"Stopping image generation at step {t + 1}/{steps}")
        ctx.after_loop(latents)

        decoded = self._decode_latents(latents=latents, prompt=prompt, seed=seed, pid_decode=pid_decode,
                                       degrade_sigma=pid_degrade_sigma)
        return ImageUtil.to_image(
            decoded_latents=decoded, config=config, seed=seed, prompt=prompt, quantization=self.bits,
            generation_time=config.time_steps.format_dict["elapsed"], lora_paths=self.lora_paths,
            lora_scales=self.lora_scales, negative_prompt=negative_prompt)

    @staticmethod
    def _layout(txt_len: int, height: int, width: int, grids: list[edit.RefGrid], params: edit.EditParams):
        """RoPE ids and attention bias of `[text | refs | target]` for a text of txt_len tokens."""
        ids = edit.sequence_ids(txt_len, height // 16, width // 16, params.ref_position, refs=grids,
                                ref_position_a=params.ref_position_a)
        bias = edit.attention_bias(txt_len, [g.h * g.w for g in grids], (height // 16) * (width // 16),
                                   params.ref_boost, params.ref_boost_a)
        return mx.array(ids), (mx.array(bias) if bias is not None else None)

    def _encode_source(self, image: Image.Image, height: int, width: int,
                       fit_mode: str = "crop") -> tuple[mx.array, edit.RefGrid]:
        """VAE-encode a reference for a width x height target: its latent and token grid.

        `crop` centre-crops to the target's aspect ratio and resizes to it. `fit` does the same for
        a ratio within 8% of the target's and otherwise keeps the image's own ratio (smaller grid,
        centred on the canvas), see `edit.fit_geometry`.
        """
        if fit_mode == "fit":
            box, (new_w, new_h) = edit.fit_geometry(image.width, image.height, width, height)
        else:
            box, (new_w, new_h) = edit.center_crop_box(image.width, image.height, width, height), (width, height)
        fitted = image.crop(box).resize((new_w, new_h), Image.BICUBIC)
        latents = VAEUtil.encode(vae=self.vae, image=ImageUtil.to_array(fitted), tiling_config=self.tiling_config)
        return Krea2LatentCreator.pack_latents(latents, new_h, new_w), edit.ref_grid(new_w, new_h, width, height)

    def _get_grounder(self) -> edit.Grounder:
        if self._grounder is None:
            root = self._weights_root()
            self._grounder = edit.Grounder(self.text_encoder, root / "text_encoder", root / "tokenizer")
        return self._grounder

    def _weights_root(self) -> Path:
        """The model directory holding `text_encoder/` and `tokenizer/`."""
        if self._model_path:
            return Path(self._model_path).expanduser().resolve()
        # mflux's own resolution, as for the model weights: huggingface_hub needs refs/main to find a
        # cached snapshot offline, which a download pinned to a commit does not write.
        from mflux.models.common.resolution.path_resolution import PathResolution
        return PathResolution.resolve(self.model_config.model_name, ["text_encoder/*.safetensors", "tokenizer/*"])


def _flatten_alpha(im: Image.Image) -> Image.Image:
    """RGB copy of the image; transparency is composited on white."""
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        white = Image.new("RGB", rgba.size, "white")
        white.paste(rgba, mask=rgba.getchannel("A"))
        return white
    return im.convert("RGB")

