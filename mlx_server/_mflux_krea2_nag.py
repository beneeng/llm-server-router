"""Normalized Attention Guidance (NAG) for the Krea 2 edit path.

Port of `krea2_edit_nag_forward` of iljung1106/ComfyUI-Krea2-NAG (paper: arXiv 2505.21179,
equations 7 to 10). NAG is a negative prompt for a model that runs without CFG (guidance 1): in
every block the target tokens' attention output is pushed away from what the same tokens would
have attended to with the *negative* text, and the result is normalised so it cannot blow up.

How it differs from CFG: there is no second forward pass over the whole sequence. Each block runs
one shared image state (references and target) against two texts. The negative text is its own
stream, kept through the blocks next to the positive one; its image-token outputs are thrown away,
only the target tokens' attention output of the negative side is used, as the "negative" in

    guided     = z_pos + phi * (z_pos - z_neg)
    ratio      = |guided|_1 / |z_pos|_1               (per token, over all features)
    normalized = guided * min(ratio, tau) / ratio
    refined    = alpha * normalized + (1 - alpha) * z_pos

applied to the raw attention output before the gate and the output projection `wo`. The
positive side's references and text keep their plain attention.

Imports mflux at module level: only load it in the image env. The formula itself is `nag_combine`.
"""
from __future__ import annotations

import mlx.core as mx
from mflux.models.krea2.model.krea2_transformer.rope_embedder import Krea2RopeEmbedder
from mflux.models.krea2.model.krea2_transformer.timestep_embedder import Krea2TimestepMLP
from mflux.models.krea2.model.krea2_transformer.transformer import Krea2Transformer

_EPS = 1.1920929e-07  # float32 machine epsilon, the upstream clamp


def nag_combine(z_pos: mx.array, z_neg: mx.array, phi: float, tau: float, alpha: float) -> mx.array:
    """NAG equations 7 to 10 over (B, tokens, features) attention outputs, norms in float32."""
    if z_pos.shape != z_neg.shape:
        raise ValueError(f"NAG attention shapes must match, got {z_pos.shape} and {z_neg.shape}")
    dtype = z_pos.dtype
    pos, neg = z_pos.astype(mx.float32), z_neg.astype(mx.float32)
    guided = pos + phi * (pos - neg)
    pos_norm = mx.maximum(mx.sum(mx.abs(pos), axis=-1, keepdims=True), _EPS)
    guided_norm = mx.maximum(mx.sum(mx.abs(guided), axis=-1, keepdims=True), _EPS)
    ratio = guided_norm / pos_norm
    normalized = guided * (mx.minimum(ratio, tau) / ratio)
    return (alpha * normalized + (1.0 - alpha) * pos).astype(dtype)


def _project(attn, x: mx.array, freqs: mx.array | None):
    """q, k, v of one token run as (B, heads, L, head_dim) (k, v with the key/value heads) and the gate."""
    b, n, _ = x.shape
    q = attn.wq(x).reshape(b, n, attn.heads, attn.head_dim).transpose(0, 2, 1, 3)
    k = attn.wk(x).reshape(b, n, attn.kvheads, attn.head_dim).transpose(0, 2, 1, 3)
    v = attn.wv(x).reshape(b, n, attn.kvheads, attn.head_dim).transpose(0, 2, 1, 3)
    gate = attn.gate(x)
    q, k = attn.qknorm(q, k)
    if freqs is not None:
        q, k = Krea2RopeEmbedder.apply_rope(q, k, freqs)
    return q, k, v, gate


def _attend(attn, q: mx.array, k: mx.array, v: mx.array, mask: mx.array | None) -> mx.array:
    """Scaled dot-product attention as `Krea2Attention` does it, up to (not including) the gate and `wo`."""
    if attn.kvheads != attn.heads:
        rep = attn.heads // attn.kvheads
        k, v = mx.repeat(k, rep, axis=1), mx.repeat(v, rep, axis=1)
    out = mx.fast.scaled_dot_product_attention(q.astype(v.dtype), k.astype(v.dtype), v, scale=attn.scale, mask=mask)
    b, _, n, _ = out.shape
    return out.transpose(0, 2, 1, 3).reshape(b, n, -1)


def nag_block(block, pos_text, neg_text, image, vec, pos_freqs, neg_text_freqs, pos_mask, neg_mask,
              target_start: int, phi: float, tau: float, alpha: float):
    """One transformer block with NAG on the target tokens.

    `pos_text` / `neg_text` are the two text streams, `image` the shared `[references | target]`
    tokens whose target part starts at `target_start`. `pos_freqs` are the RoPE freqs of
    `[pos_text | image]`, `neg_text_freqs` those of the negative text alone. `pos_mask` is the
    optional (1, 1, L, L) attention bias of the positive sequence; `neg_mask` that of the target
    rows over `[neg_text | image]` columns, (1, 1, target_len, neg_len + image_len), or None.
    Returns the new (pos_text, neg_text, image).
    """
    attn = block.attn
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    pos_len, neg_len = pos_text.shape[1], neg_text.shape[1]

    pos = mx.concatenate([pos_text, image], axis=1)
    pos_pre = (1 + prescale) * block.prenorm(pos) + preshift
    neg_pre = (1 + prescale) * block.prenorm(neg_text) + preshift

    q, k, v, pos_gate = _project(attn, pos_pre, pos_freqs)
    pos_out = _attend(attn, q, k, v, pos_mask)                                   # (B, pos_len + image_len, dim)

    # The negative text as its own stream: its queries see [negative text | the shared image tokens],
    # and so do the target tokens' queries of the negative side (same q, k, v as the positive side
    # for the image tokens; only the text keys and values differ).
    nq, nk, nv, neg_gate = _project(attn, neg_pre, neg_text_freqs)
    image_k, image_v = k[:, :, pos_len:], v[:, :, pos_len:]
    keys = mx.concatenate([nk, image_k], axis=2)
    values = mx.concatenate([nv, image_v], axis=2)
    target_q = q[:, :, pos_len + target_start:]
    rows = mx.concatenate([nq, target_q], axis=2)
    mask = None
    if neg_mask is not None:
        zeros = mx.zeros((1, 1, neg_len, keys.shape[2]), dtype=neg_mask.dtype)
        mask = mx.concatenate([zeros, neg_mask], axis=2)
    neg_out = _attend(attn, rows, keys, values, mask)                            # (B, neg_len + target_len, dim)

    target = slice(pos_len + target_start, None)
    guided = nag_combine(pos_out[:, target], neg_out[:, neg_len:], phi, tau, alpha)
    pos_raw = mx.concatenate([pos_out[:, :pos_len + target_start], guided], axis=1)
    pos = pos + pregate * attn.wo(pos_raw * mx.sigmoid(pos_gate))
    neg_text = neg_text + pregate * attn.wo(neg_out[:, :neg_len] * mx.sigmoid(neg_gate))

    pos = pos + postgate * block.mlp((1 + postscale) * block.postnorm(pos) + postshift)
    neg_text = neg_text + postgate * block.mlp((1 + postscale) * block.postnorm(neg_text) + postshift)
    return pos[:, :pos_len], neg_text, pos[:, pos_len:]


def edit_forward_nag(
    transformer: Krea2Transformer,
    latents: mx.array,
    timestep: mx.array,
    context: mx.array,
    neg_context: mx.array,
    source: mx.array | list[mx.array],
    ids: mx.array,
    bias: mx.array | None,
    neg_bias: mx.array | None,
    phi: float,
    tau: float,
    alpha: float,
) -> mx.array:
    """`_mflux_krea2_model.edit_forward` with NAG: `[text | refs | target]`, only the target is returned.

    `neg_context` is the negative text's conditioning, encoded like `context` (grounded with the same
    images). `ids` / `bias` describe the positive sequence as for `edit_forward`; `neg_bias` is the
    attention bias of the negative side (the target rows over `[negative text | refs | target]`,
    built for the negative text's length), or None. Reference boosts apply to both.
    """
    tr = transformer
    sources = source if isinstance(source, (list, tuple)) else [source]
    bs, _, h_orig, w_orig = latents.shape
    x = Krea2Transformer._pad_to_multiple(latents, tr.patch)
    h_, w_ = x.shape[-2] // tr.patch, x.shape[-1] // tr.patch

    target = tr.first(Krea2Transformer._patchify(x, tr.patch))
    refs = [tr.first(Krea2Transformer._patchify(Krea2Transformer._pad_to_multiple(s, tr.patch), tr.patch))
            for s in sources]
    t = tr.tmlp(Krea2TimestepMLP.timestep_embedding(timestep, tr.tdim)[:, None, :].astype(target.dtype))
    tvec = tr.tproj(t)

    pos_text = tr.txtmlp(tr.txtfusion(tr._unpack_context(context), mask=None))
    neg_text = tr.txtmlp(tr.txtfusion(tr._unpack_context(neg_context), mask=None))
    pos_len, neg_len = pos_text.shape[1], neg_text.shape[1]
    ref_len, tgt_len = sum(r.shape[1] for r in refs), target.shape[1]
    image = mx.concatenate([*refs, target], axis=1)

    expected = pos_len + ref_len + tgt_len
    if ids.shape[0] != expected:
        raise ValueError(f"position ids cover {ids.shape[0]} tokens but the sequence has {expected}")
    pos_freqs = tr.pe_embedder(mx.broadcast_to(ids[None], (bs, expected, 3)))
    neg_text_freqs = tr.pe_embedder(mx.zeros((bs, neg_len, 3), dtype=mx.float32))  # text sits at the origin
    pos_mask = bias.astype(image.dtype) if bias is not None else None
    mask = neg_bias.astype(image.dtype) if neg_bias is not None else None

    for block in tr.blocks:
        pos_text, neg_text, image = nag_block(block, pos_text, neg_text, image, tvec, pos_freqs, neg_text_freqs,
                                              pos_mask, mask, ref_len, phi, tau, alpha)

    out = tr.last(mx.concatenate([pos_text, image], axis=1), t)[:, pos_len + ref_len:, :]
    out = out.reshape(bs, h_, w_, tr.channels, tr.patch, tr.patch).transpose(0, 3, 1, 4, 2, 5)
    out = out.reshape(bs, tr.channels, h_ * tr.patch, w_ * tr.patch)
    return out[:, :, :h_orig, :w_orig]
