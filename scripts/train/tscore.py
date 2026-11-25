# SPDX-License-Identifier: CC0-1.0
"""Differentiable option scoring and the option cross-entropy loss (workstream C, MLX).

The engine (ojas.backends.mlx_backend) scores an option as the summed log-prob of
`continuation(option)` after the prompt: it prefills the prompt once into a KV cache, takes the
first continuation token's log-prob from the prompt's last position, and runs the remaining
continuation tokens against copies of that cache. Training computes the same quantity the same
way, batched and with gradients:

1. Stage 1: B prompts, LEFT-padded to one length P, run through the model once with a boolean
   mask (a real token sees real tokens at or before it; a pad sees only itself). RoPE is
   relative, so left padding does not change any real token's attention scores. Every prompt now
   ends at position P-1, so one vocabulary projection of that position gives every first-token
   log-prob. Each layer returns its keys and values.
2. Stage 2: the N = sum-of-options continuation inputs (`cont[:-1]`, right-padded to W) run at
   positions P.. against their own row's stage-1 keys and values (gathered per option, so
   gradients flow back into the prompt), each option seeing its prompt and its own earlier tokens.
3. Option score = first-token log-prob + the rest. Loss = cross-entropy between the softmax over
   a row's option scores and its target (one-hot, or uniform for Ambiguous Input).

The forward pass is written out over mlx_lm's own Llama modules (projections, RoPE, norms, MLP),
so the weights and the arithmetic are mlx_lm's; only the attention mask and the key/value
plumbing are ours. tests/test_c_*.py checks the scores against the engine backend. Each layer
can be wrapped in mx.checkpoint (recompute in the backward pass) to bound activation memory.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx

NEG = -1e9


def check_model(model) -> None:
    """The functional forward below covers mlx_lm's Llama family with full attention only."""
    args = model.args
    if getattr(args, "model_type", None) != "llama":
        raise ValueError(f"unsupported model_type {getattr(args, 'model_type', None)!r}")
    if any(t != "full_attention" for t in (args.layer_types or [])):
        raise ValueError("sliding-window layers are not supported")


def head_of(model):
    """The vocabulary projection (tied embeddings for SmolLM2), as the engine resolves it."""
    if getattr(model.args, "tie_word_embeddings", False):
        return model.model.embed_tokens.as_linear
    return model.lm_head


def _attn(attn, x, mask, offset, past):
    b, n, _ = x.shape
    q = attn.q_proj(x).reshape(b, n, attn.n_heads, -1).transpose(0, 2, 1, 3)
    k = attn.k_proj(x).reshape(b, n, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    v = attn.v_proj(x).reshape(b, n, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q = attn.rope(q, offset=offset)
    k = attn.rope(k, offset=offset)
    if past is not None:
        kk = mx.concatenate([past[0], k], axis=-2)
        vv = mx.concatenate([past[1], v], axis=-2)
    else:
        kk, vv = k, v
    o = mx.fast.scaled_dot_product_attention(q, kk, vv, scale=attn.scale, mask=mask)
    return attn.o_proj(o.transpose(0, 2, 1, 3).reshape(b, n, -1)), k, v


def _block(layer, h, mask, offset, past):
    r, k, v = _attn(layer.self_attn, layer.input_layernorm(h), mask, offset, past)
    h = h + r
    return h + layer.mlp(layer.post_attention_layernorm(h)), k, v


def _run_layer(layer, h, mask, offset, past, checkpoint: bool):
    if not checkpoint:
        return _block(layer, h, mask, offset, past)
    # The mask and offset are constants (closed over); params, h and the past keys are inputs.
    if past is None:

        def fn(params, h_):
            layer.update(params)
            return _block(layer, h_, mask, offset, None)

        return mx.checkpoint(fn)(layer.trainable_parameters(), h)

    def fn2(params, h_, pk, pv):
        layer.update(params)
        return _block(layer, h_, mask, offset, (pk, pv))

    return mx.checkpoint(fn2)(layer.trainable_parameters(), h, past[0], past[1])


def forward(model, tokens, mask, offset=0, pasts=None, checkpoint=False):
    """Final hidden states [B,L,D] and each layer's new (keys, values)."""
    inner = model.model
    h = inner.embed_tokens(tokens)
    kvs = []
    for i, layer in enumerate(inner.layers):
        past = None if pasts is None else pasts[i]
        h, k, v = _run_layer(layer, h, mask, offset, past, checkpoint)
        kvs.append((k, v))
    return inner.norm(h), kvs


class Batch:
    """Collated arrays for a list of `tdata.Encoded` rows."""

    def __init__(self, rows: Sequence, pad_id: int):
        self.rows = list(rows)
        b = len(rows)
        P = max(r.length for r in rows)
        self.P = P
        self.pads = [P - r.length for r in rows]
        self.tokens = sum(r.length for r in rows)
        self.prefix = mx.array([[pad_id] * (P - r.length) + r.prefix for r in rows])
        row_idx, first, cin, ctgt = [], [], [], []
        kmax = max(len(r.conts) for r in rows)
        idx_mat = [[0] * kmax for _ in range(b)]
        valid = [[False] * kmax for _ in range(b)]
        targets = [[0.0] * kmax for _ in range(b)]
        for i, r in enumerate(rows):
            for k, c in enumerate(r.conts):
                idx_mat[i][k] = len(row_idx)
                valid[i][k] = True
                targets[i][k] = r.target[k]
                row_idx.append(i)
                first.append(c[0])
                cin.append(list(c[:-1]))
                ctgt.append(list(c[1:]))
        self.n = len(row_idx)
        self.W = W = max(len(c) for c in cin)
        self.row_idx = mx.array(row_idx)
        self.first = mx.array(first)
        self.idx_mat = mx.array(idx_mat)
        self.valid = mx.array(valid)
        self.targets = mx.array(targets, dtype=mx.float32)
        # Stage-1 mask [B,1,P,P]: causal over real keys (a pad query sees itself, avoiding NaN).
        i = mx.arange(P)[:, None]
        j = mx.arange(P)[None, :]
        pads = mx.array(self.pads)[:, None, None]
        self.mask1 = ((j <= i)[None] & ((j[None] >= pads) | (j == i)[None]))[:, None]
        if W:
            self.cont_in = mx.array([c + [pad_id] * (W - len(c)) for c in cin])
            self.cont_tgt = mx.array([c + [0] * (W - len(c)) for c in ctgt])
            self.cont_mask = mx.array(
                [[1.0] * len(c) + [0.0] * (W - len(c)) for c in ctgt], dtype=mx.float32
            )
            # Stage-2 mask [N,1,W,P+W]: the option's own real prompt keys + causal over itself.
            pp = mx.array([self.pads[r] for r in row_idx])[:, None, None]
            pre = mx.broadcast_to(mx.arange(P)[None, None, :] >= pp, (self.n, W, P))
            w = mx.arange(W)
            own = mx.broadcast_to((w[None, :] <= w[:, None])[None], (self.n, W, W))
            self.mask2 = mx.concatenate([pre, own], axis=-1)[:, None]


def option_scores(model, batch: Batch, checkpoint: bool = False) -> mx.array:
    """[N] summed continuation log-probs, one per (row, option) pair, differentiable."""
    head = head_of(model)
    h, kvs = forward(model, batch.prefix, batch.mask1, 0, None, checkpoint)
    last = head(h[:, -1, :]).astype(mx.float32)  # [B,V]
    lp0 = last - mx.logsumexp(last, axis=-1, keepdims=True)
    s = mx.take_along_axis(lp0[batch.row_idx], batch.first[:, None], axis=-1)[:, 0]
    if batch.W:
        pasts = [
            (mx.take(k, batch.row_idx, axis=0), mx.take(v, batch.row_idx, axis=0)) for k, v in kvs
        ]
        h2, _ = forward(model, batch.cont_in, batch.mask2, batch.P, pasts, checkpoint)
        logits = head(h2).astype(mx.float32)  # [N,W,V]
        lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        picked = mx.take_along_axis(lps, batch.cont_tgt[..., None], axis=-1)[..., 0]
        s = s + (picked * batch.cont_mask).sum(axis=-1)
    return s


def score_matrix(pair_scores: mx.array, batch: Batch) -> mx.array:
    """[B,Kmax] option scores, NEG where a row has fewer options."""
    return mx.where(batch.valid, mx.take(pair_scores, batch.idx_mat), NEG)


def option_ce(scores: mx.array, targets: mx.array, valid: mx.array) -> mx.array:
    """[B] cross-entropy between softmax(scores) over valid options and the target distribution."""
    s = mx.where(valid, scores, NEG)
    logp = s - mx.logsumexp(s, axis=-1, keepdims=True)
    return -(mx.where(valid, targets * logp, 0.0)).sum(axis=-1)


def batch_loss(model, batch: Batch, checkpoint: bool = False) -> mx.array:
    """Mean option cross-entropy over the batch's rows."""
    sm = score_matrix(option_scores(model, batch, checkpoint), batch)
    return option_ce(sm, batch.targets, batch.valid).mean()


def row_scores(model, batch: Batch) -> list[list[float]]:
    """Per-row option scores as Python lists (no gradient), for eval and calibration."""
    pair = option_scores(model, batch)
    mx.eval(pair)
    flat = pair.tolist()
    idx = batch.idx_mat.tolist()
    return [[flat[k] for k in idx[i][: len(r.conts)]] for i, r in enumerate(batch.rows)]
