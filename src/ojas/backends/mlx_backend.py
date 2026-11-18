# SPDX-License-Identifier: CC0-1.0
"""MLX backend (Apple Silicon, and MLX CUDA on the box): scores option continuations.

The prefix (the whole prompt up to the assistant header) is evaluated ONCE into an mlx_lm KV
cache. All continuations are then scored together in one batched forward pass against copies of
that cache (the cache is tiled to the batch size, continuations right-padded). Right padding is
safe: attention is causal, so pad tokens sit after every real token and never change its logits.
The first continuation token is scored from the prefix's last-position logits.

`naive_logprobs` scores each full sequence from scratch; tests use it to prove the cached path
is numerically the same.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import mlx.core as mx
from mlx_lm import load as _mlx_load
from mlx_lm.models.cache import KVCache, make_prompt_cache

DEFAULT_DTYPE = os.environ.get("OJAS_MLX_DTYPE", "float32") or None


class MLXBackend:
    """A loaded MLX model. Implements `ojas.core.Backend`."""

    name = "mlx"

    def __init__(self, model_dir: str | Path, dtype: str | None = DEFAULT_DTYPE):
        """dtype: "float32" (default), "float16", "bfloat16", or None to keep the stored dtype.

        float32 is the default because it is exact: cached and full-sequence scores agree to
        ~2e-5, while bfloat16 drifts by up to ~0.4 nats on a 540-token prompt (measured on
        SmolLM2-135M, 2026-11-18), which is enough to move a calibrated probability.
        """
        self.model_dir = str(model_dir)
        self.model, self.tokenizer = _mlx_load(self.model_dir)
        # Counting tokens of an over-long input (before the input guard cuts it) is expected;
        # silence the tokenizer's "longer than the maximum sequence length" warning.
        hf = getattr(self.tokenizer, "_tokenizer", None)
        if hf is not None and hasattr(hf, "model_max_length"):
            hf.model_max_length = 10**9
        if dtype:
            self.model.set_dtype(getattr(mx, dtype))
        self.dtype = dtype or "stored"
        self.pad_id = self.tokenizer.eos_token_id or 0

    # --- tokenization -------------------------------------------------------------------------
    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text))

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids))

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def _split(
        self, prefix: str, continuations: Sequence[str]
    ) -> tuple[list[int], list[list[int]]]:
        """Prefix ids and each continuation's ids, prefix-stable.

        Tokenizes prefix+continuation and checks the prefix ids are an exact prefix of it (true
        for ChatML, whose assistant header ends in a newline token). If a tokenizer ever merges
        across the boundary, fall back to tokenizing the continuation alone.
        """
        p = self.encode(prefix)
        conts = []
        for c in continuations:
            full = self.encode(prefix + c)
            if full[: len(p)] == p and len(full) > len(p):
                conts.append(full[len(p) :])
            else:
                ids = self.encode(c)
                # A tokenizer that prepends BOS to every encode would add it here; strip it.
                bos = getattr(self.tokenizer, "bos_token_id", None)
                if p and bos is not None and ids and ids[0] == bos and p[0] == bos and len(ids) > 1:
                    ids = ids[1:]
                conts.append(ids)
        if not p:
            raise ValueError("empty prefix")
        if any(not c for c in conts):
            raise ValueError("empty continuation")
        return p, conts

    # --- scoring ------------------------------------------------------------------------------
    def prefill(self, prefix_ids: Sequence[int]) -> tuple[list, mx.array]:
        """Evaluate the prefix once. Returns (cache, log-probs of the next token)."""
        cache = make_prompt_cache(self.model)
        inputs = mx.array(prefix_ids)[None]
        head = self._head()
        if head is not None:
            # Project only the last position onto the vocabulary: at 2k tokens the full
            # logits tensor is 2k x 49k floats, most of the prefill time on a small model.
            hidden = self.model.model(inputs, cache=cache)
            last = head(hidden[:, -1:, :])[0, -1].astype(mx.float32)
        else:
            last = self.model(inputs, cache=cache)[0, -1].astype(mx.float32)
        lp0 = last - mx.logsumexp(last)
        mx.eval(lp0, [c.state for c in cache])
        return cache, lp0

    def _head(self):
        """The vocabulary projection of an mlx_lm Model(model=..., lm_head|tied), else None."""
        m = self.model
        inner = getattr(m, "model", None)
        args = getattr(m, "args", None)
        if inner is None or args is None:
            return None
        if getattr(args, "tie_word_embeddings", False) and hasattr(inner, "embed_tokens"):
            return inner.embed_tokens.as_linear
        return getattr(m, "lm_head", None)

    def _tiled(self, cache: list, n: int) -> list:
        out = []
        for c in cache:
            if not isinstance(c, KVCache):
                raise TypeError(f"unsupported cache type {type(c).__name__}")
            k, v = c.keys[..., : c.offset, :], c.values[..., : c.offset, :]
            t = KVCache()
            t.keys = mx.repeat(k, n, axis=0)
            t.values = mx.repeat(v, n, axis=0)
            t.offset = c.offset
            out.append(t)
        return out

    def score_ids(self, prefix_ids: Sequence[int], conts: Sequence[Sequence[int]]) -> list[float]:
        cache, lp0 = self.prefill(prefix_ids)
        totals = [float(lp0[c[0]].item()) for c in conts]
        longest = max(len(c) for c in conts)
        if longest > 1:
            n = len(conts)
            # Feed every continuation token but the last; its logits score the following token.
            width = longest - 1
            batch = [list(c[:-1]) + [self.pad_id] * (width - (len(c) - 1)) for c in conts]
            logits = self.model(mx.array(batch), cache=self._tiled(cache, n)).astype(mx.float32)
            lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            idx = mx.array([list(c[1:]) + [0] * (width - (len(c) - 1)) for c in conts])
            picked = mx.take_along_axis(lps, idx[..., None], axis=-1)[..., 0]
            mask = mx.array([[1.0] * (len(c) - 1) + [0.0] * (width - (len(c) - 1)) for c in conts])
            rest = (picked * mask).sum(axis=-1)
            mx.eval(rest)
            totals = [t + float(r) for t, r in zip(totals, rest.tolist())]
        return totals

    def continuation_logprobs(self, prefix: str, continuations: Sequence[str]) -> list[float]:
        p, conts = self._split(prefix, continuations)
        return self.score_ids(p, conts)

    def continuation_lengths(self, prefix: str, continuations: Sequence[str]) -> list[int]:
        """Token count of each continuation (for length-normalised scoring)."""
        _, conts = self._split(prefix, continuations)
        return [len(c) for c in conts]

    def naive_logprobs(self, prefix: str, continuations: Sequence[str]) -> list[float]:
        """Reference implementation: one uncached forward pass per full sequence."""
        p, conts = self._split(prefix, continuations)
        out = []
        for c in conts:
            ids = list(p) + list(c)
            logits = self.model(mx.array(ids)[None])[0].astype(mx.float32)
            lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            total = sum(float(lps[len(p) - 1 + i, tok].item()) for i, tok in enumerate(c))
            out.append(total)
        return out


def load(model_dir: str | Path, dtype: str | None = DEFAULT_DTYPE) -> MLXBackend:
    return MLXBackend(model_dir, dtype=dtype)
