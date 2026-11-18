# SPDX-License-Identifier: CC0-1.0
"""Minimal one-pass option scorers for the input-size study (workstream A).

Both implement the `ojas.core.Backend` protocol: the prompt prefix is evaluated once into a KV
cache, then each option continuation (`option<|im_end|>`) is scored against that cache and the
cache is rewound. They are study instruments, deliberately self-contained so the study does not
depend on workstreams E/F; the shipped engine has its own backends.

Each call also records timings in `self.last` (tokenize, prefill, options, total, in ms).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path


def _log_softmax_np(x):
    import numpy as np
    x = x.astype(np.float64)
    m = x.max()
    return x - m - np.log(np.exp(x - m).sum())


class MLXScorer:
    """MLX (Metal on Macs, CUDA on the box). `dtype` 'float16' is needed on a T4 (no bf16)."""

    def __init__(self, model: str | Path, dtype: str | None = None, prefill_step: int = 2048):
        import mlx.core as mx
        from mlx_lm import load
        self.mx = mx
        self.model, self.tok = load(str(model))
        if dtype:
            from mlx.utils import tree_map
            dt = getattr(mx, dtype)
            self.model.update(tree_map(
                lambda p: p.astype(dt) if mx.issubdtype(p.dtype, mx.floating) else p,
                self.model.parameters()))
        self.name = f"mlx:{Path(str(model)).name}:{dtype or 'native'}"
        self.prefill_step = prefill_step
        self.last: dict = {}

    def _encode(self, s: str) -> list[int]:
        return list(self.tok.encode(s, add_special_tokens=False))

    def count_tokens(self, text: str) -> int:
        return len(self._encode(text))

    def continuation_logprobs(self, prefix: str, continuations: Sequence[str]) -> list[float]:
        mx = self.mx
        from mlx_lm.models.cache import make_prompt_cache
        t0 = time.perf_counter()
        ids = self._encode(prefix)
        conts = [self._encode(c) for c in continuations]
        t1 = time.perf_counter()
        cache = make_prompt_cache(self.model)
        # chunked prefill (same as mlx_lm generate) keeps attention memory bounded on 8k inputs
        pos = 0
        while len(ids) - pos > self.prefill_step:
            self.model(mx.array(ids[pos:pos + self.prefill_step])[None], cache=cache)
            mx.eval([c.state for c in cache])
            pos += self.prefill_step
        logits = self.model(mx.array(ids[pos:])[None], cache=cache)[0, -1].astype(mx.float32)
        lp0 = logits - mx.logsumexp(logits)
        mx.eval(lp0)
        t2 = time.perf_counter()
        scores = []
        for ct in conts:
            s = lp0[ct[0]]
            if len(ct) > 1:
                out = self.model(mx.array(ct[:-1])[None], cache=cache)[0].astype(mx.float32)
                lp = out - mx.logsumexp(out, axis=-1, keepdims=True)
                s = s + lp[mx.arange(len(ct) - 1), mx.array(ct[1:])].sum()
                for c in cache:
                    c.trim(len(ct) - 1)
            scores.append(s)
        mx.eval(scores)
        t3 = time.perf_counter()
        out_scores = [float(s.item()) for s in scores]
        del cache, logits, lp0, scores
        self.mx.clear_cache()  # the GPU is shared (vLLM next door); do not hoard freed buffers
        self.last = {"prompt_tokens": len(ids), "tokenize_ms": (t1 - t0) * 1e3,
                     "prefill_ms": (t2 - t1) * 1e3, "options_ms": (t3 - t2) * 1e3,
                     "total_ms": (t3 - t0) * 1e3}
        return out_scores


class LlamaCppScorer:
    """llama-cpp-python on CPU. One context, rewound by `n_tokens` between options."""

    def __init__(self, gguf: str | Path, n_ctx: int = 8320, threads: int = 4, n_batch: int = 512,
                 flash_attn: bool = False):
        from llama_cpp import Llama
        self.llm = Llama(model_path=str(gguf), n_ctx=n_ctx, n_threads=threads,
                         n_threads_batch=threads, n_batch=n_batch, n_ubatch=n_batch,
                         n_gpu_layers=0, logits_all=False, flash_attn=flash_attn, verbose=False)
        self.name = f"llamacpp:{Path(str(gguf)).name}:t{threads}{':fa' if flash_attn else ''}"
        self.last: dict = {}

    def _encode(self, s: str) -> list[int]:
        return self.llm.tokenize(s.encode(), add_bos=False, special=True)

    def count_tokens(self, text: str) -> int:
        return len(self._encode(text))

    def _last_logits(self):
        import numpy as np
        llm = self.llm
        ptr = llm._ctx.get_logits()  # logits of the last token of the last decoded batch
        return np.ctypeslib.as_array(ptr, shape=(llm.n_vocab(),)).copy()

    def continuation_logprobs(self, prefix: str, continuations: Sequence[str]) -> list[float]:
        llm = self.llm
        t0 = time.perf_counter()
        ids = self._encode(prefix)
        conts = [self._encode(c) for c in continuations]
        t1 = time.perf_counter()
        llm.reset()  # n_tokens = 0; eval() clears the KV cache from n_tokens on
        llm.eval(ids)
        lp0 = _log_softmax_np(self._last_logits())
        n0 = llm.n_tokens
        t2 = time.perf_counter()
        scores = []
        for ct in conts:
            s = float(lp0[ct[0]])
            for i in range(len(ct) - 1):  # one token per eval: options are 1-3 tokens
                llm.eval([ct[i]])
                s += float(_log_softmax_np(self._last_logits())[ct[i + 1]])
            llm.n_tokens = n0  # rewind; next eval drops the option tokens from the cache
            scores.append(s)
        t3 = time.perf_counter()
        self.last = {"prompt_tokens": len(ids), "tokenize_ms": (t1 - t0) * 1e3,
                     "prefill_ms": (t2 - t1) * 1e3, "options_ms": (t3 - t2) * 1e3,
                     "total_ms": (t3 - t0) * 1e3}
        return scores


def load_scorer(backend: str, model: str, **kw):
    if backend == "mlx":
        return MLXScorer(model, dtype=kw.get("dtype"), prefill_step=kw.get("prefill_step") or 2048)
    if backend == "llamacpp":
        return LlamaCppScorer(model, threads=kw.get("threads", 4), n_ctx=kw.get("n_ctx", 8320),
                              flash_attn=bool(kw.get("flash_attn")))
    raise ValueError(backend)
