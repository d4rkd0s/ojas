# SPDX-License-Identifier: CC0-1.0
"""How the eval runner gets an engine (workstream D).

The runner codes against the contract Engine interface (`ojas.engine.Engine` with `.gate` and
`.label`, both returning `ojas.core.Decision`). `load_engine` imports `ojas.engine` lazily. When it
is not importable yet (workstream E not merged), it falls back to `BackendEngine` over a private
MLX shim backend, so the pipeline can be proven end to end. The shim is temporary: delete
`_MLXShimBackend` once `ojas.engine` is on main.

`BackendEngine` also serves tests: wrap any object that implements the contract `Backend`
protocol (`continuation_logprobs`, `count_tokens`) and it behaves like the engine, using the one
prompt format from `ojas.prompt`.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

from ojas.core import Decision, decide
from ojas.prompt import GATE_OPTIONS, build_prompt, continuation

SHIM_THRESHOLDS = {"gate": 0.7, "label": 0.5}  # same defaults as E's engine


class BackendEngine:
    """Minimal contract-shaped engine over a Backend. Sum scoring for the gate and packs,
    per-token mean for caller labels (matches E's scoring="auto")."""

    accepts_options = True  # label(pack=..., options=...) works without E's pack files

    def __init__(self, backend, thresholds: dict | None = None, name: str | None = None):
        self.backend = backend
        self.thresholds = dict(SHIM_THRESHOLDS if thresholds is None else thresholds)
        self.name = name or getattr(backend, "name", "backend")

    def _decide(self, text, options, pack, threshold, key, mode) -> Decision:
        t0 = time.perf_counter()
        prefix = build_prompt(text, options, pack)
        conts = [continuation(o) for o in options]
        scores = list(self.backend.continuation_logprobs(prefix, conts))
        if mode == "mean":
            base = self.backend.count_tokens(prefix)
            lens = [max(1, self.backend.count_tokens(prefix + c) - base) for c in conts]
            scores = [s / n for s, n in zip(scores, lens)]
        if threshold is None:
            threshold = self.thresholds.get(key, self.thresholds.get("label", 0.5))
        d = decide(list(options), scores, threshold)
        d.ms = (time.perf_counter() - t0) * 1000.0
        d.meta = {"task": key, "backend": self.name, "scoring": mode}
        return d

    def gate(self, text: str, threshold: float | None = None) -> Decision:
        return self._decide(text, list(GATE_OPTIONS), None, threshold, "gate", "sum")

    def label(self, text: str, labels=None, pack=None, threshold=None,
              options: Sequence[str] | None = None) -> Decision:
        """`options` lets the shim score a pack without E's pack files (the gold row has them)."""
        if pack is not None:
            opts = list(options) if options is not None else _pack_options(pack)
            return self._decide(text, opts, pack, threshold, pack, "sum")
        return self._decide(text, list(labels), None, threshold, "label", "mean")


def _pack_options(pack: str) -> list[str]:
    from ojas.engine import load_pack  # only reachable once E is merged

    return load_pack(pack)["options"]


class _MLXShimBackend:
    """TEMPORARY (remove after E merges): full-sequence MLX scoring, no prefix cache."""

    name = "mlx-shim"

    def __init__(self, model: str):
        import mlx.core as mx
        from mlx_lm import load

        self.mx = mx
        self.model, self.tokenizer = load(model)
        self.model.set_dtype(mx.float32)

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text))

    def continuation_logprobs(self, prefix: str, continuations: Sequence[str]) -> list[float]:
        mx = self.mx
        p_ids = self.tokenizer.encode(prefix)
        out = []
        for c in continuations:
            ids = self.tokenizer.encode(prefix + c)
            logits = self.model(mx.array([ids[:-1]]))[0].astype(mx.float32)
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            tgt = mx.array(ids[1:])
            lp = mx.take_along_axis(logp, tgt[:, None], axis=-1)[:, 0]
            out.append(float(lp[len(p_ids) - 1:].sum()))
        return out


def engine_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("ojas.engine") is not None


def load_engine(model: str, backend: str = "auto"):
    """(engine, kind) where kind is "ojas.engine" or "shim"."""
    try:
        from ojas.engine import Engine
    except ImportError:
        if backend not in ("auto", "mlx"):
            raise RuntimeError(f"backend {backend!r} needs ojas.engine (workstream E)") from None
        return BackendEngine(_MLXShimBackend(model), name="mlx-shim"), "shim"
    return Engine(model, backend=backend), "ojas.engine"


def count_tokens(engine, text: str) -> int | None:
    b = getattr(engine, "backend", None)
    fn = getattr(b, "count_tokens", None)
    return fn(text) if fn else None
