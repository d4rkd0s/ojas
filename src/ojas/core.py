# SPDX-License-Identifier: CC0-1.0
"""Shared types for the Ojas decision engine (v0.1 contract, docs/V01_CONTRACT.md).

Every backend (MLX on Macs, llama.cpp on CPUs) implements `Backend`; the engine turns option
scores into a `Decision`. Nothing here imports a backend, so `import ojas` stays dependency-free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol, Sequence

AMBIGUOUS = "Ambiguous Input"


@dataclass
class Decision:
    """One decision. `answer` is an option, or AMBIGUOUS when Ojas abstains."""

    answer: str
    confidence: float  # probability of the top option, 0..1
    probs: dict[str, float]  # every allowed option -> probability, sums to 1
    abstained: bool = False
    threshold: float | None = None
    ms: float | None = None  # wall time for the decision
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "confidence": round(self.confidence, 4),
            "probs": {k: round(v, 4) for k, v in self.probs.items()},
            "abstained": self.abstained,
            "threshold": self.threshold,
            "ms": None if self.ms is None else round(self.ms, 1),
        }


class Backend(Protocol):
    """A loaded model that can score continuations of a prompt."""

    name: str

    def continuation_logprobs(self, prefix: str, continuations: Sequence[str]) -> list[float]:
        """Sum of token log-probs of each continuation given `prefix`.

        `prefix` is evaluated once (cached); each continuation is scored against that cache, so
        multi-token options cost little extra. Tokenization must be prefix-stable: callers end
        `prefix` at a token boundary (the chat template's assistant header).
        """
        ...

    def count_tokens(self, text: str) -> int: ...


def softmax(scores: Sequence[float]) -> list[float]:
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def decide(options: Sequence[str], scores: Sequence[float], threshold: float | None) -> Decision:
    """Turn per-option log-prob scores into a Decision, abstaining below `threshold`."""
    probs = softmax(scores)
    best = max(range(len(options)), key=probs.__getitem__)
    conf = probs[best]
    abstain = threshold is not None and conf < threshold
    return Decision(
        answer=AMBIGUOUS if abstain else options[best],
        confidence=conf,
        probs=dict(zip(options, probs)),
        abstained=abstain,
        threshold=threshold,
    )
