# SPDX-License-Identifier: CC0-1.0
"""Haiku-class baseline (workstream D). MEASUREMENT ONLY.

MISSION.md: a Haiku-class model may only be *measured* against the same gold labels as a
baseline; it is never a label source or a judge. So:
- it runs only when ANTHROPIC_API_KEY is set (no key exists on Logan's machines today);
- the runner scores its answers against gold and keeps only aggregate metrics; its per-item
  answers are never written to disk, never fed to data, training or threshold tuning;
- it has no probabilities: its chosen option gets probability 1, so its ECE/Brier only say how
  often a hard answer is wrong, and it never abstains unless it replies "Ambiguous Input".
"""

from __future__ import annotations

import os
import time

from ojas.core import AMBIGUOUS, Decision

MODEL = "claude-haiku-5-5"
ENV = "ANTHROPIC_API_KEY"


def available() -> bool:
    return bool(os.environ.get(ENV))


def _instruction(options) -> str:
    return (
        "Read the question and its context, then answer with exactly one of: "
        f"{', '.join(options)}, or {AMBIGUOUS} if it cannot be decided from what is given. "
        "Reply with the answer only."
    )


def parse_answer(reply: str, options) -> str:
    r = reply.strip().strip(".").strip().lower()
    for o in options:
        if r == o.lower():
            return o
    if r == AMBIGUOUS.lower():
        return AMBIGUOUS
    hits = [o for o in options if o.lower() in r]
    return hits[0] if len(hits) == 1 else AMBIGUOUS


class HaikuEngine:
    """Contract-shaped engine over the Anthropic API. Constructed only when `available()`."""

    name = "haiku"

    def __init__(self, model: str = MODEL):
        if not available():
            raise RuntimeError(f"not measured: no API key ({ENV} unset)")
        import anthropic  # lazy: not a dependency of ojas

        self.client = anthropic.Anthropic()
        self.model = model if model and model != "haiku" else MODEL

    def _ask(self, text: str, options) -> Decision:
        t0 = time.perf_counter()
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=256,
            output_config={"effort": "low"},
            system=_instruction(options),
            messages=[{"role": "user", "content": text}],
        )
        reply = "" if resp.stop_reason == "refusal" else "".join(
            b.text for b in resp.content if b.type == "text")
        ans = parse_answer(reply, options)
        probs = {o: (1.0 if o == ans else 0.0) for o in options}
        if ans == AMBIGUOUS:  # abstained: spread mass evenly so top prob < any threshold > 1/k
            probs = {o: 1.0 / len(options) for o in options}
        return Decision(
            answer=ans,
            confidence=max(probs.values()),
            probs=probs,
            abstained=ans == AMBIGUOUS,
            threshold=1.0 / len(options) + 1e-9,
            ms=(time.perf_counter() - t0) * 1000.0,
        )

    def gate(self, text, threshold=None):
        return self._ask(text, ["yes", "no"])

    def label(self, text, labels=None, pack=None, threshold=None):
        if pack is not None:
            from ojas.engine import load_pack

            return self._ask(text, load_pack(pack)["options"])
        return self._ask(text, list(labels))
