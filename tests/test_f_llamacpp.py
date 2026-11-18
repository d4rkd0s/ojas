# SPDX-License-Identifier: CC0-1.0
"""Workstream F: llama.cpp backend scoring. Needs llama-cpp-python and a GGUF:
OJAS_TEST_GGUF=/path/model-Q8_0.gguf pytest tests/test_f_llamacpp.py (skipped otherwise)."""

from __future__ import annotations

import math
import os

import pytest

llama_cpp = pytest.importorskip("llama_cpp")
GGUF = os.environ.get("OJAS_TEST_GGUF")
pytestmark = pytest.mark.skipif(not GGUF or not os.path.isfile(GGUF), reason="set OJAS_TEST_GGUF")

from ojas.backends.llamacpp_backend import LlamaCppBackend  # noqa: E402
from ojas.prompt import build_prompt, continuation  # noqa: E402

CASES = [
    ("Is 7 a prime number?", ["yes", "no"]),
    ("The app crashes on save.", ["bug", "feature request", "needs more info"]),
    ("Does this diff change a public API?\n\n-def f(a):\n+def f(a, b=None):", ["yes", "no"]),
]


@pytest.fixture(scope="module")
def be():
    return LlamaCppBackend(GGUF, n_ctx=2048)


def test_cached_matches_naive_and_repeats(be):
    for text, opts in CASES:
        p, c = build_prompt(text, opts), [continuation(o) for o in opts]
        a = be.continuation_logprobs(p, c)
        assert all(math.isfinite(x) and x < 0 for x in a)
        assert be.continuation_logprobs(p, c) == pytest.approx(a, abs=1e-4)
        assert be.naive_logprobs(p, c) == pytest.approx(a, abs=1e-3)


def test_shared_prefix_reuse_matches_fresh(be):
    # Score A then B on one backend (B reuses A's system-prompt KV), and B on a fresh backend.
    pa = build_prompt("Is 4 an even number?")
    pb = build_prompt("Is 9 an even number?")
    c = [continuation("yes"), continuation("no")]
    be.continuation_logprobs(pa, c)
    reused = be.continuation_logprobs(pb, c)
    fresh = LlamaCppBackend(GGUF, n_ctx=2048).continuation_logprobs(pb, c)
    assert reused == pytest.approx(fresh, abs=1e-3)


def test_count_tokens_and_too_long(be):
    assert be.count_tokens("<|im_start|>user\nhi<|im_end|>") >= 3
    with pytest.raises(ValueError, match="over the context"):
        be.continuation_logprobs(build_prompt("word " * 3000), [continuation("yes")])
