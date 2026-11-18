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

from ojas.backends.llamacpp_backend import LlamaCppBackend
from ojas.prompt import build_prompt, continuation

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


def test_serving_tokenizer_used_when_present(be):
    """With `<name>-tokenizer.json` beside the GGUF, ids come from it, not from llama.cpp."""
    from ojas.backends.llamacpp_backend import find_tokenizer

    tok = find_tokenizer(GGUF)
    if tok is None:
        assert be.tokenizer_source == "llama.cpp"
        pytest.skip("no serving tokenizer beside OJAS_TEST_GGUF")
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(tok))
    assert be.tokenizer_source == f"hf:{tok}"
    for s in ["Q?\n\n2026-11-18 ERROR x", "a\n\n\n7 b\n 3",
              build_prompt("Is this log line an error?\n\n2026-11-18 03:12:44 WARN disk 91%")]:
        assert be._tok(s) == t.encode(s, add_special_tokens=True).ids
    if "smollm2" in os.path.basename(GGUF).lower():
        assert be._tok("Q?\n\n2026")[:4] == [65, 47, 198, 198]
