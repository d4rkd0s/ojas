# SPDX-License-Identifier: CC0-1.0
"""Workstream E, slow: the MLX backend on the real SmolLM2-135M-Instruct base model.

Skipped when MLX is not installed or the model is not already in the local Hugging Face cache
(the test never downloads). Run alone: pytest -q -m slow tests/test_e_mlx_slow.py
"""

import os

import pytest

mx = pytest.importorskip("mlx.core")
MODEL = os.environ.get("OJAS_TEST_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")


def _cached(repo):
    if os.path.isdir(repo):
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(repo, "model.safetensors"), str)


pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _cached(MODEL), reason=f"{MODEL} not in the local HF cache"),
]

DIFF = """Does this diff change a public API?

--- a/src/api.py
+++ b/src/api.py
@@ -10,7 +10,7 @@
-def fetch(url, timeout=10):
+def fetch(url, timeout=10, retries=3):
     \"\"\"Fetch a URL.\"\"\"
"""


@pytest.fixture(scope="module")
def backend():
    from ojas.backends.mlx_backend import MLXBackend

    return MLXBackend(MODEL)  # float32 by default


@pytest.fixture(scope="module")
def engine(backend):
    from ojas.engine import Engine

    e = Engine(_backend=backend)
    e.gate("warm up?")
    return e


def test_cached_scoring_equals_naive(backend):
    from ojas.prompt import build_prompt, continuation

    opts = ["yes", "no", "needs design review", "a much longer label with many words in it"]
    prefix = build_prompt(DIFF * 4, opts)
    conts = [continuation(o) for o in opts]
    cached = backend.continuation_logprobs(prefix, conts)
    naive = backend.naive_logprobs(prefix, conts)
    assert len({len(c) for c in backend._split(prefix, conts)[1]}) > 1  # mixed lengths batched
    for c, n in zip(cached, naive):
        assert c == pytest.approx(n, abs=1e-3)
    assert all(s < 0 for s in cached)


def test_gate_and_three_word_label_under_one_second(engine):
    from ojas.core import AMBIGUOUS

    gates, labels = [], []
    for _ in range(5):
        d = engine.gate(DIFF)
        gates.append(d.ms)
        lab = engine.label(DIFF, labels=["needs design review", "safe to merge", "blocked"])
        labels.append(lab.ms)
    assert d.answer in ("yes", "no", AMBIGUOUS) and abs(sum(d.probs.values()) - 1) < 1e-6
    assert set(lab.probs) == {"needs design review", "safe to merge", "blocked"}
    assert lab.meta["scoring"] == "mean"
    print(
        f"\ngate ms {sorted(round(x) for x in gates)}; 3-word label ms "
        f"{sorted(round(x) for x in labels)}"
    )
    assert sorted(gates)[2] < 1000 and sorted(labels)[2] < 1000  # median under 1 s


def test_packs_run(engine):
    for pack in ("change-type", "risk-level"):
        d = engine.label(DIFF, pack=pack)
        assert d.meta["scoring"] == "sum" and abs(sum(d.probs.values()) - 1) < 1e-6
