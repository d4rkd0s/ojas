# SPDX-License-Identifier: CC0-1.0
"""Workstream C: the batched training scorer on a tiny random Llama (seconds, no download).

Proves: (1) batched, padded, two-stage option scores equal a plain full forward of each
prompt+option sequence through mlx_lm's own model (what MLXBackend.naive_logprobs computes);
(2) gradient checkpointing does not change loss or gradients; (3) a few optimiser steps lower the
option loss.
"""

import sys
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_lm")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "train"))

import tdata
import tscore


def tiny_model():
    from mlx_lm.models.llama import Model, ModelArgs

    mx.random.seed(0)
    args = ModelArgs(model_type="llama", hidden_size=32, num_hidden_layers=2,
                     intermediate_size=64, num_attention_heads=4, num_key_value_heads=2,
                     rms_norm_eps=1e-5, vocab_size=50, tie_word_embeddings=True)
    m = Model(args)
    m.set_dtype(mx.float32)
    mx.eval(m.parameters())
    return m


def rows():
    return [
        tdata.Encoded("a", "gate", ["yes", "no"], "yes", [1.0, 0.0],
                      [3, 4, 5, 6, 7, 8], [[10, 2], [11, 2]]),
        tdata.Encoded("b", "risk-level", ["low", "medium", "high"], "Ambiguous Input",
                      [1 / 3] * 3, [3, 9, 9], [[12, 2], [13, 14, 2], [15, 2]]),
        tdata.Encoded("c", "gate", ["yes", "no"], "no", [0.0, 1.0], [3, 4, 20, 21], [[10, 2], [11, 2]]),
    ]


def naive(model, prefix, cont):
    ids = prefix + cont
    logits = model(mx.array(ids)[None])[0].astype(mx.float32)
    lps = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return sum(float(lps[len(prefix) - 1 + i, t].item()) for i, t in enumerate(cont))


def test_batched_scores_equal_full_forward():
    model = tiny_model()
    rs = rows()
    got = tscore.row_scores(model, tscore.Batch(rs, pad_id=0))
    for r, g in zip(rs, got):
        ref = [naive(model, r.prefix, c) for c in r.conts]
        assert g == pytest.approx(ref, abs=1e-4)


def test_checkpointing_keeps_loss_and_grads():
    from mlx.utils import tree_flatten

    model = tiny_model()
    b = tscore.Batch(rows(), pad_id=0)
    f0 = nn.value_and_grad(model, lambda m, x: tscore.batch_loss(m, x, checkpoint=False))
    f1 = nn.value_and_grad(model, lambda m, x: tscore.batch_loss(m, x, checkpoint=True))
    l0, g0 = f0(model, b)
    l1, g1 = f1(model, b)
    assert l0.item() == pytest.approx(l1.item(), abs=1e-5)
    for (k, a), (_, c) in zip(tree_flatten(g0), tree_flatten(g1)):
        assert mx.allclose(a, c, atol=1e-5).item(), k


def test_few_steps_reduce_loss():
    import mlx.optimizers as optim

    model = tiny_model()
    b = tscore.Batch(rows(), pad_id=0)
    f = nn.value_and_grad(model, tscore.batch_loss)
    opt = optim.Adam(learning_rate=1e-2)
    first = None
    for _ in range(15):
        loss, g = f(model, b)
        opt.update(model, g)
        mx.eval(model.parameters(), opt.state)
        first = first if first is not None else loss.item()
    assert tscore.batch_loss(model, b).item() < first
    # The ambiguous row's three options drift toward equal probability (its uniform target).
    s = tscore.row_scores(model, b)[1]
    p = [x / sum(2.718281828 ** v for v in s) for x in (2.718281828 ** v for v in s)]
    assert max(p) - min(p) < 0.3
