# SPDX-License-Identifier: CC0-1.0
"""scripts/soup/make_data.py: Ojas rows to Soup preference pairs, and the legacy-trainer guard."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_data", ROOT / "scripts/soup/make_data.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

from ojas.prompt import system_text  # noqa: E402


def _row(answer, task="gate", options=("yes", "no")):
    return {"id": "r1", "task": task, "text": "  Is it?\n\nctx  ", "options": list(options), "answer": answer}


def test_clear_gate_row_is_one_pair_with_engine_prompt():
    (p,) = M.pairs(_row("yes"))
    assert p["chosen"] == [{"role": "assistant", "content": "yes"}]
    assert p["rejected"] == [{"role": "assistant", "content": "no"}]
    assert p["prompt"] == [{"role": "system", "content": system_text(["yes", "no"], None)},
                           {"role": "user", "content": "Is it?\n\nctx"}]


def test_ambiguous_row_pairs_cancel():
    ps = M.pairs(_row(M.AMBIGUOUS))
    got = sorted((p["chosen"][0]["content"], p["rejected"][0]["content"]) for p in ps)
    assert got == [("no", "yes"), ("yes", "no")]


def test_label_row_has_a_pair_per_wrong_option():
    ps = M.pairs(_row("bug report", task="label", options=("bug report", "feature request", "question")))
    assert len(ps) == 2 and {p["chosen"][0]["content"] for p in ps} == {"bug report"}
    assert {p["rejected"][0]["content"] for p in ps} == {"feature request", "question"}


def test_legacy_trainer_refuses_without_opt_in():
    env = {k: v for k, v in os.environ.items() if k != "OJAS_LEGACY_TRAINER"}
    r = subprocess.run([sys.executable, str(ROOT / "scripts/train/train_gate.py"), "--data", "x"],
                       capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "Soup" in r.stderr


def _finalize():
    spec = importlib.util.spec_from_file_location("soup_finalize", ROOT / "scripts/soup/finalize.py")
    F = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(F)
    return F


def test_finalize_finds_mlx_and_transformers_checkpoints(tmp_path):
    F = _finalize()
    mlx = tmp_path / "mlx"
    mlx.mkdir()
    for step, b in ((50, b"a"), (100, b"b")):
        (mlx / f"{step:07d}_adapters.safetensors").write_bytes(b)
    (mlx / "adapters.safetensors").write_bytes(b"b")           # same as the last: not counted again
    assert [s for s, _ in F.checkpoints(mlx)] == [50, 100]
    hf = tmp_path / "hf"
    for step, b in ((10, b"a"), (5, b"c"), (17, b"d")):
        (hf / f"checkpoint-{step}").mkdir(parents=True)
        (hf / f"checkpoint-{step}" / "adapter_model.safetensors").write_bytes(b)
    (hf / "adapter_model.safetensors").write_bytes(b"e")       # differs: counted as one more step
    assert [s for s, _ in F.checkpoints(hf)] == [5, 10, 17, 18]


def test_finalize_stage_has_tokenizer_and_provenance(tmp_path):
    F = _finalize()
    run = tmp_path / "run"
    ck = run / "checkpoint-10"
    ck.mkdir(parents=True)
    for f in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        (ck / f).write_text("x")
    (run / "soup_run.json").write_text("{}")
    st = tmp_path / "stage"
    F.stage_adapter(run, ck / "adapter_model.safetensors", st)
    assert sorted(p.name for p in st.iterdir()) == ["adapter_config.json", "adapter_model.safetensors",
                                                    "soup_run.json", "tokenizer.json", "tokenizer_config.json"]


def test_pairs_use_the_engine_cut_text():
    (p,) = M.pairs(_row("no"), text="Is it?\n\n[cut]")
    assert p["prompt"][1]["content"] == "Is it?\n\n[cut]"


def test_sft_rows_answer_once_and_spread_ambiguous():
    (r,) = M.sft_rows(_row("no"))
    assert r["messages"][-1] == {"role": "assistant", "content": "no"}
    assert r["messages"][:2] == M.pairs(_row("no"))[0]["prompt"]
    amb = M.sft_rows(_row(M.AMBIGUOUS, task="label", options=("bug report", "feature request", "question")))
    assert [x["messages"][-1]["content"] for x in amb] == ["bug report", "feature request", "question"]


def test_finalize_full_finetune_layout(tmp_path):
    F = _finalize()
    run = tmp_path / "run"
    for step, data in ((600, b"a"), (1200, b"b")):
        d = run / f"checkpoint-{step}"
        d.mkdir(parents=True)
        (d / "model.safetensors").write_bytes(data)
        (d / "optimizer.pt").write_bytes(b"opt")
    (run / "model.safetensors").write_bytes(b"b")              # final == last checkpoint: not counted twice
    (run / "config.json").write_text("{}")
    (run / "tokenizer.json").write_text("{}")
    got = F.checkpoints(run)
    assert [s for s, _ in got] == [600, 1200]
    dest = tmp_path / "fused"
    F.fuse("soup-not-called", run, got[-1][1], dest, "transformers")
    names = sorted(p.name for p in dest.iterdir())
    assert names == ["config.json", "model.safetensors", "tokenizer.json"]      # no optimizer state
    assert (dest / "model.safetensors").read_bytes() == b"b"
