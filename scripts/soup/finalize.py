# SPDX-License-Identifier: CC0-1.0
"""Turn a `soup train` run into an Ojas model directory.

    python scripts/soup/finalize.py --run models/.soup/<run> --data data/v1.2.1 \
        --config scripts/soup/configs/<config>.yaml --name ojas-gate-<size> --out models/v1.3/ojas-gate-<size>

Soup does the training (scripts/soup/README.md). This script does what Soup does not know about:
  1. fuse every saved adapter checkpoint into a float32 model (`soup merge`); a full fine-tune
     (`lora.r: 0`) saves whole models, which are used as they are;
  2. score each on the Ojas validation set with the engine's own option scoring, and keep the one
     with the best clear-item accuracy (the rule since v1.2.1, train_gate.py --select-by acc);
  3. hand that model to train_gate.finalize, unchanged: per-task temperature, thresholds,
     ojas.json, licences, and the check that the real Engine reproduces the training scores.
Run it in the Ojas venv (mlx, mlx_lm, ojas). `soup` comes from $SOUP (default .venv-soup/bin/soup).
Fusing uses `--backend mlx` on a Mac; on a CUDA box pass --merge-backend transformers.
"""

from __future__ import annotations

import argparse
import filecmp
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "train")]

import train_gate as G  # noqa: E402


TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                   "special_tokens_map.json", "vocab.json", "merges.txt")


def checkpoints(run: Path) -> list[tuple[int, Path]]:
    """[(step, adapter file)] in step order, for both Soup output layouts.

    MLX backend: <run>/<step>_adapters.safetensors, final <run>/adapters.safetensors.
    Transformers backend (CUDA box): <run>/checkpoint-<step>/adapter_model.safetensors, final
    <run>/adapter_model.safetensors. A full fine-tune: model.safetensors in the same places.
    The final file counts as one more step unless it is the same bytes as the last checkpoint.
    """
    out = sorted((int(p.name.split("_")[0]), p) for p in run.glob("[0-9]*_adapters.safetensors"))
    for name in ("adapter_model.safetensors", "model.safetensors"):
        out += [(int(d.name.split("-")[1]), d / name)
                for d in run.glob("checkpoint-[0-9]*") if (d / name).is_file()]
    out.sort()
    for final in (run / "adapters.safetensors", run / "adapter_model.safetensors", run / "model.safetensors"):
        if final.is_file() and (not out or not filecmp.cmp(final, out[-1][1], shallow=False)):
            out.append(((out[-1][0] + 1) if out else 1, final))
    return out


def stage_adapter(run: Path, adapter: Path, stage: Path) -> None:
    """A folder `soup merge` accepts: the adapter under its layout's name, its adapter_config.json,
    the tokenizer files (the transformers merge loads the tokenizer from the adapter folder) and the
    run's soup_run.json (the merge reuses the recorded base revision)."""
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    src = adapter.parent
    cfg = src / "adapter_config.json"
    shutil.copy2(cfg if cfg.is_file() else run / "adapter_config.json", stage / "adapter_config.json")
    for name in TOKENIZER_FILES + ("soup_run.json",):
        f = src / name if (src / name).is_file() else run / name
        if f.is_file():
            shutil.copy2(f, stage / name)
    os.symlink(adapter.resolve(), stage / adapter.name)


TRAINER_STATE = ("optimizer.pt", "scheduler.pt", "rng_state.pth", "trainer_state.json", "training_args.bin")


def stage_full(run: Path, weights: Path, dest: Path) -> None:
    """A loadable model folder for a full fine-tune checkpoint: its files (not the trainer state),
    plus config and tokenizer files from the run root when the checkpoint lacks them."""
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    src = weights.parent
    for f in src.iterdir():
        if f.is_file() and f.name not in TRAINER_STATE:
            os.symlink(f.resolve(), dest / f.name)
    for name in ("config.json", "generation_config.json") + TOKENIZER_FILES:
        if not (dest / name).exists() and (run / name).is_file():
            shutil.copy2(run / name, dest / name)
    if not (dest / "config.json").is_file():
        raise SystemExit(f"no config.json for the full model at {src}")


def fuse(soup: str, run: Path, adapter: Path, dest: Path, backend: str) -> None:
    if adapter.name == "model.safetensors":
        stage_full(run, adapter, dest)
        return
    stage = dest.with_name(dest.name + ".adapter")
    stage_adapter(run, adapter, stage)
    shutil.rmtree(dest, ignore_errors=True)
    cmd = [soup, "merge", "--backend", backend, "--adapter", str(stage), "--output", str(dest),
           "--dtype", "float32"]
    r = subprocess.run(cmd, cwd=dest.parent, capture_output=True, text=True)
    shutil.rmtree(stage, ignore_errors=True)
    if r.returncode != 0 or not (dest / "config.json").is_file():
        raise SystemExit(f"soup merge failed for {adapter}:\n{(r.stdout + r.stderr)[-2000:]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True, help="the soup output dir")
    ap.add_argument("--data", type=Path, required=True, help="Ojas data dir (val.jsonl is used)")
    ap.add_argument("--config", type=Path, required=True, help="the soup.yaml that trained it")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base", help="default: base_model from the run's soup_run.json")
    ap.add_argument("--merge-backend", default="mlx")
    ap.add_argument("--max-input-tokens", type=int, default=512)
    ap.add_argument("--engine-tol", type=float, default=1e-2,
                    help="engine self-check tolerance; the CUDA chain passes 0.05 (see train_gate.py)")
    ap.add_argument("--limit-val", type=int, default=0, help="score only N val rows (smoke tests)")
    a = ap.parse_args(argv)
    soup = os.environ.get("SOUP", str(ROOT / ".venv-soup" / "bin" / "soup"))
    if not Path(soup).exists():
        soup = str(Path.home() / "Projects" / "ojas" / ".venv-soup" / "bin" / "soup")
    run = a.run.resolve()
    meta = json.loads((run / "soup_run.json").read_text())
    base = a.base or meta["base_model"]
    work = run / "finalize"
    work.mkdir(exist_ok=True)

    gargs = ["--data", str(a.data), "--base", base, "--name", a.name, "--out", str(a.out),
             "--work", str(work), "--stage", "finalize", "--select-by", "acc",
             "--max-input-tokens", str(a.max_input_tokens), "--engine-tol", str(a.engine_tol)]
    g = G.resolve_paths(G.parse_args(gargs))
    import mlx.core as mx

    model, tok = G.load_model(g)
    pad_id = tok.eos_token_id or 0
    val = G.encode_split(g, g.data / "val.jsonl", tok, a.limit_val)

    history, best = [], None
    for step, adapter in checkpoints(run):
        dest = work / f"fused-{step:07d}"
        fuse(soup, run, adapter, dest, a.merge_backend)
        from mlx_lm import load

        m, _ = load(str(dest))
        m.set_dtype(mx.float32)
        ev = G.evaluate(m, val, pad_id, g.eval_batch)
        rec = {"update": step, "val_nll": round(ev["nll"], 5), "val_acc": ev["acc"]}
        history.append(rec)
        G.log(f"checkpoint {step}: val acc {ev['acc']:.4f} nll {ev['nll']:.4f}")
        if best is None or ev["acc"] > best[1]["val_acc"]:
            if best:
                shutil.rmtree(best[2], ignore_errors=True)
            best = (step, rec, dest)
        else:
            shutil.rmtree(dest, ignore_errors=True)
        del m
        mx.clear_cache()
    if best is None:
        raise SystemExit(f"no adapter checkpoints in {run}")

    # train_gate.finalize reads <work>/best/weights.safetensors and <work>/ckpt/state.json.
    from mlx_lm import load

    m, _ = load(str(best[2]))
    m.set_dtype(mx.float32)
    G.save_weights(m, work / "best" / "weights.safetensors")
    del m
    (work / "ckpt").mkdir(exist_ok=True)
    (work / "ckpt" / "state.json").write_text(json.dumps({
        "update": history[-1]["update"], "best_update": best[0], "stopped": "soup run complete",
        "train_rows": None, "train_tokens": None, "best_nll": best[1]["val_nll"], "history": history}))
    (work / "train_log.jsonl").write_text("".join(json.dumps(h) + "\n" for h in history))
    del model
    mx.clear_cache()
    cfg = G.finalize(g)

    # Record the trainer that actually ran, in place of train_gate's own defaults.
    cfg["hyperparameters"] = {"trainer": "soup", "soup_version": soup_version(soup),
                              "soup_config": a.config.read_text(), "soup_run": meta,
                              "selected_checkpoint": best[0], "merge_dtype": "float32",
                              "max_input_tokens": a.max_input_tokens}
    (a.out / "ojas.json").write_text(json.dumps(cfg, indent=1))
    shutil.rmtree(best[2], ignore_errors=True)
    print(json.dumps({"out": str(a.out), "best_checkpoint": best[0], "history": history}, indent=1))
    return 0


def soup_version(soup: str) -> str:
    r = subprocess.run([soup, "version"], capture_output=True, text=True)
    return (r.stdout.split() or ["?", "?"])[1] if r.returncode == 0 else "?"


if __name__ == "__main__":
    raise SystemExit(main())
