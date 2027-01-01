# SPDX-License-Identifier: CC0-1.0
"""Train an Ojas decision model (gate + label packs in one model) with MLX. Workstream C.

    PYTHONPATH=src python scripts/train/train_gate.py --data data/v1 --size nano
    PYTHONPATH=src python scripts/train/train_gate.py --data data/v1 --size mini --resume

Full fine-tune of SmolLM2-135M-Instruct (nano) or SmolLM2-360M-Instruct (mini). Loss: cross-entropy
over each row's option scores (summed continuation log-probs, the engine's scoring), one-hot on the
answer, uniform over the options for "Ambiguous Input". Validation option-NLL every N updates with
early stopping; the best weights are kept. Then, on val only: per-task temperature scaling and an
abstain-threshold sweep; the model directory is written with ojas.json, LICENSE and NOTICE; and
the saved model is re-loaded through ojas.engine.Engine to prove serving scores equal training
scores. Resumable: a checkpoint (weights, optimizer, data position) is written every
--ckpt-every updates and at every eval. See docs/TRAINING.md.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import tcalib
import tdata
import tsave

SIZES = {
    "nano": ("ojas-gate-nano", "HuggingFaceTB/SmolLM2-135M-Instruct"),
    "mini": ("ojas-gate-mini", "HuggingFaceTB/SmolLM2-360M-Instruct"),
}
PACKS = ["change-type", "risk-level"]


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", required=True, help="dir with train.jsonl and val.jsonl")
    ap.add_argument("--size", choices=sorted(SIZES), default="nano")
    ap.add_argument("--base", help="override the base model (HF id or local dir)")
    ap.add_argument("--name", help="override the model name (default ojas-gate-<size>)")
    ap.add_argument("--out", help="model dir (default <repo>/models/<name>)")
    ap.add_argument("--work", help="checkpoints/logs dir (default <repo>/models/.runs/<name>)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="training dtype (float32 on the T4: no bf16 there)")
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1, help="cosine floor as lr fraction")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch", type=int, default=8, help="max rows per micro-batch")
    ap.add_argument("--max-batch-tokens", type=int, default=4096,
                    help="max padded prompt tokens per micro-batch (rows x longest)")
    ap.add_argument("--accum", type=int, default=2, help="micro-batches per optimizer update")
    ap.add_argument("--warmup", type=int, default=100, help="warmup updates (linear)")
    ap.add_argument("--clip", type=float, default=1.0, help="global grad-norm clip (0 = off)")
    ap.add_argument("--eval-every", type=int, default=400, help="updates between val evals")
    ap.add_argument("--patience", type=int, default=5, help="evals without improvement to stop")
    ap.add_argument("--select-by", choices=["nll", "acc"], default="nll",
                    help="metric for best checkpoint and early stopping (val loss or val accuracy)")
    ap.add_argument("--min-delta", type=float, default=1e-3)
    ap.add_argument("--ckpt-every", type=int, default=200, help="updates between checkpoints")
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--max-input-tokens", type=int, default=512,
                    help="engine input guard on the caller's text (docs/INPUT_SIZE.md)")
    ap.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=True,
                    help="recompute each layer in backward (less memory, ~1.3x compute)")
    ap.add_argument("--cache-limit-gb", type=float, default=0.0,
                    help="cap MLX's freed-buffer cache (0 = MLX default); 0.5 on an 8 GB Mac")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target-acc", type=float, default=0.92,
                    help="answered-accuracy target for the gate threshold")
    ap.add_argument("--pack-target-acc", type=float, default=0.92)
    ap.add_argument("--select-metric", default="accuracy_answered",
                    choices=["accuracy_answered", "accuracy_answered_strict"])
    ap.add_argument("--temp-min-n", type=int, default=20,
                    help="clear val items a task needs for its own temperature")
    ap.add_argument("--max-updates", type=int, default=0, help="stop after N updates (0 = off)")
    ap.add_argument("--limit-train", type=int, default=0, help="use the first N train rows")
    ap.add_argument("--resume", action="store_true", help="continue from <work>/ckpt")
    ap.add_argument("--stage", choices=["all", "train", "finalize"], default="all")
    ap.add_argument("--verify-n", type=int, default=16, help="val rows re-scored via the Engine")
    ap.add_argument("--engine-tol", type=float, default=1e-2,
                    help="max |engine - training| score difference (Mac MLX: ~4e-5; the CUDA box: ~2e-2)")
    return ap.parse_args(argv)


# --- setup -----------------------------------------------------------------------------------
def resolve_paths(a):
    name, base = SIZES[a.size]
    a.name = a.name or name
    a.base = a.base or base
    a.out = Path(a.out or ROOT / "models" / a.name)
    a.work = Path(a.work or ROOT / "models" / ".runs" / a.name)
    a.data = Path(a.data)
    return a


def base_dir(base: str) -> Path:
    p = Path(base).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(base))


def load_model(a):
    import mlx.core as mx
    import tscore
    from mlx_lm import load

    model, tok = load(str(base_dir(a.base)))
    hf = getattr(tok, "_tokenizer", None)
    if hf is not None and hasattr(hf, "model_max_length"):
        hf.model_max_length = 10**9
    model.set_dtype(getattr(mx, a.dtype))
    tscore.check_model(model)
    return model, tok


def encode_split(a, path: Path, tok, limit: int = 0) -> list:
    """Encode a split once; cached in the work dir keyed by file hash + settings."""
    sha = tdata.file_sha256(path)
    key = f"{path.stem}-{sha[:16]}-{a.max_input_tokens}-{Path(str(a.base)).name}.json"
    cache = a.work / "enc" / key
    if cache.is_file():
        rows = [tdata.Encoded(**d) for d in json.loads(cache.read_text())]
    else:
        encode = lambda t: list(tok.encode(t))
        t0 = time.time()
        rows = [tdata.encode_row(r, encode, tok, a.max_input_tokens) for r in tdata.read_jsonl(path)]
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text(json.dumps([r.to_dict() for r in rows]))
        tmp.replace(cache)
        log(f"encoded {path.name}: {len(rows)} rows in {time.time() - t0:.1f}s")
    return rows[:limit] if limit else rows


# --- eval --------------------------------------------------------------------------------------
def score_rows(model, rows, pad_id, batch=16, max_tokens=8192) -> list[list[float]]:
    import tscore

    lengths = [r.length for r in rows]
    order = sorted(range(len(rows)), key=lambda i: lengths[i])
    out: list = [None] * len(rows)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and j - i < batch and lengths[order[j]] * (j - i + 1) <= max_tokens:
            j += 1
        chunk = order[i:j]
        for k, s in zip(chunk, tscore.row_scores(model, tscore.Batch([rows[c] for c in chunk], pad_id))):
            out[k] = s
        i = j
    return out


def evaluate(model, rows, pad_id, batch) -> dict:
    """Option NLL (CE vs target) overall and per task, plus clear-item accuracy."""
    scores = score_rows(model, rows, pad_id, batch)
    tot, acc_n, acc_ok, per = 0.0, 0, 0, {}
    for r, s in zip(rows, scores):
        p = tcalib.softmax_t(s)
        ce = -sum(t * math.log(max(q, 1e-12)) for t, q in zip(r.target, p))
        tot += ce
        d = per.setdefault(r.task, {"n": 0, "nll": 0.0, "clear": 0, "correct": 0})
        d["n"] += 1
        d["nll"] += ce
        if r.gold in r.options:
            ok = r.options[max(range(len(p)), key=p.__getitem__)] == r.gold
            acc_n += 1
            acc_ok += ok
            d["clear"] += 1
            d["correct"] += ok
    for d in per.values():
        d["nll"] = round(d["nll"] / d["n"], 5)
        d["acc"] = round(d["correct"] / d["clear"], 4) if d["clear"] else None
    return {
        "nll": tot / max(1, len(rows)),
        "acc": acc_ok / acc_n if acc_n else None,
        "tasks": per,
        "scores": scores,
    }


# --- checkpoints -------------------------------------------------------------------------------
def save_weights(model, path: Path) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.safetensors")
    mx.save_safetensors(str(tmp), dict(tree_flatten(model.parameters())), metadata={"format": "mlx"})
    tmp.replace(path)


def save_ckpt(a, model, opt, state: dict) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    tmp = a.work / "ckpt.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    mx.save_safetensors(str(tmp / "weights.safetensors"), dict(tree_flatten(model.parameters())))
    mx.save_safetensors(str(tmp / "optimizer.safetensors"), dict(tree_flatten(opt.state)))
    (tmp / "state.json").write_text(json.dumps(state, indent=1))
    final = a.work / "ckpt"
    old = a.work / "ckpt.old"
    if final.exists():
        if old.exists():
            shutil.rmtree(old)
        final.rename(old)
    tmp.rename(final)
    if old.exists():
        shutil.rmtree(old)


def load_ckpt(a, model, opt) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_unflatten

    ck = a.work / "ckpt"
    if not (ck / "state.json").is_file():
        ck = a.work / "ckpt.old"  # interrupted between the two renames
    model.load_weights(str(ck / "weights.safetensors"))
    opt.state = tree_unflatten(list(mx.load(str(ck / "optimizer.safetensors")).items()))
    return json.loads((ck / "state.json").read_text())


# --- training ----------------------------------------------------------------------------------
def train(a) -> dict:
    import mlx.core as mx
    import mlx.optimizers as optim
    import tscore
    from mlx import nn
    from mlx.utils import tree_flatten, tree_map

    mx.random.seed(a.seed)
    if a.cache_limit_gb:
        mx.set_cache_limit(int(a.cache_limit_gb * 1e9))
    model, tok = load_model(a)
    pad_id = tok.eos_token_id or 0
    train_rows = encode_split(a, a.data / "train.jsonl", tok, a.limit_train)
    val_rows = encode_split(a, a.data / "val.jsonl", tok)
    lengths = [r.length for r in train_rows]
    per_epoch = math.ceil(
        len(tdata.make_batches(lengths, a.batch, a.seed, 0, a.max_batch_tokens)) / a.accum
    )
    total = max(1, int(per_epoch * a.epochs))
    if a.max_updates:
        total = min(total, a.max_updates)
    warm = min(a.warmup, max(1, total // 10))
    sched = optim.join_schedules(
        [
            optim.linear_schedule(a.lr * 0.01, a.lr, warm),
            optim.cosine_decay(a.lr, max(1, total - warm), a.lr * a.min_lr_ratio),
        ],
        [warm],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=a.weight_decay)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    log(f"{a.name}: base {a.base}, {n_params / 1e6:.1f}M params, {a.dtype}; train {len(train_rows)} "
        f"rows, val {len(val_rows)}; {per_epoch} updates/epoch, {total} updates total, warmup {warm}")

    state = {"update": 0, "epoch": 0, "micro": 0, "best_nll": None, "best_update": None,
             "bad_evals": 0, "stopped": None, "history": [], "train_tokens": 0, "train_rows": 0,
             "elapsed_s": 0.0}
    if a.resume and ((a.work / "ckpt").exists() or (a.work / "ckpt.old").exists()):
        state = load_ckpt(a, model, opt)
        if state["stopped"] in ("epochs", "max_updates") and state["update"] < total:
            state["stopped"] = None  # asked for more updates than the finished run had
        log(f"resumed at update {state['update']} (epoch {state['epoch']}, micro {state['micro']})")
    a.work.mkdir(parents=True, exist_ok=True)
    (a.work / "args.json").write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1))
    logf = open(a.work / "train_log.jsonl", "a")  # noqa: SIM115  (closed after the loop)

    loss_grad = nn.value_and_grad(
        model, lambda m, b: tscore.batch_loss(m, b, checkpoint=a.grad_checkpoint)
    )

    def do_eval(tag):
        ev = evaluate(model, val_rows, pad_id, a.eval_batch)
        rec = {"update": state["update"], "epoch": state["epoch"], "val_nll": round(ev["nll"], 5),
               "val_acc": ev["acc"], "tasks": ev["tasks"], "tag": tag,
               "lr": float(sched(mx.array(state["update"]))), "elapsed_s": round(state["elapsed_s"], 1)}
        state["history"].append({k: rec[k] for k in ("update", "val_nll", "val_acc")})
        if getattr(a, "select_by", "nll") == "acc":
            best_acc = state.get("best_acc")
            improved = best_acc is None or ev["acc"] > best_acc + a.min_delta
        else:
            improved = state["best_nll"] is None or ev["nll"] < state["best_nll"] - a.min_delta
        if improved:
            state["best_nll"], state["best_update"], state["bad_evals"] = ev["nll"], state["update"], 0
            state["best_acc"] = ev["acc"]
            save_weights(model, a.work / "best" / "weights.safetensors")
        else:
            state["bad_evals"] += 1
        rec["best"] = improved
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        mark = "*best*" if improved else f"(no gain {state['bad_evals']}/{a.patience})"
        log(f"eval u{state['update']} val_nll {ev['nll']:.4f} acc {ev['acc']} {mark}")
        return improved

    if state["update"] == 0 and not state["history"]:
        do_eval("start")
    acc_grads, acc_rows, acc_loss, acc_tok = None, 0, 0.0, 0
    t_last = time.time()
    done = state["stopped"] is not None
    while not done:
        batches = tdata.make_batches(lengths, a.batch, a.seed, state["epoch"], a.max_batch_tokens)
        while state["micro"] < len(batches):
            idx = batches[state["micro"]]
            b = tscore.Batch([train_rows[i] for i in idx], pad_id)
            loss, grads = loss_grad(model, b)
            w = len(idx)
            if acc_grads is None:
                acc_grads = tree_map(lambda g, w=w: g * w, grads)
            else:
                acc_grads = tree_map(lambda x, g, w=w: x + g * w, acc_grads, grads)
            acc_rows += w
            acc_loss += float(loss.item()) * w
            acc_tok += b.tokens
            mx.eval(acc_grads)
            state["micro"] += 1
            last_micro = state["micro"] == len(batches)
            if acc_rows and (state["micro"] % a.accum == 0 or last_micro):
                g = tree_map(lambda x, n=acc_rows: x / n, acc_grads)
                if a.clip:
                    g, gnorm = optim.clip_grad_norm(g, a.clip)
                else:
                    gnorm = mx.array(0.0)
                opt.update(model, g)
                mx.eval(model.parameters(), opt.state)
                state["update"] += 1
                now = time.time()
                dt = now - t_last
                t_last = now
                state["elapsed_s"] += dt
                state["train_rows"] += acc_rows
                state["train_tokens"] += acc_tok
                rec = {"update": state["update"], "epoch": state["epoch"],
                       "loss": round(acc_loss / acc_rows, 5), "rows": acc_rows, "tokens": acc_tok,
                       "gnorm": round(float(gnorm.item()), 4), "s": round(dt, 3),
                       "peak_gb": round(mx.get_peak_memory() / 1e9, 3)}
                logf.write(json.dumps(rec) + "\n")
                if state["update"] % 10 == 0 or state["update"] <= 3:
                    log(f"u{state['update']}/{total} ep{state['epoch']} loss {rec['loss']:.4f} "
                        f"gnorm {rec['gnorm']:.2f} {dt:.2f}s/update {acc_tok / dt:.0f} tok/s "
                        f"peak {rec['peak_gb']:.2f} GB")
                acc_grads, acc_rows, acc_loss, acc_tok = None, 0, 0.0, 0
                evald = False
                if state["update"] % a.eval_every == 0 or state["update"] >= total:
                    do_eval("periodic")
                    evald = True
                    if state["bad_evals"] >= a.patience:
                        state["stopped"] = "early_stop"
                if state["update"] >= total and not state["stopped"]:
                    state["stopped"] = "max_updates" if a.max_updates and total == a.max_updates else "epochs"
                if evald or state["update"] % a.ckpt_every == 0 or state["stopped"]:
                    save_ckpt(a, model, opt, state)
                if state["stopped"]:
                    break
        if state["stopped"]:
            break
        state["epoch"] += 1
        state["micro"] = 0
    save_ckpt(a, model, opt, state)
    logf.close()
    log(f"training stopped ({state['stopped']}) at update {state['update']}; best val_nll "
        f"{state['best_nll']:.4f} at update {state['best_update']}; peak "
        f"{mx.get_peak_memory() / 1e9:.2f} GB; {state['elapsed_s']:.0f}s in updates")
    return state


# --- finalize: calibrate, threshold, save, verify ----------------------------------------------
def finalize(a) -> dict:
    import mlx.core as mx

    model, tok = load_model(a)
    best = a.work / "best" / "weights.safetensors"
    model.load_weights(str(best))
    # Calibrate and save in float32 whatever the training dtype: the engine serves float32.
    model.set_dtype(mx.float32)
    state = json.loads((a.work / "ckpt" / "state.json").read_text())
    pad_id = tok.eos_token_id or 0
    val_rows = encode_split(a, a.data / "val.jsonl", tok)
    scores = score_rows(model, val_rows, pad_id, a.eval_batch)
    items = [{"id": r.id, "task": r.task, "options": r.options, "gold": r.gold, "scores": s}
             for r, s in zip(val_rows, scores)]
    temps, tinfo = tcalib.fit_temperatures(items, a.temp_min_n)
    thr_raw, thr_cal, tables, summary = {}, {}, {}, {}
    for task in sorted({it["task"] for it in items}):
        ti = [it for it in items if it["task"] == task]
        target = a.target_acc if task == "gate" else a.pack_target_acc
        cov = tcalib.MIN_COVERAGE if task == "label" else 0.0
        raw = tcalib.pick_threshold(tcalib.to_preds(ti, None), target, a.select_metric, min_coverage=cov)
        cal = tcalib.pick_threshold(tcalib.to_preds(ti, temps), target, a.select_metric, min_coverage=cov)
        if raw["threshold"] is not None:
            thr_raw[task] = raw["threshold"]
        if cal["threshold"] is not None:
            thr_cal[task] = cal["threshold"]
        tables[task] = {"raw": raw["table"], "calibrated": cal["table"]}
        summary[task] = {"target": target, "met_raw": raw["met"], "met_calibrated": cal["met"],
                         "at_threshold_raw": raw["row"], "at_threshold_calibrated": cal["row"]}
    # ECE on clear val items, before and after temperature.
    from ojas.eval import metrics as M

    for task, summ in summary.items():
        ti = [it for it in items if it["task"] == task]
        summ["ece_raw"] = M.ece(tcalib.to_preds(ti, None))
        summ["ece_calibrated"] = M.ece(tcalib.to_preds(ti, temps))
        summ["temperature"] = tinfo[task]

    # Write the model dir: base config/tokenizer, best weights, ojas.json, licences.
    out = a.out
    if out.exists():
        shutil.rmtree(out)
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tsave.copy_base_files(base_dir(a.base), tmp)
    save_weights(model, tmp / "model.safetensors")
    tsave.write_licences(tmp, a.name, a.base)
    hist = state.get("history", [])
    hp = {k: getattr(a, k) for k in ("lr", "min_lr_ratio", "weight_decay", "epochs", "batch",
                                      "max_batch_tokens", "accum", "warmup", "clip", "eval_every",
                                      "patience", "seed", "dtype", "grad_checkpoint",
                                      "max_input_tokens", "select_metric")}
    trained_on = {
        "data": str(a.data),
        "train": {"rows": len(tdata.read_jsonl(a.data / "train.jsonl")),
                  "sha256": tdata.file_sha256(a.data / "train.jsonl"),
                  "limit": a.limit_train or None},
        "val": {"rows": len(val_rows), "sha256": tdata.file_sha256(a.data / "val.jsonl")},
        "updates": state["update"], "best_update": state["best_update"],
        "stopped": state["stopped"], "rows_seen": state["train_rows"],
        "tokens_seen": state["train_tokens"],
    }
    metrics = {
        "val_nll_best": round(state["best_nll"], 5),
        "val_nll_start": hist[0]["val_nll"] if hist else None,
        "val_acc_best": next((h["val_acc"] for h in hist if h["update"] == state["best_update"]), None),
        "per_task": summary,
        "note": "val only; test is for workstream D's eval and was never read here",
    }
    cfg = tsave.build_ojas_json(
        name=a.name, base=a.base, threshold=thr_raw, threshold_calibrated=thr_cal,
        temperature=temps, packs=PACKS, trained_on=trained_on, metrics=metrics,
        max_input_tokens=a.max_input_tokens, hyperparameters=hp,
    )
    errs = tsave.validate_ojas_json(cfg)
    if errs:
        raise SystemExit(f"ojas.json invalid: {errs}")
    (tmp / "ojas.json").write_text(json.dumps(cfg, indent=1))
    (tmp / "calibration.json").write_text(json.dumps(
        {"temperature": tinfo, "tables": tables, "summary": summary}, indent=1))
    shutil.copy2(a.work / "train_log.jsonl", tmp / "train_log.jsonl")
    tmp.rename(out)
    log(f"wrote {out}")

    # Serving check: the saved dir through the real Engine must give the training-time scores.
    del model
    mx.clear_cache()
    from ojas.engine import Engine

    eng = Engine(str(out), backend="mlx", warmup=False)
    # Compare raw scores: the engine divides by the fitted per-task temperature at serving time
    # (ojas.json "temperature"), which training scores do not include.
    eng.temperature = {}
    rows = tdata.read_jsonl(a.data / "val.jsonl")[: a.verify_n]
    maxdiff = 0.0
    for r, s in zip(rows, scores):
        es = eng.score(r["text"], r["options"], tdata.pack_of(r["task"]))
        maxdiff = max(maxdiff, max(abs(x - y) for x, y in zip(es, s)))
    cfg["metrics"]["engine_score_maxdiff"] = maxdiff
    (out / "ojas.json").write_text(json.dumps(cfg, indent=1))
    log(f"engine check on {len(rows)} val rows: max |engine - training| score diff {maxdiff:.2e}")
    if maxdiff > a.engine_tol:
        raise SystemExit(f"engine scores differ from training scores by {maxdiff}")
    for task, s in summary.items():
        r = s["at_threshold_raw"] or {}
        log(f"{task}: T={temps.get(task)} thr_raw={thr_raw.get(task)} thr_cal={thr_cal.get(task)} "
            f"met={s['met_raw']} acc_ans={r.get('accuracy_answered')} cov={r.get('coverage')} "
            f"ece {s['ece_raw']} -> {s['ece_calibrated']}")
    return cfg


def main(argv=None):
    if os.environ.get("OJAS_LEGACY_TRAINER") != "1":
        raise SystemExit(
            "train_gate.py trained v1 to v1.2.1 and is kept only to reproduce them. From v1.3 every "
            "Ojas model is trained with Soup: see scripts/soup/README.md. To reproduce an old release, "
            "set OJAS_LEGACY_TRAINER=1.")
    a = resolve_paths(parse_args(argv))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if a.stage in ("all", "train"):
        train(a)
    if a.stage in ("all", "finalize"):
        finalize(a)


if __name__ == "__main__":
    main()
