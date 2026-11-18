# SPDX-License-Identifier: CC0-1.0
"""Eval runner (workstream D): gold JSONL x models -> predictions -> metrics.

Gold rows follow the contract data schema (docs/V01_CONTRACT.md, "Data"):
`{"id", "task", "text", "options", "answer", "ambiguous", ...}`. Tasks: "gate", a built-in pack
name ("change-type", "risk-level"), or anything else, which is treated as caller-supplied labels.

The runner never writes model answers back as labels. Gold comes only from the gold file.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ojas.eval import metrics as M

PACK_TASKS = ("change-type", "risk-level")
TASK_ORDER = ("gate", "change-type", "risk-level")
REQUIRED = ("id", "task", "text", "options", "answer")


# --- gold ---------------------------------------------------------------------------------------
def load_gold(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            missing = [k for k in REQUIRED if k not in row]
            if missing:
                raise ValueError(f"{path}:{n}: missing fields {missing}")
            amb = bool(row.get("ambiguous")) or row["answer"] == M.AMBIGUOUS
            if not amb and row["answer"] not in row["options"]:
                raise ValueError(f"{path}:{n}: answer {row['answer']!r} not in options")
            row["ambiguous"] = amb
            rows.append(row)
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate ids")
    return rows


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sample(rows: Sequence[dict], per_task: int | None, seed: str = "ojas-eval") -> list[dict]:
    """Deterministic sample of up to `per_task` rows per task (stable across runs and machines)."""
    if not per_task:
        return list(rows)
    out = []
    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        group.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['id']}".encode()).hexdigest())
        out.extend(group[:per_task])
    return out


def task_order(tasks: Iterable[str]) -> list[str]:
    tasks = set(tasks)
    return [t for t in TASK_ORDER if t in tasks] + sorted(tasks - set(TASK_ORDER))


# --- runs ---------------------------------------------------------------------------------------
@dataclass
class RunSpec:
    label: str  # e.g. "nano trained (mlx)"
    model: str  # path, .gguf file, model name, or HF id
    backend: str = "auto"  # "auto" | "mlx" | "llamacpp" | "haiku"
    role: str = "trained"  # "trained" | "base" | "baseline"
    size: str = ""  # "nano" | "mini" | ""
    quant: str = ""  # "Q8_0" / "Q4_0" for GGUF runs
    notes: list[str] = field(default_factory=list)


def parse_run(spec: str) -> RunSpec:
    """`label=...,model=...,backend=mlx,role=base,size=nano,quant=Q8_0` -> RunSpec."""
    kv = {}
    for part in spec.split(","):
        if not part.strip():
            continue
        k, sep, v = part.partition("=")
        if not sep:
            raise ValueError(f"bad --run part {part!r} (want key=value)")
        kv[k.strip()] = v.strip()
    if "model" not in kv:
        raise ValueError("--run needs model=")
    kv.setdefault("label", Path(kv["model"]).name)
    allowed = {"label", "model", "backend", "role", "size", "quant"}
    if set(kv) - allowed:
        raise ValueError(f"unknown --run keys {sorted(set(kv) - allowed)}")
    return RunSpec(**kv)


def discover_runs(sizes: Sequence[str] = ("nano", "mini")) -> tuple[list[RunSpec], list[str]]:
    """Trained models found by the contract lookup (MLX dir + GGUFs beside it), plus base models.

    Returns (runs, notes); notes say what was not found or not runnable here.
    """
    runs: list[RunSpec] = []
    notes: list[str] = []
    bases = {
        "nano": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "mini": "HuggingFaceTB/SmolLM2-360M-Instruct",
    }
    have_mlx = _importable("mlx_lm")
    have_llama = _llamacpp_available()
    for size in sizes:
        name = f"ojas-gate-{size}"
        path = _find_trained(name)
        if path is None:
            notes.append(f"{name}: no trained model installed; trained rows not measured")
        else:
            if have_mlx and (path / "config.json").exists():
                runs.append(RunSpec(f"{size} trained (mlx)", str(path), "mlx", "trained", size))
            for quant in ("Q8_0", "Q4_0"):
                gguf = path / f"{name}-{quant}.gguf"
                if not gguf.exists():
                    notes.append(f"{name}: no {gguf.name}; llama.cpp {quant} tier not measured")
                elif not have_llama:
                    notes.append(f"{name}: llama.cpp backend not available here; {quant} skipped")
                else:
                    runs.append(RunSpec(f"{size} trained (llama.cpp {quant})", str(gguf),
                                        "llamacpp", "trained", size, quant))
        if have_mlx:
            runs.append(RunSpec(f"{size} base zero-shot (mlx)", bases[size], "mlx", "base", size))
        else:
            notes.append(f"{size} base: MLX not installed here; base rows not measured")
    return runs, notes


def _find_trained(name: str) -> Path | None:
    try:
        from ojas.backends import resolve_model
    except ImportError:
        candidates = [Path(os.environ.get("OJAS_HOME", Path.home() / ".cache" / "ojas"))
                      / "models" / name, Path(__file__).resolve().parents[3] / "models" / name]
        return next((c for c in candidates if c.is_dir()), None)
    try:
        ref = resolve_model(name, allow_fallback=False)
    except FileNotFoundError:
        return None
    p = Path(ref.path)
    return p if p.is_dir() else None


def _importable(mod: str) -> bool:
    try:
        __import__(mod)
    except ImportError:
        return False
    return True


def _llamacpp_available() -> bool:
    """llama.cpp backend module (workstream F) and its Python binding both importable."""
    import importlib.util

    try:
        return importlib.util.find_spec("ojas.backends.llamacpp_backend") is not None and (
            importlib.util.find_spec("llama_cpp") is not None)
    except ImportError:  # ojas.backends itself missing
        return False


# --- host ---------------------------------------------------------------------------------------
def host_info() -> dict:
    info = {"system": platform.system(), "machine": platform.machine(), "cpu": platform.processor()}
    try:
        if info["system"] == "Darwin":
            info["cpu"] = _sh(["sysctl", "-n", "machdep.cpu.brand_string"])
        elif Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
            gpu = _sh(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
            if gpu:
                info["gpu"] = gpu.splitlines()[0]
    except (OSError, ValueError):  # host info is best effort
        info.setdefault("cpu", "?")
    info["cpus"] = os.cpu_count()
    return info


def _sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def tier_name(spec: RunSpec, host: dict, kind: str) -> str:
    if spec.backend == "haiku":
        return "API (network)"
    if spec.backend == "llamacpp" or spec.model.endswith(".gguf"):
        return f"llama.cpp {spec.quant or '?'} CPU ({host.get('cpu', '?')})"
    if host.get("system") == "Darwin":
        dev = f"Mac GPU ({host.get('cpu', '?')})"
    else:
        dev = f"CUDA GPU ({host['gpu']})" if host.get("gpu") else f"CPU ({host.get('cpu', '?')})"
    return f"MLX {dev}" + (" [eval shim]" if kind == "shim" else "")


# --- predicting ---------------------------------------------------------------------------------
def predict(engine, row: dict, count=None) -> dict:
    """One gold row through the engine's public decision API -> prediction dict."""
    task, text, options = row["task"], row["text"], list(row["options"])
    if task == "gate":
        d = engine.gate(text)
    elif task in PACK_TASKS:
        if getattr(engine, "accepts_options", False):  # eval shim: pack options from the row
            d = engine.label(text, pack=task, options=options)
        else:
            d = engine.label(text, pack=task)
    else:
        d = engine.label(text, labels=options)
    probs = [float(d.probs[o]) for o in options] if set(d.probs) == set(options) else None
    if probs is None:
        raise ValueError(f"{row['id']}: engine options {list(d.probs)} != gold options {options}")
    return {
        "id": row["id"],
        "task": task,
        "options": options,
        "gold": row["answer"],
        "ambiguous": bool(row.get("ambiguous")),
        "kind": row.get("kind"),
        "probs": probs,
        "threshold": d.threshold,
        "ms": d.ms,
        "tokens": count(text) if count else None,
    }


def run_one(spec: RunSpec, rows: Sequence[dict], engine=None, kind: str = "given",
            progress: Callable[[str], None] | None = None) -> dict:
    """Predict every row with one model. Returns {"spec", "kind", "load_s", "preds"}."""
    from ojas.eval.engines import count_tokens, load_engine

    t0 = time.perf_counter()
    if engine is None:
        if spec.backend == "haiku":
            from ojas.eval.haiku import HaikuEngine

            engine, kind = HaikuEngine(spec.model), "haiku"
        else:
            engine, kind = load_engine(spec.model, spec.backend)
    load_s = time.perf_counter() - t0
    if kind != "haiku":
        engine.gate("ok?")  # warm-up, so the first timed item does not pay kernel setup
    count = None if kind == "haiku" else (lambda t: count_tokens(engine, t))
    preds = []
    for i, row in enumerate(rows, 1):
        preds.append(predict(engine, row, count))
        if progress and (i % 100 == 0 or i == len(rows)):
            progress(f"{spec.label}: {i}/{len(rows)}")
    engine = count = None  # free the model before the next run loads
    gc.collect()
    return {"spec": spec, "kind": kind, "load_s": load_s, "preds": preds}


def thresholds_of(preds: Sequence[dict]) -> float:
    """The threshold the engine itself applied (its ojas.json or default) for these predictions."""
    ts = {p["threshold"] for p in preds if p.get("threshold") is not None}
    if len(ts) > 1:
        raise ValueError(f"mixed thresholds within one task: {sorted(ts)}")
    return ts.pop() if ts else 0.5


def evaluate(runs: Sequence[dict], host: dict) -> list[dict]:
    """Metrics per run per task (+ "all" latency). Haiku runs keep metrics only, no items."""
    results = []
    for r in runs:
        spec, preds = r["spec"], r["preds"]
        per_task = {}
        for task in task_order({p["task"] for p in preds}):
            tp = [p for p in preds if p["task"] == task]
            per_task[task] = M.summarize(tp, thresholds_of(tp))
        results.append({
            "label": spec.label,
            "model": spec.model,
            "backend": spec.backend,
            "role": spec.role,
            "size": spec.size,
            "quant": spec.quant,
            "kind": r["kind"],
            "tier": tier_name(spec, host, r["kind"]),
            "load_s": r["load_s"],
            "latency_all": M.latency(preds),
            "tasks": per_task,
            "notes": spec.notes,
        })
    return results


def baseline_agreement(runs: Sequence[dict]) -> list[dict]:
    """Agreement of each Ojas run with the Haiku-class baseline (if it ran), per task."""
    base = [r for r in runs if r["spec"].backend == "haiku"]
    if not base:
        return []
    hp = base[0]["preds"]
    out = []
    for r in runs:
        if r["spec"].backend == "haiku":
            continue
        for task in task_order({p["task"] for p in r["preds"]}):
            a = [p for p in r["preds"] if p["task"] == task]
            b = [p for p in hp if p["task"] == task]
            out.append({"label": r["spec"].label, "task": task, **M.agreement(a, b)})
    return out


def gold_summary(rows: Sequence[dict], path: str | Path) -> dict:
    tasks = {}
    for t in task_order({r["task"] for r in rows}):
        g = [r for r in rows if r["task"] == t]
        tasks[t] = {"n": len(g), "ambiguous": sum(1 for r in g if r["ambiguous"])}
    agrees = [r["agree"] for r in rows if isinstance(r.get("agree"), (int, float))]
    teachers = [len(r["teachers"]) for r in rows if isinstance(r.get("teachers"), dict)]
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "n": len(rows),
        "tasks": tasks,
        "mean_agree": sum(agrees) / len(agrees) if agrees else None,
        "min_agree": min(agrees) if agrees else None,
        "min_teachers": min(teachers) if teachers else None,
        "with_teachers": len(teachers),
    }
