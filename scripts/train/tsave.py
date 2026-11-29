# SPDX-License-Identifier: CC0-1.0
"""ojas.json, licence files and the model directory layout (workstream C). Pure Python.

A trained model directory is what `mlx_lm.load` reads (config.json, tokenizer files,
model.safetensors) plus:
- ojas.json: the contract fields {"name", "base", "threshold", "packs", "trained_on", "license"}
  and the extras below;
- LICENSE (Apache-2.0, the SmolLM2 base model's licence) and NOTICE (what was changed);
- calibration.json: the full val risk-coverage tables behind the thresholds.

ojas.json "threshold" is keyed by task ({"gate": t, "change-type": t, "risk-level": t}, the form
ojas.engine.Engine already reads) and is tuned on RAW option scores, i.e. what the engine does
today. "temperature" ({task: T}) and "threshold_calibrated" are for an engine that divides scores
by T before the softmax; until it does, they are informational (see docs/TRAINING.md).
"""

from __future__ import annotations

import datetime as _dt
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
APACHE = HERE / "licenses" / "Apache-2.0.txt"
FORMAT = 1
REQUIRED = {
    "name": str,
    "base": str,
    "threshold": dict,
    "packs": list,
    "trained_on": dict,
    "license": str,
    "temperature": dict,
    "metrics": dict,
}
BASE_FILES = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)

NOTICE = """\
{name}
Copyright 2024 Hugging Face (SmolLM2 base model)

This model is a modified version of {base} (Apache License 2.0, see LICENSE).
Modifications: all weights were fine-tuned by the Ojas project ({date}) to score fixed answer
options (yes/no, and the change-type and risk-level label packs) for the Ojas decision engine.
The training code, training data and ojas.json are dedicated to the public domain under CC0-1.0;
the model weights, as a derivative of SmolLM2, remain under the Apache License 2.0.
"""


def build_ojas_json(
    *,
    name: str,
    base: str,
    threshold: dict,
    threshold_calibrated: dict,
    temperature: dict,
    packs: list,
    trained_on: dict,
    metrics: dict,
    max_input_tokens: int,
    hyperparameters: dict,
) -> dict:
    return {
        "format": FORMAT,
        "name": name,
        "base": base,
        "threshold": {k: float(v) for k, v in threshold.items()},
        "threshold_calibrated": {k: float(v) for k, v in threshold_calibrated.items()},
        "temperature": {k: float(v) for k, v in temperature.items()},
        "scoring": "sum",
        "max_input_tokens": int(max_input_tokens),
        "packs": list(packs),
        "trained_on": trained_on,
        "license": "Apache-2.0",
        "license_note": (
            "Weights derive from the Apache-2.0 SmolLM2 base model (LICENSE, NOTICE); Ojas code, "
            "data and this file are CC0-1.0."
        ),
        "metrics": metrics,
        "hyperparameters": hyperparameters,
        "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "trainer": "scripts/train/train_gate.py",
    }


def validate_ojas_json(d: dict) -> list[str]:
    """Problems with an ojas.json dict (empty list = valid)."""
    errs = []
    for k, typ in REQUIRED.items():
        if k not in d:
            errs.append(f"missing {k!r}")
        elif not isinstance(d[k], typ):
            errs.append(f"{k!r} should be {typ.__name__}, got {type(d[k]).__name__}")
    if errs:
        return errs
    keys = {"gate", "label", *d["packs"]}  # "label" = caller-supplied labels
    for field in ("threshold", "threshold_calibrated"):
        for k, v in d.get(field, {}).items():
            if k not in keys:
                errs.append(f"{field} key {k!r} is not the gate or a listed pack")
            if not isinstance(v, (int, float)) or not 0.0 <= v <= 1.0:
                errs.append(f"{field}[{k!r}] = {v!r} is not in [0, 1]")
    for k, v in d["temperature"].items():
        if k not in keys:
            errs.append(f"temperature key {k!r} is not the gate or a listed pack")
        if not isinstance(v, (int, float)) or v <= 0:
            errs.append(f"temperature[{k!r}] = {v!r} must be > 0")
    if "gate" not in d["threshold"]:
        errs.append("threshold has no 'gate' entry")
    if d.get("scoring", "sum") not in ("auto", "sum", "mean"):
        errs.append(f"scoring {d.get('scoring')!r} invalid")
    mit = d.get("max_input_tokens")
    if mit is not None and (not isinstance(mit, int) or mit < 32):
        errs.append(f"max_input_tokens {mit!r} invalid")
    for k in ("train", "val"):
        if k not in d["trained_on"]:
            errs.append(f"trained_on has no {k!r}")
    return errs


def copy_base_files(src: Path, dst: Path) -> list[str]:
    """Copy the base model's config and tokenizer files (not its weights) into dst."""
    dst.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in BASE_FILES:
        if (src / f).is_file():
            shutil.copy2(src / f, dst / f)
            copied.append(f)
    if "config.json" not in copied or "tokenizer.json" not in copied:
        raise FileNotFoundError(f"{src} lacks config.json or tokenizer.json")
    return copied


def write_licences(dst: Path, name: str, base: str) -> None:
    shutil.copy2(APACHE, dst / "LICENSE")
    date = _dt.datetime.now(_dt.timezone.utc).date().isoformat()
    (dst / "NOTICE").write_text(NOTICE.format(name=name, base=base, date=date))
