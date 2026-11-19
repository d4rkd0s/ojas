# SPDX-License-Identifier: CC0-1.0
"""Small helpers shared by the dataset pipeline: resumable JSONL and run logging."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

DATA = Path(os.environ.get("OJAS_DATA", Path.home() / "ojas-data"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # a line cut by a power-off; it will be regenerated
    return rows


def done_ids(path: Path, key: str) -> set[str]:
    return {r[key] for r in read_jsonl(path) if key in r}


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def log(*a) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def gpu_budget(model_dir: str, want_util: float, want_kv_gb: float) -> tuple[float, float]:
    """Fit vLLM into whatever the shared T4 has free right now (other workers use it too).

    Returns (gpu_memory_utilization, kv_cache_gb). want_util <= 0 means automatic.
    """
    import subprocess

    # nvidia-smi, not torch: initialising CUDA here would pin ~300 MB in this parent process.
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,memory.total",
                                   "--format=csv,noheader,nounits"], text=True).split(",")
    gib = 2**30
    free, total = float(out[0]) * 2**20, float(out[1]) * 2**20
    weights = sum(p.stat().st_size for p in Path(model_dir).expanduser().glob("*.safetensors")) / gib
    util = want_util if want_util > 0 else min(0.75, (free / gib - 1.2) / (total / gib))
    kv = want_kv_gb if want_kv_gb > 0 else util * total / gib - weights - 1.6
    log(f"gpu budget: free {free / gib:.1f}/{total / gib:.1f} GiB, weights {weights:.1f}, util {util:.2f}, kv {kv:.1f} GiB")
    if kv < 1.0:
        raise SystemExit("not enough free GPU memory for a useful KV cache; retry later")
    return util, kv
