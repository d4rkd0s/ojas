# SPDX-License-Identifier: CC0-1.0
"""Backend selection and model lookup (v0.1 contract, docs/V01_CONTRACT.md).

Nothing here imports MLX or llama.cpp at module import; `load` imports the chosen backend lazily.

Model lookup order (`resolve_model`):
1. an explicit path (a model directory, or a `.gguf` file for llama.cpp);
2. `$OJAS_MODEL` (used when no model is given; a path or a name);
3. `$OJAS_HOME/models/<name>` (default `~/.cache/ojas/models/<name>`);
4. the repo's `models/<name>`;
5. for a released name (`ojas-gate-mini`), download the files the backend needs into
   `$OJAS_HOME/models` (ojas.download); a held name (`ojas-gate-nano`) gets a clear error;
6. development only: a Hugging Face repo id (`org/name`).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "ojas-gate-mini"
BACKENDS = ("auto", "mlx", "llamacpp")
REPO_MODELS = Path(__file__).resolve().parents[3] / "models"


@dataclass
class ModelRef:
    """Where a model was found. `path` is a local dir/file, or an HF repo id when `source=='hf'`."""

    name: str
    path: str
    source: str  # "path" | "env" | "ojas_home" | "repo" | "download" | "hf"
    config: dict = field(default_factory=dict)  # ojas.json, if present


def ojas_home() -> Path:
    return Path(os.environ.get("OJAS_HOME") or Path.home() / ".cache" / "ojas")


def read_config(path: str | Path) -> dict:
    p = Path(path)
    cfg = (p if p.is_dir() else p.parent) / "ojas.json"
    try:
        return json.loads(cfg.read_text()) if cfg.is_file() else {}
    except (OSError, ValueError) as e:
        warnings.warn(f"ignoring unreadable {cfg}: {e}")
        return {}


def _local(name: str, path: Path, source: str) -> ModelRef:
    cfg = read_config(path)
    return ModelRef(name=cfg.get("name") or name, path=str(path), source=source, config=cfg)


def _wanted(backend: str | None, quant: str | None) -> tuple[str, str]:
    """(backend, quant) whose files a name lookup must find: 'auto' becomes this machine's."""
    b = backend or "auto"
    if b == "auto":
        b = auto_backend()
    q = quant
    if b == "llamacpp" and not q:
        from ojas.backends.llamacpp_backend import default_quant

        q = default_quant()
    return b, q or "Q8_0"


def resolve_model(model: str | Path | None = None, *, allow_fallback: bool = True,
                  backend: str | None = None, quant: str | None = None) -> ModelRef:
    """Find a model by the contract's lookup order. Raises FileNotFoundError when nothing fits.

    allow_fallback: may download a released model that is not installed (False: local only).
    backend/quant: which files a released name needs (default: this machine's backend).
    """
    source = "path"
    if model is None:
        env = os.environ.get("OJAS_MODEL")
        model, source = (env, "env") if env else (DEFAULT_MODEL, "name")
    p = Path(str(model)).expanduser()
    if p.exists():
        return _local(
            p.stem if p.is_file() else p.name, p.resolve(), source if source == "env" else "path"
        )
    name = str(model)
    looks_like_name = "/" not in name and "\\" not in name and not name.startswith(".")
    if looks_like_name:
        from ojas import download as D

        entry = D.model_entry(name)
        home = ojas_home() / "models"
        for root, src in ((home, "ojas_home"), (REPO_MODELS, "repo")):
            cand = root / name
            if not cand.exists():
                continue
            if entry is None or entry.get("status") != "released":
                return _local(name, cand, src)
            b, q = _wanted(backend, quant)
            if not D.missing(name, b, q, root):
                return _local(name, cand, src)
            if root == home and allow_fallback:
                break  # partly installed in $OJAS_HOME: complete it below
        if entry is not None and entry.get("status") != "released":
            raise D.ModelHeld(D.held_message(name, entry))
        if entry is not None and allow_fallback:
            b, q = _wanted(backend, quant)
            path = D.ensure(name, b, q, home)
            return _local(name, path, "download")
        raise FileNotFoundError(
            f"model '{name}' not found: tried {home / name} and {REPO_MODELS / name}"
        )
    if name.count("/") == 1 and not name.startswith(("/", ".", "~")):
        return ModelRef(name=name.split("/")[1], path=name, source="hf")  # dev: HF repo id
    raise FileNotFoundError(f"model path '{name}' does not exist")


def auto_backend() -> str:
    """MLX on Apple Silicon (when installed), llama.cpp everywhere else."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            import mlx.core  # noqa: F401

            return "mlx"
        except ImportError:
            pass
    return "llamacpp"


def load(model_dir: str | Path, backend: str = "auto"):
    """Load a model directory (or HF repo id / .gguf file) with the named backend -> Backend.

    Each backend module exposes `load(model_dir) -> Backend`. The llama.cpp module receives the
    model directory (it picks the GGUF beside it) or a `.gguf` file path.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    if backend == "auto":
        backend = auto_backend()
    if backend == "mlx":
        from ojas.backends import mlx_backend

        return mlx_backend.load(model_dir)
    from ojas.backends import llamacpp_backend  # workstream F

    return llamacpp_backend.load(model_dir)
