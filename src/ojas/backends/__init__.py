# SPDX-License-Identifier: CC0-1.0
"""Backend selection and model lookup (v0.1 contract, docs/V01_CONTRACT.md).

Nothing here imports MLX or llama.cpp at module import; `load` imports the chosen backend lazily.

Model lookup order (`resolve_model`):
1. an explicit path (a model directory, or a `.gguf` file for llama.cpp);
2. `$OJAS_MODEL` (used when no model is given);
3. `$OJAS_HOME/models/<name>` (default `~/.cache/ojas/models/<name>`);
4. the repo's `models/<name>`;
5. development only: a Hugging Face repo id (`org/name`), or, for the two release names, the base
   instruct model they are trained from (until workstream C ships trained weights).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_MODEL = "ojas-gate-nano"
# Release name -> base model, used only while no trained model is installed (development).
BASE_MODELS = {
    "ojas-gate-nano": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "ojas-gate-mini": "HuggingFaceTB/SmolLM2-360M-Instruct",
}
BACKENDS = ("auto", "mlx", "llamacpp")
REPO_MODELS = Path(__file__).resolve().parents[3] / "models"


@dataclass
class ModelRef:
    """Where a model was found. `path` is a local dir/file, or an HF repo id when `source=='hf'`."""

    name: str
    path: str
    source: str  # "path" | "env" | "ojas_home" | "repo" | "hf" | "base-fallback"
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


def resolve_model(model: str | Path | None = None, *, allow_fallback: bool = True) -> ModelRef:
    """Find a model by the contract's lookup order. Raises FileNotFoundError when nothing fits."""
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
        for root, src in ((ojas_home() / "models", "ojas_home"), (REPO_MODELS, "repo")):
            cand = root / name
            if cand.exists():
                return _local(name, cand, src)
        if allow_fallback and name in BASE_MODELS:
            warnings.warn(
                f"no trained model '{name}' installed; using base model {BASE_MODELS[name]} "
                "(development fallback, accuracy near chance)",
                stacklevel=3,
            )
            return ModelRef(name=name, path=BASE_MODELS[name], source="base-fallback")
        raise FileNotFoundError(
            f"model '{name}' not found: tried {ojas_home() / 'models' / name} and {REPO_MODELS / name}"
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
