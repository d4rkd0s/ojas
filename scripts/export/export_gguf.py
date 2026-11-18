# SPDX-License-Identifier: CC0-1.0
"""Export an MLX / Hugging Face model dir to GGUF Q8_0 and Q4_0 with llama.cpp.

    python scripts/export/export_gguf.py MODEL_DIR [--name NAME] [--out DIR] \
        [--llama-cpp ~/ws-f/llama.cpp] [--quants Q8_0 Q4_0]

Steps: convert_hf_to_gguf.py -> <name>-F16.gguf (temporary), then llama-quantize to each quant.
Files land beside the model dir (contract: `<name>-Q8_0.gguf`, `<name>-Q4_0.gguf` next to it)
unless --out is given. Both quants use llama-quantize's default per-tensor rules.
An MLX dir that holds quantized weights must be dequantized first (`mlx_lm.fuse --dequantize`);
this script refuses one rather than producing garbage. Writes `<name>-gguf.json` with SHA-256s.
Run it with a Python that has torch (cpu), transformers and llama.cpp's gguf-py
(scripts/export/box_setup.sh builds that venv as ~/ws-f/.venv-export).

It also writes `<name>-tokenizer.json`: the tokenizer the MLX backend and training actually use
(transformers' AutoTokenizer, the loader mlx_lm calls), serialized. The llama.cpp backend
tokenizes with it, because llama.cpp's built-in tokenizer can disagree (SmolLM2: a blank line
before a digit). `--tokenizer-only` writes just that file for GGUFs exported earlier; it needs
only transformers, not llama.cpp or torch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_name(model: Path, given: str | None) -> str:
    if given:
        return given
    meta = model / "ojas.json"
    if meta.is_file():
        name = json.loads(meta.read_text()).get("name")
        if name:
            return name
    if model.parent.name == "snapshots":  # Hugging Face cache: .../models--Org--Repo/snapshots/<sha>
        return model.parent.parent.name.split("--")[-1].lower()
    return model.name


def check_unquantized(model: Path) -> None:
    cfg = json.loads((model / "config.json").read_text())
    if cfg.get("quantization") or cfg.get("quantization_config"):
        sys.exit(f"{model} holds quantized weights; run `mlx_lm.fuse --dequantize` first")


# Strings whose token ids pin the serving tokenizer's behaviour (recorded in the manifest).
PROBES = ["Q?\n\n2026-11-18 ERROR x", "a\n\n\n7 b\n 3", "<|im_start|>user\nhi<|im_end|>\n"]


def write_tokenizer(model: Path, out: Path, name: str) -> dict:
    """Serialize the training/MLX tokenizer to `<out>/<name>-tokenizer.json`."""
    from transformers import AutoTokenizer
    from transformers import __version__ as tf_version

    tok = AutoTokenizer.from_pretrained(str(model))
    backend = getattr(tok, "backend_tokenizer", None) or getattr(tok, "_tokenizer", None)
    if backend is None or not hasattr(backend, "to_str"):
        sys.exit(f"{model}: tokenizer has no fast (tokenizers) backend to serialize")
    dst = out / f"{name}-tokenizer.json"
    dst.write_text(backend.to_str())
    from tokenizers import Tokenizer

    back = Tokenizer.from_file(str(dst))
    probes = {}
    for p in PROBES:
        want = list(tok.encode(p))
        got = list(back.encode(p, add_special_tokens=True).ids)
        if got != want:
            sys.exit(f"serialized tokenizer disagrees with AutoTokenizer on {p!r}: {got} vs {want}")
        probes[p] = want
    return {"file": dst.name, "bytes": dst.stat().st_size, "sha256": sha256(dst),
            "transformers": tf_version, "probes": probes}


def run(cmd: list[str], log) -> None:
    print("+", " ".join(cmd), file=log, flush=True)
    r = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    log.write(r.stdout[-20000:])  # keep the tail; full llama.cpp output is long
    log.flush()
    if r.returncode:
        sys.exit(f"failed ({r.returncode}): {' '.join(cmd)}\n{r.stdout[-3000:]}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--out", type=Path, help="output dir (default: beside the model dir)")
    ap.add_argument("--llama-cpp", type=Path,
                    default=Path(os.environ.get("LLAMA_CPP", "~/ws-f/llama.cpp")).expanduser())
    ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_0"])
    ap.add_argument("--keep-f16", action="store_true")
    ap.add_argument("--tokenizer-only", action="store_true",
                    help="only write <name>-tokenizer.json (for GGUFs exported earlier)")
    a = ap.parse_args(argv)

    model = a.model.expanduser().resolve()
    name = model_name(model, a.name)
    out = (a.out.expanduser() if a.out else model.parent)
    out.mkdir(parents=True, exist_ok=True)
    if a.tokenizer_only:
        print(json.dumps(write_tokenizer(model, out, name), indent=2))
        return 0
    check_unquantized(model)
    convert = a.llama_cpp / "convert_hf_to_gguf.py"
    quantize = a.llama_cpp / "build" / "bin" / "llama-quantize"
    for tool in (convert, quantize):
        if not tool.exists():
            sys.exit(f"missing {tool}; run scripts/export/box_setup.sh")

    f16 = out / f"{name}-F16.gguf"
    log = sys.stderr
    t0 = time.time()
    run([sys.executable, str(convert), str(model), "--outtype", "f16", "--outfile", str(f16)], log)
    files = {}
    for q in a.quants:
        dst = out / f"{name}-{q}.gguf"
        run([str(quantize), str(f16), str(dst), q], log)
        files[q] = {"file": dst.name, "bytes": dst.stat().st_size, "sha256": sha256(dst)}
    if a.keep_f16:
        files["F16"] = {"file": f16.name, "bytes": f16.stat().st_size, "sha256": sha256(f16)}
    else:
        f16.unlink()
    commit = subprocess.run(check=False, args=["git", "-C", str(a.llama_cpp), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    tokenizer = write_tokenizer(model, out, name)
    manifest = {"name": name, "source": str(model), "llama_cpp": commit, "files": files,
                "tokenizer": tokenizer,
                "seconds": round(time.time() - t0, 1)}
    (out / f"{name}-gguf.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
