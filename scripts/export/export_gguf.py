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
    a = ap.parse_args(argv)

    model = a.model.expanduser().resolve()
    check_unquantized(model)
    name = model_name(model, a.name)
    out = (a.out.expanduser() if a.out else model.parent)
    out.mkdir(parents=True, exist_ok=True)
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
    manifest = {"name": name, "source": str(model), "llama_cpp": commit, "files": files,
                "seconds": round(time.time() - t0, 1)}
    (out / f"{name}-gguf.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
