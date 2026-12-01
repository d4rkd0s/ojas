#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
"""Build the GitHub Release assets for a model and write the packaged manifest.

    python scripts/release/build_assets.py                      # ojas-gate-mini v1.1.0
    python scripts/release/build_assets.py --src ~/Projects/ojas/models --version 1.1.0

Reads the trained model from SRC:
    SRC/<name>/                      MLX model dir (config, tokenizer files, model.safetensors,
                                     ojas.json, LICENSE, NOTICE, calibration.json)
    SRC/<name>-{Q8_0,Q4_0}.gguf      llama.cpp weights
    SRC/<name>-tokenizer.json        serving tokenizer for the GGUFs

Writes to dist/release-v<version>/ (gitignored), every name prefixed `<name>-v<version>-`:
    -mlx.tar.gz          the MLX dir as `<name>/...` (reproducible: fixed mtimes, owners, gzip header)
    -Q8_0.gguf -Q4_0.gguf -tokenizer.json
    -ojas.json -LICENSE.txt -NOTICE.txt   (the GGUFs' companions, installed into `<name>/`)
    SHA256SUMS
and src/ojas/models.json: every asset with its size, sha256 and install destination. Uploads
nothing: publish the files in dist/ as the release's assets.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MLX_FILES = [
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "vocab.json", "merges.txt", "model.safetensors", "ojas.json",
    "LICENSE", "NOTICE", "calibration.json",
]
META = [("ojas.json", "ojas.json"), ("LICENSE", "LICENSE.txt"), ("NOTICE", "NOTICE.txt")]
QUANTS = ("Q8_0", "Q4_0")
HELD = {"ojas-gate-nano": "the next trained release (2027)"}
FIXED_MTIME = 1764374400  # 2025-11-29 00:00 UTC; any constant keeps the archive reproducible


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def make_archive(model_dir: Path, name: str, out: Path) -> None:
    tmp = out.with_name(out.name + ".tmp")
    with (
        open(tmp, "wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=6) as gz,
        tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf,
    ):
        d = tarfile.TarInfo(name)
        d.type, d.mode, d.mtime = tarfile.DIRTYPE, 0o755, FIXED_MTIME
        tf.addfile(d)
        for f in MLX_FILES:
            src = model_dir / f
            ti = tarfile.TarInfo(f"{name}/{f}")
            ti.size, ti.mode, ti.mtime = src.stat().st_size, 0o644, FIXED_MTIME
            with open(src, "rb") as fh:
                tf.addfile(ti, fh)
            print(f"  + {name}/{f}", file=sys.stderr)
    tmp.replace(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, default=Path.home() / "Projects" / "ojas" / "models")
    ap.add_argument("--name", default="ojas-gate-mini")
    ap.add_argument("--version", default="1.1.0")
    ap.add_argument("--repo-url", default="https://github.com/d4rkd0s/ojas")
    ap.add_argument("--out", type=Path, default=None, help="default dist/release-v<version>")
    ap.add_argument("--manifest", type=Path, default=REPO / "src" / "ojas" / "models.json")
    args = ap.parse_args(argv)

    name, ver, src = args.name, args.version, args.src.expanduser()
    tag = f"v{ver}"
    out = args.out or REPO / "dist" / f"release-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    model_dir = src / name
    need = [model_dir / f for f in MLX_FILES] + [src / f"{name}-{q}.gguf" for q in QUANTS]
    need.append(src / f"{name}-tokenizer.json")
    gone = [str(p) for p in need if not p.is_file()]
    if gone:
        print("missing inputs:\n  " + "\n  ".join(gone), file=sys.stderr)
        return 2

    prefix = f"{name}-{tag}"
    assets = []

    archive = out / f"{prefix}-mlx.tar.gz"
    print(f"building {archive.name}", file=sys.stderr)
    make_archive(model_dir, name, archive)
    assets.append({"name": archive.name, "backend": "mlx", "role": "archive", "dest": name,
                   "archive_dir": name, "files": list(MLX_FILES)})

    for q in QUANTS:
        dst = out / f"{prefix}-{q}.gguf"
        shutil.copyfile(src / f"{name}-{q}.gguf", dst)
        assets.append({"name": dst.name, "backend": "llamacpp", "role": "gguf", "quant": q,
                       "dest": f"{name}-{q}.gguf"})
    dst = out / f"{prefix}-tokenizer.json"
    shutil.copyfile(src / f"{name}-tokenizer.json", dst)
    assets.append({"name": dst.name, "backend": "llamacpp", "role": "tokenizer",
                   "dest": f"{name}-tokenizer.json"})
    for f, published in META:
        dst = out / f"{prefix}-{published}"
        shutil.copyfile(model_dir / f, dst)
        assets.append({"name": dst.name, "backend": "llamacpp", "role": "meta",
                       "dest": f"{name}/{f}"})

    for a in assets:
        p = out / a["name"]
        a["size"] = p.stat().st_size
        a["sha256"] = sha256(p)
        print(f"{a['sha256']}  {a['size']:>12}  {a['name']}", file=sys.stderr)
    (out / "SHA256SUMS").write_text("".join(f"{a['sha256']}  {a['name']}\n" for a in assets))

    manifest = {
        "format": 1,
        "release": tag,
        "base_url": f"{args.repo_url}/releases/download/{tag}",
        "models": {
            name: {"version": ver, "status": "released", "assets": assets},
            **{n: {"status": "held", "until": until} for n, until in HELD.items() if n != name},
        },
    }
    args.manifest.write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {args.manifest} and {len(assets)} assets in {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
