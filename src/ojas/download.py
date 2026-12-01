# SPDX-License-Identifier: CC0-1.0
"""Model download on first use (standard library only).

Released model files are GitHub Release assets of d4rkd0s/ojas. `models.json` (packaged beside
this file, written by scripts/release/build_assets.py) lists every asset with its size and sha256.

Files land in `$OJAS_HOME/models` (default `~/.cache/ojas/models`) in the layout the backends
already read:

    models/ojas-gate-mini/               MLX model dir (from the -mlx.tar.gz archive) and ojas.json,
                                         LICENSE, NOTICE (also shipped on their own for llama.cpp)
    models/ojas-gate-mini-Q8_0.gguf      llama.cpp weights, beside the dir
    models/ojas-gate-mini-tokenizer.json the serving tokenizer for the GGUFs

Rules: download to `<file>.part` (resumed with an HTTP Range request when the server allows it),
check the sha256, then rename. A file already in place is never overwritten. `OJAS_OFFLINE=1`
turns the network off. `OJAS_RELEASE_URL` replaces the release base URL (mirrors, tests).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

MANIFEST = Path(__file__).with_name("models.json")
CHUNK = 1 << 20
USER_AGENT = "ojas-downloader"


class DownloadError(FileNotFoundError):
    """A model could not be fetched or verified. Subclasses FileNotFoundError so callers that
    handle 'no model' (the CLI, the engine) handle this too."""


class ModelHeld(FileNotFoundError):
    """The model name exists but is not released for download."""


# ---------------------------------------------------------------------------- manifest


def load_manifest(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or MANIFEST).read_text(encoding="utf-8"))


def base_url(manifest: dict) -> str:
    return (os.environ.get("OJAS_RELEASE_URL") or manifest["base_url"]).rstrip("/")


def offline() -> bool:
    return os.environ.get("OJAS_OFFLINE", "").strip().lower() in {"1", "true", "yes", "on"}


def models_dir() -> Path:
    home = os.environ.get("OJAS_HOME") or Path.home() / ".cache" / "ojas"
    return Path(home).expanduser() / "models"


def model_entry(name: str, manifest: dict | None = None) -> dict | None:
    """The manifest entry for `name`, or None if Ojas does not know the name."""
    return (manifest or load_manifest())["models"].get(name)


def held_message(name: str, entry: dict) -> str:
    until = entry.get("until", "a later release")
    return (
        f"{name} is held until {until}: it is not downloadable in this release. "
        f"Use ojas-gate-mini (the default), or pass a path to {name} files you already have "
        f"(--model /path/to/{name}, or put them in {models_dir() / name})."
    )


def select_assets(name: str, backend: str, quant: str = "Q8_0",
                  manifest: dict | None = None) -> list[dict]:
    """Assets one backend needs: 'mlx' -> the archive; 'llamacpp' -> meta files, tokenizer and the
    GGUF for `quant`; 'all' -> everything for that model (both quants)."""
    manifest = manifest or load_manifest()
    entry = model_entry(name, manifest)
    if entry is None:
        raise DownloadError(f"no released model named {name!r}; known: "
                            f"{', '.join(sorted(manifest['models']))}")
    if entry.get("status") != "released":
        raise ModelHeld(held_message(name, entry))
    out = []
    for a in entry["assets"]:
        if backend == "all" or (backend == a["backend"] == "mlx") or (
            backend == a["backend"] == "llamacpp" and (a["role"] != "gguf" or a.get("quant") == quant)
        ):
            out.append(a)
    if backend == "llamacpp" and not any(a["role"] == "gguf" for a in out):
        quants = sorted(a["quant"] for a in entry["assets"] if a["role"] == "gguf")
        raise DownloadError(f"{name} has no {quant} GGUF; available: {', '.join(quants)}")
    return out


def asset_path(asset: dict, root: Path | None = None) -> Path:
    return (root or models_dir()) / asset["dest"]


RECORD = ".installed.json"  # {asset dest: sha256 of the release asset installed there}


def _record(root: Path) -> dict:
    try:
        return json.loads((root / RECORD).read_text())
    except (OSError, ValueError):
        return {}


def _remember(root: Path, asset: dict) -> None:
    rec = _record(root)
    rec[asset["dest"]] = asset["sha256"]
    tmp = root / (RECORD + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, sort_keys=True))
    os.replace(tmp, root / RECORD)


def files_exist(asset: dict, root: Path | None = None) -> bool:
    """The destination exists (for an archive: every file it holds), whatever release it came from."""
    dest = asset_path(asset, root)
    if asset["role"] == "archive":
        return dest.is_dir() and all((dest / f).is_file() for f in asset["files"])
    return dest.is_file()


def is_present(asset: dict, root: Path | None = None) -> bool:
    """In place AND recorded as this exact release asset, so a newer release replaces older files."""
    root = Path(root) if root else models_dir()
    return files_exist(asset, root) and _record(root).get(asset["dest"]) == asset["sha256"]


def missing(name: str, backend: str, quant: str = "Q8_0", root: Path | None = None) -> list[dict]:
    return [a for a in select_assets(name, backend, quant) if not is_present(a, root)]


# ---------------------------------------------------------------------------- transfer


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


class _Progress:
    def __init__(self, label: str, total: int, start: int = 0, stream=None):
        self.label, self.total, self.done = label, total, start
        self.stream = stream or sys.stderr
        self.tty = getattr(self.stream, "isatty", lambda: False)()
        self.last = 0.0
        self.last_pct = 0

    def update(self, n: int) -> None:
        self.done += n
        now = time.monotonic()
        pct = int(self.done * 100 / self.total) if self.total else 0
        if self.tty:
            if now - self.last >= 0.2 or self.done >= self.total:
                self.last = now
                self.stream.write(f"\r  {self.label}: {_human(self.done)} / {_human(self.total)} "
                                  f"({pct}%)")
                self.stream.flush()
        elif pct >= self.last_pct + 10 or self.done >= self.total:
            self.last_pct = pct - pct % 10
            self.stream.write(f"  {self.label}: {pct}%\n")
            self.stream.flush()

    def end(self) -> None:
        if self.tty:
            self.stream.write("\n")
            self.stream.flush()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(url: str, part: Path, size: int, label: str) -> None:
    """Fetch `url` into `part`, resuming from its current length when the server sends 206."""
    have = part.stat().st_size if part.exists() else 0
    if have > size:  # not ours or corrupt: start over
        part.unlink()
        have = 0
    if have == size:
        return
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if have and url.startswith(("http://", "https://")):
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", None) or resp.getcode()
        if have and status != 206:  # server ignored the range: restart from zero
            have = 0
        mode = "ab" if have else "wb"
        if have:
            print(f"  resuming {label} at {_human(have)}", file=sys.stderr)
        prog = _Progress(label, size, have)
        with open(part, mode) as out:
            while True:
                block = resp.read(CHUNK)
                if not block:
                    break
                out.write(block)
                prog.update(len(block))
        prog.end()


def _safe_extract(archive: Path, into: Path) -> None:
    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        for m in members:
            p = Path(m.name)
            if p.is_absolute() or ".." in p.parts or not (m.isfile() or m.isdir()):
                raise DownloadError(f"refusing unsafe archive member {m.name!r} in {archive.name}")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(into, members=members, filter="data")
        else:  # pragma: no cover - Python without PEP 706 filters
            tf.extractall(into, members=members)


def _install_archive(asset: dict, archive: Path, root: Path) -> None:
    """Extract next to the destination, then move in each file that is not already present."""
    dest = asset_path(asset, root)
    with tempfile.TemporaryDirectory(dir=root, prefix=".extract-") as tmp:
        _safe_extract(archive, Path(tmp))
        top = Path(tmp) / asset.get("archive_dir", Path(asset["dest"]).name)
        if not top.is_dir():
            raise DownloadError(f"{archive.name} has no {top.name}/ directory")
        dest.mkdir(parents=True, exist_ok=True)
        for f in asset["files"]:
            src, dst = top / f, dest / f
            if not src.is_file():
                raise DownloadError(f"{archive.name} is missing {f}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(src, dst)  # replaces files from an older release


def manual_hint(assets: list[dict], manifest: dict, root: Path) -> str:
    lines = []
    for a in assets:
        url = f"{base_url(manifest)}/{a['name']}"
        where = (f"extract into {root} (it holds {a['dest']}/)" if a["role"] == "archive"
                 else f"save as {root / a['dest']}")
        lines.append(f"  {url}\n    sha256 {a['sha256']}; {where}")
    return ("To install by hand, download each file, check its sha256, and place it:\n"
            + "\n".join(lines)
            + "\nOr run `ojas download` on a machine with network access and copy "
            f"{root} across.")


def fetch_asset(asset: dict, manifest: dict, root: Path) -> Path:
    """Download, verify and install one asset (no-op when present). Returns its destination."""
    dest = asset_path(asset, root)
    if is_present(asset, root):
        return dest
    if asset["role"] != "archive" and dest.is_file() and dest.stat().st_size == int(asset["size"]) \
            and _sha256(dest) == asset["sha256"]:
        _remember(root, asset)  # placed by hand from the manual instructions: adopt, no download
        return dest
    root.mkdir(parents=True, exist_ok=True)
    url = f"{base_url(manifest)}/{asset['name']}"
    staging = root / ".downloads"
    staging.mkdir(exist_ok=True)
    final = staging / asset["name"] if asset["role"] == "archive" else dest
    part = final.with_name(final.name + ".part")
    final.parent.mkdir(parents=True, exist_ok=True)
    if not (asset["role"] == "archive" and final.is_file()):
        try:
            _fetch(url, part, int(asset["size"]), asset["name"])
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise DownloadError(
                f"could not download {asset['name']} from {url}: {e}\n"
                + manual_hint([asset], manifest, root)) from e
        got = _sha256(part)
        if got != asset["sha256"] or part.stat().st_size != int(asset["size"]):
            part.unlink(missing_ok=True)
            raise DownloadError(
                f"{asset['name']} failed its checksum (sha256 {got}, expected {asset['sha256']}); "
                "the partial file was deleted, run the command again to retry.\n"
                + manual_hint([asset], manifest, root))
        os.replace(part, final)  # verified; replaces a file from an older release
    if asset["role"] == "archive":
        if _sha256(final) != asset["sha256"]:
            final.unlink()
            raise DownloadError(f"{final} failed its checksum; deleted, run again to retry")
        _install_archive(asset, final, root)
        final.unlink()
    _remember(root, asset)
    return dest


def ensure(name: str, backend: str, quant: str = "Q8_0", root: Path | None = None,
           manifest: dict | None = None) -> Path:
    """Make sure `name` is installed for `backend` under `root`; download what is missing.
    Returns the model directory. Raises ModelHeld, DownloadError."""
    manifest = manifest or load_manifest()
    root = Path(root) if root else models_dir()
    assets = select_assets(name, backend, quant, manifest)
    todo = [a for a in assets if not is_present(a, root)]
    if todo:
        total = sum(int(a["size"]) for a in todo)
        if offline() and all(files_exist(a, root) for a in todo):
            print(f"ojas: {name} on disk is from an older release; OJAS_OFFLINE is set, so it is "
                  "used as is (run `ojas download` online to update)", file=sys.stderr)
            return root / name
        if offline():
            raise DownloadError(
                f"{name} ({backend}) is not downloaded and OJAS_OFFLINE is set, so Ojas will not "
                f"use the network. Missing {len(todo)} file(s), {_human(total)}.\n"
                + manual_hint(todo, manifest, root))
        print(f"ojas: downloading {name} for {backend} ({_human(total)}) into {root}",
              file=sys.stderr)
        for a in todo:
            fetch_asset(a, manifest, root)
        print(f"ojas: {name} ready (sha256 verified)", file=sys.stderr)
    return root / name

