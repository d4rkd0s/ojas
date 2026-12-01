# SPDX-License-Identifier: CC0-1.0
"""v1.1.0 release: model download (ojas.download) against a local HTTP server or file:// URLs.

No network: every URL is 127.0.0.1 or file://. The fixture builds a tiny fake release (an MLX
archive, two GGUFs, a tokenizer and meta files) with its own manifest.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from ojas import backends as B
from ojas import cli
from ojas import download as D

NAME = "ojas-gate-mini"
MLX_FILES = ["config.json", "model.safetensors", "ojas.json", "LICENSE", "NOTICE"]


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A fake release dir + manifest; returns (dir, manifest dict, contents by asset name)."""
    rel = tmp_path / "release"
    rel.mkdir()
    contents: dict[str, bytes] = {}
    files = {f: (f"{f} body " * 50).encode() for f in MLX_FILES}
    files["ojas.json"] = json.dumps({"name": NAME, "threshold": 0.6}).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f, body in files.items():
            ti = tarfile.TarInfo(f"{NAME}/{f}")
            ti.size = len(body)
            tf.addfile(ti, io.BytesIO(body))
    contents[f"{NAME}-v1.1.0-mlx.tar.gz"] = buf.getvalue()
    contents[f"{NAME}-v1.1.0-Q8_0.gguf"] = bytes(range(256)) * 400  # 100 KB
    contents[f"{NAME}-v1.1.0-Q4_0.gguf"] = bytes(range(255, -1, -1)) * 200
    contents[f"{NAME}-v1.1.0-tokenizer.json"] = b'{"tok": 1}'
    contents[f"{NAME}-v1.1.0-ojas.json"] = files["ojas.json"]
    contents[f"{NAME}-v1.1.0-LICENSE.txt"] = files["LICENSE"]
    contents[f"{NAME}-v1.1.0-NOTICE.txt"] = files["NOTICE"]
    dests = {
        "mlx.tar.gz": ("mlx", "archive", None, NAME),
        "Q8_0.gguf": ("llamacpp", "gguf", "Q8_0", f"{NAME}-Q8_0.gguf"),
        "Q4_0.gguf": ("llamacpp", "gguf", "Q4_0", f"{NAME}-Q4_0.gguf"),
        "tokenizer.json": ("llamacpp", "tokenizer", None, f"{NAME}-tokenizer.json"),
        "ojas.json": ("llamacpp", "meta", None, f"{NAME}/ojas.json"),
        "LICENSE.txt": ("llamacpp", "meta", None, f"{NAME}/LICENSE"),
        "NOTICE.txt": ("llamacpp", "meta", None, f"{NAME}/NOTICE"),
    }
    assets = []
    for asset_name, body in contents.items():
        (rel / asset_name).write_bytes(body)
        backend, role, quant, dest = dests[asset_name.split("v1.1.0-", 1)[1]]
        a = {"name": asset_name, "backend": backend, "role": role, "dest": dest,
             "size": len(body), "sha256": _sha(body)}
        if quant:
            a["quant"] = quant
        if role == "archive":
            a.update(archive_dir=NAME, files=list(MLX_FILES))
        assets.append(a)
    manifest = {"format": 1, "release": "v1.1.0", "base_url": "http://unused.invalid/x",
                "models": {NAME: {"version": "1.1.0", "status": "released", "assets": assets},
                           "ojas-gate-nano": {"status": "held", "until": "v1.2"}}}
    mpath = tmp_path / "models.json"
    mpath.write_text(json.dumps(manifest))
    monkeypatch.setattr(D, "MANIFEST", mpath)
    monkeypatch.setenv("OJAS_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("OJAS_OFFLINE", raising=False)
    monkeypatch.delenv("OJAS_MODEL", raising=False)
    monkeypatch.setattr(B, "REPO_MODELS", tmp_path / "no-repo-models")
    return rel, manifest, contents


class _Server:
    """Serves a directory on 127.0.0.1 with HTTP Range support (or without, to test restarts)."""

    def __init__(self, root: Path, ranges: bool = True):
        self.requests: list[dict] = []
        server = self

        class Handler(SimpleHTTPRequestHandler):
            def __init__(self, *a, **kw):
                super().__init__(*a, directory=str(root), **kw)

            def log_message(self, *a):
                pass

            def do_GET(self):
                server.requests.append({"path": self.path, "range": self.headers.get("Range")})
                rng = self.headers.get("Range")
                p = root / self.path.lstrip("/")
                if not (ranges and rng and p.is_file()):
                    return super().do_GET()
                start = int(rng.split("=", 1)[1].split("-", 1)[0])
                body = p.read_bytes()[start:]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Range", f"bytes {start}-{p.stat().st_size - 1}/"
                                 f"{p.stat().st_size}")
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(5)


@pytest.fixture
def server(release, monkeypatch):
    s = _Server(release[0])
    monkeypatch.setenv("OJAS_RELEASE_URL", s.url)
    yield s
    s.close()


def _home(tmp_path) -> Path:
    return tmp_path / "home" / "models"


def test_mlx_download_extracts_and_cleans_up(release, server, tmp_path):
    path = D.ensure(NAME, "mlx")
    home = _home(tmp_path)
    assert path == home / NAME
    for f in MLX_FILES:
        assert (path / f).is_file()
    assert list((home / ".downloads").iterdir()) == []  # archive and .part removed
    assert not list(home.glob(".extract-*"))
    n = len(server.requests)
    D.ensure(NAME, "mlx")  # already installed: no request
    assert len(server.requests) == n


def test_llamacpp_download_picks_quant(release, server, tmp_path):
    D.ensure(NAME, "llamacpp", "Q4_0")
    home = _home(tmp_path)
    contents = release[2]
    assert (home / f"{NAME}-Q4_0.gguf").read_bytes() == contents[f"{NAME}-v1.1.0-Q4_0.gguf"]
    assert not (home / f"{NAME}-Q8_0.gguf").exists()
    assert (home / f"{NAME}-tokenizer.json").is_file()
    assert json.loads((home / NAME / "ojas.json").read_text())["name"] == NAME
    assert (home / NAME / "LICENSE").is_file() and (home / NAME / "NOTICE").is_file()
    assert not list(home.rglob("*.part"))


def test_sha256_mismatch_is_rejected(release, server, tmp_path):
    rel = release[0]
    (rel / f"{NAME}-v1.1.0-Q8_0.gguf").write_bytes(b"tampered" * 100)
    with pytest.raises(D.DownloadError, match="failed its checksum"):
        D.ensure(NAME, "llamacpp", "Q8_0")
    home = _home(tmp_path)
    assert not (home / f"{NAME}-Q8_0.gguf").exists()
    assert not list(home.rglob("*.part"))


def test_part_file_resumes_with_range(release, server, tmp_path):
    body = release[2][f"{NAME}-v1.1.0-Q8_0.gguf"]
    home = _home(tmp_path)
    home.mkdir(parents=True)
    (home / f"{NAME}-Q8_0.gguf.part").write_bytes(body[:40000])
    D.ensure(NAME, "llamacpp", "Q8_0")
    assert (home / f"{NAME}-Q8_0.gguf").read_bytes() == body
    ranged = [r for r in server.requests if r["path"].endswith("Q8_0.gguf")]
    assert ranged == [{"path": f"/{NAME}-v1.1.0-Q8_0.gguf", "range": "bytes=40000-"}]


def test_server_without_range_restarts(release, tmp_path, monkeypatch):
    s = _Server(release[0], ranges=False)
    monkeypatch.setenv("OJAS_RELEASE_URL", s.url)
    try:
        body = release[2][f"{NAME}-v1.1.0-Q8_0.gguf"]
        home = _home(tmp_path)
        home.mkdir(parents=True)
        (home / f"{NAME}-Q8_0.gguf.part").write_bytes(b"x" * 1000)  # wrong bytes, short
        D.ensure(NAME, "llamacpp", "Q8_0")
        assert (home / f"{NAME}-Q8_0.gguf").read_bytes() == body
    finally:
        s.close()


def test_full_size_part_is_verified_not_refetched(release, server, tmp_path):
    body = release[2][f"{NAME}-v1.1.0-Q8_0.gguf"]
    home = _home(tmp_path)
    home.mkdir(parents=True)
    (home / f"{NAME}-Q8_0.gguf.part").write_bytes(body)
    D.ensure(NAME, "llamacpp", "Q8_0")
    assert not [r for r in server.requests if r["path"].endswith("Q8_0.gguf")]
    assert (home / f"{NAME}-Q8_0.gguf").read_bytes() == body


def test_identical_file_placed_by_hand_is_adopted_not_downloaded(release, server, tmp_path):
    home = _home(tmp_path)
    home.mkdir(parents=True)
    (home / f"{NAME}-Q8_0.gguf").write_bytes(release[2][f"{NAME}-v1.1.0-Q8_0.gguf"])
    D.ensure(NAME, "llamacpp", "Q8_0")
    assert not [r for r in server.requests if r["path"].endswith("Q8_0.gguf")]
    assert json.loads((home / D.RECORD).read_text())[f"{NAME}-Q8_0.gguf"]


def test_file_from_an_older_release_is_replaced(release, server, tmp_path):
    home = _home(tmp_path)
    home.mkdir(parents=True)
    old = home / f"{NAME}-Q8_0.gguf"
    old.write_bytes(b"weights from an older release")
    D.ensure(NAME, "llamacpp", "Q8_0")
    assert old.read_bytes() == release[2][f"{NAME}-v1.1.0-Q8_0.gguf"]


def test_older_mlx_install_is_upgraded_and_recorded(release, server, tmp_path):
    home = _home(tmp_path)
    (home / NAME).mkdir(parents=True)
    for f in MLX_FILES:
        (home / NAME / f).write_bytes(b"old")
    D.ensure(NAME, "mlx")
    assert (home / NAME / "ojas.json").read_bytes() != b"old"
    n = len(server.requests)
    D.ensure(NAME, "mlx")  # recorded now: no second download
    assert len(server.requests) == n


def test_offline_uses_an_older_install_with_a_warning(release, server, tmp_path, monkeypatch, capsys):
    home = _home(tmp_path)
    (home / NAME).mkdir(parents=True)
    for f in MLX_FILES:
        (home / NAME / f).write_bytes(b"old")
    monkeypatch.setenv("OJAS_OFFLINE", "1")
    assert D.ensure(NAME, "mlx") == home / NAME
    assert "older release" in capsys.readouterr().err
    assert not server.requests


def test_offline_mode_raises_with_manual_urls(release, server, tmp_path, monkeypatch):
    monkeypatch.setenv("OJAS_OFFLINE", "1")
    with pytest.raises(D.DownloadError) as e:
        D.ensure(NAME, "llamacpp", "Q8_0")
    msg = str(e.value)
    assert "OJAS_OFFLINE" in msg and f"{server.url}/{NAME}-v1.1.0-Q8_0.gguf" in msg
    assert server.requests == []
    with pytest.raises(FileNotFoundError, match="OJAS_OFFLINE"):
        B.resolve_model(None, backend="llamacpp", quant="Q8_0")


def test_download_failure_gives_manual_url(release, server, tmp_path):
    (release[0] / f"{NAME}-v1.1.0-tokenizer.json").unlink()  # 404
    with pytest.raises(D.DownloadError) as e:
        D.ensure(NAME, "llamacpp", "Q8_0")
    assert "could not download" in str(e.value)
    assert f"{server.url}/{NAME}-v1.1.0-tokenizer.json" in str(e.value)


def test_file_url(release, tmp_path, monkeypatch):
    monkeypatch.setenv("OJAS_RELEASE_URL", release[0].as_uri())
    path = D.ensure(NAME, "mlx")
    assert (path / "model.safetensors").is_file()


def test_resolve_downloads_then_uses_home(release, server, tmp_path):
    ref = B.resolve_model(None, backend="llamacpp", quant="Q8_0")
    assert ref.source == "download" and ref.name == NAME and ref.config["threshold"] == 0.6
    assert Path(ref.path) == _home(tmp_path) / NAME
    ref = B.resolve_model(NAME, backend="llamacpp", quant="Q8_0")
    assert ref.source == "ojas_home"
    # the MLX files are not there yet: a lookup for MLX completes the install
    ref = B.resolve_model(NAME, backend="mlx")
    assert ref.source == "download" and (Path(ref.path) / "model.safetensors").is_file()
    assert B.resolve_model(NAME, allow_fallback=False, backend="mlx").source == "ojas_home"


def test_cli_download(release, server, tmp_path, capsys):
    code = cli.main(["download", "--backend", "llamacpp", "--quant", "Q4_0"])
    out = capsys.readouterr().out
    assert code == 0 and f"{NAME}-Q4_0.gguf" in out
    assert (_home(tmp_path) / f"{NAME}-Q4_0.gguf").is_file()
    code = cli.main(["download", "--backend", "all"])
    assert code == 0
    for a in release[1]["models"][NAME]["assets"]:
        assert D.is_present(a, _home(tmp_path)), a["name"]


def test_unsafe_archive_rejected(release, server, tmp_path):
    rel, manifest, _ = release
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        ti = tarfile.TarInfo("../escape.txt")
        ti.size = 1
        tf.addfile(ti, io.BytesIO(b"x"))
    body = buf.getvalue()
    arch = next(a for a in manifest["models"][NAME]["assets"] if a["role"] == "archive")
    (rel / arch["name"]).write_bytes(body)
    arch.update(size=len(body), sha256=_sha(body))
    D.MANIFEST.write_text(json.dumps(manifest))
    with pytest.raises(D.DownloadError, match="unsafe"):
        D.ensure(NAME, "mlx")
    assert not (tmp_path / "home" / "escape.txt").exists()
