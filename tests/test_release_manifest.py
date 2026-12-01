# SPDX-License-Identifier: CC0-1.0
"""v1.1.0 release: the packaged model manifest (src/ojas/models.json), defaults and tiers."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

import ojas
from ojas import backends as B
from ojas import cli
from ojas import download as D

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


def test_manifest_schema():
    m = D.load_manifest()
    assert m["format"] == 1 and m["release"] == f"v{ojas.__version__}"
    assert m["base_url"] == f"https://github.com/d4rkd0s/ojas/releases/download/v{ojas.__version__}"
    mini = m["models"]["ojas-gate-mini"]
    assert mini["status"] == "released" and mini["version"] == ojas.__version__
    names, dests = set(), set()
    for a in mini["assets"]:
        assert set(a) >= {"name", "backend", "role", "dest", "size", "sha256"}
        assert a["name"].startswith(f"ojas-gate-mini-v{ojas.__version__}-") and "/" not in a["name"]
        assert HEX64.match(a["sha256"]) and isinstance(a["size"], int) and a["size"] > 0
        assert a["backend"] in ("mlx", "llamacpp")
        assert not Path(a["dest"]).is_absolute() and ".." not in Path(a["dest"]).parts
        names.add(a["name"])
        dests.add(a["dest"])
    assert len(names) == len(dests) == len(mini["assets"])
    roles = {(a["backend"], a["role"], a.get("quant")) for a in mini["assets"]}
    assert roles == {("mlx", "archive", None), ("llamacpp", "gguf", "Q8_0"),
                     ("llamacpp", "gguf", "Q4_0"), ("llamacpp", "tokenizer", None),
                     ("llamacpp", "meta", None)}
    arch = next(a for a in mini["assets"] if a["role"] == "archive")
    assert arch["name"] == f"ojas-gate-mini-v{ojas.__version__}-mlx.tar.gz" and arch["dest"] == "ojas-gate-mini"
    for f in ("config.json", "tokenizer.json", "model.safetensors", "ojas.json", "LICENSE",
              "NOTICE", "calibration.json"):
        assert f in arch["files"]
    meta = {a["dest"] for a in mini["assets"] if a["role"] == "meta"}
    assert meta == {"ojas-gate-mini/ojas.json", "ojas-gate-mini/LICENSE", "ojas-gate-mini/NOTICE"}
    assert m["models"]["ojas-gate-nano"] == {"status": "held", "until": "the next trained release (2027)"}


def test_manifest_is_package_data():
    text = (ROOT / "pyproject.toml").read_text()
    import ojas
    assert '"models.json"' in text and f'version = "{ojas.__version__}"' in text
    assert D.MANIFEST == Path(D.__file__).with_name("models.json") and D.MANIFEST.is_file()


def test_select_assets():
    q8 = {a["dest"] for a in D.select_assets("ojas-gate-mini", "llamacpp", "Q8_0")}
    assert "ojas-gate-mini-Q8_0.gguf" in q8 and "ojas-gate-mini-Q4_0.gguf" not in q8
    assert "ojas-gate-mini-tokenizer.json" in q8 and "ojas-gate-mini/ojas.json" in q8
    assert [a["role"] for a in D.select_assets("ojas-gate-mini", "mlx")] == ["archive"]
    assert len(D.select_assets("ojas-gate-mini", "all")) == 7
    with pytest.raises(D.ModelHeld, match="held until the next trained release"):
        D.select_assets("ojas-gate-nano", "mlx")
    with pytest.raises(D.DownloadError):
        D.select_assets("ojas-gate-giant", "mlx")


def test_default_model_is_mini():
    assert B.DEFAULT_MODEL == "ojas-gate-mini"
    assert not hasattr(B, "BASE_MODELS")  # no untrained base-model fallback any more


@pytest.mark.parametrize("args,quant", [
    (("arm64", set(), 8, "darwin"), "-"),
    (("x86_64", {"avx2"}, 16, "linux"), "Q8_0"),
    (("x86_64", {"avx2"}, 2, "linux"), "Q8_0"),
    (("aarch64", set(), 2, "linux"), "Q8_0"),
    (("x86_64", {"sse4_2", "ssse3"}, 2, "linux"), "Q4_0"),
    (("AMD64", set(), 16, "win32"), "Q8_0"),
])
def test_every_tier_runs_mini(args, quant):
    from ojas.backends.llamacpp_backend import pick_tier

    name, backend, q = pick_tier(*args)
    assert name == "ojas-gate-mini" and q == quant
    assert backend == ("mlx" if quant == "-" else "llamacpp")


def test_nano_held_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("OJAS_HOME", str(tmp_path))
    monkeypatch.setattr(B, "REPO_MODELS", tmp_path / "none")
    from ojas import api

    api.clear_cache()
    code = cli.main(["gate", "--model", "ojas-gate-nano", "--backend", "llamacpp", "Is it?"])
    err = capsys.readouterr().err
    assert code == 1 and "ojas-gate-nano is held until the next trained release" in err and "ojas-gate-mini" in err
    code = cli.main(["download", "--model", "ojas-gate-nano", "--backend", "llamacpp"])
    assert code == 1 and "held until the next trained release" in capsys.readouterr().err


def test_nano_still_usable_when_local(tmp_path, monkeypatch):
    monkeypatch.setenv("OJAS_HOME", str(tmp_path))
    d = tmp_path / "models" / "ojas-gate-nano"
    d.mkdir(parents=True)
    (d / "ojas.json").write_text('{"name": "ojas-gate-nano"}')
    ref = B.resolve_model("ojas-gate-nano", backend="llamacpp")
    assert ref.source == "ojas_home" and ref.name == "ojas-gate-nano"


def test_download_module_is_light():
    code = ("import sys, ojas.download, ojas.backends; heavy = [m for m in ('mlx', 'mlx_lm', "
            "'llama_cpp', 'numpy', 'torch', 'transformers') if m in sys.modules]; print(heavy)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"}, timeout=60, check=False)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == "[]"
