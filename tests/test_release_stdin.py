# SPDX-License-Identifier: CC0-1.0
"""v1.1.0 release: question as the argument, context piped on stdin (`git diff | ojas gate "Q?"`)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parents[1] / "src")
# Runs the real CLI with an engine that reports the text it was given on stderr.
HARNESS = r"""
import json, sys
from ojas import api, cli
from ojas.core import decide

class Echo:
    def gate(self, text, threshold=None):
        sys.stderr.write("TEXT=" + json.dumps(text) + "\n")
        return decide(["yes", "no"], [0.0, -4.0], 0.5)
    def label(self, text, labels=None, pack=None, threshold=None):
        sys.stderr.write("TEXT=" + json.dumps(text) + "\n")
        opts = labels or ["feature", "bugfix"]
        return decide(opts, [0.0] + [-4.0] * (len(opts) - 1), 0.5)

api.get_engine = lambda model=None, backend="auto": Echo()
sys.exit(cli.main(sys.argv[1:]))
"""


def run(args, stdin, wait="5"):
    env = {"PYTHONPATH": SRC, "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "OJAS_STDIN_WAIT": wait, "OJAS_OFFLINE": "1"}
    r = subprocess.run([sys.executable, "-c", HARNESS, *args], stdin=stdin, capture_output=True,
                       timeout=60, check=False, env=env)
    text = None
    for line in r.stderr.decode().splitlines():
        if line.startswith("TEXT="):
            text = json.loads(line[5:])
    return r.returncode, text, r.stderr.decode()


def test_question_plus_piped_context():
    p = subprocess.Popen([sys.executable, "-c", "print('-a = 1\\n+a = 2')"],
                         stdout=subprocess.PIPE)
    code, text, _ = run(["gate", "Does this change a public API?"], p.stdout)
    p.wait(10)
    assert code == 0
    assert text == "Does this change a public API?\n\n-a = 1\n+a = 2\n"


def test_label_with_redirected_file(tmp_path):
    patch = tmp_path / "patch.diff"
    patch.write_text("diff --git a/login.py\n-bug\n+fix\n")
    with open(patch, "rb") as fh:
        code, text, _ = run(["label", "--pack", "change-type", "Fix login bug"], fh)
    assert code == 0 and text == "Fix login bug\n\n" + patch.read_text()


def test_dash_still_reads_only_stdin():
    r = subprocess.run([sys.executable, "-c", HARNESS, "gate", "-"], input=b"whole text\n",
                       capture_output=True, timeout=60, check=False,
                       env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and 'TEXT="whole text\\n"' in r.stderr.decode()


@pytest.mark.parametrize("stdin", [subprocess.DEVNULL, "empty-pipe"])
def test_plain_argument_unchanged(stdin):
    if stdin == "empty-pipe":
        r, w = os.pipe()
        os.close(w)  # EOF at once
        with os.fdopen(r, "rb") as fh:
            code, text, _ = run(["gate", "Is it?"], fh)
    else:
        code, text, _ = run(["gate", "Is it?"], stdin)
    assert code == 0 and text == "Is it?"


def test_closed_stdin():
    code = "import os; os.close(0); exec(" + repr(HARNESS) + ")"
    r = subprocess.run([sys.executable, "-c", code, "gate", "Is it?"], capture_output=True,
                       stdin=subprocess.DEVNULL, timeout=60, check=False,
                       env={"PYTHONPATH": SRC, "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0 and 'TEXT="Is it?"' in r.stderr.decode()


@pytest.mark.skipif(sys.platform == "win32", reason="needs a pty")
def test_terminal_stdin_is_never_read():
    import pty

    master, slave = pty.openpty()
    try:
        with os.fdopen(slave, "rb") as fh:
            code, text, _ = run(["gate", "Is it?"], fh)
        assert code == 0 and text == "Is it?"
    finally:
        os.close(master)


def test_idle_open_pipe_does_not_hang():
    r, w = os.pipe()  # writer stays open and silent, like some agent harnesses
    try:
        with os.fdopen(r, "rb") as fh:
            code, text, _ = run(["gate", "Is it?"], fh, wait="0.3")
        assert code == 0 and text == "Is it?"
    finally:
        os.close(w)
