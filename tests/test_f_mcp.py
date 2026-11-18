# SPDX-License-Identifier: CC0-1.0
"""Workstream F: MCP protocol (in-process and over real stdio pipes) with a fake engine."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

from ojas.core import decide
from ojas.mcp_server import TOOLS, McpServer, run

SRC = str(Path(__file__).resolve().parents[1] / "src")


def gate_fn(text, thr):
    return decide(["yes", "no"], [0.0, -3.0] if "yes" in text else [0.0, 0.0],
                  0.7 if thr is None else thr)


def label_fn(text, labels, pack, thr):
    opts = labels or ["low", "medium", "high"]
    return decide(opts, [0.0 if o in text else -5.0 for o in opts], thr)


def srv():
    return McpServer(gate_fn, label_fn)


def call(s, mid, method, params=None):
    msg = {"jsonrpc": "2.0", "id": mid, "method": method}
    if params is not None:
        msg["params"] = params
    return s.handle(msg)


def test_handshake_and_list():
    s = srv()
    r = call(s, 1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "t", "version": "0"}})
    assert r["id"] == 1 and r["result"]["protocolVersion"] == "2025-06-18"
    assert r["result"]["capabilities"]["tools"] == {"listChanged": False}
    assert r["result"]["serverInfo"]["name"] == "ojas"
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert s.initialized
    r = call(s, 2, "tools/list")
    names = [t["name"] for t in r["result"]["tools"]]
    assert names == ["gate", "label"]
    for t in r["result"]["tools"]:
        assert t["inputSchema"]["type"] == "object" and "text" in t["inputSchema"]["required"]
    assert call(s, 3, "ping") == {"jsonrpc": "2.0", "id": 3, "result": {}}


def test_unknown_protocol_version_gets_latest():
    r = call(srv(), 1, "initialize", {"protocolVersion": "1999-01-01"})
    assert r["result"]["protocolVersion"] == "2025-11-25"


def test_tools_call_gate_and_label():
    s = srv()
    r = call(s, 5, "tools/call", {"name": "gate", "arguments": {"text": "yes it does"}})
    res = r["result"]
    assert res["isError"] is False and res["structuredContent"]["answer"] == "yes"
    assert json.loads(res["content"][0]["text"]) == res["structuredContent"]
    r = call(s, 6, "tools/call", {"name": "gate", "arguments": {"text": "hmm"}})
    assert r["result"]["structuredContent"]["answer"] == "Ambiguous Input"
    r = call(s, 7, "tools/call", {"name": "label", "arguments": {"text": "high risk", "pack": "risk-level"}})
    assert r["result"]["structuredContent"]["answer"] == "high"
    r = call(s, 8, "tools/call", {"name": "label",
                                  "arguments": {"text": "needs review", "labels": ["bug", "needs review"]}})
    assert r["result"]["structuredContent"]["answer"] == "needs review"


def test_tool_argument_errors_are_tool_results():
    s = srv()
    for args in ({}, {"text": ""}, {"text": "x", "threshold": 2}, {"text": "x", "threshold": True}):
        r = call(s, 1, "tools/call", {"name": "gate", "arguments": args})
        assert r["result"]["isError"] is True
    for args in ({"text": "x"}, {"text": "x", "pack": "risk-level", "labels": ["a", "b"]},
                 {"text": "x", "labels": "a,b"}):
        r = call(s, 1, "tools/call", {"name": "label", "arguments": args})
        assert r["result"]["isError"] is True


def test_protocol_errors():
    s = srv()
    assert call(s, 1, "nope")["error"]["code"] == -32601
    assert call(s, 2, "tools/call", {"name": "missing", "arguments": {}})["error"]["code"] == -32602
    assert s.handle({"id": 3, "method": "ping"})["error"]["code"] == -32600
    assert s.handle({"jsonrpc": "2.0", "method": "nope"}) is None  # notifications never get replies
    # by-position params: -32602 Invalid params, not -32603 Internal error
    for method in ("tools/call", "initialize", "tools/list"):
        r = s.handle({"jsonrpc": "2.0", "id": 9, "method": method, "params": ["gate", {}]})
        assert r["error"]["code"] == -32602, r
    assert s.handle({"jsonrpc": "2.0", "id": 10, "method": 5})["error"]["code"] == -32600
    assert s.handle({"jsonrpc": "2.0", "method": "tools/call", "params": [1]}) is None
    assert call(s, 11, "ping", None)["result"] == {}  # absent params still fine
    out = io.StringIO()
    run(s, io.StringIO('{"jsonrpc": "2.0", "id": 1, "method": "ping"}\nnot json\n\n'), out)
    lines = [json.loads(x) for x in out.getvalue().splitlines()]
    assert lines[0]["result"] == {} and lines[1]["error"]["code"] == -32700


def test_batch():
    r = srv().handle([{"jsonrpc": "2.0", "id": 1, "method": "ping"},
                      {"jsonrpc": "2.0", "method": "notifications/initialized"}])
    assert r == [{"jsonrpc": "2.0", "id": 1, "result": {}}]


# A real subprocess speaking over stdio pipes: `ojas mcp` with the engine swapped for a fake, and a
# noisy "model load" that prints to stdout to prove protocol output stays clean.
CHILD = r"""
import sys
from ojas import api, cli
from ojas.core import decide
class E:
    def __init__(self, model=None, backend="auto"):
        print("LOADING MODEL NOISE ON STDOUT")
    def gate(self, text, threshold=None):
        return decide(["yes", "no"], [0.0, -3.0], threshold)
    def label(self, text, labels=None, pack=None, threshold=None):
        return decide(labels or ["low", "high"], [0.0] + [-2.0] * (len(labels or [1, 2]) - 1), threshold)
import types; sys.modules["ojas.engine"] = types.SimpleNamespace(Engine=E)
sys.exit(cli.main(["mcp"]))
"""


def test_stdio_subprocess_roundtrip():
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                    "clientInfo": {"name": "pytest", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "gate", "arguments": {"text": "Is this safe?"}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call",
         "params": {"name": "label", "arguments": {"text": "x", "labels": ["bug", "feature", "docs"]}}},
    ]
    p = subprocess.run([sys.executable, "-c", CHILD], input="".join(json.dumps(m) + "\n" for m in msgs),
                       capture_output=True, text=True, timeout=60, env={"PYTHONPATH": SRC}, check=False)
    assert p.returncode == 0, p.stderr
    lines = [json.loads(x) for x in p.stdout.splitlines()]  # every stdout line must be JSON-RPC
    assert [m["id"] for m in lines] == [1, 2, 3, 4]
    assert lines[2]["result"]["structuredContent"]["answer"] == "yes"
    assert lines[3]["result"]["structuredContent"]["answer"] == "bug"
    assert "LOADING MODEL NOISE" in p.stderr


def test_tools_constant_is_json():
    json.dumps(TOOLS)
