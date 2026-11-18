# SPDX-License-Identifier: CC0-1.0
"""`ojas mcp`: a stdio MCP server with two tools, `gate` and `label`.

A small, dependency-free JSON-RPC 2.0 implementation of the MCP stdio transport (one JSON message
per line): initialize, ping, tools/list, tools/call. Tool results carry the Decision dict both as
`structuredContent` and as JSON text. The model loads on the first tool call, so the handshake is
instant. Claude Code: `claude mcp add ojas -- ojas mcp`.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Callable, TextIO

from . import __version__

PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # newest first
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND, INVALID_PARAMS, INTERNAL = (
    -32700, -32600, -32601, -32602, -32603)

_DECISION_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "the chosen option, or 'Ambiguous Input'"},
        "confidence": {"type": "number", "description": "probability of the top option, 0..1"},
        "probs": {"type": "object", "additionalProperties": {"type": "number"}},
        "abstained": {"type": "boolean"},
        "threshold": {"type": ["number", "null"]},
        "ms": {"type": ["number", "null"]},
    },
    "required": ["answer", "confidence", "probs", "abstained"],
}
_THRESHOLD = {"type": "number", "minimum": 0, "maximum": 1,
              "description": "abstain below this confidence (default: the model's tuned value)"}

TOOLS = [
    {
        "name": "gate",
        "title": "Ojas yes/no gate",
        "description": (
            "Answer a technical yes/no question locally and fast, with a calibrated confidence. "
            "Pack the question and its context (diff, log excerpt, config, issue body) into `text`. "
            "Returns answer 'yes', 'no', or 'Ambiguous Input' when unsure (then think harder "
            "yourself), plus the probability of each option."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "question plus its context"},
                "threshold": _THRESHOLD,
            },
            "required": ["text"],
        },
        "outputSchema": _DECISION_SCHEMA,
        "annotations": {"readOnlyHint": True, "openWorldHint": False, "idempotentHint": True},
    },
    {
        "name": "label",
        "title": "Ojas label",
        "description": (
            "Pick one label for a technical text, locally, with a confidence. Use a built-in "
            "`pack` (change-type: feature, bugfix, refactor, docs, test, build, chore, perf, "
            "security; risk-level: low, medium, high) or your own `labels` (multi-word labels "
            "work). Give exactly one of pack or labels. Returns 'Ambiguous Input' when unsure."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "the text to label"},
                "pack": {"type": "string", "enum": ["change-type", "risk-level"]},
                "labels": {"type": "array", "items": {"type": "string"}, "minItems": 2},
                "threshold": _THRESHOLD,
            },
            "required": ["text"],
        },
        "outputSchema": _DECISION_SCHEMA,
        "annotations": {"readOnlyHint": True, "openWorldHint": False, "idempotentHint": True},
    },
]


class RpcError(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class McpServer:
    """Protocol logic, independent of I/O. `gate_fn(text, threshold)` and
    `label_fn(text, labels, pack, threshold)` return a Decision (anything with `to_dict()`)."""

    def __init__(self, gate_fn: Callable, label_fn: Callable):
        self.gate_fn, self.label_fn = gate_fn, label_fn
        self.initialized = False

    # -- one message in, zero or one message out
    def handle(self, msg: Any) -> dict | list | None:
        if isinstance(msg, list):  # JSON-RPC batch (older protocol revisions)
            if not msg:
                return _error(None, INVALID_REQUEST, "empty batch")
            out = [r for r in (self.handle(m) for m in msg) if r is not None]
            return out or None
        if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
            return _error(msg.get("id") if isinstance(msg, dict) else None, INVALID_REQUEST,
                          "not a JSON-RPC 2.0 message")
        if "method" not in msg:
            return None  # a response to us; we never send requests
        is_note = "id" not in msg
        mid = msg.get("id")
        params = msg.get("params")
        if params is None:
            params = {}
        if not isinstance(msg["method"], str) or not isinstance(params, dict):
            # By-position (array) params are legal JSON-RPC, but every MCP method takes an object.
            bad = "method must be a string" if not isinstance(msg["method"], str) else \
                "params must be an object"
            code = INVALID_REQUEST if not isinstance(msg["method"], str) else INVALID_PARAMS
            return None if is_note else _error(mid, code, bad)
        try:
            result = self._dispatch(msg["method"], params)
        except RpcError as e:
            return None if is_note else _error(mid, e.code, str(e))
        except Exception as e:  # pragma: no cover - defensive
            return None if is_note else _error(mid, INTERNAL, f"{type(e).__name__}: {e}")
        if is_note:
            return None
        return {"jsonrpc": "2.0", "id": mid, "result": result}

    def _dispatch(self, method: str, params: dict) -> Any:
        if method == "initialize":
            asked = params.get("protocolVersion")
            ver = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
            return {
                "protocolVersion": ver,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "ojas", "title": "Ojas decision engine",
                               "version": __version__},
                "instructions": (
                    "Local yes/no gate and labeller. Use `gate` for a yes/no technical question "
                    "with its context packed in; use `label` to classify. 'Ambiguous Input' means "
                    "Ojas is unsure: decide yourself."
                ),
            }
        if method in ("notifications/initialized", "initialized"):
            self.initialized = True
            return None
        if method.startswith("notifications/"):
            return None
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": TOOLS}
        if method == "tools/call":
            return self._call(params)
        raise RpcError(METHOD_NOT_FOUND, f"method not found: {method}")

    def _call(self, params: dict) -> dict:
        name = params.get("name")
        args = params.get("arguments") or {}
        if name not in ("gate", "label"):
            raise RpcError(INVALID_PARAMS, f"unknown tool: {name}")
        if not isinstance(args, dict):
            raise RpcError(INVALID_PARAMS, "arguments must be an object")
        try:
            text = args.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("`text` must be a non-empty string")
            thr = args.get("threshold")
            if thr is not None and (isinstance(thr, bool) or not isinstance(thr, (int, float))
                                    or not 0 <= thr <= 1):
                raise ValueError("`threshold` must be a number between 0 and 1")
            if name == "gate":
                d = self.gate_fn(text, thr)
            else:
                pack, labels = args.get("pack"), args.get("labels")
                if (pack is None) == (labels is None):
                    raise ValueError("give exactly one of `pack` or `labels`")
                if labels is not None and (not isinstance(labels, list)
                                           or not all(isinstance(x, str) for x in labels)):
                    raise ValueError("`labels` must be a list of strings")
                d = self.label_fn(text, labels, pack, thr)
            out = d.to_dict() if hasattr(d, "to_dict") else dict(d)
        except Exception as e:  # tool errors are results the model can read, not protocol errors
            return {"content": [{"type": "text", "text": f"ojas error: {e}"}], "isError": True}
        return {"content": [{"type": "text", "text": json.dumps(out)}],
                "structuredContent": out, "isError": False}


def _error(mid, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": code, "message": message}}


def run(server: McpServer, inp: TextIO, out: TextIO) -> int:
    """Read newline-delimited JSON-RPC from `inp` until EOF; write replies to `out`."""
    for line in inp:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError as e:
            reply = _error(None, PARSE_ERROR, f"parse error: {e}")
        else:
            reply = server.handle(msg)
        if reply is not None:
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()
    return 0


def serve(model: str | None = None, backend: str = "auto") -> int:
    """Entry point for `ojas mcp`. Keeps stdout for protocol messages only: anything a library
    prints to fd 1 (model loaders, C code) is redirected to stderr."""
    from . import api

    proto = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
    sys.stdout.flush()
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr

    def gate_fn(text, thr):
        return api.gate(text, model=model, backend=backend, threshold=thr)

    def label_fn(text, labels, pack, thr):
        return api.label(text, labels=labels, pack=pack, model=model, backend=backend,
                         threshold=thr)

    stdin = open(sys.stdin.fileno(), "r", encoding="utf-8", closefd=False)
    try:
        return run(McpServer(gate_fn, label_fn), stdin, proto)
    except KeyboardInterrupt:
        return 0
