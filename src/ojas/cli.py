# SPDX-License-Identifier: CC0-1.0
"""`ojas` command line (v0.1 contract).

    ojas gate "Does this diff change a public API? <diff>"     -> yes 0.94
    ojas label --pack change-type "<commit message and diff>"   -> refactor 0.81
    ojas label --labels bug,feature,docs "<issue text>"         -> bug 0.77
    git diff | ojas gate "Does this change a public API?"        -> question + piped context
    git diff | ojas gate --json -                                -> {"answer": ...}
    ojas download                                                -> fetch the model ahead of time
    ojas mcp                                                     -> stdio MCP server
    ojas --tier                                                  -> what this machine runs

Text: the argument alone; '-' reads it all from stdin; an argument plus piped or redirected stdin
is the question followed by a blank line and the piped context. An interactive terminal on stdin
is never read.

Exit codes: 0 a decision, 3 Ambiguous Input, 2 usage error, 1 runtime error (no model, no backend).
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import sys

from . import __version__

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_AMBIGUOUS = 0, 1, 2, 3
PACKS = ("change-type", "risk-level")


def tier_line() -> str:
    from .backends.llamacpp_backend import cpu_flags, pick_tier, ram_gb

    name, backend, quant = pick_tier()
    flags = cpu_flags()
    simd = next((f for f in ("avx512f", "avx2", "avx", "sse4_2", "ssse3") if f in flags), "")
    how = "MLX" if backend == "mlx" else f"llama.cpp {quant}"
    if not simd and backend != "mlx":
        simd = "unknown, assumed AVX2"
    hw = f"{ram_gb():.1f} GB RAM" + (f", best SIMD {simd}" if simd else "")
    line = f"ojas {__version__}: this machine runs {name} on {how} ({hw})."
    from .backends import DEFAULT_MODEL

    default = os.environ.get("OJAS_MODEL") or DEFAULT_MODEL
    if default != name:
        line += f"\nThe default model is {default}; pass --model {name} or set OJAS_MODEL={name}."
    return line


def format_human(d: dict) -> str:
    """`yes 0.94`, or `Ambiguous Input (yes 0.52, no 0.48)` (top three options when abstaining)."""
    if d.get("abstained"):
        top = sorted(d["probs"].items(), key=lambda kv: -kv[1])[:3]
        return f"{d['answer']} ({', '.join(f'{k} {v:.2f}' for k, v in top)})"
    return f"{d['answer']} {d['confidence']:.2f}"


def _threshold(s: str) -> float:
    try:
        v = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {s!r}") from None
    if not 0.0 <= v <= 1.0:
        raise argparse.ArgumentTypeError("threshold must be between 0 and 1")
    return v


def _labels(s: str) -> list[str]:
    labels = [x.strip() for x in s.split(",")]
    if len(labels) < 2 or any(not x for x in labels):
        raise argparse.ArgumentTypeError("--labels needs two or more comma-separated labels")
    if len({x.lower() for x in labels}) != len(labels):
        raise argparse.ArgumentTypeError("--labels must be distinct")
    return labels


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("text", help="the question (then its context); '-' reads it all from stdin; "
                   "piped stdin after a question is added as its context")
    p.add_argument("--json", action="store_true", help="print the decision as JSON")
    p.add_argument("--model", help="model dir, .gguf file or model name (default: lookup order)")
    p.add_argument("--backend", default="auto", choices=("auto", "mlx", "llamacpp"))
    p.add_argument("--threshold", type=_threshold,
                   help="abstain below this confidence (default: the model's tuned value)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ojas",
        description="Fast, honest yes / no / label decisions with a confidence, on any machine.",
        epilog="Exit codes: 0 decision, 3 Ambiguous Input, 2 usage error, 1 runtime error.",
    )
    parser.add_argument("--version", action="version", version=f"ojas {__version__}")
    parser.add_argument("--tier", action="store_true", help="show the model and quant this machine runs")
    sub = parser.add_subparsers(dest="cmd", metavar="{gate,label,download,mcp}")
    g = sub.add_parser("gate", help="yes / no decision")
    _common(g)
    lab = sub.add_parser("label", help="pick one label from a pack or a list")
    _common(lab)
    which = lab.add_mutually_exclusive_group(required=True)
    which.add_argument("--pack", choices=PACKS, help="built-in label pack")
    which.add_argument("--labels", type=_labels, help="comma-separated labels, e.g. bug,feature,docs")
    dl = sub.add_parser("download", help="fetch the released model files ahead of time")
    dl.add_argument("--backend", default="auto", choices=("auto", "mlx", "llamacpp", "all"),
                    help="files for this backend (default: this machine's)")
    dl.add_argument("--quant", choices=("Q8_0", "Q4_0"),
                    help="GGUF quant for llama.cpp (default: this machine's tier)")
    dl.add_argument("--model", default=None, help="model name (default: ojas-gate-mini)")
    m = sub.add_parser("mcp", help="run the stdio MCP server (tools: gate, label)")
    m.add_argument("--model", help="default model for the server's tools")
    m.add_argument("--backend", default="auto", choices=("auto", "mlx", "llamacpp"))
    return parser


def _stdin_wait() -> float:
    try:
        return max(0.0, float(os.environ.get("OJAS_STDIN_WAIT", "5")))
    except ValueError:
        return 5.0


def piped_stdin(stream=None, wait: float | None = None) -> str:
    """Text piped or redirected into stdin, or "" when there is none.

    Never reads an interactive terminal or a character device. A regular file (`< patch.diff`)
    is read. A pipe or socket is read once it has data or EOF; if nothing arrives within `wait`
    seconds ($OJAS_STDIN_WAIT, default 5) it is left alone, so a caller that leaves an idle pipe
    open on stdin (some agent harnesses do) does not hang forever.
    """
    stream = sys.stdin if stream is None else stream
    if stream is None:
        return ""
    try:
        if stream.isatty():
            return ""
        fd = stream.fileno()
        mode = os.fstat(fd).st_mode
    except (AttributeError, OSError, ValueError):
        return ""  # no real stdin (closed, or replaced by a test harness)
    if stat.S_ISREG(mode):
        return stream.read()
    if not (stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)):
        return ""  # /dev/null and other devices
    if sys.platform != "win32":
        import select

        ready, _, _ = select.select([fd], [], [], _stdin_wait() if wait is None else wait)
        if not ready:
            return ""
    return stream.read()


def _read_text(arg: str, parser: argparse.ArgumentParser) -> str:
    if arg == "-":
        text = sys.stdin.read()
    else:
        text = arg
        context = piped_stdin()
        if context.strip():
            text = arg.rstrip("\n") + "\n\n" + context
    if not text.strip():
        parser.error("text is empty")
    return text


def _download(args) -> int:
    from . import download as D
    from .backends import DEFAULT_MODEL, auto_backend

    name = args.model or DEFAULT_MODEL
    backend = auto_backend() if args.backend == "auto" else args.backend
    if args.quant:
        quant = args.quant
    else:
        from .backends.llamacpp_backend import default_quant

        quant = default_quant()
    try:
        path = D.ensure(name, backend, quant)
    except FileNotFoundError as e:  # DownloadError, ModelHeld
        print(f"ojas: {e}", file=sys.stderr)
        return EXIT_ERROR
    files = D.select_assets(name, backend, quant)
    what = backend if backend in ("mlx", "all") else f"{backend}, {quant}"
    print(f"{name} ({what}) is in {path.parent}:")
    for a in files:
        print(f"  {a['dest']}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:  # argparse: 0 for --help/--version, 2 for usage errors
        return int(e.code or 0)
    if args.tier:
        print(tier_line())
        return EXIT_OK
    if args.cmd is None:
        parser.print_help(sys.stderr)
        return EXIT_USAGE
    if args.cmd == "download":
        return _download(args)
    if args.cmd == "mcp":
        from .mcp_server import serve

        return serve(model=args.model, backend=args.backend)
    try:
        text = _read_text(args.text, parser)
    except SystemExit as e:
        return int(e.code or EXIT_USAGE)

    from . import api

    try:
        if args.cmd == "gate":
            d = api.gate(text, model=args.model, backend=args.backend, threshold=args.threshold)
        else:
            d = api.label(text, labels=args.labels, pack=args.pack, model=args.model,
                          backend=args.backend, threshold=args.threshold)
    except (FileNotFoundError, ImportError, ValueError, RuntimeError, OSError) as e:
        print(f"ojas: {e}", file=sys.stderr)
        return EXIT_ERROR
    out = d.to_dict()
    print(json.dumps(out) if args.json else format_human(out))
    return EXIT_AMBIGUOUS if d.abstained else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
