# SPDX-License-Identifier: CC0-1.0
"""`ojas "question"` — placeholder CLI until weights exist.

Phase 4 of PLAN.md: detect CPU flags and RAM, pick a tier and quant, fetch the
SHA-pinned GGUF from the Hub, and run llama.cpp. For now it reports the tier
this machine would get.
"""

from __future__ import annotations

import argparse
import os
import platform
import sys

from . import __version__


def _cpu_flags() -> set[str]:
    if sys.platform == "linux":
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("flags"):
                        return set(line.split(":", 1)[1].split())
        except OSError:
            pass
    return set()


def _ram_gb() -> float:
    try:
        if hasattr(os, "sysconf"):
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        pass
    return 0.0


def pick_tier() -> tuple[str, str]:
    """Return (tier, quant) for this machine. Mirrors the tier table in PLAN.md."""
    machine = platform.machine().lower()
    flags = _cpu_flags()
    ram = _ram_gb()
    if sys.platform == "darwin" and machine in {"arm64", "aarch64"}:
        return "ojas", "Q8_0"
    if machine in {"aarch64", "arm64"}:
        return ("ojas", "Q8_0") if ram >= 6 else ("ojas-mini", "Q8_0")
    if "avx2" in flags:
        return ("ojas", "Q8_0") if ram >= 6 else ("ojas-mini", "Q8_0")
    # SSE-only x86: Q4_0 is the only quant with a fast SSSE3 kernel in ggml.
    return ("ojas-mini", "Q4_0") if ram >= 3.5 else ("ojas-nano", "Q4_0")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ojas", description="Terse local answers.")
    parser.add_argument("question", nargs="?", help="what to ask")
    parser.add_argument("--version", action="version", version=f"ojas {__version__}")
    parser.add_argument("--tier", action="store_true", help="show the tier this machine would run")
    args = parser.parse_args(argv)
    tier, quant = pick_tier()
    if args.tier or not args.question:
        print(f"ojas {__version__}: this machine would run {tier} at {quant}. No weights yet.")
        return 0
    print("Ojas has no trained weights yet. See PLAN.md.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
