# SPDX-License-Identifier: CC0-1.0
"""llama.cpp backend (GGUF, any CPU) via llama-cpp-python: `pip install 'ojas[cpu]'`.

Scoring: the prompt prefix is evaluated once; each continuation is then fed token by token on top
of the prefix's KV cache (the cache is rewound to the prefix between continuations), and its token
log-probs are summed. Consecutive calls also reuse the longest shared token prefix (the system
prompt), so a run of gate calls only evaluates each new user text.

Tokenization: llama.cpp's own tokenizer does not always agree with the tokenizer the MLX
backend and training use. For SmolLM2, transformers 5.x (which mlx_lm loads) drops the
tokenizer.json `Digits` pre-tokenizer, so a blank line before a digit is [198, 198] ("\n", "\n")
there and [1116] ("\n\n") in llama.cpp; logs, diffs and configs hit this all the time. So the
backend tokenizes with the serving tokenizer that scripts/export/export_gguf.py writes beside the
GGUFs as `<name>-tokenizer.json` (the training tokenizer, serialized) and feeds token ids. Without
that file it falls back to llama.cpp's tokenizer and warns.

Tier logic lives here too because the backend picks the quant: every machine runs ojas-gate-mini,
at Q8_0 wherever AVX2 or ARM exists and Q4_0 on SSE-only x86 (the only common quant with a fast SSSE3 kernel in ggml).
"""

from __future__ import annotations

import os
import platform
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

QUANTS = ("Q8_0", "Q4_0", "F16")
DEFAULT_CTX = int(os.environ.get("OJAS_CTX", "4096"))


# ---------------------------------------------------------------------------- machine and tier


def _flags_linux() -> set[str]:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()


def _flags_macos() -> set[str]:
    import subprocess

    out = set()
    for key in ("machdep.cpu.features", "machdep.cpu.leaf7_features"):
        try:
            r = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5,
                               check=False)
        except (OSError, subprocess.SubprocessError):
            continue
        out |= {w.lower().replace(".", "_") for w in r.stdout.split()}
    return out


def _flags_windows() -> set[str]:
    # IsProcessorFeaturePresent: PF_SSE3 13, PF_SSSE3 36, PF_SSE4_1 37, PF_SSE4_2 38,
    # PF_AVX 39, PF_AVX2 40, PF_AVX512F 41 (the last five need Windows 10 21H1 / 11).
    try:
        import ctypes

        present = ctypes.windll.kernel32.IsProcessorFeaturePresent  # type: ignore[attr-defined]
    except (ImportError, AttributeError, OSError):
        return set()
    names = {13: "pni", 36: "ssse3", 37: "sse4_1", 38: "sse4_2", 39: "avx", 40: "avx2",
             41: "avx512f"}
    return {n for code, n in names.items() if present(code)}


def _flags_numpy() -> set[str]:
    """numpy's runtime dispatch table, if numpy is already importable (it ships with 'cpu')."""
    try:
        try:
            from numpy._core._multiarray_umath import __cpu_features__ as feats
        except ImportError:
            from numpy.core._multiarray_umath import __cpu_features__ as feats
    except ImportError:
        return set()
    m = {"SSSE3": "ssse3", "SSE41": "sse4_1", "SSE42": "sse4_2", "AVX": "avx", "AVX2": "avx2",
         "FMA3": "fma", "F16C": "f16c", "AVX512F": "avx512f"}
    return {v for k, v in m.items() if feats.get(k)}


def cpu_flags() -> set[str]:
    """x86 SIMD flags in /proc/cpuinfo spelling (avx2, sse4_2, ...). Empty set means unknown.

    Linux: /proc/cpuinfo. macOS (Intel): sysctl. Windows: IsProcessorFeaturePresent. Any other
    platform, or when those give nothing: numpy's CPU feature table if numpy is installed.
    """
    if sys.platform.startswith("linux"):
        flags = _flags_linux()
    elif sys.platform == "darwin":
        flags = _flags_macos()
    elif sys.platform == "win32":
        flags = _flags_windows()
    else:
        flags = set()
    return flags or _flags_numpy()


def ram_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return 0.0


def pick_tier(machine: str | None = None, flags: set[str] | None = None,
              ram: float | None = None, plat: str | None = None) -> tuple[str, str, str]:
    """(model name, backend, quant) this machine should run. Arguments override detection (tests).

    Every machine runs ojas-gate-mini (v1.2.1; nano is held until the next trained release). Apple Silicon: MLX.
    Everywhere else llama.cpp at Q8_0, except SSE-only x86 (old Celerons), which gets Q4_0, the
    only common quant with a fast SSSE3 kernel in ggml. x86 whose flags could not be detected
    (empty set) is treated as AVX2: Q8_0 still runs on an SSE-only CPU, only slower, while
    wrongly picking Q4_0 would cost quality on most machines. `ram` is kept for callers; mini
    needs well under 1 GB.
    """
    machine = (machine or platform.machine()).lower()
    plat = plat or sys.platform
    flags = cpu_flags() if flags is None else flags
    if plat == "darwin" and machine in {"arm64", "aarch64"}:
        return "ojas-gate-mini", "mlx", "-"
    if machine in {"aarch64", "arm64"} or "avx2" in flags or not flags or plat == "darwin":
        return "ojas-gate-mini", "llamacpp", "Q8_0"
    return "ojas-gate-mini", "llamacpp", "Q4_0"


def default_quant() -> str:
    q = os.environ.get("OJAS_QUANT")
    if q:
        return q
    _, _, quant = pick_tier()
    return "Q8_0" if quant == "-" else quant


def find_gguf(model: str | Path, quant: str | None = None) -> Path:
    """Resolve a GGUF file: `model` is a .gguf file, or a model dir whose GGUFs sit inside it or
    beside it as `<name>-<QUANT>.gguf` (contract layout). Falls back to the other quant."""
    p = Path(model).expanduser()
    if p.is_file() and p.suffix == ".gguf":
        return p
    quant = quant or default_quant()
    order = [quant] + [q for q in QUANTS if q != quant]
    name = p.name
    meta = p / "ojas.json"
    if meta.is_file():
        import json

        try:
            name = json.loads(meta.read_text()).get("name") or name
        except ValueError:
            pass
    for q in order:
        for cand in (p / f"{name}-{q}.gguf", p.parent / f"{name}-{q}.gguf",
                     p / f"{p.name}-{q}.gguf", p.parent / f"{p.name}-{q}.gguf"):
            if cand.is_file():
                return cand
    if p.is_dir():
        hits = sorted(p.glob(f"*-{quant}.gguf")) or sorted(p.glob("*.gguf"))
        if hits:
            return hits[0]
    elif not p.exists():
        # A bare name or a Hugging Face repo id (development fallback to a base model): look for
        # `<repo name>-<QUANT>.gguf` in $OJAS_HOME/models and the repo's models/.
        home = Path(os.environ.get("OJAS_HOME") or Path.home() / ".cache" / "ojas") / "models"
        roots = [home, Path(__file__).resolve().parents[3] / "models"]
        stem = str(model).rstrip("/").split("/")[-1]
        for q in order:
            for root in roots:
                for s in dict.fromkeys((stem, stem.lower())):
                    cand = root / f"{s}-{q}.gguf"
                    if cand.is_file():
                        return cand
    raise FileNotFoundError(
        f"no GGUF for {p} (looked for {name}-{{{','.join(order)}}}.gguf inside and beside it); "
        "fetch the released one with `ojas download --backend llamacpp`, or export one with "
        "scripts/export/export_gguf.py"
    )


# ---------------------------------------------------------------------------- tokenizer


def gguf_stem(gguf: str | Path) -> str:
    """`smollm2-135m-instruct-Q8_0.gguf` -> `smollm2-135m-instruct` (the export's `<name>`)."""
    stem = Path(gguf).stem
    for q in QUANTS:
        if stem.lower().endswith("-" + q.lower()):
            return stem[: -len(q) - 1]
    return stem


def find_tokenizer(gguf: str | Path) -> Path | None:
    """The serving tokenizer for a GGUF: $OJAS_TOKENIZER, else `<name>-tokenizer.json` beside it."""
    env = os.environ.get("OJAS_TOKENIZER")
    if env:
        p = Path(env).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"OJAS_TOKENIZER={env} is not a file")
        return p
    cand = Path(gguf).with_name(f"{gguf_stem(gguf)}-tokenizer.json")
    return cand if cand.is_file() else None


_WARNED: set[str] = set()


def _warn_llama_tokenizer(gguf: Path) -> None:
    if str(gguf) in _WARNED:
        return
    _WARNED.add(str(gguf))
    import warnings

    warnings.warn(
        f"ojas: no {gguf_stem(gguf)}-tokenizer.json beside {gguf.name}; using llama.cpp's tokenizer, "
        "which can split whitespace before digits differently from the training tokenizer. "
        "Write it with: python scripts/export/export_gguf.py MODEL_DIR --tokenizer-only",
        stacklevel=3,
    )


# ---------------------------------------------------------------------------- backend


def _log_softmax(row):
    import numpy as np

    row = np.asarray(row, dtype=np.float64)
    m = row.max()
    return row - (m + np.log(np.exp(row - m).sum()))


class LlamaCppBackend:
    """`ojas.core.Backend` over a GGUF file with llama-cpp-python."""

    def __init__(self, model: str | Path, quant: str | None = None, n_ctx: int | None = None,
                 n_threads: int | None = None, verbose: bool = False):
        try:
            from llama_cpp import Llama
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise ImportError(
                "the llama.cpp backend needs llama-cpp-python: pip install 'ojas[cpu]'"
            ) from e
        self.path = find_gguf(model, quant)
        self.name = f"llamacpp:{self.path.name}"
        threads = n_threads or int(os.environ.get("OJAS_THREADS", "0")) or None
        kw = {"n_threads": threads} if threads else {}
        self.llm = Llama(model_path=str(self.path), n_ctx=n_ctx or DEFAULT_CTX, n_batch=512,
                         logits_all=False, verbose=verbose, **kw)
        self.n_ctx = self.llm.n_ctx()
        self._n_vocab = self.llm.n_vocab()
        self._hf = None
        tok_path = find_tokenizer(self.path)
        if tok_path is not None:
            try:
                from tokenizers import Tokenizer
            except ImportError as e:  # pragma: no cover - 'tokenizers' ships with ojas[cpu]
                raise ImportError(
                    f"{tok_path.name} needs the tokenizers package: pip install 'ojas[cpu]'"
                ) from e
            self._hf = Tokenizer.from_file(str(tok_path))
            if self._hf.get_vocab_size(with_added_tokens=True) > self._n_vocab:
                raise ValueError(f"{tok_path} has a larger vocabulary than {self.path.name}")
            self.tokenizer_source = f"hf:{tok_path}"
        else:
            _warn_llama_tokenizer(self.path)
            self.tokenizer_source = "llama.cpp"
        self._lock = threading.Lock()
        self._prefix: list[int] = []  # tokens whose KV is valid at positions [0, len)
        self._prefix_logprobs = None  # log-softmax of the logits after the last prefix token

    # -- tokenization: the serving tokenizer when present (same ids as MLX/training), else
    # llama.cpp's. Either way ChatML markers are special tokens, parsed as such.
    def _tok(self, text: str) -> list[int]:
        if self._hf is not None:
            return list(self._hf.encode(text, add_special_tokens=True).ids)
        return self.llm.tokenize(text.encode("utf-8"), add_bos=False, special=True)

    def count_tokens(self, text: str) -> int:
        return len(self._tok(text))

    def _last_logprobs(self):
        """Log-softmax of the logits after the last evaluated token. Read straight from the
        context: with logits_all=False llama-cpp-python does not keep them in `scores`."""
        import numpy as np

        ptr = self.llm._ctx.get_logits_ith(-1)
        return _log_softmax(np.ctypeslib.as_array(ptr, shape=(self._n_vocab,)).copy())

    def _eval_prefix(self, toks: list[int]) -> None:
        if toks == self._prefix and self._prefix_logprobs is not None:
            self.llm.n_tokens = len(toks)  # rewind past any continuation tokens
            return
        # longest common prefix with what is already in the cache, leaving >= 1 token to evaluate
        k = 0
        lim = min(len(toks) - 1, len(self._prefix), self.llm.n_tokens)
        while k < lim and toks[k] == self._prefix[k]:
            k += 1
        self.llm.n_tokens = k  # eval() drops KV cells from n_tokens on
        self.llm.eval(toks[k:])
        self._prefix = list(toks)
        self._prefix_logprobs = self._last_logprobs()

    def continuation_logprobs(self, prefix: str, continuations: Sequence[str]) -> list[float]:
        ptoks = self._tok(prefix)
        if not ptoks:
            raise ValueError("empty prefix")
        conts = []
        for c in continuations:
            full = self._tok(prefix + c)
            if full[: len(ptoks)] == ptoks and len(full) > len(ptoks):
                ctoks = full[len(ptoks):]
            else:  # tokenizer merged across the boundary; score the continuation on its own
                ctoks = self._tok(c)
            if not ctoks:
                raise ValueError(f"continuation {c!r} tokenizes to nothing")
            conts.append(ctoks)
        need = len(ptoks) + max(len(c) for c in conts)
        if need > self.n_ctx:
            raise ValueError(
                f"input is {need} tokens, over the context of {self.n_ctx}; shorten it or set "
                "OJAS_CTX"
            )
        with self._lock:
            self._eval_prefix(ptoks)
            out = []
            for ctoks in conts:
                lp = self._prefix_logprobs
                total = float(lp[ctoks[0]])
                self.llm.n_tokens = len(ptoks)
                for i in range(1, len(ctoks)):
                    self.llm.eval([ctoks[i - 1]])
                    total += float(self._last_logprobs()[ctoks[i]])
                out.append(total)
            self.llm.n_tokens = len(ptoks)
            return out


    def naive_logprobs(self, prefix: str, continuations: Sequence[str]) -> list[float]:
        """Reference: every continuation scored from an empty cache, token by token (tests)."""
        ptoks = self._tok(prefix)
        out = []
        with self._lock:
            for c in continuations:
                full = self._tok(prefix + c)
                ctoks = full[len(ptoks):] if full[: len(ptoks)] == ptoks else self._tok(c)
                self.llm.n_tokens = 0
                self.llm.eval(ptoks)
                total = 0.0
                for i, t in enumerate(ctoks):
                    if i:
                        self.llm.eval([ctoks[i - 1]])
                    total += float(self._last_logprobs()[t])
                out.append(total)
            self.llm.n_tokens = 0
            self._prefix, self._prefix_logprobs = [], None
        return out


def load(model: str | Path, **kw) -> LlamaCppBackend:
    return LlamaCppBackend(model, **kw)
