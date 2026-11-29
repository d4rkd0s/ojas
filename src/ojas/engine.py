# SPDX-License-Identifier: CC0-1.0
"""The Ojas decision engine: gate (yes/no) and label decisions with calibrated abstention.

    from ojas.engine import Engine
    e = Engine()                                   # ojas-gate-mini, MLX on Apple Silicon
    e.gate("Does this diff change a public API? <diff>")          -> Decision(answer="yes", ...)
    e.label("<commit message and diff>", pack="change-type")      -> Decision(answer="refactor", ...)
    e.label("<issue text>", labels=["bug", "feature request", "docs"])

Scoring: every option is scored as the summed log-probability of `continuation(option)` (the
option followed by the end token) after the shared prompt (`ojas.prompt.build_prompt`); a softmax
over the option scores gives probabilities; below the threshold the engine abstains with
`Ambiguous Input`. The prompt prefix is evaluated once per decision and every option is scored
against that cache, so multi-word labels cost little extra.

Engine options (see docs in `Engine.__init__`):
- `scoring="auto"` (default), `"sum"` or `"mean"` (length-normalised: sum / continuation tokens).
  "auto" scores the gate and built-in packs by sum (what training's cross-entropy over option
  scores optimises) and caller-supplied labels, which no model is trained on, by mean. One rule
  (`Engine._mode`) serves score(), gate() and label(): an option list equal to the gate's or a
  named built-in pack's is scored by sum (so caller labels ["yes", "no"] score like the gate),
  any other list by mean; score() and label() always agree on the same options.
- `calibrate=False` (default) or True: contextual calibration. The same options are scored for a
  content-free input ("N/A"); its probabilities are divided out (scores minus log prior). The
  prior is cached per (options, pack).

Measured check behind the defaults (2026-11-18, base SmolLM2-135M-Instruct, MLX float32, 200
random BoolQ validation items as a yes/no gate and 200 AG News test items with the labels
world / sports / business / "science and technology"; dev measurement only, not training data):

| task | scoring | calibrate | accuracy | ECE |
|---|---|---|---|---|
| gate | sum | no | 0.53 | 0.159 |
| gate | sum | yes | 0.55 | 0.235 |
| gate | mean | no | 0.53 | 0.074 |
| gate | mean | yes | 0.55 | 0.106 |
| 4 labels | sum | no | 0.205 (always "world") | 0.772 |
| 4 labels | sum | yes | 0.265 | 0.420 |
| 4 labels | mean | no | **0.330** | **0.150** |
| 4 labels | mean | yes | 0.300 | 0.180 |

The base model is near chance either way (it has not been trained to decide). Sum scoring
punishes multi-token labels (the 4-word label lost every item to "world"); mean fixes that, so
untrained caller labels use mean. Calibration did not help consistently, so it is off. Gate
options have equal token length, so sum vs mean only rescales confidence there (mean = a softmax
temperature of 2); the gate keeps sum to match training, and its threshold is tuned on held-out
data (workstream C) for whichever scale it is served with. ojas.json `"scoring"` can override.

Input guard: input longer than `max_input_tokens` (counted on the caller's text, not the fixed
system prompt) is cut to fit, keeping the question whole and the head and tail of the context.
What happened is recorded in `Decision.meta["input"]`.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

from ojas.core import AMBIGUOUS, Decision, decide, softmax
from ojas.prompt import GATE_OPTIONS, build_prompt, continuation

# Until workstream A reports the measured safe maximum.
DEFAULT_MAX_INPUT_TOKENS = 2048
# Smallest allowed input limit: below this the question plus the cut marker cannot fit.
MIN_INPUT_TOKENS = 32
# Used only when neither the caller nor the model's ojas.json gives a threshold.
DEFAULT_THRESHOLDS = {"gate": 0.7, "label": 0.5}
CONTENT_FREE = "N/A"
MIN_LABELS, MAX_LABELS, MAX_LABEL_CHARS = 2, 20, 100
SCORING = ("auto", "sum", "mean")
TRUNC_MARK = "\n[... {n} tokens cut ...]\n"


# --- packs ------------------------------------------------------------------------------------
def list_packs() -> list[str]:
    root = resources.files("ojas.packs")
    return sorted(p.name[:-5] for p in root.iterdir() if p.name.endswith(".json"))


def load_pack(name: str) -> dict:
    """A built-in pack: {"name", "description", "labels": [{"label", "description"}], ...}."""
    if name not in list_packs():
        raise ValueError(f"unknown pack {name!r}; built-in packs: {', '.join(list_packs())}")
    data = json.loads(resources.files("ojas.packs").joinpath(f"{name}.json").read_text())
    data["options"] = [entry["label"] for entry in data["labels"]]
    return data


def validate_labels(labels: Sequence[str] | str) -> list[str]:
    """Caller-supplied labels: 2-20, unique (case-insensitive), single-line, non-empty."""
    if isinstance(labels, str):
        labels = labels.split(",")
    out = [str(x).strip() for x in labels]
    if not MIN_LABELS <= len(out) <= MAX_LABELS:
        raise ValueError(f"need {MIN_LABELS}-{MAX_LABELS} labels, got {len(out)}")
    seen = set()
    for lab in out:
        if not lab:
            raise ValueError("labels must not be empty")
        if "\n" in lab or "\r" in lab:
            raise ValueError(f"label {lab!r} contains a newline")
        if len(lab) > MAX_LABEL_CHARS:
            raise ValueError(f"label longer than {MAX_LABEL_CHARS} characters: {lab[:40]!r}...")
        if "<|" in lab or "|>" in lab:
            raise ValueError(f"label {lab!r} contains a special-token marker")
        if lab.lower() == AMBIGUOUS.lower():
            raise ValueError(f"{AMBIGUOUS!r} is reserved")
        if lab.lower() in seen:
            raise ValueError(f"duplicate label {lab!r}")
        seen.add(lab.lower())
    return out


# --- input guard ------------------------------------------------------------------------------
def split_question(text: str) -> tuple[str, str, str]:
    """(question, context, where) where `where` is "first" or "last".

    The question is the first paragraph (up to a blank line) unless only the last paragraph asks
    something ('?'); a single-paragraph text uses its first line.
    """
    t = text.strip()
    paras = t.split("\n\n")
    if len(paras) == 1:
        first, _, rest = t.partition("\n")
        return first, rest, "first"
    if "?" not in paras[0] and "?" in paras[-1]:
        return paras[-1], "\n\n".join(paras[:-1]), "last"
    return paras[0], "\n\n".join(paras[1:]), "first"


def _fit_chars(s: str, budget: int, count, from_end: bool) -> str:
    """Longest head (or tail) of `s` with at most `budget` tokens, cut at a line end if close."""
    if budget <= 0 or not s:
        return ""
    lo, hi = 0, len(s)
    while lo < hi:  # largest n with count(piece(n)) <= budget
        mid = (lo + hi + 1) // 2
        piece = s[len(s) - mid :] if from_end else s[:mid]
        if count(piece) <= budget:
            lo = mid
        else:
            hi = mid - 1
    piece = s[len(s) - lo :] if from_end else s[:lo]
    # Prefer a clean line boundary when one is within the last 20 % of the kept piece.
    slack = max(1, len(piece) // 5)
    if from_end:
        cut = piece.find("\n", 0, slack)
        return piece[cut + 1 :] if cut >= 0 else piece
    cut = piece.rfind("\n", len(piece) - slack)
    return piece[:cut] if cut > 0 else piece


def fit_input(text: str, count, max_tokens: int) -> tuple[str, dict]:
    """Cut `text` to `max_tokens` (by `count`), keeping the question and context head + tail."""
    if max_tokens < MIN_INPUT_TOKENS:
        raise ValueError(f"max_input_tokens must be at least {MIN_INPUT_TOKENS}, got {max_tokens}")
    text = text.strip()
    # Byte-level BPE never yields more tokens than UTF-8 bytes, so a text with no more bytes than
    # the limit needs no count. (Characters are not enough: emoji and CJK cost 2-3 tokens each.)
    if len(text.encode("utf-8")) <= max_tokens:
        return text, {"truncated": False, "max_tokens": max_tokens}
    n = count(text)
    if n <= max_tokens:
        return text, {"truncated": False, "tokens": n, "max_tokens": max_tokens}
    q, ctx, where = split_question(text)
    qn = count(q)
    mark_cost = count(TRUNC_MARK.format(n=n)) + 4
    if qn > max_tokens // 2:  # no usable question split: plain head + tail of the whole text
        q, ctx, where, qn = "", text, "none", 0
    budget = max_tokens - qn - mark_cost - (2 if q else 0)
    ctx_n = count(ctx)
    for _ in range(4):  # joins can tokenize a little differently; shrink until it fits
        head = _fit_chars(ctx, budget // 2, count, from_end=False)
        tail = _fit_chars(ctx[len(head) :], budget - count(head), count, from_end=True)
        cut = max(0, ctx_n - count(head) - count(tail))
        body = head + TRUNC_MARK.format(n=cut) + tail
        if where == "first":
            out = f"{q}\n\n{body}"
        elif where == "last":
            out = f"{body}\n\n{q}"
        else:
            out = body
        over = count(out) - max_tokens
        if over <= 0:
            break
        budget -= over + 2
    strategy = "question+head+tail" if q else "head+tail"
    kept = count(out)
    if kept > max_tokens:  # last resort (tiny limits, odd tokenizers): a plain head that fits
        out = _fit_chars(text, max_tokens, count, from_end=False)
        kept, strategy, where = count(out), "head", "none"
    if kept > max_tokens:
        raise ValueError(f"input guard could not fit the text in {max_tokens} tokens")
    meta = {
        "truncated": True,
        "tokens": n,
        "kept_tokens": kept,
        "max_tokens": max_tokens,
        "strategy": strategy,
        "question": where,
    }
    return out, meta


# --- engine -----------------------------------------------------------------------------------
class Engine:
    def __init__(
        self,
        model: str | Path | None = None,
        backend: str = "auto",
        *,
        threshold: float | None = None,
        scoring: str | None = None,
        calibrate: bool = False,
        max_input_tokens: int | None = None,
        warmup: bool = True,
        _backend=None,
    ):
        """Load a model once; decide many times.

        model: name, directory, .gguf file or (dev) HF repo id; lookup per ojas.backends.
        backend: "auto" | "mlx" | "llamacpp".
        threshold: abstain below this top probability; overrides ojas.json. A float, or a dict
            keyed by "gate", "label" or a pack name.
        scoring: "auto" (default: "sum" for the gate and built-in packs, "mean" for caller
            labels), "sum" (summed log-prob) or "mean" (per-token mean). ojas.json "scoring"
            sets the model's default.
        calibrate: contextual calibration against a content-free input.
        max_input_tokens: input guard; default ojas.json "max_input_tokens" or 2048.
        warmup: run one tiny decision so the first real call is not slowed by kernel setup.
        _backend: an already-loaded Backend (tests, or sharing one model between engines).
        """
        from ojas import backends as B

        if _backend is not None:
            self.ref = B.ModelRef(name=getattr(_backend, "name", "custom"), path="", source="given")
            self.backend = _backend
        else:
            self.ref = B.resolve_model(model, backend=backend)
            self.backend = B.load(self.ref.path, backend)
        self.config = self.ref.config
        # Per-task temperature fitted on val by scripts/train (ojas.json "temperature"); when a model
        # has one, its thresholds were tuned on the tempered scores ("threshold_calibrated").
        self.temperature = {
            k: float(v) for k, v in (self.config.get("temperature") or {}).items() if float(v) > 0
        }
        model_thr = self.config.get("threshold")
        if self.temperature and self.config.get("threshold_calibrated") is not None:
            model_thr = self.config["threshold_calibrated"]
        self.thresholds = dict(DEFAULT_THRESHOLDS)
        for src in (model_thr, threshold):
            if isinstance(src, dict):
                self.thresholds.update({k: float(v) for k, v in src.items()})
            elif src is not None:
                self.thresholds = {k: float(src) for k in self.thresholds}
                self.thresholds["*"] = float(src)
        for t in self.thresholds.values():
            if not 0.0 <= t <= 1.0:
                raise ValueError(f"threshold must be between 0 and 1, got {t}")
        self.scoring = scoring or self.config.get("scoring") or "auto"
        if self.scoring not in SCORING:
            raise ValueError(f"scoring must be one of {SCORING}, got {self.scoring!r}")
        self.calibrate = calibrate
        self.max_input_tokens = int(
            max_input_tokens or self.config.get("max_input_tokens") or DEFAULT_MAX_INPUT_TOKENS
        )
        if self.max_input_tokens < MIN_INPUT_TOKENS:
            raise ValueError(
                f"max_input_tokens must be at least {MIN_INPUT_TOKENS}, got {self.max_input_tokens}"
            )
        self._priors: dict[tuple, list[float]] = {}
        if warmup and _backend is None:
            self.score("ok?", GATE_OPTIONS)

    # --- public API ---------------------------------------------------------------------------
    def score(self, text: str, options: Sequence[str], pack: str | None = None) -> list[float]:
        """Per-option scores (log-prob space, softmax-ready) for `text`, after the input guard.

        With scoring="auto", options equal to the gate's or a built-in pack's use "sum", any
        other option list "mean".
        """
        options = list(options)
        return self._score(text, options, pack, self._mode(options, pack))[0]

    def gate(self, text: str, threshold: float | None = None) -> Decision:
        opts = list(GATE_OPTIONS)
        return self._decide(text, opts, None, self._threshold("gate", threshold), "gate", "sum")

    def label(
        self,
        text: str,
        labels: Sequence[str] | str | None = None,
        pack: str | None = None,
        threshold: float | None = None,
    ) -> Decision:
        if (labels is None) == (pack is None):
            raise ValueError("give exactly one of labels= or pack=")
        if pack is not None:
            options = load_pack(pack)["options"]
            key = pack
        else:
            options = validate_labels(labels)
            key = "label"
        mode = self._mode(options, pack)  # same rule as score(), so both agree on probabilities
        return self._decide(text, options, pack, self._threshold(key, threshold), key, mode)

    # --- internals ----------------------------------------------------------------------------
    def _threshold(self, key: str, given: float | None) -> float:
        if given is not None:
            t = float(given)
            if not 0.0 <= t <= 1.0:
                raise ValueError(f"threshold must be between 0 and 1, got {t}")
            return t
        if key in self.thresholds:
            return self.thresholds[key]
        if "*" in self.thresholds:
            return self.thresholds["*"]
        return self.thresholds["gate" if key == "gate" else "label"]

    def _mode(self, options: list[str], pack: str | None) -> str:
        """Scoring mode for an option list, resolving "auto"."""
        if self.scoring != "auto":
            return self.scoring
        if options == list(GATE_OPTIONS):
            return "sum"
        if pack is not None and pack in list_packs() and options == load_pack(pack)["options"]:
            return "sum"
        return "mean"

    def _raw(self, text: str, options: list[str], pack: str | None, mode: str) -> list[float]:
        prefix = build_prompt(text, options, pack)
        conts = [continuation(o) for o in options]
        scores = self.backend.continuation_logprobs(prefix, conts)
        if mode == "mean":
            lens = self._lengths(prefix, conts)
            scores = [s / n for s, n in zip(scores, lens)]
        return list(scores)

    def _lengths(self, prefix: str, conts: list[str]) -> list[int]:
        fn = getattr(self.backend, "continuation_lengths", None)
        if fn is not None:
            return fn(prefix, conts)
        base = self.backend.count_tokens(prefix)
        return [max(1, self.backend.count_tokens(prefix + c) - base) for c in conts]

    def _prior(self, options: list[str], pack: str | None, mode: str) -> list[float]:
        key = (tuple(options), pack, mode)
        if key not in self._priors:
            p = softmax(self._raw(CONTENT_FREE, options, pack, mode))
            self._priors[key] = [math.log(max(x, 1e-12)) for x in p]
        return self._priors[key]

    def _score(
        self, text: str, options: list[str], pack: str | None, mode: str
    ) -> tuple[list[float], dict]:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        fitted, meta = fit_input(text, self.backend.count_tokens, self.max_input_tokens)
        scores = self._raw(fitted, options, pack, mode)
        if self.calibrate:
            scores = [s - p for s, p in zip(scores, self._prior(options, pack, mode))]
        temp = self._temperature(options, pack)
        if temp != 1.0:
            scores = [s / temp for s in scores]
            meta = {**meta, "temperature": temp}
        return scores, meta

    def _temperature(self, options: list[str], pack: str | None) -> float:
        """Fitted temperature for the gate or a built-in pack; caller labels are left as they are."""
        if not self.temperature:
            return 1.0
        if pack is not None:
            return self.temperature.get(pack, 1.0)
        if options == list(GATE_OPTIONS):
            return self.temperature.get("gate", 1.0)
        return 1.0

    def _decide(self, text, options, pack, threshold, task, auto_mode) -> Decision:
        t0 = time.perf_counter()
        mode = auto_mode if self.scoring == "auto" else self.scoring
        scores, inp = self._score(text, options, pack, mode)
        d = decide(options, scores, threshold)
        d.ms = (time.perf_counter() - t0) * 1000.0
        d.meta = {
            "task": task,
            "model": self.ref.name,
            "model_source": self.ref.source,
            "backend": getattr(self.backend, "name", "?"),
            "scoring": mode,
            "calibrated": self.calibrate,
            "scores": scores,
            "input": inp,
        }
        return d
