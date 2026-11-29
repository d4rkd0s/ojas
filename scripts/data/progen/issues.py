# SPDX-License-Identifier: CC0-1.0
"""Caller-label items (task "label"): issue and ticket text with labels the caller supplies.

The engine serves `Engine.label(text, labels=[...])` with `prompt.build_prompt(text, options,
pack=None)`; these rows use exactly that shape: task "label", `options` = the caller's labels (2-5,
shuffled), `answer` = one of them or "Ambiguous Input".

Each issue is assembled from fragments of one intent, so its label follows from construction:
- bug: something that used to work or should work fails: reproduction steps, an error message, a
  regression after an update, observed vs expected behaviour (including bugs phrased as questions,
  "Why does X do nothing on Safari since the last update?");
- feature: a request for new behaviour ("Could we add", "It would be nice if", "Please support");
- question: asking how to do something that already works ("How do I", "Is it possible to");
- docs: a problem with the documentation itself (missing page, wrong example, typo).
The intent maps to one label in each label set. Docs issues are only drawn when the set has a docs
label. Ambiguous Input: texts that state no intent at all ("+1", "Any update on this?").
"""

from __future__ import annotations

import random

from . import VERSION
from .base import Names, case, h
from .base12 import AMB

INTENTS = ["bug", "feature", "question", "docs"]

# label sets: intent -> label. Train sets and probe-only sets do not share a set.
LABEL_SETS = {
    "train": [
        {"bug": "bug", "feature": "feature", "question": "question"},
        {"bug": "bug report", "feature": "feature request", "question": "support question", "docs": "documentation"},
        {"bug": "bug", "feature": "enhancement", "question": "question", "docs": "docs"},
        {"bug": "defect", "feature": "feature request", "question": "how-to question"},
        {"bug": "bug report", "feature": "feature request", "question": "question", "docs": "documentation request"},
        {"bug": "type: bug", "feature": "type: feature", "question": "type: question", "docs": "type: docs"},
        {"bug": "bug", "feature": "new feature", "question": "support"},
        {"bug": "broken", "feature": "idea", "question": "question", "docs": "docs"},
    ],
    "probe": [
        {"bug": "problem report", "feature": "new capability", "question": "usage help", "docs": "docs fix"},
        {"bug": "Bug", "feature": "Feature", "question": "Support"},
        {"bug": "kind/bug", "feature": "kind/feature", "question": "kind/support", "docs": "kind/documentation"},
        {"bug": "regression or defect", "feature": "feature idea", "question": "user question"},
    ],
}

PRODUCTS = {"A": ["checkout page", "export dialog", "search bar", "settings screen", "login form", "invoice view",
                  "dashboard", "upload button", "notification panel", "API client", "CLI", "mobile app", "sync job"],
            "B": ["star map", "harvest planner", "tide chart", "cargo manifest", "kiln timer", "hive monitor",
                  "orchard log", "ore ledger"]}
PLATFORMS = {"A": ["Safari 17", "Firefox 128", "Chrome on Android", "Edge", "iOS 18", "Windows 11", "macOS 15", "Ubuntu 24.04"],
             "B": ["an old iPad", "a Chromebook", "Fedora 41", "a Pixel tablet"]}
ACTIONS = {"A": ["export a report", "save the form", "upload a file", "reset my password", "add a coupon", "filter by date",
                 "switch the language", "invite a teammate", "download the invoice", "sort the table"],
           "B": ["log a harvest", "plot the tide", "weigh the cargo", "start the kiln", "tag a hive", "chart the orbit"]}

BUG = {
    "train": {
        "title": ["The {P} does nothing on {OS} after the last update", "The {P} crashes when I try to {A}", "Error when trying to {A}",
                  "Can't {A} since upgrading to {V}", "The {P} shows a blank page", "Regression: {P} broken in {V}",
                  "Why does the {P} do nothing on {OS} since the last update?", "The {P} returns 500 when I {A}"],
        "body": ["Steps to reproduce:\n1. Open the {P}\n2. Try to {A}\n3. {SYM}", "This worked in {V0} but fails in {V}.",
                 "Expected: it should {A}.\nActual: {SYM}", "I get this error:\n```\n{ERR}\n```",
                 "{SYM} every time, on {OS}.", "Since the last update the {P} {SYM2}."],
    },
    "probe": {
        "title": ["The {P} stopped responding on {OS}", "Broken since {V}: cannot {A}", "Is the {P} supposed to freeze when I {A}?"],
        "body": ["What happened: {SYM}\nWhat I expected: to {A}.", "Repro:\n- go to the {P}\n- {A}\n- {SYM}",
                 "Console output:\n```\n{ERR}\n```", "Fine on {V0}, broken on {V}."],
    },
}
FEATURE = {
    "train": {
        "title": ["Could we add a way to {A2}?", "Support for {FMT} export", "It would be nice if the {P} could {A2}",
                  "Feature: {A2} from the {P}", "Please add dark mode to the {P}", "Allow a bulk option to {A2}"],
        "body": ["It would be nice if I could {A2} directly from the {P}.", "Could we add an option to {A2}? Right now I do it by hand.",
                 "Please support {FMT} so we can {A2}.", "Our team would use this every day to {A2}.",
                 "Proposal: add a setting that lets users {A2}."],
    },
    "probe": {
        "title": ["Wish: let the {P} {A2}", "Request: {FMT} output for the {P}"],
        "body": ["I'd love a way to {A2} without leaving the {P}.", "Suggestion: a toggle to {A2}.", "Would you consider adding {FMT} support?"],
    },
}
QUESTION = {
    "train": {
        "title": ["How do I {A} from the {P}?", "Is it possible to {A2}?", "What is the recommended way to {A}?",
                  "Question about the {P}", "Can I {A2} with the {CLIENT}?"],
        "body": ["How do I {A} using the {P}? I couldn't figure it out.", "Is it possible to {A2}, or is there a setting for it?",
                 "What's the best way to {A} for a team of {N}?", "I'm new here. Can I {A2} with the {CLIENT}, and if so how?",
                 "Is there an example of how to {A}?"],
    },
    "probe": {
        "title": ["Help: where do I {A}?", "Best practice for using the {P}?"],
        "body": ["Where in the {P} do I go to {A}?", "Which setting should I use to {A2}?", "Any tips on how to {A} efficiently?"],
    },
}
DOCS = {
    "train": {
        "title": ["Docs: the {P} page is missing", "Typo in the {P} guide", "README example for {A} is outdated",
                  "Documentation for {CLIENT} is wrong"],
        "body": ["The docs page for the {P} returns 404.", "The guide says `{FLAG}` but the option is now called `{FLAG2}`.",
                 "There's a typo in the section on how to {A}.", "The README example for the {CLIENT} uses the old syntax.",
                 "The documentation does not explain how to {A}; please add a section."],
    },
    "probe": {
        "title": ["Guide for the {P} needs an update", "Broken link in the {CLIENT} docs"],
        "body": ["The tutorial still shows the old {P} screenshots.", "The docs link for `{FLAG}` goes nowhere.",
                 "The reference page lists `{FLAG}` but the code uses `{FLAG2}`."],
    },
}
NOISE = {"train": ["+1", "+1 from the {O} team", "Any update on this?", "Any update, @{U}?", "Bump. It has been {N} weeks.",
                   "Following.", "Thanks!", "Thanks @{U}!", "Closing in favour of #{I}.", "Duplicate of #{I}.", "cc @{U}",
                   "Is anyone looking at this?", "Any ETA?", "@{U} can you take a look?", "Moved to #{I}.",
                   "I'm out next week, so @{U} will follow up here.", "Same as #{I}, see the discussion there."],
         "probe": ["Subscribing.", "Ping @{U}.", "me too", "Still waiting on this one.", "Linking #{I} for context.",
                   "Reopening, see #{I}.", "Handing this over to @{U}."]}
INTENT_T = {"bug": BUG, "feature": FEATURE, "question": QUESTION, "docs": DOCS}
SYM = ["nothing happens", "the page goes blank", "the spinner never stops", "I get a 500 error", "the app crashes",
       "the button stays greyed out", "the request times out"]
SYM2 = ["no longer saves anything", "freezes after a few seconds", "throws an error", "shows the wrong totals"]
ERRS = ["TypeError: Cannot read properties of undefined (reading '{w}')", "ValueError: invalid literal for int() with base 10: '{w}'",
        "panic: runtime error: index out of range [3] with length 3", "NullPointerException at {W}Service.java:{n}",
        "HTTP 500 Internal Server Error (request id {n})"]
FMTS = ["CSV", "PDF", "Excel", "JSON", "Markdown", "iCal"]


def context(rng: random.Random, names: Names) -> dict:
    """Slot values for one issue (drawn once, so every fragment talks about the same thing)."""
    pool = names.pool
    w = names.noun()
    v = f"{rng.randint(1, 6)}.{rng.randint(1, 20)}.{rng.randint(0, 9)}"
    acts = rng.sample(ACTIONS[pool], 2)
    return dict(P=rng.choice(PRODUCTS[pool]), OS=rng.choice(PLATFORMS[pool]), A=acts[0], A2=acts[1], V=f"v{v}",
                V0=f"v{v.split('.')[0]}.{int(v.split('.')[1]) - 1}.0", SYM=rng.choice(SYM), SYM2=rng.choice(SYM2),
                ERR=rng.choice(ERRS).format(w=w, W=case([w], "pascal"), n=rng.randint(10, 9999)), FMT=rng.choice(FMTS),
                CLIENT=rng.choice(["Python client", "CLI", "REST API", "JavaScript SDK"]), N=rng.randint(3, 60),
                FLAG="--" + case(names.words(2), "kebab"), FLAG2="--" + case(names.words(2), "kebab"))


def fill(ctx: dict, t: str) -> str:
    s = t.format(**ctx)
    return s[0].upper() + s[1:] if s else s


def env_block(rng, names):
    return "\n".join(rng.sample([f"Version: {rng.randint(1, 6)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}",
                                 f"OS: {rng.choice(PLATFORMS[names.pool])}", f"Account: {names.org()}",
                                 f"Plan: {rng.choice(['free', 'team', 'enterprise'])}"], rng.randint(1, 3)))


def make_issue(rng: random.Random, names: Names, intent: str, side: str) -> str:
    T = INTENT_T[intent][side]
    ctx = context(rng, names)
    title = fill(ctx, rng.choice(T["title"]))
    body = [fill(ctx, b) for b in rng.sample(T["body"], rng.randint(1, min(3, len(T["body"]))))]
    if rng.random() < 0.35 and intent in ("bug", "question"):
        body.append(env_block(rng, names))
    if rng.random() < 0.2:
        body.append(rng.choice(["Thanks!", "Thanks for the great tool.", "Happy to help test.", ""]))
    style = rng.random()
    if style < 0.4:
        return f"{title}\n\n" + "\n\n".join(b for b in body if b)
    if style < 0.7:
        return f"Title: {title}\n\n" + "\n\n".join(b for b in body if b)
    return f"## {title}\n\n" + "\n\n".join(b for b in body if b)


def make_noise(rng, names, side):
    k = rng.choice([1, 1, 2])
    ctx = {"O": names.org(), "U": names.noun() + str(rng.randint(1, 99)), "N": rng.randint(2, 12), "I": rng.randint(10, 9999)}
    return " ".join(t.format(**ctx) for t in rng.sample(NOISE[side], k))


def label_variants(side: str) -> list[str]:
    """`issue:<set index>:<intent>` for train and `probe:issue:<set index>:<intent>` for probe."""
    out = []
    for i, ls in enumerate(LABEL_SETS[side]):
        for intent in list(ls) + ["amb"]:
            out.append(f"{'probe:' if side == 'probe' else ''}issue:s{i}:{intent}")
    return out


def split_label_variants() -> dict[str, list[str]]:
    """Train-side label variants split by hash into train/val/test, stratified per intent."""
    res = {"train": [], "val": [], "test": []}
    by: dict[str, list[str]] = {}
    for v in label_variants("train"):
        by.setdefault(v.rsplit(":", 1)[1], []).append(v)
    for intent, vs in by.items():
        vs = sorted(vs, key=lambda v: h("split12|" + v))
        nt = max(1, round(0.14 * len(vs)))
        nv = max(1, round(0.08 * len(vs)))
        res["test"] += vs[:nt]
        res["val"] += vs[nt:nt + nv]
        res["train"] += vs[nt + nv:]
    return res


def label_row(v: str, split: str, n: int, text: str, options: list[str], answer: str, tokens: int) -> dict:
    probe = v.startswith("probe:")
    return {
        "id": f"p12-issue-{split}-{n:05d}", "task": "label", "text": text, "options": options, "answer": answer,
        "ambiguous": answer == AMB, "teachers": {}, "agree": 1.0,
        "kind": "probe:issue" if probe else "progen:issue", "source": f"progen:issue@{VERSION} CC0",
        "label_source": "program", "family": "issue", "variant": v, "tokens": tokens,
    }


def make_label_item(rng: random.Random, v: str):
    """-> (text, options, answer)."""
    parts = v.split(":")
    probe = parts[0] == "probe"
    side = "probe" if probe else "train"
    si, intent = int(parts[-2][1:]), parts[-1]
    ls = LABEL_SETS[side][si]
    names = Names("B" if probe else "A", rng)
    opts = list(ls.values())
    rng.shuffle(opts)
    if intent == "amb":
        return make_noise(rng, names, side), opts, AMB
    return make_issue(rng, names, intent, side), opts, ls[intent]
