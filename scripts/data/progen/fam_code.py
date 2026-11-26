# SPDX-License-Identifier: CC0-1.0
"""Families that read source diffs: `sig` (function signatures) and `api` (public API removal).

Labels are computed by comparing the structured modules before and after the edit.
"""

from __future__ import annotations

import random

from .base import Family, Names
from .code import (
    PARAM_KINDS,
    SIG_KINDS,
    Gen,
    edit_body,
    edit_comment,
    make_module,
    module_diff,
    rename_local,
    sig_edit,
    src_path,
)

TRAIN_LANGS = ["py", "js", "ts", "go"]
PROBE_LANGS = ["rb", "java"]


def _distractor_file(lang: str, names: Names, rng: random.Random, probe: bool, used: set[str]) -> str:
    """A second file in the same change with a body-only edit (never a signature change)."""
    g = Gen(lang, names, rng)
    g.used |= used
    m = make_module(g, rng.choice([1, 2]))
    m2 = m.copy()
    f = rng.choice(m2.funcs)
    g.local_v, g.local_w, g.helper = "result", "values", "helper"
    edit_body(g, f)
    used |= g.used
    return module_diff(src_path(lang, names, probe, g), m, m2, rng)


def _call_args(gen: Gen, f) -> str:
    return ", ".join(p.name if gen.rng.random() < 0.5 else repr(gen.rng.choice([1, 5, 10])) for p in f.params
                     if p.default is None)


# ----------------------------------------------------------------------------------------- sig
def make_sig(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    lang = fmt
    gen = Gen(lang, names, rng)
    nf = 2 + int(size * 4)
    n_priv = rng.choice([0, 1, 1, 2]) if qid == "pub_params" else rng.choice([0, 0, 1])
    mod = make_module(gen, nf, n_private=min(n_priv, nf - 1))
    pubs = [f for f in mod.funcs if f.public]
    privs = [f for f in mod.funcs if not f.public]
    after = mod.copy()
    target = rng.choice(pubs if qid == "pub_params" or rng.random() < 0.8 else mod.funcs)
    t2 = after.find(target.name)
    others = [f for f in after.funcs if f.name != target.name]

    if qid == "sig_x":
        if want == "yes":
            kinds = [k for k in SIG_KINDS]
            rng.shuffle(kinds)
            if not any(sig_edit(gen, t2, k) for k in kinds):
                return None
            if rng.random() < 0.4:
                edit_body(gen, t2)
            if others and rng.random() < 0.3:
                edit_body(gen, rng.choice(others))
        else:
            sc = rng.choice(["body", "body", "comment", "other_sig", "other_sig", "call_site", "rename_local"])
            if sc == "body":
                edit_body(gen, t2)
            elif sc == "comment":
                edit_comment(gen, t2)
            elif sc == "rename_local":
                if not rename_local(gen, t2):
                    edit_body(gen, t2)
            elif sc in ("other_sig", "call_site"):
                if not others:
                    return None
                o = rng.choice(others)
                if sc == "other_sig":
                    kinds = list(SIG_KINDS)
                    rng.shuffle(kinds)
                    if not any(sig_edit(gen, o, k) for k in kinds):
                        return None
                    if rng.random() < 0.5:
                        edit_body(gen, t2)
                else:
                    call = f"{target.name}({_call_args(gen, target)})"
                    st = {"py": f"{gen.local_v} = {call}", "rb": f"{gen.local_v} = {call}",
                          "go": f"_ = {call}", "java": f"var tmp = {call};"}.get(lang, f"const tmp = {call};")
                    o.body.insert(rng.randrange(len(o.body)) if o.body else 0, st)
        answer = "yes" if mod.find(target.name).sig() != after.find(target.name).sig() else "no"
        slots = {"X": target.name}
    else:  # pub_params
        if want == "yes":
            kinds = list(PARAM_KINDS)
            rng.shuffle(kinds)
            if not any(sig_edit(gen, t2, k) for k in kinds):
                return None
            if rng.random() < 0.3:
                edit_body(gen, t2)
        else:
            sc = rng.choice(["private_sig", "private_sig", "body", "comment", "rename_local"])
            if sc == "private_sig":
                if not privs:
                    return None
                p2 = after.find(rng.choice(privs).name)
                kinds = list(PARAM_KINDS)
                rng.shuffle(kinds)
                if not any(sig_edit(gen, p2, k) for k in kinds):
                    return None
                if rng.random() < 0.4:
                    edit_body(gen, t2)
            elif sc == "body":
                edit_body(gen, t2)
            elif sc == "comment":
                edit_comment(gen, t2)
            elif not rename_local(gen, t2):
                edit_body(gen, t2)
        changed = any(f.public and f.param_sig() != after.find(f.name).param_sig() for f in mod.funcs)
        answer = "yes" if changed else "no"
        slots = {}
    path = src_path(lang, names, probe, gen)
    parts = [module_diff(path, mod, after, rng)]
    if rng.random() < 0.15 + 0.35 * size:
        parts.append(_distractor_file(lang, names, rng, probe, gen.used))
        if rng.random() < 0.5:
            parts.reverse()
    return slots, "\n".join(parts), answer


SIG = Family(
    name="sig",
    formats=TRAIN_LANGS,
    probe_formats=PROBE_LANGS,
    questions={
        "sig_x": {
            "train": ["Does this diff change the signature of {X}?",
                      "Does the signature of `{X}` change in this diff?",
                      "Is the signature of {X}() modified by this change?",
                      "Does this change alter the parameters or return type of {X}?",
                      "Will callers see a different signature for {X} after this diff?"],
            "probe": ["After this patch, is {X} declared with a different signature than before?",
                      "Has the declaration of {X} (its parameters, defaults or return type) changed in this patch?",
                      "Does applying this patch modify how {X} is declared?"],
        },
        "pub_params": {
            "train": ["Does this diff change any public function's parameters?",
                      "Are the parameters of any public function changed here?",
                      "Does this change modify the parameter list of a public function?",
                      "Does any exported or public function get different parameters in this diff?"],
            "probe": ["Would any public method's parameter list differ after this patch?",
                      "Does the patch alter the arguments accepted by a public function or method?"],
        },
    },
    make=make_sig,
)


# ----------------------------------------------------------------------------------------- api
def make_api(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    lang = fmt
    gen = Gen(lang, names, rng)
    nf = 3 + int(size * 4)
    mod = make_module(gen, nf, n_private=rng.choice([1, 1, 2]))
    after = mod.copy()
    pubs = [f for f in after.funcs if f.public]
    privs = [f for f in after.funcs if not f.public]
    if want == "yes":
        sc = rng.choice(["remove_pub", "remove_pub", "rename_pub", "make_private"])
        f = rng.choice(pubs)
        if sc == "remove_pub":
            after.funcs.remove(f)
            if privs and rng.random() < 0.3:
                edit_body(gen, rng.choice(privs))
        elif sc == "rename_pub":
            f.name = gen.fname(public=True)
        else:
            f.public = False
            if lang == "py":
                f.name = "_" + f.name
            elif lang == "go":
                f.name = f.name[0].lower() + f.name[1:]
    else:
        if qid == "break_import":  # behaviour of public code must not change in these
            sc = rng.choice(["remove_priv", "remove_priv", "rename_priv", "add_pub", "comment"])
        else:
            sc = rng.choice(["remove_priv", "remove_priv", "rename_priv", "add_pub", "body", "inline_priv"])
        if sc in ("remove_priv", "inline_priv", "rename_priv") and not privs:
            sc = "add_pub"
        if sc == "remove_priv":
            after.funcs.remove(rng.choice(privs))
        elif sc == "inline_priv":
            p = rng.choice(privs)
            after.funcs.remove(p)
            host = rng.choice(pubs)
            gen.local_v, gen.local_w, gen.helper = "result", "values", "helper"
            edit_body(gen, host)
        elif sc == "rename_priv":
            rng.choice(privs).name = gen.fname(public=False)
        elif sc == "add_pub":
            nf2 = gen.func(public=True)
            after.funcs.insert(rng.randrange(len(after.funcs) + 1), nf2)
        elif sc == "comment":
            edit_comment(gen, rng.choice(after.funcs))
        else:
            gen.local_v, gen.local_w, gen.helper = "result", "values", "helper"
            edit_body(gen, rng.choice(pubs))
    before_pub = {f.name for f in mod.funcs if f.public}
    after_pub = {f.name for f in after.funcs if f.public}
    answer = "yes" if before_pub - after_pub else "no"
    path = src_path(lang, names, probe, gen)
    parts = [module_diff(path, mod, after, rng)]
    if rng.random() < 0.1 + 0.3 * size:
        parts.append(_distractor_file(lang, names, rng, probe, gen.used))
        if rng.random() < 0.5:
            parts.reverse()
    return {}, "\n".join(parts), answer


API = Family(
    name="api",
    formats=TRAIN_LANGS,
    probe_formats=PROBE_LANGS,
    questions={
        "rm_pub": {
            "train": ["Does this diff remove or rename a public function?",
                      "Is any public function removed or renamed in this change?",
                      "Does this change drop a function from the module's public API?",
                      "Does this diff delete or rename anything that is exported?"],
            "probe": ["After this patch, is some previously public method no longer available under its old name?",
                      "Does the patch take away a public method or function?"],
        },
        "break_import": {
            "train": ["Could this diff break code that imports this module?",
                      "Would existing callers of this module's public functions break after this change?",
                      "Does this change break the module's public interface?"],
            "probe": ["Could other code that uses this class stop compiling or fail at call time because of this patch?",
                      "Is this patch a breaking change for users of the public API?"],
        },
    },
    make=make_api,
)
