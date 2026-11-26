# SPDX-License-Identifier: CC0-1.0
"""Family `config`: configuration diffs (YAML, JSON, TOML, .env; probe: INI, Java .properties).

A config is sections of typed keys. The generator edits it, renders both versions with full context
(so section headers are always visible) and computes the answer from the structures:
- key_changed: yes iff the value at the named path differs (same key name in another section, a
  neighbouring key or a comment-only change are hard negatives);
- flag_on: yes iff the named boolean goes false -> true;
- port_changed: yes iff `<section>.port` differs (host or timeout changes, or another service's port,
  are hard negatives);
- timeout_up: yes iff some key whose name contains "timeout" gets a longer duration (units are
  normalised: "2m" -> "90s" is a decrease; retries, intervals and pool sizes are not timeouts).
"""

from __future__ import annotations

import json
import random
import re

from .base import Family, Names, case, file_diff

SERVICE_SECTIONS = {"A": ["server", "api", "metrics", "admin", "grpc", "web"], "B": None}
OTHER_SECTIONS = {"A": ["database", "cache", "worker", "logging", "http_client", "queue"], "B": None}
UNITS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}


def dur_seconds(v) -> float | None:
    m = re.fullmatch(r"(\d+)(ms|s|m|h)", str(v))
    return int(m.group(1)) * UNITS[m.group(2)] if m else None


def timeout_seconds(key: str, v) -> float | None:
    if isinstance(v, bool):
        return None
    if key.endswith("_ms") and isinstance(v, int):
        return v / 1000
    if key.endswith(("_seconds", "_secs")) and isinstance(v, int):
        return float(v)
    return dur_seconds(v)


def _dur(rng):
    return rng.choice(["500ms", "750ms", "2s", "5s", "10s", "15s", "30s", "45s", "60s", "90s", "2m", "5m", "10m", "1h"])


def _section_names(rng, n: Names, pool: str):
    if pool == "A":
        svc = rng.sample(SERVICE_SECTIONS["A"], 3)
        oth = rng.sample(OTHER_SECTIONS["A"], 3)
    else:
        svc = [f"{n.noun()}_{rng.choice(['service', 'relay', 'gateway', 'feed'])}" for _ in range(3)]
        oth = [f"{n.noun()}_{rng.choice(['store', 'pool', 'cache', 'jobs'])}" for _ in range(3)]
    return list(dict.fromkeys(svc)), list(dict.fromkeys(oth))


def build_config(rng: random.Random, n: Names, size: float) -> tuple[dict, list[str]]:
    svc, oth = _section_names(rng, n, n.pool)
    cfg: dict[str, dict] = {}
    for s in svc[: 1 + int(size * 2.5) + rng.randint(0, 1)]:
        d = {"host": rng.choice(["0.0.0.0", "127.0.0.1", f"{n.noun()}.internal", "localhost"]),
             "port": rng.choice([80, 443, 3000, 5000, 8000, 8080, 8081, 8443, 9000, 9090, 9100, 50051])}
        for k in rng.sample(["read_timeout", "write_timeout", "idle_timeout_ms", "max_connections", "tls_enabled"], rng.randint(1, 3)):
            d[k] = (rng.choice([100, 200, 500, 1000, 2500]) if k == "idle_timeout_ms" else _dur(rng) if "timeout" in k
                    else rng.choice([50, 100, 256, 512, 1024]) if k == "max_connections" else rng.choice([True, False]))
        cfg[s] = d
    for s in oth[: 1 + int(size * 2.5)]:
        d = {}
        for k in rng.sample(["pool_size", "connect_timeout", "statement_timeout_ms", "retries", "poll_interval", "ttl_seconds",
                             "level", "enabled", "request_timeout_seconds", "batch_size"], rng.randint(2, 4)):
            d[k] = {"pool_size": rng.choice([5, 10, 20, 50]), "connect_timeout": _dur(rng),
                    "statement_timeout_ms": rng.choice([1000, 5000, 15000, 30000]), "retries": rng.randint(0, 5),
                    "poll_interval": _dur(rng), "ttl_seconds": rng.choice([60, 300, 3600]), "level": rng.choice(["info", "debug", "warn"]),
                    "enabled": rng.choice([True, False]), "request_timeout_seconds": rng.choice([5, 10, 30, 60]),
                    "batch_size": rng.choice([10, 50, 100, 500])}[k]
        cfg[s] = d
    flags = {}
    for _ in range(rng.randint(1, 2 + int(size * 3))):
        flags[case([rng.choice(["enable", "use", "beta"]), n.noun()] + ([n.noun()] if rng.random() < 0.4 else []), "snake")] = rng.choice([True, False])
    cfg["features"] = flags
    order = list(cfg)
    rng.shuffle(order)
    return {k: cfg[k] for k in order}, svc


def fmt_val(v, fmt: str) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if fmt in ("toml",):
        return json.dumps(v)
    if fmt == "json":
        return json.dumps(v)
    return str(v)


def render(fmt: str, cfg: dict, comments: dict) -> str:
    out = []
    if fmt == "yaml":
        for s, d in cfg.items():
            out.append(f"{s}:")
            for k, v in d.items():
                if (s, k) in comments:
                    out.append(f"  # {comments[(s, k)]}")
                out.append(f"  {k}: {fmt_val(v, fmt)}")
    elif fmt == "json":
        return json.dumps(cfg, indent=2) + "\n"
    elif fmt in ("toml", "ini"):
        for i, (s, d) in enumerate(cfg.items()):
            if i:
                out.append("")
            out.append(f"[{s}]")
            for k, v in d.items():
                if (s, k) in comments:
                    out.append(f"# {comments[(s, k)]}" if fmt == "toml" else f"; {comments[(s, k)]}")
                out.append(f"{k} = {fmt_val(v, fmt)}")
    elif fmt in ("env", "properties"):
        for i, (s, d) in enumerate(cfg.items()):
            if i:
                out.append("")
            out.append(f"# {s}")
            for k, v in d.items():
                if (s, k) in comments:
                    out.append(f"# {comments[(s, k)]}")
                key = f"{s}_{k}".upper() if fmt == "env" else f"{s}.{k}"
                out.append(f"{key}={fmt_val(v, fmt)}")
    else:
        raise ValueError(fmt)
    return "\n".join(out) + "\n"


def path_name(fmt: str, s: str, k: str) -> str:
    if fmt == "env":
        return f"{s}_{k}".upper()
    if fmt == "ini":
        return f"{k} in the [{s}] section"
    return f"{s}.{k}"


FILES = {"yaml": ["config/app.yaml", "config/production.yml", "deploy/values.yaml", "settings.yaml"],
         "json": ["config/default.json", "appsettings.json", "config/production.json"],
         "toml": ["config.toml", "settings.toml", "config/app.toml"],
         "env": [".env", ".env.production", "deploy/app.env"],
         "ini": ["setup.cfg", "app.ini", "conf/service.ini"],
         "properties": ["src/main/resources/application.properties", "conf/app.properties"]}


def _new_value(rng, k, v):
    for _ in range(30):
        if isinstance(v, bool):
            return not v
        if isinstance(v, int):
            nv = v + rng.choice([-1, 1]) * rng.choice([1, 2, 5, 10, 100]) if k != "port" else rng.choice(
                [80, 443, 3000, 5000, 8000, 8080, 8081, 8443, 9000, 9090, 9100, 50051])
            if nv != v and nv > 0:
                return nv
        elif dur_seconds(v) is not None:
            nv = _dur(rng)
            if dur_seconds(nv) != dur_seconds(v):
                return nv
        else:
            nv = rng.choice(["info", "debug", "warn", "error"] if k == "level" else
                            ["0.0.0.0", "127.0.0.1", "10.0.0.12", "localhost", "10.20.4.7"])
            if nv != v:
                return nv
    return None


def make_config(rng: random.Random, names: Names, fmt: str, qid: str, want: str, size: float, probe: bool):
    cfg, svc = build_config(rng, names, size)
    after = json.loads(json.dumps(cfg))
    comments_b, comments_a = {}, {}
    keys = [(s, k) for s, d in cfg.items() for k in d]
    slots = {}

    def change(s, k, value=None):
        nv = value if value is not None else _new_value(rng, k, cfg[s][k])
        if nv is None:
            return False
        after[s][k] = nv
        return True

    def comment_edit():
        s, k = rng.choice(keys)
        if fmt == "json":
            return False
        comments_a[(s, k)] = rng.choice(["tuned after load test", "see runbook", "do not change without ops",
                                         "raised for the migration window"])
        return True

    if qid == "key_changed":
        s, k = rng.choice(keys)
        slots["K"] = path_name(fmt, s, k)
        if want == "yes":
            if not change(s, k):
                return None
        else:
            same = [(s2, k2) for s2, k2 in keys if k2 == k and s2 != s]
            sib = [(s2, k2) for s2, k2 in keys if s2 == s and k2 != k]
            sc = rng.choice(["same_name", "same_name", "sibling", "comment", "other"])
            if sc == "same_name" and same:
                if not change(*rng.choice(same)):
                    return None
            elif sc == "sibling" and sib:
                if not change(*rng.choice(sib)):
                    return None
            elif sc == "comment" and fmt != "json":
                comment_edit()
            else:
                rest = [x for x in keys if x != (s, k)]
                if not rest or not change(*rng.choice(rest)):
                    return None
        if rng.random() < 0.3:
            rest = [x for x in keys if x[1] != k]
            if rest:
                change(*rng.choice(rest))
        ans = cfg[s][k] != after[s][k]
    elif qid == "flag_on":
        bools = [(s, k) for s, k in keys if isinstance(cfg[s][k], bool)]
        if want == "yes":
            off = [x for x in bools if not cfg[x[0]][x[1]]]
            if not off:
                return None
            s, k = rng.choice(off)
            after[s][k] = True
        else:
            sc = rng.choice(["turn_off", "turn_off", "other_on", "untouched"])
            on = [x for x in bools if cfg[x[0]][x[1]]]
            off = [x for x in bools if not cfg[x[0]][x[1]]]
            if sc == "turn_off" and on:
                s, k = rng.choice(on)
                after[s][k] = False
            elif sc == "other_on" and len(off) >= 2:
                s, k = off[0]
                after[off[1][0]][off[1][1]] = True
            else:
                if not bools:
                    return None
                s, k = rng.choice(bools)
                rest = [x for x in keys if x != (s, k) and not isinstance(cfg[x[0]][x[1]], bool)]
                if not rest or not change(*rng.choice(rest)):
                    return None
        slots["F"] = path_name(fmt, s, k)
        ans = cfg[s][k] is False and after[s][k] is True
    elif qid == "port_changed":
        svcs = [s for s in cfg if "port" in cfg[s]]
        s = rng.choice(svcs)
        slots["S"] = s
        if want == "yes":
            if not change(s, "port"):
                return None
        else:
            sc = rng.choice(["host", "host", "other_port", "other_port", "timeout"])
            others = [o for o in svcs if o != s]
            if sc == "other_port" and others:
                change(rng.choice(others), "port")
            elif sc == "timeout" and any("timeout" in k for k in cfg[s]):
                change(s, rng.choice([k for k in cfg[s] if "timeout" in k]))
            else:
                change(s, "host")
        ans = cfg[s]["port"] != after[s]["port"]
    else:  # timeout_up
        tks = [(s, k) for s, k in keys if "timeout" in k]
        if not tks:
            return None
        s, k = rng.choice(tks)
        v = cfg[s][k]
        sec = timeout_seconds(k, v)
        if want == "yes":
            for _ in range(30):
                nv = _new_value(rng, k, v)
                if nv is not None and timeout_seconds(k, nv) > sec:
                    after[s][k] = nv
                    break
            else:
                return None
        else:
            sc = rng.choice(["decrease", "decrease", "non_timeout", "non_timeout"])
            if sc == "decrease":
                for _ in range(30):
                    nv = _new_value(rng, k, v)
                    if nv is not None and timeout_seconds(k, nv) < sec:
                        after[s][k] = nv
                        break
                else:
                    return None
            else:
                nt = [(s2, k2) for s2, k2 in keys if "timeout" not in k2 and isinstance(cfg[s2][k2], int) and not isinstance(cfg[s2][k2], bool) or k2 == "poll_interval"]
                if not nt:
                    return None
                s2, k2 = rng.choice(nt)
                if k2 == "poll_interval":
                    nv = rng.choice(["10m", "1h"])
                else:
                    nv = cfg[s2][k2] + rng.choice([1, 2, 5, 10])
                if nv == cfg[s2][k2]:
                    return None
                after[s2][k2] = nv
        ans = any(timeout_seconds(k2, after[s2][k2]) > timeout_seconds(k2, cfg[s2][k2]) for s2, k2 in tks)
    b = render(fmt, cfg, comments_b)
    a = render(fmt, after, comments_a)
    if a == b:
        return None
    art = file_diff(rng.choice(FILES[fmt]), b, a, rng, context=200)
    return slots, art, "yes" if ans else "no"


CONFIG = Family(
    name="config",
    formats=["yaml", "json", "toml", "env"],
    probe_formats=["ini", "properties"],
    questions={
        "key_changed": {
            "train": ["Does this diff change the {K} setting?", "Is the value of {K} changed here?",
                      "Does this change modify {K}?", "Is {K} set to a different value after this diff?"],
            "probe": ["After this edit, does {K} hold a different value?", "Was {K} edited in this config change?"],
        },
        "flag_on": {
            "train": ["Does this diff turn on {F}?", "Does this diff enable {F}?", "Is {F} switched on by this change?"],
            "probe": ["Is {F} going from disabled to enabled in this change?", "Does this change flip {F} to true?"],
        },
        "port_changed": {
            "train": ["Does this diff change the port {S} listens on?", "Is the {S} port changed here?",
                      "Does this change move {S} to a different port?"],
            "probe": ["Will {S} listen on a different port after this change?", "Is the listening port of {S} edited?"],
        },
        "timeout_up": {
            "train": ["Does this diff increase any timeout?", "Is any timeout made longer by this change?",
                      "Does this change raise a timeout value?"],
            "probe": ["After this change, is at least one timeout longer than before?",
                      "Does any timeout setting get a larger duration here?"],
        },
    },
    make=make_config,
)
