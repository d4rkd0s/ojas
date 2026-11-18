# SPDX-License-Identifier: CC0-1.0
"""Fail if a GGUF's rope base or context does not match the Hugging Face config it came from.

  python scripts/input_size/check_gguf.py model.gguf path/to/hf/config.json

Why: convert_hf_to_gguf.py reads `rope_theta` from the loaded config; under transformers 5.x it
moved into `rope_parameters`, an older converter silently omits `llama.rope.freq_base`, and
llama.cpp then uses 10000 instead of SmolLM2's 100000. Short prompts look fine; at 512 tokens
p(yes) was off by 0.18 on average (found 2026-11-18).
"""
import json
import sys

import gguf


def field(reader, key):
    f = reader.fields.get(key)
    return None if f is None else f.parts[f.data[0]].tolist()[0]


def main() -> int:
    path, cfg_path = sys.argv[1], sys.argv[2]
    with open(cfg_path) as f:
        cfg = json.load(f)
    want = cfg.get("rope_theta") or (cfg.get("rope_parameters") or {}).get("rope_theta") or 10000.0
    r = gguf.GGUFReader(path)
    arch = bytes(r.fields["general.architecture"].parts[-1]).decode()
    got = field(r, f"{arch}.rope.freq_base")
    ok_rope = got is not None and abs(got - want) < 1e-3 * want
    want_ctx = cfg.get("max_position_embeddings")
    got_ctx = field(r, f"{arch}.context_length")
    ok_ctx = want_ctx is None or got_ctx == want_ctx
    ok = ok_rope and ok_ctx
    print(f"{path}: rope.freq_base={got} config rope_theta={want}; context_length={got_ctx} "
          f"config max_position_embeddings={want_ctx} -> {'OK' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
