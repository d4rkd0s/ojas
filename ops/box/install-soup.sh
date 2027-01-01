#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Install Soup, the Ojas trainer from v1.3, on the GPU box in its own venv (~/ojas-soup).
# Pinned: a Soup upgrade is a new dependency to re-vet (scripts/soup/README.md, "Upgrading Soup").
set -eu
SOUP_VERSION="${SOUP_VERSION:-0.78.1}"
# Soup needs Python 3.11+; the box has 3.10, so uv fetches a standalone 3.12 for this venv only.
"$HOME/ojas/.venv/bin/pip" install -q uv
UV="$HOME/ojas/.venv/bin/uv"
"$UV" venv -q --python 3.12 "$HOME/ojas-soup"
VIRTUAL_ENV="$HOME/ojas-soup" "$UV" pip install -q "soup-cli[train]==${SOUP_VERSION}"
"$HOME/ojas-soup/bin/soup" version
"$HOME/ojas-soup/bin/python" - <<'PY'
import torch
assert torch.cuda.is_available(), "no CUDA: layer streaming needs an NVIDIA GPU"
print("cuda ok:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
PY
