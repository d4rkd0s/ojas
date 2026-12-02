#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Install Soup, the Ojas trainer from v1.3, on the GPU box in its own venv (~/ojas-soup).
# Pinned: a Soup upgrade is a new dependency to re-vet (scripts/soup/README.md, "Upgrading Soup").
set -eu
SOUP_VERSION="${SOUP_VERSION:-0.78.1}"
python3 -m venv "$HOME/ojas-soup"
"$HOME/ojas-soup/bin/pip" install -q --upgrade pip
"$HOME/ojas-soup/bin/pip" install -q "soup-cli[train]==${SOUP_VERSION}"
"$HOME/ojas-soup/bin/soup" version
"$HOME/ojas-soup/bin/python" - <<'PY'
import torch
assert torch.cuda.is_available(), "no CUDA: layer streaming needs an NVIDIA GPU"
print("cuda ok:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
PY
