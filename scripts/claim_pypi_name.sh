#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Publish the placeholder `ojas` release to PyPI to hold the name.
# Needs a PyPI API token stored in Keychain once:
#   security add-generic-password -a "$USER" -s pypi-token -w 'pypi-...'
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
TOKEN="$(security find-generic-password -s pypi-token -w)"
.venv/bin/pip install -q build twine
rm -rf dist
.venv/bin/python -m build -q
.venv/bin/twine check dist/*
TWINE_USERNAME=__token__ TWINE_PASSWORD="$TOKEN" .venv/bin/twine upload --non-interactive dist/*
echo "Claimed: https://pypi.org/project/ojas/"
