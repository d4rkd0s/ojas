#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# CPU-only Linux proof: `ojas gate`, `ojas label`, the Python API and an MCP handshake + calls,
# with no GPU visible and the CPU build of llama-cpp-python (box_setup.sh, ~/ws-f/.venv-cpu,
# with ojas pip-installed into it). Uses the default model lookup (base-model GGUFs in
# ~/.cache/ojas/models until trained models ship). Latency on a shared box is indicative only.
set -uo pipefail
export CUDA_VISIBLE_DEVICES= PYTHONWARNINGS=ignore PATH="$HOME/ws-f/.venv-cpu/bin:$PATH"
T="timeout 300 flock /tmp/ojas-cpu.lock"
cd /tmp
echo "host: $(uname -srm), $(nproc) vCPU, $(python -V 2>&1), llama-cpp-python $(python -c \
  'import llama_cpp as l; print(l.__version__, "gpu_offload=%s" % l.llama_supports_gpu_offload())')"
ojas --tier
run() { echo "== ojas $*"; $T ojas "$@"; echo "exit=$?"; }
run gate "Does this diff change a public API?

-def load(path):
+def load(path, *, strict=False):"
printf 'Is this log line an error?\n\n2026-11-18 ERROR db: connection refused\n' > /tmp/ojas-f-in.txt
echo "== ojas gate --json - (stdin)"; $T ojas gate --json - < /tmp/ojas-f-in.txt; echo "exit=$?"
run gate --threshold 0.99 "Is 7 a prime number?"
run label --pack change-type "docs: fix typo in README"
run label --pack risk-level "Bump lodash from 4.17.20 to 4.17.21"
run label --labels "bug,feature request,question" "Login page throws a 500 after deploy"
echo "== usage error"; ojas label --labels onlyone x; echo "exit=$?"
echo "== Python API"
$T python - <<'EOF'
import sys, time, ojas
print("heavy modules after import ojas:", [m for m in ("llama_cpp", "numpy", "mlx") if m in sys.modules])
t = time.perf_counter(); d = ojas.gate("Is 7 a prime number?")
print("first call incl. load %.0f ms" % ((time.perf_counter() - t) * 1000), d.to_dict())
d = ojas.label("fix: handle None in parse()", pack="change-type")
print(d.answer, round(d.confidence, 3), d.meta.get("backend"), d.meta.get("model_source"))
print(ojas.label("Could you add dark mode?", labels=["bug report", "feature request", "documentation fix"]).to_dict())
EOF
echo "== MCP (official SDK client, ~/ws-f/.venv-mcpclient)"
$T "$HOME/ws-f/.venv-mcpclient/bin/python" -I "$(dirname "$0")/mcp_smoke.py" "$HOME/ws-f/.venv-cpu/bin/python"
