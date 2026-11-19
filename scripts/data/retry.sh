#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# Retry a vLLM step until it completes: the T4 is shared with other workers, so engine start can fail
# for lack of free memory, and the box can reboot. Each step is resumable, so retrying is safe.
#   retry.sh <tries> python-args...
tries=$1; shift
for i in $(seq 1 "$tries"); do
  ~/venv-vllm/bin/python -u "$@"
  rc=$?
  [ "$rc" -eq 0 ] && exit 0
  echo "$(date +%T) attempt $i failed (exit $rc); retrying in 60 s" >&2
  sleep 60
done
exit 1
