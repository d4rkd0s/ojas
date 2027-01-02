#!/bin/bash
# SPDX-License-Identifier: CC0-1.0
# One Soup training round on the GPU box, unattended and resumable (docs/ROUNDS.md, ops/box/README.md).
#
#   soup-round.sh <workspace>/round.env        (bin/ojas-round writes the env file and queues this)
#
# Steps, each leaving a marker in <workspace>/.done and skipped when done:
#   preflight  GPU present, Soup sees CUDA, finalize.py works end to end on a tiny probe run
#   pairs      scripts/soup/make_data.py: Ojas rows -> preference pairs, inputs cut as the engine cuts them
#   train      soup train (resumes from its last checkpoint after a power-off)
#   finalize   scripts/soup/finalize.py: fuse checkpoints, keep the best on Ojas val, calibrate, self-check
#              (tolerance 0.05: CUDA MLX batch scoring differs from single-item scoring by ~2e-2; v1.2.1
#              shipped at 1.92e-2. The evals score through the real engine, so the gate sees what ships.)
#   eval-*     scripts/eval/run_eval.py on the five fixed gold sets (candidate only; the baseline's saved
#              predictions are copied in)
#   gate       scripts/eval/release_gate.py, matched coverage plus the honesty rules
#   spot       scripts/eval/spot.py, hand-written everyday questions
# Then writes cost.json and hands off to ojas-chain-done, which powers the box off.
# A failed step ends the chain with what it has (no retry loops that spend money).
set -u
ENV="${1:?usage: soup-round.sh <workspace>/round.env}"
# shellcheck disable=SC1090
. "$ENV"
: "${NAME:?}" "${DATA:?}" "${CONFIG:?}" "${SIZE:?}" "${BASELINE_LABEL:?}" "${BASELINE_EVAL:?}" "${BASELINE_MODEL:?}"
GATE_ARGS="${GATE_ARGS:-}"
OBJECTIVE="${OBJECTIVE:-pairs}"   # make_data.py --objective: pairs (orpo/simpo) or sft (full fine-tune)
PROBE_RUN="${PROBE_RUN:-/home/ubuntu/ojas/models/.soup/cpu-probe}"
H=/home/ubuntu; OD=$H/ojas-data
W="$(cd "$(dirname "$ENV")" && pwd)"; cd "$W" || exit 1
mkdir -p .done data/eval; L=$W/data/eval/chain.log
export PYTHONPATH=src SOUP=$H/ojas-soup/bin/soup HF_HUB_DISABLE_TELEMETRY=1 TRL_EXPERIMENTAL_SILENCE=1
PY=$H/ojas/.venv/bin/python
LABEL="$SIZE $NAME"
RUN="$W/$(awk '/^output:/{print $2}' "$CONFIG")"
BASE="$(awk '/^base:/{print $2}' "$CONFIG")"
log(){ echo "$(date -u +%FT%TZ) $*" >> "$L"; }
step(){ [ -f ".done/$1" ]; }
mark(){ touch ".done/$1"; }
finish(){  # finish "<message>": cost record, results, power off
  seg_end
  python3 - "$W" <<'PY' >> "$L" 2>&1
import json, sys, time, urllib.request
w = sys.argv[1]
def imds(path):
    try:
        tok = urllib.request.urlopen(urllib.request.Request("http://169.254.169.254/latest/api/token",
              method="PUT", headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"}), timeout=2).read().decode()
        return urllib.request.urlopen(urllib.request.Request("http://169.254.169.254/latest/meta-data/" + path,
              headers={"X-aws-ec2-metadata-token": tok}), timeout=2).read().decode()
    except Exception:
        return "?"
PRICE = {"g6.xlarge": 0.8048, "g5.xlarge": 1.006, "g4dn.xlarge": 0.526, "m6i.large": 0.096}  # us-east-1 on-demand
segs = [json.loads(l) for l in open(f"{w}/data/eval/segments.jsonl")] if __import__("os").path.exists(f"{w}/data/eval/segments.jsonl") else []
hours = sum((s.get("end") or time.time()) - s["start"] for s in segs) / 3600
itype = imds("instance-type")
json.dump({"instance_type": itype, "hours": round(hours, 3), "usd_per_hour": PRICE.get(itype),
           "usd": round(hours * PRICE.get(itype, 1.006), 2), "segments": segs},
          open(f"{w}/data/eval/cost.json", "w"), indent=1)
print("cost", round(hours, 2), "h on", itype)
PY
  cp "$ENV" data/eval/round.env
  log "finish: $1"
  ojas-chain-done "$W/data/eval" "results/$NAME" "$NAME: $1"
  exit 0
}
# Time on the box, per boot, for cost.json (a resumed chain adds a segment).
seg_start(){ python3 -c "import json,time;print(json.dumps({'start':time.time(),'end':None}))" >> data/eval/segments.jsonl; }
seg_end(){ python3 - "$W/data/eval/segments.jsonl" <<'PY'
import json, sys, time
p = sys.argv[1]
rows = [json.loads(l) for l in open(p)]
if rows and rows[-1]["end"] is None:
    rows[-1]["end"] = time.time()
open(p, "w").write("".join(json.dumps(r) + "\n" for r in rows))
PY
}
seg_start
log "start $NAME (resume-safe): data $DATA, config $CONFIG, base $BASE"

# Money cap: CAP_HOURS of box time across every boot of this chain. At the cap the queue is cleared first,
# so the nightly resume cannot start it again, then the box powers off; results so far stay on its disk.
if [ -n "${CAP_HOURS:-}" ]; then
  left=$(python3 - "$W/data/eval/segments.jsonl" "$CAP_HOURS" <<'PY'
import json, sys, time
used = sum((r["end"] or time.time()) - r["start"] for r in map(json.loads, open(sys.argv[1])))
print(max(0, int(float(sys.argv[2]) * 3600 - used)))
PY
)
  [ "$left" -le 60 ] && finish "stopped at the money cap ($CAP_HOURS h of box time)"
  sudo systemctl stop ojas-round-cap.timer 2>/dev/null
  sudo systemd-run --unit=ojas-round-cap --on-active="${left}s" --timer-property=AccuracySec=30s \
    /bin/bash -c "rm -f /home/ubuntu/ojas-pending; echo \"\$(date -u +%FT%TZ) money cap reached\" >> $L; systemctl poweroff" >/dev/null 2>&1
  log "money cap: $CAP_HOURS h total, $((left / 60)) min left this boot"
fi

if ! step preflight; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader >> "$L" 2>&1 || finish "preflight: no GPU"
  $H/ojas-soup/bin/python -c "import torch; assert torch.cuda.is_available(); print('soup torch cuda', torch.cuda.get_device_name(0))" >> "$L" 2>&1 \
    || finish "preflight: Soup's torch cannot see CUDA"
  if [ -d "$PROBE_RUN" ]; then
    rm -rf models/.preflight "$PROBE_RUN/finalize"
    $PY scripts/soup/finalize.py --run "$PROBE_RUN" --data "$DATA" --config "$CONFIG" --name ojas-gate-preflight \
      --out "$W/models/.preflight" --merge-backend transformers --engine-tol 0.05 --limit-val 16 --max-input-tokens 470 \
      > data/eval/preflight.log 2>&1 || finish "preflight: finalize.py failed on the probe run (see preflight.log)"
    rm -rf models/.preflight "$PROBE_RUN/finalize"
  fi
  log "preflight ok"; mark preflight
fi

if ! step pairs; then
  $PY scripts/soup/make_data.py --data "$DATA" --out data/current/soup --check-tokenizer "$BASE" \
    --objective "$OBJECTIVE" --max-input-tokens 470 > data/eval/pairs.log 2>&1 || finish "pairs: make_data.py failed (see pairs.log)"
  cp data/current/soup/manifest.json data/eval/pairs-manifest.json
  log "pairs ok: $(grep -c . data/current/soup/train.jsonl) train rows ($OBJECTIVE)"; mark pairs
fi

if ! step train; then
  resume=(); ls -d "$RUN"/checkpoint-* >/dev/null 2>&1 && resume=(--resume auto) && log "resuming training from $RUN"
  $H/ojas-soup/bin/soup train --config "$CONFIG" --yes "${resume[@]}" >> data/eval/train.log 2>&1
  e=$?; log "soup train exit $e"
  [ $e -eq 0 ] && [ -s "$RUN/soup_run.json" ] || finish "train: soup train failed (exit $e, see train.log)"
  mark train
fi

if ! step finalize; then
  $PY scripts/soup/finalize.py --run "$RUN" --data "$DATA" --config "$CONFIG" --name "ojas-gate-$SIZE" \
    --out "$W/models/ojas-gate-$SIZE" --merge-backend transformers --engine-tol 0.05 --max-input-tokens 470 \
    > data/eval/finalize.log 2>&1
  e=$?; log "finalize exit $e"
  [ -s "models/ojas-gate-$SIZE/ojas.json" ] || finish "finalize failed (exit $e, see finalize.log)"
  cp "models/ojas-gate-$SIZE/ojas.json" data/eval/ojas.json
  # a finished model no longer needs the optimizer state in each checkpoint
  find "$RUN" -name optimizer.pt -delete; mark finalize
fi

for g in v1test:$OD/v1/test.jsonl v11test:$OD/v1.1/test.jsonl v11probe:$OD/v1.1/probe.jsonl \
         v12test:$OD/v1.2/test.jsonl v12probe:$OD/v1.2/probe.jsonl ${EXTRA_SETS:-}; do
  n=${g%%:*}; f=${g#*:}
  step "eval-$n" && continue
  mkdir -p "data/eval/preds-$n"
  b="$BASELINE_EVAL/preds-$n/$(echo "$BASELINE_LABEL" | tr 'A-Z' 'a-z' | sed 's/[^a-z0-9]\{1,\}/_/g;s/^_//;s/_$//').jsonl"
  # The baseline's saved predictions are reused; on a set it was never run on, score it here too.
  base_run=()
  if [ -f "$b" ]; then cp "$b" "data/eval/preds-$n/"
  else base_run=(--run "label=$BASELINE_LABEL,model=$BASELINE_MODEL,backend=mlx,role=base,size=$SIZE"); fi
  $PY scripts/eval/run_eval.py --gold "$f" --no-haiku "${base_run[@]}" \
    --run "label=$LABEL,model=$W/models/ojas-gate-$SIZE,backend=mlx,role=trained,size=$SIZE" \
    --out-json "data/eval/$n.json" --out-md "data/eval/EVAL.$n.md" --preds-dir "data/eval/preds-$n" \
    > "data/eval/eval-$n.log" 2>&1
  e=$?; log "eval $n exit $e"; [ $e -eq 0 ] && mark "eval-$n"
done

if ! step gate; then
  # shellcheck disable=SC2086
  $PY scripts/eval/release_gate.py --dir data/eval --baseline "$BASELINE_LABEL" --candidates "$LABEL" $GATE_ARGS \
    > data/eval/gate.log 2>&1
  log "release gate exit $? (0 = pass; see gate.md)"; mark gate
fi

if ! step spot; then
  $PY scripts/eval/spot.py data/eval/spot.json "$LABEL=$W/models/ojas-gate-$SIZE" "$BASELINE_LABEL=$BASELINE_MODEL" \
    > data/eval/spot.txt 2>&1
  log "spot exit $?"; mark spot
fi

finish "training, eval and release gate done"
