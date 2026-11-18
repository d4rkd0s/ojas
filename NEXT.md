# Ojas — next steps runbook

Everything here runs on local compute. See PLAN.md for the why.

## Overnight data run (phase 1)
Generates terse answers for every OASST2 prompt with Qwen3-4B on this Mac. Resumable,
16-hour hard limit, log in `data/logs/datagen.log`, output `data/sft.oasst2.jsonl`.

```
# start (or resume after a reboot or crash)
cp ops/com.logan.ojas.datagen.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.logan.ojas.datagen.plist

# watch
tail -3 data/logs/datagen.log
ps -axo pid,etime,comm | grep ojas-

# stop and remove (also do this once the run says "nothing to do")
launchctl bootout gui/$(id -u)/com.logan.ojas.datagen
rm ~/Library/LaunchAgents/com.logan.ojas.datagen.plist
```

Prompts come from `python scripts/collect_prompts.py --out data/prompts.oasst2.jsonl`
(data files are gitignored; rerun it on a fresh clone).

## Hold the PyPI name
1. Make a PyPI account and an API token at https://pypi.org/manage/account/token/
2. Store it: `security add-generic-password -a "$USER" -s pypi-token -w 'pypi-...'`
3. Run `scripts/claim_pypi_name.sh`

## After the overnight run
1. Fact-check pass over `data/sft.oasst2.jsonl` (open-model judge; no Claude or GPT).
2. Dataset card, then SFT ojas-nano (SmolLM2-135M full fine-tune) per PLAN.md phase 2.
3. Rented-GPU run with a larger teacher for the 50k+ dataset, once a provider is chosen.

## v0.1.0 release checklist (go public)
Releases go out slowly, in small versions, each with a CHANGELOG entry, a versioned dataset and a
before/after docs/EVAL.md (Logan, 2026-11-18).
1. The gate meets the data-driven bar in docs/MISSION.md (docs/EVAL.md shows it).
2. Publish trained models (MLX dir + Q8_0/Q4_0 GGUF + serving tokenizer + Apache NOTICE) and make the
   first run download them automatically on every platform. Today only Apple Silicon works out of the
   box, on the untrained base model; Windows/Linux stop with "no GGUF" (SETUP.md says so).
3. Regenerate assets/ojas-speed.svg from measured numbers (`python scripts/make_speed_chart.py`).
4. Intro clip: assets/ojas-intro.mp4, source in media/intro/ (landscape draft 2 done; swap in real CLI outputs and facts,
   Logan records the voiceover, vertical cut only after he approves the final landscape draft).
5. Claim the PyPI name, then publish; make the repo public only on Logan's word.

## Resume v0.1 (state at 2026-11-18 15:25 CT)
Merged to main and verified: A input-size study, D eval harness, E engine + label packs, F CLI/API/MCP/
llama.cpp/SSE-only path. Still open: B dataset (branch ws-b, worktree .claude/worktrees/ws-b) and C training.
1. Box: the dataset run `ojas-overnight` (systemd --user on the box) finishes by 01:45 CT and writes
   `~/ojas-data/.chain-done`. If it was cut short: `bin/ojas-box start`, then on the box
   `systemd-run --user --unit=ojas-overnight -p RuntimeMaxSec=<s> ~/ws-b/scripts/data/overnight.sh` (resumes).
2. On the Mac: `.claude/worktrees/ws-b/scripts/data/finalize.sh` pulls data/v1 + stats and fills docs/DATASET.md;
   commit on ws-b, run an independent verifier (schema, test cells absent from train, 50/50 balance,
   ambiguous <= 15 %, read 30 rows), merge.
3. Workstream C (train ojas-gate-nano/mini on the box, calibrate, tune the Ambiguous Input threshold on val),
   then `make eval` on data/v1/test, input-size pass 2, GGUF export of the trained models, MISSION/PLAN/NEXT update.
Box safety: ojas-idle-guard (GPU-aware, 30 min), 4 h boot cap (tonight 11 h), 02:00 CT nightly stop, 3 h CPU backstop.
