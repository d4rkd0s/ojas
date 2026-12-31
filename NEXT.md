# Ojas — next steps runbook

Everything here runs on local compute. See PLAN.md for the why.


> **Training from v1.3 uses Soup only** (Logan, 2026-12-01): `soup train` with layer streaming for
> the bigger models (SmolLM2-1.7B, Qwen2.5-7B). Pipeline, configs and what is verified so far:
> [scripts/soup/README.md](scripts/soup/README.md). No training before January 2027.

> **2027 improvement rounds:** [docs/ROUNDS.md](docs/ROUNDS.md) (structure, three rounds, funding).
> Round 1 (v1.3) is prepared in [docs/rounds/v1.3.md](docs/rounds/v1.3.md) and waits for Logan's go.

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
1. The gate meets the data-driven bar in docs/MISSION.md (docs/EVAL.md shows it), including the v1.1
   real-world probe set. v1 meets it on its own test set only.
2. Publish trained models (MLX dir + Q8_0/Q4_0 GGUF + serving tokenizer + Apache NOTICE) and make the
   first run download them automatically on every platform. Today only Apple Silicon works out of the
   box, on the untrained base model; Windows/Linux stop with "no GGUF" (SETUP.md says so).
3. Speed chart is regenerated from measured numbers (done for v1); redo it after the CPU speed update.
4. Intro clip: assets/ojas-intro.mp4, source in media/intro/ (landscape draft 2 done; swap in real CLI outputs and facts,
   Logan records the voiceover, vertical cut only after he approves the final landscape draft).
5. Claim the PyPI name, then publish; make the repo public only on Logan's word.

## After v1.2.1 (2026-11-30 evening)
Release gate failed narrowly for mini (docs/EVAL.md v1.2.1). Logan decides: (a) keep the own-threshold gate and
retune mini's validation target (CPU-only re-finalize, no GPU), or (b) adopt matched-coverage comparison and
release mini v1.2.1 via the v1.1.0 process (GitHub release assets, manifest, CHANGELOG, tag v1.2.1).
v1.2.1 models are on the stopped box (`~/ws-v121/models`); the Mac copy is incomplete. GPU budget is nearly
used (about $47 of $50).

## v1.2.1 plan (2026-11-30)
v1.2 models are on the stopped box (`~/ws-v12/models`), results in docs/EVAL.md and docs/eval/v1.2/.
Fix before the next release (training and tuning only; dataset v1.2 stays):
1. Checkpoint selection and early stopping on validation answered-accuracy at the tuned threshold (or a
   blend), not validation loss alone; nano lost 5 accuracy points to this.
2. Threshold sweep for the "label" task: never return 1.00; require a minimum coverage, and build the
   label validation set from several label sets per intent so it is not trivially easy.
3. Hold the v1 skills: larger v1 replay share and/or lr 1e-5, and add the v1 test band (>= 90 %) to the
   chain as a gate before anything is called a release candidate.
4. Add the regressed hand checks ("only test files", "break existing reports") to the spot set.
Queue it as one box chain (`bin/ojas-box queue`); estimate about 8 L4 box-hours, about $6.50.

## State 2026-11-26 (v1.1 done)
v1.1 models are on Logan's Mac (`models/ojas-gate-{nano,mini}` + GGUFs; v1 kept in `models/v1/`, all
gitignored) and on the stopped box under `~/ws-v11/models`. Results: docs/EVAL.md (v1.1 section) and
docs/eval/v1.1/. Release candidate: mini v1.1. Next, on Logan's go: release plumbing (checklist above) and a
v1.2 data pass for the files-touched family, pytest-style failure lines and more ambiguous items.

## State 2026-11-25 and the v1.1 plan
v1 is trained, evaluated and merged; the GPU box is stopped. Models are on Logan's Mac only
(`models/ojas-gate-{nano,mini}` MLX dirs plus Q8_0/Q4_0 GGUFs and serving tokenizers, gitignored) and on
the box under `~/ws-c/models`. Results: docs/EVAL.md. Why not public yet: the models miss simple
change-reasoning questions (MISSION.md status).

v1.1, in order (estimate about 6 A10G box-hours, about $8):
1. Code-labelled change-reasoning items: generate real code, apply a program-made edit (add/remove/rename a
   parameter, drop/add a column, bump a dependency, flip a config value, add a test), render a unified diff,
   and compute the yes/no answer in code ("does this change the signature of X?", "is this backward
   compatible?"). No teacher needed, labels exact, CC0. Mix with v1 items; keep v1's test split.
2. A real-world probe set built the same way, never trained on, reported in docs/EVAL.md and added to the
   release bar next to the v1 test set.
3. Dataset fixes from docs/DATASET.md known issues: risk-level cue words, pack splits, docs/refactor counts.
4. Retrain nano and mini on the A10G (`bin/ojas-box start`, pick g5.xlarge), then eval, GGUF export and CPU
   eval in ONE box-side job that ends with the report, so nothing waits on the Mac (see the finish
   scripts used on 2026-11-25: GPU eval, portable AVX2 llama.cpp rebuild, export, CPU eval).
Box notes: llama.cpp tools must be built portable (AVX2, no AVX-512) because the instance type changes;
the safety layers are the GPU-aware idle guard, the 4 h boot cap, the 02:00 nightly stop and the
hung-instance alarm.
