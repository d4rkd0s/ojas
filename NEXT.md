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
