#!/bin/bash
set -x
cd ~/ojas && . .venv/bin/activate
python scripts/build_sft.py --src data/sft.oasst2.jsonl --out data/sft --test 200
for M in 135M 360M; do
  python -m mlx_lm lora --model HuggingFaceTB/SmolLM2-$M-Instruct --train --data data/sft \
    --fine-tune-type full --mask-prompt --batch-size 16 --iters 380 --learning-rate 3e-5 \
    --max-seq-length 384 --steps-per-eval 95 --val-batches 10 --save-every 380 \
    --adapter-path models/ojas-$M
done
python scripts/eval_format.py --model HuggingFaceTB/SmolLM2-135M-Instruct --system --prompts data/sft/test_prompts.jsonl --out data/eval/base135.jsonl
python scripts/eval_format.py --model HuggingFaceTB/SmolLM2-135M-Instruct --adapter models/ojas-135M --prompts data/sft/test_prompts.jsonl --out data/eval/nano.jsonl
python scripts/eval_format.py --model HuggingFaceTB/SmolLM2-360M-Instruct --system --prompts data/sft/test_prompts.jsonl --out data/eval/base360.jsonl
python scripts/eval_format.py --model HuggingFaceTB/SmolLM2-360M-Instruct --adapter models/ojas-360M --prompts data/sft/test_prompts.jsonl --out data/eval/mini.jsonl
python scripts/choice_bench.py --model HuggingFaceTB/SmolLM2-360M-Instruct --n 300
python scripts/choice_bench.py --model HuggingFaceTB/SmolLM2-135M-Instruct --n 300
echo ALL_DONE
