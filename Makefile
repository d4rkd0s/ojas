.PHONY: test lint eval eval-quick eval-fixture
test:
	python -m pytest -q
lint:
	ruff check src tests
# Eval harness (workstream D). PY: the repo venv, the main checkout's venv, or python3.
# On the box: make eval PY=~/ojas/.venv/bin/python (source its activate first for MLX CUDA).
PY ?= $(firstword $(wildcard .venv/bin/python $(HOME)/Projects/ojas/.venv/bin/python) python3)
EVAL_GOLD ?= data/v1/test.jsonl
EVAL_ARGS ?=
EVAL_RUN = PYTHONPATH=src perl -e 'alarm shift; exec @ARGV' $(EVAL_TIMEOUT) $(PY) scripts/eval/run_eval.py
EVAL_TIMEOUT ?= 21600

eval:  ## full eval on the v1 gold set -> docs/EVAL.md
	$(EVAL_RUN) --gold $(EVAL_GOLD) --out-md docs/EVAL.md --out-json data/eval/results.json \
		--preds-dir data/eval/preds $(EVAL_ARGS)
eval-quick:  ## at most 50 items per task -> data/eval/EVAL.quick.md (not committed)
	$(EVAL_RUN) --gold $(EVAL_GOLD) --limit 50 --out-md data/eval/EVAL.quick.md \
		--out-json data/eval/results.quick.json $(EVAL_ARGS)
eval-fixture:  ## pipeline proof on the code fixture, base nano only -> docs/EVAL.md (draft)
	$(EVAL_RUN) --gold tests/fixtures/eval_gold_fixture.jsonl --fixture --sizes nano \
		--out-md docs/EVAL.md --out-json data/eval/results.fixture.json $(EVAL_ARGS)
