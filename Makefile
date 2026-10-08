.PHONY: test lint eval
test:
	python -m pytest -q
lint:
	ruff check src tests
eval:
	@echo "eval harness lands in PLAN.md phase 3"
