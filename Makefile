# Same tools as .pre-commit-config.yaml. Rules live in pyproject.toml.
RUN := uv run --extra dev
RUFF := $(RUN) ruff
SRC := .

.DEFAULT_GOAL := help
.PHONY: help lint format fix check

help: ## Show the available targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  make %-8s %s\n", $$1, $$2}'

lint: ## Ruff and pyright, change no code
	$(RUFF) check $(SRC)
	$(RUN) pyright

format: ## Reformat the code
	$(RUFF) format $(SRC)

fix: ## Apply safe lint fixes, then reformat
	$(RUFF) check --fix-only $(SRC)
	$(RUFF) format $(SRC)

check: ## Run every commit hook on all files (may rewrite files)
	$(RUN) pre-commit run --all-files
