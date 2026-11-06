UV_CACHE_DIR := /sgoinfre/$(USER)/.cache/uv
UV_PROJECT_ENVIRONMENT := .venv
HF_HOME := /sgoinfre/$(USER)/.cache/huggingface
TEMPDIR := /sgoinfre/$(USER)/TEMPDIR

export UV_CACHE_DIR
export UV_PROJECT_ENVIRONMENT
export  HF_HOME
export  TEMPDIR

install:
	@mkdir -p $(UV_CACHE_DIR) $(UV_PROJECT_ENVIRONMENT) $(HF_HOME) $(TEMPDIR)
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

lint:
	uv run flake8 . --extend-exclude=.venv,llm_sdk
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs
		--check-untyped-defs

lint-strict:
	uv run flake8 . --extend-exclude=.venv,llm_sdk
	uv run mypy . --strict

clean:
	rm -rf llm_sdk/__pycache__ src/__pycache__ .mypy_cache src/models/__pycache__

fclean: clean
	rm -rf $(UV_PROJECT_ENVIRONMENT)

re: install fclean


.PHONY: install run debug lint lint-strict fclean re build