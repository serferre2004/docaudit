.PHONY: install lint format typecheck test check integration serve eval eval-record eval-baseline

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

# `python -m` instead of the mypy.exe shim: Windows Smart App Control blocks the shim.
typecheck:
	uv run python -m mypy

test:
	uv run pytest

# Everything CI runs. Run this before every commit.
check: lint typecheck test

# Hits real models. Needs ANTHROPIC_API_KEY or a running Ollama.
integration:
	uv run pytest -m integration

# The API on http://localhost:8000 (docs at /docs). Reloads when the code changes.
serve:
	uv run uvicorn docaudit.api.app:create_app --factory --reload

# Evals. `eval` is what CI runs: it replays the recorded answers, no model needed.
eval:
	uv run docaudit eval-run --mode replay
	uv run docaudit eval-gate

# Asks the real model again and records every answer (Ollama on CPU: about 50 minutes).
# Run it after changing a prompt, a schema, a tool or the model, then review the report.
eval-record:
	uv run docaudit eval-run --mode record

# Accept the last report as the new baseline. Commit it on its own, saying why it moved.
eval-baseline:
	uv run python -c "import shutil; shutil.copyfile('evals/report.json', 'evals/baseline.json')"
