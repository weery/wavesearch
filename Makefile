.DEFAULT_GOAL := help

UV ?= uv
SYNTH_ARGS ?= --help

.PHONY: help sync test lint lint-fix format format-check typecheck check build cli gui app gui-test app-test gui-test-headed app-test-headed integration integration-headed synth-test synth-cli music-cli music-test synth-example-basic synth-example-musical synth-example-variations synth-example-dataset synth-benchmark similarity-cli similarity-test similarity-examples

help:
	@echo "Available targets:"
	@echo "  sync         Sync development dependencies and all interface extras"
	@echo "  test         Run pytest"
	@echo "  lint         Run Ruff lint checks"
	@echo "  lint-fix     Apply safe Ruff fixes"
	@echo "  format       Format Python files with Ruff"
	@echo "  format-check Check formatting without changing files"
	@echo "  typecheck    Run ty"
	@echo "  check        Run lint, format-check, typecheck, and tests"
	@echo "  build        Build the package"
	@echo "  cli          Run the Typer CLI status command"
	@echo "  gui          Launch the PyQt6 desktop window"
	@echo "  app          Run the FastAPI development server"
	@echo "  gui-test     Run native GUI integration tests"
	@echo "  app-test     Run API integration tests with Playwright"
	@echo "  integration  Run all interface integration tests"
	@echo "  gui-test-headed Run headed native GUI tests (requires a desktop session)"
	@echo "  app-test-headed Run headed Chromium app tests (requires Playwright Chromium)"
	@echo "  integration-headed Run both headed GUI and app tests"
	@echo "  synth-test   Run synthetic audio library tests"
	@echo "  synth-cli    Run the synthetic audio CLI (set SYNTH_ARGS)"
	@echo "  music-cli    Run the music editor CLI (set MUSIC_ARGS)"
	@echo "  music-test   Run music editor tests"
	@echo "  synth-example-basic Generate basic synthetic signals"
	@echo "  synth-example-musical Generate musical synthetic signals"
	@echo "  synth-example-variations Generate transformed signal variations"
	@echo "  synth-example-dataset Generate a reproducible dataset"
	@echo "  synth-benchmark Run synthetic generation benchmarks"
	@echo "  similarity-cli Run similarity CLI (set SIMILARITY_ARGS)"
	@echo "  similarity-test Run similarity tests"
	@echo "  similarity-examples Compare all in-memory example signals"

sync:
	$(UV) sync --group dev --all-extras

test:
	$(UV) run --group dev --all-extras pytest

lint:
	$(UV) run --group dev ruff check .

lint-fix:
	$(UV) run --group dev ruff check --fix .

format:
	$(UV) run --group dev ruff format .

format-check:
	$(UV) run --group dev ruff format --check .

typecheck:
	$(UV) run --group dev --all-extras ty check src tests

check: lint format-check typecheck test

build:
	$(UV) build

cli:
	$(UV) run --extra cli waves-cli

gui:
	$(UV) run --extra gui waves-gui

app:
	$(UV) run --extra api uvicorn wavesearch.app.main:app --reload

gui-test:
	$(MAKE) -C tests/integration/gui test

app-test:
	$(MAKE) -C tests/integration/app test

integration: gui-test app-test

gui-test-headed:
	$(MAKE) -C tests/integration/gui headed-test

app-test-headed:
	$(MAKE) -C tests/integration/app headed-test

integration-headed: gui-test-headed app-test-headed

synth-test:
	$(UV) run --group dev pytest tests/synth

synth-cli:
	$(UV) run --extra cli waves-cli synth $(SYNTH_ARGS)

music-cli:
	$(UV) run --extra cli waves-cli music $(MUSIC_ARGS)

music-test:
	$(UV) run --group dev --all-extras pytest tests/music

similarity-cli:
	$(UV) run --extra cli waves-cli similarity $(SIMILARITY_ARGS)

similarity-test:
	$(UV) run --group dev --all-extras pytest tests/similarity

similarity-examples:
	$(UV) run python examples/compare_similarity.py

synth-example-basic:
	$(UV) run python examples/generate_basic_signals.py

synth-example-musical:
	$(UV) run python examples/generate_musical_signals.py

synth-example-variations:
	$(UV) run python examples/generate_variations.py

synth-example-dataset:
	$(UV) run python examples/generate_dataset.py

synth-benchmark:
	$(UV) run python examples/benchmark_synthesis.py
