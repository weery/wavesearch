UV ?= uv
PROJECT_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../../..)

.PHONY: test headed-test

test:
	$(UV) run --directory "$(PROJECT_ROOT)" --group dev --extra gui pytest -m "integration and gui_integration" tests/integration/test_gui.py

headed-test:
	$(UV) run --directory "$(PROJECT_ROOT)" --group dev --extra gui pytest -m gui_headed headed_tests/test_gui.py
	@echo "Headed GUI screenshots saved under test_results/"
