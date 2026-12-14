UV ?= uv
PROJECT_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/../../..)

.PHONY: test headed-test

test:
	$(UV) run --directory "$(PROJECT_ROOT)" --group dev --extra api --extra api-test pytest -m "integration and app_integration" tests/integration/test_app.py

headed-test:
	$(UV) run --directory "$(PROJECT_ROOT)" --group dev --extra api --extra api-test pytest -m app_headed headed_tests/test_app.py
