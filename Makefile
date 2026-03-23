PYTHON ?= python3

.PHONY: install dev lint test run

install:
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

dev:
	uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

lint:
	ruff check app tests

test:
	pytest

run:
	uvicorn app.main:app --host 0.0.0.0 --port 8000

