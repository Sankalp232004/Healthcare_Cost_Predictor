.PHONY: install dev run test lint notebook

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements-dev.txt

run:
	PYTHONPATH=src python -m healthcare_cost.cli

notebook:
	python scripts/build_notebook.py

test:
	pytest -q

lint:
	ruff check src tests scripts
