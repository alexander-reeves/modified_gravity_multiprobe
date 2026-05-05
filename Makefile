.PHONY: help clean clean-pyc clean-build list test test-all coverage docs release sdist

help:
	@echo
	@echo "lint     - Lint code with Ruff."
	@echo "format   - Format code with Ruff."
	@echo "test     - Run test suite."
	@echo "coverage - Measure code coverage."
	@echo "docs     - Render documentation as HTML."
	@echo "wheel    - Build source distribution and wheel."

lint:
	uv run ruff check

format:
	uv run ruff format

test:
	uv run pytest tests

coverage:
	uv run pytest --cov --cov-report=html --cov-report=term

docs:
	uv run --only-group docs mkdocs build --config-file docs/mkdocs.yml

wheel:
	uv build --out-dir build/wheel/
