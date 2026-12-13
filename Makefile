PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
export PYTHONPATH := src

.PHONY: all validate test test-unittest test-deepeval deepeval-dry-run demo

all: validate test demo

validate:
	$(PYTHON) -m cseval validate

test:
	$(PYTHON) -m pytest -q

test-unittest:
	$(PYTHON) -m unittest discover -s tests -v

test-deepeval:
	$(PYTHON) -m pytest -q -m deepeval

deepeval-dry-run:
	$(PYTHON) -m cseval deepeval --dry-run

demo:
	$(PYTHON) -m cseval demo --output-dir reports/demo
