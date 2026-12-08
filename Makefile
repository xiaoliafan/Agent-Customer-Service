PYTHON ?= python3
export PYTHONPATH := src

.PHONY: all validate test demo

all: validate test demo

validate:
	$(PYTHON) -m cseval validate

test:
	$(PYTHON) -m unittest discover -s tests -v

demo:
	$(PYTHON) -m cseval demo --output-dir reports/demo

