PY ?= python

.PHONY: verify analysis notebook all clean

verify:
	$(PY) scripts/verify_data.py

analysis:
	$(PY) analysis/paired_tests.py > /dev/null
	$(PY) analysis/descriptives.py > /dev/null
	$(PY) analysis/tokens_and_self_agreement.py > /dev/null
	$(PY) analysis/lenient_utility.py > /dev/null
	@echo "results/analysis/ rebuilt"

notebook:
	$(PY) scripts/build_notebook.py notebooks/run_experiment.py notebooks/run_experiment.ipynb

all: verify analysis

clean:
	rm -rf work __pycache__ */__pycache__
