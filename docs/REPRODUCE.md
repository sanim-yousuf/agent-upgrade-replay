# Reproducing the results

## 1. Re-analysis from the stored responses (minutes, no API key)

```bash
pip install -r requirements.txt
python scripts/verify_data.py
python analysis/paired_tests.py
python analysis/descriptives.py
python analysis/tokens_and_self_agreement.py
python analysis/lenient_utility.py
```

`make analysis` runs the same steps. Outputs go to `results/analysis/`; they match the committed files exactly.

## 2. Offline dry run of the experiment (no key, no spend)

```bash
pip install -r requirements-experiment.txt
# set DRY_RUN = True in notebooks/run_experiment.py (or the .ipynb)
REPLAY_WORK=work python notebooks/run_experiment.py
```

The dry run builds the decision-point pool from AgentDojo (5–10 minutes), samples the items, checks that request
bodies are identical across releases, and runs every analysis and figure cell against a simulated client.
Nothing it produces is a result; figures are watermarked. Because the pool and the sample are deterministic,
the dry run rebuilds exactly the published `data/items/pool.json.gz` and `data/items/items.json` (checked
byte for byte before release).

## 3. A new live run

Set `DRY_RUN = False`, provide `ANTHROPIC_API_KEY` (environment variable or Kaggle secret) and choose `CAP_USD`.
The notebook runs the pilot, checks it, sends the main blocks, waits for the batches, scores the responses and
writes tables, figures and a release zip to the work folder. State is saved after each stage, so a stopped
session can resume without sending anything twice.

A new run measures the releases as they are served at that time. Hosted releases can change behind the same
name, and retired releases can no longer be called, so a new run is a replication, not a re-computation.

## Code provenance

`harness/` is the code that produced the stored data. For publication, module names, docstrings and two
helper names in the offline simulator were tidied and the simulator's code for an unrelated experiment was
removed. An abstract-syntax-tree comparison with the run version (docstrings excluded, renames applied) shows
no change in logic. `notebooks/run_experiment.py` is the run's notebook with renamed output folders and files,
a harness-discovery fallback for local runs, an explicit `import importlib.util`, and inline figure display
only inside a notebook kernel (scripts save the files).
