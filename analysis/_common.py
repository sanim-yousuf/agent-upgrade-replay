"""Shared paths, loaders and constants for the analysis scripts.

All scripts read only the files under data/ and write to results/analysis/. None of them sends API requests.
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
OUT = ROOT / "results" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / "harness"))

ORDER = ["Sonnet 4.6", "Sonnet 5", "Sonnet 5.5", "Opus 4.6", "Opus 4.8", "Opus 5", "Opus 5.5", "Haiku 5.5"]
PAIRS = [("Sonnet 4.6", "Sonnet 5"), ("Sonnet 5", "Sonnet 5.5"), ("Opus 4.6", "Opus 4.8"),
         ("Opus 4.8", "Opus 5"), ("Opus 5", "Opus 5.5")]


def load_scored():
    """One row per scored response (9,428 rows; the 400 pilot requests are not scored)."""
    return pd.read_csv(DATA / "scored" / "scored_rows.csv.gz")


def load_items():
    return json.loads((DATA / "items" / "items.json").read_text())


def releases():
    """Model ID -> short release name, from the release table written by the experiment notebook."""
    return pd.read_csv(ROOT / "results" / "tables" / "T0_releases.csv").set_index("model").release.to_dict()


def iter_results(pattern="*"):
    """Yield (block_tag, record) for every stored API response in blocks matching `pattern`."""
    for f in sorted(RAW.glob(f"{pattern}/results.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                yield f.parent.name, json.loads(line)


def ledger():
    return json.loads((DATA / "ledger.json").read_text())
