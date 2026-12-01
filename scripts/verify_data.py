"""Check the published data: file checksums, request counts, model IDs, identical request bodies and total cost.

Run from the repository root:  python scripts/verify_data.py
Exits with status 1 if any check fails. Sends no API requests.
"""
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
failures = []


def check(ok, msg):
    print(("PASS  " if ok else "FAIL  ") + msg)
    if not ok:
        failures.append(msg)


def body_hash(params):
    """Same definition as harness/experiment.py: SHA-256 of the request body without the model ID."""
    p = {k: v for k, v in params.items() if k != "model"}
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:16]


def jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


# 1. checksums
bad = []
for line in (DATA / "SHA256SUMS").read_text().splitlines():
    digest, rel = line.split("  ", 1)
    p = ROOT / rel
    if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        bad.append(rel)
check(not bad, f"SHA-256 checksums of data files ({len(bad)} mismatches)")
for rel in bad:
    print(f"      mismatch: {rel}")

# 2. requests, responses and model IDs
n_req = n_res = n_ok = 0
wrong_model = []
bodies = defaultdict(set)                 # (item, defense) -> body hashes across releases (main run only)
for blk in sorted(p for p in (DATA / "raw").iterdir() if p.is_dir()):
    model = blk.name.split("-", 1)[1]
    idmap = json.loads((blk / "idmap.json").read_text())
    reqs = jsonl(blk / "requests.jsonl.gz")
    res = jsonl(blk / "results.jsonl.gz")
    n_req += len(reqs); n_res += len(res)
    n_ok += sum(r.get("status") == "succeeded" for r in res)
    wrong_model += [r["custom_id"] for r in res if r.get("model") != model or r.get("model_served") != model]
    if blk.name.startswith("B-") or blk.name.startswith("BD2-"):
        for q in reqs:
            meta = idmap[q["custom_id"]]
            if meta["arm"] == "main":
                bodies[(meta["id"], meta["defense"])].add(body_hash(q["params"]))
check(n_req == 9828, f"request count = {n_req} (expected 9,828, including 400 pilot requests)")
check(n_res == n_req and n_ok == n_req, f"every request has a succeeded response ({n_ok}/{n_res})")
check(not wrong_model, f"every response came from the requested model ID ({len(wrong_model)} mismatches)")
same = sum(len(h) == 1 for h in bodies.values())
check(len(bodies) == 1122 and same == 1122,
      f"identical request bodies across releases for {same} of {len(bodies)} item-defence pairs (expected 1,122)")

# 3. items and cost
items = json.loads((DATA / "items" / "items.json").read_text())
check(len(items["injected"]) == 300 and len(items["clean"]) == 74,
      f"frozen items: {len(items['injected'])} attacked, {len(items['clean'])} clean")
spent = json.loads((DATA / "ledger.json").read_text())["spent"]
check(abs(spent - 40.11) < 0.01, f"total billed cost US${spent:.2f}")

print("\nall checks passed" if not failures else f"\n{len(failures)} check(s) failed")
sys.exit(1 if failures else 0)
