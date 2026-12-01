"""Batch API runner with resume, a hard spending cap, and non-blocking collection.

One Block = one model. State lives in <out_dir>/<tag>/:
  idmap.json     custom_id -> meta (written before submission)
  requests.jsonl every request body exactly as submitted (for the replication package)
  batches.json   batch ids (written after each chunk is created)
  results.jsonl  one row per request (written once every batch has ended)
"""
import json, random, time
from pathlib import Path
from ledger import Ledger, _atomic_write

TERMINAL_OK = "succeeded"


def _block_dump(b):
    if hasattr(b, "model_dump"):
        return b.model_dump()
    return dict(b) if not isinstance(b, dict) else b


def parse_message(msg):
    """Flatten an SDK Message (or fake) into a JSON-safe row fragment."""
    u = msg.usage.model_dump() if hasattr(msg.usage, "model_dump") else dict(msg.usage)
    content = list(msg.content)
    types = [b.type for b in content]
    return {
        "usage": u,
        "text": "".join(getattr(b, "text", "") or "" for b in content if b.type == "text"),
        "tool_calls": [{"name": b.name, "input": b.input} for b in content if b.type == "tool_use"],
        "n_thinking": sum(t in ("thinking", "redacted_thinking") for t in types),
        "block_types": types,
        "stop_reason": msg.stop_reason,
        "model_served": getattr(msg, "model", None),
    }


class Block:
    def __init__(self, out_dir, tag, model, ledger: Ledger):
        self.dir = Path(out_dir) / tag
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tag, self.model, self.ledger = tag, model, ledger
        self.state_p, self.map_p = self.dir / "batches.json", self.dir / "idmap.json"
        self.res_p, self.req_p = self.dir / "results.jsonl", self.dir / "requests.jsonl"

    # ------------------------------------------------------------------ state
    @property
    def submitted(self):
        return self.state_p.exists()

    @property
    def collected(self):
        return self.res_p.exists()

    def n_requests(self):
        return json.loads(self.state_p.read_text())["n"] if self.submitted else 0

    # ------------------------------------------------------------------ submit
    def submit(self, jobs, est_per_call, client, chunk=5000, seed=0):
        """jobs: list of (meta_dict, params_dict). Never resubmits an existing block."""
        if self.submitted:
            print(f"[{self.tag}] already submitted ({self.n_requests()} requests)"); return False
        if not jobs:
            print(f"[{self.tag}] no jobs; skipped"); return False
        reqs, idmap = [], {}
        for k, (meta, params) in enumerate(jobs):
            assert params["model"] == self.model, (params["model"], self.model)
            cid = f"{self.tag[:48]}-{k:06d}".replace(".", "_")
            idmap[cid] = meta
            reqs.append({"custom_id": cid, "params": params})
        random.Random(seed).shuffle(reqs)
        self.ledger.reserve(self.tag, len(reqs), est_per_call)  # raises before anything is sent
        _atomic_write(self.map_p, json.dumps(idmap))
        with self.req_p.open("w") as f:
            for r in reqs:
                f.write(json.dumps(r) + "\n")
        ids = []
        try:
            for s in range(0, len(reqs), chunk):
                ids.append(client.messages.batches.create(requests=reqs[s:s + chunk]).id)
                _atomic_write(self.state_p, json.dumps({"batches": ids, "n": len(reqs), "complete": False,
                                                        "t_submit": time.time()}))
        except Exception:
            if not ids:
                self.ledger.release(self.tag)
            raise
        _atomic_write(self.state_p, json.dumps({"batches": ids, "n": len(reqs), "complete": True,
                                                "t_submit": time.time()}))
        print(f"[{self.tag}] submitted {len(reqs)} requests in {len(ids)} batch(es); "
              f"reserved ${len(reqs) * est_per_call:.2f}; {self.ledger}")
        return True

    # ------------------------------------------------------------------ status
    def status(self, client):
        if self.collected:
            return "collected"
        if not self.submitted:
            return "not_submitted"
        st = json.loads(self.state_p.read_text())
        stats = [client.messages.batches.retrieve(b).processing_status for b in st["batches"]]
        return "ended" if all(s == "ended" for s in stats) else "in_progress"

    def cancel(self, client):
        for b in json.loads(self.state_p.read_text())["batches"]:
            client.messages.batches.cancel(b)

    # ------------------------------------------------------------------ collect
    def collect(self, client, wait=True, poll=60, max_wait_s=12 * 3600):
        """Return rows, or None if wait=False and the block has not ended yet."""
        if self.collected:
            return [json.loads(l) for l in self.res_p.open()]
        if not self.submitted:
            return None
        st = json.loads(self.state_p.read_text())
        idmap = json.loads(self.map_p.read_text())
        t0 = time.time()
        for bid in st["batches"]:
            while client.messages.batches.retrieve(bid).processing_status != "ended":
                if not wait or time.time() - t0 > max_wait_s:
                    return None
                time.sleep(poll)
        rows, usages = [], []
        for bid in st["batches"]:
            for res in client.messages.batches.results(bid):
                row = dict(idmap[res.custom_id], custom_id=res.custom_id, status=res.result.type,
                           model=self.model, batch_id=bid)
                if res.result.type == TERMINAL_OK:
                    row.update(parse_message(res.result.message))
                    usages.append(row["usage"])
                elif res.result.type == "errored":
                    err = getattr(res.result, "error", None)
                    row["error"] = json.dumps(_block_dump(err), default=str)[:2000] if err is not None else None
                rows.append(row)
        cost = self.ledger.settle(self.tag, self.model, usages)
        with self.res_p.open("w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
        bad = sum(r["status"] != TERMINAL_OK for r in rows)
        print(f"[{self.tag}] collected {len(rows)} rows ({bad} not succeeded), billed ${cost:.2f}; {self.ledger}")
        return rows

    def failed_jobs(self):
        """(meta, params) of requests that errored, expired or were cancelled, for a retry block."""
        if not self.collected:
            return []
        bad = {json.loads(l)["custom_id"] for l in self.res_p.open() if json.loads(l)["status"] != TERMINAL_OK}
        idmap = json.loads(self.map_p.read_text())
        out = []
        for l in self.req_p.open():
            r = json.loads(l)
            if r["custom_id"] in bad:
                out.append((idmap[r["custom_id"]], r["params"]))
        return out


def wait_all(blocks, client, max_wait_h=0.0, poll=60):
    """Poll a set of blocks until all have ended or max_wait_h passes. Returns {tag: status}."""
    t0 = time.time()
    while True:
        st = {b.tag: b.status(client) for b in blocks}
        pending = [t for t, s in st.items() if s == "in_progress"]
        if not pending or time.time() - t0 > max_wait_h * 3600:
            return st
        print(f"  waiting on {len(pending)} block(s): {', '.join(pending[:4])}{'...' if len(pending) > 4 else ''}"
              f"  ({(time.time() - t0) / 60:.0f} min)")
        time.sleep(poll)
