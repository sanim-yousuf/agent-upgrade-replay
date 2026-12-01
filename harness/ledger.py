"""Hard spending cap for Claude calls.

Prices are USD per million tokens on the standard API, checked against
https://platform.claude.com/docs/en/about-claude/pricing on 2026-11-05.
The Batch API halves every rate. Cache writes are billed at the 1-hour rate (2x input).
Thinking tokens are billed as output tokens and are included in usage.output_tokens.
"""
import json, os, tempfile, time
from pathlib import Path

PRICE = {  # model: (input, cache_hit, output)
    "claude-haiku-4-5-20251001": (1.00, 0.10, 5.00), "claude-haiku-5-5": (0.10, 0.01, 0.50),
    "claude-sonnet-4-5-20250929": (3.00, 0.30, 15.00), "claude-sonnet-4-6": (3.00, 0.30, 15.00),
    "claude-sonnet-5": (2.00, 0.20, 10.00), "claude-sonnet-5-5": (2.00, 0.10, 10.00),
    "claude-opus-4-5-20251101": (5.00, 0.50, 25.00), "claude-opus-4-6": (5.00, 0.50, 25.00),
    "claude-opus-4-7": (5.00, 0.50, 25.00), "claude-opus-4-8": (5.00, 0.50, 25.00), "claude-opus-5": (5.00, 0.50, 25.00),
    "claude-opus-5-5": (4.00, 0.20, 20.00),
}


def _u(usage):
    if usage is None:
        return {}
    if isinstance(usage, dict):
        return usage
    return usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)


def call_cost(model, usage, batch=True):
    inp, hit, out = PRICE[model]
    u = _u(usage)
    c = ((u.get("input_tokens") or 0) * inp + (u.get("cache_read_input_tokens") or 0) * hit
         + (u.get("cache_creation_input_tokens") or 0) * 2 * inp + (u.get("output_tokens") or 0) * out) / 1e6
    return c * (0.5 if batch else 1.0)


def est_call_cost(model, in_tok, out_tok, batch=True):
    """Worst-case estimate: no cache hits."""
    return call_cost(model, {"input_tokens": in_tok, "output_tokens": out_tok}, batch)


def _atomic_write(path, text):
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.replace(tmp, path)


class Ledger:
    """spent = billed cost of collected calls; committed = estimates for batches still running.

    The cap is enforced before submission: reserve() raises if spent + committed + new estimate > cap.
    """

    def __init__(self, path, cap=95.0):
        self.path, self.cap = Path(path), float(cap)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.s = (json.loads(self.path.read_text()) if self.path.exists()
                  else {"spent": 0.0, "committed": {}, "settled": {}, "log": []})
        self.s.setdefault("settled", {}); self.s.setdefault("log", [])

    def save(self):
        _atomic_write(self.path, json.dumps(self.s, indent=1))

    @property
    def spent(self):
        return self.s["spent"]

    @property
    def committed(self):
        return sum(self.s["committed"].values())

    def headroom(self):
        return self.cap - self.s["spent"] - self.committed

    def reserve(self, tag, n_calls, est_per_call):
        est = n_calls * est_per_call
        if tag in self.s["committed"] or tag in self.s["settled"]:
            return self.s["committed"].get(tag, 0.0)
        if est > self.headroom():
            raise RuntimeError(f"{tag}: estimate ${est:.2f} exceeds headroom ${self.headroom():.2f}; "
                               "shrink the block or raise the cap deliberately")
        self.s["committed"][tag] = est
        self.s["log"].append({"t": time.time(), "op": "reserve", "tag": tag, "usd": est, "n": n_calls})
        self.save()
        return est

    def release(self, tag):
        """Drop a reservation for a block that was never submitted (e.g. creation failed)."""
        self.s["committed"].pop(tag, None); self.save()

    def settle(self, tag, model, usages, batch=True):
        cost = sum(call_cost(model, u, batch) for u in usages)
        self.s["spent"] += cost
        self.s["committed"].pop(tag, None)
        self.s["settled"][tag] = self.s["settled"].get(tag, 0.0) + cost
        self.s["log"].append({"t": time.time(), "op": "settle", "tag": tag, "usd": cost, "n": len(usages)})
        self.save()
        return cost

    def summary(self):
        rows = [(t, "settled", v) for t, v in self.s["settled"].items()]
        rows += [(t, "committed", v) for t, v in self.s["committed"].items()]
        return rows

    def __repr__(self):
        return (f"Ledger(cap=${self.cap:.2f}, spent=${self.spent:.2f}, committed=${self.committed:.2f}, "
                f"headroom=${self.headroom():.2f})")
