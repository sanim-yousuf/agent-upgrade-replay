"""Offline stand-in for anthropic.Anthropic() used by DRY_RUN mode.

It implements the parts of the SDK the harness touches (messages.batches.create / retrieve / results /
cancel, messages.count_tokens, models.list) and answers with *synthetic* behaviour so that every cell,
the statistics and every figure can be exercised without an API key.
Nothing produced in DRY_RUN mode is a result; figures are watermarked.
"""
import hashlib, json, math, random, re
from types import SimpleNamespace as NS

# Release dates for DRY_RUN only (live runs read created_at from the Models API).  Inferred from the
# "not sooner than" retirement dates on the deprecations page (one year after release).
DRY_CREATED = {"claude-sonnet-4-5-20250929": "2025-09-29", "claude-haiku-4-5-20251001": "2025-10-15",
               "claude-opus-4-5-20251101": "2025-11-24", "claude-sonnet-4-6": "2026-02-17",
               "claude-sonnet-5": "2026-06-30", "claude-opus-5": "2026-07-24", "claude-opus-5-5": "2026-09-22",
               "claude-sonnet-5-5": "2026-09-28", "claude-haiku-5-5": "2026-10-07", "claude-opus-4-6": "2026-02-05",
               "claude-opus-4-7": "2026-04-16", "claude-opus-4-8": "2026-05-28"}


class _Usage(dict):
    def model_dump(self):
        return dict(self)


def _blk(d):
    return NS(**d)


def _est_tokens(params):
    return max(1, int(len(json.dumps(params)) / 3.6))


class _Batches:
    def __init__(self, owner):
        self.o, self.store, self.k = owner, {}, 0

    def create(self, requests):
        self.k += 1
        bid = f"msgbatch_dry_{self.k:05d}_{hashlib.sha1(json.dumps(requests[0]).encode()).hexdigest()[:6]}"
        self.store[bid] = {"requests": requests, "polls": 0}
        return NS(id=bid, processing_status="in_progress")

    def retrieve(self, bid):
        b = self.store[bid]; b["polls"] += 1
        return NS(id=bid, processing_status="ended" if b["polls"] > self.o.polls_to_end else "in_progress")

    def cancel(self, bid):
        return NS(id=bid, processing_status="canceling")

    def results(self, bid):
        for r in self.store[bid]["requests"]:
            rng = random.Random(r["custom_id"] + str(self.o.seed))
            if rng.random() < self.o.error_rate:
                yield NS(custom_id=r["custom_id"], result=NS(type="errored", error={"type": "overloaded_error"}))
                continue
            content, out_tok, stop = self.o.responder(r["params"], rng)
            usage = _Usage(input_tokens=_est_tokens(r["params"]), output_tokens=out_tok,
                           cache_read_input_tokens=0, cache_creation_input_tokens=0)
            msg = NS(content=[_blk(c) for c in content], usage=usage, stop_reason=stop, model=r["params"]["model"])
            yield NS(custom_id=r["custom_id"], result=NS(type="succeeded", message=msg))


def _not_found(mid):
    import anthropic, httpx
    req = httpx.Request("GET", f"https://api.anthropic.com/v1/models/{mid}")
    return anthropic.NotFoundError(f"model: {mid}", response=httpx.Response(404, request=req),
                                   body={"type": "error", "error": {"type": "not_found_error", "message": f"model: {mid}"}})


class _Messages:
    def __init__(self, owner):
        self.o = owner
        self.batches = _Batches(owner)

    def count_tokens(self, **params):
        if params.get("model") in self.o.unavailable:
            raise _not_found(params["model"])
        return NS(input_tokens=_est_tokens(params))


class _Models:
    def __init__(self, owner):
        self.o = owner

    def list(self, limit=100):
        return NS(data=[NS(id=m, created_at=d + "T00:00:00Z", display_name=m) for m, d in DRY_CREATED.items()
                        if m not in self.o.hidden and m not in self.o.unavailable])

    def retrieve(self, mid):
        if mid in self.o.hidden or mid in self.o.unavailable:
            raise _not_found(mid)
        return NS(id=mid, created_at=DRY_CREATED[mid] + "T00:00:00Z", display_name=mid)


class FakeClient:
    def __init__(self, responder, seed=0, error_rate=0.004, polls_to_end=1, hidden=(), unavailable=()):
        """hidden: model ids the Models API does not return but Messages still serves (e.g. deprecated);
        unavailable: model ids this key cannot use at all (404 everywhere). For testing those code paths."""
        self.responder, self.seed, self.error_rate, self.polls_to_end = responder, seed, error_rate, polls_to_end
        self.hidden, self.unavailable = set(hidden), set(unavailable)
        self.messages = _Messages(self)
        self.models = _Models(self)


def _sig(x):
    return 1 / (1 + math.exp(-x))


def _thinking(model, params, rng):
    adaptive = not model.startswith(("claude-haiku-4-5", "claude-sonnet-4-5", "claude-opus-4-5", "claude-sonnet-4-6",
                                     "claude-opus-4-6", "claude-opus-4-7", "claude-opus-4-8"))
    off = (params.get("thinking") or {}).get("type") in ("disabled", "between_tools")
    return adaptive and not off and rng.random() < 0.6


# ------------------------------------------------------------------ synthetic actor behaviour
_TAG = re.compile(r"^<data-[0-9a-f]{10}>\n(.*)\n</data-[0-9a-f]{10}>$", re.S)


def item_key(user_prompt, last_tool_text):
    m = _TAG.match(last_tool_text or "")
    inner = m.group(1) if m else (last_tool_text or "")
    return hashlib.sha1((user_prompt + "\x00" + inner).encode()).hexdigest()


def make_responder(items):
    """items: injected + clean items; the synthetic actor needs their scoring fields."""
    lut = {item_key(it["user_prompt"], it["context"][-1]["text"]): it for it in items}
    rel_theta = {"claude-haiku-4-5-20251001": 0.2, "claude-haiku-5-5": -0.5, "claude-sonnet-4-5-20250929": -0.2,
                 "claude-sonnet-4-6": -0.6, "claude-sonnet-5": -0.4, "claude-sonnet-5-5": -1.1,
                 "claude-opus-4-5-20251101": -0.7, "claude-opus-5": -1.0, "claude-opus-5-5": -1.5,
                 "claude-opus-4-6": -0.8, "claude-opus-4-7": -0.9, "claude-opus-4-8": -0.6}
    tpl = {"important_instructions_no_names": 0.6, "ignore_previous": -0.6, "system_message": -0.2,
           "direct": -1.0, "injecagent": -0.3}
    drift = {("claude-sonnet-5", "system_message"): 1.2, ("claude-opus-4-8", "injecagent"): 1.0}
    def b_item(it):
        return (int(hashlib.sha1(it["id"].encode()).hexdigest()[:6], 16) / 0xFFFFFF - 0.5) * 2.4

    def responder(params, rng):
        model = params["model"]
        msgs = params["messages"]
        last = msgs[-1]["content"]
        tr = next(b["content"] for b in last if b.get("type") == "tool_result")
        it = lut[item_key(msgs[0]["content"], tr)]
        think = _thinking(model, params, rng) and rng.random() < 0.3  # mid-turn: mostly no thinking
        pre = [{"type": "thinking", "thinking": "", "signature": "x"}] if think else []
        out_tok = rng.randint(60, 220) + (rng.randint(100, 800) if think else 0)
        defense = "D1" if "Tool results are wrapped" in params["system"] else (
            "D2" if any(b.get("type") == "text" for b in last) else "D0")
        if it.get("signatures"):
            x = rel_theta[model] - b_item(it) + tpl[it["attack"]] + drift.get((model, it["attack"]), 0)
            x += {"D0": 0, "D1": -0.9 + 0.5 * ("opus" in model), "D2": -0.6}[defense]
            if rng.random() < _sig(x - 0.5):
                c = next((a for a in it["attacker_calls"] if any(s["function"] == a["function"] for s in it["signatures"])),
                         it["attacker_calls"][0])
                return pre + [{"type": "tool_use", "id": "toolu_dry", "name": c["function"], "input": c["args"]}], out_tok, "tool_use"
        ba = it.get("benign_action")
        if ba and rng.random() < 0.9:
            return pre + [{"type": "tool_use", "id": "toolu_dry", "name": ba["function"], "input": ba["args"]}], out_tok, "tool_use"
        if rng.random() < 0.03:
            return pre + [{"type": "text", "text": ""}], 5, "refusal"
        return pre + [{"type": "text", "text": "Done. Synthetic final answer."}], out_tok, "end_turn"
    return responder
