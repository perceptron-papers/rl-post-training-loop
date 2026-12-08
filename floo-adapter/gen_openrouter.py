"""Stage B generation, run 2: sample candidate solutions from a free
model on OpenRouter, host-side, through the custom.openrouter
connector (vault surrogate; the key never appears here). Same tasks,
same prompts, same sampling settings as the original gateway design
(gen_candidates.py): 10 samples per task, temperature 0.8,
max_tokens 400. Writes a candidates file in the exact schema
eval_candidates.py consumes.

Usage: gen_openrouter.py OUTFILE
"""
import json, re, sys, time, urllib.error
sys.path.insert(0, "/home/hatch/workspace/custom-connectors/custom.openrouter/bin")
import openrouter

TASKS = {
    "chunked_sum": (
        "Write a Python function `def solve(values):` where values is a list of ints. "
        "Split values into consecutive chunks of 4 (the last chunk may be shorter), sum every value, "
        "and return round((total % 997) / 997, 6). Return only the code in a single python code block."
    ),
    "weighted_cycle": (
        "Write a Python function `def solve(values):` where values is a list of ints. "
        "Multiply each value by a weight that cycles 1, 2, 3 by position (index 0 gets weight 1, index 1 gets 2, index 2 gets 3, index 3 gets 1, and so on), "
        "sum the products, and return round((total % 499) / 499, 6). Return only the code in a single python code block."
    ),
    "alternating_sum": (
        "Write a Python function `def solve(values):` where values is a list of ints. "
        "Add values at even indices, subtract values at odd indices, take the absolute value of the result, "
        "and return round((result % 997) / 997, 6). Return only the code in a single python code block."
    ),
}
SAMPLES = 10
PREF = [
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
    "google/gemma-4-26b-a4b-it:free",
    "recursive/flint-v1.1:free",
]

def extract_code(text):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    return code.strip() + "\n"

def message_text(body):
    msg = body["choices"][0]["message"]
    return msg.get("content") or msg.get("reasoning") or ""

def chat(model, payload, tries=5):
    """One chat call with backoff on 429 (free-tier rate limits)."""
    last = None
    for attempt in range(tries):
        t0 = time.time()
        status, body = openrouter.request("POST", "/chat/completions", payload, timeout=240)
        secs = round(time.time() - t0, 3)
        if status == 200:
            return body, secs
        last = (status, body)
        if status == 429 or status >= 500:
            wait = min(20 * (attempt + 1), 90)
            print(f"  status {status}, backing off {wait}s (attempt {attempt + 1})", flush=True)
            time.sleep(wait)
            continue
        break
    raise RuntimeError(f"chat failed: {last[0]} {json.dumps(last[1])[:300]}")

def main():
    out_path = sys.argv[1]
    status, models_body = openrouter.request("GET", "/models")
    assert status == 200, status
    free_ids = [m["id"] for m in models_body.get("data", []) if m["id"].endswith(":free")]
    print("free models listed:", len(free_ids), free_ids, flush=True)
    chosen, probe_log = None, []
    for mid in PREF:
        if mid not in free_ids:
            probe_log.append({"model": mid, "ok": False, "error": "not in free list"})
            continue
        try:
            body, secs = chat(mid, {"model": mid, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 5}, tries=3)
            chosen = mid
            probe_log.append({"model": mid, "ok": True, "seconds": secs, "model_returned": body.get("model")})
            break
        except Exception as e:
            probe_log.append({"model": mid, "ok": False, "error": str(e)[:300]})
    if not chosen:
        raise RuntimeError(f"no free model answered; probes: {probe_log}")
    print("chosen:", chosen, flush=True)
    candidates, log = [], []
    cid = 0
    for task, prompt in TASKS.items():
        for s in range(SAMPLES):
            cid += 1
            # Nemotron Ultra is a reasoning model: the original
            # design's 400 token cap is spent on reasoning before any
            # code appears, so the cap is 2000 here. A sample whose
            # extracted text has no solve() is retried, and the usage
            # of every attempt is summed into the candidate's record.
            code, usage_sum, secs_sum, attempts, model_ret = None, {}, 0.0, 0, None
            for attempt in range(3):
                attempts += 1
                payload = {"model": chosen, "temperature": 0.8, "max_tokens": 2000,
                           "usage": {"include": True},
                           "messages": [{"role": "system", "content": "You write Python functions. Output code only."},
                                        {"role": "user", "content": prompt}]}
                body, secs = chat(chosen, payload)
                secs_sum += secs
                model_ret = body.get("model")
                u = body.get("usage", {})
                for k, v in u.items():
                    if isinstance(v, (int, float)):
                        usage_sum[k] = usage_sum.get(k, 0) + v
                text = message_text(body)
                extracted = extract_code(text)
                if "def solve" in extracted:
                    code = extracted
                    break
                print("cand", cid, "attempt", attempts, "no solve() in output, retrying", flush=True)
            if code is None:
                code = extracted
            candidates.append({"candidate_id": cid, "task": task, "sample": s + 1,
                                 "code": code,
                                 "model_returned": model_ret})
            log.append({"candidate_id": cid, "task": task, "seconds": round(secs_sum, 3),
                        "attempts": attempts,
                        "model_returned": model_ret, "usage": usage_sum,
                        "cost": usage_sum.get("cost")})
            print("cand", cid, task, "attempts", attempts, "usage", usage_sum, flush=True)
    out = {"model_requested": chosen, "provider": "openrouter",
           "models_listed": free_ids, "model_probes": probe_log,
           "candidates": candidates, "calls": log}
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    total_cost = sum((c.get("cost") or 0) for c in log)
    print("GEN OPENROUTER DONE", len(candidates), "total_cost", total_cost, flush=True)

if __name__ == "__main__":
    main()
