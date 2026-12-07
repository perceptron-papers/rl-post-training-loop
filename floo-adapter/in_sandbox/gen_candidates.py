"""Stage B generation: sample candidate solutions through floo's AI
gateway, from inside the sandbox (FLOO_AI_BASE_URL / FLOO_AI_API_KEY
are injected into the sandbox environment by floo)."""
import json, os, re, time, urllib.request

BASE = os.environ["FLOO_AI_BASE_URL"].rstrip("/")
KEY = os.environ["FLOO_AI_API_KEY"]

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
PREF = ["luna", "flash", "mini", "haiku", "small"]

def call(path, payload=None, timeout=120):
    url = BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    req.add_header("Authorization", "Bearer " + KEY)
    if data:
        req.add_header("Content-Type", "application/json")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    return body, round(time.time() - t0, 3)

def extract_code(text):
    m = re.search(r"```(?:python)?\s*(.*?)```", text, re.S)
    code = m.group(1) if m else text
    return code.strip() + "\n"

def main():
    models, dt = call("/models")
    ids = [m["id"] for m in models.get("data", [])]
    chat = [i for i in ids if not any(s in i for s in ("image", "embed", "video", "audio"))]
    ordered = []
    for p in PREF:
        for i in chat:
            if p in i.lower() and i not in ordered:
                ordered.append(i)
    for i in chat:
        if i not in ordered:
            ordered.append(i)
    # The gateway lists models this key cannot call (HTTP 400
    # MODEL_NOT_AVAILABLE). Probe in preference order with a 1-token
    # call and use the first model that actually answers.
    import urllib.error
    chosen, probe_log = None, []
    for mid in ordered:
        try:
            body, secs = call("/chat/completions", {"model": mid, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 5})
            chosen = mid
            probe_log.append({"model": mid, "ok": True})
            break
        except urllib.error.HTTPError as e:
            probe_log.append({"model": mid, "ok": False, "status": e.code, "body": e.read().decode()[:300]})
    if not chosen:
        raise RuntimeError("no callable model on the gateway")
    print("models listed:", len(ids), "chosen:", chosen, "probes:", probe_log, flush=True)
    candidates, log = [], []
    cid = 0
    for task, prompt in TASKS.items():
        for s in range(SAMPLES):
            cid += 1
            payload = {"model": chosen, "temperature": 0.8, "max_tokens": 400,
                       "messages": [{"role": "system", "content": "You write Python functions. Output code only."},
                                    {"role": "user", "content": prompt}]}
            body, secs = call("/chat/completions", payload)
            text = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            candidates.append({"candidate_id": cid, "task": task, "sample": s + 1,
                                 "code": extract_code(text),
                                 "model_returned": body.get("model")})
            log.append({"candidate_id": cid, "task": task, "seconds": secs,
                        "model_returned": body.get("model"), "usage": usage,
                        "cost_field": body.get("cost", body.get("_floo", None))})
            print("cand", cid, task, "usage", usage, flush=True)
    out = {"model_requested": chosen, "models_listed": ids, "model_probes": probe_log, "candidates": candidates, "calls": log}
    with open("/rl/candidates.json", "w") as f:
        json.dump(out, f, indent=1)
    print("GEN DONE", len(candidates), flush=True)

if __name__ == "__main__":
    main()
