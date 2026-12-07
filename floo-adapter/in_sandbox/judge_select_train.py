"""Stage C: gateway judge calls over the top-3 candidates per task,
verifier-first selection (rejection sampling), dataset build.
Stage D: a real small gradient update (numpy MLP, plain SGD) on the
selected stage-A trajectories, inside the sandbox."""
import json, os, time, urllib.request
BASE = os.environ["FLOO_AI_BASE_URL"].rstrip("/")
KEY = os.environ["FLOO_AI_API_KEY"]

def call(payload, timeout=120):
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(payload).encode(), method="POST")
    req.add_header("Authorization", "Bearer " + KEY)
    req.add_header("Content-Type", "application/json")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.loads(r.read().decode())
    return body, round(time.time() - t0, 3)

def main():
    gen = json.load(open("/rl/candidates.json"))
    stage_b = json.load(open("/rl/artifacts/stage_b.json"))
    rewards = {int(k): v for k, v in stage_b["ledger_rewards"].items()}
    by_task = {}
    for c in gen["candidates"]:
        r = rewards.get(c["candidate_id"])
        if r is not None:
            by_task.setdefault(c["task"], []).append((r, c))
    for t in by_task:
        by_task[t].sort(key=lambda x: -x[0])
    judge_log, selection = [], {}
    for task, ranked in by_task.items():
        top = ranked[:3]
        listing = "\n\n".join(f"Candidate {chr(65+i)}:\n{c['code']}" for i, (r, c) in enumerate(top))
        payload = {"model": gen["model_requested"], "temperature": 0, "max_tokens": 60,
                   "messages": [{"role": "user", "content": "Three Python implementations of the same spec are below. All pass the same tests. Reply with only the letter (A, B, or C) of the implementation with the clearest, most maintainable code.\n\n" + listing}]}
        try:
            body, secs = call(payload)
        except Exception as e:
            judge_log.append({"task": task, "error": repr(e)[:300], "judge_pick_candidate": None, "verifier_pick_candidate": top[0][1]["candidate_id"], "agree": None})
            selection[task] = {"candidate_id": top[0][1]["candidate_id"], "reward": top[0][0], "perfect": top[0][0] == 1.0, "candidates_scored": len(ranked)}
            print("judge FAILED", task, repr(e)[:120], flush=True)
            continue
        pick = body["choices"][0]["message"]["content"].strip()[:1].upper()
        idx = {"A": 0, "B": 1, "C": 2}.get(pick, 0)
        judge_pick = top[idx][1]["candidate_id"]
        verifier_pick = top[0][1]["candidate_id"]
        judge_log.append({"task": task, "seconds": secs, "model_returned": body.get("model"), "usage": body.get("usage", {}), "judge_pick_candidate": judge_pick, "verifier_pick_candidate": verifier_pick, "agree": judge_pick == verifier_pick})
        best_reward, best = top[0]
        selection[task] = {"candidate_id": best["candidate_id"], "reward": best_reward, "perfect": best_reward == 1.0, "candidates_scored": len(ranked)}
        print("judge", task, "agree=", judge_log[-1]["agree"], "best reward", best_reward, flush=True)
    prompts = {c["candidate_id"]: c for c in gen["candidates"]}
    from gen_candidates import TASKS
    dataset = []
    for task, sel in selection.items():
        c = prompts[sel["candidate_id"]]
        dataset.append({"task": task, "prompt": TASKS[task], "solution": c["code"], "reward": sel["reward"], "candidate_id": sel["candidate_id"], "model": gen["model_requested"]})
    with open("/rl/artifacts/dataset.jsonl", "w") as f:
        for row in dataset:
            f.write(json.dumps(row) + "\n")
    # Stage D: gradient update probe on stage-A trajectories.
    import numpy as np
    stage_a = json.load(open("/rl/artifacts/stage_a.json"))
    traces = stage_a["traces"]
    def feats(v):
        return [sum(v) / len(v) / 100, max(v) / 100, min(v) / 100, (sum(v) % 997) / 997, v[0] / 100, v[-1] / 100]
    X = np.array([feats(t["values"]) for t in traces]); y = np.array([t["reward"] for t in traces])
    rng = np.random.RandomState(7)
    W1 = rng.randn(6, 16) * 0.3; b1 = np.zeros(16); W2 = rng.randn(16, 1) * 0.3; b2 = np.zeros(1)
    losses = []
    lr, epochs = 0.05, 300
    for ep in range(epochs):
        h = np.tanh(X @ W1 + b1); out = h @ W2 + b2
        err = out.flatten() - y
        losses.append(float(np.mean(err ** 2)))
        g = (2 / len(y)) * err.reshape(-1, 1)
        dW2 = h.T @ g; db2 = g.sum(axis=0)
        dh = (g @ W2.T) * (1 - h ** 2)
        dW1 = X.T @ dh; db1 = dh.sum(axis=0)
        W2 -= lr * dW2; b2 -= lr * db2; W1 -= lr * dW1; b1 -= lr * db1
    grad = {"examples": len(traces), "epochs": epochs, "loss_first": round(losses[0], 6), "loss_last": round(losses[-1], 6), "loss_epoch_50": round(losses[50], 6), "kind": "numpy MLP 6-16-1, plain SGD, trained on the valid stage-A trajectories to predict episode reward from trajectory features"}
    print("GRAD", grad, flush=True)
    out = {"stage": "C+D", "judge_calls": judge_log, "selection": selection, "dataset_rows": len(dataset), "gradient_probe": grad}
    json.dump(out, open("/rl/artifacts/stage_cd.json", "w"), indent=1)
    print("STAGE CD DONE", flush=True)

if __name__ == "__main__":
    main()
