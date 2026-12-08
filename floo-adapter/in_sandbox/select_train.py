"""Stage C: verifier-first selection (rejection sampling) and dataset
build, with judge picks read from /rl/judge.json (the judge calls were
made host-side against the same model that generated the candidates;
the selection rule is unchanged from judge_select_train.py: the
verifier's top-reward candidate is selected, the judge pick is
recorded for agreement only).
Stage D: a real small gradient update (numpy MLP, plain SGD) on the
stage-A trajectories, inside the sandbox."""
import json, os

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

def main():
    gen = json.load(open("/rl/candidates.json"))
    stage_b = json.load(open("/rl/artifacts/stage_b.json"))
    judge = json.load(open("/rl/judge.json"))
    judge_log = judge["judge_calls"]
    rewards = {int(k): v for k, v in stage_b["ledger_rewards"].items()}
    by_task = {}
    for c in gen["candidates"]:
        r = rewards.get(c["candidate_id"])
        if r is not None:
            by_task.setdefault(c["task"], []).append((r, c))
    for t in by_task:
        by_task[t].sort(key=lambda x: -x[0])
    selection = {}
    for task, ranked in by_task.items():
        best_reward, best = ranked[0]
        selection[task] = {"candidate_id": best["candidate_id"], "reward": best_reward, "perfect": best_reward == 1.0, "candidates_scored": len(ranked)}
        print("select", task, "best reward", best_reward, "candidate", best["candidate_id"], flush=True)
    prompts = {c["candidate_id"]: c for c in gen["candidates"]}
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
