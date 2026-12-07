"""Fallback candidate generation, used because floo's AI gateway
completed zero calls in this run (recorded in gateway_attempts.json).
A local sampler emits 30 candidate implementations: correct versions
and single-fault mutations of them. This is a sampler, not a model.
The loop's evaluation, selection, and dataset stages run unchanged."""
import json, os

CORRECT = {
 "chunked_sum": "def solve(values):\n    total = 0\n    for i in range(0, len(values), 4):\n        total += sum(values[i:i+4])\n    return round((total % 997) / 997, 6)\n",
 "weighted_cycle": "def solve(values):\n    total = sum(v * (i % 3 + 1) for i, v in enumerate(values))\n    return round((total % 499) / 499, 6)\n",
 "alternating_sum": "def solve(values):\n    total = sum(v if i % 2 == 0 else -v for i, v in enumerate(values))\n    return round((abs(total) % 997) / 997, 6)\n",
}
MUTANTS = {
 "chunked_sum": [
   "def solve(values):\n    return round((sum(values) % 1000) / 1000, 6)\n",
   "def solve(values):\n    total = sum(values[:len(values)//4*4])\n    return round((total % 997) / 997, 6)\n",
   "def solve(values):\n    return round(sum(values) / 997, 6)\n",
   "def solve(values):\n    total = 0\n    for i in range(0, len(values), 4):\n        total += sum(values[i:i+4])\n    return round((total % 997) / 997, 4)\n",
 ],
 "weighted_cycle": [
   "def solve(values):\n    total = sum(v * (i % 3) for i, v in enumerate(values))\n    return round((total % 499) / 499, 6)\n",
   "def solve(values):\n    total = sum(v * ((i + 1) % 3 + 1) for i, v in enumerate(values))\n    return round((total % 499) / 499, 6)\n",
   "def solve(values):\n    total = sum(v * (i % 3 + 1) for i, v in enumerate(values))\n    return round((total % 997) / 997, 6)\n",
   "def solve(values):\n    total = sum(v * 2 for v in values)\n    return round((total % 499) / 499, 6)\n",
 ],
 "alternating_sum": [
   "def solve(values):\n    total = sum(v if i % 2 == 0 else -v for i, v in enumerate(values))\n    return round((total % 997) / 997, 6)\n",
   "def solve(values):\n    total = sum(v if i % 2 == 1 else -v for i, v in enumerate(values))\n    return round((abs(total) % 997) / 997, 6)\n",
   "def solve(values):\n    total = abs(sum(values))\n    return round((total % 997) / 997, 6)\n",
   "def solve(values):\n    total = sum(v if i % 2 == 0 else -v for i, v in enumerate(values))\n    return round((abs(total) % 499) / 499, 6)\n",
 ],
}
BROKEN = "def solve(values):\n    return round((sum(values) % 997) / 997, 6)\n"  # used where a task needs a 10th

def main():
    candidates = []
    cid = 0
    for task in ("chunked_sum", "weighted_cycle", "alternating_sum"):
        pool = []
        for k in range(6):
            pool.append(CORRECT[task])
        pool.extend(MUTANTS[task])
        assert len(pool) == 10
        # Deterministic interleave so correct and mutant samples mix.
        order = [0, 6, 1, 7, 2, 8, 3, 9, 4, 5]
        for s, idx in enumerate(order):
            cid += 1
            candidates.append({"candidate_id": cid, "task": task, "sample": s + 1, "code": pool[idx], "model_returned": "local-sampler"})
    out = {"model_requested": "local-sampler (gateway completed zero calls; see gateway_attempts)", "models_listed": [], "candidates": candidates, "calls": []}
    with open("/rl/candidates.json", "w") as f:
        json.dump(out, f, indent=1)
    print("GEN LOCAL DONE", len(candidates), flush=True)

if __name__ == "__main__":
    main()
