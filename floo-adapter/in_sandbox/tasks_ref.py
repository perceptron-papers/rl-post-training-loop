"""Reference implementations and hidden test vectors for the three
candidate tasks. The reference never leaves the evaluator."""
import random

def reference(task, values):
    if task == "chunked_sum":
        return round((sum(values) % 997) / 997, 6)
    if task == "weighted_cycle":
        total = sum(v * (i % 3 + 1) for i, v in enumerate(values))
        return round((total % 499) / 499, 6)
    if task == "alternating_sum":
        total = sum(v if i % 2 == 0 else -v for i, v in enumerate(values))
        return round((abs(total) % 997) / 997, 6)
    raise ValueError(task)

def vectors(task):
    rng = random.Random(hash(task) & 0xFFFFFFFF)
    out = []
    for n in (0, 1, 3, 4, 5, 8, 13, 21, 34, 55, 64, 100):
        out.append([rng.randrange(0, 100) for _ in range(n)])
    return out
