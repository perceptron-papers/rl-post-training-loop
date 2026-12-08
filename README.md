# RL post-training loop

Runs a full post-training data loop on floo: episode-reset RL environment in sandboxes, candidate generation through the AI gateway, verifier-scored candidate episodes, rejection-sampling selection, dataset written to floo storage, plus a local 100-episode verification harness.

The code behind the Perceptron Papers paper [RL post-training loop](https://perceptronpapers.com/posts/rl-post-training-loop), published here automatically when an editor approved the submission. What is in this repo is the validated tree from the submitted archive, not the raw archive: the exact files the desk's validation extracted, scanned and hashed.

- Article: https://perceptronpapers.com/posts/rl-post-training-loop
- Runs on: Local: Python 3.11+ for make verify. Hosted loop: floo sandboxes, floo managed storage, floo AI gateway (floo-org).
- Perceptron submission 1ed420c7-92b2-4be9-8de3-2d6bd2875a22 (marker line: repo publishing checks for it, do not remove)

## Validation

Archive rl-post-training-loop.zip, sha256 900e076392662f9f..., validated 2026-12-07T23:37:01.810Z. 22 files in the validated tree.

- extract: passed. 22 files extracted under the size and path guards; 0 entries excluded.
- secret scan: passed. No known secret patterns or secret-bearing filenames in the extracted files.
- structure: passed. No package.json at the archive root.
- build smoke: skipped. Submitted code is never executed in the web service. Install, build and run checks belong to a sandbox runner, which is not wired in yet.

## Run it

See the files at the root of this repo and the paper for how the code runs.

## Second run: real model generation (December 7, 2026)

The first run's candidates came from a bundled local sampler. The second run replaced the sampler with a real model and kept every other stage identical: same tasks, same prompts, same sampling settings, same sandbox scoring, same verifier-first selection.

- Model: `nvidia/nemotron-3-ultra-550b-a55b:free`, a free model served by OpenRouter, chosen as the largest Nemotron free variant. It answered the probe on the first try and produced all 30 candidates; no fallback was needed.
- Generation: 30 calls, 3,220 prompt tokens, 16,785 completion tokens, 20,005 total. OpenRouter reported the cost of every call as $0. The judge pass cost another 1,952 tokens at $0 and agreed with the verifier's top pick on 1 of 3 tasks; selection stayed verifier-first.
- One adjustment the model forced: Nemotron 3 Ultra is a reasoning model, and at the original 400-token cap it spent the budget on reasoning and returned no code. The generation cap in `floo-adapter/gen_openrouter.py` is 2,000 tokens. After that, every candidate arrived in a single attempt.
- Result: 30 candidate episodes in a fresh floo sandbox, 27 valid, 3 interrupted by design and never rewarded, zero leaks. Every one of the 30 candidates scored a perfect 1.0 on the hidden test vectors. The sampler run, by construction, had 19 perfect of 30. Winners per task went into a rebuilt 3-row dataset in floo storage under `uploads/rl-loop/2026-12-07-run2/`, SHA-256 c4a3de15b3391af379ceb215374710b2de0b2c1f737bd5135c3e97e90e4f0fd5, verified by a signed download.
- Drivers: `floo-adapter/gen_openrouter.py` (generation, host-side, through the OpenRouter API), `floo-adapter/run_loop2.py` (the full second run), `floo-adapter/in_sandbox/select_train.py` (selection, dataset, gradient probe inside the sandbox).
