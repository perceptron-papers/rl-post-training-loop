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
