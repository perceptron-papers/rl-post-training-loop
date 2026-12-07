# Results: agentenv-episode-reset

Versioned run record for the local-fixture half of "Can you install
once and still get 1,000 clean RL episodes?" (Perceptron Papers
editorial backlog, Dec 7, 2026). Evidence classes are kept separate,
per the repo contract. **Local fixture** results are the only
measured results in this file.

## Local fixture (measured)

### Runs

| Run ID | Date | Setup | Result |
|---|---|---|---|
| local-2026-12-07-01 | Dec 7, 2026, ~12:50 ET | `make verify`, first run | 7/7 assertions passed |
| local-2026-12-07-02 | Dec 7, 2026, ~12:52 ET | `make clean && make verify`, fresh state | 7/7 assertions passed |

`artifacts/results.json` (and its copy `artifacts/results-run-02.json`)
holds run 02's full per-episode record. Run 01's per-episode artifact
was overwritten by run 02 (verify writes one artifact path); run 01's
summary figures below are from its console output. Timing differences
between the two runs are shared-VM noise; the correctness results are
identical.

### Environment and versions

- Python **3.12.3** (manager and base env). Platform: Linux VM,
  1.5 shared CPUs, 4 cores visible.
- Base environment: virtualenv with the pinned set
  `more-itertools==10.5.0`, `attrs==24.2.0`, installed from
  `requirements.txt` by pip, once per run.
- Settings: 100 episodes, one sequential worker, all jobs submitted
  at one instant. Interrupted set {13, 29, 47, 61, 83, 97} killed
  0.4s into the episode; duplicate-emission set {8, 24, 40, 56, 72,
  88}. All data synthetic; no network during episodes, no accounts,
  no credentials.

### Install

| | Run 01 | Run 02 |
|---|---|---|
| Install count | 1 | 1 |
| Install wall time (venv + pip) | 9.702s | 8.733s |

The installer refuses a second install; the count is read back from
`INSTALL.json` at assertion time, not assumed.

### Main run: outcomes (correctness denominator: 100 episodes)

| Measure | Run 01 | Run 02 |
|---|---|---|
| Attempted | 100 | 100 |
| Valid (completed) | 94 | 94 |
| Interrupted (invalid, unrewarded) | 6 | 6 |
| Failed | 0 | 0 |
| Rewards counted | 94 | 94 |
| Duplicate emissions suppressed | 6 | 6 |
| Marker leaks at episode starts | 0 | 0 |
| Final state leaks | 0 | 0 |

Every valid episode was rewarded exactly once; the rewarded set is
exactly the attempted set minus the interrupted set, in both runs.
No interrupted episode appears in the ledger.

### Negative control (both runs)

With the reset deliberately broken (cleanup skipped), the
cleanliness check reported leakage at the next episode starts:
episode 2 start, 4 leaks (workspace marker and scratch log, shared
temp marker, proc_state files, live holder pid among them); episode
3 start, 6 leaks. A working reset then cleaned the control run root;
no holder process from either phase was alive after the runs.

### Timings

| Measure | Run 01 | Run 02 |
|---|---|---|
| Episodes phase wall (100 episodes incl. resets) | 21.266s | 25.854s |
| Overall wall (install + control + episodes) | 31.545s | 35.187s |
| Valid episodes per hour (episodes phase) | 15,912.8 | 13,089.0 |
| Queue latency p95 | 19.8646s | 24.3842s |
| Queue latency max | n/r | 25.6362s |
| Mean episode duration | n/r | 0.2056s |
| Mean completed-episode duration | n/r | 0.193s |
| Mean reset duration | n/r | 0.0521s |
| Max reset duration | n/r | 0.1026s |

Queue latency is defined as episode start minus the single batch
submit instant, under one sequential worker: the last episodes wait
for nearly the whole phase. It measures batch wait under this
design, not scheduling overhead, and it is reported as defined.

Throughput in context: a completed episode takes about 0.19s of
work and about 0.05s of reset. The reset is roughly a fifth of the
per-episode cost at this scale, and it is the part the paper is
about: it held, 100 times in a row, twice.

### Cost

Local observed spend: **$0**. The run used this VM only; no bill
exists. Local compute time (run 02): 25.854s of single-worker wall
time for the episodes phase, plus 8.733s one-time install.

Time per valid reward (run 02): 25.854s / 94 = **0.275s**.

## Hosted observed (floo, Dec 7, 2026)

Run ID `floo-2026-12-07-01`, Dec 7, 2026, evening ET. floo-org only.
The full post-training loop ran on floo's three primitives: sandboxes
(episodes), the AI gateway (candidate generation and judging), and
managed storage (artifacts). One of the three failed; the record
below keeps the failure in the open.

### Sandboxes and storage: the loop ran

- Apps: sandboxes under `perceptron-benchmark`; storage on a new app
  `perceptron-rl-loop` (managed storage service `files`, dev bucket),
  written through signed upload policies from the floo API and
  verified with `floo storage ls` and a signed GET round trip
  (SHA-256 of the downloaded dataset matched the uploaded bytes).
- Sandbox create 0.60s. Project upload (15 files) 1.40s. File reads
  back from the sandbox (artifacts) 0.09 to 0.13s each, no machine
  attached.
- Stage A (clean run, sandbox sb-58c4fd03007cee40467cbd): install
  once, 3.248s (Python 3.12.16, more-itertools 10.5.0, attrs 24.2.0).
  Negative control detected leakage under a broken reset. Main run:
  36 episodes attempted, 32 valid, 4 interrupted, 0 failed, 32
  rewards counted, 4 duplicate emissions suppressed, zero marker
  leaks at episode starts and in the final state. 7/7 assertions
  passed. Episodes phase wall 9.315s for the whole stage.
- Stage B (sandbox sb-005f1843955b0c61ac3d13): 30 candidate
  implementations evaluated as episodes in the same environment:
  27 valid, 3 interrupted (killed mid-run, never rewarded), 0 failed,
  27 rewards counted, 3 duplicate emissions suppressed, zero leaks.
- Stage C: rejection-sampling selection, verifier-first. Per task,
  9 candidates scored; the best candidate for each of the three
  tasks scored a perfect 1.0 on the hidden vectors. Dataset built:
  3 rows (task prompt, selected solution, reward, provenance),
  stored in floo storage as `dataset.jsonl`.
- Stage D: a real gradient update ran in the sandbox: a numpy MLP
  (6-16-1, plain SGD, 300 epochs) trained on the 32 valid stage-A
  trajectories to predict episode reward from trajectory features.
  Loss fell from 0.10254 to 0.000261. This is a probe on trajectory
  features, not language-model fine-tuning; the loop is a
  post-training data loop, and the gradient step it still lacks is
  a weight update on the selected text data.
- Artifacts in floo storage, prefix `uploads/rl-loop/2026-12-07/`:
  traces.jsonl (32 trajectories, 9.4 KB), candidates.jsonl
  (30 candidates, 5.5 KB), dataset.jsonl (3 rows, 1.8 KB),
  loop_summary.json (5.0 KB). Uploads: 1.0 to 1.7s each.

### The gateway: zero successful calls

The generation and judging stage was designed for floo's AI gateway.
It completed no calls. From inside the sandbox, `GET /v1/models`
listed 9 models. Eight returned HTTP 400 MODEL_NOT_AVAILABLE: this
key may call only `reflection/beam-1.0-501b-a23b`. That model
returned HTTP 502 MODEL_PROVIDER_UNAVAILABLE, "The model provider
refused floo's key," on every attempt: 8+ tries across two sandbox
apps over roughly 30 minutes, plus a full recorded sweep of all 9
models at 23:30 UTC (in the run's gateway_attempts record). Three
judge calls failed the same way (400). A bug report went to floo
through `floo feedback` during the run.

Because the gateway produced nothing, the 30 candidates came from a
local sampler program (correct implementations and single-fault
mutations of them), labeled as a sampler in every record. The
evaluation, selection, dataset, and gradient stages ran on those
candidates unchanged. What this run proves about floo sandboxes and
storage stands. What it proves about the gateway is that, tonight,
it could not be used at all.

### Friction inside the run

- The first stage-A attempt crashed in the host-side wrapper (it
  imported the pinned deps into the wrong interpreter) after the
  episodes had run; the in-sandbox rerun then inherited the first
  attempt's rewards inbox, which contaminated the duplicate count
  (76 instead of 4). Stage A was therefore rerun clean in a fresh
  sandbox; the clean run is the recorded one. The lesson is the
  harness's, not floo's.
- The gateway's model list advertises 9 models to a key that may
  call 1. The list and the entitlement disagree.
- Sandbox apps are a separate namespace from web apps:
  `App.lookup` does not find a deployed web app by name.

### Cost (hosted)

- Gateway: $0. Zero calls completed; nothing was billed for tokens.
- Sandboxes and storage: floo's billing ledger for floo-org
  (period Dec 1 to 7, provisional, settling Dec 8) shows aggregate
  lines, not per-run attribution: Sandbox CPU $0.000771
  (0.0171 vCPU-hours at $0.045), Sandbox memory $0.000725
  (0.0483 GiB-hours at $0.015), File storage $0.0000838. The
  per-sandbox export was empty in the provisional ledger, so a
  per-run billed figure is **not observed**; the whole loop's
  sandbox lifetime was about 35 minutes of small (1 vCPU) sandboxes
  across three sandboxes, which the rate card prices in fractions
  of a cent.


## Operator reported

None. No operator or third party reported any figure used here.

## Rate-card model (modeled, not observed)

Formula: modeled cost = compute seconds × list rate per
vCPU-second, episodes treated as single-vCPU work (they are, in
this fixture: one sequential worker, short CPU bursts).

Rate input: **$0.000014 per vCPU-second**, the E2B list figure from
the desk's Dec 6, 2026 pricing dossier. It is used here only as a
model input. It was not re-verified in this run and no E2B run was
made.

Modeled on run 02 figures:

- Episodes phase: 25.854 vCPU-s × $0.000014 = **$0.000362** per
  100-episode batch.
- Per valid reward: $0.000362 / 94 = **$0.0000039**.
- Including the one-time install, amortized over this batch only:
  (25.854 + 8.733) × $0.000014 = $0.000484, or $0.0000052 per valid
  reward. At 1,000 episodes the install share per episode falls by
  roughly 10x; that is arithmetic on these figures, not a 1,000
  episode measurement.

## Failures and friction

- No assertion failed in either run. No episode failed outside the
  injected faults.
- The only wrinkle: run 01's per-episode artifact was overwritten
  by run 02 because verify writes a single artifact path. Run 02's
  artifact is preserved twice (`results.json`,
  `results-run-02.json`). A future version should name artifacts by
  run id.

## What was not run

- 1,000 episodes. Gated on these cost figures and a separate
  go-ahead, per the backlog.
- Any hosted environment. The install-once, clone, reset procedure
  has not yet been run inside a floo sandbox or any other hosted
  sandbox; whether their reset and snapshot primitives hold the
  same way is the open question for the next stage.
- Concurrent workers. One worker, sequentially, by design.
