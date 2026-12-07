#!/usr/bin/env python3
"""Full verification run for agentenv-episode-reset.

Starts from a clean slate (removes base_env/ and run/), installs the
pinned dependency set exactly once, then:

  Phase A, negative control: 3 episodes with a deliberately leaky
  reset. The cleanliness check MUST report leakage. This proves the
  detector has teeth before its silence in phase B is believed.

  Phase B, main run: 100 episodes submitted to a single-worker queue
  at one submit instant. Deterministic fault injection:
    interrupted (killed mid-run): 13, 29, 47, 61, 83, 97
    duplicate reward emission:     8, 24, 40, 56, 72, 88
  Assertions: zero marker leakage at every episode start, install
  count exactly 1, interrupted episodes invalid and unrewarded,
  duplicate emissions suppressed, every valid episode rewarded
  exactly once.

Writes artifacts/results.json and prints a summary. Exit 0 on pass.
"""

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT, "src"))
import env_manager as em  # noqa: E402

EPISODES = 100
INTERRUPTED = {13, 29, 47, 61, 83, 97}
DUPLICATE = {8, 24, 40, 56, 72, 88}
KILL_AFTER_S = 0.4


def mode_for(episode_id: int) -> str:
    if episode_id in INTERRUPTED:
        return "slow"
    if episode_id in DUPLICATE:
        return "duplicate"
    return "normal"


def run_episode(rr: em.RunRoot, episode_id: int, mode: str) -> dict:
    """Run one episode; return its record (without queue fields)."""
    t0 = time.time()
    proc = subprocess.Popen(
        [em.base_python(), os.path.join(em.SRC, "episode.py"),
         str(episode_id), mode, rr.root],
        cwd=rr.workspace,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    status = "completed"
    if mode == "slow":
        time.sleep(KILL_AFTER_S)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        status = "interrupted"
    else:
        proc.wait(timeout=30)
        if proc.returncode != 0 or not os.path.exists(
                os.path.join(rr.completed, f"{episode_id}.done")):
            status = "failed"
    holder_pids = []
    for name in os.listdir(rr.proc_state):
        if name.endswith(".pid"):
            try:
                with open(os.path.join(rr.proc_state, name)) as f:
                    holder_pids.append(int(f.read().strip()))
            except ValueError:
                pass
    return {
        "episode_id": episode_id,
        "mode": mode,
        "status": status,
        "duration_s": round(time.time() - t0, 4),
        "holder_pids": holder_pids,
    }


def p95(values: list) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def phase_a_control() -> dict:
    rr = em.RunRoot("control")
    ledger = em.Ledger(rr)
    offset = 0
    leaks_seen = []
    known_pids: list = []
    for eid in (1, 2, 3):
        leaks = em.check_clean(rr, known_pids)
        leaks_seen.append({"episode_id": eid, "leaks": leaks})
        rec = run_episode(rr, eid, "normal")
        known_pids.extend(rec["holder_pids"])
        offset = ledger.drain_inbox(offset)
        em.reset(rr, leaky=True)  # deliberately broken reset
    # The control passes only if leakage was detected at some start.
    detected = any(entry["leaks"] for entry in leaks_seen)
    em.reset(rr)  # real reset so no holder outlives the run
    return {"leak_detected_under_leaky_reset": detected,
            "per_episode": leaks_seen}


def phase_b_main() -> dict:
    rr = em.RunRoot("main")
    ledger = em.Ledger(rr)
    offset = 0
    known_pids: list = []
    records = []
    total_leaks = []

    submit_time = time.time()  # all 100 jobs submitted at one instant
    phase_t0 = time.time()
    for eid in range(1, EPISODES + 1):
        start_time = time.time()
        leaks = em.check_clean(rr, known_pids)
        if leaks:
            total_leaks.append({"episode_id": eid, "leaks": leaks})
        rec = run_episode(rr, eid, mode_for(eid))
        rec["queue_latency_s"] = round(start_time - submit_time, 4)
        known_pids.extend(rec["holder_pids"])
        offset = ledger.drain_inbox(offset)
        reset_t0 = time.time()
        em.reset(rr)
        rec["reset_s"] = round(time.time() - reset_t0, 4)
        records.append(rec)
    phase_wall = time.time() - phase_t0

    final_leaks = em.check_clean(rr, known_pids)
    valid = [r for r in records if r["status"] == "completed"]
    interrupted = [r for r in records if r["status"] == "interrupted"]
    failed = [r for r in records if r["status"] == "failed"]
    dup_suppressed = [s for s in ledger.suppressed
                      if s[1] == "duplicate emission"]
    queue_latencies = [r["queue_latency_s"] for r in records]

    return {
        "records": records,
        "phase_wall_s": round(phase_wall, 3),
        "attempted": len(records),
        "valid": len(valid),
        "interrupted": len(interrupted),
        "failed": len(failed),
        "leaks_at_episode_starts": total_leaks,
        "final_leaks": final_leaks,
        "rewards_counted": len(ledger.counted),
        "rewarded_episode_ids": sorted(ledger.counted),
        "suppressed": [{"episode_id": e, "reason": r}
                       for e, r in ledger.suppressed],
        "duplicate_emissions_suppressed": len(dup_suppressed),
        "queue_latency_p95_s": round(p95(queue_latencies), 4),
        "queue_latency_max_s": round(max(queue_latencies), 4),
        "valid_episodes_per_hour": round(
            len(valid) / (phase_wall / 3600.0), 1) if phase_wall else 0.0,
    }


def main() -> int:
    overall_t0 = time.time()
    for path in (em.BASE_ENV, os.path.join(PROJECT, "run"),
                 os.path.join(PROJECT, "artifacts")):
        shutil.rmtree(path, ignore_errors=True)
    os.makedirs(os.path.join(PROJECT, "artifacts"), exist_ok=True)

    install = em.install_base()
    control = phase_a_control()
    main_run = phase_b_main()
    overall_wall = time.time() - overall_t0

    counted_ids = set(main_run["rewarded_episode_ids"])
    assertions = {
        "negative_control_detected_leakage":
            control["leak_detected_under_leaky_reset"],
        "install_happened_exactly_once": em.install_count() == 1,
        "zero_marker_leakage_100_episodes":
            len(main_run["leaks_at_episode_starts"]) == 0
            and len(main_run["final_leaks"]) == 0,
        "interrupted_invalid_and_unrewarded":
            main_run["interrupted"] == len(INTERRUPTED)
            and not (counted_ids & INTERRUPTED),
        "no_failed_episodes": main_run["failed"] == 0,
        "duplicate_rewards_suppressed":
            main_run["duplicate_emissions_suppressed"] == len(DUPLICATE),
        "every_valid_episode_rewarded_exactly_once":
            main_run["rewards_counted"] == main_run["valid"]
            and counted_ids == set(range(1, EPISODES + 1)) - INTERRUPTED,
    }
    passed = all(assertions.values())

    artifact = {
        "run_id": "local-2026-12-07-01",
        "date": "2026-12-07",
        "install": install,
        "negative_control": control,
        "main_run": main_run,
        "overall_wall_s": round(overall_wall, 3),
        "assertions": assertions,
        "passed": passed,
    }
    with open(os.path.join(PROJECT, "artifacts", "results.json"), "w") as f:
        json.dump(artifact, f, indent=2)

    print(f"install: once, {install['install_seconds']}s, "
          f"python {install['python']}, more-itertools "
          f"{install['more_itertools']}, attrs {install['attrs']}")
    print(f"negative control (leaky reset): leakage detected = "
          f"{control['leak_detected_under_leaky_reset']}")
    print(f"main run: attempted {main_run['attempted']}, "
          f"valid {main_run['valid']}, "
          f"interrupted {main_run['interrupted']}, "
          f"failed {main_run['failed']}")
    print(f"rewards counted {main_run['rewards_counted']}, "
          f"duplicates suppressed "
          f"{main_run['duplicate_emissions_suppressed']}")
    print(f"episodes phase wall {main_run['phase_wall_s']}s, "
          f"valid episodes/hour {main_run['valid_episodes_per_hour']}, "
          f"queue p95 {main_run['queue_latency_p95_s']}s")
    for name, ok in assertions.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print(f"overall wall {round(overall_wall, 3)}s, "
          f"result: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
