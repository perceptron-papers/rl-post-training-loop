"""Stage B: evaluate gateway candidates as episodes in the same
environment. Candidate i is episode i (1..30). Fault injection:
interrupted {7, 18, 29} (mode slow, killed mid-run), duplicate
emissions {5, 16, 27}."""
import json, os, signal, subprocess, sys, time
PROJECT = "/rl"
sys.path.insert(0, os.path.join(PROJECT, "src"))
import env_manager as em

INTERRUPTED = {7, 18, 29}
DUPLICATE = {5, 16, 27}
KILL_AFTER_S = 0.4
HERE = os.path.dirname(os.path.abspath(__file__))

def mode_for(eid):
    if eid in INTERRUPTED: return "slow"
    if eid in DUPLICATE: return "duplicate"
    return "normal"

def main():
    data = json.load(open("/rl/candidates.json"))
    cands = data["candidates"]
    assert len(cands) == 30, len(cands)
    rr = em.RunRoot("candidates")
    ledger = em.Ledger(rr)
    offset = 0
    known_pids, records, total_leaks = [], [], []
    for cand in cands:
        eid = cand["candidate_id"]
        leaks = em.check_clean(rr, known_pids)
        if leaks:
            total_leaks.append({"episode_id": eid, "leaks": leaks})
        with open(os.path.join(rr.workspace, "solution.py"), "w") as f:
            f.write(cand["code"])
        t0 = time.time()
        proc = subprocess.Popen([em.base_python(), os.path.join(HERE, "candidate_episode.py"), str(eid), mode_for(eid), rr.root, cand["task"]], cwd=rr.workspace, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        if mode_for(eid) == "slow":
            time.sleep(KILL_AFTER_S)
            try: os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait(); status = "interrupted"
        else:
            proc.wait(timeout=60)
            done = os.path.join(rr.completed, f"{eid}.done")
            status = "completed" if (proc.returncode == 0 and os.path.exists(done)) else "failed"
        reward = None
        done = os.path.join(rr.completed, f"{eid}.done")
        if os.path.exists(done):
            reward = float(open(done).read().strip())
        for name in os.listdir(rr.proc_state):
            if name.endswith(".pid"):
                try: known_pids.append(int(open(os.path.join(rr.proc_state, name)).read().strip()))
                except ValueError: pass
        offset = ledger.drain_inbox(offset)
        rt0 = time.time(); em.reset(rr); reset_s = round(time.time() - rt0, 4)
        records.append({"episode_id": eid, "candidate_id": eid, "task": cand["task"], "mode": mode_for(eid), "status": status, "reward": reward, "duration_s": round(time.time() - t0, 4), "reset_s": reset_s})
        print("eval", eid, cand["task"], status, reward, flush=True)
    final_leaks = em.check_clean(rr, known_pids)
    valid = [r for r in records if r["status"] == "completed"]
    out = {"stage": "B", "records": records, "attempted": len(records), "valid": len(valid),
           "interrupted": len([r for r in records if r["status"] == "interrupted"]),
           "failed": len([r for r in records if r["status"] == "failed"]),
           "leaks_at_episode_starts": total_leaks, "final_leaks": final_leaks,
           "rewards_counted": len(ledger.counted),
           "rewarded_episode_ids": sorted(ledger.counted),
           "ledger_rewards": {str(k): v for k, v in sorted(ledger.counted.items())},
           "suppressed": [{"episode_id": e, "reason": r} for e, r in ledger.suppressed],
           "duplicate_emissions_suppressed": len([s for s in ledger.suppressed if s[1] == "duplicate emission"])}
    os.makedirs("/rl/artifacts", exist_ok=True)
    json.dump(out, open("/rl/artifacts/stage_b.json", "w"), indent=1)
    print("STAGE B DONE valid=", out["valid"], "counted=", out["rewards_counted"], flush=True)

if __name__ == "__main__":
    main()
