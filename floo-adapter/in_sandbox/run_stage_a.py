"""Stage A inside the floo sandbox: install once, negative control,
then 36 reset episodes using the ported local harness (src/)."""
import json, os, sys, time
PROJECT = "/rl"
sys.path.insert(0, os.path.join(PROJECT, "scripts"))
sys.path.insert(0, os.path.join(PROJECT, "src"))
import verify as V
import env_manager as em

V.EPISODES = 36
V.INTERRUPTED = {6, 15, 24, 33}
V.DUPLICATE = {5, 14, 23, 32}

def main():
    t0 = time.time()
    if em.install_count() >= 1:
        import json as _j
        install = _j.load(open(os.path.join(em.BASE_ENV, "INSTALL.json")))
        install["reused_existing_install"] = True
    else:
        install = em.install_base()
    control = V.phase_a_control()
    main_run = V.phase_b_main()
    counted = set(main_run["rewarded_episode_ids"])
    assertions = {
        "negative_control_detected_leakage": control["leak_detected_under_leaky_reset"],
        "install_happened_exactly_once": em.install_count() == 1,
        "zero_marker_leakage": len(main_run["leaks_at_episode_starts"]) == 0 and len(main_run["final_leaks"]) == 0,
        "interrupted_invalid_and_unrewarded": main_run["interrupted"] == len(V.INTERRUPTED) and not (counted & V.INTERRUPTED),
        "no_failed_episodes": main_run["failed"] == 0,
        "duplicate_rewards_suppressed": main_run["duplicate_emissions_suppressed"] == len(V.DUPLICATE),
        "every_valid_episode_rewarded_exactly_once": main_run["rewards_counted"] == main_run["valid"] and counted == set(range(1, V.EPISODES + 1)) - V.INTERRUPTED,
    }
    # Traces: the deterministic trajectory behind each valid episode.
    def run_workload(eid):
        # Same reward as src/workload.py, computed arithmetically:
        # chunking does not change a sum. Avoids importing the pinned
        # deps into the driver process (they live in the base env).
        st = (eid * 1103515245 + 12345) % (2**31)
        total = 0
        for _ in range(64):
            st = (st * 1103515245 + 12345) % (2**31)
            total += st % 100
        return round((total % 997) / 997.0, 6)
    traces = []
    for eid in sorted(counted):
        state = (eid * 1103515245 + 12345) % (2**31)
        values = []
        for _ in range(64):
            state = (state * 1103515245 + 12345) % (2**31)
            values.append(state % 100)
        traces.append({"episode_id": eid, "values": values, "reward": run_workload(eid)})
    out = {"stage": "A", "install": install, "negative_control": control,
           "main_run": main_run, "assertions": assertions,
           "passed": all(assertions.values()), "traces": traces,
           "wall_s": round(time.time() - t0, 3)}
    os.makedirs("/rl/artifacts", exist_ok=True)
    with open("/rl/artifacts/stage_a.json", "w") as f:
        json.dump(out, f, indent=1)
    print("STAGE A DONE passed=", out["passed"], "valid=", main_run["valid"], flush=True)

if __name__ == "__main__":
    main()
