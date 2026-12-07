"""One candidate-evaluation episode. Same contract as episode.py:
leaves the three markers, never cleans up; completion before reward;
the manager's reset and ledger do the auditing."""
import json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from tasks_ref import reference, vectors

def main():
    episode_id = int(sys.argv[1]); mode = sys.argv[2]; run_root = sys.argv[3]
    task = sys.argv[4]
    workspace = os.getcwd()
    shared_tmp = os.path.join(run_root, "tmp")
    proc_state = os.path.join(run_root, "proc_state")
    inbox = os.path.join(run_root, "rewards_inbox.jsonl")
    with open(os.path.join(workspace, f"MARKER_{episode_id}.txt"), "w") as f:
        f.write(f"candidate episode {episode_id} was here\n")
    with open(os.path.join(shared_tmp, f"marker_{episode_id}.tmp"), "w") as f:
        f.write(f"temp state from candidate episode {episode_id}\n")
    state_path = os.path.join(proc_state, f"holder_{episode_id}.json")
    holder = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "holder.py"), state_path, str(episode_id)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(os.path.join(proc_state, f"holder_{episode_id}.pid"), "w") as f:
        f.write(str(holder.pid))
    if mode == "slow":
        time.sleep(30)
        return
    # Evaluate the candidate solution sitting in the workspace.
    reward = 0.0
    sol_path = os.path.join(workspace, "solution.py")
    try:
        ns = {}
        with open(sol_path) as f:
            exec(compile(f.read(), "solution.py", "exec"), ns)
        solve = ns["solve"]
        vecs = vectors(task)
        passed = 0
        for v in vecs:
            try:
                if solve(list(v)) == reference(task, list(v)):
                    passed += 1
            except Exception:
                pass
        reward = round(passed / len(vecs), 6)
    except Exception:
        reward = 0.0
    with open(os.path.join(run_root, "completed", f"{episode_id}.done"), "w") as f:
        f.write(f"{reward}\n")
    for seq in range(2 if mode == "duplicate" else 1):
        with open(inbox, "a") as f:
            f.write(json.dumps({"episode_id": episode_id, "reward": reward, "emission_seq": seq}) + "\n")

if __name__ == "__main__":
    main()
