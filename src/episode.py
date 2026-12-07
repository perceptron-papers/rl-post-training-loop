"""One episode.

Run by the environment manager as a subprocess of the base
environment's Python, with the episode workspace as cwd.

An episode deliberately dirties all three state channels:
  1. a marker file inside its workspace,
  2. a marker file inside the SHARED temp directory,
  3. a background holder process that keeps state in the SHARED
     proc_state directory and keeps running after the episode ends.

The episode never cleans any of this up. Cleanup is the reset's job,
and the next episode is the audit.

Modes:
  normal     run the workload, write completion file, emit reward once
  duplicate  same, but emit the reward twice (a retry that replays)
  slow       write markers, launch holder, then sleep before
             completing; the manager kills this process group
             mid-run to simulate an interrupted episode. It never
             writes the completion file and never emits a reward.
"""

import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from workload import run_workload  # noqa: E402


def main() -> None:
    episode_id = int(sys.argv[1])
    mode = sys.argv[2]
    run_root = sys.argv[3]
    workspace = os.getcwd()

    shared_tmp = os.path.join(run_root, "tmp")
    proc_state = os.path.join(run_root, "proc_state")
    inbox = os.path.join(run_root, "rewards_inbox.jsonl")

    # Marker 1: file in the workspace.
    with open(os.path.join(workspace, f"MARKER_{episode_id}.txt"), "w") as f:
        f.write(f"episode {episode_id} was here\n")
    with open(os.path.join(workspace, "scratch.log"), "a") as f:
        f.write(f"episode {episode_id} scratch\n")

    # Marker 2: file in the shared temp directory.
    with open(os.path.join(shared_tmp, f"marker_{episode_id}.tmp"), "w") as f:
        f.write(f"temp state from episode {episode_id}\n")

    # Marker 3: background holder process holding state. Same process
    # group as the episode, so a group kill takes it down too; on a
    # normal episode exit it keeps running on purpose.
    state_path = os.path.join(proc_state, f"holder_{episode_id}.json")
    holder = subprocess.Popen(
        [sys.executable,
         os.path.join(os.path.dirname(os.path.abspath(__file__)), "holder.py"),
         state_path, str(episode_id)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    with open(os.path.join(proc_state, f"holder_{episode_id}.pid"), "w") as f:
        f.write(str(holder.pid))

    if mode == "slow":
        # Interrupted-episode simulation: the manager kills us here,
        # before completion, before any reward.
        time.sleep(30)
        return

    reward = run_workload(episode_id)

    # Completion is recorded before emission; the ledger only counts
    # rewards from episodes with a completion record.
    with open(os.path.join(run_root, "completed", f"{episode_id}.done"), "w") as f:
        f.write(f"{reward}\n")

    emissions = 2 if mode == "duplicate" else 1
    for seq in range(emissions):
        with open(inbox, "a") as f:
            f.write(json.dumps({
                "episode_id": episode_id,
                "reward": reward,
                "emission_seq": seq,
            }) + "\n")


if __name__ == "__main__":
    main()
