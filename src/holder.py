"""Background state-holder process.

Launched by an episode and deliberately NOT cleaned up by it. It holds
in-memory state (a growing counter) and keeps writing it to a state
file in the shared proc_state directory until killed or until its
safety lifetime expires. A correct reset must kill it and remove its
files; if it survives, the next episode's start-of-episode check sees
a live pid and a fresh heartbeat and reports process-state leakage.
"""

import json
import os
import sys
import time


def main() -> None:
    state_path = sys.argv[1]
    episode_id = int(sys.argv[2])
    deadline = time.time() + 120.0  # safety: never outlive 2 minutes
    counter = 0
    while time.time() < deadline:
        counter += 1
        payload = {
            "episode_id": episode_id,
            "pid": os.getpid(),
            "counter": counter,
            "heartbeat": time.time(),
        }
        tmp = state_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f)
        os.replace(tmp, state_path)
        time.sleep(0.1)


if __name__ == "__main__":
    main()
