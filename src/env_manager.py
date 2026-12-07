"""Environment manager: install once, clone per episode, reset between.

The base environment is a Python virtualenv created from
requirements.txt exactly once. Each episode runs in a fresh workspace
cloned from seed/ and is executed by the base env's Python.

Reset contract, applied between episodes:
  - kill any holder process recorded in proc_state (by pid),
  - empty the shared temp directory,
  - empty proc_state,
  - delete the episode workspace and re-clone it from seed/.

The start-of-episode cleanliness check is the audit: before each
episode the manager verifies the workspace listing equals the seed
listing, the shared temp dir is empty, proc_state is empty, and no
previously recorded holder pid is alive. Any violation is a leak.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_ENV = os.path.join(PROJECT, "base_env")
SEED = os.path.join(PROJECT, "seed")
SRC = os.path.join(PROJECT, "src")


def base_python() -> str:
    return os.path.join(BASE_ENV, "bin", "python")


def install_base() -> dict:
    """Create the base environment and install pinned deps. Once.

    Returns install metadata. A second call while a complete install
    exists raises, so 'install exactly once' is enforced, not assumed.
    """
    marker = os.path.join(BASE_ENV, "INSTALL.json")
    if os.path.exists(marker):
        raise RuntimeError("base environment already installed")
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "venv", BASE_ENV],
                   check=True, capture_output=True)
    subprocess.run([os.path.join(BASE_ENV, "bin", "pip"), "install", "-q",
                    "-r", os.path.join(PROJECT, "requirements.txt")],
                   check=True, capture_output=True)
    seconds = time.time() - t0
    versions = subprocess.run(
        [base_python(), "-c",
         "import more_itertools, attrs, sys;"
         "print(more_itertools.__version__, attrs.__version__, sys.version.split()[0])"],
        check=True, capture_output=True, text=True).stdout.split()
    meta = {
        "install_count": 1,
        "install_seconds": round(seconds, 3),
        "more_itertools": versions[0],
        "attrs": versions[1],
        "python": versions[2],
    }
    with open(marker, "w") as f:
        json.dump(meta, f, indent=2)
    return meta


def install_count() -> int:
    marker = os.path.join(BASE_ENV, "INSTALL.json")
    if not os.path.exists(marker):
        return 0
    with open(marker) as f:
        return json.load(f)["install_count"]


def seed_listing() -> list:
    out = []
    for root, _dirs, files in os.walk(SEED):
        for name in files:
            out.append(os.path.relpath(os.path.join(root, name), SEED))
    return sorted(out)


def workspace_listing(workspace: str) -> list:
    out = []
    for root, _dirs, files in os.walk(workspace):
        for name in files:
            out.append(os.path.relpath(os.path.join(root, name), workspace))
    return sorted(out)


class RunRoot:
    """All mutable state for one batch run, under run/<name>/."""

    def __init__(self, name: str):
        self.root = os.path.join(PROJECT, "run", name)
        self.workspace = os.path.join(self.root, "workspace")
        self.tmp = os.path.join(self.root, "tmp")
        self.proc_state = os.path.join(self.root, "proc_state")
        self.completed = os.path.join(self.root, "completed")
        self.inbox = os.path.join(self.root, "rewards_inbox.jsonl")
        for d in (self.workspace, self.tmp, self.proc_state, self.completed):
            os.makedirs(d, exist_ok=True)
        open(self.inbox, "a").close()
        self.clone_workspace()

    def clone_workspace(self) -> None:
        shutil.rmtree(self.workspace, ignore_errors=True)
        shutil.copytree(SEED, self.workspace)


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def check_clean(rr: RunRoot, known_holder_pids: list) -> list:
    """Return a list of leak descriptions; empty means clean."""
    leaks = []
    listing = workspace_listing(rr.workspace)
    if listing != seed_listing():
        extra = [p for p in listing if p not in seed_listing()]
        leaks.append(f"workspace not at seed state, extra={extra}")
    tmp_files = os.listdir(rr.tmp)
    if tmp_files:
        leaks.append(f"shared tmp not empty: {sorted(tmp_files)}")
    ps_files = os.listdir(rr.proc_state)
    if ps_files:
        leaks.append(f"proc_state not empty: {sorted(ps_files)}")
    for pid in known_holder_pids:
        if pid_alive(pid):
            leaks.append(f"holder pid {pid} still alive")
    return leaks


def reset(rr: RunRoot, leaky: bool = False) -> None:
    """Restore the run root to seed state.

    leaky=True skips the actual cleanup (used only by the negative
    control, to prove the cleanliness check catches a bad reset).
    """
    if leaky:
        return
    for name in os.listdir(rr.proc_state):
        if name.endswith(".pid"):
            try:
                with open(os.path.join(rr.proc_state, name)) as f:
                    pid = int(f.read().strip())
                os.kill(pid, signal.SIGKILL)
            except (ValueError, ProcessLookupError, PermissionError):
                pass
    # Give killed holders a moment to actually die.
    deadline = time.time() + 2.0
    while time.time() < deadline:
        alive = []
        for name in os.listdir(rr.proc_state):
            if name.endswith(".pid"):
                try:
                    with open(os.path.join(rr.proc_state, name)) as f:
                        pid = int(f.read().strip())
                    if pid_alive(pid):
                        alive.append(pid)
                except ValueError:
                    pass
        if not alive:
            break
        time.sleep(0.05)
    for d in (rr.tmp, rr.proc_state):
        for name in os.listdir(d):
            os.remove(os.path.join(d, name))
    rr.clone_workspace()


class Ledger:
    """Reward ledger with exactly-once counting.

    A reward emission is counted only if the episode has a completion
    record, and only the first emission per episode id counts.
    Duplicate emissions and emissions from uncompleted episodes are
    recorded as suppressed, never counted.
    """

    def __init__(self, rr: RunRoot):
        self.rr = rr
        self.counted = {}       # episode_id -> reward
        self.suppressed = []    # list of (episode_id, reason)

    def completed(self, episode_id: int) -> bool:
        return os.path.exists(
            os.path.join(self.rr.completed, f"{episode_id}.done"))

    def drain_inbox(self, offset: int) -> int:
        """Process new inbox lines from byte offset; return new offset."""
        with open(self.rr.inbox) as f:
            f.seek(offset)
            lines = f.readlines()
            new_offset = f.tell()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            eid = rec["episode_id"]
            if eid in self.counted:
                self.suppressed.append((eid, "duplicate emission"))
            elif not self.completed(eid):
                self.suppressed.append((eid, "no completion record"))
            else:
                self.counted[eid] = rec["reward"]
        return new_offset
