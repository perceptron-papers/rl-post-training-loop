"""Host driver for the floo post-training loop.

Creates one floo sandbox (app perceptron-benchmark, floo-org),
uploads the episode-reset project, and runs, in order:
  A: install-once + negative control + 36 reset episodes (in sandbox)
  B: gateway candidate generation (in sandbox) + 30 candidate episodes
  C: gateway judge calls + rejection-sampling selection + dataset
  D: numpy gradient-update probe on selected trajectories
Then downloads the artifacts through sandbox file reads (no-machine
calls) and uploads them to floo managed storage (app
perceptron-rl-loop, service files) through signed upload policies,
verifying the round trip with floo storage ls and a signed GET.
Secrets are read from the environment / key file and never printed.
"""
import hashlib, json, os, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)  # the agentenv-episode-reset project
SB_DIR = os.path.join(HERE, "in_sandbox")
OUT = os.path.join(HERE, "run-output")
os.makedirs(OUT, exist_ok=True)
ORG = "7fe2d828-62e7-4211-99e5-b43d46fb7466"
APP_ID = os.environ["FLOO_RL_APP_ID"]  # app that owns the storage service
SVC_ID = os.environ["FLOO_RL_SVC_ID"]  # its managed storage service id
KEY = os.environ["FLOO_API_KEY"]
LOG = {"events": []}

def ev(name, **kw):
    e = {"t": time.strftime("%H:%M:%S"), "name": name, **kw}
    LOG["events"].append(e)
    print(json.dumps(e), flush=True)

def timed(name, fn):
    t0 = time.time(); r = fn(); ev(name, seconds=round(time.time() - t0, 3)); return r

import floo_sandbox as floo

def run(sb, *args):
    p = sb.exec(*args); p.wait()
    return p.returncode, "".join(p.stdout or ""), "".join(p.stderr or "")

def wait_for_file(sb, path, marker, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            txt = sb.filesystem.read_text(path)
            if marker in txt:
                return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(10)
    raise TimeoutError(path)

def main():
    app = timed("app_lookup", lambda: floo.App.lookup("perceptron-benchmark", create_if_missing=True))
    if os.environ.get("REUSE_SB"):
        sb = floo.Sandbox.from_id(os.environ["REUSE_SB"]); ev("sandbox_reused", id=sb.object_id)
    else:
        sb = timed("sandbox_create", lambda: floo.Sandbox.create(app=app, timeout=3600))
    ev("sandbox_id", id=sb.object_id)
    LOG["sandbox_id"] = sb.object_id
    try:
        files = []
        for sub in ("src", "seed"):
            d = os.path.join(PROJ, sub)
            for name in sorted(os.listdir(d)):
                if name.endswith((".py", ".txt")):
                    files.append((os.path.join(d, name), f"/rl/{sub}/{name}"))
        files.append((os.path.join(PROJ, "requirements.txt"), "/rl/requirements.txt"))
        files.append((os.path.join(PROJ, "scripts", "verify.py"), "/rl/scripts/verify.py"))
        for name in os.listdir(SB_DIR):
            if name.endswith(".py"):
                files.append((os.path.join(SB_DIR, name), f"/rl/{name}"))
        files.append((os.path.join(PROJ, "src", "holder.py"), "/rl/holder.py"))
        for d in ("/rl/src", "/rl/seed", "/rl/scripts", "/rl/artifacts"):
            sb.filesystem.make_directory(d)
        def upload_all():
            for src, dst in files:
                sb.filesystem.write_text(open(src).read(), dst)
        timed("upload_project_files", upload_all)
        ev("files_uploaded", count=len(files))
        rc, out, err = run(sb, "bash", "-c", "cd /rl && nohup python3 run_stage_a.py > stage_a.log 2>&1 & echo started")
        ev("stage_a_launch", rc=rc, out=out.strip()[:100])
        w = wait_for_file(sb, "/rl/stage_a.log", "STAGE A DONE")
        ev("stage_a_wait", seconds=w)
        rc, out, err = run(sb, "bash", "-c", "cd /rl && nohup python3 gen_candidates.py > gen.log 2>&1 & echo started")
        w = wait_for_file(sb, "/rl/gen.log", "GEN DONE")
        ev("gen_wait", seconds=w)
        rc, out, err = run(sb, "bash", "-c", "cd /rl && nohup python3 eval_candidates.py > eval.log 2>&1 & echo started")
        w = wait_for_file(sb, "/rl/eval.log", "STAGE B DONE")
        ev("stage_b_wait", seconds=w)
        rc, out, err = run(sb, "bash", "-c", "cd /rl && pip install -q numpy 2>&1 | tail -1; nohup python3 judge_select_train.py > cd.log 2>&1 & echo started")
        ev("stage_cd_launch", rc=rc)
        w = wait_for_file(sb, "/rl/cd.log", "STAGE CD DONE")
        ev("stage_cd_wait", seconds=w)
        # Download artifacts via file reads (no machine attached calls).
        arts = {}
        for name in ("stage_a.json", "stage_b.json", "stage_cd.json", "dataset.jsonl"):
            arts[name] = timed(f"download_{name}", lambda n=name: sb.filesystem.read_text(f"/rl/artifacts/{n}"))
        cands = timed("download_candidates", lambda: sb.filesystem.read_text("/rl/candidates.json"))
        stage_a = json.loads(arts["stage_a.json"]); stage_b = json.loads(arts["stage_b.json"]); stage_cd = json.loads(arts["stage_cd.json"])
        traces = stage_a["traces"]
        traces_jsonl = "\n".join(json.dumps(t) for t in traces) + "\n"
        cand_rows = json.loads(cands)["candidates"]
        cand_jsonl = "\n".join(json.dumps({"candidate_id": c["candidate_id"], "task": c["task"], "code": c["code"]}) for c in cand_rows) + "\n"
        summary = {"run_id": "floo-2026-12-07-01", "date": "2026-12-07", "sandbox_id": sb.object_id,
                   "stage_a": {k: stage_a[k] for k in ("install", "passed", "assertions", "wall_s")},
                   "stage_a_counts": {k: stage_a["main_run"][k] for k in ("attempted", "valid", "interrupted", "failed", "rewards_counted", "duplicate_emissions_suppressed")},
                   "stage_b_counts": {k: stage_b[k] for k in ("attempted", "valid", "interrupted", "failed", "rewards_counted", "duplicate_emissions_suppressed")},
                   "stage_cd": stage_cd}
        payloads = {"traces.jsonl": traces_jsonl, "candidates.jsonl": cand_jsonl,
                    "dataset.jsonl": arts["dataset.jsonl"], "loop_summary.json": json.dumps(summary, indent=1)}
        for name, text in payloads.items():
            open(os.path.join(OUT, name), "w").write(text)
        json.dump(summary, open(os.path.join(OUT, "loop_summary_full.json"), "w"), indent=1)
        ev("artifacts_downloaded", traces=len(traces), candidates=len(cand_rows), dataset_rows=stage_cd["dataset_rows"])
    finally:
        t0 = time.time()
        try: sb.terminate()
        except Exception as e: ev("terminate_error", err=str(e)[:200])
        ev("sandbox_terminate", seconds=round(time.time() - t0, 3))
    # Storage upload via signed POST policies.
    def signed_url(method, path, ctype=None):
        body = {"method": method, "object_path": path}
        if ctype: body["content_type"] = ctype
        req = urllib.request.Request(f"https://api.getfloo.com/v1/apps/{APP_ID}/managed-services/{SVC_ID}/signed-url?env=dev",
                                     data=json.dumps(body).encode(), method="POST")
        req.add_header("Authorization", "Bearer " + KEY)
        req.add_header("X-Floo-Org-Id", ORG)
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode())
    uploads = {}
    for name, text in payloads.items():
        path = f"uploads/rl-loop/2026-12-07/{name}"
        def do_upload(text=text, path=path, name=name):
            pol = signed_url("POST", path, "application/json")
            form = []
            for k, v in pol["fields"].items():
                form += ["-F", f"{k}={v}"]
            local = os.path.join(OUT, name)
            cp = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}"] + form + ["-F", f"file=@{local}", pol["url"]], capture_output=True, text=True)
            return cp.stdout.strip()
        code = timed(f"storage_upload_{name}", do_upload)
        uploads[name] = {"path": path, "http": code, "sha256": hashlib.sha256(text.encode()).hexdigest(), "bytes": len(text.encode())}
        ev("storage_uploaded", file=name, http=code)
    # Verify: signed GET round trip for the dataset.
    def do_get():
        got = signed_url("GET", "uploads/rl-loop/2026-12-07/dataset.jsonl")
        with urllib.request.urlopen(got["url"], timeout=60) as r:
            return r.read().decode()
    back = timed("storage_get_dataset", do_get)
    ev("storage_roundtrip", dataset_sha256_match=hashlib.sha256(back.encode()).hexdigest() == uploads["dataset.jsonl"]["sha256"])
    LOG["uploads"] = uploads
    json.dump(LOG, open(os.path.join(OUT, "driver_log.json"), "w"), indent=1)
    print("LOOP DONE")

if __name__ == "__main__":
    main()
