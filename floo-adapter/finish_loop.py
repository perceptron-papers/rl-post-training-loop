"""Finish the loop in the existing sandbox after the gateway stage
failed: record gateway attempts, generate candidates with the local
sampler, evaluate, select, gradient probe, storage round trip."""
import hashlib, json, os, subprocess, time, urllib.request
import floo_sandbox as floo

HERE = os.path.dirname(os.path.abspath(__file__))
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
    LOG["events"].append(e); print(json.dumps(e), flush=True)

def timed(name, fn):
    t0 = time.time(); r = fn(); ev(name, seconds=round(time.time() - t0, 3)); return r

def run(sb, *args):
    p = sb.exec(*args); p.wait()
    return p.returncode, "".join(p.stdout or ""), "".join(p.stderr or "")

def wait_for_file(sb, path, marker, timeout=1200):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if marker in sb.filesystem.read_text(path):
                return round(time.time() - t0, 1)
        except Exception:
            pass
        time.sleep(8)
    raise TimeoutError(path)

def main():
    sb = floo.Sandbox.from_id("sb-005f1843955b0c61ac3d13")
    ev("sandbox_reused", id=sb.object_id)
    try:
        for name in ("gen_local.py", "gateway_attempts.py", "judge_select_train.py"):
            sb.filesystem.write_text(open(os.path.join(SB_DIR, name)).read(), f"/rl/{name}")
        ev("scripts_uploaded")
        run(sb, "bash", "-c", "cd /rl && nohup python3 gateway_attempts.py > gw.log 2>&1 & echo ok")
        ev("gw_wait", seconds=wait_for_file(sb, "/rl/gw.log", "GW ATTEMPTS DONE"))
        run(sb, "bash", "-c", "cd /rl && python3 gen_local.py > genlocal.log 2>&1; nohup python3 eval_candidates.py > eval.log 2>&1 & echo ok")
        ev("stage_b_wait", seconds=wait_for_file(sb, "/rl/eval.log", "STAGE B DONE"))
        rc, out, err = run(sb, "bash", "-c", "cd /rl && pip install -q numpy 2>&1 | tail -1; nohup python3 judge_select_train.py > cd.log 2>&1 & echo ok")
        ev("stage_cd_launch", rc=rc, out=out.strip()[:100])
        ev("stage_cd_wait", seconds=wait_for_file(sb, "/rl/cd.log", "STAGE CD DONE"))
        arts = {}
        for name in ("stage_a.json", "stage_b.json", "stage_cd.json", "dataset.jsonl", "gateway_attempts.json"):
            arts[name] = timed(f"download_{name}", lambda n=name: sb.filesystem.read_text(f"/rl/artifacts/{n}"))
        cands = timed("download_candidates", lambda: sb.filesystem.read_text("/rl/candidates.json"))
        stage_a = json.loads(arts["stage_a.json"]); stage_b = json.loads(arts["stage_b.json"]); stage_cd = json.loads(arts["stage_cd.json"]); gw = json.loads(arts["gateway_attempts.json"])
        traces_jsonl = "\n".join(json.dumps(t) for t in stage_a["traces"]) + "\n"
        cand_rows = json.loads(cands)["candidates"]
        cand_jsonl = "\n".join(json.dumps({"candidate_id": c["candidate_id"], "task": c["task"], "code": c["code"]}) for c in cand_rows) + "\n"
        summary = {"run_id": "floo-2026-12-07-01", "date": "2026-12-07", "sandbox_id": sb.object_id,
                   "stage_a": {"install": stage_a["install"], "passed": stage_a["passed"], "assertions": stage_a["assertions"], "wall_s": stage_a["wall_s"]},
                   "stage_a_counts": {k: stage_a["main_run"][k] for k in ("attempted", "valid", "interrupted", "failed", "rewards_counted", "duplicate_emissions_suppressed")},
                   "stage_b_counts": {k: stage_b[k] for k in ("attempted", "valid", "interrupted", "failed", "rewards_counted", "duplicate_emissions_suppressed")},
                   "stage_b_leaks": {"at_starts": len(stage_b["leaks_at_episode_starts"]), "final": stage_b["final_leaks"]},
                   "gateway": {"successful_chat_calls": gw["successful_chat_calls"], "attempts": gw["attempts"]},
                   "stage_cd": stage_cd}
        payloads = {"traces.jsonl": traces_jsonl, "candidates.jsonl": cand_jsonl, "dataset.jsonl": arts["dataset.jsonl"], "loop_summary.json": json.dumps(summary, indent=1)}
        for name, text in payloads.items():
            open(os.path.join(OUT, name), "w").write(text)
        json.dump(summary, open(os.path.join(OUT, "loop_summary_full.json"), "w"), indent=1)
        ev("artifacts_downloaded", traces=len(stage_a["traces"]), candidates=len(cand_rows), dataset_rows=stage_cd["dataset_rows"])
    finally:
        try: sb.terminate(); ev("sandbox_terminated")
        except Exception as e: ev("terminate_error", err=str(e)[:200])
    def signed_url(method, path, ctype=None):
        body = {"method": method, "object_path": path}
        if ctype: body["content_type"] = ctype
        req = urllib.request.Request(f"https://api.getfloo.com/v1/apps/{APP_ID}/managed-services/{SVC_ID}/signed-url?env=dev", data=json.dumps(body).encode(), method="POST")
        req.add_header("Authorization", "Bearer " + KEY); req.add_header("X-Floo-Org-Id", ORG); req.add_header("Content-Type", "application/json")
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
            cp = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}"] + form + ["-F", f"file=@{os.path.join(OUT, name)}", pol["url"]], capture_output=True, text=True)
            return cp.stdout.strip()
        code = timed(f"storage_upload_{name}", do_upload)
        uploads[name] = {"path": path, "http": code, "sha256": hashlib.sha256(text.encode()).hexdigest(), "bytes": len(text.encode())}
        ev("storage_uploaded", file=name, http=code)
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
