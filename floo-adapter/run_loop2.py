"""Host driver, run 2 of the floo post-training loop.

Same loop as run_loop.py, with one stage swapped: candidate
generation and the judge calls go to a free model on OpenRouter
(host-side, through the custom.openrouter connector) instead of the
sampler the first run fell back to. Everything else is identical:
stage A install-once + reset episodes in a fresh floo sandbox
(floo-org, app perceptron-benchmark), stage B candidate episodes in
the same environment, verifier-first selection, stage D gradient
probe, artifacts to floo managed storage (app perceptron-rl-loop)
under uploads/rl-loop/2026-12-07-run2/ with a signed GET round trip.
Run with the benchmark venv python (has floo_sandbox).
"""
import hashlib, json, os, re, subprocess, sys, time, urllib.request
sys.path.insert(0, "/home/hatch/workspace/custom-connectors/custom.openrouter/bin")
import openrouter

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
SB_DIR = os.path.join(HERE, "in_sandbox")
OUT = os.path.join(HERE, "run-output-2")
os.makedirs(OUT, exist_ok=True)
ORG = "7fe2d828-62e7-4211-99e5-b43d46fb7466"
APP_ID = "d7c63f4c-a7fa-4ae5-b753-c587c9ec8b5b"
SVC_ID = "70a3e64b-7c5b-42ae-93aa-f19ff84393e1"
KEY = open(os.path.expanduser("~/.floo-device-api-key")).read().strip()
os.environ.setdefault("FLOO_API_KEY", KEY)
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

def judge_calls(gen, stage_b):
    """The loop's three judge calls, same prompt and settings as
    judge_select_train.py, against the generating model."""
    model = gen["model_requested"]
    rewards = {int(k): v for k, v in stage_b["ledger_rewards"].items()}
    by_task = {}
    for c in gen["candidates"]:
        r = rewards.get(c["candidate_id"])
        if r is not None:
            by_task.setdefault(c["task"], []).append((r, c))
    for t in by_task:
        by_task[t].sort(key=lambda x: -x[0])
    judge_log = []
    for task, ranked in by_task.items():
        top = ranked[:3]
        listing = "\n\n".join(f"Candidate {chr(65+i)}:\n{c['code']}" for i, (r, c) in enumerate(top))
        payload = {"model": model, "temperature": 0, "max_tokens": 500,
                   "usage": {"include": True},
                   "messages": [{"role": "user", "content": "Three Python implementations of the same spec are below. All pass the same tests. Reply with only the letter (A, B, or C) of the implementation with the clearest, most maintainable code.\n\n" + listing}]}
        try:
            t0 = time.time()
            status, body = openrouter.request("POST", "/chat/completions", payload, timeout=240)
            secs = round(time.time() - t0, 3)
            if status != 200:
                raise RuntimeError(f"HTTP {status}: {json.dumps(body)[:300]}")
            msg = body["choices"][0]["message"]
            text = msg.get("content") or msg.get("reasoning") or ""
            letters = re.findall(r"\b([ABC])\b", text)
            pick = letters[-1] if letters else text.strip()[:1].upper()
            idx = {"A": 0, "B": 1, "C": 2}.get(pick, 0)
            judge_pick = top[idx][1]["candidate_id"]
            verifier_pick = top[0][1]["candidate_id"]
            usage = body.get("usage", {})
            judge_log.append({"task": task, "seconds": secs, "model_returned": body.get("model"),
                              "usage": usage, "cost": usage.get("cost"),
                              "judge_pick_candidate": judge_pick, "verifier_pick_candidate": verifier_pick,
                              "agree": judge_pick == verifier_pick})
            ev("judge", task=task, agree=judge_pick == verifier_pick)
        except Exception as e:
            judge_log.append({"task": task, "error": repr(e)[:300], "judge_pick_candidate": None,
                              "verifier_pick_candidate": top[0][1]["candidate_id"], "agree": None})
            ev("judge_failed", task=task, error=repr(e)[:200])
    return judge_log

def main():
    # Stage B generation first (host-side, OpenRouter free model).
    cand_path = os.path.join(OUT, "candidates.json")
    if not os.path.exists(cand_path):
        cp = subprocess.run([sys.executable, os.path.join(HERE, "gen_openrouter.py"), cand_path],
                            capture_output=True, text=True)
        print(cp.stdout[-3000:], flush=True)
        if cp.returncode != 0:
            print(cp.stderr[-3000:], flush=True)
            raise RuntimeError("generation failed")
    gen = json.load(open(cand_path))
    ev("generation_done", model=gen["model_requested"], candidates=len(gen["candidates"]))
    app = timed("app_lookup", lambda: floo.App.lookup("perceptron-benchmark", create_if_missing=True))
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
        files.append((cand_path, "/rl/candidates.json"))
        for d in ("/rl/src", "/rl/seed", "/rl/scripts", "/rl/artifacts"):
            sb.filesystem.make_directory(d)
        def upload_all():
            for src, dst in files:
                sb.filesystem.write_text(open(src).read(), dst)
        timed("upload_project_files", upload_all)
        ev("files_uploaded", count=len(files))
        run(sb, "bash", "-c", "cd /rl && nohup python3 run_stage_a.py > stage_a.log 2>&1 & echo started")
        ev("stage_a_wait", seconds=wait_for_file(sb, "/rl/stage_a.log", "STAGE A DONE"))
        run(sb, "bash", "-c", "cd /rl && nohup python3 eval_candidates.py > eval.log 2>&1 & echo started")
        ev("stage_b_wait", seconds=wait_for_file(sb, "/rl/eval.log", "STAGE B DONE"))
        stage_b = json.loads(timed("download_stage_b", lambda: sb.filesystem.read_text("/rl/artifacts/stage_b.json")))
        judge_log = timed("judge_calls", lambda: judge_calls(gen, stage_b))
        sb.filesystem.write_text(json.dumps({"judge_calls": judge_log}, indent=1), "/rl/judge.json")
        run(sb, "bash", "-c", "cd /rl && pip install -q numpy 2>&1 | tail -1; nohup python3 select_train.py > cd.log 2>&1 & echo started")
        ev("stage_cd_wait", seconds=wait_for_file(sb, "/rl/cd.log", "STAGE CD DONE"))
        arts = {}
        for name in ("stage_a.json", "stage_b.json", "stage_cd.json", "dataset.jsonl"):
            arts[name] = timed(f"download_{name}", lambda n=name: sb.filesystem.read_text(f"/rl/artifacts/{n}"))
        stage_a = json.loads(arts["stage_a.json"]); stage_cd = json.loads(arts["stage_cd.json"])
        traces = stage_a["traces"]
        traces_jsonl = "\n".join(json.dumps(t) for t in traces) + "\n"
        cand_jsonl = "\n".join(json.dumps({"candidate_id": c["candidate_id"], "task": c["task"], "code": c["code"], "model_returned": c.get("model_returned")}) for c in gen["candidates"]) + "\n"
        gen_usage = {"calls": len(gen["calls"]),
                     "prompt_tokens": sum(c["usage"].get("prompt_tokens", 0) for c in gen["calls"]),
                     "completion_tokens": sum(c["usage"].get("completion_tokens", 0) for c in gen["calls"]),
                     "total_tokens": sum(c["usage"].get("total_tokens", 0) for c in gen["calls"]),
                     "cost": sum((c.get("cost") or 0) for c in gen["calls"])}
        judge_usage = {"calls": len(stage_cd["judge_calls"]),
                       "prompt_tokens": sum(j.get("usage", {}).get("prompt_tokens", 0) for j in stage_cd["judge_calls"]),
                       "completion_tokens": sum(j.get("usage", {}).get("completion_tokens", 0) for j in stage_cd["judge_calls"]),
                       "total_tokens": sum(j.get("usage", {}).get("total_tokens", 0) for j in stage_cd["judge_calls"]),
                       "cost": sum((j.get("cost") or 0) for j in stage_cd["judge_calls"])}
        summary = {"run_id": "floo-2026-12-07-02", "date": "2026-12-07", "sandbox_id": sb.object_id,
                   "generator": {"provider": "openrouter", "model": gen["model_requested"],
                                 "usage": gen_usage, "judge_usage": judge_usage,
                                 "model_probes": gen.get("model_probes")},
                   "stage_a": {k: stage_a[k] for k in ("install", "passed", "assertions", "wall_s")},
                   "stage_a_counts": {k: stage_a["main_run"][k] for k in ("attempted", "valid", "interrupted", "failed", "rewards_counted", "duplicate_emissions_suppressed")},
                   "stage_b_counts": {k: stage_b[k] for k in ("attempted", "valid", "interrupted", "failed", "rewards_counted", "duplicate_emissions_suppressed")},
                   "stage_cd": stage_cd}
        payloads = {"traces.jsonl": traces_jsonl, "candidates.jsonl": cand_jsonl,
                    "dataset.jsonl": arts["dataset.jsonl"], "loop_summary.json": json.dumps(summary, indent=1)}
        for name, text in payloads.items():
            open(os.path.join(OUT, name), "w").write(text)
        json.dump(summary, open(os.path.join(OUT, "loop_summary_full.json"), "w"), indent=1)
        ev("artifacts_downloaded", traces=len(traces), candidates=len(gen["candidates"]), dataset_rows=stage_cd["dataset_rows"])
    finally:
        t0 = time.time()
        try: sb.terminate()
        except Exception as e: ev("terminate_error", err=str(e)[:200])
        ev("sandbox_terminate", seconds=round(time.time() - t0, 3))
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
        path = f"uploads/rl-loop/2026-12-07-run2/{name}"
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
    def do_get():
        got = signed_url("GET", "uploads/rl-loop/2026-12-07-run2/dataset.jsonl")
        with urllib.request.urlopen(got["url"], timeout=60) as r:
            return r.read().decode()
    back = timed("storage_get_dataset", do_get)
    ev("storage_roundtrip", dataset_sha256_match=hashlib.sha256(back.encode()).hexdigest() == uploads["dataset.jsonl"]["sha256"])
    LOG["uploads"] = uploads
    json.dump(LOG, open(os.path.join(OUT, "driver_log.json"), "w"), indent=1)
    print("LOOP2 DONE")

if __name__ == "__main__":
    main()
