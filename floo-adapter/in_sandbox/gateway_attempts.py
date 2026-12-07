"""Records the gateway attempts for this run into artifacts."""
import json, os, time, urllib.request, urllib.error
BASE = os.environ["FLOO_AI_BASE_URL"].rstrip("/")
KEY = os.environ["FLOO_AI_API_KEY"]
def req(path, payload=None):
    r = urllib.request.Request(BASE + path, data=json.dumps(payload).encode() if payload else None, method="POST" if payload else "GET")
    r.add_header("Authorization", "Bearer " + KEY)
    if payload: r.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(r, timeout=60) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
st, body = req("/models")
ids = [m["id"] for m in json.loads(body).get("data", [])]
attempts = [{"kind": "list_models", "status": st, "models": ids}]
for mid in ids:
    st, body = req("/chat/completions", {"model": mid, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 10})
    attempts.append({"kind": "chat", "model": mid, "status": st, "body": body[:300]})
    print(mid, st, flush=True)
ok = [a for a in attempts if a.get("status") == 200 and a["kind"] == "chat"]
out = {"gateway_base": "api.getfloo.com/v1 (from FLOO_AI_BASE_URL)", "attempts": attempts, "successful_chat_calls": len(ok)}
os.makedirs("/rl/artifacts", exist_ok=True)
json.dump(out, open("/rl/artifacts/gateway_attempts.json", "w"), indent=1)
print("GW ATTEMPTS DONE ok=", len(ok), flush=True)
