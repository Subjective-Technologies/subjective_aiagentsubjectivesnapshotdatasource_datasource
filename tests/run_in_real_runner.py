"""Usage: python tests/run_in_real_runner.py  (needs subjective-abstract-data-source-package installed)
   Run start -> AI snapshot (streaming) -> accumulator(2) -> end in the REAL Subjective pipeline runner,
against a REAL local HTTP server that mimics the two devagents endpoints. Qwen is faked."""
import json, os, sys, threading, time, http.server, urllib.parse, tempfile

MIN = 60_000
now = time.time() * 1000
W = 10 * MIN
base = now - (now % W)
convos = {}
def add(t, role, text, at):
    c = convos.setdefault(t, {"target": t, "label": "x", "provider": "claude", "workspace": "/w", "messages": []})
    c["messages"].append({"role": role, "text": text, "time": at}); c["updatedAt"] = max(m["time"] for m in c["messages"])
add("llm:a", "user", "design the schema", base - 60*MIN + MIN); add("llm:a", "assistant", "proposing a pgvector table", base - 60*MIN + 2*MIN)
add("llm:b", "assistant", "running the migration", base - 30*MIN + MIN); add("llm:b", "assistant", "migration done", base - 30*MIN + 2*MIN)
add("llm:c", "user", "review my PR", base - 30*MIN + 4*MIN); add("llm:c", "assistant", "reviewing the diff", base - 30*MIN + 5*MIN)
add("llm:a", "user", "benchmark it", base - 20*MIN + MIN); add("llm:a", "assistant", "running EXPLAIN ANALYZE", base - 20*MIN + 2*MIN)
seen_tokens = []
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = dict(urllib.parse.parse_qsl(u.query))
        seen_tokens.append(self.headers.get("X-DevAgents-Token"))
        if u.path == "/api/llm/conversations":
            body = {"ok": True, "conversations": [{k: v for k, v in c.items() if k != "messages"} for c in convos.values()]}
        else:
            body = {"ok": True, "conversation": convos[q["target"]]}
        data = json.dumps(body).encode(); self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data)
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]

os.environ["DATASOURCES_PLUGIN_PATH"] = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["SUBJECTIVE_DEVAGENTS_API_TOKEN"] = "itest-token"
tmp = tempfile.mkdtemp()
os.environ["DS_CONNECTION_TMP_SPACE"] = os.path.join(tmp, "tmp")
from subjective_abstract_data_source_package.SubjectivePipelineDataSource import _SubjectiveDataSourcePipelineRunner
pipe = {"name": "itest", "version": "2", "nodes": [
  {"node_id": "start", "class": "__start__", "connection_name": "start", "inputs": {}, "type": "start"},
  {"node_id": "snap", "class": "SubjectiveAIAgentSubjectiveSnapshotDataSourceDataSource", "connection_name": "subjective_ai_agent_snapshots",
   "inputs": {"*": "start.out", "devagents_url": f"http://127.0.0.1:{port}", "agent_id": "ai_itest",
              "backfill_since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime((base - 70*MIN)/1000)), "settle_seconds": 0}},
  {"node_id": "acc", "class": "__accumulator_stack__", "connection_name": "acc", "inputs": {"input": "snap.response"},
   "type": "accumulator_stack", "internal_data": {"threshold": 2, "release_mode": "array"}},
  {"node_id": "end", "class": "__end__", "connection_name": "end", "inputs": {"in": "acc.output"}, "type": "end"}]}
runner = _SubjectiveDataSourcePipelineRunner("itest", pipe, context_dir=os.path.join(tmp, "ctx"), tmp_root=tmp)
runner.build()
cls = runner.nodes["snap"].data_source_class
calls = []
def fake_generate(self, prompt, config):
    calls.append(prompt)
    return json.dumps({"work_relevance": "work_related", "rankable": True, "primary_task": f"task {len(calls)}",
                       "domain_knowledge": ["databases"], "dense_summary": "x"})
cls._generate = fake_generate
releases = []
orig = runner._maybe_release_accumulator
def spy(node_id):
    value = orig(node_id)
    if value is not None: releases.append(value)
    return value
runner._maybe_release_accumulator = spy
t = threading.Thread(target=runner.run, daemon=True); t.start()
time.sleep(4)
print("streaming node detected:", runner._is_streaming_node(runner.nodes["snap"]))
print("model calls (atoms):", len(calls))
print("accumulator releases:", len(releases), "->", [[json.loads(a)["primary_task"] for a in r] for r in releases])
print("token header sent:", set(seen_tokens))
state = [os.path.join(d, f) for d, _, fs in os.walk(tmp) for f in fs if f.startswith(".ai_agent_snapshot_state")]
print("state:", json.load(open(state[0])) if state else None, "| open window start == current window:",
      bool(state) and json.load(open(state[0]))["window_start_ms"] == base)
print("stream thread still alive (waiting for next window):", any(th.name.startswith("Pipeline-itest-snap") and th.is_alive() for th in threading.enumerate()))
runner._stop_event.set()
