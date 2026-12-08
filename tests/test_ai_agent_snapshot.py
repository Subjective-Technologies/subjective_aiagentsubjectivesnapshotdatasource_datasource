"""Tests with a fake devagents API, a fake CLIProxy model and a controllable clock.

Run: python -m pytest tests -q
"""

import json
import sys
import types
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _install_stubs() -> None:
    try:
        import subjective_abstract_data_source_package  # noqa: F401
        import brainboost_data_source_logger_package.BBLogger  # noqa: F401
        return
    except Exception:
        pass
    base = types.ModuleType("subjective_abstract_data_source_package")

    class SubjectiveDataSource:
        def __init__(self, connection=None, config=None, **kwargs):
            self._connection = dict(connection or {})
            self._config = dict(config or {})
            self.params = {}

        def get_connection_temp_dir(self):
            return self._config.get("ds_connection_tmp_space")

    base.SubjectiveDataSource = SubjectiveDataSource
    sys.modules["subjective_abstract_data_source_package"] = base
    logger_pkg = types.ModuleType("brainboost_data_source_logger_package")
    logger_mod = types.ModuleType("brainboost_data_source_logger_package.BBLogger")
    logger_mod.BBLogger = type("BBLogger", (), {"log": staticmethod(lambda message: None)})
    sys.modules["brainboost_data_source_logger_package"] = logger_pkg
    sys.modules["brainboost_data_source_logger_package.BBLogger"] = logger_mod


_install_stubs()
import SubjectiveAIAgentSubjectiveSnapshotDataSourceDataSource as module  # noqa: E402

DS = module.SubjectiveAIAgentSubjectiveSnapshotDataSourceDataSource
MIN = 60_000
T0 = 1_796_000_000_000.0  # a window boundary-aligned base time (ms)
T0 = T0 - (T0 % (10 * MIN))

GOOD_ATOM = {
    "work_atom_id": "atom_001",
    "timestamp": "",
    "source_type": "screenshot",
    "work_relevance": "work_related",
    "rankable": True,
    "primary_task": "optimizing pgvector affinity stored procedure",
    "subtask": "replacing cross join with HNSW kNN lookup",
    "workflow_stage": "implementation",
    "user_intent": "cut affinity recompute time",
    "applications": ["PostgreSQL", "pgvector", "PostgreSQL"],
    "business_objects": ["stored procedure"],
    "domain_knowledge": ["approximate nearest neighbour search"],
    "procedural_skills": ["query optimization"],
    "dense_summary": "Rewrote an affinity stored procedure to use HNSW kNN lookups.",
    "uncertainty": {"low_signal": False, "mixed_content": False, "non_work_signals": []},
    "extra_key": "dropped",
}


class Clock:
    def __init__(self, ms):
        self.ms = ms

    def time(self):
        return self.ms / 1000


class FakeDevagents:
    def __init__(self):
        self.conversations: dict[str, dict] = {}
        self.calls: list[tuple[str, dict, dict]] = []
        self.hydrate_limit = 80

    def add(self, target, role, text, at_ms, label="Fix affinity", provider="claude", **extra):
        convo = self.conversations.setdefault(
            target, {"target": target, "label": label, "provider": provider, "workspace": "/subjective", "messages": []}
        )
        convo["messages"].append({"role": role, "text": text, "time": at_ms, **extra})
        convo["messages"].sort(key=lambda m: m["time"])
        convo["updatedAt"] = max(m["time"] for m in convo["messages"])
        convo["messageCount"] = len(convo["messages"])

    def urlopen(self, request, timeout):
        parsed = urllib.parse.urlparse(request.full_url)
        query = dict(urllib.parse.parse_qsl(parsed.query))
        self.calls.append((parsed.path, query, dict(request.header_items())))
        if parsed.path == "/api/llm/conversations":
            body = {"ok": True, "conversations": [
                {k: v for k, v in c.items() if k != "messages"} for c in self.conversations.values()
            ]}
        elif parsed.path == "/api/llm/conversation":
            convo = self.conversations[query["target"]]
            tail = convo["messages"][-self.hydrate_limit:]
            body = {"ok": True, "conversation": {**convo, "messages": tail,
                                                 "truncated": len(tail) < len(convo["messages"])}}
        else:
            raise AssertionError(parsed.path)
        return _Response(body)

    def count(self, path):
        return sum(1 for call in self.calls if call[0] == path)


class _Response:
    def __init__(self, body):
        self.body = json.dumps(body).encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class StopAfterWait:
    """Stands in for the runner's stop event: the first wait ends the stream."""

    def __init__(self):
        self.waits = []

    def is_set(self):
        return bool(self.waits)

    def wait(self, timeout):
        self.waits.append(timeout)
        return True


@pytest.fixture
def clock(monkeypatch):
    fake = Clock(T0 + 3 * MIN)
    monkeypatch.setattr(module.time, "time", fake.time)
    return fake


@pytest.fixture
def api(monkeypatch):
    fake = FakeDevagents()
    monkeypatch.setattr(module.urllib.request, "urlopen", fake.urlopen)
    return fake


@pytest.fixture
def prompts(monkeypatch):
    seen = []

    def fake_generate(self, system, user, config):
        seen.append(system + "\n" + user)
        return "```json\n" + json.dumps(GOOD_ATOM) + "\n```", "fake-model"

    monkeypatch.setattr(DS, "_generate", fake_generate)
    return seen


def make(tmp_path, stop=None, **connection):
    conn = {"devagents_url": "http://devagents.local:8080", "devagents_token": "secret", "agent_id": "ai_atlas",
            "include_transcript": True, "settle_seconds": 60, **connection}
    cfg = {"ds_connection_tmp_space": str(tmp_path / "tmp"), "connection_name": "subjective_ai_agent_snapshots"}
    if stop is not None:
        cfg["pipeline_stop_event"] = stop
    return DS(connection=conn, config=cfg)


def iso(ms):
    return module._iso(ms)


# --------------------------------------------------------------------------- live


def test_first_run_starts_at_current_window_and_waits(tmp_path, clock, api, prompts):
    api.add("llm:claude:a", "user", "old question", T0 - 120 * MIN)
    api.add("llm:claude:a", "assistant", "old answer", T0 - 119 * MIN)
    result = make(tmp_path).run({})
    assert result["success"] and result["status"] == "waiting"
    assert result["response"] is None  # the accumulator ignores None
    assert api.calls == [] and prompts == []
    assert iso(T0 + 10 * MIN + 60_000) in result["message"]


def test_closed_window_becomes_one_atom_then_waits(tmp_path, clock, api, prompts):
    make(tmp_path).run({})
    api.add("llm:claude:a", "user", "Atlas, the affinity procedure takes 40s, see https://grafana.internal/d/x", T0 + 4 * MIN)
    api.add("llm:claude:a", "assistant", "Quadratic cross join. ```sql\nSELECT 1;\n``` I'll use HNSW kNN.", T0 + 5 * MIN)
    api.add("llm:claude:a", "assistant", "", T0 + 6 * MIN, command="psql -f /home/pablo/migrations/0002.sql", toolName="shell")

    clock.ms = T0 + 10 * MIN + 30_000  # closed, but inside the settle delay
    assert make(tmp_path).run({})["status"] == "waiting"

    clock.ms = T0 + 11 * MIN + 1
    result = make(tmp_path).run({})
    assert result["status"] == "completed" and not result["skipped"]
    atom = json.loads(result["response"])
    assert list(atom) == ["work_atom_id", "timestamp", "source_type", "work_relevance", "rankable",
                          "primary_task", "subtask", "workflow_stage", "user_intent", "applications",
                          "business_objects", "domain_knowledge", "procedural_skills", "dense_summary",
                          "uncertainty", "written_by", "model"]
    assert atom["written_by"] == "cliproxy" and result["written_by"] == "cliproxy"
    assert atom["source_type"] == "chat_snapshot" and atom["rankable"] is True
    assert atom["applications"] == ["PostgreSQL", "pgvector"]
    assert atom["timestamp"] == iso(T0 + 10 * MIN)
    assert result["window_start"] == iso(T0) and result["window_end"] == iso(T0 + 10 * MIN)

    prompt = prompts[-1]
    assert "P1 (human): Atlas, the affinity procedure takes 40s, see [url]" in prompt
    assert "[code block: sql, 1 lines]" in prompt and "SELECT 1" not in prompt
    assert "SELF: ran a shell command: psql -f [path]" in prompt and "/home/pablo" not in prompt
    assert "Fix affinity" not in prompt and "llm:claude:a" not in prompt
    assert api.calls[0][2].get("X-devagents-token") == "secret"

    after = make(tmp_path).run({})
    assert after["status"] == "waiting" and after["response"] is None


# ----------------------------------------------------------------------- catch-up


def backlog(api):
    """Three active windows with empty windows between them; window 2 has two conversations."""
    api.add("llm:a", "user", "design the schema", T0 - 60 * MIN + 1 * MIN)
    api.add("llm:a", "assistant", "proposing a pgvector table", T0 - 60 * MIN + 2 * MIN)
    # window T0-30: two conversations, b is busier
    api.add("llm:b", "assistant", "running the migration", T0 - 30 * MIN + 1 * MIN)
    api.add("llm:b", "assistant", "migration done", T0 - 30 * MIN + 2 * MIN)
    api.add("llm:b", "user", "great", T0 - 30 * MIN + 3 * MIN)
    api.add("llm:c", "user", "can you review my PR", T0 - 30 * MIN + 4 * MIN, label="Review")
    api.add("llm:c", "assistant", "reviewing the diff now", T0 - 30 * MIN + 5 * MIN, label="Review")
    # window T0-10
    api.add("llm:a", "user", "now benchmark it", T0 - 10 * MIN + 1 * MIN)
    api.add("llm:a", "assistant", "benchmarking with EXPLAIN ANALYZE", T0 - 10 * MIN + 2 * MIN)


def test_backfill_catches_up_in_order_then_waits(tmp_path, clock, api, prompts):
    backlog(api)
    ds_kwargs = {"backfill_since": iso(T0 - 70 * MIN)}
    produced = []
    for _ in range(10):
        result = make(tmp_path, **ds_kwargs).run({})
        if result["status"] != "completed":
            break
        produced.append(result)
    assert [r["window_start"] for r in produced] == [
        iso(T0 - 60 * MIN), iso(T0 - 30 * MIN), iso(T0 - 30 * MIN), iso(T0 - 10 * MIN)
    ]
    assert "migration done" in produced[1]["transcript"]   # busiest conversation first
    assert "reviewing the diff" in produced[2]["transcript"]
    assert produced[1]["pending_count"] == 1 and produced[2]["pending_count"] == 0
    ids = [json.loads(r["response"])["work_atom_id"] for r in produced]
    assert len(set(ids)) == 4
    assert result["status"] == "waiting" and result["response"] is None


def test_stream_emits_backlog_back_to_back_then_waits(tmp_path, clock, api, prompts):
    backlog(api)
    stop = StopAfterWait()
    ds = make(tmp_path, stop=stop, backfill_since=iso(T0 - 70 * MIN))
    yielded = list(ds.stream({}))
    assert [r["status"] for r in yielded] == ["completed"] * 4
    assert all(r["response"] for r in yielded)
    # caught up: it waits until the open window (T0..T0+10) closes plus the settle delay
    assert len(stop.waits) == 1
    expected = ((T0 + 10 * MIN + 60_000) - clock.ms) / 1000
    assert stop.waits[0] == pytest.approx(expected)
    # one fetch per catch-up pass, not one per atom
    assert api.count("/api/llm/conversations") == 1


def test_restart_resumes_without_repeating(tmp_path, clock, api, prompts):
    backlog(api)
    kwargs = {"backfill_since": iso(T0 - 70 * MIN)}
    first = make(tmp_path, **kwargs).run({})
    second = make(tmp_path, **kwargs).run({})  # new instance = restarted process
    assert first["window_start"] == iso(T0 - 60 * MIN)
    assert second["window_start"] == iso(T0 - 30 * MIN)
    # backfill_since only applies to the very first run
    third = make(tmp_path, backfill_since=iso(T0 - 300 * MIN)).run({})
    assert third["window_start"] == iso(T0 - 30 * MIN) and "reviewing the diff" in third["transcript"]


def test_new_messages_arriving_later_are_picked_up(tmp_path, clock, api, prompts):
    make(tmp_path).run({})
    clock.ms = T0 + 25 * MIN  # windows T0 and T0+10 closed, both empty
    assert make(tmp_path).run({})["status"] == "waiting"
    api.add("llm:a", "user", "deploy it", T0 + 21 * MIN)
    api.add("llm:a", "assistant", "deploying the canary", T0 + 22 * MIN)
    clock.ms = T0 + 31 * MIN + 1
    result = make(tmp_path).run({})
    assert result["status"] == "completed" and result["window_start"] == iso(T0 + 20 * MIN)


def test_thin_conversation_is_marked_done_without_atom(tmp_path, clock, api, prompts):
    make(tmp_path).run({})
    api.add("llm:a", "user", "ping", T0 + 4 * MIN)
    clock.ms = T0 + 11 * MIN + 1
    result = make(tmp_path).run({})
    assert result["status"] == "waiting" and prompts == []
    assert make(tmp_path).run({})["status"] == "waiting"


def test_provider_filter(tmp_path, clock, api, prompts):
    make(tmp_path, providers="codex").run({})
    api.add("llm:a", "user", "one", T0 + 4 * MIN)
    api.add("llm:a", "assistant", "two", T0 + 5 * MIN)
    clock.ms = T0 + 11 * MIN + 1
    assert make(tmp_path, providers="codex").run({})["status"] == "waiting"


def test_history_truncated_flag(tmp_path, clock, api, prompts):
    api.hydrate_limit = 3
    for i in range(6):
        api.add("llm:a", "user" if i % 2 else "assistant", f"m{i}", T0 - 30 * MIN + i * MIN)
    result = make(tmp_path, backfill_since=iso(T0 - 30 * MIN)).run({})
    assert result["status"] == "completed" and result["history_truncated"] is True
    assert result["message_count"] == 3


# --------------------------------------------------------------------- replay


def test_replay_reads_old_window_and_keeps_state(tmp_path, clock, api, prompts):
    api.add("llm:a", "user", "historic question", T0 - 120 * MIN + 1 * MIN)
    api.add("llm:a", "assistant", "historic answer", T0 - 120 * MIN + 2 * MIN)
    make(tmp_path).run({})
    replay = make(tmp_path).run({"replay_since": iso(T0 - 120 * MIN)})
    assert replay["status"] == "completed" and "historic answer" in replay["transcript"]
    assert replay["window_start"] == iso(T0 - 120 * MIN)
    assert make(tmp_path).run({})["status"] == "waiting"


# ----------------------------------------------------------------- fail closed


def test_invalid_model_output_fails_closed(tmp_path, clock, api, monkeypatch):
    monkeypatch.setattr(DS, "_generate", lambda self, system, user, config: ("I think the user is coding.", "m"))
    api.add("llm:a", "user", "fix the bug", T0 - 10 * MIN + 1 * MIN)
    api.add("llm:a", "assistant", "fixed", T0 - 10 * MIN + 2 * MIN)
    result = make(tmp_path, backfill_since=iso(T0 - 10 * MIN), fallback_enabled=False).run({})
    atom = json.loads(result["response"])
    assert result["success"] and atom["work_relevance"] == "low_signal" and atom["rankable"] is False
    assert "not valid JSON" in result["message"]


def test_rankable_requires_work_related(tmp_path, clock, api, monkeypatch):
    bad = dict(GOOD_ATOM, work_relevance="possibly_work_related", rankable=True)
    monkeypatch.setattr(DS, "_generate", lambda self, system, user, config: (json.dumps(bad), "m"))
    api.add("llm:a", "user", "a", T0 - 10 * MIN + 1 * MIN)
    api.add("llm:a", "assistant", "b", T0 - 10 * MIN + 2 * MIN)
    atom = json.loads(make(tmp_path, backfill_since=iso(T0 - 10 * MIN)).run({})["response"])
    assert atom["rankable"] is False


def test_api_error_keeps_state_and_stream_backs_off(tmp_path, clock, monkeypatch, prompts):
    def broken(request, timeout):
        raise module.urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(module.urllib.request, "urlopen", broken)
    kwargs = {"backfill_since": iso(T0 - 30 * MIN)}
    result = make(tmp_path, **kwargs).run({})
    assert not result["success"] and "401" in result["error"]
    state_file = next((tmp_path / "tmp").rglob(".ai_agent_snapshot_state-*.json"))
    before = state_file.read_text()

    stop = StopAfterWait()
    yielded = list(make(tmp_path, stop=stop, **kwargs).stream({}))
    assert len(yielded) == 1 and yielded[0]["success"] is False  # downstream skips failures
    assert stop.waits == [60]
    assert state_file.read_text() == before


def test_missing_agent_id(tmp_path, clock, api, prompts):
    result = make(tmp_path, agent_id="").run({})
    assert not result["success"] and "agent_id" in result["error"]


def test_transcript_hidden_by_default(tmp_path, clock, api, prompts):
    api.add("llm:a", "user", "a", T0 - 10 * MIN + 1 * MIN)
    api.add("llm:a", "assistant", "b", T0 - 10 * MIN + 2 * MIN)
    result = make(tmp_path, include_transcript=False, backfill_since=iso(T0 - 10 * MIN)).run({})
    assert result["status"] == "completed" and result["transcript"] == ""


def test_is_a_streaming_v2_node():
    assert DS.api_version() == "v2"
    assert "stream" in DS.__dict__ and "supports_streaming" in DS.__dict__
