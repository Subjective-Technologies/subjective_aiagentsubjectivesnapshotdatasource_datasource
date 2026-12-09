"""WorkFootPrint stage: atoms -> content-shift episodes -> workfootprint CLI -> semantizer.

A stand-in `workfootprint` package speaks the real CLI protocol (JSON lines on stdout,
input under <WORK_FOOT_PRINT_PATH>/jobs, submission body under exports/), and Firebase
and the semantizer are faked at urlopen. Run: python -m pytest tests -q
"""

import base64
import json
import sys
import textwrap
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ai_agent_snapshot as base  # noqa: E402  (stubs, fakes, clock)

module, DS, MIN, T0 = base.module, base.DS, base.MIN, base.T0
clock, api, prompts = base.clock, base.api, base.prompts  # fixtures

FAKE_CLI = textwrap.dedent('''
    import json, os, sys
    from pathlib import Path
    root = Path(os.environ["WORK_FOOT_PRINT_PATH"])
    cmd = sys.argv[1]
    out = sys.stdout
    if cmd == "generate":
        inp = Path(sys.argv[sys.argv.index("--input") + 1])
        assert root / "jobs" in inp.parents, "input must be under jobs/"
        episodes = json.loads(inp.read_text())["episodes"]
        opts = json.loads(Path(sys.argv[sys.argv.index("--options") + 1]).read_text())
        (root / "received.json").write_text(json.dumps({"episodes": episodes, "options": opts}))
        if os.environ.get("FAKE_GENERATOR_FAIL"):
            print(json.dumps({"event": "error", "code": "llm_error", "message": "boom"})); sys.exit(2)
        print(json.dumps({"event": "start", "phase": "normalize"}))
        print(json.dumps({"event": "result", "snapshot_id": "snap_1", "status": "complete", "warnings": []}))
        (root / "current.json").write_text(json.dumps({"path": "snapshots/snap_1.json"}))
    elif cmd == "submission":
        if os.environ.get("FAKE_NOTHING_INCLUDED"):
            print(json.dumps({"event": "error", "code": "nothing_included"})); sys.exit(2)
        body = {"schema_version": "workfootprint", "snapshot_id": "snap_1", "generated_at": "2026-12-07T12:00:00Z",
                "compatibility_id": "sentence-transformers/all-MiniLM-L6-v2@1110a243/384/mean/l2/canonical-label",
                "consent": {"matchable_upload": True, "share_representative_text": "--share-text" in sys.argv},
                "capability_records": [{"capability_id": "cap_1", "embedding": [0.1] * 384}]}
        path = root / "exports" / "snap_1-submission.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body))
        print(json.dumps({"event": "done", "phase": "submission", "path": str(path), "snapshot_id": "snap_1",
                          "records": 1, "compatibility_id": body["compatibility_id"]}))
''')

COMPAT = "sentence-transformers/all-MiniLM-L6-v2@1110a243/384/mean/l2/canonical-label"


def _id_token(uid):
    payload = base64.urlsafe_b64encode(json.dumps({"sub": uid}).encode()).decode().rstrip("=")
    return f"eyJhbGciOiJSUzI1NiJ9.{payload}.sig"


class FakeServices:
    """devagents (from base.FakeDevagents) + Firebase + semantizer behind one urlopen."""

    def __init__(self, devagents):
        self.devagents = devagents
        self.health = {"status": "ok", "database": True, "schema_version": "workfootprint",
                       "compatibility_ids": [COMPAT]}
        self.submit_status = 200
        self.submissions = []
        self.firebase_calls = []
        self.rotate_to = None

    def urlopen(self, request, timeout):
        parsed = urllib.parse.urlparse(request.full_url)
        if parsed.netloc == "securetoken.googleapis.com":
            form = dict(urllib.parse.parse_qsl(request.data.decode()))
            self.firebase_calls.append(form)
            return base._Response({"id_token": _id_token("firebase-uid-atlas"),
                                   "refresh_token": self.rotate_to or form["refresh_token"], "expires_in": "3600"})
        if parsed.netloc == "semantizer.test":
            if parsed.path == "/health":
                return base._Response(self.health)
            if parsed.path == "/workfootprints/submit" or parsed.path.endswith("/workfootprints"):
                if self.submit_status != 200:
                    raise module.urllib.error.HTTPError(request.full_url, self.submit_status, "x", {}, None)
                self.submissions.append({"auth": request.get_header("Authorization"), "path": parsed.path,
                                         "body": json.loads(request.data)})
                return base._Response({"accepted": True, "snapshot_id": "snap_1", "duplicate": False,
                                       "records_accepted": 1, "affinity_rows_written": 3, "candidate_users": 2,
                                       "humans_compared": 5, "ai_peers_compared": 1})
        return self.devagents.urlopen(request, timeout)


@pytest.fixture
def services(monkeypatch, api):
    fake = FakeServices(api)
    monkeypatch.setattr(module.urllib.request, "urlopen", fake.urlopen)
    monkeypatch.setenv("FIREBASE_API_KEY", "web-api-key")
    monkeypatch.setenv("WORKTWINS_AGENT_FIREBASE_REFRESH_TOKEN", "refresh-123")
    return fake


@pytest.fixture
def cli(tmp_path):
    package_root = tmp_path / "pkg"
    (package_root / "workfootprint").mkdir(parents=True)
    (package_root / "workfootprint" / "__init__.py").write_text("")
    (package_root / "workfootprint" / "__main__.py").write_text(FAKE_CLI)
    return package_root


def make(tmp_path, cli, **kw):
    return base.make(tmp_path, agent_home_root=str(tmp_path / "home"), workfootprint_dir=str(cli),
                     semantizer_url="https://semantizer.test", **kw)


def busy_backlog(api):
    base.backlog(api)


def produce_all(tmp_path, cli, **kw):
    results = []
    for _ in range(10):
        r = make(tmp_path, cli, backfill_since=base.iso(T0 - 70 * MIN), **kw).run({})
        if r["status"] != "completed":
            break
        results.append(r)
    return results


# --------------------------------------------------------------------------- atoms


def test_atoms_are_stored_in_footprint_js_shape(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    produced = produce_all(tmp_path, cli)
    assert len(produced) == 4
    lines = (tmp_path / "home" / "ai_atlas" / "atoms.jsonl").read_text().splitlines()
    atoms = [json.loads(l) for l in lines]
    assert len(atoms) == 4
    first = atoms[0]
    assert set(first) >= {"id", "ts_prefix", "ts_iso", "work_relevance", "rankable", "primary_task",
                          "dense_summary", "applications", "workflow_stage", "user_intent", "screenshot_path",
                          "is_placeholder", "is_low_signal", "conversation"}
    assert first["ts_prefix"] == base.iso(T0 - 50 * MIN)[:19].replace("-", "_").replace("T", "_").replace(":", "_")
    assert first["ts_iso"].endswith("+00:00") and first["screenshot_path"] is None
    assert first["id"] == json.loads(produced[0]["response"])["work_atom_id"]


def test_group_atoms_follows_content_shift_rules():
    def atom(i, minute, conv="c1", rel="work_related", apps=("PostgreSQL",)):
        prefix = f"2026_12_07_10_{minute:02d}_00"
        return {"id": f"a{i}", "ts_prefix": prefix, "ts_iso": prefix, "work_relevance": rel,
                "primary_task": f"task {i}", "dense_summary": f"summary number {i}", "applications": list(apps),
                "conversation": conv, "is_placeholder": False}

    atoms = [atom(1, 0), atom(2, 10), atom(3, 20),          # one conversation, 10 min apart -> one episode
             atom(4, 30, conv="c2"),                          # conversation change -> new episode
             atom(5, 40, conv="c2", rel="non_work"),          # work/non-work flip -> new episode
             atom(6, 50, conv="c2", apps=("Figma",))]          # disjoint applications (and flip back)
    episodes = DS.group_atoms(atoms, gap_minutes=30)
    sizes = sorted((e["ts_prefix"], len(e["atoms"])) for e in episodes)
    assert [s for _, s in sizes] == [3, 1, 1, 1]
    big = next(e for e in episodes if len(e["atoms"]) == 3)
    assert big["status"] == "complete" and big["evidence_quality"]["num_work_atoms"] == 3
    assert big["summary"] and big["atoms"][0]["id"] == "a3"  # atoms newest first, like the desktop
    single = next(e for e in episodes if e["atoms"][0]["id"] == "a4")
    assert single["status"] == "fragmented_activity"
    projected = DS.episode_for_generator(big)
    assert set(projected) == {"id", "ts_prefix", "ts_iso", "status", "rankable", "summary", "primary_workflow",
                              "goal", "work_relevance", "is_placeholder", "evidence_quality", "atoms"}
    assert "conversation" not in projected["atoms"][0] and "applications" not in projected["atoms"][0]


def test_long_gap_splits_episodes():
    def atom(i, hour):
        prefix = f"2026_12_07_{hour:02d}_00_00"
        return {"id": f"a{i}", "ts_prefix": prefix, "work_relevance": "work_related", "primary_task": "x",
                "dense_summary": "y", "applications": [], "conversation": "c1", "is_placeholder": False}
    assert len(DS.group_atoms([atom(1, 10), atom(2, 11)], gap_minutes=30)) == 2


# ----------------------------------------------------------------------- the cycle


def test_footprint_cycle_generates_and_submits_like_the_desktop(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    result = make(tmp_path, cli).run({"action": "footprint"})
    fp = result["footprint"]
    assert result["success"] and result["status"] == "footprint_submitted", fp
    assert result["response"] is None  # never reaches the accumulator
    assert fp["snapshot_id"] == "snap_1" and fp["records"] == 1 and fp["records_accepted"] == 1
    assert fp["principal"] == "firebase-uid-atlas"

    received = json.loads((tmp_path / "home" / "ai_atlas" / "work_foot_print" / "received.json").read_text())
    assert received["options"]["capture_timezone"] == "UTC"
    assert len(received["episodes"]) == fp["episodes"] >= 3
    assert all(set(e) == {"id", "ts_prefix", "ts_iso", "status", "rankable", "summary", "primary_workflow", "goal",
                          "work_relevance", "is_placeholder", "evidence_quality", "atoms"}
               for e in received["episodes"])

    sent = services.submissions[0]
    assert sent["auth"] == "Bearer " + _id_token("firebase-uid-atlas")
    assert sent["body"]["consent"] == {"matchable_upload": True, "share_representative_text": False}
    assert services.firebase_calls == [{"grant_type": "refresh_token", "refresh_token": "refresh-123"}]

    wfp = tmp_path / "home" / "ai_atlas" / "work_foot_print"
    assert json.loads((wfp / "last_submitted.json").read_text())["snapshot_id"] == "snap_1"
    assert not list((wfp / "exports").glob("*.json"))      # body file removed, like the desktop
    assert not list((wfp / "jobs").rglob("input.json"))    # job input removed after the run


def test_incompatible_embedding_space_is_not_submitted(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    services.health["compatibility_ids"] = ["some-other-model"]
    fp = make(tmp_path, cli).run({"action": "footprint"})["footprint"]
    assert fp["status"] == "error" and fp["error"] == "incompatible_embedding_model"
    assert services.submissions == []


def test_stale_snapshot_and_database_down(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    services.submit_status = 409
    assert make(tmp_path, cli).run({"action": "footprint"})["footprint"]["error"] == "stale_snapshot"
    services.health["database"] = False
    assert make(tmp_path, cli).run({"action": "footprint"})["footprint"]["error"] == "database_unavailable"


def test_generator_failure_and_nothing_included(tmp_path, clock, services, prompts, cli, monkeypatch):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    monkeypatch.setenv("FAKE_GENERATOR_FAIL", "1")
    fp = make(tmp_path, cli).run({"action": "footprint"})["footprint"]
    assert fp["status"] == "error" and fp["error"] == "llm_error"
    monkeypatch.delenv("FAKE_GENERATOR_FAIL")
    monkeypatch.setenv("FAKE_NOTHING_INCLUDED", "1")
    fp = make(tmp_path, cli).run({"action": "footprint"})["footprint"]
    assert fp["status"] == "no_capabilities" and services.submissions == []


def test_dev_auth_and_share_text(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    fp = make(tmp_path, cli, semantizer_auth="dev", share_representative_text=True).run({"action": "footprint"})
    assert fp["footprint"]["status"] == "submitted"
    assert services.submissions[0]["auth"] == "Bearer token:ai_atlas"
    assert services.submissions[0]["body"]["consent"]["share_representative_text"] is True
    assert services.firebase_calls == []


def test_company_server_submits_for_the_ai_user_with_a_stored_sign_in(tmp_path, clock, services, prompts, cli,
                                                                    monkeypatch):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    monkeypatch.delenv("WORKTWINS_AGENT_FIREBASE_REFRESH_TOKEN")
    creds = tmp_path / "state" / "credentials.json"
    creds.parent.mkdir()
    creds.write_text(json.dumps({"refresh_token": "refresh-file", "user_id": "uid-1"}))
    creds.chmod(0o600)
    services.rotate_to = "refresh-rotated"
    fp = make(tmp_path, cli, semantizer_target="company_ai_user", company_id="company_acme1",
              firebase_credentials_file=str(creds)).run({"action": "footprint"})["footprint"]
    assert fp["status"] == "submitted", fp
    assert fp["humans_compared"] == 5 and fp["ai_peers_compared"] == 1
    sent = services.submissions[0]
    assert sent["path"] == "/companies/company_acme1/ai-users/ai_atlas/workfootprints"
    assert sent["auth"] == "Bearer " + _id_token("firebase-uid-atlas")
    assert services.firebase_calls == [{"grant_type": "refresh_token", "refresh_token": "refresh-file"}]
    # The rotated token replaces the stored one, private, and other fields are kept.
    assert json.loads(creds.read_text()) == {"refresh_token": "refresh-rotated", "user_id": "uid-1"}
    assert creds.stat().st_mode & 0o777 == 0o600
    assert not [p for p in creds.parent.iterdir() if p.name.endswith(".tmp")]


def test_company_target_needs_a_company_and_a_sign_in(tmp_path, clock, services, prompts, cli, monkeypatch):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    fp = make(tmp_path, cli, semantizer_target="company_ai_user", company_id="").run(
        {"action": "footprint"})["footprint"]
    assert fp["error"] == "company_id_required" and services.submissions == []
    result = make(tmp_path, cli, semantizer_target="company_ai_user", company_id="company_acme1",
                  firebase_credentials_file=str(tmp_path / "missing.json")).run({"action": "footprint"})
    assert "sign in first" in (result["error"] or json.dumps(result["footprint"]))


def test_generator_module_is_configurable(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    (cli / "server_fp").mkdir()
    (cli / "server_fp" / "__init__.py").write_text("")
    (cli / "server_fp" / "__main__.py").write_text(
        "import os, pathlib\n"
        "pathlib.Path(os.environ['WORK_FOOT_PRINT_PATH'], 'used_server_fp').write_text('1')\n"
        + FAKE_CLI)
    fp = make(tmp_path, cli, footprint_generator_module="server_fp").run({"action": "footprint"})["footprint"]
    assert fp["status"] == "submitted", fp
    assert (tmp_path / "home" / "ai_atlas" / "work_foot_print" / "used_server_fp").exists()
    bad = make(tmp_path, cli, footprint_generator_module="x; rm -rf /").run({"action": "footprint"})
    assert "module name" in (bad["error"] or json.dumps(bad["footprint"]))


def test_missing_firebase_credentials_is_a_clear_error(tmp_path, clock, services, prompts, cli, monkeypatch):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    monkeypatch.delenv("WORKTWINS_AGENT_FIREBASE_REFRESH_TOKEN")
    result = make(tmp_path, cli).run({"action": "footprint"})
    assert not result["success"] or result["footprint"].get("status") == "error"
    assert "Firebase credential" in (result["error"] or json.dumps(result["footprint"]))


def test_not_due_until_interval_and_new_atoms(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    ds = make(tmp_path, cli)
    config = ds._resolve_config({})
    assert ds._footprint_cycle(config)["status"] == "submitted"
    assert ds._footprint_cycle(config)["status"] == "not_due"          # nothing new
    clock.ms += 61 * MIN
    assert ds._footprint_cycle(config)["status"] == "not_due"          # due, but still nothing new


def test_stream_submits_while_idle(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    stop = base.StopAfterWait()
    ds = base.make(tmp_path, stop=stop, agent_home_root=str(tmp_path / "home"), workfootprint_dir=str(cli),
                   semantizer_url="https://semantizer.test", backfill_since=base.iso(T0 - 70 * MIN))
    yielded = list(ds.stream({}))
    assert [r["status"] for r in yielded] == ["completed"] * 4   # atoms only; the upload yields nothing
    assert len(services.submissions) == 1                         # submitted once caught up, before sleeping
    assert len(stop.waits) == 1


def test_workfootprint_package_missing(tmp_path, clock, services, prompts):
    busy_backlog(services.devagents)
    r = base.make(tmp_path, agent_home_root=str(tmp_path / "home"), workfootprint_dir=str(tmp_path / "nowhere"),
                  backfill_since=base.iso(T0 - 70 * MIN)).run({})
    assert r["status"] == "completed"
    fp = base.make(tmp_path, agent_home_root=str(tmp_path / "home"),
                   workfootprint_dir=str(tmp_path / "nowhere")).run({"action": "footprint"})
    assert "workfootprint" in fp["error"]


def test_target_none_generates_and_saves_without_submitting(tmp_path, clock, services, prompts, cli, monkeypatch):
    # Company servers: the footprint is built with or without a sign-in; a separate
    # process submits it while a collaborator's session is alive.
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)
    monkeypatch.delenv("WORKTWINS_AGENT_FIREBASE_REFRESH_TOKEN")
    fp = make(tmp_path, cli, semantizer_target="none", company_id="company_acme1").run(
        {"action": "footprint"})["footprint"]
    assert fp["status"] == "generated", fp
    assert fp["snapshot_id"] == "snap_1"
    assert services.submissions == [] and services.firebase_calls == []
    wfp = tmp_path / "home" / "ai_atlas" / "work_foot_print"
    assert not (wfp / "last_submitted.json").exists()


# ------------------------------------------------------------------ agent definition

ROLE = textwrap.dedent('''
    # coder_agent

    ## Mission

    Implement the Manager's assignment efficiently.

    Own:

    ```text
    inspect → implement → local tests/build → repair → evidence
    ```

    ## Completion

    - Never use `TASK COMPLETE`.
    - Successful implementation ends with **IMPLEMENTATION_COMPLETE**.
''')

REGISTRY = textwrap.dedent('''
    # Agent Registry

    | Agent ID | Primary ownership | May implement? |
    |---|---|---:|
    | `manager_agent` | orchestration and closure | no |
    | `coder_agent` | default code/config implementation | **yes** |
''')


def workflow(tmp_path, version="20261119152720", role=ROLE, registry=REGISTRY):
    root = tmp_path / "workflows"
    folder = root / "company_acme1" / version / "agents"
    (folder / "roles").mkdir(parents=True, exist_ok=True)
    (folder / "roles" / "coder_agent.md").write_text(role)
    (folder / "registry.md").write_text(registry)
    return root


def coder(tmp_path, cli, **kw):
    users = [{"user_id": "ai_coder", "role_file": "agents/roles/coder_agent.md", "display_name": "Coder Agent"}]
    kw.setdefault("workflow_root", str(tmp_path / "workflows"))
    return make(tmp_path, cli, ai_users=json.dumps(users), agent_id="", company_id="company_acme1",
                semantizer_target="none", **kw)


def cycle(ds):
    config = ds._resolve_config({})
    return ds._footprint_cycle(ds._user_config(config, config["ai_users"][0]))


def received(tmp_path, user="ai_coder"):
    return json.loads((tmp_path / "home" / user / "work_foot_print" / "received.json").read_text())["episodes"]


def test_an_ai_user_without_chats_gets_a_footprint_from_its_definition(tmp_path, clock, services, cli):
    workflow(tmp_path)
    summary = cycle(coder(tmp_path, cli))
    assert summary["status"] == "generated", summary
    assert summary["atoms"] == 0 and summary["definition_version"] == "20261119152720"
    episodes = received(tmp_path)
    assert len(episodes) == summary["definition_episodes"] == summary["episodes"] == 3
    texts = [e["summary"] for e in episodes]
    assert texts[0] == "Primary ownership: default code/config implementation; May implement?: yes"
    assert texts[1] == ("Implement the Manager's assignment efficiently. Own: "
                        "inspect → implement → local tests/build → repair → evidence.")
    assert texts[2] == "Never use TASK COMPLETE. Successful implementation ends with IMPLEMENTATION_COMPLETE."
    assert [e["primary_workflow"] for e in episodes] == ["", "", "Completion"]
    assert not any("definition" in json.dumps([e["summary"], e["primary_workflow"], e["atoms"][0]["primary_task"],
                                               e["atoms"][0]["dense_summary"]]).lower() for e in episodes)
    now = module._iso(clock.ms)[:19]
    assert all(e["ts_iso"][:19] == now and e["status"] == "complete" and e["rankable"]
               and e["work_relevance"] == "work_related" and len(e["atoms"]) == 1 for e in episodes)
    assert all(len(e["summary"]) + len(e["primary_workflow"]) < 480 for e in episodes)
    assert len({e["id"] for e in episodes}) == 3 and all(len(e["id"]) <= 80 for e in episodes)


def test_definition_is_refreshed_daily_and_when_the_role_changes(tmp_path, clock, services, cli):
    workflow(tmp_path)
    ds = coder(tmp_path, cli)
    assert cycle(ds)["status"] == "generated"
    assert cycle(ds)["status"] == "not_due"
    clock.ms += 2 * 60 * MIN
    assert cycle(ds)["status"] == "not_due"                  # no chat, definition unchanged
    workflow(tmp_path, version="20261201000000", role=ROLE + "\n## Testing\n\nRun vitest before handing over.\n")
    summary = cycle(ds)
    assert summary["status"] == "generated" and summary["definition_version"] == "20261201000000"
    assert any("vitest" in e["summary"] for e in received(tmp_path))
    clock.ms += 23 * 60 * MIN
    assert cycle(ds)["status"] == "not_due"
    clock.ms += 61 * MIN
    assert cycle(ds)["status"] == "generated"                # a day later: dated now again


def test_chats_and_definition_go_into_one_footprint(tmp_path, clock, services, prompts, cli):
    busy_backlog(services.devagents)
    produce_all(tmp_path, cli)                               # atoms for ai_atlas
    root = workflow(tmp_path)
    users = [{"user_id": "ai_atlas", "role_file": "agents/roles/coder_agent.md", "display_name": "Atlas"}]
    ds = make(tmp_path, cli, ai_users=json.dumps(users), company_id="company_acme1", semantizer_target="none",
              workflow_root=str(root))
    summary = cycle(ds)
    assert summary["status"] == "generated" and summary["atoms"] >= 3
    ids = [e["id"] for e in received(tmp_path, "ai_atlas")]
    assert sum(i.startswith("ep-definition-") for i in ids) == summary["definition_episodes"] == 3
    assert len(ids) == summary["episodes"] > 3


def test_no_definition_without_a_role_file_a_workflow_or_the_option(tmp_path, clock, services, cli):
    workflow(tmp_path)
    assert cycle(coder(tmp_path, cli, include_definition=False))["status"] == "not_due"
    users = [{"user_id": "ai_claude", "role_file": "", "display_name": "Claude"}]
    ds = make(tmp_path, cli, ai_users=json.dumps(users), agent_id="", company_id="company_acme1",
              semantizer_target="none", workflow_root=str(tmp_path / "workflows"))
    assert cycle(ds)["status"] == "not_due"
    assert cycle(coder(tmp_path, cli, workflow_root=str(tmp_path / "nowhere")))["status"] == "not_due"


@pytest.mark.parametrize("role_file", ["../../secret.md", "/etc/passwd", "agents/roles/coder_agent.txt",
                                       "agents/roles/missing_agent.md"])
def test_definition_never_leaves_the_version_folder(tmp_path, role_file):
    root = workflow(tmp_path)
    (root / "company_acme1" / "secret.md").write_text("secret")
    ds = DS(connection={"agent_id": "ai_x", "devagents_home": str(tmp_path)}, config={})
    config = {"role_file": role_file, "company_id": "company_acme1", "workflow_root": str(root),
              "devagents_home": str(tmp_path)}
    assert ds._read_definition(config) is None


def test_definition_reads_only_the_newest_version(tmp_path):
    workflow(tmp_path, version="20261119152720")
    root = workflow(tmp_path, version="20261201000000", role="# coder_agent\n\n## Mission\n\nShip it.\n")
    (root / "company_acme1" / ".20261202000000-tmp").mkdir()  # DevAgents' staging folder
    ds = DS(connection={"agent_id": "ai_x"}, config={})
    found = ds._read_definition({"role_file": "agents/roles/coder_agent.md", "company_id": "company_acme1",
                                 "workflow_root": str(root), "devagents_home": str(tmp_path)})
    assert found["version"] == "20261201000000" and "Ship it." in found["text"]
    assert found["registry"].startswith("Primary ownership: default code/config implementation")
