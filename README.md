# SubjectiveAIAgentSubjectiveSnapshotDataSourceDataSource

This datasource replaces **Ticker + Screenshot + Qwen WorkAtom** in the WorkTwins pipeline for AI users. It is a **streaming** source. It emits one **WorkAtom** (JSON text in `response`, the same port the Qwen WorkAtom node uses) per conversation per closed 10-minute window:
- while unprocessed data exists, atoms come back to back with no waiting;
- once everything is processed, it waits until the next window closes.

The accumulator and the WorkEpisode chain work unchanged.

```
start → AI Agent Subjective Snapshot (.response) → Accumulator 5 → Qwen WorkEpisode → ...
```

## Why streaming instead of a ticker or a condition

In the Subjective pipeline runner:
- conditions are edge expressions that can only skip a node;
- `__condition__` nodes are not executed;
- cycles are rejected at build time.

A streaming v2 node (`supports_streaming()` + `stream()`) is what the ticker itself is. The runner runs it in a thread and treats every yielded item as an event. That event adds exactly one item to the accumulator and triggers the downstream nodes. While waiting the node yields nothing. Qwen stays loaded for the life of the pipeline.

## Behaviour

- **Fixed windows** of `window_minutes` (10). A window is processed `settle_seconds` (60) after it closes, which leaves time for late writes.
- **One atom per conversation per window.** The busiest conversation goes first, with the agent's own messages counting double. Nothing in a window is dropped.
- **Catch-up, then live.** Closed, unprocessed windows are processed back to back, and empty windows are skipped. When caught up, the node sleeps until the open window closes.
- **Processed = saved state.** `window_start_ms` plus the conversations already done in that window live in `get_connection_temp_dir()`. A restart resumes where it stopped without repeating anything.
- **Start point.** The first run starts at the current window, or at `backfill_since` when it is set. After that the saved state decides.
- **Thin conversations.** Fewer than `min_messages` (2) messages in a window are marked processed without an atom.
- **Replay for testing.** `replay_since` / `replay_until` in `run()` snapshot any past window without touching the state.
- **Failures.** An API error yields a `success: false` result, which downstream nodes skip. The node retries after `error_backoff_seconds` (60), and the state does not move.
- **Redaction.** The conversation becomes `CHANNEL_1`. `assistant` becomes `SELF`, `user` becomes `P1 (human)`, and tool runs become `SELF ran a shell command: …`. URLs, e-mails, IPs, paths, tokens, code blocks and stack traces become markers.
- **WorkAtom.** Qwen2.5-1.5B-Instruct (local, greedy) writes it. The output is coerced to the exact WorkAtom keys, with `source_type: "chat_snapshot"` and `work_atom_id: chat_<agent_id>_<window_end>_<conversation hash>`. `rankable` is true only when the atom is `work_related`. Invalid output becomes a low-signal atom.

## WorkFootPrint: same path as the WorkTwins desktop

The desktop builds the WorkFootPrint from WorkAtoms, not from the pipeline's WorkEpisode files: `footprint.js` → `footprint-generator.js` → `python -m workfootprint generate` → `submission` → `semantizer-client.js`. This node does the same, headless, for the AI user:

1. **Atom store.** Every WorkAtom is appended to `<agent_home>/atoms.jsonl`, in the shape `normaliseAtom()` gives screen atoms. `agent_home` is `~/.worktwins_ai_agents/<agent_id>`.
2. **Episodes.** A port of `groupAtomsByContentShift()` builds them. The breaks are the same: idle gap, a work/non-work flip, or disjoint applications. A **conversation change** also breaks, and the gap is **30 min** instead of 8, because snapshots are 10 minutes apart. The episodes are then projected exactly like `episodeForGenerator()`.
3. **`python -m workfootprint generate`.** This is the worktwins_app generator: WorkStories, capabilities and pinned MiniLM-L6-v2 vectors. Its output goes to `<agent_home>/work_foot_print` (`WORK_FOOT_PRINT_PATH`), and the job input is deleted afterwards.
4. **`python -m workfootprint submission`.** This builds the upload body, then the file is deleted. Labels are shared only with `share_representative_text`, the same consent switch as the desktop.
5. **Upload.** The node gets a **Firebase ID token for the AI user** (refresh token, or e-mail/password). It checks `GET /health` (`database`, `schema_version`, `compatibility_id`), then `POST /workfootprints/submit`, and records `last_submitted.json`.

This runs while the stream is idle (caught up), at most every `footprint_interval_minutes` (60), and only when there are new atoms. Upload failures are logged and never stop the snapshots. To force one run, call `run({"action": "footprint"})`.

The semantizer stores the vectors under the token's Firebase uid, so **the AI user's Firebase uid is its WorkTwins user id**. Use that uid as `agent_id`.

The `workfootprint` package lives in the private worktwins_app repo and is not shipped in this public repo. Point `workfootprint_dir` (or the `WORKFOOTPRINT_DIR` env var) at the folder that contains it. In the server bundle, that folder is the bundle root.

## Limits

- `GET /api/llm/conversation` returns only the **last 80 messages** of a conversation. Catching up far into the past of a very busy conversation can miss messages. `history_truncated: true` marks atoms where that may have happened. A paged devagents endpoint (or reading D1 `messages`) would remove the limit.
- devagents' default `owner` auth mode rejects the static token. Either run devagents with `SUBJECTIVE_DEVAGENTS_AUTH_MODE=token`, or use the Firebase fields. Firebase ID tokens expire after one hour.

## Configuration

| Field | Default | Notes |
|---|---|---|
| `devagents_url` | `http://127.0.0.1:8080` | |
| `devagents_token_env` | `SUBJECTIVE_DEVAGENTS_API_TOKEN` | Sent as `X-DevAgents-Token` |
| `firebase_user_id`, `firebase_company_name`, `firebase_token_env` | — | For `owner` mode |
| `agent_id` | **required** | WorkTwins user id of the AI user. Never shown to the model |
| `window_minutes` / `settle_seconds` | 10 / 60 | |
| `backfill_since` | empty | First run only. Example: `2026-12-01T00:00:00Z` |
| `providers`, `label_contains`, `workspace_contains` | all | Which conversations belong to this AI user |
| `min_messages` / `max_chars` / `max_conversations` | 2 / 6000 / 200 | |
| `model_id` / `device` / `max_new_tokens` | Qwen/Qwen2.5-1.5B-Instruct / auto / 1400 | |
| `include_transcript` | false | Turn it on while testing |
| `agent_home_root` | `~/.worktwins_ai_agents` | Or the `WORKTWINS_AI_AGENTS_HOME` env var |
| `footprint_enabled` / `footprint_interval_minutes` | true / 60 | |
| `workfootprint_dir` | bundle root | Folder containing worktwins_app's `workfootprint` package |
| `semantizer_url` / `semantizer_auth` | `https://semantizer.worktwins.com` / `firebase` | `dev` sends `token:<agent_id>` |
| `firebase_api_key_env` | `FIREBASE_API_KEY` | Web API key of the `subjectivetechnologies-login` project |
| `firebase_refresh_token_env` | `WORKTWINS_AGENT_FIREBASE_REFRESH_TOKEN` | Or `firebase_email` + `firebase_password_env` |
| `share_representative_text` | false | Consent to upload sanitized capability labels |

## Tests

```
python -m pytest tests -q            # 28 tests: fake devagents API, fake Qwen, fake workfootprint CLI,
                                     # fake Firebase + semantizer, controllable clock
python tests/run_in_real_runner.py   # the node inside the real pipeline runner, with a local HTTP devagents stand-in
```
