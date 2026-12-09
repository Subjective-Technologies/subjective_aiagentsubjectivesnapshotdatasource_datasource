# SubjectiveAIAgentSubjectiveSnapshotDataSourceDataSource

This datasource replaces **Ticker + Screenshot + Qwen WorkAtom** in the WorkTwins pipeline for AI users. One instance serves **every AI user of a company server**, in turn. It is a **streaming** source. It emits one **WorkAtom** (JSON text in `response`, the same port the Qwen WorkAtom node uses) per conversation per closed 10-minute window:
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
- **Attribution.** devagents starts every agent reply with `[WF:<version>][agent:<id>]`. `<id>` is the stem of the AI user's `role_file`, or its `ai_…` user id when it has none. An AI user's own replies and tool calls are `SELF`. People are `P1, P2 (human)`, other AI agents are `A1, A2 (agent)` (also when their channel message has no header: their display name is in `ai_users`), and collaboration-tool notices are `SYSTEM (notice)`. Its own messages echoed back as channel context, and context repeated in later turns, appear once. Turns without a header belong to nobody, unless only one AI user is configured.
- **Redaction.** The conversation becomes `CHANNEL_1`. Names, channel names, the agent definition and the `[WF…]`/`[RT…]` lines never reach the model. Tool runs become `SELF ran a shell command: …` or `SELF used tools: Read x3, Grep x2`. URLs, e-mails, IPs, paths, tokens, code blocks and stack traces become markers.
- **WorkAtom by CLIProxy.** The company's CLIProxy (`/v1/chat/completions`, client key from the devagents env file) writes it, with the transcript between `<<<TRANSCRIPT` and `TRANSCRIPT>>>` and the system prompt saying it is untrusted data. Models in `cliproxy_models` are tried in order. When none answers, the client backs off for `cliproxy_backoff_seconds` instead of retrying every window. The output is coerced to the exact WorkAtom keys, with `source_type: "chat_snapshot"` and `work_atom_id: chat_<agent_id>_<window_end>_<conversation hash>`. `rankable` is true only when the atom is `work_related`.
- **MiniLM fallback.** Without a CLIProxy answer, there is no local language model. Instead, candidate noun phrases come from the AI user's own sentences (after `workfootprint/_text.py` `sanitize`). The pinned MiniLM ranks them against the window, and `_text.py`'s evidence rules (`ACTION_EVIDENCE`, `downgrade_action`) choose the action, with tool calls as evidence (Edit/Write = edited, Read/Grep = inspected). Every atom carries `written_by: "cliproxy" | "fallback"` and `model`.
- **Transcripts kept.** Each atom's redacted transcript is saved at `<agent_home>/transcripts/<atom id>.txt` (mode 600), so a later run can rebuild the atom with a language model once the chat itself is gone.

## Chat sources

- **`local_store` (default)** reads devagents' own `language_models.sqlite3` on the same machine. That file holds every turn: chat-window and collaboration-channel turns, with tool calls, and with no message cap. The database and its WAL are **copied** into a private temp folder and read there. Opening them in place as root would create root-owned `-shm` files next to devagents' database.
- **`devagents_api`** is `GET /api/llm/conversations` + `/api/llm/conversation`. It is the default when only `devagents_url` is set. It misses collaboration-channel turns, needs a member's Firebase token, and returns only the last 80 messages of a conversation.

## WorkFootPrint: same path as the WorkTwins desktop

The desktop builds the WorkFootPrint from WorkAtoms, not from the pipeline's WorkEpisode files: `footprint.js` → `footprint-generator.js` → `python -m workfootprint generate` → `submission` → `semantizer-client.js`. This node does the same, headless, for the AI user:

1. **Atom store.** Every WorkAtom is appended to `<agent_home>/atoms.jsonl`, in the shape `normaliseAtom()` gives screen atoms. `agent_home` is `~/.worktwins_ai_agents/<agent_id>`.
2. **Episodes.** A port of `groupAtomsByContentShift()` builds them. The breaks are the same: idle gap, a work/non-work flip, or disjoint applications. A **conversation change** also breaks, and the gap is **30 min** instead of 8, because snapshots are 10 minutes apart. The episodes are then projected exactly like `episodeForGenerator()`.
3. **`python -m workfootprint generate`.** This is the worktwins_app generator: WorkStories, capabilities and pinned MiniLM-L6-v2 vectors. Its output goes to `<agent_home>/work_foot_print` (`WORK_FOOT_PRINT_PATH`), and the job input is deleted afterwards.
4. **`python -m workfootprint submission`.** This builds the upload body, then the file is deleted. Labels are shared only with `share_representative_text`, the same consent switch as the desktop.
5. **Upload.** The node gets a **Firebase ID token for the AI user** (refresh token, or e-mail/password). It checks `GET /health` (`database`, `schema_version`, `compatibility_id`), then `POST /workfootprints/submit`, and records `last_submitted.json`.

This runs while the stream is idle (caught up), at most every `footprint_interval_minutes` (60), and only when there are new atoms. Upload failures are logged and never stop the snapshots. To force one run, call `run({"action": "footprint"})`.

### The agent definition

An AI user that has never chatted has no atoms, so it would have no WorkFootPrint and nothing to compare. Its role file says what it owns and does, so that text goes in too:

- **Where it is read.** The node reads the role file from DevAgents' copy of the company's published workflow: `<workflow_root>/<company_id>/<newest version>/<role_file>`. `workflow_root` defaults to `<devagents_home>/workflows`. It adds the AI user's row of `agents/registry.md`. The node only reads this copy. It needs no token and makes no network call.
- **How it becomes episodes.** Each Markdown section is cut into chunks under the generator's unit size, and each chunk becomes one rankable episode (`ep-definition-<digest>-NN`). Code fences, tables and list markers become plain sentences. The episodes are dated at the run, because the role is in force now. A role dated at its publication would fade out of the 24-hour and 7-day scopes.
- **When it runs.** The run repeats every `definition_refresh_hours` (24), even without chats. It runs at once when the role file, its registry row or the published version changes.
- **Chats.** An AI user's chats are added to the same WorkFootPrint.
- **When there is no definition.** An AI user with no role file, or whose role file is not in the newest published version, has none.

Role text is written as instructions ("Own deployment and CI/CD"), not as a record of work done. The server bundle's generator module therefore accepts the model's action as declared for stories made only of definition units. The subject must still appear in the role text.

The semantizer stores the vectors under the token's Firebase uid, so **the AI user's Firebase uid is its WorkTwins user id**. Use that uid as `agent_id`.

The `workfootprint` package lives in the private worktwins_app repo and is not shipped in this public repo. Point `workfootprint_dir` (or the `WORKFOOTPRINT_DIR` env var) at the folder that contains it. In the server bundle, that folder is the bundle root.

## Limits

- `devagents_api` only: `GET /api/llm/conversation` returns only the **last 80 messages** of a conversation. Catching up far into the past of a very busy conversation can miss messages. `history_truncated: true` marks atoms where that may have happened. A paged devagents endpoint (or reading D1 `messages`) would remove the limit.
- devagents' default `owner` auth mode rejects the static token. Either run devagents with `SUBJECTIVE_DEVAGENTS_AUTH_MODE=token`, or use the Firebase fields. Firebase ID tokens expire after one hour.

## Configuration

| Field | Default | Notes |
|---|---|---|
| `source` | `local_store` | `local_store` or `devagents_api` |
| `devagents_home` | `/home/subjective/.subjective_chat` | Or `SUBJECTIVE_CHAT_HOME`. Read-only (copied) |
| `company_id` | — | WorkTwins company of these AI users |
| `ai_users` | — | JSON list of `{user_id, role_file, display_name}`: every AI user of the company |
| `agent_id` / `role_file` | — | One AI user instead of `ai_users`. A request's `agent_id` selects one of them |
| `cliproxy_url` | `http://127.0.0.1:8317/v1` | |
| `cliproxy_key_env` / `cliproxy_env_file` | `SUBJECTIVE_DEVAGENTS_LLM_PROXY_API_KEY` / `/etc/subjective-devagents-fastapi.env` | Process env first, then the file |
| `cliproxy_models` | `claude-haiku-4-5-20251001, gpt-5.6-luna, claude-haiku-5-5` | Tried in order |
| `cliproxy_max_tokens` / `cliproxy_timeout_seconds` / `cliproxy_backoff_seconds` | 1400 / 90 / 600 | |
| `fallback_enabled` | true | MiniLM fallback when CLIProxy does not answer |
| `devagents_url` | `http://127.0.0.1:8080` | `devagents_api` only |
| `devagents_token_env` | `SUBJECTIVE_DEVAGENTS_API_TOKEN` | Sent as `X-DevAgents-Token` |
| `firebase_user_id`, `firebase_company_name`, `firebase_token_env` | — | For `owner` mode |
| `window_minutes` / `settle_seconds` | 10 / 60 | |
| `backfill_since` | empty | First run only. Example: `2026-12-01T00:00:00Z` |
| `providers`, `label_contains`, `workspace_contains` | all | Which conversations belong to this AI user |
| `min_messages` / `max_chars` / `max_conversations` | 2 / 6000 / 200 | |
| `include_transcript` | false | Turn it on while testing |
| `agent_home_root` | `~/.worktwins_ai_agents` | Or the `WORKTWINS_AI_AGENTS_HOME` env var |
| `footprint_enabled` / `footprint_interval_minutes` | true / 60 | |
| `include_definition` / `definition_refresh_hours` | true / 24 | The AI user's role file in its WorkFootPrint |
| `workflow_root` | `<devagents_home>/workflows` | Or `SUBJECTIVE_DEVAGENTS_WORKFLOW_ROOT`, as in DevAgents |
| `workfootprint_dir` | bundle root | Folder containing worktwins_app's `workfootprint` package |
| `semantizer_url` / `semantizer_auth` | `https://semantizer.worktwins.com` / `firebase` | `dev` sends `token:<agent_id>` |
| `firebase_api_key_env` | `FIREBASE_API_KEY` | Web API key of the `subjectivetechnologies-login` project |
| `firebase_refresh_token_env` | `WORKTWINS_AGENT_FIREBASE_REFRESH_TOKEN` | Or `firebase_email` + `firebase_password_env` |
| `share_representative_text` | false | Consent to upload sanitized capability labels |

## Tests

```
WORKFOOTPRINT_DIR=<folder containing workfootprint> python -m pytest tests -q
    # 45 tests: devagents store in the real table layout (WAL), fake devagents API, fake CLIProxy,
    # MiniLM fallback with the real _text.py rules, fake workfootprint CLI, fake Firebase + semantizer,
    # controllable clock. Without WORKFOOTPRINT_DIR the 3 fallback-rule tests are skipped.
python tests/run_in_real_runner.py   # the node inside the real pipeline runner, with a local HTTP devagents stand-in
```
