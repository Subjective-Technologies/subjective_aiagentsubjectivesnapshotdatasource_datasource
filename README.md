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

## Tests

```
python -m pytest tests -q            # 16 tests: fake devagents API, fake Qwen, controllable clock
python tests/run_in_real_runner.py   # the node inside the real pipeline runner, with a local HTTP devagents stand-in
```
