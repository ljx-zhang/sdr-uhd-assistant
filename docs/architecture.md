# Architecture and evidence contract

## Pipeline

```text
pinned Doxygen source
        |
hash verification -> hierarchy parser -> provenance-preserving chunks
                                             |
                         BM25 / term BM25 / dense / RRF
                                             |
                               relation + conflict supplement
                                             |
                          diverse primary sections (up to 5)
                                             |
                           adjacent-chunk completion (up to 7)
                                             |
                live-state policy gate -> local generator -> citation validator
                                             |
                           answer + evidence + evaluation record
```

## Chunk contract

Every generated chunk stores a deterministic ID, pinned source and commit, SHA256, Doxygen section and heading path, original line span, device tags, registered conflicts, inherited parent conditions, cleaned text and retrieval text. The original source stays in the repository, so a claim never depends solely on transformed text.

## Retrieval and context contract

BM25 is implemented locally. Chinese terminology expansion is deterministic and versioned. Dense retrieval is optional, uses a pinned ONNX E5 export, applies attention-mask mean pooling and normalized exact similarity, and rejects silent truncation. Hybrid mode uses RRF because lexical and vector scores are not directly comparable.

Answer context uses two budgets. It first reserves slots for different primary sections, then fills remaining slots with following chunks from those sections. This fixes procedures split across chunk boundaries without allowing one long section to displace all other evidence. Registered device/conflict supplements retain a separate retriever label.

## Answer contract

Before generation, ordered policy rules identify questions whose answer depends on missing live state. These return a bounded clarification plus optional documentation background and bypass the LLM.

For answerable questions, evidence is rendered with local IDs (`E1`, `E2`, ...), source path, line span, inherited conditions and conflict labels. The system prompt treats document text as untrusted data, forbids external-memory claims and requires inline evidence IDs. The local generator is accessed through a small OpenAI-compatible HTTP adapter. Empty evidence bypasses generation, and known conflict peers switch the recorded behavior to `report_conflict`.

The citation validator rejects unknown evidence IDs and cited answers with no citations. It deliberately does not claim textual entailment: a syntactically valid citation can still be attached to an unsupported sentence.

## Evaluation contract

Retrieval metrics use only the 25 questions marked `retrieval_scored`. Five missing-context questions evaluate behavior separately. `evaluate-answers` records expected behavior match, expected-section coverage, citation integrity, answer text, selected evidence and latency.

The result always contains `semantic_correctness_reviewed: false`. The current dataset is visible during development, so both perfect evidence coverage and policy behavior are diagnostic rather than held-out performance. Manual answer audits are reported separately and include failures.

## Runtime and trust boundary

The recommended server binds only to `127.0.0.1`, disables its Web UI and tool use, and runs offline after the pinned artifacts are downloaded. Model and runtime binaries live under ignored `artifacts/`. The runtime archive is hash-verified and checked for path traversal before extraction.

## HTTP/SSE serving and degradation contract

`sdr-assistant serve` wraps the same `AnswerPipeline` in a FastAPI gateway (`src/sdr_assistant/api.py`) without altering retrieval or citation contracts:

- `GET /health` reports snapshot integrity (`verify_snapshot`), loaded chunk count, available retrieval modes, and upstream `/v1/models` reachability. Snapshot drift or an empty index returns HTTP `503`; an unreachable LLM upstream with fallback enabled returns HTTP `200` with `status: "degraded"`.
- `POST /v1/ask` returns `request_id`, `behavior`, `evidence`, `citation_errors`, `degraded`, and per-stage `timings_ms` (`retrieval_ms`, `generation_ms`, `total_ms`).
- `POST /v1/ask/stream` streams Server-Sent Events (`meta` -> `delta` -> `done`) and records `ttft_ms` in the terminal `done` event.
- When `enable_fallback` is active (default), upstream connection errors, timeouts, or malformed OpenAI payloads degrade deterministically to `EvidencePreviewGenerator` with `degraded: true` and `degradation_reason` preserved.
- Switching between local `llama-server` (RTX 5060) and remote `vLLM` (A100) only changes `LLM_BASE_URL` / `LLM_MODEL` environment variables.

## MCP Server and Controlled Tool-Use Agent contract (`v0.4.0`)

`src/sdr_assistant/mcp_server.py` and `src/sdr_assistant/agent.py` share a single read-only `SDRToolRuntime`:

- **MCP JSON-RPC 2.0 stdio server (`sdr-assistant mcp`)**: Implements `initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, and `resources/read` (`uhd://manifest`, `uhd://conflicts`, `uhd://chunk/{chunk_id}`) with zero external SDK dependency. All 5 domain tools (`check_policy_gate`, `search_uhd_docs`, `inspect_device_conflicts`, `verify_answer_citations`, `ask_uhd_assistant`) enforce strict JSON Schema validation (`additionalProperties: false`, explicit bool-vs-int checks, range limits) and declare `readOnlyHint: true` / `destructiveHint: false`.
- **Controlled Tool-Use Agent (`ToolUseAgent`, `POST /v1/agent/ask`, `sdr-assistant agent-ask`)**: Executes a bounded OpenAI function-calling loop (with inline `<tool_call>` fallback parsing) guarded by five deterministic controls:
  1. Pre-loop `security_gate` and `policy_gate` short-circuiting (`0` LLM/tool calls for direct injections and live-state questions).
  2. Read-only tool whitelist + strict argument JSON Schema enforcement (rejects unknown/write tools and out-of-range arguments cleanly).
  3. Step budget (`max_steps`) + canonical duplicate-call cycle breaker + final tool-free synthesis fallback.
  4. Tool-observation prompt-injection quarantine (`quarantined_chunks` stripped before returning observations to the LLM) and session-wide deduplicated evidence IDs (`E1..Ek`).
  5. Post-answer 1-shot monotonic citation/entailment repair (`max_repair_attempts`), abstention on unrecoverable unsupported claims, and deterministic `EvidencePreviewGenerator` fallback on upstream `GenerationError`.
