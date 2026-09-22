# Development answer evaluation — 2026-09-22

## Scope

This report evaluates the `v0.2.0` local answer pipeline on the visible 30-question development set. It is not a held-out benchmark and must not be presented as answer accuracy.

Configuration:

- corpus: UHD `4.5.0.0-2-gaaa92a167`, commit `aaa92a16738a6bc2a7c76a4aadb2f0af573d4a38`;
- retrieval: deterministic terminology-expanded BM25, 20 candidates, relation/conflict supplementation;
- context: five diverse primary sections, up to seven chunks after adjacent completion, 9,000 characters;
- generator: `Qwen3-4B-Q4_K_M.gguf`, repository revision `bc640142c66e1fdd12af0bd68f40445458f3869b`;
- runtime: llama.cpp `b11095`, Windows Vulkan, 4,096-token context, reasoning disabled, temperature 0;
- host: Windows 11, Intel Core Ultra 9 275HX, 32 GB RAM, RTX 5060 Laptop GPU 8 GB;
- latency: warm local server; model download and server startup are excluded.

## Automated checks

Command:

```powershell
sdr-assistant evaluate-answers `
  --generator openai-compatible `
  --output artifacts/evaluation-answers-qwen3-4b-v0.2.json
```

| Metric | Result |
|---|---:|
| Behavior match | 1.00 |
| Answerable expected-section coverage | 1.00 |
| Clarification background coverage | 1.00 |
| Citation-format validity | 1.00 |
| Mean latency | 962.49 ms |
| Median latency | 1,107.15 ms |

These checks establish routing, evidence availability and citation syntax. They do not establish that every sentence is entailed by its cited chunk.

## Targeted manual audit

Six questions were selected because they exercise device scope, multi-step instructions, ambiguity or citation-to-claim alignment.

| ID | Result | Review |
|---|---|---|
| Q03 | Needs revision | Core overflow/underflow direction is recognizable, but the answer over-generalizes one device/transport behavior and stdout marker. |
| Q08 | Acceptable | Gives external clock/time-source selection; the final PPS-delay sentence is unnecessary. |
| Q09 | Acceptable | Correctly states that UTC is not mandatory, although the answer could be more direct. |
| Q12 | Needs revision | Correctly rejects automatic delivery and mentions repeated `recv()`, but omits the usual stream command and attaches `recv()` to the wrong evidence ID. |
| Q18 | Acceptable | Preserves the documented mechanism: UHD blocks for queue space and the timed command can arrive late. |
| Q25 | Acceptable | Correctly maps slot B to logical channel 0 after reordering. |

Targeted core-answer acceptance was 4/6. This is a diagnostic sample, not a statistically meaningful accuracy estimate.

## Engineering finding

The first implementation allowed only one chunk per section. Q12 exposed a section-level metric blind spot: the expected section was retrieved, but the required procedure was split across adjacent chunks. The context selector now reserves diverse primary sections and then adds adjacent chunks. This restored full expected-section coverage without allowing one section to consume the entire context.

The remaining Q12 failure shows a separate generator limitation. Evidence retrieval and citation syntax can both pass while a 4B generator omits or misattributes a step. The next credible experiment is a chunk-level held-out set plus either citation-entailment verification or a stronger local generator—not another rule tuned to this one question.

## Reproduction and limitations

The detailed JSON is generated under ignored `artifacts/` because it contains runtime-specific output. Re-running a quantized model may still vary across llama.cpp builds or hardware despite temperature 0. The development questions and terminology rules are visible to the implementation, and the reference answers remain marked for human review.
