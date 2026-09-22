# Development retrieval benchmark — 2026-09-22

## Status

This is a development-set benchmark, not a held-out test result. The terminology dictionary was refined against these questions. The report is intended to make engineering decisions auditable; it must not be presented as a production accuracy claim.

## Frozen inputs

- UHD manual: `4.5.0.0-2-gaaa92a167`
- UHD commit: `aaa92a16738a6bc2a7c76a4aadb2f0af573d4a38`
- Corpus: 10 Doxygen source files, SHA256-verified before build
- Chunking: `doxygen-v1`, maximum 180 words and 1000 text characters
- Built corpus: 250 chunks from 165 Doxygen page/section nodes
- Questions: 25 evidence-scored development questions
- Dense model: `intfloat/multilingual-e5-small`
- Model revision: `614241f622f53c4eeff9890bdc4f31cfecc418b3`
- Model file: upstream `onnx/model.onnx`
- Runtime: ONNX Runtime 1.19.2, NumPy 1.26.4, CPU execution
- Fusion: RRF with constant 60, top 20 candidates per route

The model tokenizer checked every final embedding input. The maximum is 512 tokens; silent truncation is disabled. An earlier 1500-character rule produced a 551-token RFNoC code/diagram chunk, so the shared chunk rule was reduced before the reported runs.

## Results

| Retrieval condition | Hit@5 | Evidence group coverage@5 | MRR@10 | Median query latency |
|---|---:|---:|---:|---:|
| Raw Chinese BM25 | 0.56 | 0.56 | 0.4022 | 0.308 ms |
| Terminology-expanded BM25 | 1.00 | 1.00 | 0.8113 | 0.400 ms |
| multilingual-e5-small ONNX | 0.76 | 0.72 | 0.5888 | 8.579 ms |
| Expanded BM25 + E5 RRF | 0.96 | 0.94 | 0.8600 | 6.168 ms |

Latency excludes model download, ONNX session initialization and document embedding. It was measured sequentially on one warmed local run and is suitable only for development comparison. The hybrid median being below the dense median is run-to-run noise, not evidence that extra fusion work makes the system faster.

## Interpretation

The dense model improves cross-language matching without a hand-written term hit, but the domain-specific development dictionary remains stronger on this small visible set. Hybrid retrieval moves a correct section earlier on average (best MRR), while two section-level coverage cases remain:

- Q11: two chunks from `sync_phase_lo` and other high-ranked conditions push `sync_phase_lootherfe` to rank 8.
- Q19: duplicate chunks from parent/queue sections push `timedcmds_gen_cmds_what` to rank 6.

These are candidate-diversity and chunk-level-labeling issues. No section deduplication was added solely to turn the development score into 1.00. The next evaluation revision should label supporting chunk spans, then compare section diversity or a reranker on an independently reviewed test set.

## Reproduction

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[vector,dev]"
sdr-assistant verify
sdr-assistant build
sdr-assistant evaluate --mode bm25 --output artifacts/evaluation-bm25-raw.json
sdr-assistant evaluate --mode bm25-expanded --output artifacts/evaluation-bm25-expanded.json
sdr-assistant evaluate --mode dense --output artifacts/evaluation-e5-small.json
sdr-assistant evaluate --mode hybrid --output artifacts/evaluation-hybrid-e5-small.json
ruff check src tests
pytest
```
