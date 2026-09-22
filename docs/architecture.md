# Architecture and evidence contract

## Pipeline

```text
pinned Doxygen source
        |
        v
hash verification -> hierarchy parser -> provenance-preserving chunks
                                             |
                         +-------------------+-------------------+
                         |                                       |
                  BM25 / expanded BM25                    dense embedding
                         |                                       |
                         +---------------- RRF ------------------+
                                             |
                                  condition/conflict supplement
                                             |
                                      top evidence chunks
```

The current release stops at evidence retrieval. Answer generation is intentionally a downstream component so retrieval quality and citation provenance can be measured independently.

## Chunk contract

Every generated chunk stores:

- deterministic `chunk_id` derived from commit, source path, section, ordinal, and rule version;
- source ID, title, URL, relative path, SHA256 and pinned commit;
- Doxygen section ID and complete heading path;
- original line span;
- device tags and registered conflict IDs;
- inherited parent conditions and their separate source locations;
- cleaned evidence text and the title/context-enriched retrieval text.

The text cleaner removes presentation-only Doxygen markup but retains code, API identifiers and lists. The original source remains in the repository, so a displayed claim never depends solely on cleaned text.

## Retrieval contract

BM25 is implemented locally to keep the lexical baseline dependency-free and auditable. Chinese terminology expansion is deterministic and versioned in `config/terminology.json`. It is an experiment condition, not hidden preprocessing.

Dense retrieval is optional. It uses the model repository's ONNX export on CPU, requires an explicit model revision, uses attention-mask mean pooling and normalized exact matrix similarity for this small corpus, and records corpus/model fingerprints beside the cached matrix. E5-family models receive their required `query:` and `passage:` prefixes. Inputs over 512 tokens fail visibly instead of being silently truncated.

Hybrid mode fuses rankings rather than incomparable raw scores. The initial RRF constant is 60. Registered conflict/device supplementation is performed after retrieval and receives its own label.

## Evaluation contract

Only the 25 questions marked `retrieval_scored` contribute to retrieval metrics. The five missing-context questions are reserved for the later answer-behavior evaluation because background documentation cannot prove a user's live device state.

The current dataset is explicitly a development set. Terminology rules were refined against it, so the generated score is diagnostic, not a held-out result. A future test set must be authored and reviewed independently, with semantic families separated from development questions.
