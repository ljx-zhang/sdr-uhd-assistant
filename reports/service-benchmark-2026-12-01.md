# Service concurrency and failover benchmark — 2026-12-01

## Scope

This report records the `v0.3.0` HTTP/SSE serving benchmark (`sdr-assistant serve`) on the local consumer GPU path (`RTX 5060 Laptop GPU 8 GB` + `llama.cpp`), together with live upstream fault-injection verification. All numbers are measured on the pinned 250-chunk UHD corpus and the 30-question mixed development workload (85% answerable, 15% policy-gate fast path); they measure serving latency, throughput, citation-syntax integrity, and degradation behavior rather than semantic answer accuracy.

### Configuration (Local Edge Path — RTX 5060)

- **Host**: Windows 11, Intel Core Ultra 9 275HX, 32 GB RAM, NVIDIA GeForce RTX 5060 Laptop GPU (8,151 MiB VRAM)
- **Gateway**: `sdr-assistant serve` (FastAPI + Uvicorn, `bm25-expanded` + rule supplementation, `enable_fallback=True`)
- **Generator**: `Qwen3-4B-Q4_K_M.gguf` (`bc640142c66e1fdd12af0bd68f40445458f3869b`), `temperature=0.0`, `max_tokens=384`, reasoning disabled
- **Runtime**: `llama.cpp b11095` Windows Vulkan, `--parallel 4`, `-c 16384` (4,096 tokens/slot), `--flash-attn on`, `--cache-type-k q8_0 --cache-type-v q8_0`, `--cache-prompt`
- **Load profile**: `scripts/locustfile.py` (`SDR_LOCUST_MODE=mixed`, `wait_time=0.2–0.8 s`, 30 s per concurrency level after warmup); every QA response asserts HTTP `200`, valid JSON/SSE framing, and `valid == True` citation syntax.
- **Reproduce**:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_local_benchmark.ps1 -DurationSeconds 30
```

## Warmup verification

| Probe | Behavior / Status | Generator | Valid | Retrieval (ms) | TTFT (ms) | Generation (ms) | Total (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| `GET /health` | `ok` (`upstream=ok`, `250 chunks`) | `openai-compatible-local` | - | - | - | - | - |
| `POST /v1/ask` (first call) | `answer_with_evidence` | `openai-compatible-local` | `True` | 1.27 | - | 1,192.34 | 1,193.61 |
| `POST /v1/ask/stream` (warm prefix) | `answer_with_evidence` (`66` deltas) | `openai-compatible-local` | `True` | 0.83 | 39.02 | 754.61 | 756.52 |

## Concurrency benchmark (RTX 5060, `--parallel 4`)

### Summary by concurrency tier

| Concurrency | QA HTTP RPS (deduped) | Total HTTP RPS (deduped) | `/v1/ask` Avg / P50 / P95 (ms) | SSE `[E2E]` Avg / P50 / P95 (ms) | SSE `[TTFT]` Avg / P50 / P95 (ms) | Failures / Invalid Citations | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `u = 1` | 0.79 | 0.83 | 728.3 / 780 / 1300 | 824.9 / 900 / 1400 | 248.8 / 320 / 490 | 0 / 23 (0.00%) | 7,246 / 8,151 MiB |
| `u = 4` | 1.58 | 1.89 | 1993.3 / 2200 / 3100 | 1814.7 / 1900 / 3200 | 214.8 / 130 / 550 | 0 / 55 (0.00%) | 7,278 / 8,151 MiB |
| `u = 8` | 2.06 | 2.13 | 2994.0 / 3600 / 5100 | 3269.7 / 3500 / 4500 | 1442.6 / 1600 / 2400 | 0 / 61 (0.00%) | 7,278 / 8,151 MiB |

### Detailed Locust breakdown (`artifacts/bench_rtx5060_u{1,4,8}_stats.csv`)

| Run | Endpoint | Requests | Failures | RPS | Avg (ms) | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `rtx5060_u1` | `GET /health` | 1 | 0 | 0.04 | 22.3 | 22 | 22 | 22 |
| `rtx5060_u1` | `POST /v1/ask` | 8 | 0 | 0.29 | 728.3 | 780 | 1300 | 1300 |
| `rtx5060_u1` | `POST /v1/ask/stream [TTFB]` | 14 | 0 | 0.50 | 7.6 | 8 | 13 | 13 |
| `rtx5060_u1` | `SSE /v1/ask/stream [TTFT]` | 14 | 0 | 0.50 | 248.8 | 320 | 490 | 490 |
| `rtx5060_u1` | `SSE /v1/ask/stream [E2E]` | 14 | 0 | 0.50 | 824.9 | 900 | 1400 | 1400 |
| `rtx5060_u1` | **HTTP Total (deduped)** | **23** | **0** | **0.83** | - | - | - | - |
| `rtx5060_u4` | `GET /health` | 9 | 0 | 0.31 | 21.2 | 22 | 27 | 27 |
| `rtx5060_u4` | `POST /v1/ask` | 25 | 0 | 0.86 | 1993.3 | 2200 | 3100 | 3500 |
| `rtx5060_u4` | `POST /v1/ask/stream [TTFB]` | 21 | 0 | 0.72 | 7.0 | 6 | 10 | 13 |
| `rtx5060_u4` | `SSE /v1/ask/stream [TTFT]` | 21 | 0 | 0.72 | 214.8 | 130 | 550 | 560 |
| `rtx5060_u4` | `SSE /v1/ask/stream [E2E]` | 21 | 0 | 0.72 | 1814.7 | 1900 | 3200 | 3300 |
| `rtx5060_u4` | **HTTP Total (deduped)** | **55** | **0** | **1.89** | - | - | - | - |
| `rtx5060_u8` | `GET /health` | 2 | 0 | 0.07 | 22.0 | 22 | 22 | 22 |
| `rtx5060_u8` | `POST /v1/ask` | 26 | 0 | 0.91 | 2994.0 | 3600 | 5100 | 5300 |
| `rtx5060_u8` | `POST /v1/ask/stream [TTFB]` | 33 | 0 | 1.15 | 9.3 | 8 | 22 | 35 |
| `rtx5060_u8` | `SSE /v1/ask/stream [TTFT]` | 33 | 0 | 1.15 | 1442.6 | 1600 | 2400 | 2700 |
| `rtx5060_u8` | `SSE /v1/ask/stream [E2E]` | 33 | 0 | 1.15 | 3269.7 | 3500 | 4500 | 4700 |
| `rtx5060_u8` | **HTTP Total (deduped)** | **61** | **0** | **2.13** | - | - | - | - |

## Live fault-injection verification (upstream kill -> graceful degradation)

After the concurrency tiers completed, `llama-server` was forcefully terminated while the FastAPI gateway stayed online:

| Endpoint | HTTP | Observed State | Generator | Degraded | Citation Valid | Total (ms) |
|---|---:|---|---|---:|---:|---:|
| `GET /health` | `200` | `status=degraded`, `upstream=unreachable`, `fallback=True` | `openai-compatible-local` | - | - | - |
| `POST /v1/ask` | `200` | `answer_with_evidence` (`WinError 10061` caught) | `evidence-preview` | `True` | `True` | 2,046.66 |
| `POST /v1/ask/stream` | `200` | `1` fallback SSE delta (`ttft_ms=2057.83`) | `evidence-preview` | `True` | `True` | 2,059.28 |

Note: the ~2.05 s fallback time on Windows localhost is dominated by the OS TCP loopback connection-refused retry window (`WinError 10061`) before `urllib` raises `URLError`; retrieval itself took `1.01–1.44 ms`.

## Engineering findings

1. **8 GB VRAM KV-cache tuning eliminated prefill spilling**: With 4 parallel slots × 4,096 context (`-c 16384`), default FP16 KV cache occupied `7,583 / 8,151 MiB` (93% VRAM) and degraded initial 1,406-token prefill to `12.98 s` (`14.19 s` total). Enabling `--flash-attn on --cache-type-k q8_0 --cache-type-v q8_0` reduced idle VRAM to `7,012 MiB` (peaking at `7,278 MiB` under 8 concurrent users) and cut cold first-request latency from `14.19 s` down to `1.19 s` (`39.0 ms` TTFT on warm prefix cache).
2. **Clear slot-saturation inflection between `u = 4` and `u = 8`**: Scaling from `u = 1` to `u = 4` doubled QA throughput (`0.79 -> 1.58 RPS`) while keeping median SSE TTFT flat (`130 ms`), confirming all 4 `llama-server` slots served in parallel without queuing. Pushing to `u = 8` exceeded the 4-slot limit: QA throughput saturated at `2.06 RPS` (`+30%`), while median SSE TTFT jumped `12.3x` (`130 ms -> 1,600 ms`) and sync `/v1/ask` P95 rose from `3,100 ms` to `5,100 ms`. Recommended edge concurrency cap on an 8 GB GPU is `<= 4`.
3. **Load-test instrumentation audit**: Standard Locust `stream=True` timings measure HTTP header arrival (`TTFB`, `6–9 ms`), not SSE stream completion, and firing synthetic `SSE` events causes Locust's default `Aggregated` row to double-count streamed requests in RPS. `scripts/locustfile.py` and `scripts/summarize_locust.py` now explicitly split `[TTFB]`, `[TTFT]`, and `[E2E]` and compute a deduplicated `HTTP Total (deduped)` RPS.

## Next comparison: Lab A100 + vLLM

To populate the server-side high-concurrency baseline using the identical Locust workload:

```bash
# On lab A100 Linux server:
MODEL=Qwen/Qwen2.5-7B-Instruct PORT=8000 bash scripts/run_vllm_server.sh

# On laptop (SSH tunnel + FastAPI gateway + Locust u=4/8/16):
ssh -L 8000:127.0.0.1:8000 <user>@<lab-a100-ip>
$env:LLM_BASE_URL = "http://127.0.0.1:8000"
$env:LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
sdr-assistant serve --port 8001
```
