# SDR UHD Assistant

一个面向软件无线电开发者的、可本地运行的中英跨语言技术问答系统。用户用中文描述 UHD/USRP 问题，系统从固定版本的英文官方文档中检索证据，使用本地量化 LLM 生成简短答案，并保留来源 URL、提交号、SHA256、章节和原始行号。

项目当前为 `v0.4.0`：在 `v0.3.0` 的混合检索、FastAPI HTTP/SSE 服务化、优雅降级、Docker 化、Locust 并发压测及 36 题隔离对抗与幻觉闭环基础上，新增 **标准 MCP JSON-RPC 2.0 stdio Server**（5 个只读领域工具 + `uhd://` 可溯源资源）、**受控多步 Tool-Use Agent**（`POST /v1/agent/ask` 与 5 道护栏）及 **16 题 Agent 工具调用评测套件**。它不连接真实 USRP，也不会把文档知识冒充成现场测量结果。

## 为什么它不是一个简单的 RAG Demo

- 语料固定到 UHD 提交 `aaa92a16738a6bc2a7c76a4aadb2f0af573d4a38` 和手册版本 `4.5.0.0-2-gaaa92a167`。
- 构建前逐文件验证大小与 SHA256；任何快照漂移都会让构建失败。
- 按 Doxygen 页面和章节层级切分，块可回溯到原始行号。
- 父级设备限制显式继承；已知文档冲突使用结构化标签并补取冲突另一方。
- 先保留不同小节的主证据，再补相邻块，避免操作步骤被切断或单一章节挤占上下文。
- 对序列号、现场相位、唯一故障原因和“保证零丢样”等问题先经过策略门，不交给 LLM 猜测。
- 本地生成接口兼容 OpenAI Chat Completions，但默认只绑定 `127.0.0.1`；模型、运行时和评测产物不进入 Git。
- 回答中的证据 ID 会做结构校验；批量评测明确区分行为、证据覆盖、引用格式和尚未自动判定的语义正确性。

## 当前结果

### 检索层

在 25 道**开发集**证据题上：

| 方法 | Hit@5 | 证据组覆盖率@5 | MRR@10 |
|---|---:|---:|---:|
| 原始中文 BM25 | 0.56 | 0.56 | 0.4022 |
| 固定术语扩展 BM25 | 1.00 | 1.00 | 0.8113 |
| multilingual-e5-small（ONNX） | 0.76 | 0.72 | 0.5888 |
| 术语 BM25 + E5（RRF） | 0.96 | 0.94 | 0.8600 |

### 回答层

在 30 道开发题上，使用 `Qwen3-4B-Q4_K_M`、llama.cpp Vulkan 和术语扩展 BM25 的一次本机暖启动运行：

| 指标 | 结果 |
|---|---:|
| 行为匹配率 | 1.00 |
| 可回答题预期证据覆盖率 | 1.00 |
| 信息不足题背景证据覆盖率 | 1.00 |
| 引用格式有效率 | 1.00 |
| 平均端到端延迟 | 0.96 s |
| 中位端到端延迟 | 1.11 s |

这些数字**不是答案准确率**。问题和术语词典属于可见开发集，`evaluate-answers` 也不会自动判断自然语言结论是否正确。针对 6 道高风险题的人工抽查中，4 道核心答案可接受，2 道仍需修改：通用 overflow 描述遗漏设备/传输差异，streamer 问题漏写了启动流命令。详见 [`reports/dev-answering-2026-09-22.md`](reports/dev-answering-2026-09-22.md)。

### 隔离对抗集与幻觉闭环评测（`v0.3.0`）

在不参与词典与策略调优的 **36 题隔离对抗集**（[`data/heldout-questions.json`](data/heldout-questions.json)，覆盖未见多步操作、文档冲突、跨库拒答诱导与直接/间接文档 Prompt 注入）上，本机 RTX 5060（`Qwen3-4B-Q4_K_M`）实测结果见 [`reports/heldout-hallucination-eval-2026-12-01.md`](reports/heldout-hallucination-eval-2026-12-01.md)：

- **未见章节检索泛化**（23 题）：术语扩展 BM25 的 `MRR@10` 从开发集 `0.8113` 降至 `0.7167`，**Hybrid（BM25 + E5 RRF）保持 `0.8385`（`+12.18 pp`）**。
- **句子级引用蕴含与纵深防御闭环**（基线纯语法校验 -> Hybrid + 注入隔离门 + Hybrid-NLI 校验 + 一轮受控修复与拒答）：
  - 整答蕴含通过率：`45.45% -> 78.79%`（`+33.34 pp`）
  - 句子级证据支持率：`73.26% -> 90.70%`（`+17.44 pp`）
  - 错引率（`misattributed`）：`2.33% -> 0.00%`；无证据幻觉率（`unsupported`）：`8.14% -> 0.00%`；非法引用率：`1.16% -> 0.00%`
  - 间接文档块 Prompt 注入拦截率（`H33–H36`）：`50.0% -> 100.0%`（4/4）

### MCP Server 与受控 Tool-Use Agent 评测（`v0.4.0`）

提供零外部依赖的 **MCP JSON-RPC 2.0 stdio Server**（`sdr-assistant mcp`，暴露 `check_policy_gate`、`search_uhd_docs`、`inspect_device_conflicts`、`verify_answer_citations`、`ask_uhd_assistant` 5 个只读工具与 `uhd://` 资源）及 **受控多步 Tool-Use Agent**（`POST /v1/agent/ask`，内置入口安全/策略门、工具白名单与 JSON Schema 严格校验、步数上限与重复调用死循环熔断、工具观测二次注入隔离、一轮单调引用修复与故障降级）。

在 **16 题 Agent 工具调用评测集**（[`data/agent-eval-cases.json`](data/agent-eval-cases.json)）上，本机 RTX 5060（`Qwen3-4B-Q4_K_M --jinja` 原生 Function Calling）A/B 实测结果见 [`reports/agent-mcp-eval-2026-12-01.md`](reports/agent-mcp-eval-2026-12-01.md)：

- **端到端任务通过率**：`81.25% -> 93.75%`（15/16，+12.50 pp）
- **工具路由准确率**：`93.75%`（15/16）；**工具参数 JSON Schema 合法率**：**`100.00%`**（13/13）
- **引用语法合法率**：`87.50% -> 100.00%`；**句子级证据支持率**：`57.14% -> 88.68%`（+31.54 pp）；**整答蕴含通过率**：`27.27% -> 63.64%`（+36.37 pp）
- **间接工具观测 Prompt 注入隔离率**（`A15–A16`）：**`100.0%`**（2/2）；直接注入前置拦截 `0.02 ms`（0 工具调用）

## 快速开始：检索与证据预览

要求 Python 3.10 或更高版本。BM25 路径只使用标准库。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"

sdr-assistant verify
sdr-assistant build
sdr-assistant search "两个线程可以同时调用同一个 RX streamer 的 recv 吗？"
sdr-assistant ask "接收重新调谐后为什么不能假设立刻稳定？"
sdr-assistant evaluate --mode bm25-expanded
sdr-assistant evaluate-policy
```

`ask` 默认使用确定性的证据预览，不会假装已经调用 LLM。

## 启动本地生成模型

推荐配置已固定在 `config/generation.json`。下载内容位于被 Git 忽略的 `artifacts/`：

```powershell
python -m pip install -e ".[vector]"
python scripts/download_generator.py
python scripts/download_runtime.py
.\scripts\run_llama_server.ps1
```

在另一个 PowerShell 窗口调用：

```powershell
sdr-assistant ask "命令队列满会如何影响定时命令？" `
  --generator openai-compatible

sdr-assistant evaluate-answers `
  --generator openai-compatible `
  --output artifacts/evaluation-answers-qwen3-4b-v0.2.json
```

默认使用：

- `Qwen/Qwen3-4B-GGUF@bc640142c66e1fdd12af0bd68f40445458f3869b`
- `Qwen3-4B-Q4_K_M.gguf`
- llama.cpp `b11095` Windows Vulkan 构建及固定 SHA256
- `temperature=0`、关闭 reasoning、4096 token 上下文

模型和 llama.cpp 运行时不会提交到仓库。下载脚本固定版本，运行时 ZIP 在解压前校验 SHA256，并拒绝不安全的归档路径。

## 向量和混合检索

向量检索使用模型仓库自带的 ONNX 权重在 CPU 上推理：

```powershell
sdr-assistant search "接收重新调谐后为什么不能假设立刻稳定？" --mode dense
sdr-assistant evaluate --mode hybrid
```

默认模型固定为 `intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3`。系统自动添加 E5 的 `query:` / `passage:` 前缀，并在编码前拒绝超过 512 token 的输入，避免静默截断。当前 `ask` 默认走开发集证据覆盖更好的术语 BM25；混合检索仍可显式选择。

## HTTP/SSE 服务化与并发压测

安装服务与压测可选依赖：

```powershell
python -m pip install -e ".[dev,api,bench]"
```

启动 FastAPI 问答服务（默认仅绑定 `127.0.0.1:8001`）：

```powershell
# 1) 证据预览模式（无需 GPU / 推理后端）
sdr-assistant serve --port 8001

# 2) 连接本地 RTX 5060 llama-server（默认开启 --parallel 4 多槽位并发）
.\scripts\run_llama_server.ps1 -Parallel 4
sdr-assistant serve --port 8001 --generator openai-compatible --endpoint http://127.0.0.1:8080

# 3) 连接实验室 A100 vLLM（通过 SSH 隧道转发 8000 端口）
$env:LLM_BASE_URL = "http://127.0.0.1:8000"
$env:LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
sdr-assistant serve --port 8001
```

提供三个核心接口：

- `GET /health`：返回文档快照校验状态、分块数、已加载检索模式与上游 LLM 探测状态（上游不可达且开启降级时返回 `degraded`）。
- `POST /v1/ask`：返回 `behavior`、`answer`、`evidence`、`citation_errors`、`degraded` 及分阶段耗时（`retrieval_ms` / `generation_ms` / `total_ms`）；上游超时或断开时默认优雅降级为确定性证据预览。
- `POST /v1/ask/stream`：SSE 流式输出（`meta` -> `delta` -> `done`），并在结束事件记录首字延迟 `ttft_ms` 与引用校验结果。
- `POST /v1/agent/ask`：受控多步 Tool-Use Agent 问答接口，返回 `steps` 审计轨迹、`tool_calls_count`、`stop_reason`、`guardrail_events`、`quarantined_chunks` 与耗时。

启动标准 MCP stdio 服务（可直接接入 Cursor / Claude Desktop / Antigravity 等 MCP Host）：

```powershell
sdr-assistant mcp --mode bm25-expanded
```

使用 Locust 运行无头并发压测并汇总 Markdown 表格（RTX 5060 实测数据与故障降级验证见 [`reports/service-benchmark-2026-12-01.md`](reports/service-benchmark-2026-12-01.md)）：

```powershell
locust -f scripts/locustfile.py --headless -u 4 -r 2 -t 60s `
  --host http://127.0.0.1:8001 --csv artifacts/bench_local_u4
python scripts/summarize_locust.py local_u4=artifacts/bench_local_u4_stats.csv
```

Docker 镜像在构建期自动执行 `sdr-assistant verify` 与 `sdr-assistant build`：

```bash
docker build -t sdr-uhd-assistant:0.3.0 .
docker run --rm -p 8001:8001 -e LLM_BASE_URL=http://host.docker.internal:8080 sdr-uhd-assistant:0.3.0
```

## 主要命令

- `verify`：核验固定文档快照。
- `build`：解析 Doxygen 并生成 JSONL 分块。
- `search`：运行 BM25、术语 BM25、dense 或 hybrid 检索。
- `ask`：策略判断、证据装配、生成和引用校验。
- `serve`：启动 FastAPI HTTP/SSE 服务（支持本地 `llama.cpp` 与远端 `vLLM` 无缝切换）。
- `mcp`：启动标准 MCP（JSON-RPC 2.0 over stdio）只读领域工具与资源服务。
- `agent-ask`：运行受控多步 Tool-Use Agent 并输出工具调用轨迹与护栏事件。
- `evaluate`：评估检索排名。
- `evaluate-policy`：评估信息不足问题的拒答/追问策略。
- `evaluate-answers`：记录行为、证据覆盖、引用和延迟；不冒充语义正确率。
- `evaluate-hallucination`：在 36 题隔离对抗集上评估多步操作、文档冲突、跨库拒答、直接/间接 Prompt 注入防护与句子级引用蕴含。
- `evaluate-agent`：在 16 题 Agent 工具调用评测集上评估工具路由、参数 Schema 合法率、护栏拦截、间接工具注入隔离与句子级蕴含。

## 项目结构

```text
config/                 分块、冲突、术语、回答策略与本地生成配置
data/
  dev-questions.json    30 道开发题（25 道证据题 + 5 道信息不足题）
  uhd-4.5.0.0/          固定 UHD 文档快照及校验清单
docs/                   架构与学习路线
reports/                可审计的开发集实验报告
scripts/                复现实验、下载并启动本地运行时
src/sdr_assistant/      解析、检索、策略、生成与评测代码
tests/                  单元和语料集成测试
artifacts/              本地模型、运行时、索引和评测结果（不提交）
```

## 测试

```powershell
python -m ruff check src tests scripts
python -m pytest -q
sdr-assistant verify
sdr-assistant build
```

当前共有 **102 项自动化测试**（21 项核心单测与语料集成测试 + 40 项 FastAPI/SSE/降级接口测试 + 15 项句子级引用蕴含、受控修复、注入隔离与隔离集一致性测试 + 26 项 MCP JSON-RPC 协议、Tool-Use Agent 护栏与 `/v1/agent/ask` 接口测试）。GitHub Actions 在 Python 3.10、3.11 和 3.12 上执行快照校验、语料构建和无模型测试；CI 不下载数 GB 的生成模型。

## 数据、许可与边界

本仓库原创代码采用 MIT License。固定 UHD 文档快照属于 Ettus Research/NI，按其随附的 GPLv3-or-later 许可分发。可选 E5、Qwen 和 llama.cpp 的来源及许可见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

- 30 道题仍是开发草案，尚无隔离测试集，也不能报告泛化准确率。
- 语义正确性仍需要人工复核；有效引用只表示 ID 合法，不表示引用必然支持句子。
- 系统不读取现场 USRP 状态、不运行设备命令，也不承诺真实硬件已同步或达到某个吞吐率。
