# SDR UHD Assistant

一个面向软件无线电开发者的、证据可追溯的中英跨语言技术检索项目。用户用中文描述 UHD/USRP 问题，系统从固定版本的英文官方文档中返回相关证据，并保留来源 URL、提交号、SHA256、章节和原始行号。

当前版本完成了可复现的检索层，不包含“让大模型凭记忆直接回答”的演示逻辑。下一阶段才会在检索验收通过后接入本地生成模型，并要求每项技术断言引用证据。

## 为什么它不是一个简单的 RAG Demo

- 语料固定到 UHD 提交 `aaa92a16738a6bc2a7c76a4aadb2f0af573d4a38` 和手册版本 `4.5.0.0-2-gaaa92a167`。
- 构建前逐文件验证大小与 SHA256；任何快照漂移都会让构建失败。
- 按 Doxygen 页面/章节层级切分，块可回溯到原始行号。
- 父级设备限制会显式继承到子章节；不会把“未注明型号”误写成“适用所有设备”。
- 已知文档冲突带有结构化标签，检索后可补取冲突另一方。
- 原始中文 BM25、术语扩展 BM25、可选多语言向量检索和 RRF 混合检索共用同一语料。
- 评测保存逐题排名，而不是只展示一个无法审计的总分。

## 当前结果

在 25 道**开发集**证据题上，当前本机运行结果如下：

| 方法 | Hit@5 | 证据组覆盖率@5 | MRR@10 |
|---|---:|---:|---:|
| 原始中文 BM25 | 0.56 | 0.56 | 0.4022 |
| 固定术语扩展 BM25 | 1.00 | 1.00 | 0.8113 |
| multilingual-e5-small（ONNX） | 0.76 | 0.72 | 0.5888 |
| 术语 BM25 + E5（RRF） | 0.96 | 0.94 | 0.8600 |

这些问题参与了术语词典开发，因此 1.00 不是独立测试成绩，不能当作模型泛化结论。项目保留原始结果文件的生成命令，但 `artifacts/` 默认不提交。后续会增加人工复核且与开发集语义隔离的测试集，再形成可用于简历的最终数字。

## 快速开始

要求 Python 3.10 或更高版本。BM25 路径只使用标准库。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .

sdr-assistant verify
sdr-assistant build
sdr-assistant search "两个线程可以同时调用同一个 RX streamer 的 recv 吗？" --mode bm25-expanded
sdr-assistant evaluate --mode bm25-expanded
```

不安装包也可以从源码运行：

```powershell
$env:PYTHONPATH = "src"
python -m sdr_assistant verify
python -m sdr_assistant build
```

典型检索结果会指出 `S01/general_threading_safety`，并展示 `general.dox` 的行号。结果中的摘要只用于终端预览，完整块保存在 `artifacts/chunks.jsonl`。

## 向量和混合检索

向量检索是可选能力，安装依赖后使用。项目使用模型仓库自带的 ONNX 权重在 CPU 上推理，避免将 PyTorch/CUDA 作为运行前提：

```powershell
python -m pip install -e ".[vector]"
sdr-assistant search "接收重新调谐后为什么不能假设立刻稳定？" `
  --mode dense
```

默认模型已固定为 `intfloat/multilingual-e5-small@614241f622f53c4eeff9890bdc4f31cfecc418b3`；改用其他模型时必须同时传入对应 `--model-revision`。E5 查询和段落前缀由代码自动添加；系统在编码前检查 512-token 上限，拒绝静默截断。首次运行会下载固定 revision 的官方 ONNX 模型，并在 `artifacts/vectors/` 缓存归一化向量；该目录不进入 Git。

混合检索使用术语扩展 BM25 与 dense 结果的 Reciprocal Rank Fusion：

```powershell
sdr-assistant evaluate --mode hybrid
```

## 命令

- `verify`：核验第三方快照的文件大小与 SHA256。
- `build`：解析 Doxygen 源文件并生成 JSONL 分块。
- `search`：以 `bm25`、`bm25-expanded`、`dense` 或 `hybrid` 模式检索。
- `evaluate`：对带 `retrieval_scored=true` 的开发题计算 Hit@5、证据组覆盖率@5、MRR@10 和逐题延迟。
- `--supplement`：额外补取已登记的冲突关联块和用户明确提到的设备条件块；它单独标记为 `rule-supplement`，不会伪装成检索模型的能力。

## 项目结构

```text
config/                 分块、继承、冲突与术语规则
data/
  dev-questions.json    30 道开发题（25 道检索题 + 5 道信息不足题）
  uhd-4.5.0.0/          固定 UHD 文档快照及校验清单
docs/                   架构、数据边界和评测说明
src/sdr_assistant/      解析、索引、检索、融合与评测代码
tests/                  单元与语料集成测试
artifacts/              本地生成的分块、向量和评测结果
```

## 测试

标准库测试：

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

开发环境还可以运行：

```powershell
python -m pip install -e ".[dev]"
ruff check src tests
pytest
```

GitHub Actions 会在 Python 3.10、3.11 和 3.12 上执行快照校验、语料构建与测试。

## 数据与许可

本仓库代码采用 MIT License。`data/uhd-4.5.0.0/snapshot/` 中的 UHD 文档属于 Ettus Research/NI 的第三方材料，按其随附的 GPLv3-or-later 许可分发；详情见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 和快照内的许可文件。代码许可不改变第三方材料的许可。

## 当前边界

- 30 道题是开发草案，尚未完成独立人工金标审核。
- 尚未构建隔离测试集，不能报告泛化成绩。
- 当前不读取现场 USRP 状态、不运行设备命令，也不声称能确认真实硬件已经同步。
- 当前不生成最终自然语言答案；检索层验收后才接入本地 LLM、引用约束和信息不足检测。
