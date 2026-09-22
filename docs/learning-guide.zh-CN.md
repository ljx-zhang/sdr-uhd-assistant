# 项目学习路线

这份路线按“先理解数据，再理解检索，最后理解评测”的顺序安排。建议每一步都亲自运行命令、查看中间文件，不要先背 RAG 名词。

## 1. 从一条证据走完整条链路

先运行：

```powershell
sdr-assistant verify
sdr-assistant build
sdr-assistant search "两个线程可以同时调用同一个 RX streamer 的 recv 吗？" --mode bm25-expanded
```

在输出中找到：

- `source_id = S01`
- `section_id = general_threading_safety`
- `source_path = snapshot/source/general.dox`
- 原始行号

然后直接打开源文件核对。理解这一过程后，你就掌握了本项目最重要的约束：系统给出的每个证据块必须能回到固定原文，而不是只相信模型生成的文字。

## 2. 阅读分块器

从 `src/sdr_assistant/doxygen.py` 开始：

1. `parse_sections()` 识别 page、section、subsection 和 subsubsection。
2. `_to_units()` 将正文整理成带行号的段落单元。
3. `chunk_section()` 在词数和字符预算内组块，并生成稳定的 chunk ID。
4. 父级限制不是伪装成连续原文，而是通过 `inherited_context` 和 `context_sources` 单独保存。

重点思考两个问题：为什么 chunk ID 要包含提交号和规则版本；为什么不能直接按固定字符数切断代码和设备限制。

## 3. 理解 BM25 基线

`src/sdr_assistant/bm25.py` 只有标准库实现，适合逐行阅读。它包括：

- 文档词频；
- 包含该词的文档数；
- IDF；
- 文档长度归一化；
- 按分数排序。

分别运行 `--mode bm25` 和 `--mode bm25-expanded`。中文问题与英文语料词面不一致，所以原始 BM25 较弱；`config/terminology.json` 将明确的中文术语扩展为英文接口词。词典是公开的实验条件，不能藏在代码中。

## 4. 理解向量检索

`src/sdr_assistant/vector.py` 使用固定 revision 的 ONNX 模型：

1. tokenizer 把文本转为 token ID；
2. 超过 512 token 时直接报错，禁止静默截断；
3. ONNX 模型输出每个 token 的向量；
4. 按 attention mask 做 mean pooling；
5. 对向量做 L2 归一化；
6. 查询向量与文档矩阵做点积，等价于余弦相似度排序。

E5 模型要求查询加 `query:`、文档加 `passage:`。漏掉前缀仍可能运行，但实验含义已经改变。

## 5. 理解混合检索

`src/sdr_assistant/retrieval.py` 的 RRF 不直接相加 BM25 分数和余弦分数，因为两者量纲不同。它只使用名次：

```text
score(d) = Σ 1 / (60 + rank_i(d))
```

同一个文档在多个检索器中排名靠前，融合分数就更高。规则补取单独标成 `rule-supplement`，因此不会把设备关系规则的收益冒充成向量模型能力。

## 6. 理解评测

`src/sdr_assistant/evaluation.py` 输出逐题记录和三个指标：

- Hit@5：前五是否至少出现一个支持章节；
- 证据组覆盖率@5：多证据问题覆盖了多少必要组；
- MRR@10：第一个正确证据出现得有多早。

当前标签仍是章节级，不是 chunk 级。混合检索的 Q11 和 Q19 暴露出相同章节多个块挤占名额的问题。正确做法是先补 chunk 级人工标签和独立测试集，再验证多样性策略，而不是看到 0.96 就立即写一个规则把它调成 1.00。

## 7. 你应该能回答的面试问题

学完第一版后，尝试不用看代码回答：

1. 为什么中文问题对英文文档的原始 BM25 效果差？
2. 为什么混合检索使用 RRF，而不是直接相加两种分数？
3. 为什么开发集 1.00 不能写成系统准确率 100%？
4. 怎样保证引用能回溯到没有变化的原文？
5. 为什么 8GB 显存不是本项目第一版的必要条件？
6. 如何处理同一版本官方文档内部的冲突？
7. 为什么用户问“设备现在同步了吗”时，文档检索不能给确定答案？

如果这些问题都能结合本项目代码回答，你就不是只会运行一个 RAG Demo，而是已经理解了这套检索系统的工程边界。

## 8. 理解回答策略与本地生成

第二版新增的主链路在以下文件中：

1. `policy.py` 在生成前识别依赖现场状态的问题；规则和回复文本位于 `config/answer_policy.json`。
2. `answering.py` 先保留不同小节，再补同一小节的相邻块；随后构造带 `E1` 等局部编号的上下文。
3. `generation.py` 只依赖标准库，通过兼容 Chat Completions 的本地 HTTP 接口调用模型。
4. 引用校验只能发现不存在的证据 ID 或完全缺少引用，不能证明一句话真的被证据支持。
5. `answer_evaluation.py` 因此把 `semantic_correctness_reviewed` 固定为 `false`，要求人工审计独立记录。

先用默认的证据预览模式观察上下文，再启动本地模型比较输出：

```powershell
sdr-assistant ask "命令队列满会如何影响定时命令？"
sdr-assistant ask "命令队列满会如何影响定时命令？" --generator openai-compatible
```

重点复盘 Q12：章节级证据覆盖可以是 1.00，但必要步骤可能落在相邻 chunk；补齐 chunk 后，小模型仍可能漏写步骤或错配引用。这说明检索命中、上下文完整、引用合法和答案正确是四个不同的问题。

## 9. 第二版面试问题

1. 为什么现场序列号问题要在 LLM 前拦截，而不是只写一句 prompt？
2. 为什么证据选择先保留不同章节，再补相邻 chunk？
3. 引用 ID 校验能防住什么，不能防住什么？
4. 为什么 temperature=0 仍不等于跨版本、跨硬件完全可复现？
5. 为什么 30 道开发题的 1.00 不能写成“回答准确率 100%”？
6. Q12 的失败对下一版评测设计有什么启发？
