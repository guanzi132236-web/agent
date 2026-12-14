# 小泽 AI 客服

基于 LangGraph 的中文客服系统，支持截图排障、套餐对比和多轮追问。用户可以用产品旧称提问，也可以直接提交一张报错截图。系统根据问题选择知识图谱、文档检索或两者结合，并在回答中标明资料来源。

**Python 3.12 · LangChain · LangGraph · DeepSeek · Milvus · Neo4j · BGE · RapidOCR**

[运行示例](#运行示例) · [检索效果](#检索效果) · [系统架构](#系统架构) · [本地运行](#本地运行)

## 运行示例

以下内容摘自本地运行记录，套餐与政策使用虚构的演示数据。

### 一张截图定位上传问题

用户只问「这个问题怎么办？」并附上这张图。

<img src="upload_error_demo.png" width="480" alt="上传失败，文件超过 30 MB，请压缩文件后重新上传">

系统通过 OCR 提取报错，分流到技术支持，检索 FAQ 与产品手册。

> 先核对套餐的单文件限制，再压缩或拆分后重新上传。  
> 免费版单个文件最大 10 MB，标准版单个文件最大 30 MB。  
> 仅凭这条提示无法判断当前订阅的套餐。

资料来源：[上传 FAQ](data/faq.txt) · [套餐手册](data/knowledge.txt)

### 用旧称提问，再省略上下文追问

| 用户输入 | 系统处理 | 回答摘要 |
|---|---|---|
| 基础版每月 OCR 额度是多少？ | Neo4j 通过别名找到标准版，再读取 OCR 额度 | 标准版每月 200 页 |
| 那企业版呢？ | 将追问补全为“企业版每月 OCR 额度是多少？” | 企业版额度以合同为准 |
| 我想问个事 | 进入澄清分支 | 请具体说一下你想了解的功能或遇到的问题 |

### 跨套餐对比

用户问「标准版和专业版有哪些区别？」时，系统同时读取图谱额度与产品手册。下表摘录其中四项。

| 套餐 | 月费 | OCR | 深度研究 | 单文件上限 |
|---|---:|---:|---:|---:|
| 标准版 | 39 元 | 200 页/月 | 不支持 | 30 MB |
| 专业版 | 89 元 | 2,000 页/月 | 20 次/月 | 100 MB |

## 检索效果

运行 `python hybrid_search.py`，用「基础版 OCR 有多少额度？」查看精排前后的文档顺序。这个问题要同时找到旧称和额度两条依据。

| 证据 | RRF 排名 | BGE 精排排名 |
|---|---:|---:|
| #9 标准版 OCR 每月 200 页 | 3 | **1** |
| #8 基础版是标准版旧称 | 1 | **2** |
| #10 专业版与企业版说明 | 2 | 3 |

这次运行的候选 ID 为 `[8, 10, 9, 4, 11]`，精排后保留 `[9, 8, 10]`。两条关键证据排到前两位。该结果来自单条查询，重新切分文档后 ID 可能变化。

## 系统架构

```mermaid
flowchart TD
    A[文字及可选截图] --> B[Supervisor · 意图识别与追问改写]
    B -->|信息不足| C[澄清问题]
    B -->|技术支持或套餐咨询| D{选择检索策略}
    D -->|graph| E[Neo4j 套餐与别名]
    D -->|hybrid| F[BM25 + Milvus]
    D -->|combined| E
    D -->|combined| F
    F --> G[RRF 融合 → BGE 精排 → 相邻块扩展]
    E --> H[整合参考资料]
    G --> H
    H --> I[所选 Agent 回答或调用工具补查]
```

| 模块 | 实现 |
|---|---|
| [路由与会话](router.py) | Pydantic 校验模型决策，LangGraph 条件边选择专员。分流异常时回退关键词规则 |
| [客服专员](agents/support.py) | 技术支持与套餐咨询共享模型，各自配置提示词、工具和内存检查点 |
| [文档入库](ingest.py) | 递归切分 TXT，本地 BGE 编码，按连续 ID 全量同步 Milvus |
| [混合检索](retrieval/hybrid_search.py) | 两路各取 5 条，RRF 融合后取 5 条，精排保留 3 条，补充首条命中同文件的相邻块 |
| [套餐图谱](knowledge_graph/plans.py) | 用参数化 Cypher 关联套餐、旧称和功能限制 |
| [检索策略](retrieval/search.py) | 按问题组合证据，图谱不可用或无结果时回退文本检索 |

## 本地运行

准备 Python 3.12、Milvus 和支持 JSON 输出与工具调用的 DeepSeek 接口。图谱功能使用 Neo4j 5。确保 Milvus 和 Neo4j 的本地端口分别为 19530 和 7474。

```bash
python -m venv .venv
# 激活虚拟环境后安装依赖
python -m pip install -r requirements.txt
python -c "from pathlib import Path; Path('.env').open('x', encoding='utf8').write(Path('.env.example').read_text(encoding='utf8'))"
```

首次配置时复制模板，在本地 `.env` 填写以下参数。已有配置可跳过复制步骤。

| 参数 | 用途 |
|---|---|
| `DEEPSEEK_API_KEY`、`DEEPSEEK_BASE_URL` | API 密钥和可选服务地址，模型名见 [support.py](agents/support.py) |
| `BGE_MODEL_PATH` | 本地 BAAI/bge-small-zh-v1.5 模型目录 |
| `RERANK_MODEL_PATH` | 本地 BAAI/bge-reranker-base 模型目录 |
| `NEO4J_USER`、`NEO4J_PASSWORD` | 图谱账号与密码，可选 |

先在 [setting.py](setting.py) 确认使用项目专用的 Milvus 集合。全量同步会覆盖同 ID 记录并清理超出本次编号范围的记录。

```bash
python ingest.py
python -m knowledge_graph.plans
python router.py
```

仅使用文本库时跳过第二条命令。输入问题后，截图路径可直接回车，或填写 `upload_error_demo.png`。输入 `q` 结束会话。

## 适用范围

当前版本面向小型知识库，按查询构建 BM25 索引。会话状态保存在进程内，重启后清空。套餐图谱从产品手册手动整理，调整价格或额度时需同步更新建图数据。截图在本地识别，识别文字和检索资料会随问题发送给配置的模型服务。
