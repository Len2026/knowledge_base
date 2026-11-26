# 掌柜智库 · knowledge_base

基于 **LangGraph** 的企业文档知识库系统：把 PDF / Markdown 产品手册导入成可检索的向量知识库，再以多路召回 + 融合重排的方式做带出处的问答。

本仓库包含完整的两条流水线——**导入流水线**（文档 → 切片 → 向量 → Milvus）和**查询流水线**（问题 → 多路检索 → 融合重排 → 生成答案），以及把两条流水线对外暴露的两个 FastAPI 服务。

作者本机可运行环境（Python 3.11.17）

---

## 系统全景

| 组成 | 入口 | 端口 | 职责 |
|---|---|---|---|
| 导入服务 | `web/api/import_service.py` | 8000 | 接收文件上传，后台跑导入流水线，提供任务进度查询 |
| 查询服务 | `web/api/query_service.py` | 8001 | 接收提问，跑查询流水线，支持非流式直接返回与 SSE 流式推送 |
| 导入流水线 | `processor/import_processor/main_graph.py` 的 `KBImportWorkflow` | — | PDF/MD → Markdown → 图片理解 → 切片 → 商品名识别 → 向量化 → 写 Milvus |
| 查询流水线 | `processor/query_processor/main_graph.py` 的 `KBQueryWorkflow` | — | 商品名确认 → 三路并行检索 → RRF 融合 → 重排 → 生成答案 |

外部依赖：MinerU（PDF 解析 API）、阿里云百炼 DashScope（LLM / 视觉模型 / TextReRank / MCP 联网搜索）、本地 BGE-M3（向量化）、Milvus（向量库）、MinIO（图片对象存储）、MongoDB（对话历史）。

---

## 核心约定

1. **两条流水线都是 LangGraph 状态图**：每个节点是一个类，节点之间只通过共享的 `TypedDict` state 传数据（导入端 `ImportGraphState`、查询端 `QueryGraphState`），节点返回的 dict 由 LangGraph 合并回 state。
2. **配置全部走 `.env`**：`config/` 下每个文件是一个 `@dataclass` 配置类，从环境变量取值；复制 `.env.example` 改名 `.env` 后填入自己的值，不要把真实密钥提交进仓库。
3. **重复导入同一篇文档不会堆积旧数据**：导入端 e、g 节点在写入前都先按 `file_title` 删除旧记录再插入。

---

## 导入流水线（a → g）

入口：`KBImportWorkflow().run(state, stream=False)`，初始 state 至少带 `import_file_path`；`stream=True` 时返回迭代器，每跑完一个节点吐出一次状态更新（`stream_mode="updates"`）。

| 节点 | 类 / 文件 | 做什么 |
|---|---|---|
| a 入口 | `NodeEntry` · `nodes/a_node_entry.py` | 校验文件存在、按后缀分发：`.pdf` 置 `is_pdf_read_enabled` 走 b，`.md` 直接读入 `md_content` 跳过 b 走 c，其他后缀抛 `ValidationError` |
| b PDF 转 MD | `NodePDFToMD` · `nodes/b_node_pdf_to_md.py` | 调 MinerU 批量接口：`POST /file-urls/batch` 申请上传地址并上传 → 轮询 `GET /extract-results/batch/{batch_id}` 等解析完成 → 下载结果 ZIP、解压得到 Markdown。当前每次只处理 1 个文件，代码取 `file_urls[0]` / `extract_result[0]` |
| c MD 图片处理 | `NodeMDImg` · `nodes/c_node_md_img.py` | 扫描 Markdown 中的图片引用 → 取图片前后上下文、调视觉模型 `qwen3-vl-flash` 生成图片摘要 → 图片上传 MinIO 并把 MD 中的路径替换为对象存储路径 → 备份新 MD 文件 |
| d 文档切片 | `NodeDocumentSplit` · `nodes/d_node_document_split.py` | 先按标题层级切分，再用 `RecursiveCharacterTextSplitter` 细化；切片参数集中在 `import_config.py`：最大长度 2000、短切片合并下限 500、句子级重叠 1 句 |
| e 商品名识别 | `NodeItemNameRecognition` · `nodes/e_node_item_name_recognition.py` | 取前 3 个切片拼上下文，调 LLM（`qwen-flash`）识别文档对应的商品/产品名，写回每个切片的 `item_name`；再把商品名本身用 BGE-M3 向量化（稠密 + 稀疏），先删旧后存入 Milvus 商品名集合 `kb_item_names` |
| f 向量化 | `NodeBGEEmbedding` · `nodes/f_node_bge_embedding.py` | 用本地 BGE-M3 对全部切片分批向量化，每条切片补上 `dense_vector`（1024 维）与 `sparse_vector`，整体替换回 `state["chunks"]` |
| g 入库 | `NodeImportMilvus` · `nodes/g_node_import_milvus.py` | 按第一条切片的实际向量维度按需建集合 `kb_chunks`（已存在则跳过）→ 按 `file_title` 清理旧切片 → 批量插入 → 把 Milvus 返回的主键回填为每条切片的 `chunk_id` |

导入失败有专用异常体系（`processor/import_processor/exceptions.py`）：`StateFieldError`、`PdfConversionError`、`ImageProcessingError`、`DocumentSplitError`、`EmbeddingError`、`MilvusError` 等 13 个异常类，按节点环节区分。

## 查询流水线（a → g）

入口：`KBQueryWorkflow().run(init_state, stream=...)`，初始 state 至少带 `session_id`、`original_query`、`is_stream`。

| 节点 | 类 / 文件（`processor/query_processor/node/`） | 做什么 |
|---|---|---|
| a 商品名确认 | `NodeItemNameConfirm` | 从问题与历史对话中提取/改写查询，把查询向量化后到 `kb_item_names` 里对齐商品名；确认不到时直接写好追问/抱歉话术存入 `answer`，由路由短路直达 g 输出，不再走检索 |
| b 普通检索 | `NodeSearchEmbedding` | 问题向量化后在 `kb_chunks` 中做向量检索 |
| c HyDE 检索 | `NodeSearchEmbeddingHyde` | 先让 LLM 生成一篇假设性答案文档，用它的向量再检索一遍，补普通检索召不回的问法 |
| d 联网搜索 | `NodeWebSearchMcp` | 通过百炼 MCP WebSearch 服务（SSE）联网搜索，补知识库里没有的外部信息 |
| e RRF 融合 | `NodeRrf` | 用 Reciprocal Rank Fusion（k=60，最多保留 5 条）把 b、c 两路向量检索结果按名次融合成一份 |
| f 重排 | `NodeRerank` | 先把多路来源文档合并去重，再调 DashScope TextReRank（模型名由 `TEXT_RERANK_MODEL` 配置）逐条打相关性分，最后做「断崖截断」：分数断层之后的结果直接舍弃 |
| g 答案输出 | `NodeAnswerOutput` | 若 `answer` 已有内容（a 的短路情形）直接输出；否则组装提示词、调 LLM 生成答案、从引用文档中提取图片一并返回，并把本轮问答写入 MongoDB 对话历史 |

路由：a 之后走条件边——`answer` 非空 → 直达 g；为空 → b、c、d **三路并行**，三路都汇合到 e，再经 f 到 g，最后到 `END`。

---

## 目录结构

```
knowledge_base/
├── config/                        # 配置层：每个文件一个 @dataclass 配置类，统一读 .env
│   ├── lm_config.py               # LLM / 视觉模型（DashScope 兼容 OpenAI 接口）
│   ├── embedding_config.py        # BGE-M3 本地路径、设备、FP16
│   ├── reranker_config.py         # DashScope TextReRank 模型与密钥
│   ├── milvus_config.py           # Milvus 地址与两个集合名
│   ├── minio_config.py            # MinIO 端点、桶名
│   ├── mineru_config.py           # MinerU API Token 与地址
│   └── bailian_mcp_config.py      # 百炼 MCP 联网搜索地址与密钥
├── processor/
│   ├── import_processor/          # 导入流水线
│   │   ├── main_graph.py          # KBImportWorkflow：建图、连线、run()
│   │   ├── state.py               # ImportGraphState 及默认状态
│   │   ├── base.py                # 节点基类 BaseNode（统一 __call__、日志、配置）
│   │   ├── exceptions.py          # 导入端专用异常体系
│   │   ├── import_config.py       # 切片 / 图片 / 识别等导入参数
│   │   ├── nodes/                 # a–g 七个节点（见上表）
│   │   └── prompt/                # 商品名识别提示词
│   └── query_processor/           # 查询流水线（注意：节点目录是单数 node/）
│       ├── main_graph.py          # KBQueryWorkflow：建图、条件路由、run()
│       ├── state.py               # QueryGraphState
│       ├── base.py                # 节点基类 NodeBase
│       ├── node/                  # a–g 七个节点（见上表）
│       └── prompt/                # 商品名确认 / HyDE / 答案生成提示词
├── web/
│   ├── api/
│   │   ├── import_service.py      # FastAPI 导入服务（8000）
│   │   └── query_service.py       # FastAPI 查询服务（8001，含 SSE）
│   └── page/
│       ├── import.html            # 导入页面（由导入服务 /import.html 返回）
│       └── chat.html              # 问答页面（由查询服务 /chat.html 返回）
├── utils/
│   ├── embedding_utils.py         # BGE-M3 向量化封装（e、f 共用）
│   ├── milvus_utils.py            # Milvus 客户端单例、字符串转义
│   ├── llm_utils.py               # LLM 客户端封装
│   ├── minio_utils.py             # MinIO 客户端封装
│   ├── mongo_history_utils.py     # MongoDB 对话历史读写
│   ├── reranker_http_utils.py     # DashScope TextReRank 调用封装
│   ├── sse_utils.py               # 查询流式输出的 SSE 队列与生成器
│   └── task_utils.py              # 导入/查询任务状态跟踪（供前端轮询）
├── tool/
│   ├── download_bgem3.py          # 用 ModelScope 下载 BGE-M3 到本地
│   └── logger.py                  # 日志工具
├── test/                          # 各节点的单节点调试脚本（非自动化测试套件）
└── .env.example                   # 环境变量模板（复制为 .env 后填写）
```

---

## 技术栈

| 类别 | 选型 |
|---|---|
| 语言 / 运行时 | Python 3.11 |
| 工作流编排 | LangGraph（`StateGraph`、条件边、并行分支、流式 `stream`） |
| LLM 接入 | LangChain（`langchain-core` / `langchain-openai`），经 DashScope 的 OpenAI 兼容接口调用 |
| 模型 | 对话/识别 `qwen-flash`、视觉 `qwen3-vl-flash`（均可在 `.env` 更换）、重排 DashScope TextReRank |
| 向量化 | 本地 BGE-M3（`FlagEmbedding` / `pymilvus[model]`，默认 `cuda:0` + FP16，同时产出稠密与稀疏向量） |
| PDF 解析 | MinerU 云端 API（批量上传 / 轮询结果 / ZIP 下载） |
| 向量数据库 | Milvus，集合 `kb_chunks`（切片）与 `kb_item_names`（商品名），余弦相似度 |
| 对象存储 | MinIO，桶 `knowledge-base`（存 MD 图片与原始 PDF） |
| 文档数据库 | MongoDB，库 `kb001`（存多轮对话历史） |
| Web 服务 | FastAPI + Uvicorn，流式输出走 SSE（`text/event-stream`） |
| 联网搜索 | 阿里云百炼 MCP WebSearch（SSE 协议） |

---

## 快速开始

### 1. 准备外部服务

本地需先跑起来三个服务（地址以 `.env` 为准）：Milvus（默认 `http://localhost:19530`）、MongoDB（默认 `mongodb://localhost:27017`）、MinIO（默认 `localhost:9000`，并建好桶 `knowledge-base`）。

### 2. 建环境并装依赖

```bash
conda create -n kb311 python=3.11
conda activate kb311
uv sync          # 或 pip install .

uv add python-dotenv    # 加载 .env 环境变量文件，管理密钥、配置等敏感信息
uv add numpy            # 科学计算核心库，提供高性能数组操作、线性代数等功能
uv add langgraph        # 基于LangChain的工作流框架，用于构建多智能体/状态管理的LLM应用
uv add grandalf         # 图布局与可视化库，支持图的绘制、路径计算等
uv add fastapi          # 高性能异步Web框架，用于快速构建API接口（支持自动生成文档）
uv add minio            # MinIO对象存储的Python客户端，用于操作S3兼容的存储服务
uv add langchain-openai # LangChain对接OpenAI API的专用模块（含GPT、Embeddings等）
uv add langchain        # LLM应用开发框架，整合各类大模型、工具、数据源
uv add langchain-text-splitters # LangChain的文本分割模块，用于切分长文本适配LLM上下文
uv add pymongo          # MongoDB数据库的Python驱动，用于连接和操作MongoDB
uv add colorlog         # 彩色日志输出库，让终端日志带颜色区分，提升调试与查看效率


pip install python-dotenv    # 加载 .env 环境变量文件，管理密钥、配置等敏感信息
pip install numpy            # 科学计算核心库，提供高性能数组操作、线性代数等功能
pip install langgraph        # 基于LangChain的工作流框架，用于构建多智能体/状态管理的LLM应用
pip install grandalf         # 图布局与可视化库，支持图的绘制、路径计算等
pip install fastapi          # 高性能异步Web框架，用于快速构建API接口（支持自动生成文档）
pip install minio            # MinIO对象存储的Python客户端，用于操作S3兼容的存储服务
pip install langchain-openai # LangChain对接OpenAI API的专用模块（含GPT、Embeddings等）
pip install langchain        # LLM应用开发框架，整合各类大模型、工具、数据源
pip install langchain-text-splitters # LangChain的文本分割模块，用于切分长文本适配LLM上下文
pip install pymongo          # MongoDB数据库的Python驱动，用于连接和操作MongoDB
pip install colorlog         # 彩色日志输出库，让终端日志带颜色区分，提升调试与查看效率

一键安装:
pip install --upgrade pip uv; pip install python-dotenv numpy langgraph grandalf fastapi minio langchain-openai langchain langchain-text-splitters pymongo colorlog "pymilvus[model]" uvicorn requests dashscope openai-agents "mcp<2,>=1.19.0" sympy modelscope; uv pip install -U "mineru[all]"
```



下载 BGE-M3 模型到本地：

```bash
python tool/download_bgem3.py
```

### 3. 配置 .env

```bash
cp .env.example .env
```

需要填写的主要项（字段名与 `.env.example` 一致，此处不列任何真实值）：

| 配置 | 字段 |
|---|---|
| MinerU | `MINERU_API_TOKEN`、`MINERU_BASE_URL` |
| LLM（DashScope 兼容接口） | `OPENAI_API_KEY`、`OPENAI_API_BASE`、`LLM_DEFAULT_MODEL`、`VL_MODEL`、`ITEM_MODEL`、`LLM_DEFAULT_TEMPERATURE` |
| BGE-M3 | `BGE_M3_PATH`、`BGE_M3`、`BGE_DEVICE`、`BGE_FP16` |
| Milvus | `MILVUS_URL`、`CHUNKS_COLLECTION`、`ITEM_NAME_COLLECTION`、`MILVUS_METRIC_TYPE`、`MILVUS_MIN_COSINE_SCORE` |
| MongoDB | `MONGO_URL`、`MONGO_DB_NAME` |
| MinIO | `MINIO_ENDPOINT`、`MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY`、`MINIO_BUCKET_NAME` |
| 文件目录 | `MD_ROOT_DIR`（临时文件）、`DATA_BASE_ROOT_DIR`（导入文件落盘根目录，导入服务必需） |
| MCP 联网搜索 | `MCP_DASHSCOPE_BASE_URL`、`DASHSCOPE_API_KEY` |

### 4. 直接跑流水线（不经 Web）

```python
# 导入一篇 PDF
from processor.import_processor.main_graph import KBImportWorkflow

workflow = KBImportWorkflow()
result = workflow.run({"import_file_path": r"E:\docs\产品手册.pdf"}, stream=False)
```

```python
# 提一个问题
from processor.query_processor.main_graph import KBQueryWorkflow

workflow = KBQueryWorkflow()
for event in workflow.run(
    {"original_query": "华为擎云 B530 怎么安装？", "session_id": "123", "is_stream": True},
    stream=True,
):
    print(event)
```

两个 `main_graph.py` 的 `__main__` 里都带了可直接运行的示例，但示例中的文件路径是作者本机路径，运行前先改成你自己的。

### 5. 起 Web 服务

```bash
python web/api/import_service.py   # 导入服务，监听 0.0.0.0:8000
python web/api/query_service.py    # 查询服务，监听 0.0.0.0:8001
```

两个进程分开起，互不包含。

---

## 接口一览

### 导入服务（8000）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/upload` | 多文件上传（表单字段 `files`）。每个文件生成一个 `task_id`，按 `日期/task_id/` 落盘到 `DATA_BASE_ROOT_DIR`、原文件同步存入 MinIO，随后以后台任务跑导入流水线；返回 `task_ids` 列表 |
| GET | `/status/{task_id}` | 查任务进度：`status`（processing / completed / failed）+ 已完成节点列表 `done_list` + 运行中列表 `running_list`，供前端轮询 |
| GET | `/import.html` | 返回导入页面 `web/page/import.html`（文件缺失时返回 404） |

### 查询服务（8001）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/query` | 请求体 `{query, session_id, is_stream}`。`is_stream=false` 时同步跑完并在响应里直接返回 `answer`；`true` 时先返回「任务已开始」，答案改走下面的 SSE 通道 |
| GET | `/stream/{session_id}` | SSE 长连接，按节点进度与答案片段持续推送（`text/event-stream`） |
| GET | `/history/{session_id}` | 取该会话最近 3 条对话记录（来自 MongoDB），含改写后的问题与识别到的商品名 |
| GET | `/chat.html` | 返回问答页面 `web/page/chat.html`（文件缺失时返回 404） |

---

## 一条数据的完整旅程

**导入一篇产品手册：**

```
PDF ──b/MinerU──▶ Markdown ──c/VL 摘要 + MinIO──▶ 带图 Markdown
    ──d/按标题切片──▶ chunks ──e/LLM 识别商品名──▶ 每片带 item_name
    ──f/BGE-M3──▶ 每片带稠密+稀疏向量 ──g──▶ Milvus kb_chunks
                              └──e 同时把商品名向量存入 kb_item_names
```

**回答一个问题：**

```
问题 ──a/对齐商品名──▶ 确认不到：短路到 g 直接输出追问
                     └▶ 确认到：b 普通检索 ┐
                                   c HyDE 检索 ┼─并行─▶ e/RRF 融合
                                   d 联网搜索 ┘            │
                                              f/TextReRank + 断崖截断
                                                           │
                                              g/组装提示词 → LLM 生成 → 写 Mongo 历史
```

---