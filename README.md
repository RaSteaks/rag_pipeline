# RAG Pipeline

> 本地 RAG（检索增强生成）知识库系统，与 OpenClaw memory_search 互补。

---

## 目录

- [架构](#架构)
  - [检索流程](#检索流程)
  - [增量更新](#增量更新)
- [快速开始](#快速开始)
  - [前置条件](#前置条件)
  - [安装](#安装)
  - [启动服务](#启动服务)
  - [使用 CLI](#使用-cli)
  - [API 端点](#api-端点)
  - [Web 控制台](#web-控制台)
- [配置](#配置)
  - [知识源权重说明](#知识源权重说明)
- [认证](#认证)
- [文件说明](#文件说明)
- [视觉索引机制](#视觉索引机制-vision-indexing)
- [降级机制](#降级机制)
- [技术栈](#技术栈)

---

## 架构

```text
GPU :8080  → Embedding 模型 (llama.cpp, 向量化)
CPU :8081  → Reranker 模型 (llama.cpp, 精排)
CPU :8900  → FastAPI (ChromaDB + BM25 + RRF + Reranker + Diversity Filter)
```

> **显存 ≤ 8GB 时**：Embedding 模型部署在 GPU，Reranker 模型必须部署在 CPU（`-ngl 0`），
> 否则会 OOM。显存充裕时可同时部署在 GPU。

### 检索流程

```text
用户查询
    ↓
向量检索 Top-30 + BM25 检索 Top-30
    ↓
RRF 倒数秩融合 → 去重截断 Top-20
    ↓
Reranker 精排 (CPU, /v1/rerank)
    ↓ Reranker 不可用时降级为 RRF
文档多样性过滤 (max_chunks_per_doc)
    ↓
默认返回 Top-5（可通过 `top_k` 覆盖）
```

### 增量更新

- **文件变更**：文件 SHA256 hash 变更 → 删除旧 chunks → 重建该文件 chunks
- **文件删除**：同步删除 ChromaDB 和 BM25 中对应条目
- **实时监听**：watchdog 实时监听知识源目录变更

---

## 快速开始

### 前置条件

- Python 3.10+ 和 uv
- llama.cpp（已编译，包含 embedding 和 reranker 支持）
- Embedding 模型（gguf 格式）
- Reranker 模型（gguf 格式）

### 安装

```bash
cd /path/to/rag_pipeline
uv venv
uv pip install -e .
```

### 启动服务

按顺序启动以下三个服务：

**1. Embedding 服务**

```powershell
llama-server.exe -m /path/to/embedding-model.gguf `
  --host 127.0.0.1 --port 8080 `
  --embedding --pooling last -ngl 32 -t 8
```

**2. Reranker 服务**（必须带 `--rerank` 参数）

```powershell
llama-server.exe -m /path/to/reranker-model.gguf `
  --host 127.0.0.1 --port 8081 `
  --pooling rank --rerank `
  -ngl 0 -t 8
```

**3. RAG API 服务**

```bash
python rag_service.py
```

> 首次启动会自动执行一次 `full_sync`（在没有 manifest 缓存时，效果等同全量索引）。

### 使用 CLI

```bash
# 搜索
python cli.py search "查询内容"

# 指定返回数量和 debug 模式
python cli.py search "查询内容" --top-k 5 --debug

# 增量同步（检测文件变更）
python cli.py sync

# 全量重建
python cli.py sync --rebuild

# 按知识源重建
python cli.py sync --source <source_name>

# 查看统计
python cli.py stats
```

**检索历史查询**

```bash
# 列出最近 20 条
python cli.py history --limit 20

# 按关键字过滤
python cli.py history --keyword "Embedding" --limit 50

# 查看某条详情（含完整 payload）
python cli.py history --id 3
```

**认证 Token 管理（供智能体/脚本自动配置）**

```bash
# 生成并写入 auth.api_token（输出含可直接使用的 curl/python 示例）
python cli.py gen-token

# 读取已存在的 token，不重新生成
python cli.py gen-token --show

# 强制重新生成（旧 token 在服务重载后失效）
python cli.py gen-token --force

# 让运行中的服务热重载 config.yaml（加载新 token）
python cli.py reload-config
```

> 详见 [认证 → API Token 自动配置](#2-api-token服务间调用推荐-openclaw-使用)。

### API 端点

#### 检索与同步

| 方法   | 路径                | 说明                                                         |
|--------|---------------------|--------------------------------------------------------------|
| POST   | `/search`           | 搜索知识库，参数：`query`, `top_k`, `debug`；结果自动写入检索历史 |
| POST   | `/sync`             | 同步索引，参数：`source_name`, `rebuild`                     |
| POST   | `/reload-config`    | 重载配置文件                                                 |

#### 状态与监控

| 方法   | 路径                | 说明                                                         |
|--------|---------------------|--------------------------------------------------------------|
| GET    | `/stats`            | 索引统计信息                                                 |
| GET    | `/health`           | 健康检查                                                     |
| GET    | `/status`           | 运行时状态（Embedding/Reranker/BM25/Watcher，含 `history_count`） |
| GET    | `/logs`             | 最近服务日志（支持 `limit`、`min_level`）                    |

#### 检索历史

| 方法   | 路径                | 说明                                                         |
|--------|---------------------|--------------------------------------------------------------|
| GET    | `/history`          | 检索历史列表（支持 `limit`、`offset`、`keyword` 分页与过滤） |
| GET    | `/history/{id}`     | 单条检索历史详情（含完整结果 payload）                       |
| DELETE | `/history/{id}`     | 删除指定检索历史记录                                         |
| DELETE | `/history`          | 清空全部检索历史                                             |

#### 配置管理

| 方法 | 路径                   | 说明                                        |
|------|------------------------|---------------------------------------------|
| GET  | `/config/editor`       | 获取配置原文与结构化内容（UI 编辑用）       |
| POST | `/config/save-quick`   | 快速保存模型名与知识源路径并重载            |
| POST | `/config/save-text`    | 保存 `config.yaml` 原文并重载               |

#### Web 控制台

| 方法 | 路径             | 说明                                                |
|------|------------------|-----------------------------------------------------|
| GET  | `/`              | 跳转到默认页面 `/view/status`                       |
| GET  | `/view/{page}`   | 渲染指定管控台页面（status/sources/search/history/config/result/logs） |

### Web 控制台

启动 `python rag_service.py` 后，浏览器访问：

```text
http://127.0.0.1:8900/        # 自动跳转到 /view/status
```

控制台采用多页架构，每个功能为独立页面（路由 `/view/<page>`）：

| 页面     | 路径              | 说明                                                         |
|----------|-------------------|--------------------------------------------------------------|
| 系统状态 | `/view/status`    | API / Embedding / Reranker 在线状态、Chroma/BM25/watchdog 指标 |
| 知识源   | `/view/sources`   | 知识源目录、权重、文件类型展示，按知识源重建                 |
| 搜索测试 | `/view/search`    | 调用 `/search` 实测检索结果与 debug 元数据                   |
| 检索历史 | `/view/history`   | 按关键字过滤、分页浏览每次 `/search` 调用，查看命中片段与原始 JSON，单条删除与一键清空 |
| 配置编辑 | `/view/config`    | 快速修改模型名/知识源路径/访问控制，编辑并保存 `config.yaml` 原文 |
| 操作结果 | `/view/result`    | 最近一次同步/重建/重载/关闭操作的返回详情                     |
| 服务日志 | `/view/logs`      | 实时服务日志，按级别过滤，自动滚动                           |

顶栏的全局按钮（增量同步、全量重建、重载配置、关闭/重启服务、刷新）在所有页面可用，操作结果通过 Toast 即时提示并写入"操作结果"页。

**前端文件结构**

- `templates/base.html`：共享布局（侧边栏、顶栏、登录屏、关机弹窗、Toast）
- `templates/<page>.html`：各功能页面模板（继承 `base.html`）
- `static/dashboard.css`：全局样式
- `static/common.js`：共享逻辑（鉴权、API 调用、顶栏全局操作、状态轮询、操作结果持久化）
- `static/page_<name>.js`：各页面专属逻辑（按需加载，互不依赖）

---

## 配置

编辑 `config.yaml`（参考 `config.example.yaml`）。
若 `config.yaml` 不存在，可在控制台的"配置编辑"区域保存一次配置原文，系统会自动创建该文件。

| 配置项               | 说明                                   | 改后需重建？ |
|----------------------|----------------------------------------|:------------:|
| `knowledge_sources`  | 知识源目录、权重、文件类型             | ✅ 是        |
| `chunking`           | 分块大小、重叠、最小 chunk             | ✅ 是        |
| `exclude`            | 排除规则（`dirs` / `files`）           | ✅ 是        |
| `image_description`  | PDF 图片描述开关与后端参数             | ✅ 建议重建  |
| `indexes`            | Chroma/BM25/manifest/检索历史路径      | ❌ 重启即可  |
| `retrieval`          | Top-K 值、RRF 参数                     | ❌ 重启即可  |
| `reranker`           | 端点、超时、候选数                     | ❌ 重启即可  |
| `embedding`          | 端点、模型名、批大小                   | ❌ 重启即可  |
| `watchdog`           | 文件监听开关与防抖时间                 | ❌ 重启即可  |

> 检索历史默认存储在 `indexes.history_path`（默认 `rag_history.db`），已加入 `.gitignore`。
> 若自定义该文件名/路径，请同步在 `.gitignore` 中补充对应条目，避免提交运行时数据。

### 知识源权重说明

- `weight: 1.15` → **高优先级**知识源，检索时 RR 分数乘以权重
- `weight: 0.9` → **低优先级**知识源（如日常笔记），降低噪音干扰

---

## 认证

RAG Pipeline 支持两种互不冲突的认证方式，可单独或组合启用：

### 1. 会话登录（浏览器管控台）

在 `config.yaml` 配置或通过管控台「配置编辑 → 访问控制」设置：

```yaml
auth:
  enabled: true
  username: "admin"
  password_hash: "pbkdf2_sha256$..."   # 用管控台设置密码后自动生成
```

- 浏览器访问 `/view/*` 会显示登录屏，登录后下发 HMAC 签名的 `rag_session` cookie（默认 24h）
- 仅作用于浏览器会话；API 客户端无 cookie 时会被拦截（401）

### 2. API Token（服务间调用，推荐 OpenClaw 使用）

为机器到机器调用提供静态 Bearer Token，无需登录流程。

#### 自动配置（推荐，供智能体/脚本执行）

CLI 提供 `gen-token` 子命令，可自动生成 token 并写入 `config.yaml`，**无需人工编辑配置文件**：

```bash
# 步骤 1 · 生成并写入 token（仅执行一次）
python cli.py gen-token
# 输出：
# {
#   "action": "generated",
#   "token": "k7vX...随机43字符",
#   "config_path": "/path/to/config.yaml",
#   "next_step": "Restart the RAG service or run `python cli.py reload-config`...",
#   "example": {
#     "curl": "curl -X POST http://127.0.0.1:8900/search -H \"Authorization: Bearer k7vX...\" ...",
#     "python": "import requests\nresp = requests.post(...)",
#     "header": {"Authorization": "Bearer k7vX..."}
#   }
# }

# 步骤 2 · 让运行中的服务加载新 token（二选一）
python cli.py reload-config       # 服务运行中：热重载
python rag_service.py             # 服务未启动：直接启动

# 步骤 3 · 用返回的 token 调用 /search
#          （把 example.header 放进请求头即可）
```

其它 `gen-token` 选项：

```bash
python cli.py gen-token --show    # 只读取已存在的 token，不重新生成
python cli.py gen-token --force   # 强制重新生成（旧 token 在服务重载后立即失效）
```

> 智能体可在读取 `cli.py` 顶部 docstring 或 `rag_service.py` 认证模块的注释块后，直接按上述步骤执行，全程无需人工介入。

#### 手动配置（可选）

也可手动编辑 `config.yaml`：

```yaml
auth:
  api_token: "随机长字符串"
```

生成随机串：`python -c "import secrets; print(secrets.token_urlsafe(32))"`

#### 调用方式

请求头携带：

```http
POST /search
Authorization: Bearer <api_token>
Content-Type: application/json

{"query": "查询内容", "top_k": 5}
```

**OpenClaw 集成示例（Python）**

```python
import requests
resp = requests.post(
    "http://127.0.0.1:8900/search",
    headers={"Authorization": "Bearer <api_token>"},
    json={"query": "查询内容", "top_k": 5},
    timeout=60,
)
```

**行为说明**

| 认证配置 | API 访问 | 浏览器访问 |
|----------|----------|------------|
| `enabled=false` 且 `api_token=""` | 全部开放 | 全部开放 |
| `enabled=true` 且 `api_token=""` | 需登录 cookie | 需登录 |
| `enabled=false` 且 `api_token` 已设 | 需 Bearer token | 登录屏禁用登录（建议同时设密码） |
| `enabled=true` 且 `api_token` 已设 | cookie 或 token 任一 | 需登录 |

- Bearer token 与会话登录可同时启用，互不影响
- token 校验使用 `hmac.compare_digest` 常数时间比较，防时序攻击
- 历史记录中的 `username` 字段：会话登录记录登录用户名，token 调用记录 `auth.username`（默认 `admin`）

> 安全建议：token 等同于密码，请勿提交到 git。`config.yaml` 已在 `.gitignore` 中。若服务绑定 `0.0.0.0` 暴露网络，强烈建议同时启用登录认证并设置 token。

---

## 文件说明

### 核心模块

| 文件               | 说明                                                                |
|--------------------|---------------------------------------------------------------------|
| `config.py`        | Pydantic 配置模型 + YAML 加载/热重载                                |
| `config.yaml`      | 生产配置（不入库）                                                  |
| `config.example.yaml` | 配置模板                                                         |
| `parsers.py`       | 文档解析器，支持 MD/PDF/DOCX/HTML/IPynb/TXT/PY/JSON/YAML            |
| `chunker.py`       | 语义分块器，按 markdown 标题递归切分，含截断保护                    |
| `vector_store.py`  | ChromaDB 存储 + Embedding 向量化，分批容错（单条失败时跳过）        |
| `reranker.py`      | Reranker 客户端，调用 llama.cpp `/v1/rerank` 端点，超时降级到 RRF   |
| `retriever.py`     | 混合检索：向量 + BM25 → RRF 融合 → Reranker 精排 → 多样性过滤      |
| `history_store.py` | SQLite 检索历史存储（WAL 模式，便携单文件，降级安全）               |
| `image_describer.py` | PDF 页面渲染 + 视觉模型描述（InternVL2.5-4B），按需调用，非常驻    |
| `ingest.py`        | 增量索引（SHA256 + manifest + watchdog）+ 全量重建 + 按源重建 + 图片描述 |
| `rag_service.py`   | FastAPI 主服务 + `/status` 状态接口 + Dashboard 模板渲染            |
| `cli.py`           | CLI 工具（search / sync / stats / history / gen-token / reload-config），Windows UTF-8 兼容 |

### 前端资源

| 文件                       | 说明                                                          |
|----------------------------|---------------------------------------------------------------|
| `templates/base.html`      | 共享布局（侧边栏、顶栏、登录屏、关机弹窗、Toast）             |
| `templates/status.html`    | 系统状态页                                                    |
| `templates/sources.html`   | 知识源管理页                                                  |
| `templates/search.html`    | 检索测试页                                                    |
| `templates/history.html`   | 检索历史页（含详情弹窗）                                      |
| `templates/config.html`    | 配置编辑页                                                    |
| `templates/result.html`    | 操作结果页                                                    |
| `templates/logs.html`      | 服务日志页                                                    |
| `static/dashboard.css`     | 全局样式                                                      |
| `static/common.js`         | 共享逻辑（鉴权、API、顶栏全局操作、状态轮询、结果持久化）    |
| `static/page_*.js`         | 各页面专属逻辑（sources/search/history/config/result/logs）  |

---

## 视觉索引机制 (Vision Indexing)

本系统具备深度的"多模态理解"能力，允许将 PDF 中的非文本信息（如流程图、实验数据表、照片及扫描文本）转化为可搜索的文字索引。

### 工作流程

1. **渲染 (Rendering)**：系统使用 PyMuPDF 将 PDF 页面渲染为高清 PNG 图像（默认 150 DPI），存放在配置的 `output_path` 中。
2. **描述 (Description)**：图像被发送至视觉模型（如 InternVL2.5-4B）。模型根据预设的 `prompt` 对图片内容进行深度解析：
   - 识别图表标题、坐标轴及趋势。
   - 提取图片内嵌入的文字。
   - 总结示意图的含义。
3. **索引 (Indexing)**：生成的描述文本被封装为一个特殊的 Chunk，带有 `is_image_description: true` 标记和原文关联元数据。
4. **回溯 (Traceability)**：每个搜索结果均包含 **Source PDF 路径** 和 **具体页码**。

### 启用与配置

在 `config.yaml` 中根据需求配置后端：

```yaml
image_description:
  enabled: true                    # 设为 true 开启
  backend: "server"                # 可选: local / server / api
  model_path: ".../models/..."     # GGUF 模型路径
  output_path: ".../rag/images"    # 图片渲染存放根目录
  dpi: 150                         # 渲染清晰度
  max_pages_per_pdf: 50            # 安全限制，防止大 PDF 耗时过久
```

---

## 降级机制

- **Embedding 不可用** → 向量检索失败，RAG API 启动时警告，搜索返回空结果
- **Reranker 不可用 / 超时** → 自动降级为 RRF 融合结果，日志输出 WARN
- **ChromaDB 损坏** → 需手动 `python cli.py sync --rebuild` 全量重建

---

## 技术栈

| 层级         | 组件                                | 说明                                              |
|--------------|-------------------------------------|---------------------------------------------------|
| **推理引擎** | llama.cpp                           | Embedding 和 Reranker 模型服务                    |
| **向量数据库** | ChromaDB                          | 嵌入式持久化存储，HNSW 索引，cosine 距离          |
| **关键词检索** | jieba + rank_bm25                 | 中文分词 + BM25Okapi 算法                         |
| **融合排序** | RRF (Reciprocal Rank Fusion)       | k=60，向量与 BM25 倒数秩融合                      |
| **精排模型** | Reranker (llama.cpp `/v1/rerank`)  | Cross-Encoder 精排，CPU 推理                      |
| **文档解析** | PyMuPDF / python-docx / BeautifulSoup | PDF / DOCX / HTML 多格式解析                   |
| **分块策略** | Markdown 标题递归切分              | 按标题层级分割，超大段落按空行再分                |
| **增量更新** | SHA256 + manifest + watchdog       | 文件哈希比对，watchdog 实时监听，防抖 2-10s       |
| **API 框架** | FastAPI + uvicorn                  | REST API，异步处理                                |
| **页面模板** | Jinja2 + StaticFiles               | Dashboard 模板渲染与静态资源托管                  |
| **配置管理** | Pydantic + YAML                    | 类型校验，热重载，不含硬编码                      |
| **历史存储** | SQLite (WAL)                       | 检索历史持久化，后台写入线程，降级安全            |
| **CLI**      | argparse                           | search / sync / stats / history 子命令            |
| **Python**   | 3.10+                              | uv 管理虚拟环境和依赖                             |
