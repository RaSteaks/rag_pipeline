# 知识库重构：接口与行为约定

前后端共同遵守的约定。后端负责所有 `.py`、`pyproject.toml`、`config.example.yaml`、`.gitignore`、`README.md`、`tests/`；前端负责 `templates/`、`static/`。改动本约定需同时通知两端。

## 1. 总体决定

- 运行平台：Windows 与 macOS，Python 3.10+，不要求 Node。
- 模型由服务通过 llama.cpp 的 `llama-server` 自动加载，用户不需要提前启动。
- 知识点 = 文档章节。不使用大模型改写内容。
- 新文件直接入库。源文件删除后索引保留 3 天，期间仍可检索和阅读，并明确标注已删除，到期清理。
- 代码更新跟踪当前分支的 Git 上游，未配置时检查 `origin` 上的同名分支。仅由管理员手动触发，更新后自动重启并检查模型加载，失败回滚。
- 管理功能始终需要管理员账户密码。
- 以 `main` 为基线重构：后端整理为 `rag/` 包，根目录只保留启动入口。`origin/feat/security-headers-and-xss-hardening` 分支仅供参考，不直接合入，也不要求兼容它的接口和配置。
- 旧接口 `/search` `/sync` `/status` `/stats` `/health` 的请求和响应保持兼容，只允许增加字段。
- `/search` 仅对实际经过重排的结果返回 `rerank_score`。指定来源的 `/sync` 在运行期间由 `/status` 和并发同步请求的 busy 响应区分 `sync_source:名称` 和 `rebuild:名称`。

## 2. 页面路由

| 路由 | 模板 | 说明 |
|---|---|---|
| `/`、`/library`、`/read/{doc_id}` | `reader.html` | 前端自行按 URL 渲染 |
| `/manager`、`/manager/{section}` | `manager.html` | 仅外壳，不含敏感数据；数据接口负责鉴权 |
| `/login` | `login.html` | 登录及首次设置，`?next=` 只接受站内路径 |

文中的页面和 API 路径相对于服务根地址。挂载在 `https://kb.example.com:8901/rag` 时，管理页面为 `/rag/manager/models`，对应接口为 `/rag/api/v1/manager/models`。模板按请求提供 `base_path`、`asset('app/…')` 和 `asset_version`。静态资源、文档内链接、图片、下载和 `/api/v1/context` 的 `evidence[].url` 都带当前挂载前缀。登录参数 `next` 应包含此前缀，跨站、越出挂载路径或含父目录段的跳转返回 422。
CSP：`default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'`。前端不使用内联脚本、内联样式或第三方域名。`/static` 响应带 `Cache-Control: no-cache`（配合 ETag 校验），保证更新代码后不会混用新旧脚本。

## 3. 通用规则

- 新接口统一前缀 `/api/v1`，时间为 Unix 秒（浮点），路径为服务器本地路径字符串。
- 成功直接返回对象。失败使用恰当的 HTTP 状态码，响应体为 `{"error":{"code":"snake_case","message":"给用户看的中文"}}`。
- 401 `login_required`（未登录或会话失效）、`wrong_password`（密码输错，会话仍有效）；403 `forbidden`；409 `conflict` 类；422 `invalid_request`；429 `too_many_attempts`（带 `Retry-After`）；503 `not_ready`。
- 列表接口支持 `limit`、`offset`，返回 `{"items":[],"total":0}`。
- 登录、首次设置和管理员会话的写请求必须带 `X-Requested-With: rag`。非 Bearer 身份的写请求如带 `Origin`，必须与服务识别的外部协议、主机及端口一致，默认端口归一化后比较。挂载前缀不属于 Origin。
- 耗时操作返回 202 `{"job_id":"..."}`，前端可订阅任务事件，或批量查询状态。

## 4. 访问控制

服务通过 `access.mode` 决定监听地址和访问权限。

- `local`（默认）只监听 `127.0.0.1`。本机可匿名使用阅读接口与 `/search`、`/sync`、`/status`、`/stats`。禁止通过代理发布此模式。
- `proxy` 只监听 `127.0.0.1`，供同机反向代理或隧道使用。额外信任回环地址转发的请求。
- `public` 监听 `0.0.0.0`，适用于跨机代理或局域网直连。

`proxy` 和 `public` 都要求已设置管理员密码。除健康检查、认证入口、静态资源、页面外壳和明确开放给访客的内容外，数据接口需要管理员会话或相应的令牌权限。切回 `local` 后，服务重启前仍执行外部访问的鉴权规则。

身份：

- 管理员会话 `rag_session` 有全部网页和管理权限。Cookie 设置 HttpOnly、SameSite=Lax，按外部协议决定 Secure。登录和退出使用相同的 Path，即挂载前缀或 `/`。
- Bearer `api_token`：阅读、检索、`/sync`、`/status`、`/stats`、`/reload-config`、`/shutdown`。不能访问 `/api/v1/manager/*`、`/config/*`、`/logs`。
- 专用 Agent 令牌通过 Bearer 传入，只能访问下方列出的授权接口和可选 MCP 端点。令牌的权限和文件夹范围取交集。
- 显式传入的 Bearer 优先于 Cookie。无效或已撤销的 Bearer 返回 401 `invalid_token`，即使请求同时带有有效会话、本机允许匿名访问或开启了访客模式。
- `/api/v1/manager/*` 在任何模式下都需要管理员会话。

登录按来源和全局限速，失败信息不区分用户名与密码。改密码后旧会话全部失效。首次设置需要一次性设置码，服务启动且无密码时生成，打印在本机控制台，也可用 `python cli.py setup-code` 查看。设置成功即作废。重置密码可用 `python cli.py set-password`。这两个命令仅支持本机配置。

只有创建或轮换令牌的成功响应会返回一次新令牌。其他接口和日志不得返回 `api_key`、`password_hash`、`session_secret`、`api_token` 明文；配置原文中以 `"********"` 代替，保存时遇到该占位符保留原值。

```
GET  /api/v1/auth/session   -> {authenticated, role:"admin"|"api"|"agent"|"anonymous", username|null,
                               permissions?:[string]（仅 agent 返回）,
                               setup_required, can_read, guest, access_mode:"local"|"proxy"|"public"}
POST /api/v1/auth/login     {username,password}               -> session 对象
POST /api/v1/auth/setup     {setup_code,username,password}    -> session 对象（密码至少 10 位）
POST /api/v1/auth/logout
```

### Agent 授权

| 权限 | 允许访问的接口 |
|---|---|
| 所有 Agent 令牌 | `GET /health`、`GET /api/v1/auth/session`、`GET /api/v1/library/home`，以及下方本令牌的任务状态查询和订阅。首页只返回已授权且已启用的文件夹、统计和索引状态，`recent` 为空。 |
| `knowledge.search` | `POST /api/v1/search` |
| `knowledge.context` | `POST /api/v1/context` |
| `knowledge.read` | `GET /api/v1/library/documents`、文档详情及 `/sections/{section_id}`。列表直接列出书中的文档，便于按 ID 读取。 |
| `knowledge.propose` | `POST /api/v1/agent/memories` 提交待审核提案，`GET /api/v1/agent/memories/{id}` 只查自己的提案。默认不授予。 |
| `knowledge.analyze` | 使用 `graph` 和 `global` 进行受限聚合和关系遍历。 |
| `knowledge.collaborate` | 加入管理员指定的工作区，读取和共享可见切片引用。 |
| `knowledge.audit` | 创建证据快照，追加本凭证的决策，查询受影响的任务。 |

以上三项都须同时拥有 `knowledge.context`。未授权的操作返回 403。范围外文档和章节返回 404，范围外的检索或列表为空。旧接口、管理、原文件、首页图谱、原始图片及诊断信息不在授权范围内。`debug` 无效。文件夹限制应用于各召回通道、重排、证据扩展和章节链接。停用文件夹时暂时不可见，移除则删除对应授权。权限变更无需重建索引。

可选的 `/mcp` 接收 Streamable HTTP 请求，仅接受专用 Agent 令牌。启用方法和工具表见 [MCP 接入](agent.md#连接-mcp)。使用静态 Bearer 凭证，不提供 OAuth 自动发现。带有 Origin 的请求必须与服务识别的外部源匹配。

专用令牌的业务请求可传 `X-RAG-Task-ID`，响应返回 `X-RAG-Call-ID`。超出每分钟或并发限额返回 429 `agent_rate_limit` 或 `agent_concurrency_limit`。计数按服务进程、令牌隔离，频率窗口为最近 60 秒。MCP 计入实际调用的 HTTP 业务接口，握手、工具发现、会话检查和健康检查除外。

```
POST /api/v1/agent/tasks/batch {ids:[string]} -> {total,items:[Task]}
GET  /api/v1/agent/tasks/events?ids=task1,task2 -> text/event-stream
Task = {task_id,state:"running"|"queued"|"idle",active,waiting,queries,model_calls,context_bytes,reason|null}
POST /api/v1/agent/memories {folder_id,title,content} -> 202 {id,state}
GET  /api/v1/agent/memories/{id} -> {id,state,doc_id|null,document_status|null}
```

任务状态键由专用令牌 ID 和 `X-RAG-Task-ID` 共同构成。批量查询与订阅一次最多 100 个 ID，返回时去重并忽略其他令牌、未知或过期的任务。每个令牌最多 2 条任务订阅，不占用普通业务并发槽。凭证变更后，在下一次变化或心跳检查时断开连接。此接口不暴露管理后台的任务或其他 Agent 的资料。

记忆仅允许提交到已授权、已启用且接收 Markdown 的文件夹。标题单行 1–48 字符，正文 1–16000 字符。同一令牌对同一文件夹提交相同标题与正文会返回已有提案。待审核最多 50 条，超限返回 429 `memory_queue_full`。只有管理员审核后才会发布源文件，`approved` 表示已批准，`document_status="ready"` 表示入库成功。撤销令牌或移除文件夹会级联删除关联提案记录，已发布的源文件按原文档规则处理。

### 反向代理

- 只有直接连接后端的代理命中 `access.trusted_proxies` 中的 IP 或 CIDR，或在 `proxy` 模式下来自回环地址时，才采信转发头。多级代理从最右侧向前检查地址，遇到首个不可信来源即停止。入口代理应覆盖客户端传来的转发头。
- 使用 `X-Forwarded-For`、`X-Forwarded-Proto`、`X-Forwarded-Host` 和 `X-Forwarded-Port`。外部 Host 已带端口时优先使用其中的端口。没有这四类头时，支持 `Forwarded` 的 `for`、`proto`、`host` 字段。无地址链时可用 `X-Real-IP`。子路径由 `X-Forwarded-Prefix` 指定，建议由代理剥离该前缀后再向后端转发。
- 可选 `access.proxy_url` 以固定的 HTTP(S) 站点根地址覆盖外部协议、主机、端口和挂载前缀，仅适用于可信且带转发头的请求。空字符串恢复自动识别。地址不得包含凭证、查询或片段。挂载路径用 `/` 分隔，只允许英文字母、数字、`.`、`_`、`~`、`-`，不接受空段、`.`、`..` 或百分号转义。无效的代理站点地址或路径前缀会触发 400。
- 示例和故障排查见 [反向代理部署与排错](reverse-proxy.md)。

### 访客模式

访客是 `proxy` 或 `public` 模式下、`access.public_read=true` 时没有登录也没有令牌的请求，`session.guest` 为 true。其他情况 `guest` 为 false。`local` 模式的匿名访问就是本机使用者，范围不变。管理员和接口令牌不受访客文件夹范围限制。

- 文件夹新增 `guest_access`（配置项 `knowledge_sources[].guest_access`，默认 `false`）。访客只能看到和搜索 `enabled` 且 `guest_access` 都为 true 的文件夹。升级后的旧配置没有此项，一律视为不开放，需要管理员逐个选择。
- 范围由服务端决定，请求参数不能扩大。未开放的文件夹、书、文档、章节、图片和原页，对访客的响应与不存在时完全一致：详情类 404，列表和搜索为空结果，不返回“无权查看”。
- 目录、数量、`total`、`totals`、网状图节点、`links` 及其共同术语、`topics`、相关章节、搜索各召回通道、上下文的相邻切片、父章节、链接和实体关系，都只在开放范围内计算或返回。正文中指向未开放文档的链接按“找不到目标”处理。
- 访客的 `debug` 不生效，不返回 `diagnostics`。
- 修改 `guest_access` 立即生效，已打开的会话和检索缓存不得继续返回旧范围。只改此项不触发扫描、重新解析或重建索引。

## 5. 阅读接口

```
DocSummary = {doc_id, title, format, folder:{id,name}, relative_path, pages|null, sections,
              added_at, updated_at, status:"ready"|"processing"|"failed"|"deleted",
              deleted_at|null, purge_at|null}

GET /api/v1/library/home
  -> {folders:[{id,name,documents,added_today,updated_at|null}], recent:[DocSummary](最多8),
      totals:{documents,sections,chunks}, index_ready}
GET /api/v1/library/graph                                首页网状图
  -> {folders:[{id,name,documents}], total,
      documents:[{doc_id,title,format,pages|null,added_at,status,purge_at|null,folder_id,sections,
                  slot|null, ring:[int]}](最近更新的2000份),
      books:[Book + {slot|null, pages:[Page]}],
      links:[[a,b,score,terms:[string]]], links_complete,
      topics:[{topic_id,folder_id,name,doc_ids:[string]}]}
GET /api/v1/library/documents?folder=&q=&sort=recent|title&limit=&offset=   -> 列表 DocSummary
GET /api/v1/library/documents/{doc_id}
  -> DocSummary + {has_page_images, has_original（仅登录用户可能为 true）,
      outline:[{section_id,title,level,parent_id|null,page_start|null,page_end|null,synthetic,
                size}]}      size 是本节连同全部下级章节的正文字符数
GET /api/v1/library/documents/{doc_id}/sections/{section_id}
  -> {section_id,title,path:[标题...],page_start,page_end,synthetic,
      blocks:[{block_id,type:"heading"|"paragraph"|"list"|"table"|"code"|"formula"|"image"|"quote",
               markdown,page|null,chunk_ids:[],row_pages?:[int],chunk_pages?:{chunk_id:页码}}],
      prev:{section_id,title}|null, next:{...}|null}
GET /api/v1/library/documents/{doc_id}/sections/{section_id}/related?limit=5
  -> {items:[{doc_id,doc_title,section_id,title,page_start|null}]}   不含同一章节；索引不可用时返回空
GET /api/v1/library/documents/{doc_id}/pages/{n}?width=   PNG，width 限制 200–2000
GET /api/v1/library/documents/{doc_id}/assets/{name}      解析出的图片。独立图片返回最长边不超过 2000 像素的 PNG 预览
GET /api/v1/library/documents/{doc_id}/original           原文件；仅登录用户；Content-Disposition: attachment

POST /api/v1/search {query, top_k=10(1–50), folder_id?, debug=false}
  -> {query,count,latency_ms,mode:"hybrid"|"keyword",reranked,notice|null,
      items:[{chunk_id,doc_id,section_id,doc_title,title,path:[...],folder:{id,name},format,
              page_start|null,snippet,highlights:[[start,end]],score,deleted,purge_at|null}]}
```

- `outline` 是先序扁平列表。没有标题的文档按内容生成 `synthetic:true` 章节，如"第 1–10 页"，不编造标题。
- 文档第一个标题之前的内容归入 `synthetic` 章节"开头"。
- `markdown` 中图片使用 `assets/{name}` 绝对站内地址；公式使用 `$...$` / `$$...$$`（Markdown 文件保留作者的写法，前端还识别 `\(...\)`、`\[...\]` 和写在 HTML 标签里的公式；章节 `title` 也可能带行内公式和加粗，由前端排版）；复杂表格允许受限 HTML（table/thead/tbody/tr/th/td/colspan/rowspan/br/sup/sub），前端会再次过滤。
- `highlights` 是 `snippet` 的 Unicode 码点偏移，不返回 HTML。`snippet` 为纯文本，不超过 240 字符，不带 Markdown 标记和标题前缀。
- `title` 是命中章节标题。向量模型不可用时降级为 `mode:"keyword"`，`notice` 说明原因。
- `/api/v1/search` 和 `/search` 省略 `folder_id` 或传 `null` 时搜索所有已启用文件夹。传入空字符串、不存在或已停用的文件夹 ID 时，关键词和向量检索均返回空结果。
- 源文件已删除时，解析内容仍可读，页面图片返回 404（已有缓存则正常返回）。
- PDF 源文件与已发布版本不一致时，原页接口返回 409。跨页表格的 `row_pages` 按渲染顺序记录含表头的各行页码，`chunk_pages` 按切片 ID 给出命中原页。

### 检索诊断与 Agent 上下文

将 `POST /api/v1/context` 注册为 `search_knowledge` 工具时，可使用 [HTTP 工具接入指南](agent.md) 中的 Python 调用方式或导出 JSON 声明。工具将原始响应的 `evidence` 整理为 `sources`，正文只保留在 `context` 中。

`/api/v1/search` 和 `/api/v1/context` 均接受可选的 `folder_ids`、`doc_ids`、`section_ids`、`exclude_doc_ids`（各最多 50 个）和 `exclude_chunk_ids`（最多 128 个）。ID 为 32 位小写十六进制字符串。包含条件取交集，再扣除排除项。显式空的包含列表匹配零条。过滤覆盖关键词与向量、标题命中、关联扩展和旧证据。

新版搜索、旧版 `/search` 和上下文接口支持 `debug=true`。响应增加 `diagnostics`，包含 `version`、`intent`、`subqueries`、`expansions`、`stages_ms`、各通道候选数 `candidates` 及命中项 `ranking`。每个命中提供 `chunk_id`、各路排名 `ranks`（从 1 开始）、`fusion`、`rerank`（未评分时为 null）、词项覆盖率 `coverage` 和精确命中项 `exact`。融合分数与重排分数使用不同量表，结果以返回顺序为准。并行阶段耗时会重叠。

原查询始终参与检索。规则识别比较、故障、步骤、导航、事实与概念问题，扩展查询来自子问题及配置的中英文别名。

- 正文 BM25、连续短语、双字组合、文档名和章节名与向量通道加权融合。未拆分为子问题且包含 2–8 个独立检索词的查询会增加 `joint` 通道，在各路截取前独立查找多词共现，使用本轮启用的别名。标识符同时检索完整形式和兼容旧索引的分词序列。
- 候选被同一文档占满时最多追加两轮召回，单路最多 1,000 条。已知范围内所有文档均已达到条数上限时提前结束。常规查询使用词项集合的 Jaccard 相似度抑制重复，保留精确标识符优先级与文档条数上限。超过 50 条的旧版批量查询跳过多样性计算。
- 扩展向量生成失败时保留原问题及成功的通道。长候选的各段都完成重排后才计入重排分数，未完整评分的候选保留融合顺序。响应的 `notice` 说明部分失败或回退原因。取消、权限变化和任务配额错误仍按错误响应处理。

```
POST /api/v1/context
  {query,folder_id?,top_k=5(1–20),max_tokens=4096(64–32768),neighbors=1(0–2),
   include_parent=true,follow_links=true,previous_chunk_ids?:[string],debug=false}
  -> {query,mode,reranked,notice|null,version,intent,latency_ms,diagnostics?,
      answerable,status:"sufficient"|"partial"|"insufficient",missing:[string],
      coverage:[{part,covered,citations:[int]}],unavailable_previous:int,
      context,budget:{limit,used,unit:"utf8_bytes",truncated},
      evidence:[{citation,doc_id,doc_title,file_name,book|null,folder:{id,name},
                 section_id,path:[],page_start|null,url,deleted,chunk_ids:[],content,
                 sources:[{chunk_id,page|null,block_ids:[],kind:"hit"|"parent"|"neighbor"|"link"|"relation"|"previous",
                           via|null,clipped}],
                 entities:[string],relations:[{subject,predicate,object,chunk_id}]}]}
```

- `previous_chunk_ids` 最多传入 128 个旧切片。去重后从本轮召回排除，再按本轮范围、版本和权限重读，与新结果合并。旧切片失效、不可见或版本不匹配时只计入 `unavailable_previous`。预算优先保留新命中，合并时优先沿用保留下来的旧证据顺序，每轮按当前结果统一编号。
- 在同一可见范围、文档和章节筛选下，单独改变排除的切片 ID 可以复用相同输入的查询向量和重排分数。每轮候选列表仍按完整过滤条件和当前发布版本隔离。
- `coverage` 只针对识别到的并列子问题，标记覆盖情况和当前引用编号。只是文本覆盖提示，不能用于保证事实成立。
- `top_k` 限制初始命中数。按预算补充同章节左右各 `neighbors` 个切片、直接父章节的首个切片及一跳关联。距离相同的邻段优先跟随排名靠前的命中。补充材料的 `via` 指向带出它的命中切片，预算未保留该命中时不单独引入其补充材料。相邻切片按原文顺序合并，最终证据数量可以与 `top_k` 不同。每个 `[编号]` 对应 `evidence[].citation`，通过 `sources` 找回具体切片、块和实际页码。
- `follow_links` 控制知识库内 Markdown 链接及明确实体关系的一跳扩展。关系从证据文字中的型号、缩写、术语及“支持”“采用”等直接描述提取。只读当前可见目录，不访问外部网址。设置 `folder_id` 时，关联材料也必须位于该文件夹内。读取期间索引切换或命中文档失效可返回 409，调用方可以重新检索。
- 预算只覆盖带编号的 `context`。Agent 的 `budget.limit` 取请求值与令牌 `context_bytes` 的较小值。每个 UTF-8 字节按一单位保守估算，`budget.used` 为实际字节数。预算不足时优先省略补充内容，首个命中过长时保留匹配附近的完整 Unicode 字符并标记 `clipped`。下游仍需按实际模型计入提示、输出预留和其他字段。
- `answerable` 表示已返回材料是否通过规则检查。没有可核实的内容时返回 `insufficient`，缺少必要实体、子问题信息或正文被截短时返回 `partial`。调用方应核对引用，在证据不足时继续检索或说明缺口。该接口不调用生成模型，也不保证事实成立。

### 证据与知识治理

`POST /api/v1/context` 的可选查询参数和使用场景见 [知识治理指南](knowledge.md)。授权范围始终先由服务端确定。项目、适用对象和日期参与事实核验，不能代替文档或文件夹的访问控制。

```
route = auto | keyword | hybrid | facts | memory | graph | global | media | live | skip
purpose = answer | configure | execute
context_mode = balanced | brief | research | audit
可选参数
  project_id,subject,properties[最多12],as_of,entity,hops(1–3),media_kind,similar_to,
  memory_kind,workspace_id,questions[最多6],check_counterexamples,window_tokens,reserved_tokens,snapshot
新增返回
  route,context_mode,condensed,analysis,research[],facts[],checks[],
  decision:{can_prefill,requires_approval,next},snapshot_id?,
  evidence[].source,evidence[].media,budget.token_limit,budget.tokens_used
```

`snapshot=true` 仅限管理员或具有审计权限的 Agent。保存快照与选择 `context_mode=audit` 相互独立。原始快照和重放只对管理员可见。工作区共享标记无审批效力。记忆提案扩展参数见 [审核与长期记忆](agent.md#审核与长期记忆)。

```
GET  /api/v1/agent/workspaces
GET  /api/v1/agent/workspaces/{id}
POST /api/v1/agent/workspaces/{id}/pins {chunk_ids:[1–32],state:lead|review|conflict|confirmed}
POST /api/v1/agent/snapshots/{id}/decision {outcome:answered|held|executed|failed,conclusion,model?}
GET  /api/v1/agent/changes
GET  /api/v1/agent/changes/events
```

### 网状图的规则

- 文档和书的 `added_at` 是首次入库时间（Unix 秒），更新内容时不变。图上的节点编号是独立文档的 `doc_id` 或书的 `book_id`。
- `links` 连接内容最接近的节点，每个节点最多 3 条，可以跨文件夹。前三项仍是两端的节点编号和相似度。第四项 `terms` 是两端都出现的共同术语，最多 3 个，每个不超过 16 个字符，保留原文写法和大小写。没有合适的词就给 `[]`。
  - 从标题、章节名和抽样正文中选词，优先型号、标准号、缩写和别名词典里的术语。同义写法只留一种，不用别名补出原文里没有的词。略过常用词和在可见节点中太常见的词，同类中区分度高的排在前面。
- `topics` 是各文件夹内的区域主题。`doc_ids` 列出成员的节点编号，`name` 取自能把这组和同文件夹其他节点区分开的词，优先标题和章节名。同一文件夹内不重名。
  - 文件夹里至少有 12 个能比较的节点才分组。每组至少展示 4 个成员，每个文件夹最多 8 组。只有内容相近、在螺旋上也连成一片的节点才归在一起。一个节点最多属于一组，也可以不归组。
  - 分组和名称保存在数据库里。已有成员更新内容时保留原来的组，新节点优先并入附近最相似的组。只剩 3 个成员的组暂不展示，仍保留原名。首次分组、管理员重新排列、未归组的可比较节点超过四分之一或有组不足 3 个成员时，才重新分组。
- 没有启用中的索引或向量还没读完时，`topics` 为 `[]`。`links_complete` 为 false 表示还在分批读取向量、提取术语或计算主题，稍后再取。显示多少条连线由前端决定。
- **一级章节**：没有上级的章节。如果只有一个且它有两个以上下级，那个标题就是文档名，改用它的下级。`ring` 是一级章节的 `size`，按原文顺序；不足 2 个或多于 24 个时为 `[]`。前端用 `outline` 按同一规则找出当前章节属于哪一段。
- `slot` 是文档在所属文件夹里的固定位置，从 0 开始的整数，同一文件夹内不重复，保存在数据库里。第 `s` 个位置的坐标为 `r=√(s+4)`、`θ=s×2.399963`（弧度），前端再换算成屏幕位置。
  - 位置一经分配就不变，新增、更新、改名、重建索引都不影响它。文档移到别的文件夹或被清理后，位置空出来可以再用。
  - 新文档占用离“同文件夹里最相似的文档”最近的空位；没有相似的，就用编号最小的空位。可用位置限制在 `ceil(文档数×1.25)+4` 个以内，避免越铺越散。
  - 首次安排时让相近的文档挨在一起，结果由内容决定，与请求顺序无关。
  - 新文档处理完并读到向量之前，`slot` 为 null，前端临时放在外圈。已经分配过的位置始终返回，更新文档时也不例外。没有启用中的索引，或者文档没有可比较的正文时，直接按编号最小的空位分配。
- `POST /api/v1/manager/graph/arrange -> {documents}` 按当前内容重新安排全部位置，下次读取网状图时重新分组，仅由管理员手动触发。

### 书：带外置目录的 Markdown 文本群

一本书是一个目录，里面有很多 Markdown 文件，章节顺序和名称写在单独的目录文件里（例如 `mkdocs.yml`）。在界面上它始终是**一个**条目，显示书名；章节只在打开这本书之后出现。每一章仍是一份独立的文档，有自己的 `doc_id`、解析缓存和切片，书只是它们之上的一层。

```
Book = {book_id, title, folder:{id,name}, whole_folder, relative_path, source|null,
        status:"ready"|"processing"|"failed", chapters, failed, sections,
        added_at, updated_at}
Page = {doc_id|null, title, kind:"index"|"chapter"|"extra", depth, status|null, sections, size}

GET /api/v1/library/books/{book_id}  -> Book + {pages:[Page]}
```

- `whole_folder` 为 true 表示这个文件夹本身就是这本书，界面用书名代替文件夹名。书也可以是文件夹里的一个子目录，一个文件夹可以有多本书，但一个文件只属于一本书。
- `title` 依次取：管理员改的名字、目录文件里的书名（`site_name`、`book.toml` 的 `title`、`book.json` 的 `title`）、首页的一级标题、目录名。始终返回全名，不截断。
- `source` 是目录文件名，按文件名排序得到的书为 null。`chapters` 只数 `kind:"chapter"`。`failed` 是失败的章数。只要有一章可读，`status` 就不是 `failed`。
- `pages` 是先序扁平列表，顺序和层级与目录文件一致，`depth` 从 0 开始。只有标题、没有文件的分组 `doc_id` 和 `status` 为 null。`index` 是书的首页，`extra` 是正文目录里有、但目录文件没列出的 Markdown，排在最后。`size` 是正文字符数。
- 章节标题取目录文件里写的名称，没写时取一级标题，再没有时取文件名。它同时是这份文档的 `title`。
- `book_id` 由所在位置决定，目录文件改动、章节增减、改书名都不变。

已有接口随之变化（只列出不同的地方）：

```
DocSummary += {book:{book_id,title}|null}
GET /library/home       folders:[{id,name,documents,books,book|null,added_today,updated_at|null}]
                        recent:[Entry]  totals += {books}
GET /library/graph      folders 同上（不含 added_today、updated_at）
                        documents 只含不属于任何书的文档
                        books:[Book + {slot|null, pages}]
                        links 的两端和 topics[].doc_ids 里的编号可以是 doc_id 或 book_id
GET /library/documents  items:[Entry]
GET /library/documents/{doc_id}/sections/{section_id}
                        prev、next += {doc_id, doc_title}，到一章的头尾时指向相邻章节
GET .../related         items += {book:{book_id,title}|null}
POST /search            items += {book:{book_id,title}|null}
Entry = DocSummary + {kind:"document"} | Book + {kind:"book", matches:[{doc_id,title}]}
```

- `folders[].documents` 只数不属于书的文档，`books` 是书的数量，`book` 在 `whole_folder` 时为 `{book_id,title,chapters}`，否则为 null。`totals.documents` 和 graph 的 `total` 同样只数不属于书的文档。
- `GET /library/documents` 把一本书合成一条，`total` 按条目计数。`q` 命中书名或任意一章的标题、路径时返回这本书，`matches` 给出命中的章节（最多 3 个），书名命中时可以为空。
- 书在图中占所在文件夹的一个 `slot`，章节不占。书与其他文档的 `links` 由各章向量的平均值计算，书内各章之间不返回 `links`。
- 切片前缀为“书名 / 章名 / 节的路径”，与章名相同的一级标题不重复。只改目录文件的顺序时不重新计算向量，只有前缀变了的章节需要重做。

识别规则：

- 支持 `mkdocs.yml` / `mkdocs.yaml`（`docs_dir`、`nav`，没有 `nav` 时按 MkDocs 的默认顺序）、`SUMMARY.md`（GitBook 与 mdBook，后者读取 `book.toml` 的 `src`）和 docsify 的 `_sidebar.md`。目录中至少能找到 2 个 Markdown 文件才算一本书。
- 书的目录里只收录正文目录下的 `.md`。README、构建脚本、导出的 PDF、插图等其他文件不进入知识库，数量在管理页显示。
- 文件夹的 `book_mode`：`auto`（默认，按上面的规则识别）、`book`（没有目录文件也把整个文件夹当作一本书，按自然顺序排列，`2-` 在 `10-` 前面）、`files`（不识别，逐个文件收录）。
- 书里没有正文的页面不算失败，也不出现在 `pages` 里。

### Markdown 里的图片和链接

对所有 `.md` 文档生效，不限于书：

- 引用本地图片时（`![]()` 和 `<img src>`），接口返回的 `markdown` 中地址改为 `/api/v1/library/documents/{doc_id}/media/{name}`。先相对文件所在目录查找，找不到再按 MkDocs 发布后的网址（`/章节名/` 下的相对路径）查找。只提供该文档实际引用、且位于所在文件夹内的图片。
- 指向知识库内其他 `.md` 的链接改为 `/read/{doc_id}`，有锚点且能对应到章节时加上 `?section={section_id}`。找不到目标时保持原样，由前端显示为普通文字。

## 6. 管理接口（前缀 `/api/v1/manager`）

### 概览
```
GET /retrieval -> {compute_backend:"c"|"python",counts,window,queries_per_second,stages_ms,query_vectors,candidate_ids,
                   rerank_scores,workers,process:{rss_bytes,cpu_percent}}
GET /overview -> {
  service:{version,commit|null,branch|null,started_at,supervised,platform},
  models:{embedding:ModelState, reranker:ModelState},
  index:{active_version|null,documents,chunks,building_job_id|null},
  jobs:{running,queued,failed}, watcher:{running,folders,activity:{folder,done,total,current}|null},
  update:{target|null,target_commit|null,ahead|null,behind|null,checked_at|null},
  alerts:[{level:"error"|"warning"|"info",code,message,section|null}]}
ModelState = {state:"not_selected"|"loading"|"ready"|"failed"|"stopped"|"disabled",
              model_id|null,name|null,runtime:"managed"|"external",error|null,profile:Profile|null}
```
- 最近一次检查发现旧版索引时，`alerts` 里有一条 `{level:"info",code:"legacy_index",message:"发现 N 处旧版索引文件，新版不再使用。",section:"indexes"}`。概览只读取缓存。
- `/retrieval` 限管理员。`compute_backend` 表示当前进程加载的计算核心。接口统计自进程启动以来的检索、重排、向量生成和复用次数。最近 512 次检索按实际执行阶段给出毫秒 P50、P95、P99。缓存提供 `hits`、`misses` 和 `entries`，模型提供并发上限、运行和排队数量及可读取的本地进程 RSS。没有记录查询原文，搜索历史仍由 `/history` 管理。
- `counts.context_sufficient`、`context_partial`、`context_insufficient` 分别统计生成的三类上下文，`context_truncated` 可与三者重叠。`refill_passes` 统计追加召回轮次，`expansion_failures`、`vector_fallbacks`、`rerank_failures` 统计扩展向量失败、向量检索失败回退、重排失败，包含补查。未出现的计数可按 0 处理。阶段耗时累计同一查询的召回轮次，`research` 为补查耗时，`packing` 和 `verification` 已包含在 `context` 中。

### 模型
```
Profile = {name,runtime,architecture|null,n_ctx_train|null,n_ctx|null,max_input_tokens,n_embd|null,
           n_params|null,size_bytes|null,quantization|null,pooling|null,latency_ms,
           n_layer?,is_moe?,n_expert?,n_expert_used?,parallel?,n_gpu_layers?,gpu_layer_limit?,n_cpu_moe?,
           gpu_layer_initial?,gpu_device?,gpu_device_used?,gpu_reserve_mb?,offloaded_layers?,offload_total?,
           checks:[{name,ok,detail}],detected_at}
GET  /models -> {llama_server:{configured_path,found,path|null,version|null}, directories:[],
                 items:[{model_id,name,path,size_bytes,role:"embedding"|"reranker"|"other",
                         architecture|null,quantization|null,n_ctx_train|null,n_embd|null,
                         n_layer|null,is_moe,n_expert|null,n_expert_used|null}],
                 embedding:ModelState, reranker:ModelState,
                 candidate:{model:ModelState,job_id|null}|null}
PUT  /models/settings {directories?:[], llama_server_path?:string}
GET  /models/placement?model_id=&gpu_device=&gpu_reserve_mb=1024&n_cpu_moe=0
  -> {status:"ready"|"cpu"|"unknown"|"missing",ram:{total_bytes,available_bytes},
      devices:[{id,name,total_bytes,available_bytes,shared}],
      plan:null|{model_id,device|null,reserve_mb,suggested_gpu_layers|null,
                 gpu_weight_bytes:[int],basis:"tensors"|"file"|"unknown"}}
POST /models/select {role, model_id, options?:{n_ctx,n_gpu_layers,n_cpu_moe,parallel,gpu_device?,gpu_reserve_mb?},
                     strategy?:"keep_search"|"save_memory"}                     -> job
POST /models/external {role, endpoint, model}                                  -> job
POST /models/reranker/disable
DELETE /models/candidate
POST /models/{role}/restart                                                    -> job
```
- `llama_server_path` 可填安装目录或程序文件，相对路径以配置文件所在目录为准。留空时从 PATH 查找。`configured_path` 保留配置原值，`path` 返回实际找到的可执行文件绝对路径。
- `GET /models/placement` 仅供管理员使用。省略 `model_id` 时只读服务端系统内存和已配置 llama-server 的 `--list-devices` 输出，不加载模型。指定已扫描的本地 GGUF 时同时返回分层预估。找不到模型返回 404，指定设备不在检测结果中返回 409。无法检测时不虚构显存。Apple Silicon 的 Metal 预算同时受系统可用内存限制。
- `gpu_weight_bytes[i]` 为 GPU 层数上限取 i 时的预计权重字节数，数组从 0 开始。估算按一个输出位置和末尾的重复层计算，MoE 专家权重按所在层扣减。优先使用 GGUF 的张量偏移，无法可靠识别层布局时按文件大小粗估。未标注层数或多文件分片时不提供分层曲线。估算不计运行缓冲区。
- 本地 Embedding 和 Reranker 分别保存参数。`n_gpu_layers` 省略或为 `-1` 时优先使用 GPU，`0` 为纯 CPU，`1–1000` 为手动 GPU 层数上限。自动模式遇到内存分配错误时依次尝试较低的上限和纯 CPU，手动模式保留指定上限。旧记录中未带 `n_cpu_moe` 的 99 层配置保留首次尝试，也支持回退。
- 自动模式可设置 `gpu_reserve_mb`（0–65536 MiB，网页默认 1024）。服务取当前可用显存减去预留量，选择预算内的最大层数。启动前重新检测，不能估算时回到 llama.cpp 的自动策略。旧调用未指定预留量时沿用原来的运行时分配。`gpu_device` 可固定到枚举出的设备，纯 CPU 不接受该选项。多卡自动估算使用空闲显存最多的单卡，不叠加各卡容量。
- `n_cpu_moe` 默认为 0，专家权重跟随模型层。`-1` 对应 `--cpu-moe`，正整数对应 `--n-cpu-moe N`，只将前 N 层中的专家权重放在 CPU。N 不超过 1000 和已知的模型层数。非 MoE 模型、纯 CPU 模式不能指定非零值。只改变分配策略不会改变模型 ID。
- 本地检测结果中 `n_gpu_layers` 是请求值，`gpu_layer_initial` 是初次尝试的上限，`gpu_layer_limit` 是成功启动时的上限。`gpu_device` 是指定的设备，`gpu_device_used` 是实际传入的设备编号。日志明确报告时才返回 `offloaded_layers` 和 `offload_total`，其余情况为空。运行时计数可能多含一个输出层。自动重试不覆盖保存的参数。外部模型不接收本地加载参数。
- 选择模型后用空闲端口启动候选进程并检测。Reranker 通过即切换，Embedding 通过后成为 `candidate`，构建完索引才真正切换。默认保留旧进程到新模型通过检测。Reranker 选择 `save_memory` 会先停止旧模型，期间跳过重排，失败或取消时尝试恢复旧模型。
- 模型进程退出、外部模型连不上或启动时加载失败，都会自动重试，间隔从 1 秒逐步加到 5 分钟。
- 配置文件里的 `embedding`、`reranker` 在选择模型之后又被改动时，重启后以配置文件为准；`enabled: false` 时不向该模型发送任何内容。
- 选中的 Embedding 与当前索引所用模型完全相同则直接启用，不要求重建。
- 更换本地 Embedding 默认使用 `keep_search`。选择阶段指定 `save_memory` 时，服务先释放旧模型再加载候选，等待构建期间旧模型状态为 `stopped`，重启后保持此选择。加载失败、放弃候选或构建失败时尝试恢复原模型。

### 切片方案与索引
```
GET  /chunk-plan?target_tokens= -> {
   ready, reason|null, model_name, hard_max_tokens, target_tokens, min_tokens, recommended_tokens,
   limited_by:"embedding"|"reranker", documents, pending_documents,
   estimated_chunks|null, estimate_method:"exact"|"sampled"|null, estimating,
   needs_rebuild, changes:[中文原因]}
POST /chunk-preview {doc_id,target_tokens?,limit?=20}
   -> {total,items:[{index,tokens,page_start|null,path:[],text}]}
GET  /indexes -> {items:[{version,state:"active"|"building"|"ready"|"failed",model_name,dimension,
                  target_tokens,documents,chunks,size_bytes|null,created_at,activated_at|null}]}
POST /indexes/build {target_tokens?, strategy:"keep_search"|"save_memory"}  -> job
POST /indexes/{version}/activate -> job      DELETE /indexes/{version}
GET  /indexes/legacy       -> LegacyIndexes（上次检查的结果）
POST /indexes/legacy/check -> LegacyIndexes（立即检查并返回新结果）
LegacyIndexes = {checked_at:number|null,items:[{kind:"chroma"|"bm25"|"manifest",path,
                 size_bytes:number|null,modified_at:number|null,folder:{id,name}|null}]}
```
- `hard_max_tokens = floor(min(embedding.max_input_tokens, reranker.max_input_tokens - 查询预留 256) * 0.9)`；Reranker 停用时只看 Embedding。推荐目标默认 512，并受硬上限约束。
- 新建索引将实际使用的 `embedding.document_prefix` 计入分词和向量输入，预览和搜索返回的文字不带该模型前缀。旧索引没有前缀和切片器版本记录时沿用原规则，修改配置不会改变已发布版本的输入格式。在同一版本内增量更新时，相同章节可复用切片边界，相同输入可复用向量。强制重新解析不复用历史向量。同一次处理内，同文档相邻批次的重复输入可共用向量计算，切片记录和出处各自发布。
- `batch_tokenize` 默认关闭。开启时，支持该扩展的服务接受 `POST /tokenize` 的 `{content:[string],add_special:true}` 并返回 `{tokens:[[int]]}`。响应形状不符会退回单条。外部模型用 `max_in_flight` 限流，本地模型使用 `parallel`。
- `keep_search`：构建期间旧模型继续服务。`save_memory`：先停旧模型，期间只做关键词检索，完成后恢复混合检索。
- 当前索引和构建中的索引都必须接收构建期间的新增、修改、删除。
- 停用 Embedding 时切换历史版本返回 409。估算、预览、构建和修复只向模型提交已启用文件夹的内容，重新启用后补齐缺失向量。
- 仅管理员可查看或检查旧版索引。启动、保存文件夹、保存或重载配置后在后台检查，首次完成前 `checked_at` 为 `null`。发现新位置时记一条 INFO 日志。位于知识文件夹内时返回对应的 `folder`。Chroma 不统计整个目录的大小，`size_bytes` 为 `null`，修改时间取自 `chroma.sqlite3`。

### 文件夹
```
Folder = {id,name,path,enabled,guest_access,recursive,auto_index,weight,file_types:[],book_mode:"auto"|"book"|"files",
          status:"ok"|"offline"|"scanning",documents,failed,deleted,last_scan_at|null,
          books:[{book_id,title,whole_folder,relative_path,source|null,chapters,failed,skipped}]}
GET /folders -> {items:[Folder],total}
POST /folders {name?,path,enabled=true,guest_access=false,recursive=true,auto_index=true,weight=1,file_types?,book_mode?} -> Folder + {job_id:string|null}
PATCH /folders/{id} -> Folder + {job_id:string|null}
POST /scan -> job（检查全部已启用的文件夹）
DELETE /folders/{id} -> {"status":"ok"}   POST /folders/{id}/scan -> job
GET /fs?path= -> {path|null,parent|null,entries:[{name,path,readable}]}   只列目录；path 为空时返回盘符或起点
GET /files?folder=&status=&q=&limit=&offset=
  -> items:[{doc_id,title,relative_path,folder:{id,name},status:"queued"|"parsing"|"chunking"|
     "embedding"|"ready"|"failed"|"deleted",error|null（ready 时为提示，例如部分页没有文字层）,engine|null,pages|null,chunks,
     updated_at,deleted_at|null,purge_at|null}]
POST /files/{doc_id}/retry -> job     POST /files/{doc_id}/reparse -> job     DELETE /files/{doc_id}（仅 deleted 状态，立即清理）
PATCH /books/{book_id} {title|null} -> Book        POST /books/{book_id}/reparse -> job
```
- `Folder.documents` 仍然数全部文件，包含书的章节。`books[].skipped` 是书的目录里没有收录的文件数。
- 移除文件夹后，文件夹和其中的文档立即从知识库和搜索结果中消失，原文件不受影响，可马上重新添加同一目录。后台分批清理索引，不创建任务。服务中断后会在下次启动时继续清理。清理期间，`/overview`、`/indexes` 和 `/stats` 的切片数会逐步减少。
- `GET /files` 不带 `status` 时把一本书合成一条：`{kind:"book",book_id,title,folder,relative_path,status,chapters,failed,chunks,updated_at}`，其余条目为 `kind:"document"`。带 `?book={book_id}` 时按目录顺序返回这本书的全部文件。带 `status` 时始终逐个文件返回。逐个返回的文件都带 `book:{book_id,title}|null`。
- 失败文件重试入队时立即变为 `queued` 并清除旧错误。同一文件已有相同处理任务在等待或执行时，重复提交返回原 `job_id`。重试成功后文件变为 `ready`，再次失败或取消时回到 `failed`，显示本次原因。任务历史保留每次实际执行的结果。
- `PATCH /books/{book_id}` 修改书名，`null` 恢复为自动识别的名字。书名属于切片前缀，修改后重新处理这本书。
- 整个文件夹是一本有目录文件的书时，`GET /uploads` 中它的 `writable` 为 false，`reason` 说明要把文件直接放进书的目录；也不作为推荐的文件夹。
- 不允许重复添加同一目录，也不允许互相嵌套（409，说明冲突的文件夹）。
- 只为 `enabled=true` 且 `auto_index=true` 的文件夹安排自动扫描。新增、更换路径、重新启用、开启自动收录，以及修改 `recursive`、`file_types`、`book_mode` 或全局排除规则都会触发。只改名称、权重、同一目录的路径写法或移除文件夹不触发。
- 文件夹接口、配置编辑器、`/config/save-text`、`/config/save-quick`、`/reload-config` 采用相同规则，不受 `watchdog.enabled` 限制。一次保存只安排一个 `scan` 任务，全部为新增目录时叫“收录新增文件夹”，否则叫“更新文件夹索引”。等待当前扫描结束期间的变更会合并到同一任务，可取消和重试。轮到某个目录时若已移除、停用或关闭自动收录则跳过。
- `job_id` 指向本次或合并后的任务。无需扫描或任务无法入队时为 `null`。入队失败会记一条 WARNING 日志，已保存的配置仍然有效，可等待定期检查或手动扫描。
- 省略 `file_types` 时默认收录 `.md`、`.pdf`、`.docx`、`.html` 和 `.txt`。目录排除项可包含连续多级目录，支持两种路径分隔符和末尾的斜杠。
- 修改子文件夹、文件类型或排除规则后，不再属于收录范围的文件立即移出索引；只有源文件真的不见了才保留 3 天。
- 整个文件夹离线（盘符或网络盘不可用）时标为 `offline`，不得把其中文件当作已删除。

### 上传
```
GET    /uploads -> {max_bytes, types:[".pdf",...],
                    folders:[{id,name,file_types:[],writable,reason|null}]}     只含已启用的文件夹
POST   /uploads?name=文件名   请求体是文件原始字节，Content-Type: application/octet-stream
       -> 201 {upload_id,name,size,format,duplicate:{doc_id,title,folder:{id,name}}|null}
GET    /uploads/{id}/suggestion
       -> {folder_id|null, similar:[{doc_id,title,folder:{id,name},score}](最多3), reason|null}
POST   /uploads/{id}/save {folder_id, name?}   -> 201 {doc_id,relative_path,job_id}
DELETE /uploads/{id}
```
- 上传分两步：文件先暂存在 `data/uploads/`，管理员确认文件夹后才写进源文件夹。没有确认的暂存文件 1 小时后清理，服务启动时也清理。
- 只往所选文件夹的最上层新增文件，**绝不覆盖、修改或删除已有文件**。同名时返回 409 `file_exists`，错误对象里多一个 `suggested_name`（如 `报告 (2).pdf`），由用户决定用新名字保存还是放弃。
- 同名的源文件已经不在、只剩 3 天保留期内的记录时，不算冲突：保存后沿用原来的 `doc_id` 和位置，取消清理，状态变为 `processing`。
- `duplicate` 表示知识库里已有内容完全相同的文件，只提醒，不阻止。源文件已删除的记录不算。
- `suggestion` 只读取文件开头的一部分来计算，不写入索引。向量模型不可用、文件夹为空等情况返回 `folder_id:null` 和中文 `reason`，仍可以手动选择。
- 保存后立即入库，不等下一轮扫描，也不受 `auto_index=false` 影响。`doc_id` 立刻出现在网状图里，状态为 `processing`。
- 单个文件上限 `uploads.max_mb`，默认 512 MiB。仅管理员的 `POST /uploads` 使用流式读取。其他请求体上限为 1 MiB。超过上限返回 413，磁盘空间不足返回 507。反向代理也需放行对应大小的请求体。

### 知识治理管理

下列路径相对于 `/api/v1/manager/knowledge`。来源保存需传入读取时的原文修订 ID 和档案标识，内容或档案过期返回 409。来源关系、授权工作区、缺口与快照保存在目录库。

```
GET  /sources?q=&offset=&limit=30
PUT  /sources/{doc_id} {revision,stamp,source_type,status,authority,project_id,subject,version,
                        effective_from?,effective_until?,supersedes?,dependencies?,memory_kind?}
GET  /sources/{doc_id}/history
POST /backfill -> 202 {job_id}
GET  /changes                   GET /changes/events
GET  /gaps?offset=&limit=50     POST /gaps/resolve {query,kind,fields}
GET  /workspaces                POST /workspaces {name,goal,folder_id,members}
PUT  /workspaces/{id} {name,goal,folder_id,members}   DELETE /workspaces/{id}
GET  /snapshots?task_id=&offset=&limit=30
GET  /snapshots/{id}            DELETE /snapshots/{id}
POST /snapshots/{id}/decision {outcome,conclusion,model?}
POST /snapshots/{id}/replay -> {snapshot_id,changed,before,after,context_changed,current}
```

### 调度与负载

```
GET  /scheduler -> {config,level,reasons,qps,active,waiting,read_active,read_waiting,
                    queues,requests,agents,counts,queue_ms,execution_ms,trend,inference,
                    cpu_percent,memory_percent,gpu_percent|null,catalog_p95_ms}
PUT  /scheduler {完整 scheduling 配置} -> 保存后的调度快照
POST /scheduler/{id}/cancel -> {state:"cancelled"|"cancelling"}
```

路径相对于 `/api/v1/manager`，需要管理员会话。配置项见 [config.example.yaml](../config.example.yaml)。保存后立即按新并发上限调度，已经执行的工作不抢占，已经排队的工作保留原截止时间。取消一项合并检索会影响所有等待该计算的请求。客户端单独断开时只退出自己的等待。最后一个调用方离开后撤掉排队项，已发出的模型计算等返回后在检查点停止。

- `POST /api/v1/context`、`POST /api/v1/search`、旧版 `POST /search` 和相关章节查询共用检索队列。阅读接口使用独立槽位。健康检查和管理接口不占查询名额。服务进程之间不共享限额、任务和缓存。
- 检索采用队列间加权轮询、同级按调用方和成本进行差额轮询。达到等待时限的 75% 后优先调度截止时间更早的工作。前三个权重用于前台分配，最后一个权重决定有后台工作等待时前台最多连续占用多少次模型槽位。P3 仍由后台任务系统执行。
- 只有相同身份和权限版本、任务 ID、查询参数、挂载路径、检索配置、模型及目录代次的请求可共享计算。一次计算最多 100 个调用方。每个调用方独立通过限流和权限检查。只在负载升高时复用最近 2 秒内正常完成的非调试检索结果，最多 64 项，排除旧版接口和相关章节。兼容的查询向量可在短窗口内合并推理，窗口为 0 时关闭。
- 检索返回 `degraded`、`degradation_reason`。非访客另有 `scheduler:{priority,queue_wait_ms,execution_ms,merged,cached,level}`。专用令牌带有效任务 ID 时，搜索和上下文另有 `task:{queries,model_calls,context_bytes,new_evidence,repeated_queries,should_stop,reason}`。详见 [任务预算与重试](agent.md#任务预算与重试)。
- 等级 0 正常，1 减少扩展与重排候选，2 暂缓 P2 并跳过重排，3 仅做关键词检索，4 暂停新的检索和阅读。压力综合队列占用、等待时间、模型排队、近期失败、CPU、内存和目录锁等待。有本地模型进程时按需在后台通过已有的设备检测读取独立显存，间隔至少 30 秒。设备不可见时不估算显存。阈值按综合压力判断，恢复需持续低于当前等级。
- 单令牌、调用方或任务额度不足返回 429。全局请求量、队列容量、等待时间或负载超过允许范围时返回 503，例如 `global_rate_limit`、`queue_full`、`queue_timeout`、`overloaded`。调度拒绝携带 `Retry-After` 和 `error.retry_after`（秒）。取消请求返回 409 `query_cancelled`。传入 `allow_degrade=false` 时，繁忙期间无法提供完整计算会返回 503。
- `qps` 取近 10 秒每秒检索执行次数。趋势显示近 60 秒每秒完成量和平均等待。分位数统计最近最多 2048 次执行。合并等待和缓存命中独立计数，Agent 的重复率取最近一分钟的重复检索数除以其业务调用数。

### 任务
```
Job = {job_id,kind:"model_load"|"index_build"|"index_activate"|"scan"|"ingest"|"engine_install"|"knowledge_backfill",
       title,state:"queued"|"running"|"succeeded"|"failed"|"cancelled",
       stage|null,done,total|null,current|null,error|null,result|null,
       created_at,started_at|null,finished_at|null,cancellable}
GET /jobs?state=&limit=&offset=   GET /jobs/{id}   POST /jobs/{id}/cancel   POST /jobs/{id}/retry
POST /jobs/batch {ids:[string]} -> {items:[Job],total}       最多 100 个，去重并忽略未知 ID
GET /jobs/events?state=&limit=&offset= -> text/event-stream   首次发送当前页，后续只推送变化
GET /jobs/events?ids=id1,id2 -> text/event-stream            指定任务全部结束后结束推送
```

### 服务依赖与 PDF 引擎
```
POST /dependencies/check -> {checked_at, pdf_engine:"auto"|"mineru"|"pymupdf",
                             items:[{id:"pdf"|"mineru"|"mineru_models"|"vision"|"docx"|"html",
                                     state:"ready"|"missing"|"disabled"|"configured"|"warning"|"failed",
                                     version|null, detail}]}
GET  /pdf -> {engine:"auto"|"mineru"|"pymupdf", items:[{id,name,installed,version|null,note}]}
PUT  /pdf {engine}        POST /pdf/engines/mineru/install -> job
```
- 依赖检测仅允许管理员发起。单项失败仍返回 200，各项独立报告。用隔离样本验证内置 PDF、DOCX 和 HTML 转 Markdown，不读取用户文档、不写入索引。
- 未安装 MinerU 时，明确指定该引擎返回 `failed`，其余模式返回 `missing`。解析命令检查通过后才校验基础模型包。Flash 按需使用部分资源，完整包未通过校验仅提示 `warning`。不下载模型或执行识别。
- `/pdf` 和自动选择只检查 MinerU 程序是否存在且可执行。为避免打开设置时启动子进程，`/pdf` 的 MinerU 版本返回 `null`，实际版本由 `/dependencies/check` 提供。
- 图像描述关闭时返回 `disabled`。本地包与模型文件、在线 API 配置检查通过时返回 `configured`。服务模式只请求已配置地址下的 `/v1/models`，不跟随重定向，不发送文档。响应不包含密钥、外部响应原文或子进程输出。

### 代码更新与服务
```
GET  /update -> {branch,commit,started_commit|null,supervised,target|null,target_commit|null,
                 ahead|null,behind|null,download_proxy:"auto"|"system"|"tun",
                 commits:[{commit,subject,author,at|null}],files_changed|null,checked_at|null,
                 can_update,block_reason|null,
                 progress:{phase:"idle"|"fetching"|"unloading_models"|"stopping"|"updating"|"dependencies"|"restarting"|
                           "checking_models"|"done"|"rolled_back"|"failed",
                           from|null,to|null,error|null,started_at|null,finished_at|null,log:[]}}
POST /update/fetch -> 同 GET /update
POST /update/pull {password,expected_commit,checked_at?} -> 202
POST /service/restart     POST /service/shutdown {force=false}
```
- `GET /update` 只读上次结果。`started_commit` 为服务启动时的本地提交，`commit` 为最近检查时的本地提交。`supervised` 表示是否由 supervisor 启动。
- `POST /update/fetch` 从当前分支的上游获取提交，只更新远端跟踪引用。无需 supervisor 或干净的工作区。`target` 为远端名和分支名，例如 `origin/feat/reader`。未配置上游时使用 `origin/<当前分支>`。分离 HEAD、目标不存在或获取失败时返回失败原因，不使用旧引用作为本次检查结果。
- `ahead` 和 `behind` 分别表示本地和远端独有的提交数。未检查时 `checked_at` 为空，未检查或检查失败时比较结果为空。只有成功检查并确认两端提交一致才显示最新。
- `POST /update/pull` 需要 supervisor、管理员密码和成功的检查结果。直接点击拉取时，管理页会按需先调用 fetch，再传回确认框中的目标提交和 `checked_at`。期间如有新的检查则返回 409。服务会再次获取远端提交，核对本地分支和提交、上游分支和目标提交，工作区干净且可快进时才应用。复核发现远端变化时返回 409，刷新比较结果，保留本地代码。更新和回滚都核对原分支，旧恢复记录按 `main` 处理。
- 复核通过后进入 `unloading_models`。服务保留模型选择，等待托管进程退出并关闭外部模型连接，完成后 supervisor 才能快进代码。卸载中断时取消更新并重新启动原版本。重启按 `embedding`、`reranker`、`candidate` 依次加载和探测选中的模型，遵循停用和节省显存设置。更新前就绪的每个位置都恢复为原模型后，更新才标记为完成。
- supervisor 直连后端监听端口的 `/health`，核对新服务实例和模型。首次观察到每个模型开始加载时，重新计算该模型的等待时间。更新和回滚都失败时，`progress.error` 保留更新失败原因，`progress.log` 另外记录回滚失败原因。
- 旧接口 `POST /update/check` 和 `POST /update/apply` 分别与 fetch 和 pull 使用相同处理逻辑。旧客户端可省略 `checked_at`，使用服务端最近一次检查。
- `download_proxy` 通过 `PATCH /settings` 保存，下次连接时生效。检查更新和应用前复核对 HTTP(S) 远端使用所选模式。自动模式保留 Git 设置并优先读取环境变量，系统代理模式优先读取系统静态代理并临时覆盖所选远端的代理，TUN 模式清除下载进程的显式代理，依赖主机路由。
- 更新请求和恢复记录只传递模式，安装及回滚时由 supervisor 重新读取代理。旧记录未包含此字段时使用 `auto`。接口不返回代理地址、认证信息或 Git 原始错误。

### 设置、账户、日志、历史
```
GET/PATCH /settings -> {access:{mode,public_read,guest_folders:[folder_id],trusted_proxies:[],proxy_url?},
                        connection:{peer|null,trusted,forwarded,url},port,deleted_retention_days,
                        download_proxy:"auto"|"system"|"tun",
                        retrieval:{vector_top_k,bm25_top_k,rrf_top_k,final_top_k,max_chunks_per_doc,
                                   rrf_k,max_expansions,diversity,aliases},
                        restart_required}
                      切换到 proxy、public 或开启 public_read 时 PATCH 需带 password
                      access.proxy_url 为空时响应省略此字段，PATCH 传空字符串清除
                      connection 为当前请求的只读诊断信息，peer 是直连地址，trusted 表示来源受信任
                      forwarded 表示采纳了转发信息，url 是服务识别的浏览器站点根地址
                      access.guest_folders 是对访客开放的完整名单，省略则不变，与其他设置一次写入；含不存在的 ID 时 422，整体不保存
GET  /config -> {yaml_text,path,version}
PUT  /config {yaml_text,version} -> {yaml_text,path,version,job_id:string|null}
                      PUT 带回读取时的 version。期间配置有其他改动或磁盘文件有未重载的编辑，返回 409 并保留磁盘文件
POST /account {current_password,username?,new_password?}
GET  /api-token -> {configured}    POST /api-token {password} -> {token}（只显示一次）   DELETE /api-token
AgentLimits = {priority:"interactive"|"batch",per_minute:60(1–3600),concurrent:2(1–32),context_bytes:8192(64–32768)}
GET  /agent-tokens -> {items:[{id,name,permissions,folder_ids,limits,created_at}],mcp_url|null,pending_memories}
POST /agent-tokens {password,name,permissions:[string],folder_ids:[string],limits?:AgentLimits} -> {id,token}
PUT  /agent-tokens/{id} {password,name,permissions:[string],folder_ids:[string],limits?:AgentLimits} -> {id}
                      全量替换授权，原令牌不变。省略 limits 则保留当前限额。名称、权限、文件夹都不能为空，文件夹已移除时返回 409
DELETE /agent-tokens/{id} -> {status:"ok"}   撤销令牌并清理该令牌的授权
GET  /agent-calls?agent_id=&task_id=&limit=50&offset=0
  -> {total,errors,repeated,response_bytes,model_calls,items:[{call_id,agent_id,name,task_id|null,
      operation,created_at,status,latency_ms,response_bytes,model_calls,repeated,details}]}
GET  /agent-memories?state=pending|approved|rejected&limit=20&offset=0
  -> {total,items:[{id,title,agent,folder,state,created_at,reviewed_at|null,doc_id|null,document_status|null}]}
GET  /agent-memories/{id} -> {id,title,content,folder_id,folder,agent,guest_access}   仅待审核
POST /agent-memories/{id}/approve -> 202 {doc_id,relative_path,job_id}
POST /agent-memories/{id}/reject  -> {state:"rejected"}
GET  /logs?limit=&min_level=       GET /history?limit=&offset=&keyword=   DELETE /history
```

## 7. 数据与索引行为

- 运行数据默认放在 `data/`（忽略提交）：SQLite 目录库、解析后的 Markdown/图片、各版本索引、更新状态、日志。旧的 `indexes.*` 路径可识别；升级不得删除旧索引。
- 只读检查 `indexes.chroma_path`、`indexes.bm25_path`、`indexes.manifest_path`。相对路径分别以配置文件所在目录和项目根目录为起点。还检查这两处及每个已启用知识文件夹最上层的 `chromadb/`、`bm25_index/` 和 `index_manifest.json`，不递归，按实际路径去重，跳过当前数据目录。
- Chroma 目录须有 `chroma.sqlite3`，BM25 目录须有 `bm25_index.json`。清单只检查不超过 4 MiB 的非空路径到哈希值的 JSON 映射。扫描文档时按实际路径跳过已确认的索引文件，已收录的记录立即移出检索范围，不进入源文件删除保留期。同名普通文档仍可收录。检查不会打开数据库、加载旧索引或改动旧文件。
- 解析结果按"文件哈希 + 引擎 + 解析器版本"缓存，换模型不重新解析。
- 索引版本由模型身份、维度、切片参数、切片器版本和实际文档前缀共同决定，每个版本独立集合。
- 切片：按章节、段落、列表、表格、代码、公式块组合；使用当前 Embedding 模型的分词器计数；超长块按句子、再按 token 边界拆分；表格按行拆分并重复表头；任何文字不得丢失或被静默截断；短章节、短文档必须入库。切片不加字符重叠，改用标题路径作为检索上下文，且计入长度。
- Reranker 尽可能接收完整切片。配对超长时保留问题全文，将正文分段打分并取最大值。单条最多 8 段，无法完整评分时保留该候选的融合顺序，不给它填充重排分数。
- 每次启动核对目录库与向量是否一致；缺少的向量自动补齐，不需要手动重建。
- 向量化失败：文件标记 `failed` 并自动退避重试，绝不能记为已完成。更新文件时先写入新切片再移除旧切片。
- 监听：处理新增、修改、删除、移动、重命名、目录移入；等文件大小稳定再处理；启动时及定期全量核对，弥补漏掉的事件。
