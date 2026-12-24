# 知识库重构：接口与行为约定

前后端共同遵守的约定。后端负责所有 `.py`、`pyproject.toml`、`config.example.yaml`、`.gitignore`、`README.md`、`tests/`；前端负责 `templates/`、`static/`。改动本约定需同时通知两端。

## 1. 总体决定

- 运行平台：Windows 与 macOS，Python 3.10+，不要求 Node。
- 模型由服务通过 llama.cpp 的 `llama-server` 自动加载，用户不需要提前启动。
- 知识点 = 文档章节。不使用大模型改写内容。
- 新文件直接入库。源文件删除后索引保留 3 天，期间仍可检索和阅读，并明确标注已删除，到期清理。
- 代码更新跟踪 `origin/main`，仅由管理员手动触发，更新后自动重启并检查模型加载，失败回滚。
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

模板只用到 `asset('app/…')`（返回不含域名的 `/static/…` 路径，HTTPS 反向代理后也有效）和变量 `asset_version`（用于缓存刷新）。
CSP：`default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data: blob:; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'; form-action 'self'`。前端不使用内联脚本、内联样式或第三方域名。`/static` 响应带 `Cache-Control: no-cache`（配合 ETag 校验），保证更新代码后不会混用新旧脚本。

## 3. 通用规则

- 新接口统一前缀 `/api/v1`，时间为 Unix 秒（浮点），路径为服务器本地路径字符串。
- 成功直接返回对象。失败使用恰当的 HTTP 状态码，响应体为 `{"error":{"code":"snake_case","message":"给用户看的中文"}}`。
- 401 `login_required`（未登录或会话失效）、`wrong_password`（密码输错，会话仍有效）；403 `forbidden`；409 `conflict` 类；422 `invalid_request`；429 `too_many_attempts`（带 `Retry-After`）；503 `not_ready`。
- 列表接口支持 `limit`、`offset`，返回 `{"items":[],"total":0}`。
- 使用 cookie 的写请求必须带 `X-Requested-With: rag`，且 `Origin`（若有）与站点一致。
- 耗时操作返回 202 `{"job_id":"..."}`，前端轮询 `GET /api/v1/manager/jobs/{id}`。

## 4. 访问控制

两种模式 `access.mode`：

- `local`（默认）：只监听回环地址。阅读接口与 `/search` `/sync` `/status` `/stats` 可匿名使用（保持现状）。其余旧接口（`/config/*` `/logs` `/reload-config` `/shutdown`）改为需要管理员会话，或在下述范围内使用 Bearer token。
- `public`：允许外网访问，监听 `0.0.0.0`。除 `/health`、登录、静态资源和页面外壳外都需要会话或 Bearer token。`access.public_read=true` 时阅读接口（library、`/api/v1/search`）可匿名，但不含原文件下载。不能依据来源是回环地址而放行，因为反向代理和内网穿透都表现为回环。未设置密码时拒绝启用 public，也拒绝以 public 启动。

身份：

- 管理员会话（cookie：HttpOnly、SameSite=Lax、HTTPS 时 Secure）：全部权限。
- Bearer `api_token`：阅读、检索、`/sync`、`/status`、`/stats`、`/reload-config`、`/shutdown`。不能访问 `/api/v1/manager/*`、`/config/*`、`/logs`。
- `/api/v1/manager/*` 在任何模式下都需要管理员会话。

仅当 `access.trusted_proxies` 命中时才采信 `X-Forwarded-Proto/For`。登录按来源和全局限速，失败信息不区分用户名与密码。改密码后旧会话全部失效。首次设置需要一次性设置码：服务启动且无密码时生成，打印在本机控制台，也可用 `python cli.py setup-code` 查看；设置成功即作废。也支持 `python cli.py set-password`。

任何接口和日志都不得返回 `api_key`、`password_hash`、`session_secret`、`api_token` 明文；配置原文中以 `"********"` 代替，保存时遇到该占位符保留原值。

```
GET  /api/v1/auth/session   -> {authenticated, role:"admin"|"api"|"anonymous", username|null,
                               setup_required, can_read, access_mode}
POST /api/v1/auth/login     {username,password}               -> session 对象
POST /api/v1/auth/setup     {setup_code,username,password}    -> session 对象（密码至少 10 位）
POST /api/v1/auth/logout
```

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
      documents:[{doc_id,title,format,pages|null,status,purge_at|null,folder_id,sections,
                  slot|null, ring:[int]}](最近更新的2000份),
      links:[[doc_id,doc_id,score]], links_complete}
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
GET /api/v1/library/documents/{doc_id}/assets/{name}      解析出的图片
GET /api/v1/library/documents/{doc_id}/original           原文件；仅登录用户；Content-Disposition: attachment

POST /api/v1/search {query, top_k=10(1–50), folder_id?}
  -> {query,count,latency_ms,mode:"hybrid"|"keyword",reranked,notice|null,
      items:[{chunk_id,doc_id,section_id,doc_title,title,path:[...],folder:{id,name},format,
              page_start|null,snippet,highlights:[[start,end]],score,deleted,purge_at|null}]}
```

- `outline` 是先序扁平列表。没有标题的文档按内容生成 `synthetic:true` 章节，如"第 1–10 页"，不编造标题。
- 文档第一个标题之前的内容归入 `synthetic` 章节"开头"。
- `markdown` 中图片使用 `assets/{name}` 绝对站内地址；公式使用 `$...$` / `$$...$$`；复杂表格允许受限 HTML（table/thead/tbody/tr/th/td/colspan/rowspan/br/sup/sub），前端会再次过滤。
- `highlights` 是 `snippet` 的 Unicode 码点偏移，不返回 HTML。`snippet` 为纯文本，不超过 240 字符，不带 Markdown 标记和标题前缀。
- `title` 是命中章节标题。向量模型不可用时降级为 `mode:"keyword"`，`notice` 说明原因。
- 源文件已删除时，解析内容仍可读，页面图片返回 404（已有缓存则正常返回）。
- PDF 源文件与已发布版本不一致时，原页接口返回 409。跨页表格的 `row_pages` 按渲染顺序记录含表头的各行页码，`chunk_pages` 按切片 ID 给出命中原页。

### 网状图的规则

- `links` 连接内容最接近的文档，每份最多 3 个，可以跨文件夹。`links_complete` 为 false 时还在读取向量，稍后再取。显示多少条由前端决定。
- **一级章节**：没有上级的章节。如果只有一个且它有两个以上下级，那个标题就是文档名，改用它的下级。`ring` 是一级章节的 `size`，按原文顺序；不足 2 个或多于 24 个时为 `[]`。前端用 `outline` 按同一规则找出当前章节属于哪一段。
- `slot` 是文档在所属文件夹里的固定位置，从 0 开始的整数，同一文件夹内不重复，保存在数据库里。第 `s` 个位置的坐标为 `r=√(s+4)`、`θ=s×2.399963`（弧度），前端再换算成屏幕位置。
  - 位置一经分配就不变，新增、更新、改名、重建索引都不影响它。文档移到别的文件夹或被清理后，位置空出来可以再用。
  - 新文档占用离“同文件夹里最相似的文档”最近的空位；没有相似的，就用编号最小的空位。可用位置限制在 `ceil(文档数×1.25)+4` 个以内，避免越铺越散。
  - 首次安排时让相近的文档挨在一起，结果由内容决定，与请求顺序无关。
  - 新文档处理完并读到向量之前，`slot` 为 null，前端临时放在外圈。已经分配过的位置始终返回，更新文档时也不例外。没有启用中的索引，或者文档没有可比较的正文时，直接按编号最小的空位分配。
- `POST /api/v1/manager/graph/arrange -> {documents}` 按当前内容重新安排全部位置，仅由管理员手动触发。

## 6. 管理接口（前缀 `/api/v1/manager`）

### 概览
```
GET /overview -> {
  service:{version,commit|null,branch|null,started_at,supervised,platform},
  models:{embedding:ModelState, reranker:ModelState},
  index:{active_version|null,documents,chunks,building_job_id|null},
  jobs:{running,queued,failed}, watcher:{running,folders,activity:{folder,done,total,current}|null},
  update:{behind|null,checked_at|null},
  alerts:[{level:"error"|"warning"|"info",code,message,section|null}]}
ModelState = {state:"not_selected"|"loading"|"ready"|"failed"|"stopped"|"disabled",
              model_id|null,name|null,runtime:"managed"|"external",error|null,profile:Profile|null}
```

### 模型
```
Profile = {name,runtime,architecture|null,n_ctx_train|null,n_ctx|null,max_input_tokens,n_embd|null,
           n_params|null,size_bytes|null,quantization|null,pooling|null,latency_ms,
           checks:[{name,ok,detail}],detected_at}
GET  /models -> {llama_server:{configured_path,found,path|null,version|null}, directories:[],
                 items:[{model_id,name,path,size_bytes,role:"embedding"|"reranker"|"other",
                         architecture|null,quantization|null,n_ctx_train|null,n_embd|null}],
                 embedding:ModelState, reranker:ModelState,
                 candidate:{model:ModelState,job_id|null}|null}
PUT  /models/settings {directories?:[], llama_server_path?:string}
POST /models/select {role, model_id, options?:{n_ctx,n_gpu_layers,parallel},
                     strategy?:"keep_search"|"save_memory"}                     -> job
POST /models/external {role, endpoint, model}                                  -> job
POST /models/reranker/disable
DELETE /models/candidate
POST /models/{role}/restart                                                    -> job
```
- `llama_server_path` 可填安装目录或程序文件，相对路径以配置文件所在目录为准。留空时从 PATH 查找。`configured_path` 保留配置原值，`path` 返回实际找到的可执行文件绝对路径。
- 选择模型后：用空闲端口启动候选进程，等待就绪，运行检测。Reranker 通过即切换；Embedding 通过后成为 `candidate`，构建完索引才真正切换。失败时现有模型和索引不受影响。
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
```
- `hard_max_tokens = floor(min(embedding.max_input_tokens, reranker.max_input_tokens - 查询预留 256) * 0.9)`；Reranker 停用时只看 Embedding。推荐目标默认 512，并受硬上限约束。
- `keep_search`：构建期间旧模型继续服务。`save_memory`：先停旧模型，期间只做关键词检索，完成后恢复混合检索。
- 当前索引和构建中的索引都必须接收构建期间的新增、修改、删除。
- 停用 Embedding 时切换历史版本返回 409。估算、预览、构建和修复只向模型提交已启用文件夹的内容，重新启用后补齐缺失向量。

### 文件夹
```
Folder = {id,name,path,enabled,recursive,auto_index,weight,file_types:[],
          status:"ok"|"offline"|"scanning",documents,failed,deleted,last_scan_at|null}
GET /folders   POST /folders {name?,path,recursive=true,auto_index=true,weight=1,file_types?} -> Folder（立即扫描）
POST /scan -> job（检查全部已启用的文件夹）
PATCH /folders/{id}   DELETE /folders/{id}（同时移除索引，不动源文件）   POST /folders/{id}/scan -> job
GET /fs?path= -> {path|null,parent|null,entries:[{name,path,readable}]}   只列目录；path 为空时返回盘符或起点
GET /files?folder=&status=&q=&limit=&offset=
  -> items:[{doc_id,title,relative_path,folder:{id,name},status:"queued"|"parsing"|"chunking"|
     "embedding"|"ready"|"failed"|"deleted",error|null（ready 时为提示，例如部分页没有文字层）,engine|null,pages|null,chunks,
     updated_at,deleted_at|null,purge_at|null}]
POST /files/{doc_id}/retry -> job     POST /files/{doc_id}/reparse -> job     DELETE /files/{doc_id}（仅 deleted 状态，立即清理）
```
- 不允许重复添加同一目录，也不允许互相嵌套（409，说明冲突的文件夹）。
- `auto_index=false` 的文件夹只在手动扫描时更新。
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
- 单个文件上限 `uploads.max_mb`，默认 512。超出返回 413，磁盘空间不足返回 507，都用中文说明。

### 任务
```
Job = {job_id,kind:"model_load"|"index_build"|"index_activate"|"scan"|"ingest"|"engine_install",
       title,state:"queued"|"running"|"succeeded"|"failed"|"cancelled",
       stage|null,done,total|null,current|null,error|null,result|null,
       created_at,started_at|null,finished_at|null,cancellable}
GET /jobs?state=&limit=&offset=   GET /jobs/{id}   POST /jobs/{id}/cancel   POST /jobs/{id}/retry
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
GET  /update -> {branch,commit,target:"origin/main",target_commit|null,behind|null,
                 commits:[{commit,subject,author,at|null}],files_changed|null,checked_at|null,
                 can_update,block_reason|null,
                 progress:{phase:"idle"|"fetching"|"stopping"|"updating"|"dependencies"|"restarting"|
                           "checking_models"|"done"|"rolled_back"|"failed",
                           from|null,to|null,error|null,started_at|null,finished_at|null,log:[]}}
POST /update/check        POST /update/apply {password,expected_commit} -> 202
POST /service/restart     POST /service/shutdown {force=false}
```

### 设置、账户、日志、历史
```
GET/PATCH /settings -> {access:{mode,public_read,trusted_proxies:[]},port,deleted_retention_days,
                        retrieval:{vector_top_k,bm25_top_k,rrf_top_k,final_top_k,max_chunks_per_doc},
                        restart_required}
                      启用 public 或 public_read 时 PATCH 需带 password
GET/PUT  /config {yaml_text,version} -> {yaml_text,path,version}
                      PUT 带回读取时的 version。期间配置有其他改动或磁盘文件有未重载的编辑，返回 409 并保留磁盘文件
POST /account {current_password,username?,new_password?}
GET  /api-token -> {configured}    POST /api-token {password} -> {token}（只显示一次）   DELETE /api-token
GET  /logs?limit=&min_level=       GET /history?limit=&offset=&keyword=   DELETE /history
```

## 7. 数据与索引行为

- 运行数据默认放在 `data/`（忽略提交）：SQLite 目录库、解析后的 Markdown/图片、各版本索引、更新状态、日志。旧的 `indexes.*` 路径可识别；升级不得删除旧索引。
- 解析结果按"文件哈希 + 引擎 + 解析器版本"缓存，换模型不重新解析。
- 索引版本由"模型身份 + 维度 + 切片参数 + 切片器版本"决定，每个版本独立集合。
- 切片：按章节、段落、列表、表格、代码、公式块组合；使用当前 Embedding 模型的分词器计数；超长块按句子、再按 token 边界拆分；表格按行拆分并重复表头；任何文字不得丢失或被静默截断；短章节、短文档必须入库。切片不加字符重叠，改用标题路径作为检索上下文，且计入长度。
- Reranker 接收完整切片，不再截断到 400 字符。
- 每次启动核对目录库与向量是否一致；缺少的向量自动补齐，不需要手动重建。
- 向量化失败：文件标记 `failed` 并自动退避重试，绝不能记为已完成。更新文件时先写入新切片再移除旧切片。
- 监听：处理新增、修改、删除、移动、重命名、目录移入；等文件大小稳定再处理；启动时及定期全量核对，弥补漏掉的事件。
