# 通过 HTTPS 反向代理管理知识库

下面以浏览器访问 `https://kb.example.com:8901`、知识库监听 HTTP 端口 `8900` 为例。也可以挂在已有网站的 `/rag/` 下。示例假设 Nginx 直接接收浏览器的 HTTPS 请求。请把示例域名、证书路径和示例 IP 替换为自己的值。

## 先设置知识库

1. 在运行知识库的电脑上启动 `supervisor.py`。打开 `http://127.0.0.1:8900/manager`，完成管理员设置。Windows 上建议始终用 `.\.venv\Scripts\python.exe supervisor.py` 启动。
2. 进入 **设置 → 访问**，根据下表选择访问模式。先让“代理外部地址”留空，保持访客模式关闭。输入管理员密码确认，保存并重启服务。
3. 在 Nginx 所在电脑上访问表中的后端地址加 `/health`，应收到 `{"status":"ok"}`。确认后再接通 HTTPS 入口。

| 部署位置 | 访问模式 | 可信代理地址 | Nginx 连接的后端 |
|---|---|---|---|
| Nginx 和知识库在同一台电脑 | 本机反向代理（`proxy`） | 留空，自动信任回环地址 | `http://127.0.0.1:8900` |
| Nginx 在另一台电脑 | 允许外部访问（`public`） | 填写后端看到的代理 IP，示例为 `192.0.2.10` | 知识库的局域网地址，示例为 `http://192.0.2.20:8900` |

**不要把 8900 端口直接暴露到公网，也不要转发“仅本机”模式。** 该模式允许匿名读取全部已启用的知识库内容。使用 `proxy` 时服务只监听 `127.0.0.1`，本机直连也执行登录校验。跨机部署时，`public` 监听所有 IPv4 网卡，建议用防火墙仅允许代理访问后端端口。可信代理列表决定哪些地址可提供转发信息，网络访问范围仍由防火墙控制。跨机的 HTTP 段仅适合可信内网，经过不可信网络时应使用加密隧道。

如使用容器，容器内的 `127.0.0.1` 通常指向容器自身。请根据后端实际收到的连接来源配置地址。可信代理支持 IP 和 CIDR，只添加自己控制的代理，避免信任整个局域网或所有地址。

## Nginx 独立域名

此例把知识库放在站点根路径。可以将以下 `server` 放入 Nginx 的 `http` 上下文。若已有同域名同端口的 HTTPS 站点，请沿用原有证书和监听设置，只合并适用的 `location`，保留已有证书续期和其他服务的规则。

```nginx
server {
    listen 8901 ssl;
    server_name kb.example.com;

    ssl_certificate     /etc/nginx/ssl/kb.example.com/fullchain.pem;
    ssl_certificate_key /etc/nginx/ssl/kb.example.com/privkey.pem;

    if ($host != kb.example.com) { return 421; }

    location / {
        proxy_pass http://127.0.0.1:8900;
        proxy_http_version 1.1;
        proxy_set_header Connection "";

        proxy_set_header Host $http_host;
        proxy_set_header X-Forwarded-Host $http_host;
        proxy_set_header X-Forwarded-Port $server_port;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_set_header X-Forwarded-For $remote_addr;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-Prefix "";
        proxy_set_header Forwarded "";
        proxy_set_header X-Rag-Supervisor "";

        client_max_body_size 512m;
        client_body_timeout 300s;
        proxy_request_buffering off;
        proxy_connect_timeout 10s;
        proxy_send_timeout 300s;
        proxy_read_timeout 300s;
        proxy_cache off;
        proxy_intercept_errors off;
        proxy_next_upstream off;
        proxy_redirect off;
    }
}
```

跨机部署时将 `proxy_pass` 改为 `proxy_pass http://192.0.2.20:8900;`，并按上表设置可信代理。请代理整个站点，因为登录、前端资源、阅读、上传和管理请求分别使用不同的路径。外部端口属于浏览器地址，使用 `$http_host` 可以保留浏览器发送的 `:8901`。见 [Nginx 请求头设置](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_set_header)。

## Nginx 子路径

若站点根路径已有其他应用，可以在原有 HTTPS `server` 内加入以下两段，保留其他应用的 `location`。此时打开 `https://kb.example.com:8901/rag/manager`。同一个入口只需选择一种部署方式。

```nginx
location = /rag {
    return 308 /rag/$is_args$args;
}

location ^~ /rag/ {
    proxy_pass http://127.0.0.1:8900/;
    proxy_http_version 1.1;
    proxy_set_header Connection "";

    proxy_set_header Host $http_host;
    proxy_set_header X-Forwarded-Host $http_host;
    proxy_set_header X-Forwarded-Port $server_port;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_set_header X-Forwarded-For $remote_addr;
    proxy_set_header X-Real-IP $remote_addr;
    proxy_set_header X-Forwarded-Prefix /rag;
    proxy_set_header Forwarded "";
    proxy_set_header X-Rag-Supervisor "";

    client_max_body_size 512m;
    client_body_timeout 300s;
    proxy_request_buffering off;
    proxy_connect_timeout 10s;
    proxy_send_timeout 300s;
    proxy_read_timeout 300s;
    proxy_cache off;
    proxy_intercept_errors off;
    proxy_next_upstream off;
    proxy_redirect off;
}
```

这里 `proxy_pass` 的末尾有 `/`，Nginx 将 `/rag/manager/models` 转为后端的 `/manager/models`，然后由 `X-Forwarded-Prefix: /rag` 告知程序浏览器所用的前缀。跨机时保留斜杠，写成 `proxy_pass http://192.0.2.20:8900/;`。程序也支持代理保留前缀，建议选用 `/rag` 等不会与内置路由重名的路径。见 [Nginx 路径替换规则](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_pass)。

检查配置后再按已有方式重新加载 Nginx，例如在 Nginx 主机上运行 `nginx -t`，通过后运行 `nginx -s reload`。使用面板管理 Nginx 时，可用面板的配置检查和重载功能。

## 其他网关与多级代理

- 入口代理应覆盖浏览器传来的转发头。上面的 Nginx 配置覆盖客户端地址、协议、主机、端口和前缀，并清除另一套 `Forwarded` 头。多级部署时，由最外层可信入口清理来路信息，后续代理仅沿用可信信息或按相同顺序追加各跳数据。不要在内部 HTTP 代理用 `$scheme`、`$server_port` 覆盖原来的 HTTPS 和外部端口。
- 后端从直接连接它的 IP 开始检查信任关系，再从右向左读取 `X-Forwarded-For`，遇到首个不可信地址即停止。若没有地址链，可使用 `X-Real-IP`。外部地址由 `X-Forwarded-Proto`、`X-Forwarded-Host` 和 `X-Forwarded-Port` 决定，转发主机已含端口时采用其中的端口。也支持标准的 [Forwarded](https://www.rfc-editor.org/rfc/rfc7239.html) 头，例如 `Forwarded: for=192.0.2.50;proto=https;host="kb.example.com:8901"`。两套头不要混用。子路径另用 `X-Forwarded-Prefix`。
- 若网关只能转发部分信息，在“代理外部地址”填 `https://kb.example.com:8901` 或 `https://kb.example.com:8901/rag`。这对应配置项 `access.proxy_url`，仅在可信代理发来转发头时生效。地址需包含协议、主机及必要的端口和挂载前缀，省略 `/manager`、凭证、查询参数和片段。多个入口共用服务时，建议留空并逐个入口正确转发。
- 网关需保留 `Origin`、`X-Requested-With`、`Cookie`、`Set-Cookie` 和调用接口时的 `Authorization`。不要替客户端生成来源或 CSRF 校验头。管理会话启用 HttpOnly 和 SameSite=Lax，使用 HTTPS 时还启用 Secure。子路径下的 Cookie Path 是该前缀，退出时在同一路径清除。更改入口或前缀后，请从新地址重新登录。

## 通过代理使用命令行

在 **设置 → 接口令牌** 生成令牌，通过安全的方式将其传入当前终端的 `RAG_API_TOKEN` 环境变量。令牌能关闭服务，请勿写入 URL、项目文件或代理日志。管理员网页操作仍需账户登录。以下命令在项目目录运行，Windows 可把 `python` 替换为 `.\.venv\Scripts\python.exe`。

```sh
python cli.py --base-url https://kb.example.com:8901 stats
python cli.py --base-url https://kb.example.com:8901/rag context "关键词"
```

经常使用同一个入口时，可在 PowerShell 当前会话中设置默认地址。

```powershell
$env:RAG_BASE_URL = "https://kb.example.com:8901/rag"
.\.venv\Scripts\python.exe cli.py stats
Remove-Item Env:RAG_BASE_URL
```

`--base-url` 优先于 `RAG_BASE_URL`。CLI 不会跟随重定向，请直接填写最终 HTTPS 地址。若使用私有 CA，将 `REQUESTS_CA_BUNDLE` 指向包含受信任 CA 的 PEM 文件。账户初始化与密码重置仅支持本机执行，应先取消远程地址设置。

## 验收与故障排查

先在代理主机检查后端，再从浏览器所在设备检查外部入口。根路径部署时移除第二条命令中的 `/rag`。跨机部署时把第一条命令中的 `127.0.0.1` 换成知识库主机的局域网地址。Windows PowerShell 用户可把 `curl` 写成 `curl.exe`。

```sh
curl -fsS http://127.0.0.1:8900/health
curl -fsS https://kb.example.com:8901/rag/health
```

健康检查成功只说明 HTTP 服务可用。登录后打开 **设置 → 访问**，应显示“已识别可信代理”。“服务识别地址”应等于浏览器中的站点根地址，含自定义端口和实际前缀。“连接来源”是直连后端的代理 IP。再打开“模型与切片”、文件夹、任务和阅读页，核对页面能刷新，刷新浏览器后仍能保留登录。上传测试请使用可丢弃的小文件，核对后再决定是否保存到知识库。

| 现象 | 检查方法 |
|---|---|
| 首页能打开，登录、保存或停用模型返回 403 | 对照浏览器地址检查协议、域名、端口、可信代理列表及请求头。登录失败时，可先用后端本机地址进入设置修正。保留浏览器发来的 `Origin` 和 `X-Requested-With: rag` |
| 登录后又回到登录页，或接口返回 HTML | 检查网关是否重定向了 `/api/v1/`，是否透传 Cookie。检查根地址是否多加或漏掉了前缀，以及外部 HTTPS 是否被识别 |
| 静态文件、文档图片或下载 404 | 对照 `proxy_pass` 末尾的斜杠和 `X-Forwarded-Prefix`。不要让其他站点的静态文件规则拦截知识库路径 |
| 上传返回 413 | 单个文件上限 `uploads.max_mb` 默认 512 MiB。每一级代理和隧道的上限都要足够。Nginx 的 [client_max_body_size](https://nginx.org/en/docs/http/ngx_http_core_module.html#client_max_body_size) 默认只有 1 MiB。示例通过 HTTP/1.1 和 [proxy_request_buffering off](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_request_buffering) 转发上传流 |
| 502、503 或 504 | 对比后端与外部的健康检查，检查代理可达性、防火墙和 Nginx 错误日志。应用返回的 `503 not_ready` 也可能表示模型尚未就绪。慢请求需检查各级超时，示例中 [proxy_read_timeout](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_read_timeout) 为两次读取之间的最长等待时间 |
| 更新或重启后短时断线 | 管理页会重试读取状态。先核对“任务”和“代码更新”中的结果，再决定是否重新提交。网关超时并不能确认之前的写操作失败。网页“关闭服务”后需在服务主机重新启动 |

排查时可对照 Nginx 错误日志、管理页“日志”、服务控制台和数据目录中的 `update.json`。模型错误可查看 `embedding.log` 与 `reranker.log`。分享日志前请移除令牌、会话、搜索词、文件路径等敏感内容。


## 任务事件流

管理页的 `/api/v1/manager/jobs/events` 和专用 Agent 的 `/api/v1/agent/tasks/events` 使用 SSE。它们沿用上述挂载前缀、身份和请求头配置，返回 `X-Accel-Buffering: no`。如果网关覆盖了此响应头，请为这两个路径关闭响应缓冲，并让读取超时长于 15 秒的心跳间隔。Nginx 可在对应代理位置设置 `proxy_buffering off` 和 `proxy_read_timeout 60s`。

首次连接后应立即收到一条 JSON 状态快照。任务页在 4 秒内未收到快照或事件流断开时改用轮询，执行中约 2.5 秒一次，排队或空闲时约 10 秒一次，隐藏页面会暂停。不要将令牌放入 URL。
