import { appPath, sitePath } from "./paths.js";

export class ApiError extends Error {
  constructor(message, status, code, details) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details || {};
  }
}

// next 是浏览器将要打开的完整站内路径，包含部署前缀、查询串和锚点。
export const loginUrl = () => `/login?next=${encodeURIComponent(sitePath(appPath()) + location.search + location.hash)}`;

export function toLogin() {
  location.assign(sitePath(loginUrl()));
}

// 服务自己也会用 503 返回业务错误，例如模型未就绪。仅断网和网关失败需要重连。
export function isOffline(error) {
  return error.status === 0 || error.code === "gateway_unavailable";
}

export async function api(path, { method = "GET", body, signal, redirect = true } = {}) {
  const init = { method, signal, headers: { "X-Requested-With": "rag" }, credentials: "same-origin" };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let response, text;
  try {
    response = await fetch(sitePath(`/api/v1${path}`), init);
    text = await response.text();
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("连接不上服务，请确认服务正在运行。", 0, "offline");
  }
  // WebKit 的 response.json() 对 HTML 也可能抛出 TypeError，须与真实断网区分。
  let data = null;
  try { data = JSON.parse(text); } catch { /* 代理错误页由 HTTP 状态码判断 */ }
  return settle(response.status, data, redirect);
}

function settle(status, data, redirect) {
  if (status === 204) return {};
  if (status >= 200 && status < 300) {
    // 代理的登录页或兜底 HTML 可能也返回 200，不能当作保存或上传成功。
    if (data == null) throw new ApiError("接口没有返回有效数据，请检查反向代理的路径和登录设置。", status, "invalid_response");
    return data;
  }
  if (!data?.error?.code) {
    if ([502, 503, 504].includes(status)) {
      throw new ApiError(`网关暂时无法连接服务（${status}）。如已提交操作，请先确认执行结果。`, status, "gateway_unavailable");
    }
    if (status === 413) throw new ApiError("请求超过网关允许的大小（413），请检查反向代理的上传限制。", status, "gateway_too_large");
  }
  const code = data?.error?.code || `http_${status}`;
  if (status === 401 && code === "login_required" && redirect) {
    toLogin();
    return new Promise(() => {}); // 页面即将跳转
  }
  throw new ApiError(data?.error?.message || `请求失败（${status}）`, status, code, data?.error);
}

// 上传原始文件。fetch 拿不到上传进度，所以用 XMLHttpRequest
export function upload(path, file, { onprogress, signal } = {}) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", sitePath(`/api/v1${path}`));
    xhr.responseType = "json";
    xhr.setRequestHeader("X-Requested-With", "rag");
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onprogress?.(e.loaded / e.total); };
    xhr.onload = () => {
      try { resolve(settle(xhr.status, xhr.response, true)); } catch (e) { reject(e); }
    };
    // 代理在文件传完前拒收时，浏览器有时只能报告连接中断，读不到 413。
    xhr.onerror = () => reject(new ApiError("上传中断，请检查服务连接和反向代理的上传大小限制。", 0, "offline"));
    xhr.onabort = () => reject(new DOMException("", "AbortError"));
    signal?.addEventListener("abort", () => xhr.abort());
    xhr.send(file);
  });
}

export function query(values) {
  const q = new URLSearchParams();
  for (const [key, value] of Object.entries(values)) {
    if (value !== undefined && value !== null && value !== "") q.set(key, value);
  }
  const text = q.toString();
  return text ? `?${text}` : "";
}
