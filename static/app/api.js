export class ApiError extends Error {
  constructor(message, status, code, details) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details || {};
  }
}

// 登录后回到现在这一页
export const loginUrl = () => `/login?next=${encodeURIComponent(location.pathname + location.search)}`;

export function toLogin() {
  location.assign(loginUrl());
}

export async function api(path, { method = "GET", body, signal, redirect = true } = {}) {
  const init = { method, signal, headers: { "X-Requested-With": "rag" }, credentials: "same-origin" };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(`/api/v1${path}`, init);
  } catch (e) {
    if (e.name === "AbortError") throw e;
    throw new ApiError("连接不上服务，请确认服务正在运行。", 0, "offline");
  }
  return settle(response.status, await response.json().catch(() => null), redirect);
}

function settle(status, data, redirect) {
  if (status >= 200 && status < 300) return data ?? {};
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
    xhr.open("POST", `/api/v1${path}`);
    xhr.setRequestHeader("X-Requested-With", "rag");
    xhr.setRequestHeader("Content-Type", "application/octet-stream");
    xhr.upload.onprogress = (e) => { if (e.lengthComputable) onprogress?.(e.loaded / e.total); };
    xhr.onload = () => {
      let data = null;
      try { data = JSON.parse(xhr.responseText); } catch { /* 不是 JSON 时按状态码提示 */ }
      try { resolve(settle(xhr.status, data, true)); } catch (e) { reject(e); }
    };
    xhr.onerror = () => reject(new ApiError("上传中断了，请确认服务正在运行。", 0, "offline"));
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
