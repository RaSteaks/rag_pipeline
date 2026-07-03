/* ===== RAG Pipeline · shared common logic =====
 * Loaded on every page via base.html. Provides:
 *   - utilities (toast, callApi, formatters, card builders)
 *   - auth flow (checkAuth / login / logout / login screen)
 *   - global topbar actions (sync / rebuild / reload / shutdown / refresh)
 *   - shutdown modal
 *   - status polling for the sidebar status dot + status cards (if present)
 *   - last operation result persistence (localStorage) for the result page
 *
 * Page-specific logic lives in page_*.js and hooks into two events:
 *   - "dashboard:ready"   fired once after auth succeeds
 *   - "dashboard:refresh" fired when the user clicks the topbar 刷新 button
 */

/* ---------- utilities ---------- */
function statusClass(v) {
  if (v === "online") return "ok";
  if (v === "disabled" || v === "unknown") return "muted";
  return "off";
}

function fmtTimeAgo(ts) {
  if (!Number.isFinite(ts)) return "—";
  const diff = Math.max(0, Date.now() / 1000 - ts);
  if (diff < 60) return `${Math.floor(diff)} 秒前`;
  if (diff < 3600) return `${Math.floor(diff / 60)} 分钟前`;
  if (diff < 86400) return `${Math.floor(diff / 3600)} 小时前`;
  return `${Math.floor(diff / 86400)} 天前`;
}

function fmtLatency(ms) {
  if (ms == null || !Number.isFinite(ms)) return "";
  return `${Number(ms).toFixed(0)} ms`;
}

function fmtNum(v) {
  return Number.isFinite(v) ? v.toLocaleString() : "—";
}

function fmtDuration(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  const totalMinutes = Math.max(0, Math.floor(seconds / 60));
  const days = Math.floor(totalMinutes / 1440);
  const hours = Math.floor((totalMinutes % 1440) / 60);
  const minutes = totalMinutes % 60;
  return `${days} Day ${hours} hour ${minutes} min`;
}

function toast(msg, type = "info", duration = 3000) {
  const c = document.getElementById("toastContainer");
  if (!c) return;
  const t = document.createElement("div");
  t.className = `toast ${type}`;
  t.textContent = msg;
  c.appendChild(t);
  setTimeout(() => t.remove(), duration);
}

function card(title, value, cls = "", sub = "") {
  const hasIndicator = ["ok", "off", "muted"].includes(cls);
  const root = document.createElement("div");
  root.className = ["card", cls, sub ? "card-has-sub" : ""].filter(Boolean).join(" ");
  if (hasIndicator) {
    const indicator = document.createElement("div");
    indicator.className = `card-indicator ${cls}`;
    root.appendChild(indicator);
  }
  const label = document.createElement("div");
  label.className = "card-label";
  label.textContent = title;
  const valueEl = document.createElement("div");
  valueEl.className = ["card-value", cls].filter(Boolean).join(" ");
  valueEl.textContent = value;
  root.append(label, valueEl);
  if (sub) {
    const subEl = document.createElement("div");
    subEl.className = "card-sub";
    subEl.textContent = sub;
    root.appendChild(subEl);
  }
  return root;
}

function statusMark(ok) {
  const span = document.createElement("span");
  span.className = ok ? "status-yes" : "status-no";
  span.textContent = ok ? "✓" : "—";
  return span;
}

function resultChip(cls, text) {
  const chip = document.createElement("span");
  const safeClass = String(cls).replace(/[^a-z0-9_-]/gi, "");
  chip.className = ["result-chip", safeClass].filter(Boolean).join(" ");
  chip.textContent = text;
  return chip;
}

/* ---------- API ---------- */
async function callApi(path, method = "GET", body = null) {
  const init = { method, headers: { "Content-Type": "application/json" } };
  if (body) init.body = JSON.stringify(body);
  const r = await fetch(path, init);
  const data = await r.json().catch(() => ({}));
  if (r.status === 401) {
    showLogin();
    throw new Error(data.message || "Login required");
  }
  if (!r.ok) {
    throw new Error(data.error || data.message || `HTTP ${r.status}`);
  }
  return data;
}

/* ---------- auth ---------- */
const AUTH_CACHE_KEY = "rag_auth_ok";

function _cacheAuth(ok) {
  try { sessionStorage.setItem(AUTH_CACHE_KEY, ok ? "1" : "0"); } catch (e) {}
}

function showLogin() {
  document.body.classList.remove("auth-pending");
  document.body.classList.add("auth-login");
  _cacheAuth(false);
  const screen = document.getElementById("loginScreen");
  if (screen) screen.hidden = false;
  document.getElementById("loginPassword")?.focus();
}

function showDashboard(auth = {}) {
  document.body.classList.remove("auth-pending", "auth-login");
  _cacheAuth(true);
  const screen = document.getElementById("loginScreen");
  if (screen) screen.hidden = true;
  const logoutBtn = document.getElementById("logoutBtn");
  if (logoutBtn) logoutBtn.hidden = !auth.enabled;
}

let _authReady = false;
function onAuthReady(fn) {
  if (_authReady) fn();
  else document.addEventListener("dashboard:ready", fn, { once: true });
}

async function checkAuth() {
  try {
    const data = await callApi("/auth/me");
    if (data.authenticated) {
      showDashboard(data);
      return true;
    }
  } catch (e) {
    /* fall through to login */
  }
  showLogin();
  return false;
}

async function login(event) {
  event?.preventDefault();
  const btn = document.getElementById("loginBtn");
  const err = document.getElementById("loginError");
  const username = document.getElementById("loginUsername").value.trim();
  const password = document.getElementById("loginPassword").value;
  if (err) err.textContent = "";
  btn.disabled = true;
  try {
    const res = await callApi("/auth/login", "POST", { username, password });
    showDashboard({ enabled: res.enabled !== false });
    document.getElementById("loginPassword").value = "";
    await _startCommon();
  } catch (e) {
    if (err) err.textContent = "用户名或密码不正确";
  } finally {
    btn.disabled = false;
  }
}

async function logout() {
  try {
    await callApi("/auth/logout", "POST");
  } catch (e) {
    /* ignore */
  }
  _authReady = false;
  showLogin();
}

/* ---------- last operation result (persisted for the result page) ---------- */
const RESULT_KEY = "rag_last_result";

function updateResultBox(data) {
  try {
    localStorage.setItem(RESULT_KEY, JSON.stringify(data));
  } catch (e) { /* ignore quota errors */ }
  const box = document.getElementById("resultBox");
  if (box) box.textContent = JSON.stringify(data, null, 2);
}

function loadStoredResult() {
  const box = document.getElementById("resultBox");
  if (!box) return;
  try {
    const raw = localStorage.getItem(RESULT_KEY);
    box.textContent = raw ? JSON.stringify(JSON.parse(raw), null, 2) : "{}";
  } catch (e) {
    box.textContent = "{}";
  }
}

/* ---------- status (sidebar dot + cards if present) ---------- */
function _fillGrid(id, cards) {
  const grid = document.getElementById(id);
  if (grid) grid.replaceChildren(...cards);
}

function _updateSyncBanner(status) {
  const banner = document.getElementById("syncBanner");
  const text = document.getElementById("syncBannerText");
  if (!banner) return;
  const sync = status.sync || {};
  const image = status.image_indexing || {};
  const busy = sync.running || (image.pending_jobs || 0) > 0 || (image.active_jobs || 0) > 0;
  if (!busy) {
    banner.hidden = true;
    return;
  }
  const parts = [];
  if (sync.running) parts.push(`同步中（${sync.mode || "running"}）`);
  if ((image.pending_jobs || 0) > 0 || (image.active_jobs || 0) > 0) {
    parts.push(`图片描述 pending=${image.pending_jobs || 0} active=${image.active_jobs || 0}`);
  }
  if (text) text.textContent = parts.join(" · ") || "处理中…";
  banner.hidden = false;
}

function updateCards(status) {
  _updateSyncBanner(status);

  // 服务健康
  const embLatency = fmtLatency(status.embedding?.latency_ms);
  const rerSub = status.reranker?.circuit ? `熔断器: ${status.reranker.circuit}` : "";
  _fillGrid("cardsHealth", [
    card("API 状态",  status.api?.status || "—",      statusClass(status.api?.status)),
    card("运行时长",  fmtDuration(status.api?.uptime_seconds)),
    card("Embedding", status.embedding?.status || "—", statusClass(status.embedding?.status), embLatency),
    card("Reranker",  status.reranker?.status || "—",  statusClass(status.reranker?.status), rerSub),
  ]);

  // 索引概览
  const idx = status.indexes || {};
  const cfg = status.config || {};
  const fileSub = `${cfg.enabled_source_count ?? 0}/${cfg.source_count ?? 0} 知识源`;
  const bm25Sub = idx.bm25_ready ? `${fmtNum(idx.bm25_docs)} docs` : "未构建";
  _fillGrid("cardsIndex", [
    card("Chroma Chunks", fmtNum(idx.chroma_chunks)),
    card("已索引文件",    fmtNum(idx.indexed_files), "", fileSub),
    card("BM25",          idx.bm25_ready ? "ready" : "未就绪", idx.bm25_ready ? "ok" : "off", bm25Sub),
    card("检索历史",      fmtNum(idx.history_count)),
  ]);

  // 运行状态
  const w = status.watcher || {};
  const watchSub = w.enabled ? (w.running ? "监听中" : "已启用但未运行") : "已禁用";
  const sync = status.sync || {};
  const image = status.image_indexing || {};
  let taskValue = "idle", taskCls = "muted", taskSub = "无运行任务";
  if (sync.running) {
    taskValue = "running"; taskCls = "ok"; taskSub = `模式: ${sync.mode || "sync"}`;
  } else if ((image.pending_jobs || 0) > 0 || (image.active_jobs || 0) > 0) {
    taskValue = "running"; taskCls = "ok";
    taskSub = `图片 pending=${image.pending_jobs || 0} active=${image.active_jobs || 0}`;
  }
  const sd = status.shutdown || {};
  const shutdownSub = sd.requested ? `原因: ${sd.reason || "—"}` : "无请求";
  const lastSync = status.last_sync || {};
  const lastSyncSub = lastSync.result?.status ? `结果: ${lastSync.result.status}` : "—";
  _fillGrid("cardsRuntime", [
    card("文件监听",  w.running ? "running" : "stopped", w.running ? "ok" : "off", watchSub),
    card("索引任务",  taskValue, taskCls, taskSub),
    card("关闭请求",  sd.requested ? "pending" : "idle", sd.requested ? "muted" : "", shutdownSub),
    card("上次同步",  fmtTimeAgo(lastSync.at), "", lastSyncSub),
  ]);
}

async function refreshStatus() {
  try {
    const status = await callApi("/status");
    updateCards(status);
    if (status.last_sync?.result) updateResultBox(status.last_sync.result);
    const dot = document.getElementById("globalStatus");
    const txt = document.getElementById("globalStatusText");
    if (status.api.status === "online") {
      if (dot) dot.className = "status-dot online";
      if (txt) txt.textContent = "服务正常";
    } else {
      if (dot) dot.className = "status-dot error";
      if (txt) txt.textContent = "服务异常";
    }
    document.dispatchEvent(new CustomEvent("status:updated", { detail: status }));
  } catch (e) {
    updateResultBox({ error: String(e) });
    const dot = document.getElementById("globalStatus");
    const txt = document.getElementById("globalStatusText");
    if (dot) dot.className = "status-dot error";
    if (txt) txt.textContent = "连接失败";
  }
}

/* ---------- global operations ---------- */
async function runSync(rebuild) {
  toast(rebuild ? "全量重建启动中…" : "增量同步启动中…", "info");
  updateResultBox({ status: "running", rebuild });
  try {
    const data = await callApi("/sync", "POST", { rebuild });
    updateResultBox(data);
    toast(data.status === "ok" ? "同步完成" : "同步已完成（请检查结果）", data.status === "ok" ? "success" : "info");
    await refreshStatus();
    document.dispatchEvent(new CustomEvent("dashboard:refresh"));
  } catch (e) {
    toast("同步失败: " + String(e), "error");
  }
}

async function reloadConfig() {
  toast("正在重载配置…", "info");
  updateResultBox({ status: "running", action: "reload-config" });
  try {
    const data = await callApi("/reload-config", "POST");
    updateResultBox(data);
    toast("配置已重载", "success");
    await refreshStatus();
    document.dispatchEvent(new CustomEvent("dashboard:refresh"));
  } catch (e) {
    toast("配置重载失败: " + String(e), "error");
  }
}

/* ---------- shutdown / restart modal ---------- */
function getServiceAction() {
  return document.querySelector('input[name="serviceAction"]:checked')?.value || "shutdown";
}

function updateServiceActionUi() {
  const action = getServiceAction();
  const isRestart = action === "restart";
  const title = document.getElementById("shutdownModalTitle");
  const sub = document.getElementById("shutdownModalSub");
  const btn = document.getElementById("confirmShutdownBtn");
  const btnText = document.getElementById("confirmShutdownText");
  if (title) title.textContent = isRestart ? "重启 RAG 服务" : "关闭 RAG 服务";
  if (sub) {
    sub.textContent = isRestart
      ? "系统会等待索引任务结束，然后在当前进程内重新启动服务。"
      : "系统会先停止文件监听，并等待正在运行的索引任务结束。";
  }
  if (btn) btn.className = isRestart ? "btn btn-warn" : "btn btn-danger";
  if (btnText) btnText.textContent = isRestart ? "确认重启" : "确认关闭";
}

function openShutdownDialog() {
  const modal = document.getElementById("shutdownModal");
  if (!modal) return;
  modal.hidden = false;
  const shutdownAction = document.querySelector('input[name="serviceAction"][value="shutdown"]');
  if (shutdownAction) shutdownAction.checked = true;
  document.getElementById("shutdownForce").checked = false;
  document.getElementById("shutdownWait").checked = true;
  document.getElementById("shutdownTimeout").value = "300";
  document.getElementById("confirmShutdownBtn").disabled = false;
  document.getElementById("shutdownStateNote").textContent = "正在读取当前索引状态…";
  updateServiceActionUi();
  refreshShutdownState();
}

function closeShutdownDialog() {
  const modal = document.getElementById("shutdownModal");
  if (modal) modal.hidden = true;
}

function formatShutdownState(status) {
  const sync = status.sync || {};
  const image = status.image_indexing || {};
  const rows = [
    `sync: ${sync.running ? sync.mode || "running" : "idle"}`,
    `image_jobs: pending=${image.pending_jobs || 0}, active=${image.active_jobs || 0}`,
  ];
  if (status.shutdown?.requested) rows.push("shutdown: requested");
  return rows.join("\n");
}

async function refreshShutdownState() {
  try {
    const status = await callApi("/status");
    const note = document.getElementById("shutdownStateNote");
    if (note) note.textContent = formatShutdownState(status);
  } catch (e) {
    const note = document.getElementById("shutdownStateNote");
    if (note) note.textContent = "status: unavailable";
  }
}

async function submitServicePowerAction() {
  const action = getServiceAction();
  const isRestart = action === "restart";
  const btn = document.getElementById("confirmShutdownBtn");
  const wait_for_indexing = document.getElementById("shutdownWait").checked;
  const force = document.getElementById("shutdownForce").checked;
  const timeout_seconds = Math.max(0, Math.min(3600, parseInt(document.getElementById("shutdownTimeout").value, 10) || 0));
  const endpoint = isRestart ? "/restart" : "/shutdown";
  const actionLabel = isRestart ? "重启" : "关闭";

  btn.disabled = true;
  toast(`正在提交${actionLabel}请求…`, "info", 2500);
  updateResultBox({ status: "running", action, wait_for_indexing, timeout_seconds, force });

  try {
    const res = await callApi(endpoint, "POST", {
      wait_for_indexing,
      timeout_seconds,
      force,
      reason: `dashboard-${action}`,
    });
    updateResultBox(res);
    document.getElementById("shutdownStateNote").textContent = JSON.stringify(res.indexing || {}, null, 2);

    if (res.status === "shutting_down" || res.status === "restarting") {
      toast(isRestart ? "服务正在重启" : "服务正在关闭", "success", 4000);
      setTimeout(refreshStatus, 1200);
      return;
    }
    toast(res.message || `${actionLabel}请求未执行`, "error", 4500);
    btn.disabled = false;
  } catch (e) {
    toast(`${actionLabel}请求失败: ` + String(e), "error", 4500);
    updateResultBox({ error: String(e), action });
    btn.disabled = false;
  }
}

/* ---------- nav prefetch + same-page guard ---------- */
const _prefetched = new Set();

function _prefetchPage(href) {
  if (_prefetched.has(href)) return;
  _prefetched.add(href);
  const link = document.createElement("link");
  link.rel = "prefetch";
  link.href = href;
  document.head.appendChild(link);
}

document.querySelectorAll(".nav-item").forEach((item) => {
  const href = item.getAttribute("href");
  if (!href || href === "#") return;
  // Prefetch on hover/focus so the target page is already in cache when clicked.
  item.addEventListener("pointerenter", () => _prefetchPage(href));
  item.addEventListener("focusin", () => _prefetchPage(href));
  // Prevent full reload when the user clicks the nav item pointing at the
  // current page (avoids a pointless white flash + re-fetch).
  item.addEventListener("click", (event) => {
    if (href === window.location.pathname) {
      event.preventDefault();
      // Still trigger a data refresh so the click feels responsive.
      document.dispatchEvent(new CustomEvent("dashboard:refresh"));
    }
  });
});

/* ---------- common bootstrap ---------- */
let _commonStarted = false;
let _statusTimer = null;

async function _startCommon() {
  if (_commonStarted) return;
  _commonStarted = true;
  _authReady = true;
  document.dispatchEvent(new CustomEvent("dashboard:ready"));
  _statusTimer = setInterval(refreshStatus, 8000);
  await refreshStatus();
}

/* ---------- global event wiring ---------- */
document.getElementById("loginForm")?.addEventListener("submit", login);
document.getElementById("logoutBtn")?.addEventListener("click", logout);

document.getElementById("refreshStatusBtn")?.addEventListener("click", () => {
  refreshStatus();
  document.dispatchEvent(new CustomEvent("dashboard:refresh"));
});
document.getElementById("syncIncrementalBtn")?.addEventListener("click", () => runSync(false));
document.getElementById("syncRebuildBtn")?.addEventListener("click", () => runSync(true));
document.getElementById("reloadConfigBtn")?.addEventListener("click", reloadConfig);
document.getElementById("openShutdownBtn")?.addEventListener("click", openShutdownDialog);
document.getElementById("closeShutdownBtn")?.addEventListener("click", closeShutdownDialog);
document.getElementById("cancelShutdownBtn")?.addEventListener("click", closeShutdownDialog);
document.getElementById("confirmShutdownBtn")?.addEventListener("click", submitServicePowerAction);
document.querySelectorAll('input[name="serviceAction"]').forEach((input) => {
  input.addEventListener("change", updateServiceActionUi);
});
document.getElementById("shutdownModal")?.addEventListener("click", (event) => {
  if (event.target.id === "shutdownModal") closeShutdownDialog();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    if (!document.getElementById("shutdownModal")?.hidden) closeShutdownDialog();
    if (!document.getElementById("historyDetailModal")?.hidden) {
      document.getElementById("historyDetailModal").hidden = true;
    }
  }
});

/* ---------- boot ---------- */
checkAuth().then((ok) => {
  if (ok) _startCommon();
});
