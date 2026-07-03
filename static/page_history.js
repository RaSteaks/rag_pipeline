/* 检索历史页 */
const historyState = { limit: 20, offset: 0, keyword: "", total: 0 };
let historyTimer = null;

function fmtHistoryTime(ts) {
  if (!Number.isFinite(ts)) return "—";
  const d = new Date(ts * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function fmtLatency(ms) {
  if (ms == null || !Number.isFinite(ms)) return "—";
  return `${(Number(ms) / 1000).toFixed(3)} s`;
}

function renderHistoryTable(data) {
  historyState.total = data.total || 0;
  const tbody = document.querySelector("#historyTable tbody");
  if (!tbody) return;
  tbody.replaceChildren();

  if (!data.enabled) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "td-muted";
    td.textContent = "历史记录存储未启用";
    tr.appendChild(td);
    tbody.appendChild(tr);
  } else if (!data.items || data.items.length === 0) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "td-muted";
    td.textContent = "暂无检索历史";
    tr.appendChild(td);
    tbody.appendChild(tr);
  } else {
    for (const r of data.items) {
      const tr = document.createElement("tr");
      const time = document.createElement("td");
      time.className = "td-mono";
      time.textContent = fmtHistoryTime(r.created_at);
      const query = document.createElement("td");
      query.className = "td-strong history-query-cell";
      query.title = r.query || "";
      query.textContent = r.query || "";
      const topk = document.createElement("td");
      topk.textContent = r.top_k != null ? r.top_k : "—";
      const count = document.createElement("td");
      count.textContent = r.result_count != null ? r.result_count : "—";
      const latency = document.createElement("td");
      latency.textContent = fmtLatency(r.latency_ms);
      const status = document.createElement("td");
      const statusBadge = document.createElement("span");
      statusBadge.className = r.status === "ok" ? "status-yes" : "status-no";
      statusBadge.textContent = r.status === "ok" ? "ok" : "error";
      status.appendChild(statusBadge);
      const actions = document.createElement("td");
      actions.className = "td-actions";
      const viewBtn = document.createElement("button");
      viewBtn.className = "btn btn-ghost btn-sm";
      viewBtn.textContent = "查看";
      viewBtn.addEventListener("click", () => viewHistoryDetail(r.id));
      const delBtn = document.createElement("button");
      delBtn.className = "btn btn-danger btn-sm";
      delBtn.textContent = "删除";
      delBtn.addEventListener("click", () => deleteHistory(r.id));
      actions.append(viewBtn, delBtn);
      tr.append(time, query, topk, count, latency, status, actions);
      tbody.appendChild(tr);
    }
  }

  const limit = historyState.limit;
  const total = historyState.total;
  const offset = historyState.offset;
  const fromIdx = total === 0 ? 0 : offset + 1;
  const toIdx = Math.min(offset + limit, total);
  const pageInfo = document.getElementById("historyPageInfo");
  if (pageInfo) {
    pageInfo.textContent = total === 0 ? "共 0 条" : `第 ${fromIdx}-${toIdx} 条 / 共 ${total} 条`;
  }
  const prevBtn = document.getElementById("historyPrevBtn");
  const nextBtn = document.getElementById("historyNextBtn");
  if (prevBtn) prevBtn.disabled = offset <= 0;
  if (nextBtn) nextBtn.disabled = offset + limit >= total;

  const meta = document.getElementById("historyMeta");
  if (meta) meta.textContent = data.enabled ? "" : "（存储未启用，无法记录或读取历史）";
}

async function refreshHistory() {
  try {
    const pageSizeEl = document.getElementById("historyPageSize");
    const keywordEl = document.getElementById("historyKeyword");
    historyState.limit = parseInt(pageSizeEl?.value, 10) || 20;
    historyState.keyword = (keywordEl?.value || "").trim();
    const params = new URLSearchParams({
      limit: String(historyState.limit),
      offset: String(historyState.offset),
    });
    if (historyState.keyword) params.set("keyword", historyState.keyword);
    const data = await callApi(`/history?${params.toString()}`);
    renderHistoryTable(data);
  } catch (e) {
    const meta = document.getElementById("historyMeta");
    if (meta) meta.textContent = "历史记录加载失败: " + String(e);
  }
}

function historyPrevPage() {
  if (historyState.offset > 0) {
    historyState.offset = Math.max(0, historyState.offset - historyState.limit);
    refreshHistory();
  }
}

function historyNextPage() {
  if (historyState.offset + historyState.limit < historyState.total) {
    historyState.offset += historyState.limit;
    refreshHistory();
  }
}

function openHistoryDetailModal() {
  const m = document.getElementById("historyDetailModal");
  if (m) m.hidden = false;
}

function closeHistoryDetailModal() {
  const m = document.getElementById("historyDetailModal");
  if (m) m.hidden = true;
}

function setHistoryDetailTab(tabName) {
  document.querySelectorAll(".history-tab").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.historyTab === tabName);
  });
  const results = document.getElementById("historyDetailResults");
  const raw = document.getElementById("historyDetailRaw");
  if (results) results.hidden = tabName !== "results";
  if (raw) raw.hidden = tabName !== "raw";
}

async function viewHistoryDetail(id) {
  openHistoryDetailModal();
  setHistoryDetailTab("results");
  const resultsBox = document.getElementById("historyDetailResults");
  const rawBox = document.getElementById("historyDetailRaw");
  const sub = document.getElementById("historyDetailSub");
  const meta = document.getElementById("historyDetailMeta");
  if (resultsBox) resultsBox.replaceChildren();
  if (rawBox) rawBox.textContent = "";
  if (sub) sub.textContent = "加载中…";
  if (meta) meta.textContent = "";
  const delBtn = document.getElementById("historyDetailDeleteBtn");
  if (delBtn) delBtn.dataset.recordId = String(id);
  try {
    const r = await callApi(`/history/${id}`);
    if (r.error) {
      if (sub) sub.textContent = r.error;
      return;
    }
    if (sub) sub.textContent = fmtHistoryTime(r.created_at);
    const rows = [
      `查询: ${r.query}`,
      `Top-K: ${r.top_k != null ? r.top_k : "—"}`,
      `Debug: ${r.debug ? "on" : "off"}`,
      `耗时: ${fmtLatency(r.latency_ms)}`,
      `结果数: ${r.result_count != null ? r.result_count : "—"}`,
      `状态: ${r.status}`,
    ];
    if (r.username) rows.push(`用户: ${r.username}`);
    if (r.client_ip) rows.push(`来源: ${r.client_ip}`);
    if (r.error_message) rows.push(`错误: ${r.error_message}`);
    if (meta) meta.textContent = rows.join("\n");

    if (r.payload && Array.isArray(r.payload.results)) {
      renderResultsInto(r.payload, resultsBox);
    } else if (r.error_message) {
      const empty = document.createElement("div");
      empty.className = "search-empty";
      empty.textContent = `该次调用出错：${r.error_message}`;
      resultsBox?.replaceChildren(empty);
    } else {
      const empty = document.createElement("div");
      empty.className = "search-empty";
      empty.textContent = "无结果数据";
      resultsBox?.replaceChildren(empty);
    }
    if (rawBox) rawBox.textContent = JSON.stringify(r, null, 2);
  } catch (e) {
    if (sub) sub.textContent = "加载失败: " + String(e);
  }
}

function renderResultsInto(data, box) {
  if (!box) return;
  box.replaceChildren();
  if (!data.results || data.results.length === 0) {
    const empty = document.createElement("div");
    empty.className = "search-empty";
    empty.textContent = "未找到相关结果";
    box.appendChild(empty);
    return;
  }
  data.results.forEach((r, i) => {
    const reranked = r.rerank_score != null;
    const scoreVal = reranked ? r.rerank_score : (r.score ?? 0);
    const scoreStr = typeof scoreVal === "number" ? scoreVal.toFixed(4) : "—";
    const srcLabel = reranked ? "reranked" : (r.source || "vector");
    const filePath = r.meta?.source || r.source_file || "";
    const sourceName = r.source_name || r.meta?.source_name || "";

    const item = document.createElement("div");
    item.className = "result-item";
    const header = document.createElement("div");
    header.className = "result-header";
    const rank = document.createElement("div");
    rank.className = "result-rank";
    rank.textContent = String(i + 1);
    header.append(rank, resultChip(srcLabel, srcLabel), resultChip("score", `score: ${scoreStr}`));
    if (sourceName) header.appendChild(resultChip("score", sourceName));
    if (filePath) {
      const path = document.createElement("div");
      path.className = "result-path";
      path.title = filePath;
      path.textContent = filePath;
      header.appendChild(path);
    }
    const text = document.createElement("div");
    text.className = "result-text";
    text.textContent = r.text || "";
    item.append(header, text);
    if (r.meta) {
      const debug = document.createElement("div");
      debug.className = "result-debug";
      debug.textContent = JSON.stringify(r.meta, null, 2);
      item.appendChild(debug);
    }
    box.appendChild(item);
  });
}

async function deleteHistory(id) {
  if (!confirm("确认删除该条检索历史？")) return;
  try {
    await callApi(`/history/${id}`, "DELETE");
    toast("已删除", "success");
    refreshHistory();
  } catch (e) {
    toast("删除失败: " + String(e), "error");
  }
}

async function clearHistory() {
  if (!confirm("确认清空全部检索历史？此操作不可恢复。")) return;
  try {
    const res = await callApi("/history", "DELETE");
    toast(`已清空 ${res.deleted} 条历史`, "success");
    historyState.offset = 0;
    refreshHistory();
  } catch (e) {
    toast("清空失败: " + String(e), "error");
  }
}

async function deleteHistoryFromDetail() {
  const idStr = document.getElementById("historyDetailDeleteBtn")?.dataset.recordId;
  if (!idStr) return;
  const id = parseInt(idStr, 10);
  if (!confirm("确认删除该条检索历史？")) return;
  try {
    await callApi(`/history/${id}`, "DELETE");
    toast("已删除", "success");
    closeHistoryDetailModal();
    refreshHistory();
  } catch (e) {
    toast("删除失败: " + String(e), "error");
  }
}

onAuthReady(() => {
  document.getElementById("refreshHistoryBtn")?.addEventListener("click", () => {
    historyState.offset = 0;
    refreshHistory();
  });
  document.getElementById("historyPrevBtn")?.addEventListener("click", historyPrevPage);
  document.getElementById("historyNextBtn")?.addEventListener("click", historyNextPage);
  document.getElementById("historyPageSize")?.addEventListener("change", () => {
    historyState.offset = 0;
    refreshHistory();
  });
  document.getElementById("historyKeyword")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      historyState.offset = 0;
      refreshHistory();
    }
  });
  document.getElementById("clearHistoryBtn")?.addEventListener("click", clearHistory);
  document.getElementById("closeHistoryDetailBtn")?.addEventListener("click", closeHistoryDetailModal);
  document.getElementById("historyDetailCloseBtn")?.addEventListener("click", closeHistoryDetailModal);
  document.getElementById("historyDetailDeleteBtn")?.addEventListener("click", deleteHistoryFromDetail);
  document.querySelectorAll(".history-tab").forEach((btn) => {
    btn.addEventListener("click", () => setHistoryDetailTab(btn.dataset.historyTab));
  });
  document.getElementById("historyDetailModal")?.addEventListener("click", (event) => {
    if (event.target.id === "historyDetailModal") closeHistoryDetailModal();
  });
  document.addEventListener("dashboard:refresh", refreshHistory);

  refreshHistory();
  historyTimer = setInterval(refreshHistory, 12000);
});
