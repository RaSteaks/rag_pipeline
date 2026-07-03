/* 搜索测试页 */
function renderResults(data, debugEnabled = false) {
  const box = document.getElementById("searchResults");
  const meta = document.getElementById("searchMeta");
  if (!box || !meta) return;

  if (!data.results || data.results.length === 0) {
    renderSearchEmpty("未找到相关结果", "32");
    meta.textContent = "";
    return;
  }

  meta.textContent = `共 ${data.count} 条结果`;
  box.replaceChildren();
  data.results.forEach((r, i) => {
    const reranked = r.rerank_score != null;
    const scoreVal = reranked ? r.rerank_score : (r.score ?? 0);
    const scoreStr = typeof scoreVal === "number" ? scoreVal.toFixed(4) : "—";
    const srcType = reranked ? "reranked" : (r.source || "vector");
    const srcLabel = reranked ? "reranked" : srcType;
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
    if (debugEnabled && r.meta) {
      const debug = document.createElement("div");
      debug.className = "result-debug";
      debug.textContent = JSON.stringify(r.meta, null, 2);
      item.appendChild(debug);
    }
    box.appendChild(item);
  });
}

function renderSearchEmpty(message, iconSize = "24") {
  const box = document.getElementById("searchResults");
  if (!box) return;
  const empty = document.createElement("div");
  empty.className = "search-empty";
  const svgNs = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNs, "svg");
  svg.setAttribute("width", iconSize);
  svg.setAttribute("height", iconSize);
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "1.5");
  const circle = document.createElementNS(svgNs, "circle");
  circle.setAttribute("cx", "11");
  circle.setAttribute("cy", "11");
  circle.setAttribute("r", "8");
  const line = document.createElementNS(svgNs, "line");
  line.setAttribute("x1", "21");
  line.setAttribute("y1", "21");
  line.setAttribute("x2", "16.65");
  line.setAttribute("y2", "16.65");
  svg.append(circle, line);
  empty.appendChild(svg);
  empty.append(document.createTextNode(message));
  box.replaceChildren(empty);
}

async function runSearch() {
  const query = document.getElementById("searchQuery")?.value.trim();
  if (!query) return;

  const top_k = parseInt(document.getElementById("searchTopK").value, 10);
  const debug = document.getElementById("searchDebug").checked;
  const btn = document.getElementById("searchBtn");
  const meta = document.getElementById("searchMeta");

  btn.disabled = true;
  meta.textContent = "搜索中…";
  renderSearchEmpty("正在检索…");

  try {
    const data = await callApi("/search", "POST", { query, top_k, debug });
    if (data.error) {
      toast("搜索失败: " + data.error, "error");
      renderSearchEmpty(`搜索出错: ${data.error}`);
      meta.textContent = "";
    } else {
      renderResults(data, debug);
    }
  } catch (e) {
    toast("搜索请求失败: " + String(e), "error");
    renderSearchEmpty(`请求失败: ${String(e)}`);
    meta.textContent = "";
  } finally {
    btn.disabled = false;
  }
}

onAuthReady(() => {
  document.getElementById("searchBtn")?.addEventListener("click", runSearch);
  document.getElementById("searchQuery")?.addEventListener("keydown", (event) => {
    if (event.key === "Enter") runSearch();
  });
});
