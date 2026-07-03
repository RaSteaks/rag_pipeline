/* 知识源页：渲染来源表格 + 按源重建。来源数据由 common.js 的 refreshStatus 通过
 * "status:updated" 事件推送，避免重复请求。 */
function updateSourceTable(sources) {
  const tbody = document.querySelector("#sourcesTable tbody");
  if (!tbody) return;
  tbody.replaceChildren();
  for (const s of sources) {
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    name.className = "td-strong";
    name.textContent = s.name || "";
    const path = document.createElement("td");
    path.className = "td-mono";
    path.textContent = s.path || "";
    const enabled = document.createElement("td");
    enabled.appendChild(statusMark(Boolean(s.enabled)));
    const recursive = document.createElement("td");
    recursive.appendChild(statusMark(Boolean(s.recursive)));
    const weight = document.createElement("td");
    weight.textContent = String(s.weight ?? "");
    const types = document.createElement("td");
    for (const type of s.file_types || []) {
      const code = document.createElement("code");
      code.className = "source-type-token";
      code.textContent = type;
      types.appendChild(code);
      types.append(" ");
    }
    tr.append(name, path, enabled, recursive, weight, types);
    tbody.appendChild(tr);
  }

  const select = document.getElementById("sourceName");
  if (select) {
    const enabled = sources.filter((s) => s.enabled);
    select.replaceChildren(...enabled.map((s) => new Option(s.name || "", s.name || "")));
  }
}

async function rebuildSource() {
  const sourceName = document.getElementById("sourceName")?.value;
  if (!sourceName) return;
  toast(`正在重建 ${sourceName}…`, "info");
  updateResultBox({ status: "running", source_name: sourceName, rebuild: true });
  try {
    const data = await callApi("/sync", "POST", { source_name: sourceName, rebuild: true });
    updateResultBox(data);
    toast(`${sourceName} 重建完成`, "success");
    await refreshStatus();
  } catch (e) {
    toast("重建失败: " + String(e), "error");
  }
}

onAuthReady(() => {
  document.addEventListener("status:updated", (e) => {
    updateSourceTable(e.detail?.config?.sources || []);
  });
  document.addEventListener("dashboard:refresh", () => refreshStatus());
  document.getElementById("rebuildSourceBtn")?.addEventListener("click", rebuildSource);
});
