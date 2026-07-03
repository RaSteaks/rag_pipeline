/* 配置编辑页 */
function updateConfigSourcePathTable(sources) {
  const tbody = document.querySelector("#sourcePathTable tbody");
  if (!tbody) return;
  tbody.replaceChildren();
  for (const s of sources || []) {
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    name.className = "td-strong";
    name.textContent = s.name || "";
    const pathCell = document.createElement("td");
    const input = document.createElement("input");
    input.className = "source-path-input";
    input.dataset.sourceName = s.name || "";
    input.value = s.path || "";
    pathCell.appendChild(input);
    tr.append(name, pathCell);
    tbody.appendChild(tr);
  }
}

function collectSourcePathUpdates() {
  return Array.from(document.querySelectorAll(".source-path-input")).map((el) => ({
    name: el.getAttribute("data-source-name"),
    path: el.value.trim(),
  }));
}

async function loadConfigEditor() {
  try {
    const data = await callApi("/config/editor");
    if (data.parse_error) {
      toast("配置解析异常，请检查 YAML 原文", "error", 4500);
    }
    const cfg = data.config || {};
    const emb = document.getElementById("embeddingModelInput");
    const rer = document.getElementById("rerankerModelInput");
    if (emb) emb.value = cfg.embedding?.model || "";
    if (rer) rer.value = cfg.reranker?.model || "";
    const authEnabled = document.getElementById("authEnabledInput");
    const authUser = document.getElementById("authUsernameInput");
    const authPass = document.getElementById("authPasswordInput");
    if (authEnabled) authEnabled.checked = Boolean(cfg.auth?.enabled);
    if (authUser) authUser.value = cfg.auth?.username || "admin";
    if (authPass) authPass.value = "";
    updateConfigSourcePathTable(cfg.knowledge_sources || []);
    const rawEditor = document.getElementById("configRawEditor");
    if (rawEditor) rawEditor.value = data.raw_yaml || "";

    const hint = document.getElementById("configFileHint");
    if (hint) {
      hint.textContent = data.exists
        ? `配置文件: ${data.path}`
        : `配置文件不存在，将在保存时创建: ${data.path}`;
    }
  } catch (e) {
    toast("读取配置失败: " + String(e), "error", 4200);
  }
}

async function saveQuickConfig() {
  const embedding_model = document.getElementById("embeddingModelInput")?.value.trim();
  const reranker_model = document.getElementById("rerankerModelInput")?.value.trim();
  const auth_enabled = document.getElementById("authEnabledInput")?.checked;
  const auth_username = document.getElementById("authUsernameInput")?.value.trim();
  const auth_password = document.getElementById("authPasswordInput")?.value;
  const knowledge_sources = collectSourcePathUpdates();

  const payload = {
    embedding_model: embedding_model || null,
    reranker_model: reranker_model || null,
    auth_enabled,
    auth_username: auth_username || null,
    auth_password: auth_password || null,
    knowledge_sources,
  };

  toast("正在保存快速配置…", "info");
  try {
    const res = await callApi("/config/save-quick", "POST", payload);
    if (res.status !== "ok") {
      toast("保存失败: " + (res.message || "未知错误"), "error", 4500);
      updateResultBox(res);
      return;
    }
    updateResultBox(res);
    toast("配置已保存并重载", "success");
    if (res.missing_sources?.length) {
      toast("未匹配知识源: " + res.missing_sources.join(", "), "info", 4200);
    }
    await refreshStatus();
    await loadConfigEditor();
  } catch (e) {
    toast("保存失败: " + String(e), "error", 4500);
  }
}

async function saveRawConfig() {
  const yaml_text = document.getElementById("configRawEditor")?.value;
  if (!yaml_text || !yaml_text.trim()) {
    toast("配置原文为空，已取消", "error", 3000);
    return;
  }
  toast("正在保存配置原文…", "info");
  try {
    const res = await callApi("/config/save-text", "POST", { yaml_text, create_if_missing: true });
    updateResultBox(res);
    if (res.status !== "ok") {
      toast("保存失败: " + (res.message || "未知错误"), "error", 4500);
      return;
    }
    toast("配置原文保存成功，服务已重载", "success");
    await refreshStatus();
    await loadConfigEditor();
  } catch (e) {
    toast("保存失败: " + String(e), "error", 4500);
  }
}

onAuthReady(() => {
  document.querySelectorAll(".loadConfigBtn").forEach((btn) => {
    btn.addEventListener("click", loadConfigEditor);
  });
  document.getElementById("saveQuickConfigBtn")?.addEventListener("click", saveQuickConfig);
  document.getElementById("saveRawConfigBtn")?.addEventListener("click", saveRawConfig);
  document.addEventListener("dashboard:refresh", loadConfigEditor);

  loadConfigEditor();
});
