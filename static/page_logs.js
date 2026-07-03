/* 服务日志页 */
const LOG_LEVEL_CLASSES = {
  DEBUG: "log-level-debug",
  INFO: "log-level-info",
  WARNING: "log-level-warning",
  ERROR: "log-level-error",
  CRITICAL: "log-level-critical",
};

function formatLogLine(entry) {
  const t = new Date(entry.ts * 1000).toLocaleTimeString();
  const lvl = entry.level.toUpperCase();
  const frag = document.createDocumentFragment();
  const prefix = document.createElement("span");
  prefix.className = "log-id-time";
  prefix.textContent = `[${entry.id}] ${t} `;
  const level = document.createElement("span");
  level.className = `log-level ${LOG_LEVEL_CLASSES[lvl] || ""}`;
  level.textContent = lvl.padEnd(8, " ");
  const logger = document.createElement("span");
  logger.className = "log-prefix";
  logger.textContent = ` ${entry.logger} | `;
  frag.append(prefix, level, logger, document.createTextNode(entry.message || ""));
  return frag;
}

function updateLogBox(items) {
  const box = document.getElementById("logBox");
  if (!box) return;
  box.replaceChildren();
  items.forEach((entry, index) => {
    if (index > 0) box.append("\n");
    box.appendChild(formatLogLine(entry));
  });
  if (document.getElementById("autoScrollLogs")?.checked) {
    box.scrollTop = box.scrollHeight;
  }
}

async function refreshLogs(force = false) {
  try {
    const level = document.getElementById("logLevel")?.value || "INFO";
    const logs = await callApi(`/logs?limit=400&min_level=${encodeURIComponent(level)}`);
    updateLogBox(logs.items || []);
  } catch (e) {
    if (force) {
      updateLogBox([{ id: 0, ts: Date.now() / 1000, level: "ERROR", logger: "dashboard", message: String(e) }]);
    }
  }
}

let logsTimer = null;

onAuthReady(() => {
  document.getElementById("refreshLogsBtn")?.addEventListener("click", () => refreshLogs(true));
  document.getElementById("logLevel")?.addEventListener("change", () => refreshLogs(true));
  document.addEventListener("dashboard:refresh", () => refreshLogs(false));

  refreshLogs();
  logsTimer = setInterval(refreshLogs, 5000);
});
