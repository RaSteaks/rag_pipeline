/* 操作结果页：从 localStorage 读取最近一次操作结果并展示 */
onAuthReady(() => {
  loadStoredResult();
  document.addEventListener("dashboard:refresh", loadStoredResult);
});
