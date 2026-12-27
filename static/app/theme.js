// 在页面绘制前应用阅读偏好，避免闪烁。
(function () {
  var prefs = {};
  try { prefs = JSON.parse(localStorage.getItem("kb.prefs") || "{}") || {}; } catch (e) { /* 存储不可用时使用默认值 */ }
  var root = document.documentElement;
  if (prefs.theme === "light" || prefs.theme === "dark") root.dataset.theme = prefs.theme;
  if (prefs.face === "song") root.dataset.face = "song";
  if (["s", "l", "xl"].indexOf(prefs.size) >= 0) root.dataset.size = prefs.size;
})();
