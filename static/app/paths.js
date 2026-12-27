// 页面和组件内部使用 /manager、/read/... 等路由。只在进出浏览器时转换一次，
// 即使挂载目录本身叫 /manager，也不会把路由名错当成已有的前缀。
export const basePath = document.documentElement.dataset.basePath || "";

export function sitePath(path) {
  return path.startsWith("/") && !path.startsWith("//") ? basePath + path : path;
}

// 同一域名可以有多个应用。当前挂载目录外的链接由浏览器正常处理。
export function appPath(pathname = location.pathname) {
  if (pathname === basePath) return "/";
  return pathname.startsWith(basePath + "/") ? pathname.slice(basePath.length) : null;
}
