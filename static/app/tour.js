// 带着看一圈新增的文档：镜头依次移过去，下面的小条说明是哪一份。

import { h, icon, num } from "./dom.js";

const STILL = matchMedia("(prefers-reduced-motion: reduce)");

/* visit(编号) 把镜头移过去；passed(编号) 在离开这一份时调用；open(编号) 打开；end() 在看完或关掉时调用。每一份是 { id, title, note } */
export function createTour({ visit, passed, open, end }) {
  let list = [];
  let now = 0;
  let timer = null;
  let auto = false;
  const count = h("span", { class: "tour-count" });
  const title = h("strong");
  const note = h("span", { class: "meta" });
  const button = (name, label, run, cls = "") => h("button", { type: "button", class: `btn quiet ${cls}`, "aria-label": label, dataset: { tip: label, side: "up" }, onclick: run }, icon(name));
  const prev = button("back", "上一份", () => step(-1));
  const next = button("back", "下一份", () => step(1), "forward");
  const el = h("div", { class: "tour", role: "group", "aria-label": "新增的文档", hidden: true },
    count, h("span", { class: "tour-name", "aria-live": "polite" }, title, note), prev, next,
    h("button", { type: "button", class: "btn", onclick: () => { const { id } = list[now]; stop(); open(id); } }, "打开"),
    button("close", "不看了", () => stop()));

  function show(i) {
    if (i !== now) passed(list[now].id);
    now = i;
    count.textContent = `${num(i + 1)} / ${num(list.length)}`;
    title.textContent = list[i].title;
    note.textContent = list[i].note;
    prev.disabled = !i;
    next.disabled = i === list.length - 1;
    visit(list[i].id);
    clearTimeout(timer);
    if (auto && i < list.length - 1) timer = setTimeout(() => show(i + 1), 3000);
  }
  const step = (by) => { auto = false; show(now + by); };
  function stop() {
    clearTimeout(timer);
    if (el.hidden) return;
    el.hidden = true;
    passed(list[now].id);
    end();
  }
  return {
    el, stop,
    isOpen: () => !el.hidden,
    start(items) { list = items; now = 0; auto = !STILL.matches; el.hidden = false; show(0); },
    hold() { auto = false; clearTimeout(timer); }, // 用户自己动了画面，就不再往下走
  };
}
