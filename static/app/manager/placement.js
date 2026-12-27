// 所有设备数据都来自运行 llama-server 的电脑。连线只修改草稿，提交仍走模型检测任务。
import { api, query } from "../api.js";
import { h, put, bytes, field } from "../dom.js";
import { pile } from "../glass.js";
import { action } from "./common.js";

const targets = ["gpu", "cpu"];
const endpoint = "/manager/models/placement";
const reserveDefault = 1024;

function svgElement(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attrs)) el.setAttribute(name, value);
  return el;
}

function hardwareIcon(kind) {
  const graphic = svgElement("svg", { viewBox: "0 0 48 40", "aria-hidden": true, class: "chip-art" });
  const outline = kind === "gpu"
    ? "M3 5h3v26m0-23h36a3 3 0 0 1 3 3v16a3 3 0 0 1-3 3H6Zm7 22v4h8v-4m4 0v4h13v-4"
    : "M13 6h22a3 3 0 0 1 3 3v22a3 3 0 0 1-3 3H13a3 3 0 0 1-3-3V9a3 3 0 0 1 3-3ZM17 13h14v14H17Z";
  graphic.append(svgElement("path", { d: outline, fill: "currentColor", "fill-opacity": ".12" }));
  if (kind === "gpu") {
    for (const cx of [17, 34]) {
      graphic.append(svgElement("circle", { cx, cy: 19, r: 6.5 }));
      for (let angle = 0; angle < 360; angle += 90) {
        graphic.append(svgElement("path", { d: `M${cx} 19q-1.5-3 1.5-4.5`, transform: `rotate(${angle} ${cx} 19)` }));
      }
    }
  } else {
    for (let i = 15; i <= 33; i += 6) {
      graphic.append(svgElement("path", { d: `M${i} 2v4m0 28v4M6 ${i - 4}h4m28 0h4` }));
    }
  }
  return graphic;
}

// 机型、字体、横竖屏都会改变节点位置。以端口中心为准，让曲线和鼠标使用同一坐标系。
function diagram(labels, connect) {
  const wires = svgElement("svg", { class: "device-wires", "aria-hidden": true });
  const sources = labels.map((label, i) => h("button", {
    type: "button", class: "model-source", dataset: { source: i },
    onclick: () => select(i),
  }, pile(label.startsWith("Reranker") ? 4 : 0, 4), h("span", { class: "node-copy" }, h("strong", {}, label),
    h("span", { class: "node-name" }), h("span", { class: "hint" })), h("span", { class: "port" })));
  const sinks = targets.map((kind, i) => h("button", {
    type: "button", class: "device-target", dataset: { device: kind },
    onclick: () => connect(active, kind),
  }, h("span", { class: "port" }), hardwareIcon(kind), h("span", { class: "node-copy" },
    h("strong", {}, i ? "CPU · 系统内存" : "GPU · 显存"), h("span", { class: "node-name" }, "正在读取设备"),
    h("span", { class: "capacity" }, h("span")), h("span", { class: "hint" }))));
  const connections = sources.map((source, i) => sinks.map((sink, j) => {
    const line = svgElement("path", { class: "device-line", "data-device": targets[j] });
    const handle = svgElement("path", { class: "wire-handle", "data-source": i });
    wires.append(line, handle);
    return { line, handle, from: source.querySelector(".port"), to: sink.querySelector(".port") };
  }));
  const draft = svgElement("path", { class: "moving-wire" });
  wires.append(draft);
  const root = h("div", { class: "device-map" }, wires,
    h("div", { class: "model-sources" }, sources), h("div", { class: "device-targets" }, sinks));
  let active = 0;
  let drag;
  function select(index) {
    active = index;
    sources.forEach((node, i) => node.setAttribute("aria-pressed", String(i === active)));
    connections.forEach((paths, i) => paths.forEach(({ line }) => line.classList.toggle("selected", i === active)));
  }
  select(0);
  function curve(port, tip) {
    const bounds = root.getBoundingClientRect();
    const rect = port.getBoundingClientRect();
    const x = rect.left + rect.width / 2 - bounds.left;
    const y = rect.top + rect.height / 2 - bounds.top;
    const endX = tip.x - bounds.left;
    const endY = tip.y - bounds.top;
    const dx = (endX - x) * 0.46;
    return `M ${x} ${y} C ${x + dx} ${y}, ${endX - dx} ${endY}, ${endX} ${endY}`;
  }
  const observer = new ResizeObserver(() => {
    for (const wire of connections.flat()) {
      const rect = wire.to.getBoundingClientRect();
      const d = curve(wire.from, { x: rect.left + rect.width / 2, y: rect.top + rect.height / 2 });
      wire.line.setAttribute("d", d);
      wire.handle.setAttribute("d", d);
    }
  });
  for (const node of [root, ...sources, ...sinks]) observer.observe(node);

  // 同时支持拖动模型本身和重接已有的线。只在放到设备上时才改变策略。
  root.addEventListener("pointerdown", (e) => {
    const node = e.target.closest("[data-source]");
    if (!node || !e.isPrimary || e.button !== 0) return;
    const i = Number(node.dataset.source);
    if (sources[i].disabled) return;
    select(i);
    node.setPointerCapture(e.pointerId);
    drag = { pointer: e.pointerId, x: e.clientX, y: e.clientY, icon: node === sources[i] && node.querySelector(".pile") };
  });
  const targetAt = (e) => {
    const button = document.elementFromPoint(e.clientX, e.clientY)?.closest("button[data-device]");
    return sinks.includes(button) && !button.disabled ? button : null;
  };
  root.addEventListener("pointermove", (e) => {
    if (drag?.pointer !== e.pointerId) return;
    const x = e.clientX - drag.x, y = e.clientY - drag.y;
    if (!drag.moving && Math.hypot(x, y) < 5) return;
    drag.moving = true;
    root.classList.add("connecting");
    const target = targetAt(e);
    for (const sink of sinks) sink.classList.toggle("drop-here", sink === target);
    draft.setAttribute("d", curve(connections[active][0].from, { x: e.clientX, y: e.clientY }));
    if (drag.icon) drag.icon.style.transform = `translate(${x}px,${y}px)`;
  });
  function release(e) {
    if (drag?.pointer !== e.pointerId) return;
    const target = drag.moving && e.type === "pointerup" && targetAt(e);
    if (drag.icon) drag.icon.style.transform = "";
    drag = null;
    root.classList.remove("connecting");
    for (const sink of sinks) sink.classList.remove("drop-here");
    draft.removeAttribute("d");
    if (target) connect(active, target.dataset.device);
  }
  for (const event of ["pointerup", "pointercancel", "lostpointercapture"]) root.addEventListener(event, release);

  function model(index, name, note, fraction, disabled = false) {
    const node = sources[index];
    node.disabled = disabled;
    node.title = name;
    node.querySelector(".node-name").textContent = name;
    node.querySelector(".hint").textContent = note;
    connections[index].forEach(({ line }, i) => {
      const share = i === 0 ? fraction : 1 - fraction;
      const amount = fraction == null ? 0 : share;
      line.classList.toggle("attached", amount > 0);
      line.style.strokeWidth = amount ? 2 + 3 * amount : 1.5;
    });
    if (sources[active].disabled) {
      const other = sources.findIndex((s) => !s.disabled);
      if (other >= 0) select(other);
    }
    for (const sink of sinks) sink.disabled = sources[active].disabled;
  }

  function devices(snapshot, gpu) {
    const multiple = !gpu && snapshot?.devices.length > 1;
    const card = multiple ? null : gpu || snapshot?.devices[0];
    const ram = snapshot?.ram;
    const unavailable = snapshot?.status === "missing" ? "未找到 llama-server" : "显存信息不可用";
    for (const [i, item] of [card, ram].entries()) {
      const sink = sinks[i];
      sink.querySelector("strong").textContent = i ? "CPU · 系统内存" : "GPU · 显存";
      if (!i && card?.shared) sink.querySelector("strong").textContent = "GPU · 统一内存";
      sink.querySelector(".node-name").textContent = i ? "服务所在电脑" : card?.name || unavailable;
      if (!i && snapshot?.status === "cpu") sink.querySelector(".node-name").textContent = "当前仅检测到 CPU";
      sink.querySelector(".hint").textContent = item
        ? `可用 ${bytes(item.available_bytes)} / ${bytes(item.total_bytes)}`.replaceAll(" GB", "\u00a0GB")
        : "容量未知";
      if (!i && multiple) {
        sink.querySelector(".node-name").textContent = `${snapshot.devices.length} 个设备 · 部署时选择`;
        sink.querySelector(".hint").textContent = snapshot.devices.map((d) => `${d.id} 可用 ${bytes(d.available_bytes)}`).join(" · ");
      }
      const bar = sink.querySelector(".capacity");
      bar.hidden = !item?.total_bytes;
      if (!bar.hidden) bar.firstChild.style.width = `${100 * item.available_bytes / item.total_bytes}%`;
    }
  }
  return { root, model, devices, close: () => observer.disconnect() };
}

export function deploymentMap(ctx, choose) {
  const roles = ["embedding", "reranker"];
  let data;
  let reading = 0;
  const board = diagram(["Embedding", "Reranker"], (i, target) => choose(roles[i], data, target));
  ctx.onCleanup(board.close);
  const note = h("p", { class: "hint" });
  const refresh = async () => {
    const id = ++reading;
    try {
      const memory = await ctx.get(endpoint);
      if (!ctx.current() || id !== reading) return;
      board.devices(memory);
      note.textContent = memory.devices.some((d) => d.shared) ? "GPU 和 CPU 共用统一内存，切换计算位置不会增加可用内存。" : "";
    } catch (e) {
      if (e.name === "AbortError" || id !== reading) return;
      board.devices(null);
      note.textContent = `未能读取服务器内存。${e.message}`;
    }
  };
  const root = h("section", { class: "panel deployment", hidden: true },
    h("div", { class: "row" }, h("h2", {}, "模型部署"), action("刷新内存", refresh)),
    h("p", { class: "meta" }, "把模型或连线拖到设备，或先点模型再点设备。确认前不会中断服务。"),
    board.root, note);
  function show(state) {
    data = state;
    root.hidden = false;
    roles.forEach((role, i) => {
      const candidate = role === "embedding" && data.candidate?.model;
      const model = candidate || data[role];
      const p = model.profile;
      const remote = model.runtime === "external";
      const busy = model.state === "loading" || model.state === "stopped";
      let label = "选择本地模型";
      let fraction = null;
      if (remote) label = "外部服务管理";
      else if (busy) label = model.state === "loading" ? "正在加载" : "已暂停";
      else if (model.state === "failed") label = "加载失败";
      else if (model.state === "disabled") label = "已停用";
      else if (p) {
        const limit = p.gpu_layer_limit;
        if (limit === 0) { fraction = 0; label = "仅 CPU"; }
        else if (p.offload_total) {
          fraction = p.offloaded_layers / p.offload_total;
          label = `GPU 已加载 ${p.offloaded_layers} / ${p.offload_total} 层`;
        } else if (limit > 0) {
          fraction = p.n_layer ? Math.min(1, limit / (p.n_layer + 1)) : 1;
          label = `GPU 上限 ${limit} 层`;
        } else { fraction = 1; label = "GPU 优先 · 自动"; }
      }
      if (p?.gpu_device_used && fraction) label += ` · ${p.gpu_device_used}`;
      board.model(i, model.name || "尚未选择", (candidate ? "候选 · " : "") + label, fraction, remote || busy);
    });
    refresh();
  }
  return { root, show };
}

// 拖动分层条只查本地的累计权重表。选择另一份 GGUF、设备或专家策略时才请求新估算。
export function placementEditor(label, setLimit) {
  const board = diagram([label], (_, target) => setLimit(target === "cpu" ? 0 : -1));
  const gpuText = h("strong", { class: "gpu-text" });
  const cpuText = h("strong", { class: "cpu-text" });
  const slider = h("input", {
    type: "range", min: "0", step: "1", "aria-label": "分配到 GPU 的层数",
    oninput: () => setLimit(slider.valueAsNumber),
  });
  const auto = h("button", { type: "button", class: "btn quiet", onclick: () => {
    key = "";
    if (limit === -1) sample();
    else setLimit(-1);
  } });
  const summary = h("p", { class: "hint", role: "status" });
  const warning = h("p", { class: "notice warn", hidden: true });
  const select = h("select", { "aria-label": "GPU 设备", onchange: () => { device = select.value; sample(); } });
  const deviceField = field("GPU 设备", select);
  const reserve = h("input", { type: "number", "aria-label": "预留显存（MiB）", min: "0", max: "65536", step: "1", required: true, onchange: () => sample() });
  const reserveField = field("预留显存（MiB）", reserve, "为运行缓冲区和其他程序留出空间。");
  const controls = h("div", { class: "memory-options" }, deviceField, reserveField);
  const root = h("div", { class: "placement-editor" }, board.root,
    h("div", { class: "split-line" }, gpuText, auto, cpuText), slider, summary, warning, controls);
  let model, limit, experts, device, snapshot, controller, problem;
  let key = "";

  function paint() {
    if (!model || root.hidden) return;
    const plan = snapshot?.plan;
    const gpu = snapshot?.devices.find((d) => d.id === plan?.device);
    // 分层条沿用 llama.cpp 对输出层的计数，GGUF 的 block_count 不含这个位置。
    const count = plan?.gpu_weight_bytes.length ? plan.gpu_weight_bytes.length - 1 : model.n_layer;
    const automatic = limit === -1;
    const chosen = automatic ? plan?.suggested_gpu_layers : limit;
    const known = chosen != null && count && count <= 1000;
    const layers = known ? Math.min(count, chosen) : chosen;
    const weight = plan?.gpu_weight_bytes[layers];
    const cpu = weight == null ? null : model.size_bytes - weight;
    const fraction = known ? layers / count : null;
    const blocks = model.n_layer && `${model.n_layer} 层${count > model.n_layer ? " + 输出层" : ""}`;
    board.model(0, model.name, [bytes(model.size_bytes), blocks].filter(Boolean).join(" · "), fraction);
    if (snapshot) board.devices(snapshot, gpu);
    gpuText.textContent = layers == null ? "GPU 自动" : `GPU ${layers} 层`;
    cpuText.textContent = known ? `CPU ${count - layers} 层` : "CPU 按需";
    auto.textContent = automatic ? "刷新估算" : "恢复自动";
    slider.hidden = !known;
    if (known) {
      slider.max = count;
      slider.value = layers;
      slider.style.setProperty("--gpu-share", `${100 * fraction}%`);
      slider.style.setProperty("--layer-step", `${100 / count}%`);
      slider.setAttribute("aria-valuetext", `GPU ${layers} 层，CPU ${count - layers} 层`);
    }
    deviceField.hidden = select.disabled = !limit || (!device && select.options.length < 3);
    reserveField.hidden = reserve.disabled = !automatic;
    controls.hidden = deviceField.hidden && reserveField.hidden;

    let text = "正在读取服务器内存和模型权重…";
    if (problem) text = problem;
    else if (limit === 0) text = known ? "全部模型权重留在系统内存。拖动分层条可以重新分配。" : "全部模型权重留在系统内存。";
    else if (plan) {
      const parts = [];
      if (automatic) parts.push(gpu && known ? "按当前可用显存建议，加载前会重新计算。" : "未能估算可用层数，由 llama.cpp 自动分配。");
      if (plan.basis === "file") parts.push("按文件大小粗估。");
      if (weight != null) parts.push(`预计权重占用 GPU ${bytes(weight)}、系统内存 ${bytes(cpu)}，不含运行缓冲区。`);
      if (!count) parts.push("文件未标注层数，可手动指定 GPU 层数上限。");
      text = parts.join("");
    }
    summary.textContent = text;
    const notes = [];
    if (gpu?.shared) notes.push("GPU 与 CPU 共享统一内存，减少 GPU 层数不会增加总容量。");
    if (automatic && layers === 0) notes.push("若加载时显存仍不足，将使用 CPU。");
    if (!automatic && weight > gpu?.available_bytes) notes.push("预计权重超过可用显存，建议减少 GPU 层数或恢复自动。");
    const ramNeed = gpu?.shared || !limit ? model.size_bytes : cpu;
    if (ramNeed > snapshot?.ram.available_bytes) notes.push("可用系统内存可能不足，请先释放内存。");
    warning.hidden = !notes.length;
    warning.textContent = notes.join("");
  }

  async function sample() {
    if (!model || root.hidden || !reserve.validity.valid) return;
    const params = query({ model_id: model.model_id, n_cpu_moe: experts, gpu_device: device, gpu_reserve_mb: reserve.value });
    if (params === key) return;
    key = params;
    controller?.abort();
    controller = new AbortController();
    const signal = controller.signal;
    problem = "";
    snapshot = null;
    paint();
    try {
      const data = await api(endpoint + params, { signal });
      if (signal.aborted) return;
      if (data.plan?.model_id !== model.model_id || !Array.isArray(data.devices) || !data.ram) {
        throw new Error("设备信息不完整，请刷新后重试。");
      }
      snapshot = data;
      put(select, h("option", { value: "" }, "自动选择可用显存最多的 GPU"),
        data.devices.map((d) => h("option", { value: d.id }, `${d.id} · ${d.name}（可用 ${bytes(d.available_bytes)}）`)));
      select.value = device;
    } catch (e) {
      if (signal.aborted) return;
      snapshot = null;
      board.devices(null);
      problem = `无法估算内存。${e.message} 仍可手动设置或使用运行时自动分配。`;
      // 设备可能已被移除。读取失败时不能悄悄改用另一张卡。
      if (device) {
        put(select, h("option", { value: "" }, "重新自动选择"), h("option", { value: device, selected: true }, device));
        problem = `未能确认设备 ${device}。请重新自动选择设备，或切换至 CPU。`;
      }
    }
    paint();
  }

  return {
    root,
    show(item, profile, requested, cpuMoe, external) {
      root.hidden = !item || external;
      if (root.hidden) {
        controller?.abort();
        key = "";
        reserve.disabled = select.disabled = true;
        return;
      }
      if (item !== model) {
        device = profile?.gpu_device || "";
        reserve.value = profile?.gpu_reserve_mb ?? reserveDefault;
      }
      model = item;
      limit = requested;
      experts = cpuMoe;
      paint();
      sample();
    },
    options() {
      if (!limit) return {};
      if (!snapshot && !problem) throw new Error("正在读取服务器设备，请稍候再加载。");
      if (device && problem) throw new Error(problem);
      const options = {};
      if (device) options.gpu_device = device;
      // 手动分层只对应预览中的一张卡，防止运行时把上限再次分到多张卡。
      else if (limit > 0 && snapshot?.devices.length > 1) options.gpu_device = snapshot.plan.device;
      if (limit === -1) options.gpu_reserve_mb = reserve.valueAsNumber;
      return options;
    },
    close() {
      controller?.abort();
      board.close();
    },
  };
}
