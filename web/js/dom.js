// Small helpers for building pages. Text is always added as text, never as HTML.

const SVG = new Set(["svg", "g", "line", "path", "circle", "rect", "text"]);

export function h(tag, props = {}, ...children) {
  const node = SVG.has(tag)
    ? document.createElementNS("http://www.w3.org/2000/svg", tag)
    : document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

export function percent(p) {
  if (p === 0 || p === 1) return `${p * 100}%`;
  if (p < 0.01) return "<1%";
  if (p > 0.99) return ">99%";
  return `${Math.round(p * 100)}%`;
}

const eastern = (options) => new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", ...options });
export const day = (iso) => eastern({ month: "short", day: "numeric" }).format(new Date(iso));
export const dayTime = (iso) =>
  `${eastern({ month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(new Date(iso))} ET`;

const tip = () => document.getElementById("tooltip");
export function showTip(event, title, rows) {
  const box = tip();
  box.replaceChildren(h("strong", {}, title), ...rows.map(([label, value]) => h("div", {}, h("span", {}, label), h("strong", {}, value))));
  box.hidden = false;
  const target = event.currentTarget.getBoundingClientRect();
  const x = event.clientX || target.left + target.width / 2;
  const y = event.clientY || target.top;
  box.style.left = `${Math.max(8, Math.min(x + 14, innerWidth - box.offsetWidth - 8))}px`;
  box.style.top = `${Math.max(8, Math.min(y + 14, innerHeight - box.offsetHeight - 8))}px`;
}
export const hideTip = () => { tip().hidden = true; };

// Props that give a mark the same tooltip for mouse, touch and keyboard.
export const tipProps = (title, rows) => ({
  tabindex: 0,
  role: "img",
  "aria-label": `${title}: ${rows.map(([label, value]) => `${label} ${value}`).join(", ")}`,
  onpointermove: (e) => showTip(e, title, rows),
  onpointerleave: hideTip,
  onfocus: (e) => showTip(e, title, rows),
  onblur: hideTip,
});

export function segments(label, options, selected, onChange) {
  return h("div", { class: "segments", role: "group", "aria-label": label },
    options.map(([value, text]) =>
      h("button", { type: "button", "aria-pressed": String(value === selected), onclick: () => onChange(value) }, text)));
}

export function select(label, options, selected, onChange) {
  return h("label", {}, label,
    h("select", { onchange: (e) => onChange(e.target.value) },
      options.map(([value, text]) => h("option", { value, selected: String(value) === String(selected) }, text))));
}
