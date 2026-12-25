// Interaction primitives. No dependencies.
export const $ = (s, r = document) => r.querySelector(s);
export const $$ = (s, r = document) => [...r.querySelectorAll(s)];
export const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
export const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

export function el(tag, attrs = {}, ...kids) {
  const n = tag.startsWith("svg:") ? document.createElementNS("http://www.w3.org/2000/svg", tag.slice(4)) : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === "class") n.setAttribute("class", v);
    else if (k === "html") n.innerHTML = v;
    else if (k === "style" && typeof v === "object") { for (const [sk, sv] of Object.entries(v)) sk.startsWith("--") ? n.style.setProperty(sk, sv) : (n.style[sk] = sv); }
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const c of kids.flat()) if (c != null) n.append(c.nodeType ? c : document.createTextNode(c));
  return n;
}
export const fam = (f) => `var(--fam-${f})`;
export const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
export const f3 = (x) => x.toFixed(3);
export const f4 = (x) => x.toFixed(4);
export async function getJSON(name) { return (await fetch(`data/${name}.json`)).json(); }

// 5. skeleton handoff: show shimmering placeholders, then fade the real content in
export function skeleton(host, rows = 4, h = 34) {
  host.replaceChildren(...Array.from({ length: rows }, () => el("div", { class: "skeleton", style: { height: h + "px", marginBottom: "9px" } })));
}
export function handoff(host, ...nodes) {
  host.replaceChildren(...nodes);
  host.querySelectorAll(":scope > *").forEach((c, i) => { c.classList.add("handoff"); c.style.animationDelay = i * 45 + "ms"; });
}

// 3. magnetic button: drifts toward the pointer
export function magnetic(node, strength = 0.35) {
  if (reduced) return;
  node.addEventListener("pointermove", (e) => {
    const r = node.getBoundingClientRect();
    const x = (e.clientX - (r.left + r.width / 2)) * strength, y = (e.clientY - (r.top + r.height / 2)) * strength;
    node.style.transition = "transform .08s";
    node.style.transform = `translate(${x}px,${y}px)`;
  });
  node.addEventListener("pointerleave", () => {
    node.style.transition = "transform .6s cubic-bezier(.2,.9,.25,1.6)";
    node.style.transform = "";
  });
}

// 4. tap pill glide: a pill slides under the chosen option
export function segmented(host, options, selected, onChange) {
  host.replaceChildren();
  const pill = el("span", { class: "pill" });
  host.append(pill);
  const btns = options.map((o) => {
    const b = el("button", { type: "button", "aria-pressed": String(o.value === selected) }, o.label);
    b.addEventListener("click", () => select(o.value, true));
    host.append(b);
    return [o.value, b];
  });
  function place() {
    const cur = btns.find(([v]) => v === selected);
    if (!cur) return;
    pill.style.width = cur[1].offsetWidth + "px";
    pill.style.transform = `translateX(${cur[1].offsetLeft}px)`;
  }
  function select(v, fire) {
    selected = v;
    btns.forEach(([val, b]) => b.setAttribute("aria-pressed", String(val === v)));
    place();
    if (fire) onChange(v);
  }
  requestAnimationFrame(place);
  addEventListener("resize", place);
  new ResizeObserver(place).observe(host);
  return { select: (v) => select(v, false), get value() { return selected; } };
}

// 1. toggle squash: the thumb stretches while pressed (CSS), this just wires state
export function toggle(btn, onChange) {
  btn.addEventListener("click", () => {
    const on = btn.getAttribute("aria-checked") !== "true";
    btn.setAttribute("aria-checked", String(on));
    onChange(on);
  });
  return { get on() { return btn.getAttribute("aria-checked") === "true"; } };
}

// 2. hold to confirm: fills a ring while held, fires when full, resets if released early
export function holdToConfirm(btn, ms, onDone) {
  let raf = 0, t0 = 0, done = false;
  const set = (p) => btn.style.setProperty("--p", (p * 100).toFixed(1));
  const tick = () => {
    const p = Math.min(1, (performance.now() - t0) / ms);
    set(p);
    if (p >= 1) { done = true; btn.classList.remove("pressing"); onDone(); return; }
    raf = requestAnimationFrame(tick);
  };
  const start = (e) => { if (done) return; e.preventDefault(); btn.classList.add("pressing"); t0 = performance.now(); raf = requestAnimationFrame(tick); };
  const stop = () => {
    if (done) return;
    cancelAnimationFrame(raf); btn.classList.remove("pressing");
    const from = parseFloat(btn.style.getPropertyValue("--p")) || 0;
    const s = performance.now();
    const back = () => { const k = Math.max(0, from * (1 - (performance.now() - s) / 350)); set(k / 100); if (k > 0) requestAnimationFrame(back); };
    back();
  };
  btn.addEventListener("pointerdown", start);
  ["pointerup", "pointerleave", "pointercancel"].forEach((ev) => btn.addEventListener(ev, stop));
  btn.addEventListener("keydown", (e) => { if ((e.key === " " || e.key === "Enter") && !e.repeat) start(e); });
  btn.addEventListener("keyup", (e) => { if (e.key === " " || e.key === "Enter") stop(); });
}

// 9. velocity tilt: the card leans with how fast the pointer moves, then springs back
export function velocityTilt(card) {
  if (reduced) return;
  let lx = 0, ly = 0, lt = 0, rx = 0, ry = 0, tx = 0, ty = 0, raf = 0;
  const loop = () => {
    rx += (tx - rx) * 0.18; ry += (ty - ry) * 0.18;
    tx *= 0.9; ty *= 0.9;
    card.style.transform = `rotateY(${rx.toFixed(2)}deg) rotateX(${(-ry).toFixed(2)}deg) translateZ(0)`;
    if (Math.abs(rx) + Math.abs(ry) + Math.abs(tx) + Math.abs(ty) > 0.05) raf = requestAnimationFrame(loop);
    else { card.style.transform = ""; raf = 0; }
  };
  card.addEventListener("pointermove", (e) => {
    const t = performance.now(), dt = Math.max(8, t - lt);
    if (lt) {
      const vx = (e.clientX - lx) / dt, vy = (e.clientY - ly) / dt;
      tx = Math.max(-14, Math.min(14, tx + vx * 7)); ty = Math.max(-14, Math.min(14, ty + vy * 7));
      if (!raf) raf = requestAnimationFrame(loop);
    }
    lx = e.clientX; ly = e.clientY; lt = t;
  });
  card.addEventListener("pointerleave", () => { lt = 0; });
}

// 10. liquid heart: a wavy liquid rises inside a heart, with droplets on the way up
export function liquidHeart(onChange, label) {
  const id = "h" + Math.random().toString(36).slice(2, 7);
  const path = "M16 28 C4 19 3 11 8.5 7.5 C12 5.5 15 7.5 16 10 C17 7.5 20 5.5 23.5 7.5 C29 11 28 19 16 28Z";
  const svg = el("svg:svg", { viewBox: "0 0 32 32" },
    el("svg:defs", {}, el("svg:clipPath", { id }, el("svg:path", { d: path }))),
    el("svg:path", { d: path, fill: "rgba(255,255,255,.06)", stroke: "#ff6b8b", "stroke-width": "1.6" }),
    el("svg:g", { "clip-path": `url(#${id})` },
      el("svg:g", { class: "fill" }, el("svg:g", { class: "wave" },
        el("svg:path", { d: "M-24 7 q6 -4 12 0 t12 0 t12 0 t12 0 t12 0 t12 0 t12 0 V40 H-24Z", fill: "#ff6b8b" })))));
  const b = el("button", { class: "heart", type: "button", "aria-pressed": "false", "aria-label": label }, svg);
  b.addEventListener("click", () => {
    const on = b.getAttribute("aria-pressed") !== "true";
    b.setAttribute("aria-pressed", String(on));
    if (on && !reduced) for (let i = 0; i < 7; i++) {
      const d = el("span", { class: "drop", style: { left: "17px", top: "17px", "--dx": (Math.random() * 56 - 28) + "px", "--dy": (-16 - Math.random() * 30) + "px", animationDelay: i * 25 + "ms" } });
      b.append(d); setTimeout(() => d.remove(), 1000);
    }
    onChange(on);
  });
  b.set = (on) => b.setAttribute("aria-pressed", String(on));
  return b;
}

// 7. origin-aware menu: panel scales out of the button's own position
export function originMenu(btn, menu) {
  const open = (v) => {
    menu.classList.toggle("open", v); btn.setAttribute("aria-expanded", String(v));
    btn.textContent = v ? "\u2715" : "\u2630";
  };
  btn.addEventListener("click", (e) => { e.stopPropagation(); open(!menu.classList.contains("open")); });
  document.addEventListener("click", (e) => { if (!menu.contains(e.target)) open(false); });
  addEventListener("keydown", (e) => { if (e.key === "Escape") open(false); });
  menu.addEventListener("click", (e) => { if (e.target.closest("a")) open(false); });
}

// 8. search expand: icon grows into an input with live results
export function searchExpand(host, items, onPick) {
  const btn = $("#searchBtn"), input = $("#searchInput"), res = $("#searchResults");
  const open = (v) => { host.classList.toggle("open", v); if (v) setTimeout(() => input.focus(), 120); else { input.value = ""; res.classList.remove("show"); } };
  btn.addEventListener("click", () => open(!host.classList.contains("open")));
  input.addEventListener("input", () => {
    const q = input.value.trim().toLowerCase();
    const hits = q ? items.filter((i) => i.label.toLowerCase().includes(q)).slice(0, 8) : [];
    res.replaceChildren(...hits.map((h) => el("a", { href: "#", onclick: (e) => { e.preventDefault(); onPick(h); open(false); } }, el("span", {}, h.label), el("small", {}, h.kind))));
    res.classList.toggle("show", hits.length > 0);
  });
  input.addEventListener("keydown", (e) => { if (e.key === "Escape") open(false); if (e.key === "Enter") res.querySelector("a")?.click(); });
}

// 6. button to progress: the button shrinks into a progress bar, runs the task, then shows done
export async function progressButton(btn, label, task, doneLabel = "Done \u2713", ms = 1500) {
  const bar = $(".bar", btn), lbl = $(".lbl", btn);
  btn.classList.remove("done"); btn.classList.add("run"); lbl.textContent = "Working\u2026";
  const t0 = performance.now();
  await new Promise((res) => {
    const f = () => { const p = Math.min(1, (performance.now() - t0) / ms); bar.style.width = p * 100 + "%"; p < 1 ? requestAnimationFrame(f) : res(); };
    f();
  });
  const out = await task();
  btn.classList.remove("run"); btn.classList.add("done"); lbl.textContent = doneLabel; bar.style.width = "0";
  setTimeout(() => { btn.classList.remove("done"); lbl.textContent = label; }, 2600);
  return out;
}

// hero rain that bends away from the pointer
export function rainCanvas(cv) {
  const ctx = cv.getContext("2d"); let w, h, drops = [], mx = -999, my = -999;
  const size = () => { w = cv.width = cv.clientWidth; h = cv.height = cv.clientHeight; drops = Array.from({ length: Math.min(160, Math.floor(w / 9)) }, () => spawn(true)); };
  const spawn = (any) => ({ x: Math.random() * w, y: any ? Math.random() * h : -20, l: 10 + Math.random() * 22, v: 5 + Math.random() * 7, a: 0.15 + Math.random() * 0.4 });
  size(); addEventListener("resize", size);
  addEventListener("pointermove", (e) => { const r = cv.getBoundingClientRect(); mx = e.clientX - r.left; my = e.clientY - r.top; });
  if (reduced) { for (const d of drops) { ctx.strokeStyle = `rgba(120,190,255,${d.a})`; ctx.beginPath(); ctx.moveTo(d.x, d.y); ctx.lineTo(d.x - 3, d.y + d.l); ctx.stroke(); } return; }
  (function frame() {
    ctx.clearRect(0, 0, w, h);
    for (const d of drops) {
      const dx = d.x - mx, dy = d.y - my, dist = Math.hypot(dx, dy);
      let push = 0; if (dist < 120) push = (1 - dist / 120) * 5 * Math.sign(dx || 1);
      d.x += push + 0.6; d.y += d.v;
      ctx.strokeStyle = `rgba(120,190,255,${d.a})`; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(d.x, d.y); ctx.lineTo(d.x - 3, d.y + d.l); ctx.stroke();
      if (d.y > h) { Object.assign(d, spawn(false)); }
      if (dist < 70) { ctx.strokeStyle = `rgba(61,220,195,${0.3 * (1 - dist / 70)})`; ctx.beginPath(); ctx.arc(d.x, d.y, (70 - dist) / 4, 0, 6.3); ctx.stroke(); }
    }
    requestAnimationFrame(frame);
  })();
}

export function countUp(node, to, dur = 1400, fmt = (v) => Math.round(v).toLocaleString()) {
  const t0 = performance.now();
  (function f() { const p = Math.min(1, (performance.now() - t0) / dur), e = 1 - Math.pow(1 - p, 3); node.textContent = fmt(to * e); if (p < 1) requestAnimationFrame(f); })();
}

export function onVisible(node, fn, once = true) {
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { fn(e.target); if (once) io.unobserve(e.target); } }), { threshold: 0.2 });
  io.observe(node);
}
