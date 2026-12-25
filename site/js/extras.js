/* Section rail, scroll-guided pipeline tour, model explorer, family tiles and headline numbers. */
import { $, $$, el, fam, pct, f4, countUp, onVisible } from "./ui.js";
import { FAMILIES } from "./families.js";

const RAIL = [["hero", "Start"], ["live", "Live forecast"], ["journey", "How it works"], ["race", "The race"], ["explorer", "Explore models"], ["families", "Families"],
  ["models", "Head to head"], ["cities", "City map"], ["sources", "Data"], ["calibration", "Trust"], ["replay", "Replay"], ["decisions", "Pay-off"], ["explain", "Why"], ["limits", "Limits"]];

function rail() {
  const nav = el("nav", { class: "rail", "aria-label": "Sections" }, ...RAIL.map(([id, label]) => el("a", { href: "#" + id, "data-id": id, "aria-label": label }, el("span", {}, label))));
  const bar = el("div", { class: "progress", "aria-hidden": "true" });
  document.body.append(nav, bar);
  let queued = false;
  const update = () => {
    queued = false;
    const max = document.documentElement.scrollHeight - innerHeight;
    bar.style.transform = `scaleX(${max > 0 ? scrollY / max : 0})`;
    let cur = RAIL[0][0];
    for (const [id] of RAIL) { const n = document.getElementById(id); if (n && n.getBoundingClientRect().top < innerHeight * 0.4) cur = id; }
    $$("a", nav).forEach((a) => a.classList.toggle("on", a.dataset.id === cur));
  };
  addEventListener("scroll", () => { if (!queued) { queued = true; requestAnimationFrame(update); } }, { passive: true });
  update();
}

const PARTS = [
  { id: "gauge", x: 80, y: 70, label: "IMD rainfall", tip: "The India Meteorological Department's gridded rain-gauge analysis: the truth we score against." },
  { id: "era", x: 80, y: 170, label: "ERA5", tip: "Reanalysis of past weather from the European centre." },
  { id: "power", x: 80, y: 270, label: "NASA POWER", tip: "Satellite-informed daily and hourly weather." },
  { id: "imdaa", x: 80, y: 370, label: "IMDAA", tip: "India's own regional reanalysis, available to 2020." },
  { id: "cut", x: 250, y: 220, label: "Cut-off", tip: "Nothing stamped after 21:00 UTC the day before gets through." },
  { id: "feat", x: 400, y: 220, label: "Features", tip: "Rain history, weather windows, calendar and nearby cities." },
  { id: "model", x: 550, y: 220, label: "Models", tip: "Every model gets the same rows and the same rules." },
  { id: "score", x: 700, y: 220, label: "Score once", tip: "Calibrated on development years, then scored on 2015\u20132024." },
];
const STEPS = [
  ["Gather", "Four weather sources and one truth. Rain means 2.5 mm or more, as the India Meteorological Department counts it.", ["gauge", "era", "power", "imdaa"]],
  ["Cut off", "A forecast must not peek. Data from inside the day being predicted is thrown away, even though it makes scores look better.", ["cut"]],
  ["Describe", "Each city-day becomes one row of clues: recent rain, weather before the cut-off, the season and the neighbours.", ["feat"]],
  ["Compete", "All models learn from 2001\u20132014 only. Same rows, same folds.", ["model"]],
  ["Judge", "Ten locked years are opened once. Uncertainty ranges decide what counts as a real difference.", ["score"]],
];
function journey() {
  const host = $("#journeyStage"), tip = el("div", { class: "jtip muted" }, "Tap a part to identify it.");
  const svg = el("svg:svg", { viewBox: "0 0 780 440", role: "img", "aria-label": "Pipeline from data to score" });
  const wire = (a, b) => el("svg:path", { class: "wire", "data-to": b.id, d: `M${a.x} ${a.y} C${(a.x + b.x) / 2} ${a.y} ${(a.x + b.x) / 2} ${b.y} ${b.x} ${b.y}` });
  const by = Object.fromEntries(PARTS.map((p) => [p.id, p]));
  ["gauge", "era", "power", "imdaa"].forEach((id) => svg.append(wire(by[id], by.cut)));
  svg.append(wire(by.cut, by.feat), wire(by.feat, by.model), wire(by.model, by.score));
  PARTS.forEach((p) => {
    const g = el("svg:g", { class: "node", "data-id": p.id, tabindex: 0, role: "button", "aria-label": p.label },
      el("svg:circle", { cx: p.x, cy: p.y, r: 30 }), el("svg:text", { x: p.x, y: p.y + 52, "text-anchor": "middle" }, p.label));
    const show = () => tip.replaceChildren(el("b", {}, p.label + ". "), p.tip);
    ["click", "focus", "mouseenter"].forEach((ev) => g.addEventListener(ev, show));
    svg.append(g);
  });
  host.replaceChildren(svg, tip);
  const steps = STEPS.map(([h, p], i) => el("div", { class: "jstep", "data-i": i }, el("small", {}, `0${i + 1}`), el("h3", {}, h), el("p", { class: "muted" }, p)));
  $("#journeySteps").replaceChildren(...steps);
  const light = (i) => {
    const on = STEPS[i][2];
    steps.forEach((s, j) => s.classList.toggle("on", j === i));
    $$(".node", svg).forEach((n) => n.classList.toggle("on", on.includes(n.dataset.id)));
    $$(".wire", svg).forEach((w) => w.classList.toggle("on", on.includes(w.dataset.to) || (i === 0 && w.dataset.to === "cut")));
  };
  const io = new IntersectionObserver((es) => es.forEach((e) => e.isIntersecting && light(+e.target.dataset.i)), { rootMargin: "-45% 0px -45% 0px" });
  steps.forEach((s) => io.observe(s));
  light(0);
}

function explorer(models) {
  const stage = $("#xpStage"), info = $("#xpInfo"), chips = $("#xpFilter");
  const shown = models.filter((m) => m.key !== "persistence");  // far off the scale
  const lo = shown[0].brier, hi = Math.max(...shown.map((m) => m.brier));
  const fams = FAMILIES.filter((f) => shown.some((m) => m.family === f.key));
  let exploded = false, only = null;
  const x = (m) => 4 + 92 * Math.pow((m.brier - lo) / (hi - lo), 0.6);
  const dots = shown.map((m, n) => {
    const d = el("button", { class: "xdot", "aria-label": `${m.name}, Brier ${f4(m.brier)}`, style: { background: fam(m.family) } });
    const show = () => info.replaceChildren(el("b", {}, m.name), ` \u00b7 Brier ${f4(m.brier)} \u00b7 skill ${pct(m.bss)} \u00b7 rank ${models.indexOf(m) + 1} of ${models.length} \u00b7 `,
      el("a", { href: `family.html?f=${m.family}` }, "open its family \u2192"));
    ["click", "focus", "mouseenter"].forEach((ev) => d.addEventListener(ev, show));
    stage.append(d);
    return { m, d, n };
  });
  const labels = fams.map((f, i) => { const l = el("span", { class: "xlabel", style: { top: ((i + 0.5) / fams.length) * 100 + "%", color: fam(f.key) } }, f.name); stage.append(l); return l; });
  stage.append(el("span", { class: "xaxis left" }, "\u2190 better"), el("span", { class: "xaxis right" }, "worse \u2192"));
  const place = () => {
    stage.classList.toggle("exploded", exploded);
    dots.forEach(({ m, d, n }) => {
      const row = fams.findIndex((f) => f.key === m.family);
      d.style.left = (exploded ? 24 + x(m) * 0.74 : x(m)) + "%";
      d.style.top = (exploded ? ((row + 0.5) / fams.length) * 100 : 16 + ((n * 41) % 68)) + "%";
      d.classList.toggle("off", only !== null && m.family !== only);
    });
  };
  const chip = (label, key) => { const b = el("button", { class: "fchip", "aria-pressed": String(only === key) }, label);
    b.addEventListener("click", () => { only = key; $$(".fchip", chips).forEach((c) => c.setAttribute("aria-pressed", String(c === b))); place(); }); return b; };
  const boom = el("button", { class: "fchip boom", "aria-pressed": "false" }, "Explode by family");
  boom.addEventListener("click", () => { exploded = !exploded; boom.setAttribute("aria-pressed", String(exploded)); place(); });
  chips.replaceChildren(chip("All", null), ...fams.map((f) => chip(f.name, f.key)), boom);
  labels.forEach((l) => l.setAttribute("aria-hidden", "true"));
  info.textContent = "Tap a dot to identify a model.";
  place();
}

function families(models) {
  $("#famTiles").replaceChildren(...FAMILIES.map((f) => {
    const mine = models.filter((m) => m.family === f.key);
    return el("a", { class: "card ftile", href: `family.html?f=${f.key}`, style: { "--c": fam(f.key) } }, el("span", { class: "fam-icon" }, f.icon), el("h3", {}, f.name), el("p", { class: "muted" }, f.one),
      el("small", {}, `${mine.length} model${mine.length === 1 ? "" : "s"} \u00b7 best Brier ${f4(mine[0].brier)}`), el("span", { class: "go" }, "\u2192"));
  }));
}

function numbers(data) {
  const items = [[34, "cities"], [data.n_test_days, "unseen station-days"], [24, "years of data"], [data.models.length, "models scored"], [FAMILIES.length, "model families"], [5, "days ahead, live"]];
  $("#numGrid").replaceChildren(...items.map(([n, label]) => {
    const b = el("b", {}, "0"), cell = el("div", { class: "ncell" }, b, el("span", { class: "muted" }, label));
    onVisible(cell, () => countUp(b, n));
    return cell;
  }));
}

export function extras(data) {
  numbers(data); journey(); explorer(data.models); families(data.models); rail();
}
