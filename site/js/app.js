import { $, $$, el, sleep, fam, pct, f3, f4, getJSON, skeleton, handoff, magnetic, segmented, toggle, holdToConfirm, velocityTilt,
  liquidHeart, originMenu, searchExpand, progressButton, rainCanvas, countUp, onVisible } from "./ui.js";
import { live } from "./live.js";
import { themeButton } from "./theme.js";
import { extras } from "./extras.js";

const FAM_LABEL = { boosting: "Boosted trees", ensemble: "Ensemble", linear: "Linear", forest: "Forests", neural: "Neural net", deep: "Deep sequence / graph",
  baseline: "Simple baseline", probabilistic: "Probabilistic", kernel: "Kernel", glassbox: "Glass-box", instance: "Nearest-neighbour" };
const FEATURE_NAMES = { r_lag0: "Rain yesterday", c_normal: "Usual rain for this date", e_CLD_last6: "ERA5 cloud cover, last 6 h", g_near_mean: "Rain at nearby cities",
  r_sum3: "Rain over 3 days", p_rain_last6: "NASA rain, last 6 h", r_max3: "Heaviest day of last 3", p_rain_sum: "NASA rain, past day", e_rain_last6: "ERA5 rain, last 6 h",
  g_cmz: "Monsoon-core rainfall", r_sum7: "Rain over a week", r_dryspell: "Days since last rain" };
const D = {};
const state = { pinned: [], unsealed: false, metric: "bss", showBase: true, zoom: true };
const SPAN = { bss: 0.06, auc: 0.025, brier: 0.012, ece: 0.012 };

async function boot() {
  themeButton($("#navActions"));
  originMenu($("#menuBtn"), $("#menu"));
  rainCanvas($("#rain"));
  $$(".magnetic").forEach((b) => magnetic(b));
  $$("section .wrap").forEach((w) => { w.classList.add("reveal"); onVisible(w, (n) => n.classList.add("in")); });
  const names = ["models", "pairs", "stations", "ablation", "reliability", "calibration", "replay", "decisions", "explain", "why", "drivers"];
  const loaded = await Promise.all(names.map(getJSON));
  names.forEach((n, i) => (D[n] = loaded[i]));
  heroStats(); race(); modelCards(); mapSection(); sources(); calibration(); replay(); decisions(); explain(); limits(); globalSearch(); live(); extras(D.models);
}

function heroStats() {
  const items = [[34, "cities"], [D.models.n_test_days, "unseen test days"], [D.models.models.length, "models compared"], [10, "years sealed"]];
  const host = $("#heroStats");
  items.forEach(([n, l]) => {
    const b = el("b", {}, "0");
    host.append(el("div", { class: "stat" }, b, el("span", {}, l)));
    countUp(b, n);
  });
}

/* ---------- 1. race ---------- */
const METRICS = [
  { value: "bss", label: "Skill", better: "high", fmt: (v) => pct(v), hint: "better than the calendar average" },
  { value: "auc", label: "Wet vs dry ranking", better: "high", fmt: (v) => f3(v), hint: "AUC: chance a wet day outranks a dry day" },
  { value: "brier", label: "Score (Brier)", better: "low", fmt: (v) => f4(v), hint: "lower is better" },
  { value: "ece", label: "Honesty gap", better: "low", fmt: (v) => f4(v), hint: "average gap between promised and actual chance" },
];
function race() {
  const host = $("#raceLanes");
  skeleton(host, 8);
  const seg = segmented($("#metricSeg"), METRICS.map((m) => ({ value: m.value, label: m.label })), state.metric, (v) => { state.metric = v; if (state.unsealed) runRace(); });
  toggle($("#zoomToggle"), (on) => { state.zoom = on; if (state.unsealed) runRace(); });
  toggle($("#baseToggle"), (on) => { state.showBase = on; if (state.unsealed) runRace(); });
  $("#replayRace").addEventListener("click", () => state.unsealed && runRace());
  const legend = $("#raceLegend");
  const famsUsed = [...new Set(D.models.models.map((m) => m.family))];
  legend.append(el("span", {}, el("i", { style: { width: "14px", height: "3px", background: "var(--muted)", display: "inline-block" } }), "white mark = 95% uncertainty range"));
  famsUsed.forEach((f) => legend.append(el("span", {}, el("i", { class: "dot", style: { width: "10px", height: "10px", borderRadius: "50%", background: fam(f), display: "inline-block" } }), FAM_LABEL[f] || f)));
  holdToConfirm($("#holdBtn"), 1300, async () => {
    state.unsealed = true;
    $("#seal").classList.add("gone");
    await sleep(350);
    runRace();
  });
  skeleton(host, 8);
  $("#raceCallout").textContent = "Break the seal to see the results.";
  if (new URLSearchParams(location.search).has("unsealed")) { state.unsealed = true; $("#seal").classList.add("gone"); setTimeout(runRace, 300); }
}
async function runRace() {
  const host = $("#raceLanes"), M = METRICS.find((m) => m.value === state.metric);
  let ms = D.models.models.filter((m) => state.showBase || m.family !== "baseline");
  ms = [...ms].sort((a, b) => (M.better === "high" ? b[M.value] - a[M.value] : a[M.value] - b[M.value]));
  const vals = ms.map((m) => m[M.value]), lo = Math.min(...vals), hi = Math.max(...vals);
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const width = (v) => state.zoom
    ? clamp(M.better === "high" ? (v - (hi - SPAN[M.value])) / SPAN[M.value] : 1 - (v - lo) / SPAN[M.value]) * 0.86 + 0.08
    : (M.better === "high" ? (v - Math.min(0, lo)) / (hi - Math.min(0, lo)) : 1 - (v - lo) / (hi - lo)) * 0.9 + 0.06;
  host.replaceChildren();
  const lanes = ms.map((m) => {
    const ci = M.value === "bss" ? [width(m.bss_lo), width(m.bss_hi)] : null;
    const runner = el("div", { class: "runner" });
    const track = el("div", { class: "track" }, runner, ci ? el("div", { class: "ci", style: { left: ci[0] * 100 + "%", width: Math.max(0.5, (ci[1] - ci[0]) * 100) + "%" } }) : null);
    const lane = el("div", { class: "lane" + (m.family === "baseline" ? " base" : ""), style: { "--c": fam(m.family) } },
      el("div", { class: "name", title: m.name }, el("i", { class: "dot", style: { background: fam(m.family) } }), m.name), track, el("div", { class: "val" }, M.fmt(m[M.value])));
    runner.style.setProperty("--c", fam(m.family));
    host.append(lane);
    return { lane, runner, w: width(m[M.value]) };
  });
  for (let i = 0; i < lanes.length; i++) { await sleep(55); lanes[i].lane.classList.add("in"); }
  await sleep(120);
  lanes.forEach((l, i) => setTimeout(() => (l.runner.style.width = l.w * 100 + "%"), i * 40));
  const top = ms[0], by = (k) => D.models.models.find((m) => m.key === k);
  const base = by("climatology_doy"), pers = by("persistence"), lg = by("logistic_l2");
  const lines = {
    bss: `${top.name} leads: ${pct(top.bss)} better than the calendar average. A plain logistic model reaches ${pct(lg.bss)}; "tomorrow = today" scores ${pct(pers.bss)}, worse than guessing the usual.`,
    auc: `${top.name} ranks wet days above dry days ${pct(top.auc)} of the time; just knowing the date manages ${pct(base.auc)}.`,
    brier: `${top.name} has the lowest error (${f4(top.brier)}); the calendar average scores ${f4(base.brier)}.`,
    ece: `${top.name} is the most honest (gap ${f4(top.ece)}). Gaps below 0.01 mean "70%" really is about 70%.`,
  };
  $("#raceCallout").textContent = lines[M.value];
}

/* ---------- 2. model cards ---------- */
function ring(v, max, color) {
  const r = 34, c = 2 * Math.PI * r, p = Math.max(0, Math.min(1, v / max));
  return el("div", { class: "ring" },
    el("svg:svg", { width: 84, height: 84, viewBox: "0 0 84 84" },
      el("svg:circle", { cx: 42, cy: 42, r, fill: "none", stroke: "var(--line)", "stroke-width": 8 }),
      el("svg:circle", { cx: 42, cy: 42, r, fill: "none", stroke: color, "stroke-width": 8, "stroke-linecap": "round", "stroke-dasharray": c, "stroke-dashoffset": c * (1 - p), style: "transition: stroke-dashoffset 1.2s cubic-bezier(.2,.9,.25,1)" })),
    el("b", {}, pct(v, 0)));
}
async function modelCards() {
  const host = $("#modelGrid");
  skeleton(host, 6, 200);
  await sleep(500);
  const maxB = Math.max(...D.models.models.map((m) => m.bss));
  const cards = D.models.models.map((m, rank) => {
    const heart = m.featured ? liquidHeart((on) => pin(m.key, on), `Pin ${m.name}`) : null;
    if (heart) heart.dataset.key = m.key;
    const c = el("article", { class: "card mcard", id: "m-" + m.key, "data-name": m.name.toLowerCase(), style: { "--c": fam(m.family) } },
      heart, el("div", { class: "fam" }, `#${rank + 1} \u00b7 ${FAM_LABEL[m.family] || m.family}`), el("h3", {}, m.name), el("p", {}, m.blurb), ring(m.bss, maxB * 1.15, fam(m.family)),
      el("div", { class: "mini" }, el("div", {}, el("b", {}, f3(m.auc)), "AUC"), el("div", {}, el("b", {}, f4(m.brier)), "Brier"), el("div", {}, el("b", {}, f4(m.ece)), "Honesty gap")));
    velocityTilt(c);
    return c;
  });
  handoff(host, ...cards);
  $("#h2hBtn").addEventListener("click", headToHead);
}
function pin(key, on) {
  const i = state.pinned.indexOf(key);
  if (on && i < 0) state.pinned.push(key);
  if (!on && i >= 0) state.pinned.splice(i, 1);
  while (state.pinned.length > 2) { const old = state.pinned.shift(); $(`.heart[data-key="${old}"]`)?.set(false); }
  renderTray();
}
function renderTray() {
  const t = $("#tray"), chips = $("#trayChips");
  const nodes = state.pinned.map((k) => { const m = D.models.models.find((x) => x.key === k); return el("span", { class: "chip" }, el("i", { style: { background: fam(m.family) } }), m.name); });
  if (state.pinned.length === 1) nodes.push(el("span", { class: "muted", style: { fontSize: "14px" } }, "Pin one more"));
  chips.replaceChildren(...nodes);
  t.classList.toggle("show", state.pinned.length > 0);
  $("#h2hBtn").style.opacity = state.pinned.length === 2 ? 1 : 0.4;
  $("#verdict").classList.remove("show");
}
async function headToHead() {
  if (state.pinned.length !== 2) return;
  const [a, b] = [...state.pinned].sort(), key = a + "|" + b, m = (k) => D.models.models.find((x) => x.key === k);
  const pr = D.pairs[key];
  await progressButton($("#h2hBtn"), "Run head-to-head", async () => {}, "Verdict ready \u2713", 1400);
  if (!pr) return;
  const [g, lo, hi] = pr, A = m(a), B = m(b), better = g > 0 ? A : B, worse = g > 0 ? B : A, sure = lo > 0 || hi < 0;
  const span = Math.max(Math.abs(lo), Math.abs(hi), Math.abs(g)) * 1.25 || 0.001, pos = (v) => 50 + (v / span) * 50;
  const v = $("#verdict");
  v.replaceChildren(
    el("div", { style: { fontSize: "18px", fontWeight: "700" } }, sure ? `${better.name} beats ${worse.name}` : `${A.name} vs ${B.name}: too close to call`),
    el("div", { class: "gauge" }, el("div", { class: "mid" }), el("div", { class: "span", style: { left: pos(lo) + "%", width: pos(hi) - pos(lo) + "%" } }), el("div", { class: "pt", style: { left: "50%" } })),
    el("div", { class: "muted", style: { fontSize: "13px" } }, `\u2190 ${B.name} better \u00b7 ${A.name} better \u2192   Gap ${Math.abs(g).toFixed(4)} Brier (95% range ${lo.toFixed(4)} to ${hi.toFixed(4)}). ${sure ? "The range stays on one side of zero, so this is a real difference." : "The range crosses zero: the data cannot separate them."}`));
  v.classList.add("show");
  requestAnimationFrame(() => requestAnimationFrame(() => ($(".pt", v).style.left = pos(g) + "%")));
}

/* ---------- 3. map ---------- */
const OUTLINE = [[74.3, 37], [77.8, 35.5], [79, 34.3], [78.9, 32.5], [80.2, 30.8], [81, 30.2], [80.1, 28.8], [81.9, 27.9], [84.1, 27.3], [86, 26.6], [88.1, 26.5], [88.1, 27.9], [88.9, 27.3], [89.8, 26.7],
  [92, 26.9], [94.3, 27.9], [96.1, 29.4], [97.3, 28.2], [96, 27.3], [95.2, 26], [94.6, 24.2], [93.4, 22.9], [92.6, 21.9], [92.2, 23.6], [91.4, 23.2], [91.1, 22.5], [89, 22], [87, 21.5],
  [86.8, 20], [85, 19.3], [84, 18.2], [82.3, 16.6], [80.3, 15.7], [80.1, 13.4], [79.9, 11.8], [79.3, 10.3], [78.2, 8.9], [77.5, 8.1], [76.5, 8.8], [75.4, 11.7], [74.7, 13], [73.8, 15.4],
  [73.3, 17.5], [72.8, 19.5], [72.7, 21.2], [72, 21], [70.6, 20.8], [69, 22.3], [70.2, 22.9], [68.2, 23.7], [70, 24.6], [70.6, 25.7], [71.1, 27], [71.5, 27.9], [72.8, 29.6], [74, 31], [74.6, 32.5], [74, 34], [73.8, 35.5]];
const px = (lon) => (lon - 67) * 17.6 + 6, py = (lat) => (38.5 - lat) * 17.6 + 6;
const MAP_METRICS = [
  { value: "bss_lightgbm", label: "Skill", fmt: pct, text: (s) => `${pct(s.bss_lightgbm)} better than the calendar average` },
  { value: "gain", label: "Gain over simple model", fmt: (v) => "+" + (v * 100).toFixed(1) + " pts", text: (s) => `Beats a plain logistic model by ${((s.bss_lightgbm - s.bss_logistic) * 100).toFixed(1)} points` },
  { value: "wet_rate", label: "How often it rains", fmt: pct, text: (s) => `Rain on ${pct(s.wet_rate, 0)} of days` },
];
let mapState = { metric: "bss_lightgbm", sel: null };
function mapSection() {
  const mv = (s, k) => (k === "gain" ? s.bss_lightgbm - s.bss_logistic : s[k]);
  const svg = $("#map");
  const draw = () => {
    const vals = D.stations.map((s) => mv(s, mapState.metric)), lo = Math.min(...vals), hi = Math.max(...vals);
    const t = (v) => (v - lo) / (hi - lo || 1);
    svg.replaceChildren(el("svg:polygon", { class: "india", points: OUTLINE.map(([a, b]) => `${px(a).toFixed(1)},${py(b).toFixed(1)}` ).join(" ") }));
    D.stations.forEach((s) => {
      const v = t(mv(s, mapState.metric)), hue = 230 - v * 90 + (v > 0.85 ? -20 : 0);
      const c = el("svg:circle", { class: "cdot" + (mapState.sel === s.name ? " sel" : ""), cx: px(s.lon), cy: py(s.lat), r: 6 + v * 9, fill: `hsl(${hue} 80% ${48 + v * 12}%)`, tabindex: 0, "aria-label": s.name });
      c.addEventListener("click", () => { mapState.sel = s.name; draw(); info(); });
      c.addEventListener("keydown", (e) => e.key === "Enter" && c.dispatchEvent(new Event("click")));
      svg.append(c, el("svg:text", { class: "clabel", x: px(s.lon) + 11, y: py(s.lat) + 3 }, s.name));
    });
  };
  const info = () => {
    const M = MAP_METRICS.find((m) => m.value === mapState.metric), host = $("#mapInfo");
    const s = D.stations.find((x) => x.name === (mapState.sel || "Mumbai")), ranked = [...D.stations].sort((a, b) => mv(b, mapState.metric) - mv(a, mapState.metric));
    host.replaceChildren(el("div", { class: "muted" }, s.zone.replace("_", " ")), el("h3", {}, s.name), el("div", { class: "bigno" }, M.fmt(mv(s, mapState.metric))), el("p", { class: "muted" }, M.text(s) + `. Ranked ${ranked.indexOf(s) + 1} of ${ranked.length}.`),
      el("div", { class: "rank-list" }, ...ranked.slice(0, 5).concat(ranked.slice(-3)).map((x) => el("div", { onclick: () => { mapState.sel = x.name; draw(); info(); } }, el("b", {}, ranked.indexOf(x) + 1), x.name, el("span", { class: "mono" }, M.fmt(mv(x, mapState.metric)))))));
  };
  segmented($("#mapSeg"), MAP_METRICS.map((m) => ({ value: m.value, label: m.label })), mapState.metric, (v) => { mapState.metric = v; draw(); info(); });
  draw(); info();
  window.__selectCity = (name) => { mapState.sel = name; draw(); info(); };
}

/* ---------- 4. data sources ---------- */
function sources() {
  const arms = [["R", "Rain history only"], ["R+ERA5", "+ ERA5"], ["R+POWER", "+ NASA POWER"], ["R+ERA5+POWER", "+ both"]];
  const row = (arm) => D.ablation.find((r) => r.period === "2015-2024" && r.arm === arm);
  const tower = $("#tower"), note = $("#towerNote");
  const draw = (late) => {
    tower.replaceChildren();
    const base = row("R").bss_vs_clim, scale = 285 / 0.21;
    const cols = arms.map(([arm, label]) => {
      const r = row(late && arm !== "R" ? arm + "_late" : arm), extra = r.bss_vs_clim - base;
      const brick1 = el("div", { class: "brick", style: { background: "var(--blue)" } }, pct(base, 1));
      const brick2 = extra > 0.0005 ? el("div", { class: "brick", style: { background: late ? "var(--amber)" : "var(--accent)" } }, "+" + (extra * 100).toFixed(1)) : null;
      const col = el("div", { class: "col" }, brick1, brick2, el("div", { class: "cap" }, label));
      requestAnimationFrame(() => requestAnimationFrame(() => { brick1.style.height = base * scale + "px"; if (brick2) brick2.style.height = Math.max(22, extra * scale) + "px"; }));
      return col;
    });
    tower.append(...cols);
    const best = row(late ? "R+ERA5+POWER_late" : "R+ERA5+POWER");
    note.textContent = late
      ? `With late data the gain from weather reaches ${(best.gain_over_R).toFixed(4)} Brier points. But that data contains observations from the day being forecast: it is leakage, shown here only to measure what the careful rule costs.`
      : `Adding ERA5 and NASA POWER lifts the score by ${(best.gain_over_R).toFixed(4)} Brier points (range ${best.gain_lo.toFixed(4)} to ${best.gain_hi.toFixed(4)}). Real, modest, and only about 70% of what a careless set-up would claim.`;
  };
  toggle($("#lateToggle"), draw);
  onVisible($("#sources"), () => draw(false));
}

/* ---------- 5. calibration ---------- */
let calState = { model: "lightgbm" };
function calibration() {
  const svg = $("#reliab"), cal = D.calibration.methods;
  const draw = () => {
    const raw = !$("#calToggle").getAttribute("aria-checked").includes("true");
    const kind = raw ? "none" : "isotonic";
    const pts = D.reliability.filter((r) => r.model === calState.model && r.calibration === kind);
    svg.replaceChildren();
    const X = (v) => 40 + v * 360, Y = (v) => 340 - v * 320;
    [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
      svg.append(el("svg:line", { class: "axis", x1: X(0), x2: X(1), y1: Y(t), y2: Y(t) }), el("svg:line", { class: "axis", x1: X(t), x2: X(t), y1: Y(0), y2: Y(1) }),
        el("svg:text", { class: "tick", x: 4, y: Y(t) + 4 }, pct(t, 0)), el("svg:text", { class: "tick", x: X(t) - 10, y: 362 }, pct(t, 0)));
    });
    svg.append(el("svg:line", { x1: X(0), y1: Y(0), x2: X(1), y2: Y(1), stroke: "var(--muted)", "stroke-dasharray": "5 5" }),
      el("svg:text", { class: "tick", x: 220, y: 378, "text-anchor": "middle" }, "chance the model gave \u2192"), el("svg:text", { class: "tick", x: 12, y: 14 }, "how often it rained"));
    svg.append(el("svg:polyline", { fill: "none", stroke: "var(--accent)", "stroke-width": 2.5, points: pts.map((p) => `${X(p.mean_pred)},${Y(p.obs_freq)}`).join(" ") }));
    pts.forEach((p) => svg.append(el("svg:circle", { cx: X(p.mean_pred), cy: Y(p.obs_freq), r: 5 + Math.sqrt(p.n) / 40, fill: "var(--accent)", "fill-opacity": 0.55, stroke: "#fff" }, el("svg:title", {}, `said ${pct(p.mean_pred, 0)}, rained ${pct(p.obs_freq, 0)} (${p.n} days)`))));
    const row = cal.find((r) => r.model === calState.model && r.calibration === kind);
    const conf = D.calibration.conformal.find((c) => c.alpha === 0.1);
    $("#calInfo").replaceChildren(el("div", { class: "muted" }, kind === "none" ? "As the model gave it" : "After recalibration"), el("div", { class: "bigno" }, f4(row.ece)),
      el("p", { class: "muted" }, `Average gap between promised and actual chance (lower is better). ${row.ece < 0.006 ? "Dots hug the diagonal: when it says 70%, it rains about 70% of the time." : "Dots drift from the diagonal: this model needs recalibrating before you quote its percentages."}`),
      el("hr", { style: { border: 0, borderTop: "1px solid var(--line)", margin: "16px 0" } }),
      el("b", {}, "Can it say \"I don't know\"?"),
      el("p", { class: "muted", style: { marginTop: "6px" } }, `Asked for 90% confidence, the answer sets were right ${pct(conf.coverage)} of the time overall, but only ${pct(conf.coverage_wet_days, 0)} on days that turned out wet, and ${pct(conf.coverage_JJAS, 0)} in monsoon months. Confidence is easier on dry days.`));
  };
  segmented($("#calModel"), [{ value: "lightgbm", label: "LightGBM" }, { value: "logistic_l2", label: "Logistic" }], "lightgbm", (v) => { calState.model = v; draw(); });
  toggle($("#calToggle"), draw);
  onVisible($("#calibration"), draw);
}

/* ---------- 6. replay ---------- */
function replay() {
  const R = D.replay, cities = Object.keys(R.stations).sort(), sel = $("#rpCity"), day = $("#rpDay");
  cities.forEach((c) => sel.append(el("option", { value: c }, c)));
  sel.value = "Mumbai";
  day.max = R.days.length - 1;
  const spreadAt = (st, i) => { const v = R.models.map((_, k) => st.p[k][i] / 1000), m = v.reduce((a, b) => a + b) / v.length; return Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length); };
  let bestDay = 0, bestSp = -1; R.days.forEach((_, i) => { const sp = spreadAt(R.stations.Mumbai, i); if (R.stations.Mumbai.y[i] >= 0 && sp > bestSp) { bestSp = sp; bestDay = i; } });
  day.value = bestDay;
  const draw = () => {
    const c = sel.value, i = +day.value, st = R.stations[c];
    $("#rpDate").textContent = R.days[i];
    const probs = R.models.map((_, k) => st.p[k][i] / 1000);
    $("#rpGrid").replaceChildren(...R.models.map((m, k) => el("div", { class: "drop-gauge" },
      el("div", { class: "tank" }, el("div", { class: "water", style: { height: probs[k] * 100 + "%" } })), el("b", {}, pct(probs[k], 0)), el("small", {}, R.names[k]))));
    const w = $("#rpWeather"), wet = st.y[i] === 1, spread = Math.sqrt(probs.reduce((a, p) => a + (p - probs.reduce((x, y) => x + y) / probs.length) ** 2, 0) / probs.length);
    w.classList.remove("show"); $("#rpStrip").classList.remove("revealed");
    w.replaceChildren(el("div", { class: "big" }, wet ? "\u2614" : "\u2600\uFE0F"), el("div", {}, el("h3", {}, st.y[i] < 0 ? "No record" : wet ? `It rained: ${Number(st.mm[i]).toFixed(1)} mm` : "It stayed dry"),
      el("div", { class: "muted" }, `Models ${spread < 0.05 ? "agreed" : spread < 0.1 ? "mostly agreed" : "disagreed"} (spread ${(spread * 100).toFixed(0)} points). Climatology said ${pct(probs[10], 0)}.`)));
    ask(c, i, probs, st);
    const sp = $("#rpSpark"), n = R.days.length, X = (j) => (j / (n - 1)) * 800, Y = (p) => 60 - p * 56;
    sp.replaceChildren(el("svg:polyline", { fill: "none", stroke: "var(--accent)", "stroke-width": 1.6, points: st.p[0].map((p, j) => `${X(j)},${Y(p / 1000)}`).join(" ") }),
      ...st.y.map((y, j) => (y === 1 ? el("svg:line", { x1: X(j), x2: X(j), y1: 62, y2: 56, stroke: "var(--blue)", "stroke-width": 1.2 }) : null)),
      el("svg:line", { x1: X(i), x2: X(i), y1: 0, y2: 64, stroke: "var(--amber)", "stroke-width": 2 }));
  };
  const typed = $("#rpType");
  $("#rpCities").replaceChildren(...cities.map((c) => el("option", { value: c })));
  const sync = () => { typed.value = sel.value; };
  typed.addEventListener("input", () => {
    const q = typed.value.trim().toLowerCase(), hit = cities.find((c) => c.toLowerCase() === q) || (q.length >= 3 ? cities.find((c) => c.toLowerCase().startsWith(q)) : null);
    if (hit) { sel.value = hit; draw(); }
  });
  typed.addEventListener("change", sync);
  typed.addEventListener("focus", () => typed.select());
  [sel, day].forEach((n) => n.addEventListener("input", () => { sync(); draw(); }));
  $("#rpBtn").addEventListener("click", async () => { await progressButton($("#rpBtn"), "Reveal tomorrow", async () => { $("#rpWeather").classList.add("show"); $("#rpStrip").classList.add("revealed"); }, "Revealed \u2713", 1100); });
  draw();
  sync();
  window.__selectReplayCity = (c) => { sel.value = c; sync(); draw(); };
}

/* ---------- 6b. ask a city: the answer, all models, and why this one ---------- */
const MODEL_FAM = () => Object.fromEntries(D.models.models.map((m) => [m.key, m.family]));
function humanFeat(f) {
  if (FEATURE_NAMES[f]) return FEATURE_NAMES[f];
  let m;
  if ((m = f.match(/^r_lag(\d+)$/))) return +m[1] === 0 ? "Rain yesterday" : `Rain ${+m[1] + 1} days ago`;
  if ((m = f.match(/^r_wet_lag(\d+)$/))) return +m[1] === 0 ? "Was yesterday wet" : `Was it wet ${+m[1] + 1} days ago`;
  const pre = { e_: "ERA5 ", p_: "NASA POWER ", g_: "Nearby cities: ", c_: "Calendar: ", r_: "Rain: " }[f.slice(0, 2)] || "";
  return pre + f.slice(pre ? 2 : 0).replace(/_/g, " ");
}
function stackVs(other) {
  if (other === "stack") return null;
  const [a, b] = ["stack", other].sort(), pr = D.pairs[a + "|" + b];
  if (!pr) return null;
  const [g, lo, hi] = pr;
  return a === "stack" ? [g, lo, hi] : [-g, -hi, -lo];
}
function ask(city, i, probs, st) {
  const R = D.replay, W = D.why, fk = MODEL_FAM(), final = probs[0], usual = probs[10];
  const call = final >= 0.5 ? ["rain", "Likely rain"] : final < 0.2 ? ["dry", "Likely dry"] : ["toss", final >= 0.35 ? "Leans wet" : "Leans dry"];
  const C = 2 * Math.PI * 62;
  const circle = el("svg:circle", { cx: 75, cy: 75, r: 62, fill: "none", stroke: "var(--accent)", "stroke-width": 12, "stroke-linecap": "round", "stroke-dasharray": `0 ${C}` });
  const dial = el("div", { class: "dial" }, el("svg:svg", { viewBox: "0 0 150 150" }, el("svg:circle", { cx: 75, cy: 75, r: 62, fill: "none", stroke: "var(--tint)", "stroke-width": 12 }), circle), el("b", {}, pct(final, 0)));
  requestAnimationFrame(() => requestAnimationFrame(() => circle.setAttribute("stroke-dasharray", `${C * final} ${C}`)));
  const times = usual > 0.01 ? final / usual : null;
  const bin = Math.min(9, Math.floor(final * 10)), rel = W.stack_reliability[bin];
  $("#rpVerdict").replaceChildren(dial, el("div", {},
    el("span", { class: "call " + call[0] }, call[1]),
    el("h3", {}, `${pct(final, 0)} chance of rain tomorrow in ${city}`),
    el("div", { class: "muted" }, `This is the Stack, our headline model. The usual chance for this date is ${pct(usual, 0)}${times ? `, so today is ${times >= 1.15 ? times.toFixed(1) + "\u00d7 more" : times <= 0.87 ? (1 / times).toFixed(1) + "\u00d7 less" : "about as"} likely than normal` : ""}.`),
    rel && rel.wet != null ? el("div", { class: "muted", style: { marginTop: "6px" } }, `Track record: across all 34 cities, on the ${rel.n.toLocaleString()} test days when it said ${bin * 10}\u2013${bin * 10 + 10}%, it rained ${pct(rel.wet, 0)} of the time.`) : null));

  /* strip of all models */
  const order = R.models.map((k, j) => ({ k, j, name: R.names[j], p: probs[j] })).sort((a, b) => a.p - b.p);
  const axis = el("div", { class: "axis" }), tip = el("div", { class: "tip muted" }, "Tap or hover a dot to see that model.");
  [0, 25, 50, 75, 100].forEach((t) => { axis.append(el("div", { class: "grid", style: { left: t + "%" } }), el("div", { class: "tick", style: { left: t + "%" } }, t + "%")); });
  const rowOf = (n) => 14 + ((n * 37) % 100) * 0.9;
  order.forEach((o, n) => {
    const isFinal = o.k === "stack", cs = W.city[city] ? W.city[city][o.k] : null;
    const d = el("button", { class: "dot" + (isFinal ? " final" : ""), "aria-label": `${o.name} ${pct(o.p, 0)}`, style: { left: o.p * 100 + "%", top: (isFinal ? 50 : [20, 78, 38, 62][n % 4]) + "%", background: fam(fk[o.k]) } });
    const show = () => tip.replaceChildren(el("b", {}, `${o.name}: ${pct(o.p, 0)}`), ` \u00b7 ${isFinal ? "this is our answer" : `${o.p > final ? "+" : ""}${((o.p - final) * 100).toFixed(0)} points from the Stack`}${cs != null ? ` \u00b7 skill in ${city}: ${pct(cs)}` : ""}`);
    ["mouseenter", "focus", "click"].forEach((ev) => d.addEventListener(ev, show));
    axis.append(d);
  });
  if (st.y[i] >= 0) axis.append(el("div", { class: "dot obs", style: { left: (st.y[i] === 1 ? 100 : 0) + "%", top: "92%", opacity: 0 }, title: "what happened" }));
  $("#rpStrip").replaceChildren(el("div", { class: "muted", style: { fontSize: "13px" } }, "Every model's chance of rain for tomorrow. The big purple dot is the answer we stand behind; the spread shows how much the models disagree. The diamond shows what happened once you reveal it."), axis, tip);

  /* why this value */
  const stackM = D.models.models.find((m) => m.key === "stack"), rank = D.models.models.findIndex((m) => m.key === "stack") + 1;
  const cityRows = R.models.map((k, j) => ({ k, name: R.names[j], j, sk: W.city[city] ? W.city[city][k] : 0, p: probs[j] }));
  const cityOrder = [...cityRows].sort((a, b) => b.sk - a.sk), cityRank = cityOrder.findIndex((r) => r.k === "stack") + 1, cityBest = cityOrder[0];
  const lg = stackVs("lightgbm"), lgText = lg ? (lg[1] > 0 || lg[2] < 0 ? "a real but tiny gap" : "statistically tied") : "";
  const mean = probs.reduce((a, b) => a + b) / probs.length, spread = Math.sqrt(probs.slice(0, 9).reduce((a, p) => a + (p - mean) ** 2, 0) / 9);
  const drv = (D.drivers.stations[city] || [])[i] || [];
  const reasons = [
    el("div", { class: "reason" }, el("h4", {}, "1. Best record overall"), el("span", { class: "n" }, `#${rank} of ${D.models.models.length}`),
      el("p", {}, `Across ${D.models.n_test_days.toLocaleString()} unseen days the Stack scores skill ${pct(stackM.bss)}. LightGBM, its closest rival, is ${lgText}. Every model was frozen before the test years were opened, so this ranking is not tuned to the answers.`)),
    el("div", { class: "reason" }, el("h4", {}, `2. Fair in ${city}`), el("span", { class: "n" }, `#${cityRank} of ${cityRows.length}`),
      el("p", {}, cityBest.k === "stack" ? `Here the Stack is also the best of the eleven.` : `${cityBest.name} scores ${((cityBest.sk - W.city[city].stack) * 100).toFixed(1)} points higher in this one city. We do not switch per city: that gap is the size luck produces, and picking winners after the fact would overstate skill.`)),
    el("div", { class: "reason" }, el("h4", {}, "3. Models " + (spread < 0.05 ? "agree today" : spread < 0.1 ? "mostly agree" : "disagree today")), el("span", { class: "n" }, `${(spread * 100).toFixed(0)} pts`),
      el("p", {}, spread < 0.05 ? "When they all say the same thing, the choice hardly matters." : "When they differ, a blend that learned how much to trust each one is safer than betting on any single model.")),
  ];
  const drvBox = drv.length ? el("div", {}, el("h4", { style: { margin: "18px 0 0", fontSize: "15px" } }, "What pushed the number (from LightGBM, the Stack's biggest ingredient)"),
    el("div", { class: "drv" }, ...drv.map(([f, c]) => el("span", { class: c > 0 ? "up" : "dn" }, `${humanFeat(D.drivers.features[f])} ${c > 0 ? "\u2192 rain" : "\u2192 dry"}`)))) : null;
  const maxSk = Math.max(...cityRows.map((r) => r.sk), 0.01);
  const ranking = el("div", { class: "rank" }, el("h4", { style: { margin: "18px 0 4px", fontSize: "15px" } }, `Why not the others? Skill in ${city}, and the overall verdict against the Stack`),
    ...cityOrder.map((r) => {
      const v = stackVs(r.k), small = v && Math.abs(v[0]) < 0.0006;
      const verdict = r.k === "stack" ? "our answer" : !v ? "" : v[1] > 0 ? (small ? "slightly behind" : "clearly behind") : v[2] < 0 ? (small ? "slightly ahead" : "clearly ahead") : "tied overall";
      return el("div", { class: "rk" + (r.k === "stack" ? " me" : "") }, el("span", {}, r.name),
        el("div", { class: "bar" }, el("i", { style: { width: Math.max(2, r.sk / maxSk * 100) + "%", background: fam(fk[r.k]) } })),
        el("span", { class: "mono" }, pct(r.sk)), el("span", { class: "gap muted" }, verdict));
    }));
  $("#rpWhy").replaceChildren(el("h3", {}, "Why this value, and not another model's"), el("div", { class: "reasons" }, ...reasons), drvBox, ranking);
}

/* ---------- 7. decisions ---------- */
function decisions() {
  const rows = D.decisions.reservoir, order = [["none", "No forecast"], ["climatology", "Calendar average"], ["logistic_l2", "Logistic"], ["lightgbm", "LightGBM"], ["graph", "Graph model"], ["oracle", "Perfect foresight"]];
  const cities = ["mean", "Mumbai", "Delhi", "Chennai", "Kolkata", "Bengaluru", "Guwahati"];
  const draw = (city) => {
    const vals = order.map(([k]) => rows.find((r) => r.forecast === k)[city]), lo = Math.min(...vals), hi = Math.max(...vals);
    const host = $("#tankRows");
    host.replaceChildren(...order.map(([k, label], i) => {
      const fill = el("i");
      requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = (((vals[i] - lo) / (hi - lo || 1)) * 0.88 + 0.08) * 100 + "%")));
      return el("div", { class: "trow" }, el("span", {}, label), el("div", { class: "tbar" }, fill), el("b", { class: "mono" }, vals[i].toFixed(3)));
    }));
    const gap = vals[5] - vals[0], got = vals[3] - vals[0];
    $("#resNote").textContent = gap > 0.002 ? `LightGBM captures ${Math.round((got / gap) * 100)}% of the distance between no forecast and perfect foresight. Reward is per day: water delivered minus flood damage.` : "Here a forecast changes almost nothing: the reservoir rarely gets close to overflowing.";
  };
  segmented($("#resCity"), cities.map((c) => ({ value: c, label: c === "mean" ? "Average" : c })), "mean", draw);
  onVisible($("#decisions"), () => draw("mean"));
}

/* ---------- 8. explain ---------- */
function explain() {
  const fams = D.explain.families, mx = Math.max(...fams.map((f) => f.mean_abs_shap_lightgbm)), colors = ["var(--fam-boosting)", "var(--blue)", "var(--amber)", "var(--pink)", "var(--violet)"];
  const sorted = [...fams].sort((a, b) => b.mean_abs_shap_lightgbm - a.mean_abs_shap_lightgbm);
  $("#ripples").replaceChildren(...sorted.map((f, i) => {
    const d = 64 + 110 * (f.mean_abs_shap_lightgbm / mx);
    return el("div", { class: "card fam-card", style: { "--c": colors[i % 5] } }, el("div", { class: "disc", style: { width: d + "px", height: d + "px", animationDelay: i * 0.4 + "s" } }, (f.mean_abs_shap_lightgbm).toFixed(2)),
      el("b", {}, f.family), el("div", { class: "muted", style: { fontSize: "13px" } }, `Shuffling it costs ${f.permutation_brier_increase.toFixed(3)} Brier`));
  }));
  $("#ripples").className = "ripples";
  $("#topFeatures").replaceChildren(el("span", { class: "muted", style: { width: "100%" } }, "Top single clues:"), ...D.explain.top_features.map((t, i) => el("span", { class: "chip" }, `${i + 1}. ${FEATURE_NAMES[t.feature] || t.feature}`)));
}

function limits() {
  const items = [["Live is weaker", "The live panel uses fewer inputs than the benchmark, and its skill is small beyond day two."], ["Occurrence, not amount", "The question is rain or no rain (2.5 mm or more). How much it rains is a separate problem."],
    ["34 cities, not a map", "One IMD grid cell per city. Rain elsewhere is not evaluated."], ["Ties are real", "The top boosted models differ by less than 0.0005 Brier. Treat them as a group."],
    ["Late additions", "AdaBoost was added after seeing test scores. The foundation-model check covers 2015\u20132022 only and added nothing over a simple summary of the same grid."], ["Later experiments", "Added after test scores were seen: EMOS-style post-processing scored 0.0983 (stack 0.0979), PPO came closer to the simple reservoir agent than DQN or CQL, pretraining helped only with 10% of labels, and PCMCI found no climate-index link to monsoon rain."]];
  $("#limitCards").replaceChildren(...items.map(([h, p]) => el("div", { class: "card" }, el("h3", {}, h), el("p", {}, p))));
}

function globalSearch() {
  const items = [...D.models.models.map((m) => ({ label: m.name, kind: "model", key: m.key })), ...D.stations.map((s) => ({ label: s.name, kind: "city" }))];
  searchExpand($("#search"), items, (h) => {
    if (h.kind === "model") { $("#models").scrollIntoView({ behavior: "smooth" }); const c = $("#m-" + h.key); setTimeout(() => { c.scrollIntoView({ behavior: "smooth", block: "center" }); c.animate([{ boxShadow: "0 0 0 0 #3ddcc3" }, { boxShadow: "0 0 0 14px transparent" }], { duration: 1100, iterations: 2 }); }, 450); }
    else { window.__selectCity(h.label); $("#map").scrollIntoView({ behavior: "smooth" }); if ($(`#rpCity option[value="${h.label}"]`)) window.__selectReplayCity(h.label); }
  });
}

boot().catch((e) => { console.error(e.stack); document.body.prepend(el("pre", { style: { color: "#ff6b8b", padding: "80px 20px 0" } }, "Failed to load: " + e.message)); });
