/* Phase 16: the live 5-day forecast. Needs the Python service (uvicorn api.main:app). */
import { $, el, fam, pct, segmented, progressButton, skeleton } from "./ui.js";

const NAMES = { stack: "Stack", vote_gbm: "GBM vote", lightgbm: "LightGBM", xgboost: "XGBoost", catboost: "CatBoost", hist_gb: "HistGB",
  rf: "Random forest", mlp: "MLP", logistic_l2: "Logistic" };
const FAMILY = { stack: "ensemble", vote_gbm: "ensemble", lightgbm: "boosting", xgboost: "boosting", catboost: "boosting", hist_gb: "boosting",
  rf: "forest", mlp: "neural", logistic_l2: "linear" };
const DAY_NAMES = ["Today", "Tomorrow", "Day 3", "Day 4", "Day 5"];
let data = null, scores = null, day = 0;

const nice = (iso) => new Date(iso + "T00:00:00").toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short" });
const call = (p) => (p >= 0.5 ? ["rain", "Likely rain"] : p < 0.2 ? ["dry", "Likely dry"] : ["toss", p >= 0.35 ? "Leans wet" : "Leans dry"]);
const icon = (p) => (p >= 0.5 ? "\u2614" : p >= 0.2 ? "\u26C5" : "\u2600\uFE0F");
const row = (h, m) => scores && scores.rows.find((r) => r.h === h && r.model === m);

export async function live() {
  const input = $("#liveCity"), btn = $("#liveBtn");
  scores = await fetch("data/live_scores.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  const cities = await fetch("api/cities").then((r) => (r.ok ? r.json() : null)).catch(() => null);
  if (!cities) {
    $("#liveOut").replaceChildren(el("div", { class: "card" }, el("h3", {}, "The live service is not running"),
      el("p", { class: "muted" }, "This panel needs the Python service. Start it with  uvicorn api.main:app  and open http://127.0.0.1:8000")));
    btn.disabled = true;
    return;
  }
  $("#liveCities").replaceChildren(...cities.map((c) => el("option", { value: c })));
  const go = async () => {
    const q = input.value.trim().toLowerCase();
    const city = cities.find((c) => c.toLowerCase() === q) || cities.find((c) => q.length >= 3 && c.toLowerCase().startsWith(q));
    if (!city) { $("#liveOut").replaceChildren(el("div", { class: "card muted" }, `Pick one of the ${cities.length} cities, for example Mumbai or Chennai.`)); return; }
    input.value = city;
    skeleton($("#liveOut"), 4, 90);
    await progressButton(btn, "Get forecast", async () => {
      try {
        const r = await fetch("api/live?city=" + encodeURIComponent(city));
        const body = await r.json();
        if (!r.ok) throw new Error(body.detail || r.statusText);
        data = body; day = 0; draw();
      } catch (e) {
        $("#liveOut").replaceChildren(el("div", { class: "card" }, el("h3", {}, "No forecast right now"), el("p", { class: "muted" }, String(e.message))));
      }
    }, "Done \u2713", 900);
  };
  btn.addEventListener("click", go);
  input.addEventListener("focus", () => input.select());
  input.addEventListener("keydown", (e) => e.key === "Enter" && go());
}

function draw() {
  const cards = data.days.map((d, i) => {
    const p = d.models.stack;
    const c = el("button", { class: "daycard" + (i === day ? " on" : ""), "aria-pressed": i === day },
      el("small", {}, DAY_NAMES[i]), el("span", { class: "muted" }, nice(d.date)), el("span", { class: "ic" }, icon(p)),
      el("div", { class: "tank" }, el("div", { class: "water", style: { height: p * 100 + "%" } })), el("b", {}, pct(p, 0)),
      el("small", { class: "muted" }, `usual ${pct(d.usual, 0)}`));
    c.addEventListener("click", () => { day = i; draw(); });
    return c;
  });
  $("#liveOut").replaceChildren(
    el("div", { class: "muted", style: { fontSize: "13px", margin: "4px 0 10px" } }, `${data.city} \u00b7 issued ${nice(data.issued)} from weather data up to 21:00 UTC the day before \u00b7 fetched ${data.fetched_utc} UTC`),
    el("div", { class: "days" }, ...cards), why(), week());
}

function why() {
  const d = data.days[day], h = d.h, p = d.models.stack, [cls, label] = call(p);
  const s = row(h, "stack"), bin = scores && scores.stack_reliability[h] ? scores.stack_reliability[h][Math.min(9, Math.floor(p * 10))] : null;
  const vals = Object.entries(d.models).sort((a, b) => b[1] - a[1]);
  const spread = vals[0][1] - vals[vals.length - 1][1];
  const trend = scores ? el("div", { class: "fade" }, el("h4", {}, "How much to trust each day (skill over the usual chance, 2015\u20132024)"),
    ...data.days.map((x, i) => { const r = row(x.h, "stack"); return el("div", { class: "rk" + (i === day ? " me" : "") }, el("span", {}, DAY_NAMES[i]),
      el("div", { class: "bar" }, el("i", { style: { width: Math.max(2, (r ? r.bss : 0) / (row(1, "stack").bss || 1) * 100) + "%", background: "var(--accent)" } })),
      el("span", { class: "mono" }, r ? pct(r.bss) : "\u2013"), el("span", {})); })) : null;
  const ranking = el("div", { class: "rank" }, el("h4", {}, "Every model for this day, and how it has done against LightGBM"),
    ...vals.map(([m, v]) => {
      const r = row(h, m), g = r ? r.gain_vs_lgbm : 0;
      const verdict = m === "stack" ? "our answer" : m === "lightgbm" ? "reference" : !r ? "" : r.gain_vs_lgbm_lo > 0 ? "beats it" : r.gain_vs_lgbm_hi < 0 ? (g > -0.0006 ? "slightly behind" : "behind") : "tied";
      return el("div", { class: "rk" + (m === "stack" ? " me" : "") }, el("span", {}, NAMES[m] || m),
        el("div", { class: "bar" }, el("i", { style: { width: Math.max(1, v * 100) + "%", background: fam(FAMILY[m]) } })),
        el("span", { class: "mono" }, pct(v, 0)), el("span", { class: "gap muted" }, verdict));
    }));
  const nwp = d.open_meteo_prob == null && d.open_meteo_mm == null ? null : el("div", { class: "reason" }, el("h4", {}, "A second opinion"),
    el("span", { class: "n" }, d.open_meteo_prob == null ? `${d.open_meteo_mm} mm` : pct(d.open_meteo_prob, 0)),
    el("p", {}, `Open-Meteo's own weather-model forecast (${d.open_meteo_mm ?? "?"} mm expected). It sees the future atmosphere and we do not, and it is not scored in our benchmark. Its number is the highest hourly chance in the day, so it is not the same quantity.`));
  return el("div", { class: "card why" }, el("span", { class: "call " + cls }, label),
    el("h3", {}, `${pct(p, 0)} chance of rain ${day < 2 ? DAY_NAMES[day].toLowerCase() : "on " + nice(d.date)} in ${data.city}`),
    el("div", { class: "reasons" },
      el("div", { class: "reason" }, el("h4", {}, "Against a normal day"), el("span", { class: "n" }, pct(d.usual, 0)),
        el("p", {}, `is the usual chance for this date. Today's weather moves it ${p >= d.usual ? "up" : "down"} by ${Math.abs((p - d.usual) * 100).toFixed(0)} points.`)),
      el("div", { class: "reason" }, el("h4", {}, "Its record at this range"), el("span", { class: "n" }, s ? pct(s.bss) : "\u2013"),
        el("p", {}, bin && bin.wet != null ? `skill. On past test days when it said about this much, it rained ${pct(bin.wet, 0)} of the time (${bin.n.toLocaleString()} cases).` : "skill over the usual chance.")),
      el("div", { class: "reason" }, el("h4", {}, spread < 0.1 ? "Models agree" : "Models differ"), el("span", { class: "n" }, `${(spread * 100).toFixed(0)} pts`),
        el("p", {}, "between the highest and lowest model. The Stack weighs them by how they did on 2012\u20132014.")),
      nwp),
    ranking, trend);
}

function week() {
  const w = data.past_week, max = Math.max(...w.map((x) => x.rain), 2.5);
  return el("div", { class: "card", style: { marginTop: "16px" } }, el("h3", {}, "What the models looked at: the last 7 full days"),
    el("div", { class: "week" }, ...w.map((x) => el("div", { class: "wd" }, el("div", { class: "col" }, el("i", { style: { height: (x.rain / max) * 100 + "%" } })),
      el("b", {}, `${x.rain} mm`), el("small", { class: "muted" }, nice(x.date)), el("small", {}, `${Math.round(x.temp)}\u00b0 \u00b7 ${Math.round(x.rh)}% RH`),
      el("small", { class: "muted" }, `${Math.round(x.pressure)} hPa \u00b7 cloud ${Math.round(x.cloud)}%`)))),
    el("div", { class: "muted", style: { fontSize: "12px", marginTop: "8px" } }, "Weather values are Open-Meteo estimates for the city's grid cell, not gauge readings. Weather data by Open-Meteo.com (CC BY 4.0)."));
}
