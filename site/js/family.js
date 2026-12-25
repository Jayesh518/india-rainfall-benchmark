import { $, el, fam, pct, f3, f4, getJSON } from "./ui.js";
import { FAMILIES } from "./families.js";
import { themeButton } from "./theme.js";

themeButton($("#navActions"));

const data = await getJSON("models");
const key = new URLSearchParams(location.search).get("f");
const i = Math.max(0, FAMILIES.findIndex((f) => f.key === key));
const F = FAMILIES[i], color = fam(F.key);
const all = data.models, mine = all.filter((m) => m.family === F.key), best = mine[0], top = all[0];
const rankOf = (m) => all.indexOf(m) + 1;
document.title = `${F.name} | Rain Race`;

/* the story of this family's best model, worked out from the numbers */
const gap = best.brier - top.brier;
const verdict = best === top ? `${best.name} is the best of all ${all.length} models.`
  : `Its best member, ${best.name}, ranks ${rankOf(best)} of ${all.length}, ${gap.toFixed(4)} Brier behind ${top.name}.`;

const lo = top.brier, hi = Math.max(...all.filter((m) => m.key !== "persistence").map((m) => m.brier));
const bar = (m, mineRow) => {
  const fill = el("i", { style: { background: mineRow ? color : "var(--fam-baseline)" } });
  requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = Math.max(3, Math.min(1, (hi - m.brier) / (hi - lo)) * 100) + "%")));
  return el("div", { class: "frow" + (mineRow ? " me" : "") }, el("span", {}, m.name), el("div", { class: "fbar" }, fill), el("b", { class: "mono" }, f4(m.brier)));
};
const refs = [top, ...all.filter((m) => m.key === "logistic_l2" || m.key === "climatology_doy")].filter((m) => m.family !== F.key);

const prev = FAMILIES[(i + FAMILIES.length - 1) % FAMILIES.length], next = FAMILIES[(i + 1) % FAMILIES.length];
$("#famPage").replaceChildren(
  el("div", { class: "eyebrow", style: { color } }, `Model family ${i + 1} of ${FAMILIES.length}`),
  el("h2", {}, el("span", { class: "fam-icon", style: { color } }, F.icon), " ", F.name),
  el("p", { class: "lede" }, F.one),
  el("div", { class: "card verdict-line", style: { borderLeft: `4px solid ${color}` } }, el("b", {}, verdict)),
  el("h3", { class: "sub" }, "How it works"),
  el("ol", { class: "steps" }, ...F.how.map((t, n) => el("li", { class: "card handoff", style: { animationDelay: n * 120 + "ms" } }, el("span", { class: "no", style: { background: color } }, n + 1), t))),
  el("div", { class: "trio" },
    el("div", { class: "card" }, el("h3", {}, "Why it is in the race"), el("p", { class: "muted" }, F.why)),
    el("div", { class: "card" }, el("h3", {}, "Strength"), el("p", { class: "muted" }, F.good)),
    el("div", { class: "card" }, el("h3", {}, "Weakness"), el("p", { class: "muted" }, F.bad))),
  el("h3", { class: "sub" }, "Score on the unseen years (Brier: shorter bar is worse)"),
  el("div", { class: "card frows" }, ...mine.map((m) => bar(m, true)), refs.length ? el("div", { class: "muted sep" }, "For comparison") : null, ...refs.map((m) => bar(m, false))),
  el("h3", { class: "sub" }, `The ${mine.length === 1 ? "model" : mine.length + " models"}`),
  el("div", { class: "grid" }, ...mine.map((m) => el("article", { class: "card mcard", style: { "--c": color } },
    el("div", { class: "fam" }, `#${rankOf(m)} of ${all.length}`), el("h3", {}, m.name), el("p", {}, m.blurb),
    el("div", { class: "mini" }, el("div", {}, el("b", {}, pct(m.bss)), "Skill"), el("div", {}, el("b", {}, f3(m.auc)), "AUC"), el("div", {}, el("b", {}, f4(m.ece)), "Honesty gap"))))),
  el("div", { class: "pager" }, el("a", { class: "btn ghost", href: `family.html?f=${prev.key}` }, "\u2190 " + prev.name), el("a", { class: "btn", href: `family.html?f=${next.key}` }, next.name + " \u2192")),
);
