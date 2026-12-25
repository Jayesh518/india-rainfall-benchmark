/* Light/dark theme. The choice is remembered; the new theme wipes in from the button. */
const root = document.documentElement;
const current = () => root.dataset.theme || "dark";

export function themeButton(host) {
  const b = document.createElement("button");
  b.className = "icon-btn theme-btn"; b.type = "button"; b.id = "themeBtn";
  const paint = () => {
    const light = current() === "light";
    b.textContent = light ? "\u263E" : "\u2600";
    b.setAttribute("aria-label", light ? "Switch to dark theme" : "Switch to light theme");
  };
  paint();
  b.addEventListener("click", () => {
    const next = current() === "light" ? "dark" : "light";
    const apply = () => { root.dataset.theme = next; try { localStorage.setItem("theme", next); } catch { /* private mode */ } paint(); };
    if (!document.startViewTransition || matchMedia("(prefers-reduced-motion: reduce)").matches) return apply();
    const r = b.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
    const far = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    document.startViewTransition(apply).ready.then(() =>
      root.animate({ clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${far}px at ${x}px ${y}px)`] },
        { duration: 650, easing: "cubic-bezier(.6,0,.2,1)", pseudoElement: "::view-transition-new(root)" }));
  });
  host.prepend(b);
}
