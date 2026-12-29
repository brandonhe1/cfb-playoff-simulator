import { h, hideTip } from "./dom.js";
import * as matchups from "./pages/matchups.js";
import * as method from "./pages/method.js";
import * as odds from "./pages/odds.js";
import * as performance from "./pages/performance.js";
import * as simulator from "./pages/simulator.js";

const pages = {
  odds: [odds, "Odds"], simulator: [simulator, "Simulator"], matchups: [matchups, "Matchups"],
  performance: [performance, "Performance"], method: [method, "Method"],
};
const main = document.getElementById("main");

function show(data, moveFocus) {
  const name = location.hash.slice(1);
  if (name === "main") return; // the skip link
  const key = name in pages ? name : "odds";
  const [page, title] = pages[key];
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#${key}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  document.title = `${title} | College Football Playoff Simulator`;
  hideTip();
  page.render(main, data);
  if (moveFocus) {
    scrollTo(0, 0);
    main.focus({ preventScroll: true });
  }
}

try {
  const response = await fetch("data/site.json");
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const data = await response.json();
  addEventListener("hashchange", () => show(data, true));
  show(data, false);
} catch (error) {
  console.error(error);
  main.replaceChildren(h("h1", {}, "The forecast didn't load"), h("p", {}, "Check your connection and reload the page."));
}
