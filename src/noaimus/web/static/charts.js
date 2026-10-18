"use strict";

// Line charts for the dashboard, drawn as SVG. A chart is described by a spec;
// `lineChart` returns its HTML, and the hover layer finds the spec again by the
// chart's id. Every value a chart shows is also in the table under it.
//
// spec = {
//   series: [{name, colour, points: [{x, y, low?, high?, at?}], band?, line?, dot?}],
//   x: {format, label}, y: {format, domain?, reference?},
//   click?: (at) => void,   // called with the `at` of the nearest point
//   size?: "small" | "normal" | "wide",
// }

const CHARTS = new Map();
let chartCount = 0;
// The canvas of each size of chart, close to the size it is shown at, so that
// text and lines keep their size on the page.
const VIEWS = {
  small: { width: 360, height: 170, left: 40, right: 10, top: 10, bottom: 24 },
  normal: { width: 560, height: 200, left: 48, right: 14, top: 10, bottom: 26 },
  wide: { width: 1180, height: 240, left: 52, right: 16, top: 10, bottom: 26 },
};

// The nth colour of the categorical palette, from 0.
function category(n) {
  return `var(--cat-${(n % 8) + 1})`;
}

function chartDomain(values, reference) {
  const all = reference === undefined ? values : [...values, reference];
  let low = Math.min(...all), high = Math.max(...all);
  if (low === high) {
    low -= Math.abs(low) * 0.1 || 1;
    high += Math.abs(high) * 0.1 || 1;
  }
  const t = ticks(low, high);
  return [Math.min(low, t[0]), Math.max(high, t[t.length - 1])];
}

function pathOf(points, x, y) {
  return points.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)} ${y(p.y).toFixed(1)}`).join("");
}

function bandOf(points, x, y) {
  const upper = points.map((p, i) => `${i ? "L" : "M"}${x(p.x).toFixed(1)} ${y(p.high).toFixed(1)}`);
  const lower = [...points].reverse().map((p) => `L${x(p.x).toFixed(1)} ${y(p.low).toFixed(1)}`);
  return `${upper.join("")}${lower.join("")}Z`;
}

function legendHtml(series) {
  if (series.length < 2) return "";
  return `<div class="chart-legend">${series.map((s) =>
    `<span><i class="${s.line === false ? "dot" : "key"}" style="--c:${s.colour}"></i>${esc(s.name)}</span>`).join("")}</div>`;
}

function tableHtml(spec, xs) {
  const head = spec.series.map((s) => `<th class="num">${esc(s.name)}</th>`).join("");
  const rows = xs.map((x) => {
    const cells = spec.series.map((s) => {
      const p = s.points.find((point) => point.x === x);
      if (!p) return `<td class="num muted">–</td>`;
      const range = p.low === undefined ? "" : ` <span class="muted">(${spec.y.format(p.low)} to ${spec.y.format(p.high)})</span>`;
      return `<td class="num">${esc(spec.y.format(p.y))}${range}</td>`;
    }).join("");
    return `<tr><th scope="row" class="num">${esc(spec.x.format(x))}</th>${cells}</tr>`;
  }).join("");
  return `<details class="chart-table"><summary>Table</summary><div class="scroll">
    <table class="plain"><thead><tr><th class="num">${esc(spec.x.label)}</th>${head}</tr></thead>
    <tbody>${rows}</tbody></table></div></details>`;
}

function lineChart(spec) {
  const id = `chart-${++chartCount}`;
  const points = spec.series.flatMap((s) => s.points);
  const xs = [...new Set(points.map((p) => p.x))].sort((a, b) => a - b);
  if (!xs.length) return `<p class="note">Nothing logged yet.</p>`;
  const ys = points.flatMap((p) => (p.low === undefined ? [p.y] : [p.y, p.low, p.high]));
  const yDomain = spec.y.domain || chartDomain(ys, spec.y.reference);
  let xDomain = [xs[0], xs[xs.length - 1]];
  if (xDomain[0] === xDomain[1]) xDomain = [xDomain[0] - 1, xDomain[1] + 1];
  const VIEW = VIEWS[spec.size || "normal"];
  const x = scale(xDomain, [VIEW.left, VIEW.width - VIEW.right]);
  const y = scale(yDomain, [VIEW.height - VIEW.bottom, VIEW.top]);
  CHARTS.set(id, { spec, xs, x, view: VIEW });

  const grid = ticks(...yDomain).map((v) => `
    <line class="grid" x1="${VIEW.left}" x2="${VIEW.width - VIEW.right}" y1="${y(v)}" y2="${y(v)}"/>
    <text class="tick" x="${VIEW.left - 6}" y="${y(v) + 4}" text-anchor="end">${esc(spec.y.format(v))}</text>`).join("");
  const xTicks = ticks(...xDomain, 5, spec.x.whole).filter((v) => v >= xDomain[0] && v <= xDomain[1]).map((v) =>
    `<text class="tick" x="${x(v)}" y="${VIEW.height - 8}" text-anchor="middle">${esc(spec.x.format(v))}</text>`).join("");
  const reference = spec.y.reference === undefined ? ""
    : `<line class="ref" x1="${VIEW.left}" x2="${VIEW.width - VIEW.right}" y1="${y(spec.y.reference)}" y2="${y(spec.y.reference)}"/>`;
  const marks = spec.series.map((s) => {
    const pts = [...s.points].sort((a, b) => a.x - b.x);
    const band = s.band && pts.length > 1 ? `<path class="band" d="${bandOf(pts, x, y)}" style="fill:${s.colour}"/>` : "";
    const line = s.line !== false && pts.length > 1 ? `<path class="line" d="${pathOf(pts, x, y)}" style="stroke:${s.colour}"/>` : "";
    // Dots on every point when asked, and always on a lone one or the last.
    const dotted = s.dot ? pts : pts.length ? [pts[pts.length - 1]] : [];
    const dots = dotted.map((p) =>
      `<circle class="dot${s.faint ? " faint" : ""}" cx="${x(p.x)}" cy="${y(p.y)}" r="${s.faint ? 3 : 4}" style="fill:${s.colour}"/>`).join("");
    return band + line + dots;
  }).join("");

  const label = `${spec.series.map((s) => s.name).join(", ")} by ${spec.x.label.toLowerCase()}`;
  return `<div class="chart" data-chart="${id}">
    ${legendHtml(spec.series)}
    <svg class="plot${spec.click ? " clickable" : ""}" viewBox="0 0 ${VIEW.width} ${VIEW.height}" role="img"
      aria-label="${esc(label)}" tabindex="0">
      ${grid}${reference}${xTicks}${marks}
      <line class="crosshair" x1="0" x2="0" y1="${VIEW.top}" y2="${VIEW.height - VIEW.bottom}" visibility="hidden"/>
      <rect class="hit" x="${VIEW.left}" y="0" width="${VIEW.width - VIEW.left - VIEW.right}" height="${VIEW.height}"/>
    </svg>
    ${tableHtml(spec, xs)}
  </div>`;
}

// The hover layer: a crosshair at the nearest x, and every series' value there.

function nearestX(chart, svg, clientX) {
  const box = svg.getBoundingClientRect();
  const at = ((clientX - box.left) / box.width) * chart.view.width;
  let best = chart.xs[0];
  for (const v of chart.xs) if (Math.abs(chart.x(v) - at) < Math.abs(chart.x(best) - at)) best = v;
  return best;
}

function showReadout(chart, svg, value, clientX, clientY) {
  const { spec } = chart;
  const cross = svg.querySelector(".crosshair");
  cross.setAttribute("x1", chart.x(value));
  cross.setAttribute("x2", chart.x(value));
  cross.setAttribute("visibility", "visible");
  const tip = $("#tip");
  tip.replaceChildren();
  const title = document.createElement("span");
  title.textContent = `${spec.x.label} ${spec.x.format(value)}`;
  tip.append(title);
  for (const s of spec.series) {
    const p = s.points.find((point) => point.x === value);
    if (!p) continue;
    const row = document.createElement("div");
    row.className = "tip-row";
    const key = document.createElement("i");
    key.style.setProperty("--c", s.colour);
    const strong = document.createElement("strong");
    strong.textContent = spec.y.format(p.y);
    const name = document.createElement("span");
    name.textContent = p.low === undefined ? s.name : `${s.name} (${spec.y.format(p.low)} to ${spec.y.format(p.high)})`;
    row.append(key, strong, name);
    tip.append(row);
  }
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(clientX + 14, window.innerWidth - box.width - 8))}px`;
  tip.style.top = `${Math.max(8, clientY + 16 + box.height > window.innerHeight ? clientY - box.height - 12 : clientY + 16)}px`;
}

function hideReadout(svg) {
  svg.querySelector(".crosshair")?.setAttribute("visibility", "hidden");
  $("#tip").hidden = true;
}

// The `at` of the point nearest to x, in the first series that has one there.
function atOf(chart, value) {
  for (const s of chart.spec.series) {
    const p = s.points.find((point) => point.x === value && point.at !== undefined);
    if (p) return p.at;
  }
  return undefined;
}

function setupCharts(root) {
  const find = (event) => {
    const svg = event.target.closest("svg.plot");
    const chart = svg && CHARTS.get(svg.closest("[data-chart]").dataset.chart);
    return chart ? [svg, chart] : [];
  };
  root.addEventListener("pointermove", (event) => {
    const [svg, chart] = find(event);
    if (!svg) return;
    showReadout(chart, svg, nearestX(chart, svg, event.clientX), event.clientX, event.clientY);
  });
  root.addEventListener("pointerout", (event) => {
    const [svg] = find(event);
    if (svg && !svg.contains(event.relatedTarget)) hideReadout(svg);
  });
  root.addEventListener("click", (event) => {
    const [svg, chart] = find(event);
    if (!svg || !chart.spec.click) return;
    const at = atOf(chart, nearestX(chart, svg, event.clientX));
    if (at !== undefined) chart.spec.click(at);
  });
  // With the keyboard, the arrows move the crosshair from point to point.
  root.addEventListener("keydown", (event) => {
    const [svg, chart] = find(event);
    if (!svg || !["ArrowLeft", "ArrowRight", "Enter"].includes(event.key)) return;
    event.preventDefault();
    let i = Number(svg.dataset.at ?? chart.xs.length - 1);
    if (event.key === "Enter") {
      const at = atOf(chart, chart.xs[i]);
      if (chart.spec.click && at !== undefined) chart.spec.click(at);
      return;
    }
    i = Math.max(0, Math.min(chart.xs.length - 1, i + (event.key === "ArrowLeft" ? -1 : 1)));
    svg.dataset.at = i;
    const box = svg.getBoundingClientRect();
    const px = box.left + (chart.x(chart.xs[i]) / chart.view.width) * box.width;
    showReadout(chart, svg, chart.xs[i], px, box.top + box.height / 2);
  });
  root.addEventListener("focusout", (event) => {
    const [svg] = find(event);
    if (svg) hideReadout(svg);
  });
}
