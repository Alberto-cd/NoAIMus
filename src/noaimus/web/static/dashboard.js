"use strict";

// The dashboard: run logs and saved tournaments. The server computes every
// number (see dashboard.py); this file only draws them. It shares $, esc, api
// and guarded with app.js.

const dash = {
  files: [],
  root: null,
  file: null, // the name of the file shown, or null for one opened from disk
  run: null, // the run shown, if the file is a run log
  checkpoint: null, // the checkpoint whose evaluation is shown
  tournament: null, // the tournament shown: a saved one, or an evaluation
  axis: "step", // what the training charts are drawn against: "step" or "seconds"
};

const LANCE_NAMES = { grande: "Grande", chica: "Chica", pares: "Pares", juego: "Juego", punto: "Punto" };
const STATUS = {
  finished: ["good", "Finished"],
  stopped: ["warning", "Stopped"],
  failed: ["critical", "Failed"],
};

// Numbers

function pct(value, digits = 1) {
  return value === null || value === undefined ? "–" : `${(100 * value).toFixed(digits)}%`;
}

function signed(value, digits = 2) {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return value > 0 ? `+${text}` : `−${text}`;
}

function duration(seconds) {
  if (seconds === null || seconds === undefined) return "–";
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `${minutes} min ${Math.round(seconds % 60)} s`;
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

function when(iso) {
  return new Date(iso).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function rules(config) {
  return `${config.kings} to ${config.target}`;
}

// Colours. The diverging scale runs from the negative pole through a grey
// midpoint to the positive one, read from the style sheet so it follows the
// light or dark theme.

function token(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function mix(from, to, t) {
  const a = rgb(from), b = rgb(to);
  return a.map((v, i) => Math.round(v + (b[i] - v) * t));
}

// The colour for t from -1 (all negative) to 1 (all positive).
function diverging(t) {
  const clamped = Math.max(-1, Math.min(1, t));
  const pole = clamped < 0 ? token("--viz-neg") : token("--viz-pos");
  return mix(token("--viz-mid"), pole, Math.abs(clamped));
}

// Dark or light ink, whichever reads on the fill.
function inkOn([r, g, b]) {
  const lin = (v) => {
    const c = v / 255;
    return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  };
  const luminance = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
  return luminance > 0.36 ? "#0b0b0b" : "#ffffff";
}

function css([r, g, b]) {
  return `rgb(${r} ${g} ${b})`;
}

// Tooltips: the value first, then what it is. Every value in a tooltip is also
// in a table, so nothing is reachable by hovering alone.

function tipAttrs(value, label) {
  return `tabindex="0" data-tip-value="${esc(value)}" data-tip-label="${esc(label)}"`;
}

function showTip(target, x, y) {
  const tip = $("#tip");
  tip.replaceChildren();
  const strong = document.createElement("strong");
  strong.textContent = target.dataset.tipValue;
  const label = document.createElement("span");
  label.textContent = target.dataset.tipLabel;
  tip.append(strong, label);
  tip.hidden = false;
  const box = tip.getBoundingClientRect();
  const left = Math.min(x + 14, window.innerWidth - box.width - 8);
  const top = y + 16 + box.height > window.innerHeight ? y - box.height - 12 : y + 16;
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${Math.max(8, top)}px`;
}

function hideTip() {
  $("#tip").hidden = true;
}

// Scales and axes

function scale(domain, range) {
  const [d0, d1] = domain, [r0, r1] = range;
  return (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
}

// Round tick values that cover the domain.
function ticks(low, high, count = 4) {
  const span = high - low || 1;
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= raw);
  const values = [];
  for (let v = Math.ceil(low / step) * step; v <= high + 1e-9; v += step) values.push(Number(v.toFixed(10)));
  return values;
}

// An interval chart for one row: a line from low to high and a dot at the value.
const STRIP = { width: 200, height: 26, pad: 8 };

function stripDomain(estimates, fixed) {
  if (fixed) return fixed;
  const low = Math.min(...estimates.map((e) => e.low));
  const high = Math.max(...estimates.map((e) => e.high));
  const t = ticks(low, high);
  return [Math.min(low, t[0]), Math.max(high, t[t.length - 1])];
}

function stripAxis(domain, format) {
  const x = scale(domain, [STRIP.pad, STRIP.width - STRIP.pad]);
  const marks = ticks(...domain).map((v) =>
    `<text x="${x(v)}" y="12" text-anchor="middle">${esc(format(v))}</text>`).join("");
  return `<svg class="strip axis" viewBox="0 0 ${STRIP.width} 16" aria-hidden="true">${marks}</svg>`;
}

function strip(estimate, domain, format, label, reference) {
  const x = scale(domain, [STRIP.pad, STRIP.width - STRIP.pad]);
  const mid = STRIP.height / 2;
  const grid = ticks(...domain).map((v) =>
    `<line class="grid" x1="${x(v)}" x2="${x(v)}" y1="0" y2="${STRIP.height}"/>`).join("");
  const ref = reference === undefined ? ""
    : `<line class="ref" x1="${x(reference)}" x2="${x(reference)}" y1="0" y2="${STRIP.height}"/>`;
  const value = `${format(estimate.value)} (${format(estimate.low)} to ${format(estimate.high)})`;
  return `<svg class="strip" viewBox="0 0 ${STRIP.width} ${STRIP.height}" role="img"
      aria-label="${esc(`${label}: ${value}`)}" ${tipAttrs(value, label)}>
    ${grid}${ref}
    <rect class="hit" x="0" y="0" width="${STRIP.width}" height="${STRIP.height}"/>
    <line class="interval" x1="${x(estimate.low)}" x2="${x(estimate.high)}" y1="${mid}" y2="${mid}"/>
    <circle class="point" cx="${x(estimate.value)}" cy="${mid}" r="5"/>
  </svg>`;
}

// A bar from zero, to the right for a positive value and to the left for a
// negative one, with its value beyond its end.
const BAR = { width: 64, height: 22, thick: 12 };

function divergingBar(value, extent, label) {
  const half = BAR.width / 2;
  const length = extent ? (Math.abs(value) / extent) * (half - 2) : 0;
  const y = (BAR.height - BAR.thick) / 2;
  const r = Math.min(4, length);
  const colour = value >= 0 ? "var(--viz-pos)" : "var(--viz-neg)";
  // Square at the baseline, rounded at the end.
  const path = value >= 0
    ? `M${half} ${y}h${length - r}a${r} ${r} 0 0 1 ${r} ${r}v${BAR.thick - 2 * r}a${r} ${r} 0 0 1 ${-r} ${r}h${r - length}Z`
    : `M${half} ${y}h${r - length}a${r} ${r} 0 0 0 ${-r} ${r}v${BAR.thick - 2 * r}a${r} ${r} 0 0 0 ${r} ${r}h${length - r}Z`;
  const text = signed(value);
  return `<span class="dbar" ${tipAttrs(`${text} stones/hand`, label)}>
    <svg viewBox="0 0 ${BAR.width} ${BAR.height}" aria-hidden="true">
      <line class="base" x1="${half}" x2="${half}" y1="0" y2="${BAR.height}"/>
      ${length > 0 ? `<path d="${path}" fill="${colour}"/>` : ""}
    </svg>
    <span class="num">${text}</span>
  </span>`;
}

// The views of a tournament

// A saved tournament. `title` names it.
function tournamentHtml(t, title) {
  const matches = 2 * t.deals;
  const played = t.best_of > 1 ? `matches, each the best of ${t.best_of} games` : "games";
  return `
    <section class="dcard run">
      <h2>${esc(title)}</h2>
      <p class="lede">${esc(rules(t.config))}, seed ${t.seed}. Every two teams play ${matches} ${played}: ${t.deals} deals, each played twice with the seats swapped.</p>
    </section>
    ${rankingHtml(t)}
    ${lancesHtml(t)}
    <div class="dash-grid">
      ${headToHeadHtml(t)}
      ${behaviourHtml(t)}
    </div>`;
}

function teamCell(name) {
  return `<th scope="row" class="team">${esc(name)}</th>`;
}

function rankingHtml(t) {
  const ratingDomain = stripDomain(t.teams.map((team) => team.rating));
  const rateDomain = [0, 1];
  const rating = (v) => v.toFixed(0);
  const rows = t.teams.map((team, i) => `<tr class="${team.all ? "total" : ""}">
      <td class="rank">${i + 1}</td>
      ${teamCell(team.name)}
      <td class="num">${rating(team.rating.value)}</td>
      <td class="chart">${strip(team.rating, ratingDomain, rating, `${team.name}, rating`)}</td>
      <td class="num">${pct(team.win_rate.value)}</td>
      <td class="chart">${strip(team.win_rate, rateDomain, (v) => pct(v, 0), `${team.name}, win rate`, 0.5)}</td>
      <td class="num">${signed(team.stones)}</td>
      <td class="num muted">${team.matches}</td>
    </tr>`).join("");
  return `<section class="dcard">
    <h2>Ranking</h2>
    <p class="note">Rating on the Elo scale, averaging 1500, and the share of matches won against all the others. The line is the 95% interval.</p>
    <div class="scroll"><table class="ranking">
      <thead><tr>
        <th></th><th class="team">Team</th>
        <th class="num">Rating</th><th class="chart">${stripAxis(ratingDomain, rating)}</th>
        <th class="num">Win rate</th><th class="chart">${stripAxis(rateDomain, (v) => pct(v, 0))}</th>
        <th class="num">Stones/hand</th><th class="num">Matches</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
  </section>`;
}

function headToHeadHtml(t) {
  const names = t.teams.map((team) => team.name);
  const rows = t.teams.map((team, i) => {
    const cells = t.head_to_head[i].map((cell, j) => {
      if (!cell) return `<td class="cell none">–</td>`;
      const rate = cell.win_rate.value;
      const fill = diverging((rate - 0.5) * 2);
      const label = `${team.name} against ${names[j]}, ${cell.matches} matches; 95% interval ${pct(cell.win_rate.low)} to ${pct(cell.win_rate.high)}`;
      return `<td class="cell" style="background:${css(fill)};color:${inkOn(fill)}"
        ${tipAttrs(`${pct(rate)} won`, label)}>${pct(rate, 0)}</td>`;
    }).join("");
    return `<tr>${teamCell(team.name)}${cells}</tr>`;
  }).join("");
  const header = names.map((name) => `<th scope="col" class="col"><span>${esc(name)}</span></th>`).join("");
  return `<section class="dcard">
    <h2>Head to head</h2>
    <p class="note">How often the team on the left beats the one above.</p>
    <div class="scroll"><table class="heatmap">
      <thead><tr><th></th>${header}</tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
    <div class="legend" aria-hidden="true">
      <span>0%</span><span class="ramp"></span><span>100%</span>
      <span class="muted">· grey is even</span>
    </div>
  </section>`;
}

function lancesHtml(t, note) {
  const values = t.teams.flatMap((team) => t.lances.map((lance) => team.lances[lance]));
  const extent = Math.max(...values.map(Math.abs), 1e-9);
  const header = t.lances.map((lance) => `<th scope="col" class="lance-name">${LANCE_NAMES[lance] || esc(lance)}</th>`).join("");
  const rows = t.teams.map((team) => `<tr class="${team.all ? "total" : ""}">
      ${teamCell(team.name)}
      ${t.lances.map((lance) => `<td>${divergingBar(team.lances[lance], extent, `${team.name} in ${LANCE_NAMES[lance] || lance}`)}</td>`).join("")}
    </tr>`).join("");
  return `<section class="dcard">
    <h2>Stones per hand in each lance</h2>
    <p class="note">${note || "Won minus lost. The lances add up to the stones per hand of the ranking."}</p>
    <div class="scroll"><table class="lance-table">
      <thead><tr><th></th>${header}</tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
  </section>`;
}

function behaviourHtml(t, note) {
  const rows = t.teams.map((team) => {
    const b = team.behaviour;
    return `<tr class="${team.all ? "total" : ""}">
      ${teamCell(team.name)}
      ${[b.mus, b.bets, b.ordagos, b.bluffs, b.accepts].map((v) => `<td class="num">${pct(v)}</td>`).join("")}
      <td class="num muted">${(1000 * b.seconds).toFixed(3)}</td>
    </tr>`;
  }).join("");
  return `<section class="dcard">
    <h2>${note ? "How it plays" : "How each team plays"}</h2>
    <p class="note">${note || "How often it says mus, bets when it may, bets with an órdago, bluffs when it bets, and accepts a bet; and how long it takes to choose."}</p>
    <div class="scroll"><table class="plain">
      <thead><tr><th></th>
        <th class="num">Mus</th><th class="num">Bets</th><th class="num">Órdagos</th>
        <th class="num">Bluffs</th><th class="num">Accepts</th><th class="num">ms/action</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
  </section>`;
}

// The evaluation of a checkpoint, seen from the checkpoint's side

function evaluationHtml(e) {
  const matches = 2 * e.deals;
  const played = e.best_of > 1 ? `matches, each the best of ${e.best_of} games` : "games";
  const rows = [{ name: "All opponents", all: true, ...e.overall }, ...e.opponents];
  const rate = (v) => pct(v, 0);
  const against = rows.map((row) => `<tr class="${row.all ? "total" : ""}">
      <th scope="row" class="team">${esc(row.name)}</th>
      <td class="num">${pct(row.win_rate.value)}</td>
      <td class="chart">${strip(row.win_rate, [0, 1], rate, `${e.checkpoint} against ${row.name}, win rate`, 0.5)}</td>
      <td class="num">${signed(row.stones)}</td>
      <td class="num muted">${row.matches}</td>
    </tr>`).join("");
  const opponents = { teams: rows, lances: e.lances };
  const who = esc(e.checkpoint);
  return `
    <p class="lede">${esc(rules(e.config))}, seed ${e.seed}. The checkpoint plays each opponent ${matches} ${played}: ${e.deals} deals, each played twice with the seats swapped.</p>
    <section class="dcard">
      <h2>Against each opponent</h2>
      <p class="note">The share of matches ${who} won, with its 95% interval, and the stones it won per hand.</p>
      <div class="scroll"><table class="ranking">
        <thead><tr>
          <th class="team">Opponent</th>
          <th class="num">Win rate</th><th class="chart">${stripAxis([0, 1], rate)}</th>
          <th class="num">Stones/hand</th><th class="num">Matches</th>
        </tr></thead>
        <tbody>${against}</tbody>
      </table></div>
    </section>
    ${lancesHtml(opponents, `What ${who} won minus what it lost, against each opponent.`)}
    ${behaviourHtml(opponents, `How ${who} plays against each opponent: how often it says mus, bets when it may, bets with an órdago, bluffs when it bets, and accepts a bet.`)}`;
}

// The view of a run

function statusHtml(status) {
  if (!status) return `<span class="run-status running">Running, or ended without saying</span>`;
  const [kind, label] = STATUS[status] || ["warning", status];
  return `<span class="run-status ${kind}">${esc(label)}</span>`;
}

function settingValue(value) {
  if (Array.isArray(value)) return value.join(", ");
  if (typeof value === "number" && !Number.isInteger(value)) return String(Number(value.toPrecision(4)));
  return String(value);
}

function runHtml(run) {
  const facts = [
    ["Method", run.method],
    ["Rules", rules(run.config)],
    ["Seed", run.seed],
    ["Steps", run.steps],
    ...(run.trials.length ? [["Trials", run.trials.length]] : []),
    ["Checkpoints", run.checkpoints.length],
    ["Training time", duration(run.seconds ?? run.checkpoints.at(-1)?.seconds)],
    ["Started", when(run.started)],
  ];
  const settings = Object.entries(run.settings).map(([key, value]) =>
    `<div><dt>${esc(key.replaceAll("_", " "))}</dt><dd>${esc(settingValue(value))}</dd></div>`).join("");
  const ev = run.evaluation;
  const options = run.evaluations.map((e) =>
    `<option value="${esc(e.checkpoint)}" ${e.checkpoint === dash.checkpoint ? "selected" : ""}>${esc(e.checkpoint)}</option>`).join("");
  const picker = run.evaluations.length
    ? `<label class="picker">Evaluation of <select id="dash-checkpoint">${options}</select></label>`
    : `<p class="note">No checkpoint has been evaluated yet.</p>`;
  return `<section class="dcard run">
    <div class="run-head">
      <h2>${esc(run.name)}</h2>
      ${statusHtml(run.status)}
    </div>
    <dl class="facts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>
    <details>
      <summary>Settings</summary>
      <dl class="facts small">${settings}</dl>
      <p class="note">Evaluated against ${esc(ev.opponents.join(", "))} on ${ev.deals} deals from seed ${ev.seed}${ev.best_of > 1 ? `, best of ${ev.best_of}` : ""}.</p>
    </details>
  </section>
  ${trainingHtml(run)}
  <div class="pickbar" id="dash-picker">${picker}</div>
  <div id="dash-evaluation"></div>`;
}

// The training charts of a run

const AXES = {
  step: { label: "Step", format: (v) => String(Math.round(v)) },
  seconds: { label: "Training time", format: shortDuration },
};

function shortDuration(seconds) {
  if (seconds < 60) return `${Number(seconds.toFixed(1))} s`;
  if (seconds < 3600) return `${Number((seconds / 60).toFixed(1))} min`;
  return `${Number((seconds / 3600).toFixed(1))} h`;
}

function xOf(record) {
  return record[dash.axis];
}

// Only an evaluated checkpoint can be opened from a chart.
function openable(id) {
  return dash.run.evaluations.some((e) => e.checkpoint === id) ? id : undefined;
}

function chartCard(title, note, chart, wide = false) {
  return `<section class="dcard${wide ? " wide" : ""}">
    <h2>${title}</h2>
    ${note ? `<p class="note">${note}</p>` : ""}
    ${chart}
  </section>`;
}

function trainingHtml(run) {
  const axis = Object.entries(AXES).map(([key, { label }]) =>
    `<button type="button" data-axis="${key}" aria-pressed="${dash.axis === key}">${label}</button>`).join("");
  const sections = [curvesHtml(run), tuningHtml(run), statsHtml(run), selfPlayHtml(run), playOverTrainingHtml(run)];
  return `<div class="filters"><span class="muted">Draw against</span><div class="toggle" role="group">${axis}</div></div>
    ${sections.join("")}`;
}

function curvesHtml(run) {
  if (!run.curves.length) {
    return chartCard("Against the reference opponents", "No checkpoint has been evaluated yet.", "");
  }
  const x = AXES[dash.axis];
  const opponents = run.evaluation.opponents;
  const click = (at) => guarded(() => selectCheckpoint(at));
  const series = (measure) => [
    {
      name: "All opponents",
      colour: "var(--text)",
      band: measure === "win_rate",
      dot: true,
      points: run.curves.map((c) => point(c, c.overall, measure)),
    },
    ...opponents.map((name, i) => ({
      name,
      colour: category(i),
      points: run.curves.filter((c) => c.opponents[name]).map((c) => point(c, c.opponents[name], measure)),
    })),
  ];
  const point = (curve, standing, measure) => measure === "win_rate"
    ? { x: xOf(curve), y: standing.win_rate.value, low: standing.win_rate.low, high: standing.win_rate.high, at: openable(curve.checkpoint) }
    : { x: xOf(curve), y: standing.stones, at: openable(curve.checkpoint) };
  const rate = lineChart({
    series: series("win_rate"),
    x, y: { format: (v) => pct(v, 0), domain: [0, 1], reference: 0.5 },
    click,
  });
  const stones = lineChart({
    series: series("stones"),
    x, y: { format: (v) => signed(v, 1), reference: 0 },
    click,
  });
  return `<div class="dash-grid">
    ${chartCard("Win rate", "The share of matches each checkpoint won in its evaluation, with the 95% interval against all the opponents together. Click a point to open that evaluation.", rate)}
    ${chartCard("Stones per hand", "Won minus lost, against all the opponents and against each.", stones)}
  </div>`;
}

function tuningHtml(run) {
  if (!run.trials.length) return "";
  const x = AXES[dash.axis];
  const fitness = lineChart({
    series: [
      { name: "Kept", colour: category(0), line: false, dot: true, points: run.trials.filter((t) => t.accepted).map((t) => ({ x: xOf(t), y: t.fitness })) },
      { name: "Not kept", colour: "var(--viz-axis)", line: false, dot: true, faint: true, points: run.trials.filter((t) => !t.accepted).map((t) => ({ x: xOf(t), y: t.fitness })) },
    ],
    x, y: { format: (v) => signed(v, 2), reference: 0 },
    size: "wide",
  });
  const names = Object.keys(run.best[0]?.params || run.trials[0].params);
  const params = names.map((name) => chartCard(
    esc(name.replace(/_$/, "").replaceAll("_", " ")),
    "",
    lineChart({
      series: [
        { name: "Tried", colour: "var(--viz-axis)", line: false, dot: true, faint: true, points: run.trials.map((t) => ({ x: xOf(t), y: t.params[name] })) },
        { name: "Best so far", colour: category(0), points: run.best.map((b) => ({ x: xOf(b), y: b.params[name] })) },
      ],
      x, y: { format: (v) => v.toFixed(2), domain: [0, 1] },
      size: "small",
    }),
  )).join("");
  return `${chartCard("Fitness of each trial", "The stones per hand each set of parameters won against the tuning opponents. A set is kept when it beats the best so far on the same deals; each trial is played on deals of its own.", fitness, true)}
    <h3 class="group">How each parameter moves</h3>
    <div class="dash-grid small">${params}</div>`;
}

function statsHtml(run) {
  // Statistics already drawn with the trials are not drawn again.
  const names = Object.keys(run.stats).filter((name) => !(run.trials.length && name === "best fitness"));
  if (!names.length) return "";
  const x = AXES[dash.axis];
  const charts = names.map((name) => chartCard(esc(name), "", lineChart({
    series: [{ name, colour: category(0), points: run.stats[name].map((p) => ({ x: xOf(p), y: p.value })) }],
    x, y: { format: (v) => Number(v.toPrecision(3)).toString() },
    size: "small",
  }))).join("");
  return `<h3 class="group">Training statistics</h3><div class="dash-grid small">${charts}</div>`;
}

function selfPlayHtml(run) {
  if (!run.ratings.length && !run.pools.length) return "";
  const x = AXES[dash.axis];
  const rating = run.ratings.length ? chartCard(
    "Rating of each checkpoint",
    "Fitted to every game the checkpoints played against each other, on the Elo scale averaging 1500, with the 95% interval.",
    lineChart({
      series: [{
        name: "Rating", colour: category(0), band: true, dot: true,
        points: run.ratings.map((r) => ({ x: xOf(r), y: r.rating.value, low: r.rating.low, high: r.rating.high, at: openable(r.checkpoint) })),
      }],
      x, y: { format: (v) => v.toFixed(0) },
      click: (at) => guarded(() => selectCheckpoint(at)),
    }),
  ) : "";
  const pool = run.pools.length ? chartCard("Opponent pool", "Which agents and checkpoints the run trained against, from each change of the pool on.", poolHtml(run)) : "";
  return `<div class="dash-grid">${rating}${pool}</div>`;
}

// The pool as a timeline: a row per member, a bar while it is in the pool.
function poolHtml(run) {
  const members = [...new Set(run.pools.flatMap((p) => p.members))];
  const end = Math.max(xOf({ step: run.steps, seconds: run.seconds ?? 0 }), ...run.pools.map(xOf));
  const start = Math.min(...run.pools.map(xOf));
  const width = 560, left = 120, right = 14, row = 22, top = 4;
  const height = top + members.length * row + 22;
  const x = scale([start, end === start ? start + 1 : end], [left, width - right]);
  const format = AXES[dash.axis].format;
  // Each member's unbroken stays in the pool, as [from, until].
  const stays = members.map((member) => {
    const spans = [];
    run.pools.forEach((pool, i) => {
      const until = i + 1 < run.pools.length ? xOf(run.pools[i + 1]) : end;
      if (!pool.members.includes(member)) return;
      const last = spans[spans.length - 1];
      if (last && last[1] === xOf(pool)) last[1] = until;
      else spans.push([xOf(pool), until]);
    });
    return spans;
  });
  // The row says who a bar is, so every bar takes the same colour.
  const bars = stays.flatMap((spans, j) => spans.map(([from, until]) =>
    `<rect class="span" x="${x(from)}" y="${top + j * row + 5}" width="${Math.max(4, x(until) - x(from))}" height="12" rx="3"
      ${tipAttrs(`${format(from)} to ${format(until)}`, members[j])}/>`)).join("");
  const labels = members.map((m, j) =>
    `<text class="tick" x="${left - 8}" y="${top + j * row + 15}" text-anchor="end">${esc(m)}</text>`).join("");
  const axis = ticks(start, end, 5).filter((v) => v >= start && v <= end).map((v) =>
    `<text class="tick" x="${x(v)}" y="${height - 6}" text-anchor="middle">${esc(format(v))}</text>`).join("");
  const table = `<details class="chart-table"><summary>Table</summary><div class="scroll"><table class="plain">
    <thead><tr><th class="num">${AXES[dash.axis].label}</th><th>Members</th></tr></thead>
    <tbody>${run.pools.map((p) => `<tr><td class="num">${esc(format(xOf(p)))}</td><td>${esc(p.members.join(", "))}</td></tr>`).join("")}</tbody>
  </table></div></details>`;
  return `<svg class="timeline" viewBox="0 0 ${width} ${height}" role="img" aria-label="Opponent pool over training">${labels}${bars}${axis}</svg>${table}`;
}

function playOverTrainingHtml(run) {
  if (!run.curves.length) return "";
  const x = AXES[dash.axis];
  const lances = Object.keys(run.curves[0].behaviour.lances);
  const at = (c) => openable(c.checkpoint);
  const click = (id) => guarded(() => selectCheckpoint(id));
  const overall = (key, name) => ({
    name, colour: "var(--text)", dot: true,
    points: run.curves.filter((c) => c.behaviour[key] !== null).map((c) => ({ x: xOf(c), y: c.behaviour[key], at: at(c) })),
  });
  const byLance = (key) => lances.map((lance, i) => ({
    name: LANCE_NAMES[lance] || lance,
    colour: category(i),
    points: run.curves.filter((c) => c.behaviour.lances[lance]?.[key] != null)
      .map((c) => ({ x: xOf(c), y: c.behaviour.lances[lance][key], at: at(c) })),
  }));
  const chart = (series) => lineChart({ series, x, y: { format: (v) => pct(v, 0), domain: [0, 1] }, click, size: "small" });
  const charts = [
    ["Cuts the mus", "Of the times it was asked for mus, how often it said no.", [overall("cuts", "Cuts the mus")]],
    ["Bets", "Of its turns to speak in each lance, how often it bet or raised.", [overall("bets", "All lances"), ...byLance("bets")]],
    ["Raises", "Of the bets it had to answer in each lance, how often it raised.", [overall("raises", "All lances"), ...byLance("raises")]],
    ["Órdagos", "Of its turns to speak in each lance, how often it went órdago.", [overall("ordagos", "All lances"), ...byLance("ordagos")]],
    ["Accepts", "Of the bets it had to answer, how often it accepted or raised.", [overall("accepts", "Accepts")]],
    ["Bluffs", "Of its bets, how many it made with a hand that would lose to most others.", [overall("bluffs", "Bluffs")]],
  ];
  return `<h3 class="group">How it plays over training</h3>
    <p class="note">From each evaluation, against all the reference opponents together, so changes in style show next to changes in strength.</p>
    <div class="dash-grid small">${charts.map(([title, note, series]) => chartCard(title, note, chart(series))).join("")}</div>`;
}

async function selectCheckpoint(checkpoint) {
  dash.checkpoint = checkpoint;
  dash.tournament = await evaluationOf(checkpoint);
  const select = $("#dash-checkpoint");
  if (select) select.value = checkpoint;
  $("#dash-evaluation").innerHTML = evaluationHtml(dash.tournament);
  $("#dash-picker").scrollIntoView({ behavior: "smooth", block: "start" });
}

// Drawing and loading

function renderDashboard() {
  hideTip();
  CHARTS.clear();
  const root = $("#dashboard");
  if (dash.run) {
    root.innerHTML = runHtml(dash.run);
    if (dash.tournament) $("#dash-evaluation").innerHTML = evaluationHtml(dash.tournament);
  } else if (dash.tournament) {
    root.innerHTML = tournamentHtml(dash.tournament, dash.file || "Tournament");
  } else {
    root.innerHTML = `<p class="welcome">${dash.files.length
      ? "Choose a run or a tournament."
      : "There are no run logs or saved tournaments yet. Log a run with <code>noaimus tune</code> or save one with <code>noaimus tournament --save</code>, in the runs directory, or open a tournament file above."}</p>`;
  }
}

function fillFiles() {
  const select = $("#dash-file");
  const group = (kind, label) => {
    const files = dash.files.filter((f) => f.kind === kind);
    if (!files.length) return "";
    return `<optgroup label="${label}">${files.map((f) =>
      `<option value="${esc(f.name)}" ${f.name === dash.file ? "selected" : ""}>${esc(f.name)}</option>`).join("")}</optgroup>`;
  };
  select.innerHTML = `<option value="">${dash.files.length ? "Choose…" : "Nothing found"}</option>`
    + group("run", "Runs") + group("tournament", "Tournaments");
  if (!dash.files.some((f) => f.name === dash.file)) select.value = "";
  $("#dash-hint").textContent = dash.root ? `From ${dash.root}` : "";
}

async function openDashboard() {
  const { root, files } = await api("/api/files");
  dash.root = root;
  dash.files = files;
  fillFiles();
  renderDashboard();
}

async function openFile(name) {
  const file = dash.files.find((f) => f.name === name);
  dash.file = name || null;
  // The address names the file shown, so the view can be bookmarked.
  history.replaceState(null, "", file ? `#dashboard/${encodeURIComponent(name)}` : "#dashboard");
  dash.run = null;
  dash.tournament = null;
  if (!file) {
    renderDashboard();
    return;
  }
  const query = `file=${encodeURIComponent(name)}`;
  if (file.kind === "tournament") {
    dash.tournament = await api(`/api/tournament?${query}`);
  } else {
    dash.run = await api(`/api/run?${query}`);
    const last = dash.run.evaluations.at(-1);
    dash.checkpoint = last ? last.checkpoint : null;
    if (last) dash.tournament = await evaluationOf(dash.checkpoint);
  }
  renderDashboard();
}

function evaluationOf(checkpoint) {
  const query = `file=${encodeURIComponent(dash.file)}&checkpoint=${encodeURIComponent(checkpoint)}`;
  return api(`/api/run/evaluation?${query}`);
}

function setupDashboard() {
  $("#dash-file").addEventListener("change", (event) => guarded(() => openFile(event.target.value)));
  $("#dash-refresh").addEventListener("click", () => guarded(async () => {
    await openDashboard();
    if (dash.file) await openFile(dash.file);
  }));
  $("input[name=tournament]").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (!file) return;
    guarded(async () => {
      let data;
      try {
        data = JSON.parse(await file.text());
      } catch {
        throw new Error("that file is not JSON");
      }
      dash.tournament = await api("/api/tournament", data);
      dash.run = null;
      dash.file = file.name;
      $("#dash-file").value = "";
      renderDashboard();
    });
    event.target.value = "";
  });
  $("#dashboard").addEventListener("change", (event) => {
    if (event.target.id !== "dash-checkpoint") return;
    guarded(async () => {
      dash.checkpoint = event.target.value;
      dash.tournament = await evaluationOf(dash.checkpoint);
      renderDashboard();
    });
  });

  const root = $("#dashboard");
  setupCharts(root);
  root.addEventListener("click", (event) => {
    const button = event.target.closest("[data-axis]");
    if (!button) return;
    dash.axis = button.dataset.axis;
    renderDashboard();
  });
  root.addEventListener("pointermove", (event) => {
    // A chart's readout is the chart layer's.
    if (event.target.closest("svg.plot")) return;
    const target = event.target.closest("[data-tip-value]");
    if (target) showTip(target, event.clientX, event.clientY);
    else hideTip();
  });
  root.addEventListener("pointerleave", hideTip);
  root.addEventListener("focusin", (event) => {
    const target = event.target.closest("[data-tip-value]");
    if (!target) return;
    const box = target.getBoundingClientRect();
    showTip(target, box.left + box.width / 2, box.bottom);
  });
  root.addEventListener("focusout", (event) => {
    if (!event.target.closest("svg.plot")) hideTip();
  });
  // The heatmap's colours are read from the theme, so a change of theme redraws it.
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (document.body.dataset.mode === "dashboard") renderDashboard();
  });
}

// An address of the form #dashboard/<file> opens the dashboard on that file.
async function openFromAddress() {
  const match = location.hash.match(/^#dashboard(?:\/(.*))?$/);
  if (!match) return;
  $('.tabs button[data-mode="dashboard"]').click();
  if (match[1]) {
    await openDashboard();
    await openFile(decodeURIComponent(match[1]));
    fillFiles();
  }
}

setupDashboard();
