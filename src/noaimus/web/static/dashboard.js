"use strict";

// The dashboard: run logs, saved tournaments and the checks of the
// explanations. The server computes every
// number (see dashboard.py); this file only draws them. It shares $, esc, api
// and guarded with app.js.

const dash = {
  section: "overview", // the section shown: see SECTIONS
  overview: null, // every agent ranked together, once loaded
  explanations: null, // every check of the explanations, once loaded
  family: "all", // the kind of agent the overview shows, or "all"
  agent: null, // the agent whose page the overview shows, if any
  eachOpponent: false, // whether a run's curves show each opponent, or all together
  opened: new Set(), // the checks whose numbers are shown
  files: [],
  root: null,
  file: null, // the name of the file shown, or null for one opened from disk
  run: null, // the run shown, if the file is a run log
  checkpoint: null, // the checkpoint whose evaluation is shown
  tournament: null, // the tournament shown: a saved one, or an evaluation
  axis: "step", // what the training charts are drawn against: "step" or "seconds"
  pinned: false, // whether the person chose the checkpoint, or it follows the latest
  compared: new Map(), // the other runs drawn with this one: name -> {run, slot}
  measure: "all", // what the comparison draws: "all" opponents, or one by name
  columns: "all", // the head-to-head's columns: "all" teams, or the "top" few
  top: 5, // how many of the best teams the head-to-head shows when cut down
  changedAt: null, // when the run being followed last changed
};
// How often a run still going is checked for new records, in milliseconds.
const LIVE_MS = 3000;
let liveTimer = null;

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

// Round tick values that cover the domain; whole numbers only, if asked.
function ticks(low, high, count = 4, whole = false) {
  const span = high - low || 1;
  const raw = span / count;
  const power = 10 ** Math.floor(Math.log10(raw));
  const steps = [1, 2, 2.5, 5, 10].map((m) => m * power);
  const step = steps.find((s) => s >= raw && (!whole || Number.isInteger(s)) && (!whole || s >= 1));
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
    ${t.teams.length > 8 ? `${headToHeadHtml(t)}${lancesHtml(t)}${behaviourHtml(t)}` : `
    ${lancesHtml(t)}
    <div class="dash-grid">
      ${headToHeadHtml(t)}
      ${behaviourHtml(t)}
    </div>`}`;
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

// The head-to-head: how each team (a row) did against each (a column), with
// the columns every team or the `dash.top` best by rating. Each row ends with
// its mean against the columns, itself left out, and the rows are sorted by
// it. Every two teams play as many matches, so the mean is the share of those
// matches the team won.
function headToHeadTable(t) {
  const n = dash.columns === "top" ? Math.min(dash.top, t.teams.length) : t.teams.length;
  const columns = t.teams.slice(0, n).map((team, j) => ({ name: team.name, j }));
  const cell = (found, label, mean) => {
    if (found === null) return `<td class="cell none">–</td>`;
    const rate = found.value;
    const fill = diverging((rate - 0.5) * 2);
    return `<td class="cell${mean ? " mean" : ""}" style="background:${css(fill)};color:${inkOn(fill)}"
      ${tipAttrs(`${pct(rate)} won`, label)}>${pct(rate, 0)}</td>`;
  };
  const rows = t.teams.map((team, i) => {
    const cells = columns.map(({ j }) => (j === i ? null : t.head_to_head[i][j]));
    const rates = cells.filter(Boolean).map((c) => c.win_rate.value);
    const mean = rates.length ? rates.reduce((a, b) => a + b, 0) / rates.length : null;
    return { team, cells, mean };
  }).sort((a, b) => (b.mean ?? -1) - (a.mean ?? -1));
  const against = n === t.teams.length ? "all the others" : `the top ${n}`;
  const body = rows.map(({ team, cells, mean }) => `<tr>
      ${teamCell(team.name)}
      ${cell(mean === null ? null : { value: mean }, `${team.name} against ${against}, on average`, true)}
      ${cells.map((c, k) => cell(c ? c.win_rate : null,
        c && `${team.name} against ${columns[k].name}, ${c.matches} matches; 95% interval ${pct(c.win_rate.low)} to ${pct(c.win_rate.high)}`)).join("")}
    </tr>`).join("");
  const header = columns.map(({ name }) => `<th scope="col" class="col"><span>${esc(name)}</span></th>`).join("");
  return `<thead><tr><th></th><th scope="col" class="col mean"><span>Average</span></th>${header}</tr></thead>
    <tbody>${body}</tbody>`;
}

function headToHeadHtml(t) {
  const most = t.teams.length;
  const pressed = (mode) => `aria-pressed="${dash.columns === mode}"`;
  return `<section class="dcard">
    <h2>Head to head</h2>
    <p class="note">How often the team on the left beats the one above, and its average against those shown. The rows are sorted by that average; the columns are in the order of the ranking.</p>
    <div class="filters"><span class="muted">Columns</span><div class="toggle" role="group">
      <button type="button" data-columns="all" ${pressed("all")}>All</button>
      <button type="button" data-columns="top" ${pressed("top")}>Top <input id="dash-top" type="number" min="1" max="${most}" value="${Math.min(dash.top, most)}" aria-label="How many of the best teams" class="top-n"></button>
    </div></div>
    <div class="scroll"><table class="heatmap" id="dash-h2h">${headToHeadTable(t)}</table></div>
    <div class="legend" aria-hidden="true">
      <span>0%</span><span class="ramp"></span><span>100%</span>
      <span class="muted">· grey is even</span>
    </div>
  </section>`;
}

function redrawHeadToHead() {
  $("#dash-h2h").innerHTML = headToHeadTable(dash.tournament);
  for (const button of $$("[data-columns]")) {
    button.setAttribute("aria-pressed", String(button.dataset.columns === dash.columns));
  }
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
    ${behaviourHtml(opponents, `How ${who} plays against each opponent: how often it says mus, bets when it may, bets with an órdago, bluffs when it bets, and accepts a bet.`)}
    ${gamesHtml(e)}`;
}

function gamesHtml(e) {
  if (!e.games || !e.games.length) return "";
  const rows = e.games.map((g) => `<tr>
      <th scope="row" class="team">${esc(g.opponent)}</th>
      <td class="num">${g.deal}</td>
      <td>${g.swapped ? "1 and 3" : "0 and 2"}</td>
      <td class="${g.won ? "won" : "lost"}">${g.won ? "Won" : "Lost"} ${g.scores[0]}–${g.scores[1]}</td>
      <td class="num muted">${g.hands}</td>
      <td><button type="button" class="replay" data-opponent="${esc(g.opponent)}" data-seed="${g.seed}"
        data-swapped="${g.swapped ? 1 : 0}">Replay</button></td>
    </tr>`).join("");
  return `<section class="dcard">
    <h2>Games</h2>
    <p class="note">The games of the first deals against each opponent, each deal played twice with the seats swapped. A game is played again from its seed and opens in Replay, with every hand face up.</p>
    <div class="scroll"><table class="plain games">
      <thead><tr><th class="team">Opponent</th><th class="num">Deal</th><th>${esc(e.checkpoint)} at seats</th>
        <th>Result</th><th class="num">Hands</th><th></th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
  </section>`;
}

async function replayGame(button) {
  const query = new URLSearchParams({
    file: dash.file,
    checkpoint: dash.checkpoint,
    opponent: button.dataset.opponent,
    seed: button.dataset.seed,
    swapped: button.dataset.swapped,
  });
  const game = await api(`/api/run/game?${query}`);
  stopFollowing();
  // Shown by the Replay tab of app.js.
  load(game, "replay");
}

// The view of a run

function statusHtml(status) {
  if (!status) {
    const changed = dash.changedAt ? ` · last change at ${dash.changedAt.toLocaleTimeString()}` : "";
    return `<span class="run-status running">Following live${changed}</span>
      <span class="muted small">A run that died without saying stays like this.</span>`;
  }
  const [kind, label] = STATUS[status] || ["warning", status];
  return `<span class="run-status ${kind}">${esc(label)}</span>`;
}

function settingValue(value) {
  if (Array.isArray(value)) return value.join(", ");
  if (typeof value === "number" && !Number.isInteger(value)) return String(Number(value.toPrecision(4)));
  return String(value);
}

// The run's summary: what it is, how it ended, and how strong it got.
function runSummaryHtml(run) {
  const curves = run.curves;
  const last = curves.at(-1);
  const best = curves.reduce((a, c) => (!a || c.overall.win_rate.value > a.overall.win_rate.value ? c : a), null);
  const method = METHODS_OF_RUNS[run.method] || run.method;
  const opponents = run.evaluation.opponents;
  const time = duration(run.seconds ?? run.checkpoints.at(-1)?.seconds);
  let lede = `${esc(method)} run of ${run.steps.toLocaleString()} steps, ${esc(time)} of training.`;
  let tiles = "";
  if (last) {
    const rate = last.overall.win_rate;
    const against = Object.entries(last.opponents).sort((a, b) => a[1].win_rate.value - b[1].win_rate.value);
    const [hardest, easiest] = [against[0], against.at(-1)];
    lede += ` Its last checkpoint wins ${pct(rate.value, 0)} of its matches against the ${opponents.length} reference opponents together${rate.value > 0.5 ? ", more than it loses" : rate.value < 0.5 ? ", fewer than it loses" : ""}.`;
    tiles = `<div class="tiles">
      ${tile("Last checkpoint wins", pct(rate.value, 0), `${pct(rate.low, 0)} to ${pct(rate.high, 0)}, against all of them`)}
      ${tile("Best checkpoint", pct(best.overall.win_rate.value, 0), `at ${esc(best.checkpoint)}`)}
      ${tile("Hardest opponent", esc(hardest[0]), `wins ${pct(hardest[1].win_rate.value, 0)} against it`)}
      ${tile("Easiest opponent", esc(easiest[0]), `wins ${pct(easiest[1].win_rate.value, 0)} against it`)}
    </div>`;
  } else {
    lede += " No checkpoint has been evaluated yet.";
  }
  return `<section class="dcard run">
      <div class="run-head">
        <h2>${esc(run.name)}</h2>
        ${statusHtml(run.status)}
      </div>
      <p class="lede">${lede}</p>
    </section>
    ${tiles}`;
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
    ...(run.code ? [["Code", `${run.code.version ?? "?"} at ${(run.code.commit || "an unknown commit").slice(0, 10)}${run.code["uncommitted changes"] ? ", with changes not committed" : ""}`]] : []),
  ];
  const settings = Object.entries(run.settings).map(([key, value]) =>
    `<div><dt>${esc(key.replaceAll("_", " "))}</dt><dd>${esc(settingValue(value))}</dd></div>`).join("");
  const ev = run.evaluation;
  const options = run.evaluations.map((e) =>
    `<option value="${esc(e.checkpoint)}" ${e.checkpoint === dash.checkpoint ? "selected" : ""}>${esc(e.checkpoint)}</option>`).join("");
  const picker = run.evaluations.length
    ? `<label class="picker">Evaluation of <select id="dash-checkpoint">${options}</select></label>`
    : `<p class="note">No checkpoint has been evaluated yet.</p>`;
  return `${runSummaryHtml(run)}
  ${trainingHtml(run)}
  <details class="check">
    <summary><h2>How the run was set up</h2><span class="muted">method, seed, settings and evaluation</span></summary>
    <dl class="facts">${facts.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>
    <dl class="facts small">${settings}</dl>
    <p class="note">Evaluated against ${esc(ev.opponents.join(", "))} on ${ev.deals} deals from seed ${ev.seed}${ev.best_of > 1 ? `, best of ${ev.best_of}` : ""}.</p>
  </details>
  <h3 class="group">One checkpoint in detail</h3>
  <div class="pickbar" id="dash-picker">${picker}</div>
  <div id="dash-evaluation"></div>`;
}

// The training charts of a run

const AXES = {
  step: { label: "Step", format: (v) => String(Math.round(v)), whole: true },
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
  const sections = [compareHtml(run), curvesHtml(run), tuningHtml(run), selfPlayHtml(run), playOverTrainingHtml(run), statsHtml(run), poolSectionHtml(run)];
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
    // Each opponent keeps its colour whether or not the others are shown.
    ...opponents.map((name, i) => ({
      name,
      colour: category(i),
      points: run.curves.filter((c) => c.opponents[name]).map((c) => point(c, c.opponents[name], measure)),
    })).filter(() => dash.eachOpponent),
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
  const toggle = `<div class="filters"><span class="muted">Show</span><div class="toggle" role="group">
      <button type="button" data-opponents="all" aria-pressed="${!dash.eachOpponent}">All opponents together</button>
      <button type="button" data-opponents="each" aria-pressed="${dash.eachOpponent}">Each opponent too</button>
    </div></div>`;
  return `<h3 class="group">How strong it got</h3>
    <p class="note">Each evaluated checkpoint against the reference opponents (${esc(opponents.join(", "))}). Above 50%, it wins more matches than it loses. Click a point to open that checkpoint below.</p>
    ${toggle}
    <div class="dash-grid">
    ${chartCard("Win rate", "The share of matches won, with the 95% interval against all the opponents together.", rate)}
    ${chartCard("Stones per hand", "Stones won minus stones lost, per hand.", stones)}
  </div>`;
}

function tuningHtml(run) {
  if (!run.trials.length) return "";
  const wins = run.settings.fitness === "wins";
  const measure = wins ? "The share of matches" : "The stones per hand";
  const x = AXES[dash.axis];
  const fitness = lineChart({
    series: [
      { name: "Kept", colour: category(0), line: false, dot: true, points: run.trials.filter((t) => t.accepted).map((t) => ({ x: xOf(t), y: t.fitness })) },
      { name: "Not kept", colour: "var(--viz-axis)", line: false, dot: true, faint: true, points: run.trials.filter((t) => !t.accepted).map((t) => ({ x: xOf(t), y: t.fitness })) },
    ],
    x, y: wins ? { format: (v) => pct(v, 0), reference: 0.5 } : { format: (v) => signed(v, 2), reference: 0 },
    size: "wide",
  });
  const names = Object.keys(run.best[0]?.params || run.trials[0].params);
  const params = names.map((name) => chartCard(
    esc(name.replace(/_$/, "").replaceAll("_", " ")),
    "",
    lineChart({
      series: [
        { name: "Tried", colour: "var(--viz-axis)", line: false, dot: true, faint: true, points: run.trials.map((t) => ({ x: xOf(t), y: t.params[name] })) },
        { name: run.settings.optimiser === "cma-es" ? "Mean" : "Best so far", colour: category(0), points: run.best.map((b) => ({ x: xOf(b), y: b.params[name] })) },
      ],
      x, y: { format: (v) => Number(v.toPrecision(3)).toString(), domain: run.settings.ranges?.[name] || [0, 1] },
      size: "small",
    }),
  )).join("");
  const about = run.settings.optimiser === "cma-es"
    ? `${measure} each set of parameters won against the tuning opponents. Every set of a generation is played on the same deals, with the mean they were drawn around; the mean is kept, and moved towards the sets that did best.`
    : `${measure} each set of parameters won against the tuning opponents. A set is kept when it beats the best so far on the same deals; each trial is played on deals of its own.`;
  return `${chartCard("Fitness of each trial", about, fitness, true)}
    <h3 class="group">How each parameter moves</h3>
    <div class="dash-grid small">${params}</div>`;
}

// The statistics that tell most of how training went, by method, with what
// each says.
const KEY_STATS = {
  "self-play": {
    entropy: "How spread its choices are. It falls as the policy settles on its moves; a fall to near 0 early would mean it stopped exploring.",
    "value loss": "How far its guesses of its chance of winning are from what happened. It should fall and level off.",
    "explained variance": "How much of what happened its value guesses foresaw: 0 none of it, 1 all.",
    "approximate kl": "How far each update moves the policy. Small and steady is healthy; spikes are unstable updates.",
  },
  cfr: {
    exploitability: "How much a best response could win against the policy, in chance of winning. It falls towards 0 as the policy nears an equilibrium.",
    "information sets": "How many situations the policy has a strategy for.",
  },
};

// A moving average over about a fiftieth of the points, to show the trend of
// a noisy statistic.
function smoothed(points) {
  const window = Math.max(1, Math.round(points.length / 50));
  if (window === 1) return points;
  let sum = 0;
  return points.map((p, i) => {
    sum += p.value;
    if (i >= window) sum -= points[i - window].value;
    return { ...p, value: sum / Math.min(i + 1, window) };
  });
}

function statsHtml(run) {
  // Statistics already drawn with the trials are not drawn again.
  const names = Object.keys(run.stats).filter((name) => !(run.trials.length && ["best fitness", "mean fitness"].includes(name)));
  if (!names.length) return "";
  const x = AXES[dash.axis];
  const about = KEY_STATS[run.method] || {};
  const key = names.filter((name) => about[name]);
  const rest = names.filter((name) => !about[name]);
  const chart = (name, note) => chartCard(esc(name), note, lineChart({
    series: [{ name, colour: category(0), points: smoothed(run.stats[name]).map((p) => ({ x: xOf(p), y: p.value })) }],
    x, y: { format: (v) => Number(v.toPrecision(3)).toString() },
    size: "small",
  }));
  const shown = key.length ? key : rest;
  const hidden = key.length ? rest : [];
  const keyHtml = `<h3 class="group">${key.length ? "Was training healthy?" : "Training statistics"}</h3>
    <p class="note">${key.length ? "The statistics that tell most of how training went. " : ""}Noisy ones are drawn as a moving average, to show the trend.</p>
    <div class="dash-grid small">${shown.map((name) => chart(name, about[name] || "")).join("")}</div>`;
  const restHtml = hidden.length ? `<details class="check">
      <summary><h2>Every other statistic</h2><span class="muted">${hidden.length} more, for looking into a problem</span></summary>
      <div class="dash-grid small">${hidden.map((name) => chart(name, "")).join("")}</div>
    </details>` : "";
  return keyHtml + restHtml;
}

function selfPlayHtml(run) {
  if (!run.ratings.length) return "";
  const x = AXES[dash.axis];
  return `<div class="dash-grid">${chartCard(
    "Did each checkpoint beat the ones before it?",
    "Ratings fitted to the games the checkpoints played against each other, on the Elo scale averaging 1500, with the 95% interval. A line still rising means it was still improving on itself.",
    lineChart({
      series: [{
        name: "Rating", colour: category(0), band: true, dot: true,
        points: run.ratings.map((r) => ({ x: xOf(r), y: r.rating.value, low: r.rating.low, high: r.rating.high, at: openable(r.checkpoint) })),
      }],
      x, y: { format: (v) => v.toFixed(0) },
      click: (at) => guarded(() => selectCheckpoint(at)),
    }),
  )}</div>`;
}

// The opponents it trained against, folded away: it is long and says little at
// a glance.
function poolSectionHtml(run) {
  if (!run.pools.length) return "";
  const members = new Set(run.pools.flatMap((p) => p.members));
  return `<details class="check">
    <summary><h2>Who it trained against</h2><span class="muted">${members.size} agents and checkpoints over ${run.pools.length} changes of the pool</span></summary>
    <p class="note">Which agents and checkpoints were in the pool, and when.</p>
    ${poolHtml(run)}
  </details>`;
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
  const axis = ticks(start, end, 5, AXES[dash.axis].whole).filter((v) => v >= start && v <= end).map((v) =>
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

// Comparing runs

function compareHtml(run) {
  const others = dash.files.filter((f) => f.kind === "run" && f.name !== dash.file);
  if (!others.length) return "";
  const boxes = others.map((f) => {
    const slot = dash.compared.get(f.name)?.slot;
    const key = slot === undefined ? "" : `<i class="key" style="--c:${category(slot)}"></i>`;
    return `<label class="check"><input type="checkbox" data-compare="${esc(f.name)}" ${slot === undefined ? "" : "checked"}>${key}${esc(f.name)}</label>`;
  }).join("");
  const charts = dash.compared.size ? comparisonHtml(run) : "";
  return `<details class="dcard compare" ${dash.compared.size ? "open" : ""}>
    <summary><h2>Compare with other runs</h2></summary>
    <p class="note">Draw this run's curves with those of other runs or seeds, on the same charts.</p>
    <div class="checks">${boxes}</div>
    ${charts}
  </details>`;
}

// What would make two runs' curves not comparable.
function evaluatedAs(run) {
  return JSON.stringify([run.config, run.evaluation]);
}

function comparisonHtml(run) {
  const runs = [{ name: dash.file, run, slot: 0 }, ...[...dash.compared].map(([name, c]) => ({ name, ...c }))];
  const x = AXES[dash.axis];
  const differ = runs.filter((r) => evaluatedAs(r.run) !== evaluatedAs(run)).map((r) => r.name);
  const warning = differ.length
    ? `<p class="warn">Evaluated differently from ${esc(dash.file)}, so their curves are not comparable: ${esc(differ.join(", "))}.</p>`
    : "";
  const opponents = run.evaluation.opponents.filter((name) => runs.every((r) => r.run.evaluation.opponents.includes(name)));
  if (dash.measure !== "all" && !opponents.includes(dash.measure)) dash.measure = "all";
  const options = [["all", "All the reference opponents"], ...opponents.map((n) => [n, n])].map(([value, label]) =>
    `<option value="${esc(value)}" ${dash.measure === value ? "selected" : ""}>${esc(label)}</option>`).join("");
  const standing = (curve) => (dash.measure === "all" ? curve.overall : curve.opponents[dash.measure]);
  const series = (measure) => runs.map((r) => ({
    name: r.name,
    colour: category(r.slot),
    dot: true,
    points: r.run.curves.filter(standing).map((c) => ({
      x: xOf(c),
      y: measure === "win_rate" ? standing(c).win_rate.value : standing(c).stones,
    })),
  }));
  const rate = lineChart({ series: series("win_rate"), x, y: { format: (v) => pct(v, 0), domain: [0, 1], reference: 0.5 } });
  const stones = lineChart({ series: series("stones"), x, y: { format: (v) => signed(v, 1), reference: 0 } });
  // The statistics every run logs.
  const shared = Object.keys(run.stats).filter((name) => runs.every((r) => r.run.stats[name])
    && !(name === "best fitness" && run.trials.length));
  const stats = shared.map((name) => chartCard(esc(name), "", lineChart({
    series: runs.map((r) => ({
      name: r.name, colour: category(r.slot),
      points: r.run.stats[name].map((p) => ({ x: xOf(p), y: p.value })),
    })),
    x, y: { format: (v) => Number(v.toPrecision(3)).toString() },
    size: "small",
  }))).join("");
  return `${warning}
    <label class="picker">Against <select id="dash-measure">${options}</select></label>
    <div class="dash-grid">
      ${chartCard("Win rate", "", rate)}
      ${chartCard("Stones per hand", "", stones)}
    </div>
    ${stats ? `<h3 class="group">Training statistics of every run</h3><div class="dash-grid small">${stats}</div>` : ""}`;
}

async function toggleCompare(name, on) {
  if (!on) {
    // The others keep their colours.
    dash.compared.delete(name);
  } else {
    const run = await api(`/api/run?file=${encodeURIComponent(name)}`);
    const taken = new Set([0, ...[...dash.compared.values()].map((c) => c.slot)]);
    let slot = 1;
    while (taken.has(slot)) slot++;
    dash.compared.set(name, { run, slot });
  }
  history.replaceState(null, "", address());
  redraw();
  follow();
}

// Following a run that is still going

function stopFollowing() {
  clearTimeout(liveTimer);
  liveTimer = null;
}

function follow() {
  stopFollowing();
  const going = dash.run && (!dash.run.status || [...dash.compared.values()].some((c) => !c.run.status));
  if (going && document.body.dataset.mode === "dashboard") liveTimer = setTimeout(poll, LIVE_MS);
}

async function poll() {
  const file = dash.file;
  try {
    let changed = false;
    if (!dash.run.status) {
      const fresh = await api(`/api/run?file=${encodeURIComponent(file)}&since=${encodeURIComponent(dash.run.version)}`);
      if (dash.file !== file) return;
      if (!fresh.unchanged) {
        dash.run = fresh;
        dash.changedAt = new Date();
        changed = true;
        const last = fresh.evaluations.at(-1);
        // Unless the person chose one, the latest evaluation is shown.
        if (last && (!dash.pinned || !dash.checkpoint) && last.checkpoint !== dash.checkpoint) {
          dash.checkpoint = last.checkpoint;
          dash.tournament = await evaluationOf(last.checkpoint);
        }
      }
    }
    for (const [name, compared] of dash.compared) {
      if (compared.run.status) continue;
      const fresh = await api(`/api/run?file=${encodeURIComponent(name)}&since=${encodeURIComponent(compared.run.version)}`);
      if (!fresh.unchanged && dash.compared.has(name)) {
        compared.run = fresh;
        changed = true;
      }
    }
    if (changed && dash.file === file) redraw();
    else if (dash.file === file) $(".run-status.running")?.replaceWith(...statusNodes());
  } catch (error) {
    showError(error);
  } finally {
    if (dash.file === file) follow();
  }
}

function statusNodes() {
  const holder = document.createElement("span");
  holder.innerHTML = statusHtml(dash.run.status);
  return [...holder.childNodes].filter((node) => node.nodeType === 1).slice(0, 1);
}

// Draw again without losing the place: the scroll, and the tables left open.
function redraw() {
  const open = $$("#dashboard details").map((d) => d.open);
  const scroll = window.scrollY;
  renderDashboard();
  const details = $$("#dashboard details");
  if (details.length === open.length) details.forEach((d, i) => { d.open = open[i]; });
  window.scrollTo(0, scroll);
}

async function selectCheckpoint(checkpoint) {
  dash.pinned = true;
  dash.checkpoint = checkpoint;
  dash.tournament = await evaluationOf(checkpoint);
  const select = $("#dash-checkpoint");
  if (select) select.value = checkpoint;
  $("#dash-evaluation").innerHTML = evaluationHtml(dash.tournament);
  $("#dash-picker").scrollIntoView({ behavior: "smooth", block: "start" });
}

// The checks of the explanations

// Where docs/STRATEGIES.md tells of each check.
const CHECK_DOCS = {
  faithfulness: "Checking the explanations",
  robustness: "Checking the explanations",
  seeds: "Checking the explanations",
  probes: "Probes",
};
const METHODS = { "integrated gradients": "Integrated gradients", shapley: "Shapley values" };
const CORRELATION = [-1, 1];
const SHARE = [0, 1];
const twoPlaces = (v) => v.toFixed(2);
const share = (v) => pct(v, 0);

// An estimate shown as its value alone, with no interval.
function only(estimate) {
  return { ...estimate, low: estimate.value, high: estimate.value };
}

// A table of interval strips on one axis: [label, estimate] rows.
function stripTable(head, rows, domain, format, reference) {
  const body = rows.map(([label, estimate]) => `<tr>
      <th scope="row" class="team">${esc(label)}</th>
      <td class="num">${format(estimate.value)}</td>
      <td class="chart">${strip(estimate, domain, format, label, reference)}</td>
    </tr>`).join("");
  return `<div class="scroll"><table class="ranking">
    <thead><tr><th class="team">${esc(head)}</th><th class="num">Mean</th>
      <th class="chart">${stripAxis(domain, format)}</th></tr></thead>
    <tbody>${body}</tbody>
  </table></div>`;
}

// A bar from 0 to 1 beside its value, for a share of what can be read.
const METER = { width: 60, height: 14 };

function meter(value, label) {
  const shown = Math.max(0, Math.min(1, value));
  const length = shown * METER.width;
  const r = Math.min(3, length / 2);
  const text = value.toFixed(2);
  return `<span class="meter" ${tipAttrs(`R² ${text}`, label)}>
    <svg viewBox="0 0 ${METER.width} ${METER.height}" aria-hidden="true">
      <rect class="track" x="0" y="0" width="${METER.width}" height="${METER.height}" rx="3"/>
      ${length > 0 ? `<rect class="fill" x="0" y="0" width="${length}" height="${METER.height}" rx="${r}"/>` : ""}
    </svg>
    <span class="num">${text}</span>
  </span>`;
}

// The charts of one check, with a line on how to read them.
function checkBodyHtml(view) {
  const draw = { faithfulness: faithfulnessHtml, robustness: robustnessHtml, seeds: seedsHtml, probes: probesHtml };
  const reading = view.check === "probes" ? ""
    : "The dot is the mean over the decisions, the line runs from the 10th to the 90th percentile. ";
  return `<p class="note">${reading}From <code>${esc(view.name)}</code>; see “${CHECK_DOCS[view.check]}” in docs/STRATEGIES.md.</p>
    ${draw[view.check](view.results)}`;
}

// A card for each attribution method that has results.
function byMethod(r, card) {
  return `<div class="dash-grid">${Object.entries(METHODS)
    .filter(([key]) => r[key])
    .map(([key, name]) => card(r[key], name)).join("")}</div>`;
}

function faithfulnessHtml(r) {
  const scrambled = byMethod(r, (m, name) => chartCard(name, "",
    stripTable("Weights drawn anew", [
      ["Only the heads", m["rank correlation with heads randomised"]],
      ["All of them", m["rank correlation with all randomised"]],
    ], CORRELATION, twoPlaces, 0)));
  const deleting = byMethod(r, (m, name) => {
    const top = m["change in log-odds deleting the top features"];
    const drawn = m["change in log-odds deleting random features"];
    const rows = Object.keys(top).flatMap((k) => [
      [`Top ${k}`, top[k]],
      [`${k} at random`, drawn[k]],
    ]);
    const domain = stripDomain(rows.map(([, e]) => e));
    return chartCard(name, "",
      stripTable("Features taken away", rows, [Math.min(0, domain[0]), domain[1]], twoPlaces));
  });
  return `
    <h3 class="group">The weights drawn anew</h3>
    <p class="note">The rank correlation of the trained network's attributions with those of the same network with some of its weights drawn at random. Near 1, the explanation would not depend on what the network learned; near 0, it does.</p>
    ${scrambled}
    <h3 class="group">The most credited features taken away</h3>
    <p class="note">How far the log-odds of the chosen action move when features are set to their typical value: the ones the explanation credits most, against as many drawn at random. A faithful explanation names features that move it more.</p>
    ${deleting}`;
}

function robustnessHtml(r) {
  const rows = Object.entries(METHODS).filter(([key]) => r[key]).map(([key, name]) => {
    const m = r[key];
    return `<tr>
      <th scope="row" class="team">${esc(name)}</th>
      <td class="num">${m["largest change with the suits moved"]}</td>
      <td class="num">${m["largest change with a card of the same rank"]}</td>
      <td class="num muted">${m["decisions with a card of the same rank to swap"].toLocaleString()}</td>
    </tr>`;
  }).join("");
  const unchanged = chartCard("Changes that should not matter",
    "The largest change to any attribution when every suit is moved round, and when a rey is swapped for a 3 or an as for a 2 in 8 reyes. 0 means none changed at all.",
    `<div class="scroll"><table class="ranking">
      <thead><tr><th class="team">Method</th><th class="num">Suits moved</th>
        <th class="num">Same rank swapped</th><th class="num">Decisions with a swap</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>`);
  const seeds = r["shapley, seed 0 against seed 1"];
  const methods = r["shapley against integrated gradients"];
  const agree = chartCard("Seeds and methods agree",
    "How alike two explanations of the same decision are: Shapley values sampled from two seeds, and the two methods. A rank correlation of 1 orders every feature alike.",
    stripTable("Rank correlation", [
      ["Shapley, seed 0 against seed 1", seeds["rank correlation"]],
      ["Shapley against integrated gradients", methods["rank correlation"]],
    ], CORRELATION, twoPlaces, 0)
    + stripTable("Share of the top 5 in common", [
      ["Shapley, seed 0 against seed 1", seeds["share of the top 5 in common"]],
    ], SHARE, share));
  return `<div class="dash-grid">${unchanged}${agree}</div>`;
}

function seedsHtml(r) {
  const cards = byMethod(r, (m, name) => chartCard(name, "",
    stripTable("Rank correlation", [["With the first network", m["rank correlation"]]], CORRELATION, twoPlaces, 0)
    + stripTable("Share", [
      ["Of the top 5 in common", m["share of the top 5 in common"]],
      // Each decision is chosen alike or not, so only the share means anything.
      ["Of decisions chosen alike", only(m["share of decisions where they choose alike"])],
    ], SHARE, share)));
  return `<p class="note">${r.networks} networks trained with the same recipe and different seeds explain the same decisions, each for the action the first network likes most; the others are compared with it. For scale, a network with its weights drawn at random agrees about 0, and two seeds of the Shapley sampling about 0.93 (see the robustness check).</p>
    ${cards}`;
}

function probesHtml(r) {
  const concepts = Object.keys(r).filter((key) => r[key] && typeof r[key] === "object");
  const layers = concepts.length ? Object.keys(r[concepts[0]]) : [];
  const head = layers.map((layer) =>
    `<th class="num">${esc(layer.replace(", weights drawn anew", " (random)"))}</th>`).join("");
  const rows = concepts.map((concept) => `<tr>
      <th scope="row" class="team">${esc(concept)}</th>
      ${layers.map((layer) => `<td class="num">${meter(r[concept][layer], `${concept}, ${layer}`)}</td>`).join("")}
    </tr>`).join("");
  const fitted = r.decisions - r["decisions scored"];
  return chartCard("How well each concept is read from each layer",
    `R² of a ridge regression fitted on ${fitted.toLocaleString()} decisions of ${r.games} games and scored on the other ${r["decisions scored"].toLocaleString()}: 1 reads it exactly, 0 no better than its mean. A layer that reads a concept better than the inputs works it out; the layers of a network with its weights drawn at random show what any such layer would keep.`,
    `<div class="scroll"><table class="ranking probes">
      <thead><tr><th class="team">Concept</th>${head}</tr></thead>
      <tbody>${rows}</tbody>
    </table></div>`, true);
}

// The sections of the dashboard

// Each section, the kind of file it opens if any, and what its picker is called.
const SECTIONS = {
  overview: { label: "Overview" },
  runs: { label: "Training runs", kind: "run", pick: "Run" },
  tournaments: { label: "Tournaments", kind: "tournament", pick: "Tournament" },
  explanations: { label: "Explanations" },
};

const FAMILIES = ["Neural", "CFR", "Search", "Heuristic", "Tuning candidate", "Baseline", "Other"];

const VERDICTS = {
  pass: ["good", "✓", "Passes"],
  partly: ["warning", "~", "Partly"],
  fail: ["critical", "✗", "Fails"],
  info: ["info", "i", "Finding"],
};

function tile(label, value, detail = "") {
  return `<div class="tile">
    <div class="tile-label">${esc(label)}</div>
    <div class="tile-value">${value}</div>
    ${detail ? `<div class="tile-detail">${detail}</div>` : ""}
  </div>`;
}

function verdictPill(status) {
  const [kind, icon, label] = VERDICTS[status] || VERDICTS.info;
  return `<span class="verdict ${kind}"><span aria-hidden="true">${icon}</span> ${label}</span>`;
}

function loadingHtml(text) {
  return `<p class="welcome">${esc(text)}</p>`;
}

// Overview

function overviewHtml(o, explanations) {
  if (!o) return loadingHtml("Ranking every agent across the saved tournaments… the first time takes a few seconds.");
  if (!o.agents.length) {
    return `<p class="welcome">There are no saved tournaments yet. Save one with <code>noaimus tournament --save</code> in the runs directory.</p>`;
  }
  const best = o.agents[0];
  const checks = explanations && explanations.verdicts.length ? checksSummary(explanations.verdicts) : "none yet";
  const tiles = `<div class="tiles">
    ${tile("Strongest agent", esc(best.name), `rated ${best.rating.value.toFixed(0)}, ${esc(best.family.toLowerCase())}`)}
    ${tile("Agents ranked", o.agents.length, o.source
      ? `every one against every other: <button type="button" class="link" data-open="${esc(o.source)}">see the tournament</button>`
      : `in ${o.tournaments} tournaments`)}
    ${tile("Matches played", o.matches.toLocaleString(), "all counted in the ratings")}
    ${tile("Explanation checks", checks, `<a href="#dashboard/explanations" data-section-link="explanations">See them</a>`)}
  </div>`;
  return `${tiles}${leaderboardHtml(o)}`;
}

function leaderboardHtml(o) {
  const shown = dash.family === "all" ? o.agents : o.agents.filter((a) => a.family === dash.family);
  const domain = stripDomain(o.agents.map((a) => a.rating));
  const rating = (v) => v.toFixed(0);
  const families = FAMILIES.filter((f) => o.agents.some((a) => a.family === f));
  const filter = ["all", ...families].map((f) =>
    `<button type="button" data-family="${esc(f)}" aria-pressed="${dash.family === f}">${f === "all" ? "All" : esc(f)}</button>`).join("");
  const rows = shown.map((a) => {
    const rank = o.agents.indexOf(a) + 1;
    const few = a.opponents <= 3;
    return `<tr>
      <td class="rank">${rank}</td>
      <th scope="row" class="team"><button type="button" class="link" data-agent="${esc(a.name)}">${esc(a.name)}</button></th>
      <td><span class="chip">${esc(a.family)}</span></td>
      <td class="num">${rating(a.rating.value)}</td>
      <td class="chart">${strip(a.rating, domain, rating, `${a.name}, rating`, 1500)}</td>
      <td class="num">${a.win_rate === null ? "–" : pct(a.win_rate, 0)}</td>
      <td class="num${few ? " few" : ""}" ${few ? `title="Met only ${a.opponents} opponents, so its rating rests on few comparisons"` : ""}>${a.opponents}${few ? " ⚠" : ""}</td>
      <td class="num muted">${a.matches.toLocaleString()}</td>
    </tr>`;
  }).join("");
  const alias = Object.entries(o.aliases || {}).map(([from, to]) => `<code>${esc(from)}</code> is counted as <code>${esc(to)}</code>, the same policy`).join("; ");
  return `<section class="dcard">
    <h2>Every agent, ranked</h2>
    <p class="note">Choose an agent to see how it does against each of the others. One rating per agent, fitted to every match ${o.source ? `of the round-robin, where every agent played every other on the same deals (<button type="button" class="link" data-open="${esc(o.source)}">see the tournament</button>)` : "of every saved tournament"} at once, on the Elo scale with 1500 the average: 100 points more wins about 64% of matches between them. The line is the 95% interval. An agent that met few opponents (⚠) may be ranked well off, since its rating rests on few comparisons.${alias ? ` ${alias}.` : ""}</p>
    <div class="filters"><span class="muted">Show</span><div class="toggle" role="group">${filter}</div></div>
    <div class="scroll"><table class="ranking">
      <thead><tr>
        <th></th><th class="team">Agent</th><th>Kind</th>
        <th class="num">Rating</th><th class="chart">${stripAxis(domain, rating)}</th>
        <th class="num" title="Of all its matches, against whoever it met">Won</th>
        <th class="num">Opponents</th><th class="num">Matches</th>
      </tr></thead>
      <tbody>${rows}</tbody>
    </table></div>
  </section>`;
}

// One agent

// What each kind of agent is, in a sentence.
const FAMILY_ABOUT = {
  Neural: "A neural network trained by PPO self-play. It sees the 195 features of the encoding and gives a probability to each action.",
  CFR: "A policy found by counterfactual regret minimisation on an abstraction of one hand. Where its policy has nothing to say, it plays as the expert.",
  Search: "Searches each decision over sampled ways the hidden cards may lie, by determinised Monte Carlo or ISMCTS, playing the rest out with the policy its name gives.",
  Heuristic: "Plays by hand-written rules on the strength of its hand.",
  "Tuning candidate": "A set of the expert's parameters found by one of the tuning runs.",
  Baseline: "A simple reference player, to measure the others against.",
  Other: "",
};

// The run logs an agent was trained in, where their names do not say it.
const AGENT_RUNS = { "ppo-v1": ["ppo.jsonl"], "cfr": ["cfr2.jsonl"] };

function runsOf(name) {
  const named = AGENT_RUNS[name] || [];
  return dash.files.filter((f) => f.kind === "run"
    && (named.includes(f.name) || f.name === `${name}.jsonl` || f.name.startsWith(`${name}-seed`)));
}

function agentHtml(o, name) {
  if (!o) return loadingHtml("Ranking every agent across the saved tournaments…");
  const agent = o.agents.find((a) => a.name === name);
  if (!agent) return `<p class="welcome">There is no agent called ${esc(name)} in the saved tournaments.</p>`;
  const rank = o.agents.indexOf(agent) + 1;
  const ratingOf = Object.fromEntries(o.agents.map((a) => [a.name, a.rating.value]));
  const beaten = agent.against.filter((r) => r.win_rate > 0.5).length;
  const runs = runsOf(name);
  const links = [
    ...runs.map((f) => `<button type="button" class="link" data-open="${esc(f.name)}">Training run ${esc(f.name.replace(/\.jsonl$/, ""))}</button>`),
    ...agent.tournaments.map((t) => `<button type="button" class="link" data-open="${esc(t)}">Tournament ${esc(t.replace(/\.json$/, ""))}</button>`),
    ...(name === "ppo-v2" ? [`<a href="#dashboard/explanations" data-section-link="explanations">Checks of its explanations</a>`] : []),
  ];
  const rows = agent.against.map((r) => `<tr>
      <th scope="row" class="team"><button type="button" class="link" data-agent="${esc(r.name)}">${esc(r.name)}</button></th>
      <td class="num muted">${ratingOf[r.name].toFixed(0)}</td>
      <td class="num">${pct(r.win_rate, 0)}</td>
      <td class="chart">${strip({ value: r.win_rate, low: r.win_rate, high: r.win_rate }, [0, 1], (v) => pct(v, 0), `${name} against ${r.name}`, 0.5)}</td>
      <td class="num">${signed(r.stones)}</td>
      <td class="num muted">${r.matches.toLocaleString()}</td>
    </tr>`).join("");
  return `<p><button type="button" class="link" data-agent="">← Every agent</button></p>
    <section class="dcard run">
      <div class="run-head"><h2>${esc(name)}</h2><span class="chip">${esc(agent.family)}</span></div>
      <p class="lede">${esc(FAMILY_ABOUT[agent.family] || "")}</p>
    </section>
    <div class="tiles">
      ${tile("Rank", `${rank} of ${o.agents.length}`, `rated ${agent.rating.value.toFixed(0)} (${agent.rating.low.toFixed(0)} to ${agent.rating.high.toFixed(0)})`)}
      ${tile("Matches won", agent.win_rate === null ? "–" : pct(agent.win_rate, 0), `of ${agent.matches.toLocaleString()}, against whoever it met`)}
      ${tile("Opponents beaten", `${beaten} of ${agent.against.length}`, "winning more than half the matches")}
      ${tile("Played in", `${agent.tournaments.length} tournament${agent.tournaments.length === 1 ? "" : "s"}`, agent.opponents <= 3 ? "few opponents: its rating is rough" : "")}
    </div>
    <section class="dcard">
      <h2>Against each opponent</h2>
      <p class="note">Every match it played against each agent, ${o.source ? "in the round-robin of every agent" : "in all the saved tournaments together"}, the strongest opponent first. Above 50% it beat that opponent more often than not. Choose an opponent to see its own page.</p>
      <div class="scroll"><table class="ranking">
        <thead><tr>
          <th class="team">Opponent</th><th class="num">Its rating</th>
          <th class="num">Won</th><th class="chart">${stripAxis([0, 1], (v) => pct(v, 0))}</th>
          <th class="num">Stones/hand</th><th class="num">Matches</th>
        </tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
    </section>
    ${links.length ? `<section class="dcard"><h2>More about it</h2><ul class="links">${links.map((l) => `<li>${l}</li>`).join("")}</ul></section>` : ""}`;
}

// Explanations

// The verdicts in a few words, by family: "Faithful · robust 2 of 3".
function checksSummary(verdicts) {
  const of = (family) => verdicts.filter((v) => v.family === family);
  const parts = [];
  const faithful = of("faithfulness");
  if (faithful.length) {
    parts.push(faithful.every((v) => v.status === "pass") ? "Faithful" : "Not faithful");
  }
  const robust = of("robustness");
  if (robust.length) {
    const passed = robust.filter((v) => v.status === "pass").length;
    parts.push(passed === robust.length ? "robust" : `robust ${passed} of ${robust.length}`);
  }
  return parts.join(" · ") || "none yet";
}

// What each file's numbers are about, where a family has more than one.
const CHECK_PARTS = {
  robustness: "The cards, and the seed of the explanation method",
  seeds: "Networks trained alike with other seeds",
};

// The families of checks, each with the files whose numbers stand behind it.
const FAMILIES_OF_CHECKS = [
  {
    family: "faithfulness",
    title: "Faithfulness: the explanations follow the network",
    lede: "Whether an explanation comes from what the network learned, and whether what it credits most is what moves the decision.",
    files: ["faithfulness"],
  },
  {
    family: "robustness",
    title: "Robustness: the same explanation where nothing that matters changed",
    lede: "Whether the explanations stay the same when the cards change in ways the rules ignore, when the explanation method is run with another seed, and when the network is trained again with another seed.",
    files: ["robustness", "seeds"],
  },
  {
    family: "probes",
    title: "Probes: what the hidden layers know",
    lede: "A ridge regression tries to read, from each hidden layer, something the network cannot see. Not a check that passes or fails: it says what the network works out.",
    files: ["probes"],
  },
];

function explanationsHtml(e) {
  if (!e) return loadingHtml("Reading the checks of the explanations…");
  if (!e.verdicts.length) {
    return `<p class="welcome">No check of the explanations has been run yet. Run <code>python -m noaimus.runner.checks faithfulness</code>, <code>robustness</code> and <code>seeds</code>, and <code>python -m noaimus.runner.probes</code>.</p>`;
  }
  const families = FAMILIES_OF_CHECKS.map((f) => {
    const verdicts = e.verdicts.filter((v) => v.family === f.family);
    const files = f.files.filter((name) => e.checks[name]);
    if (!verdicts.length && !files.length) return "";
    const rows = verdicts.map((v) => `<div class="verdict-row">
        ${verdictPill(v.status)}
        <div><h3>${esc(v.title)}</h3><p>${esc(v.text)}</p></div>
      </div>`).join("");
    const open = dash.opened.has(f.family) || files.some((name) => dash.opened.has(name));
    const decisions = files.length ? e.checks[files[0]].results.decisions : null;
    const numbers = files.length ? `<details class="check" ${open ? "open" : ""} data-check="${f.family}">
        <summary><h2>The numbers behind it</h2>${decisions ? `<span class="muted">${decisions.toLocaleString()} decisions</span>` : ""}</summary>
        ${files.map((name) => `${files.length > 1 ? `<h3 class="check-part">${esc(CHECK_PARTS[name])}</h3>` : ""}${checkBodyHtml(e.checks[name])}`).join("")}
      </details>` : "";
    return `<section class="dcard family">
      <h2>${esc(f.title)}</h2>
      <p class="lede">${esc(f.lede)}</p>
      <div class="verdict-rows">${rows}</div>
      ${numbers}
    </section>`;
  }).join("");
  return `<section class="dcard run">
      <h2>Can the explanations be trusted?</h2>
      <p class="lede">The checks run on <code>ppo-v2</code>'s decisions, in two families: faithfulness, whether its explanations follow what the network does, and robustness, whether they stay the same where nothing that matters changed. The probes, last, say what the network knows. See “Checking the explanations” in docs/STRATEGIES.md.</p>
    </section>
    ${families}`;
}

// Lists of what a section can open

const METHODS_OF_RUNS = { "self-play": "PPO self-play", tuning: "Tuning", cfr: "CFR" };

function fileListHtml(section) {
  const { kind, label } = SECTIONS[section];
  const files = dash.files.filter((f) => f.kind === kind);
  if (!files.length) return `<p class="welcome">There are no ${label.toLowerCase()} in the runs directory yet.</p>`;
  const name = (f) => `<th scope="row" class="team"><button type="button" class="link" data-open="${esc(f.name)}">${esc(f.name.replace(/\.jsonl?$/, ""))}</button></th>`;
  const changed = (f) => `<td class="muted">${esc(when(f.modified))}</td>`;
  let head, rows;
  if (kind === "run") {
    head = `<th class="team">Run</th><th>Method</th><th>Status</th><th class="num">Training time</th><th>Changed</th>`;
    rows = files.map((f) => `<tr>${name(f)}
      <td>${esc(METHODS_OF_RUNS[f.method] || f.method || "")}</td>
      <td>${f.status ? statusHtml(f.status) : `<span class="run-status running">Going, or stopped without saying</span>`}</td>
      <td class="num">${f.seconds ? esc(duration(f.seconds)) : "–"}</td>
      ${changed(f)}</tr>`);
  } else {
    head = `<th class="team">Tournament</th><th>Agents</th><th class="num">Deals</th><th>Changed</th>`;
    rows = files.map((f) => `<tr>${name(f)}
      <td class="agents">${esc((f.teams || []).join(", "))}</td>
      <td class="num">${f.deals ?? ""}</td>
      ${changed(f)}</tr>`);
  }
  return `<section class="dcard">
    <h2>${esc(label)}</h2>
    <p class="note">The most recently changed first. Choose one to open it.</p>
    <div class="scroll"><table class="ranking">
      <thead><tr>${head}</tr></thead>
      <tbody>${rows.join("")}</tbody>
    </table></div>
  </section>`;
}

// Drawing and loading

function renderDashboard() {
  hideTip();
  CHARTS.clear();
  const root = $("#dashboard");
  if (dash.section === "overview" && dash.agent) {
    root.innerHTML = agentHtml(dash.overview, dash.agent);
  } else if (dash.section === "overview") {
    root.innerHTML = overviewHtml(dash.overview, dash.explanations);
  } else if (dash.section === "explanations") {
    root.innerHTML = explanationsHtml(dash.explanations);
  } else if (dash.run) {
    root.innerHTML = runHtml(dash.run);
    if (dash.tournament) $("#dash-evaluation").innerHTML = evaluationHtml(dash.tournament);
  } else if (dash.tournament) {
    root.innerHTML = tournamentHtml(dash.tournament, dash.file || "Tournament");
  } else {
    root.innerHTML = fileListHtml(dash.section);
  }
}

// The round-robin of every agent, if the runs directory holds one: the
// Tournaments section is then that tournament alone.
function roundRobin() {
  return dash.files.find((f) => f.kind === "tournament" && f.round_robin) || null;
}

function fillFiles() {
  const { kind, pick } = SECTIONS[dash.section];
  const single = dash.section === "tournaments" && roundRobin();
  $("#dash-pick").hidden = !kind || Boolean(single);
  $("#dash-open").hidden = dash.section !== "tournaments" || Boolean(single);
  for (const button of $$("#dash-sections button")) {
    button.setAttribute("aria-pressed", String(button.dataset.section === dash.section));
  }
  if (kind) {
    $("#dash-pick-label").textContent = pick;
    let files = dash.files.filter((f) => f.kind === kind);
    // With a round-robin of every agent, it is the one tournament listed.
    if (files.some((f) => f.round_robin)) files = files.filter((f) => f.round_robin);
    $("#dash-file").innerHTML = `<option value="">${files.length ? "Choose…" : "Nothing found"}</option>`
      + files.map((f) =>
        `<option value="${esc(f.name)}" ${f.name === dash.file ? "selected" : ""}>${esc(f.name)}</option>`).join("");
    if (!files.some((f) => f.name === dash.file)) $("#dash-file").value = "";
  }
  $("#dash-hint").textContent = dash.root ? `From ${dash.root}` : "";
}

async function openDashboard() {
  const { root, files } = await api("/api/files");
  dash.root = root;
  dash.files = files;
  if (dash.section === "tournaments" && !dash.file && roundRobin()) {
    await openFile(roundRobin().name);
    return;
  }
  fillFiles();
  renderDashboard();
  await loadSection();
  follow();
}

// What the overview and the explanations show, asked for each time they are
// opened: the server keeps it until a file changes.
async function loadSection() {
  if (dash.section === "overview") {
    const [overview, explanations] = await Promise.all([api("/api/overview"), api("/api/explanations")]);
    dash.overview = overview;
    dash.explanations = explanations;
  } else if (dash.section === "explanations") {
    dash.explanations = await api("/api/explanations");
  } else {
    return;
  }
  renderDashboard();
}

function closeFile() {
  stopFollowing();
  dash.file = null;
  dash.run = null;
  dash.tournament = null;
  dash.pinned = false;
  dash.changedAt = null;
  dash.compared.clear();
}

async function openSection(section) {
  closeFile();
  dash.agent = null;
  dash.section = section;
  if (section === "tournaments" && roundRobin()) {
    await openFile(roundRobin().name);
    return;
  }
  history.replaceState(null, "", address());
  fillFiles();
  renderDashboard();
  await loadSection();
}

// The address names the section, or the file shown and the runs compared with
// it, so the view can be bookmarked.
function address() {
  if (dash.section === "overview" && dash.agent) return `#dashboard/agent/${encodeURIComponent(dash.agent)}`;
  if (!dash.file) return dash.section === "overview" ? "#dashboard" : `#dashboard/${dash.section}`;
  const compared = [...dash.compared.keys()].map(encodeURIComponent).join(",");
  return `#dashboard/${encodeURIComponent(dash.file)}${compared ? `?compare=${compared}` : ""}`;
}

async function openFile(name) {
  const file = dash.files.find((f) => f.name === name);
  closeFile();
  if (!file) {
    renderDashboard();
    return;
  }
  const query = `file=${encodeURIComponent(name)}`;
  if (file.kind === "check") {
    // A check is shown with the others, opened at its own numbers.
    const view = await api(`/api/check?${query}`);
    dash.opened.add(view.check);
    await openSection("explanations");
    return;
  }
  dash.file = name;
  dash.section = file.kind === "tournament" ? "tournaments" : "runs";
  if (file.kind === "tournament") {
    dash.tournament = await api(`/api/tournament?${query}`);
  } else {
    dash.run = await api(`/api/run?${query}`);
    const last = dash.run.evaluations.at(-1);
    dash.checkpoint = last ? last.checkpoint : null;
    if (last) dash.tournament = await evaluationOf(dash.checkpoint);
  }
  history.replaceState(null, "", address());
  fillFiles();
  renderDashboard();
  follow();
}

function evaluationOf(checkpoint) {
  const query = `file=${encodeURIComponent(dash.file)}&checkpoint=${encodeURIComponent(checkpoint)}`;
  return api(`/api/run/evaluation?${query}`);
}

function setupDashboard() {
  $("#dash-file").addEventListener("change", (event) => guarded(() => openFile(event.target.value)));
  for (const button of $$("#dash-sections button")) {
    button.addEventListener("click", () => guarded(() => openSection(button.dataset.section)));
  }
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
      closeFile();
      dash.section = "tournaments";
      dash.tournament = await api("/api/tournament", data);
      dash.file = file.name;
      fillFiles();
      $("#dash-file").value = "";
      renderDashboard();
    });
    event.target.value = "";
  });
  $("#dashboard").addEventListener("change", (event) => {
    if (event.target.id !== "dash-checkpoint") return;
    guarded(async () => {
      dash.pinned = true;
      dash.checkpoint = event.target.value;
      dash.tournament = await evaluationOf(dash.checkpoint);
      redraw();
    });
  });

  const root = $("#dashboard");
  setupCharts(root);
  root.addEventListener("toggle", (event) => {
    const check = event.target.dataset?.check;
    if (!check) return;
    if (event.target.open) dash.opened.add(check);
    else dash.opened.delete(check);
  }, true);
  root.addEventListener("click", (event) => {
    const open = event.target.closest("[data-open]");
    if (open) {
      guarded(() => openFile(open.dataset.open));
      return;
    }
    const columns = event.target.closest("[data-columns]");
    if (columns && dash.tournament) {
      // Clicking the number box only edits it.
      if (event.target.id === "dash-top" && dash.columns === "top") return;
      dash.columns = columns.dataset.columns;
      redrawHeadToHead();
      return;
    }
    const opponents = event.target.closest("[data-opponents]");
    if (opponents) {
      dash.eachOpponent = opponents.dataset.opponents === "each";
      redraw();
      return;
    }
    const agent = event.target.closest("[data-agent]");
    if (agent) {
      dash.agent = agent.dataset.agent || null;
      history.replaceState(null, "", address());
      renderDashboard();
      window.scrollTo(0, 0);
      return;
    }
    const family = event.target.closest("[data-family]");
    if (family) {
      dash.family = family.dataset.family;
      renderDashboard();
      return;
    }
    const link = event.target.closest("[data-section-link]");
    if (link) {
      event.preventDefault();
      guarded(() => openSection(link.dataset.sectionLink));
      return;
    }
    const replay = event.target.closest("button.replay");
    if (replay) {
      guarded(() => replayGame(replay));
      return;
    }
    const button = event.target.closest("[data-axis]");
    if (!button) return;
    dash.axis = button.dataset.axis;
    redraw();
  });
  root.addEventListener("change", (event) => {
    const box = event.target.closest("[data-compare]");
    if (box) guarded(() => toggleCompare(box.dataset.compare, box.checked));
    if (event.target.id === "dash-top" && dash.tournament) {
      const value = Math.round(Number(event.target.value));
      if (value >= 1) {
        dash.top = value;
        dash.columns = "top";
        redrawHeadToHead();
      }
      return;
    }
    if (event.target.id === "dash-measure") {
      dash.measure = event.target.value;
      redraw();
    }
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

// An address of the form #dashboard/<file>?compare=<run>,<run> opens the
// dashboard on that file, compared with those runs.
async function openFromAddress() {
  const agent = location.hash.match(/^#dashboard\/agent\/(.+)$/);
  if (agent) {
    $('.tabs button[data-mode="dashboard"]').click();
    dash.section = "overview";
    dash.agent = decodeURIComponent(agent[1]);
    return;
  }
  const match = location.hash.match(/^#dashboard(?:\/([^?]*))?(?:\?compare=(.*))?$/);
  if (!match) return;
  $('.tabs button[data-mode="dashboard"]').click();
  const target = match[1] && decodeURIComponent(match[1]);
  if (target && SECTIONS[target]) {
    dash.section = target;
    await openDashboard();
  } else if (target) {
    await openDashboard();
    await openFile(target);
    for (const name of (match[2] || "").split(",").filter(Boolean)) {
      if (dash.files.some((f) => f.kind === "run" && f.name === decodeURIComponent(name))) {
        await toggleCompare(decodeURIComponent(name), true);
      }
    }
    fillFiles();
  }
}

setupDashboard();
