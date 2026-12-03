"use strict";

// The page: a table that shows one frame of a game at a time. Frames come from
// the server (see app.py and table.py); this file only draws them and sends the
// person's choices back.

const POSITIONS = ["bottom", "right", "top", "left"];
const STAGES = ["mus", "grande", "chica", "pares", "juego"];
const SUIT_INK = { oros: "#a8790f", copas: "#b3261e", espadas: "#1f4f8a", bastos: "#2d5a1d" };
const FIGURES = { 10: "S", 11: "C", 12: "R" };
// Where the suit symbols go on the cards 1 to 7, in a 60 by 92 card.
const PIPS = {
  1: [[30, 46]],
  2: [[30, 28], [30, 64]],
  3: [[30, 24], [30, 46], [30, 68]],
  4: [[19, 28], [41, 28], [19, 64], [41, 64]],
  5: [[19, 26], [41, 26], [30, 46], [19, 66], [41, 66]],
  6: [[19, 24], [41, 24], [19, 46], [41, 46], [19, 68], [41, 68]],
  7: [[19, 22], [41, 22], [30, 34], [19, 48], [41, 48], [19, 70], [41, 70]],
};
// How long each frame stays on screen at normal speed, in milliseconds.
const STEP_MS = 1000;
const SHOWDOWN_MS = 3500;
// How long the lance banner is on the table at 1×; it is shorter at higher speeds.
const ANNOUNCE_MS = 1400;
// The agent that plays both pairs of a watched game, and explains it, unless another is chosen.
const WATCHED_BY = "ppo-v1";

const state = {
  mode: "play",
  game: null, // {seed, config, seats, frames, record, id?}
  index: 0,
  playing: false, // autoplay in watch and replay
  speed: 1,
  target: 0, // in play: the frame being animated towards
  hold: false, // in play: stopped at a showdown until the person goes on
  selected: new Set(), // in play: the cards picked to discard
  legal: [],
  busy: false,
  announced: null, // the hand and lance last announced on the table
  announcedAt: 0, // when it was announced, in performance.now() time
  announcedFor: 0, // and for how many milliseconds
  closing: false, // the frame shown ends a lance, and the next is not yet announced
};
let timer = null;

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

function esc(text) {
  return String(text).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}

// Cards

function suitDefs() {
  return `<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
    <symbol id="s-oros" viewBox="-10 -10 20 20">
      <circle r="8.6" fill="#e3b23c" stroke="#8a6410" stroke-width="1.2"/>
      <circle r="4.6" fill="none" stroke="#8a6410" stroke-width="1"/>
      <circle r="1.6" fill="#8a6410"/>
    </symbol>
    <symbol id="s-copas" viewBox="-10 -10 20 20">
      <path d="M-7 -8.5H7C7 -1 4 2 1.6 2.6V5.6H4.6V8.4H-4.6V5.6H-1.6V2.6C-4 2 -7 -1 -7 -8.5Z"
        fill="#d04a3a" stroke="#7d1f15" stroke-width="1"/>
      <path d="M-5 -6.5H5" stroke="#f3c26b" stroke-width="1.2"/>
    </symbol>
    <symbol id="s-espadas" viewBox="-10 -10 20 20">
      <path d="M0 -9.6L2 -6.4V3.6H-2V-6.4Z" fill="#b9cde6" stroke="#1f4f8a" stroke-width="0.9"/>
      <rect x="-6.2" y="3.4" width="12.4" height="2.2" rx="1.1" fill="#1f4f8a"/>
      <rect x="-1.2" y="5.6" width="2.4" height="3.2" fill="#7a4a1f"/>
      <circle cy="9.2" r="1.1" fill="#1f4f8a"/>
    </symbol>
    <symbol id="s-bastos" viewBox="-10 -10 20 20">
      <g transform="rotate(-18)">
        <path d="M-1.6 9.4L-3.2 -5Q-3.2 -9.6 0 -9.6Q3.2 -9.6 3.2 -5L1.6 9.4Z"
          fill="#6aa84f" stroke="#2d5a1d" stroke-width="1"/>
        <circle cx="-2.3" cy="-1" r="1.1" fill="#2d5a1d"/>
        <circle cx="2.1" cy="3.2" r="1" fill="#2d5a1d"/>
        <circle cx="2.3" cy="-5.2" r="1" fill="#2d5a1d"/>
      </g>
    </symbol>
    <pattern id="back-weave" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="6" height="6" fill="#7a1f2b"/>
      <rect width="3" height="6" fill="#8e2a37"/>
    </pattern>
  </defs></svg>`;
}

function pip(suit, x, y, size) {
  const h = size / 2;
  return `<use href="#s-${suit}" x="${x - h}" y="${y - h}" width="${size}" height="${size}"/>`;
}

function cardSvg(card, extra = "") {
  if (!card) {
    return `<svg class="card back" viewBox="0 0 60 92" ${extra}>
      <rect x="1" y="1" width="58" height="90" rx="6" fill="url(#back-weave)" stroke="#3b0d14" stroke-width="1.5"/>
      <rect x="6" y="6" width="48" height="80" rx="3" fill="none" stroke="#e9c46a" stroke-width="1.2" opacity="0.7"/>
    </svg>`;
  }
  const { number, suit } = card;
  const ink = SUIT_INK[suit];
  let body;
  if (FIGURES[number]) {
    body = `<rect x="11" y="17" width="38" height="58" rx="3" fill="${ink}14" stroke="${ink}" stroke-width="1"/>
      ${pip(suit, 30, 34, 16)}
      <text x="30" y="66" text-anchor="middle" font-size="22" font-weight="800" fill="${ink}"
        font-family="Georgia, serif">${FIGURES[number]}</text>`;
  } else {
    const size = number === 1 ? 32 : 14;
    body = PIPS[number].map(([x, y]) => pip(suit, x, y, size)).join("");
  }
  const label = `${number} of ${suit}`;
  return `<svg class="card" viewBox="0 0 60 92" role="img" aria-label="${label}" ${extra}>
    <rect class="face" x="1" y="1" width="58" height="90" rx="6" fill="#fbf6ea" stroke="${ink}" stroke-width="1.6"/>
    <text x="5" y="13" font-size="11" font-weight="700" fill="${ink}">${number}</text>
    <text x="55" y="88" font-size="11" font-weight="700" fill="${ink}" text-anchor="end">${number}</text>
    ${body}
  </svg>`;
}

// Names

function pairOf(seat) {
  return seat % 2;
}

function seatName(seat) {
  const name = state.game.seats[seat];
  if (state.mode !== "play") return name;
  return ["You", `${name} (right)`, `${name} (partner)`, `${name} (left)`][seat];
}

function shortName(seat) {
  if (state.mode === "play") return ["You", "Right", "Partner", "Left"][seat];
  return `Seat ${seat}`;
}

function pairName(pair) {
  if (state.mode === "play") return pair === 0 ? "You and partner" : "Opponents";
  const seats = state.game.seats;
  const names = [...new Set([seats[pair], seats[pair + 2]])].join(" & ");
  return `Pair ${pair} · ${names}`;
}

function pairStyle(pair) {
  return `style="--pair-colour: var(--pair${pair})"`;
}

function stageOf(frame) {
  return frame.lance || "mus";
}

// Drawing the table

function frame() {
  return state.game ? state.game.frames[state.index] : null;
}

function render() {
  const f = frame();
  if (!f) {
    for (const seat of $$(".seat")) seat.innerHTML = "";
    $("#centre").innerHTML = `<p class="welcome">${
      state.mode === "replay" ? "Open a game record to replay it." : "Choose the players and start a new game."
    }</p>`;
    $("#score").innerHTML = "";
    $("#hands").hidden = true;
    $("#log").innerHTML = "";
    renderControls();
    return;
  }
  // A move that ends a lance or a hand is shown on the table as it was,
  // before the next lance or the showdown is announced.
  const view = state.closing ? state.game.frames[state.index - 1] : f;
  renderSeats(f, view);
  renderCentre(view, !state.closing);
  renderScore(view);
  renderHands(state.closing ? state.index - 1 : state.index);
  renderLog(f);
  renderControls();
  renderExplain();
}

function renderSeats(f, view) {
  const said = sayings(f.log, view);
  const showdown = view.phase === "showdown";
  const picking = isMyTurn() && f.phase === "discard";
  view.hands.forEach((hand, seat) => {
    const el = $(`.seat[data-pos="${POSITIONS[seat]}"]`);
    el.classList.toggle("turn", f.turn === seat);
    const chips = [];
    for (const lance of ["pares", "juego"]) {
      const declared = view.declared[lance];
      if (declared) {
        chips.push(declared[seat]
          ? `<span class="badge">${lance}</span>`
          : `<span class="badge no">no ${lance}</span>`);
      }
    }
    const cards = hand.map((card, i) => {
      if (!picking || seat !== 0) return cardSvg(card);
      const chosen = state.selected.has(i) ? " chosen" : "";
      return cardSvg(card, `data-pick="${i}" tabindex="0"`).replace('class="card"', `class="card pick${chosen}"`);
    }).join("");

    let bubble = "";
    const latest = showdown ? null : said.findLast((m) => m.seat === seat);
    if (latest) {
      const kind = latest.kind === "ordago" ? " ordago" : latest.kind === "envido" ? " bet" : "";
      const fresh = f.last && f.last.seat === seat ? " fresh" : "";
      bubble = `<div class="bubble${kind}${fresh}">${esc(latest.text)}</div>`;
    }
    el.innerHTML = `<div class="say">${bubble}</div>
      <div class="plate" ${pairStyle(pairOf(seat))}>
        ${f.mano === seat ? `<span class="mano" title="Mano" role="img" aria-label="Mano">M</span>` : ""}
        <span class="name">${esc(seatName(seat))}</span>
        ${state.mode === "play" ? "" : `<span class="seatno">· seat ${seat}</span>`}
      </div>
      <div class="hand">${cards}</div>
      <div class="chips">${chips.join("")}</div>`;
  });
  for (const card of $$(".card.pick")) {
    const toggle = () => {
      const i = Number(card.dataset.pick);
      if (!state.selected.delete(i)) state.selected.add(i);
      render();
    };
    card.addEventListener("click", toggle);
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); toggle(); }
    });
  }
}

function renderCentre(f, current) {
  const centre = $("#centre");
  if (f.phase === "showdown") {
    centre.innerHTML = showdownHtml(f);
    if (current) announce(f);
    return;
  }
  const now = STAGES.indexOf(currentStage(f));
  const lances = STAGES.map((stage, i) => {
    const pot = stage === "juego" ? f.pots.juego ?? f.pots.punto : f.pots[stage];
    const cls = i === now ? "now" : i < now ? "done" : "";
    return `<div class="lance ${cls}"><span>${stageLabel(f, stage)}</span><span class="pot">${pot ? `+${pot}` : ""}</span></div>`;
  }).join("");
  if (current) announce(f);

  let bet = "";
  if (f.bet) {
    const by = esc(shortName(f.bet.bettor));
    bet = f.bet.ordago
      ? `<div class="bet"><strong>Órdago</strong> from ${by}</div>`
      : `<div class="bet"><strong>${f.bet.stake}</strong> stones on the table from ${by}
          · rejecting gives ${f.bet.standing}</div>`;
  }
  let status = "";
  if (f.turn !== null && current) {
    const who = f.turn === 0 && state.mode === "play" ? "Your turn" : `${esc(shortName(f.turn))} to act`;
    status = `<div>${who}</div>`;
  }
  centre.innerHTML = `<div class="lances">${lances}</div>${bet}${status}`;
}

// The moves of the lance being shown, for the speech bubbles. Discards are logged
// in the mus lance, but they and the talk of mus are told apart.
function sayings(log, view) {
  const stage = stageOf(view);
  const discarding = view.phase === "discard";
  let start = log.length;
  while (start > 0 && log[start - 1].lance === stage && (log[start - 1].kind === "discard") === discarding) start--;
  return log.slice(start);
}

function currentStage(f) {
  return f.lance === "punto" ? "juego" : stageOf(f);
}

function stageLabel(f, stage = currentStage(f)) {
  if (stage === "mus" && f.phase === "discard") return "discard";
  if (stage === "juego" && (f.lance === "punto" || (f.declared.juego && !f.declared.juego.some(Boolean)))) {
    return "punto";
  }
  return stage;
}

// A banner across the table each time the lance changes, so it is not missed.
function announce(f) {
  const label = f.phase !== "showdown" ? stageLabel(f) : f.winner !== null ? winnerText(f) : "Showdown";
  const key = `${f.hand}|${label}`;
  if (key === state.announced) return;
  state.announced = key;
  state.announcedAt = performance.now();
  state.announcedFor = ANNOUNCE_MS / state.speed;
  const banner = $("#announce");
  banner.innerHTML = `<small>Hand ${f.hand + 1}</small><strong>${esc(label)}</strong>`;
  banner.style.animationDuration = `${state.announcedFor}ms`;
  banner.classList.remove("show");
  void banner.offsetWidth; // restarts the animation
  banner.classList.add("show");
}

function winnerText(f) {
  if (state.mode === "play") return f.winner === 0 ? "You win!" : "You lose";
  return `Pair ${f.winner} wins`;
}

function showdownHtml(f) {
  // Awards come one per pot and bonus; they are added up per lance and pair.
  const totals = new Map();
  for (const award of f.awards) {
    const key = `${award.lance}|${award.pair}`;
    totals.set(key, (totals.get(key) || 0) + award.stones);
  }
  const rows = [...totals].map(([key, stones]) => {
    const [lance, pair] = key.split("|");
    return `<tr><td><span class="dot" ${pairStyle(pair)}></span>${lance}</td><td>+${stones}</td></tr>`;
  }).join("");
  const scores = `${f.scores[0]} – ${f.scores[1]}`;
  const winner = f.winner !== null ? `<p class="winner">${winnerText(f)}</p>` : "";
  return `<div class="showdown">
    <h3>Hand ${f.hand + 1} scored</h3>
    <table>${rows || `<tr><td colspan="2">Nothing scored</td></tr>`}
      <tr class="total"><td>Score</td><td>${scores}</td></tr></table>
    ${winner}
  </div>`;
}

function renderScore(f) {
  const { config, seed } = state.game;
  const target = config.target;
  const pairs = [0, 1].map((pair) => `
    <div class="pair" ${pairStyle(pair)}>
      <span class="who"><span class="dot"></span>${esc(pairName(pair))}</span>
      <span class="stones">${f.scores[pair]}</span>
      <div class="track"><span style="width:${Math.min(100, (100 * f.scores[pair]) / target)}%"></span></div>
    </div>`).join("");
  $("#score").innerHTML = `
    <div class="meta">Hand ${f.hand + 1} · ${esc(config.kings)} · to ${target} · seed ${seed}</div>
    ${pairs}`;
}

// What each pair took in each hand played so far, up to the frame given,
// worked out from the score at each showdown.
function renderHands(upto) {
  const frames = state.game.frames;
  const rows = [];
  let before = [0, 0];
  for (let i = 0; i <= upto; i++) {
    const f = frames[i];
    if (f.phase !== "showdown") continue;
    const gains = [0, 1].map((pair) => f.scores[pair] - before[pair]);
    const best = gains[0] === gains[1] ? null : gains[0] > gains[1] ? 0 : 1;
    const cells = gains.map((g, pair) =>
      `<td class="${pair === best ? "best" : ""}" ${pairStyle(pair)}>${g ? `+${g}` : "–"}</td>`).join("");
    const latest = i === upto ? ' class="latest"' : "";
    rows.push(`<tr${latest}><th scope="row">${f.hand + 1}</th>${cells}<td class="sum">${f.scores[0]} – ${f.scores[1]}</td></tr>`);
    before = f.scores;
  }
  $("#hands").hidden = rows.length === 0;
  const dot = (pair) => `<span class="dot" ${pairStyle(pair)}></span>`;
  const short = (pair) => (state.mode === "play" ? (pair === 0 ? "Us" : "Them") : `Pair ${pair}`);
  $("#hands-table").innerHTML = `<thead><tr><th>Hand</th><th>${dot(0)}${short(0)}</th>
    <th>${dot(1)}${short(1)}</th><th class="sum">Score</th></tr></thead><tbody>${rows.join("")}</tbody>`;
  const box = $(".hands");
  box.scrollTop = box.scrollHeight;
}

function renderLog(f) {
  const items = [];
  let stage = null;
  f.log.forEach((move, i) => {
    if (move.lance !== stage) {
      stage = move.lance;
      items.push(`<li class="stage">${stage}</li>`);
    }
    const latest = i === f.log.length - 1 && f.last ? " latest" : "";
    items.push(`<li class="${latest}" ${pairStyle(pairOf(move.seat))}>
      <span class="who">${esc(shortName(move.seat))}</span><span>${esc(move.text)}</span></li>`);
  });
  const log = $("#log");
  log.innerHTML = items.join("") || `<li class="stage">Dealt; mano is ${esc(shortName(f.mano))}</li>`;
  log.scrollTop = log.scrollHeight;
}

// Controls

function renderControls() {
  const controls = $("#controls");
  if (!state.game) {
    controls.innerHTML = "";
    return;
  }
  if (state.mode === "play") {
    renderPlayControls(controls);
  } else {
    renderTimeline(controls);
  }
}

function speedSelect() {
  const options = [0.5, 1, 2, 4].map((s) =>
    `<option value="${s}" ${s === state.speed ? "selected" : ""}>${s}×</option>`).join("");
  return `<label class="group speed">Speed <select data-speed>${options}</select></label>`;
}

function renderTimeline(controls) {
  const frames = state.game.frames;
  const f = frame();
  // The controls are built once per game; afterwards only their values change,
  // so that the slider is not replaced while it is being dragged.
  if (!$("[data-scrub]", controls)) {
    controls.innerHTML = `
      <div class="group">
        <button data-go="hand-back" title="Previous hand (Page Up)">⏮</button>
        <button data-go="back" title="Previous move (←)">◀</button>
        <button data-go="play" class="primary" title="Play or pause (Space)">▶ Play</button>
        <button data-go="forward" title="Next move (→)">▶|</button>
        <button data-go="hand-forward" title="Next hand (Page Down)">⏭</button>
      </div>
      <input type="range" min="0" value="0" data-scrub aria-label="Move">
      <span class="status" data-status></span>
      ${speedSelect()}
      <span class="sep"></span>
      <button data-download>Download record</button>`;
  }
  const scrub = $("[data-scrub]", controls);
  scrub.max = frames.length - 1;
  scrub.value = state.index;
  $("[data-go=play]", controls).textContent = state.playing ? "⏸ Pause" : "▶ Play";
  const moves = frames.filter((x, i) => i <= state.index && x.last).length;
  const total = frames.filter((x) => x.last).length;
  $("[data-status]", controls).textContent = `Hand ${f.hand + 1} · move ${moves} of ${total}`;
}

function isMyTurn() {
  return state.mode === "play" && state.game && !state.busy && !state.hold
    && state.index === state.game.frames.length - 1 && state.legal.length > 0;
}

function renderPlayControls(controls) {
  const f = frame();
  const last = state.index === state.game.frames.length - 1;
  let html = "";
  if (state.hold) {
    html = `<button class="primary" data-continue autofocus>Next hand ▶</button>`;
  } else if (!last || state.busy) {
    html = `<span class="status">The others are playing…</span>
      <button data-skip>Skip ahead</button>`;
  } else if (isMyTurn()) {
    html = actionButtons(f);
  } else if (f.winner !== null) {
    html = `<button class="primary" data-review>Review with every hand face up</button>
      <button data-download>Download record</button>
      <button data-again>New game</button>`;
  }
  controls.innerHTML = `${html}<span class="sep"></span>${speedSelect()}`;
}

function actionButtons(f) {
  const kinds = new Set(state.legal.map((a) => a.action));
  if (kinds.has("discard")) {
    const n = state.selected.size;
    return `<span class="status">Pick the cards to throw away</span>
      <button class="primary" data-discard ${n ? "" : "disabled"}>Discard ${n || ""}</button>`;
  }
  // The answers look alike; a bet is coloured like the bubble it puts on the table.
  const buttons = [];
  for (const kind of ["mus", "no mus", "paso", "quiero", "no quiero"]) {
    if (kinds.has(kind)) {
      buttons.push(`<button data-act="${kind}">${kind[0].toUpperCase()}${kind.slice(1)}</button>`);
    }
  }
  const stones = state.legal.filter((a) => a.action === "envido").map((a) => a.stones);
  if (stones.length) {
    const min = Math.min(...stones);
    const max = Math.max(...stones);
    buttons.push(`<span class="stake" role="group" aria-label="${f.bet ? "Raise" : "Envido"}">
      <button data-step="-1" aria-label="Fewer stones">−</button>
      <input type="number" data-stones min="${min}" max="${max}" value="${min}" aria-label="Stones">
      <button data-step="1" aria-label="More stones">+</button>
      <button class="bet" data-envido>${envidoLabel(f, min)}</button>
    </span>`);
  }
  if (kinds.has("ordago")) buttons.push(`<button class="ordago" data-act="ordago">Órdago</button>`);
  const lance = esc(stageLabel(f));
  return `<span class="status">Your move · <strong>${lance}</strong></span>
    <div class="actions">${buttons.join("")}</div>`;
}

function envidoLabel(f, stones) {
  if (!f.bet) return `Envido ${stones}`;
  return `Raise ${stones} <small>to ${f.bet.stake + stones}</small>`;
}

function setStake(stones) {
  const input = $("[data-stones]");
  const value = Math.max(Number(input.min), Math.min(Number(input.max), stones));
  if (Number.isFinite(value)) input.value = value;
  $("[data-envido]").innerHTML = envidoLabel(frame(), Number(input.value));
}

// Moving through a game

function stop() {
  clearTimeout(timer);
  timer = null;
  state.playing = false;
}

// Playing on, a frame that ends a lance or a hand is first shown as closing it.
function show(index, playing = false) {
  state.index = Math.max(0, Math.min(index, state.game.frames.length - 1));
  state.closing = playing && endsStage(state.index);
  render();
}

function endsStage(index) {
  const frames = state.game.frames;
  const f = frames[index];
  if (index === 0 || !f.last) return false;
  return f.phase === "showdown" || stageLabel(f) !== stageLabel(frames[index - 1]);
}

function open() {
  state.closing = false;
  if (atHeldShowdown()) {
    state.hold = true;
    render();
    return;
  }
  render();
  schedule(frame().phase === "showdown" ? SHOWDOWN_MS : STEP_MS);
}

// In play, the game stops at each showdown but the last until the person goes on.
function atHeldShowdown() {
  return state.mode === "play" && !state.closing && frame().phase === "showdown" && state.index < state.target;
}

// Back: to the deal of this hand, or of the one before if already there.
// Forward: to the showdown of this hand, or the next deal if already there.
function jumpHand(from, direction) {
  const frames = state.game.frames;
  if (direction < 0) {
    for (let i = from - 1; i > 0; i--) if (!frames[i].last) return i;
    return 0;
  }
  if (frames[from].phase === "showdown") return from + 1;
  let i = from;
  while (i < frames.length - 1 && frames[i].phase !== "showdown") i++;
  return i;
}

// The next step waits for a lance banner still showing.
function schedule(ms) {
  const banner = state.announcedFor - (performance.now() - state.announcedAt);
  timer = setTimeout(tick, Math.max(ms / state.speed, banner));
}

function tick() {
  const frames = state.game.frames;
  if (state.mode !== "play") {
    // The last frame, a showdown, is closed and opened like any other.
    if (state.playing && state.closing) {
      open();
      return;
    }
    if (!state.playing || state.index >= frames.length - 1) {
      stop();
      render();
      return;
    }
    show(state.index + 1, true);
    const wait = frame().phase === "showdown" && !state.closing ? SHOWDOWN_MS : STEP_MS;
    schedule(wait);
    return;
  }
  if (state.closing) {
    open();
    return;
  }
  if (state.hold || state.index >= state.target) {
    render();
    return;
  }
  show(state.index + 1, true);
  if (atHeldShowdown()) {
    state.hold = true;
    render();
    return;
  }
  schedule(STEP_MS);
}

// Explanation mode: what a chosen agent would do at the decision shown, and why

const explained = new Map(); // by position and agent: the explanation, or a promise of it

function cardText(card) {
  return FIGURES[card.number] || (card.number === 1 ? "A" : String(card.number));
}

function handText(cards) {
  return [...cards].sort((a, b) => b.number - a.number).map(cardText).join(" ");
}

function number(value) {
  if (value === null || value === undefined) return "";
  if (Number.isInteger(value)) return String(value);
  return Math.abs(value) < 1 ? value.toFixed(3) : value.toFixed(2);
}

// The request that explains the frame shown, and the key it is kept under.
function explainRequest(agent) {
  const attribution = $("#explain-method").value;
  const f = frame();
  if (!f || f.turn === null || f.phase === "showdown") return { why: "No one is to act here." };
  const game = state.game;
  if (state.mode === "play") {
    if (!isMyTurn()) return { why: "While playing, only your own turns are explained." };
    return {
      key: `play|${game.id}|${game.frames.length}|${agent}|${attribution}`,
      body: { agent, attribution, game: game.id },
    };
  }
  return {
    key: `${state.mode}|${game.seed}|${f.moves}|${agent}|${attribution}`,
    body: { agent, attribution, record: game.record, moves: f.moves },
  };
}

function renderExplain() {
  const box = $("#explanation");
  const agent = $("#explain-agent").value;
  if (!agent) {
    box.innerHTML = `<p class="hint">Choose an agent to see what it would do at each decision, and why.</p>`;
    return;
  }
  if (!state.game) {
    box.innerHTML = `<p class="hint">Start or open a game.</p>`;
    return;
  }
  const request = explainRequest(agent);
  if (!request.key) {
    box.innerHTML = `<p class="hint">${esc(request.why)}</p>`;
    return;
  }
  const known = explained.get(request.key);
  if (known && !(known instanceof Promise)) {
    box.innerHTML = known.error ? `<p class="hint">${esc(known.error)}</p>` : explanationHtml(known);
    return;
  }
  box.innerHTML = `<p class="hint">${esc(agent)} is thinking…</p>`;
  if (known) return;
  const asked = api("/api/explain", request.body)
    .catch((error) => ({ error: String(error.message || error) }))
    .then((answer) => {
      explained.set(request.key, answer);
      // Drawn only if the page still shows the position it was asked about.
      if (explainRequest($("#explain-agent").value).key === request.key) renderExplain();
    });
  explained.set(request.key, asked);
}

function explanationHtml(x) {
  const f = frame();
  const who = state.mode === "play" ? "" : ` for ${esc(seatName(x.seat))}`;
  // In a told game, what was actually played next.
  const next = state.mode === "play" ? null : state.game.frames[state.index + 1];
  const played = next && next.last && next.last.seat === x.seat && next.moves === f.moves + 1
    ? next.last.text : null;
  const differs = played !== null && played !== x.action.text;
  const actual = played === null ? ""
    : `<span class="actual ${differs ? "differs" : ""}">Played: ${esc(played)}</span>`;
  return `
    <div class="suggest" ${pairStyle(pairOf(x.seat))}>
      <span class="dot"></span><span>${esc(x.agent)} would play</span>
      <strong>${esc(x.action.text)}</strong><span class="muted">${who}</span>${actual}
    </div>
    <p class="summary">${esc(x.summary)}</p>
    <div class="explain-grid">
      ${optionsHtml(x)}${factorsHtml(x)}${counterfactualsHtml(x)}${worldsHtml(x)}
    </div>`;
}

function optionsHtml(x) {
  if (!x.options.length) return "";
  const names = [...new Set(x.options.flatMap((o) => Object.keys(o.scores)))];
  const first = names[0];
  const cell = (name, value) =>
    name === "probability" ? `${(100 * value).toFixed(1)}%` : number(value);
  const rows = [...x.options]
    .sort((a, b) => (b.scores[first] ?? 0) - (a.scores[first] ?? 0))
    .map((o) => `<tr class="${o.text === x.action.text ? "chosen" : ""}"><th scope="row">${esc(o.text)}</th>
      ${names.map((n) => `<td>${cell(n, o.scores[n])}</td>`).join("")}</tr>`)
    .join("");
  return `<section><h3>What it weighed</h3><table class="xtable"><thead><tr><th>Action</th>
    ${names.map((n) => `<th>${esc(n)}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></section>`;
}

function factorsHtml(x) {
  if (!x.factors.length) return "";
  if (!x.factors.some((f) => f.weight !== null)) {
    const rows = x.factors.map((f) => `<tr><th scope="row">${esc(f.name)}</th><td>${number(f.value)}</td>
      <td>${f.threshold === null ? "" : `against ${number(f.threshold)}`}</td></tr>`).join("");
    return `<section><h3>What it compared</h3><table class="xtable"><tbody>${rows}</tbody></table></section>`;
  }
  const most = Math.max(...x.factors.map((f) => Math.abs(f.weight || 0)), 1e-9);
  const rows = x.factors.map((f) => {
    const w = f.weight || 0;
    const width = (50 * Math.abs(w)) / most;
    const bar = w >= 0
      ? `<span class="xbar pos" style="left:50%;width:${width}%"></span>`
      : `<span class="xbar neg" style="left:${50 - width}%;width:${width}%"></span>`;
    return `<tr><th scope="row">${esc(f.name)}</th><td>${number(f.value)}</td>
      <td class="barcell"><span class="axis"></span>${bar}</td><td>${w >= 0 ? "+" : ""}${w.toFixed(2)}</td></tr>`;
  }).join("");
  const method = x.attribution === "shapley" ? "Shapley values" : "integrated gradients";
  return `<section><h3>What moved it <span class="muted">(${method} of the log-odds; + towards the move)</span></h3>
    <table class="xtable"><tbody>${rows}</tbody></table></section>`;
}

function counterfactualsHtml(x) {
  if (!x.counterfactuals.length) return "";
  const turning = x.counterfactuals.filter((c) => c.action.text !== x.action.text);
  const items = turning.length
    ? turning.map((c) => `<li><strong>${esc(c.into)}</strong> for ${esc(c.out)} → ${esc(c.action.text)}
        <span class="muted">(${(100 * c.chance).toFixed(0)}% for ${esc(x.action.text)})</span></li>`).join("")
    : `<li class="muted">No single card swap changes its mind.</li>`;
  return `<section><h3>If one card were different</h3><ul class="swaps">${items}</ul>
    <p class="muted small">${x.counterfactuals.length} swaps tried.</p></section>`;
}

function worldsHtml(x) {
  if (!x.worlds.length) return "";
  const others = [0, 1, 2, 3].filter((seat) => seat !== x.seat);
  const head = others.map((seat) => `<th ${pairStyle(pairOf(seat))}>${esc(shortName(seat))}</th>`).join("");
  const rows = x.worlds.map((world) =>
    `<tr>${others.map((seat) => `<td>${esc(handText(world[seat]))}</td>`).join("")}</tr>`).join("");
  return `<section><h3>Hands it imagined the others held</h3>
    <table class="xtable"><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></section>`;
}

// Talking to the server

async function api(path, body) {
  const response = await fetch(path, {
    method: body === undefined ? "GET" : "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

function showError(error) {
  const el = $("#error");
  el.hidden = !error;
  el.textContent = error ? String(error.message || error) : "";
}

async function guarded(work) {
  showError(null);
  try {
    await work();
  } catch (error) {
    showError(error);
  }
}

function load(game, mode) {
  stop();
  state.mode = mode;
  state.game = game;
  state.index = 0;
  state.hold = false;
  state.announced = null;
  state.selected.clear();
  state.legal = game.legal || [];
  $("#controls").innerHTML = "";
  selectTab(mode);
  if (mode === "play") {
    state.target = game.frames.length - 1;
    render();
    schedule(STEP_MS);
  } else {
    render();
  }
}

async function send(action) {
  const game = state.game;
  state.busy = true;
  state.selected.clear();
  render();
  try {
    const data = await api(`/api/play/${game.id}`, { action, since: game.frames.length });
    game.frames.push(...data.frames);
    game.record = data.record;
    state.legal = data.legal;
    state.target = game.frames.length - 1;
  } finally {
    state.busy = false;
  }
  // The person's own move is shown at once; the agents' answers one by one.
  show(state.index + 1, true);
  if (atHeldShowdown()) {
    state.hold = true;
    render();
    return;
  }
  schedule(STEP_MS);
}

function download() {
  const { record, seed } = state.game;
  const blob = new Blob([JSON.stringify(record)], { type: "application/json" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `noaimus-${seed}.json`;
  link.click();
  URL.revokeObjectURL(link.href);
}

// Setup

function selectTab(mode) {
  document.body.dataset.mode = mode;
  for (const tab of $$(".tabs button")) {
    tab.setAttribute("aria-selected", String(tab.dataset.mode === mode));
  }
  for (const group of $$("#setup .fields")) {
    group.hidden = !group.dataset.for.split(" ").includes(mode);
  }
  // A watched game explains its moves by the network that plays it, until the person
  // chooses an agent to explain; elsewhere explanations are off until asked for.
  const explainer = $("#explain-agent");
  if (!explainer.dataset.chosen) {
    const wanted = mode === "watch" ? WATCHED_BY : "";
    const offered = [...explainer.options].some((o) => o.value === wanted);
    explainer.value = offered ? wanted : "";
    renderExplain();
  }
}

function formValues() {
  const form = $("#setup");
  const values = Object.fromEntries(new FormData(form));
  delete values.record;
  delete values.file;
  delete values.tournament;
  values.target = Number(values.target);
  values.seed = values.seed === "" ? null : Number(values.seed);
  return values;
}

async function start() {
  const values = formValues();
  if (state.mode === "play") {
    load(await api("/api/play", values), "play");
  } else if (state.mode === "watch") {
    const game = await api("/api/watch", values);
    load(game, "watch");
    state.playing = true;
    schedule(STEP_MS);
  }
}

async function setup() {
  document.body.insertAdjacentHTML("afterbegin", suitDefs());
  const { agents } = await api("/api/options");
  const defaults = { partner: "expert", opponents: "expert", first: WATCHED_BY, second: WATCHED_BY };
  for (const select of $$("select[data-agents]")) {
    select.innerHTML = agents.map((name) =>
      `<option ${name === defaults[select.name] ? "selected" : ""}>${esc(name)}</option>`).join("");
  }
  const explainer = $("#explain-agent");
  explainer.insertAdjacentHTML("beforeend", agents.map((name) => `<option>${esc(name)}</option>`).join(""));
  explainer.addEventListener("change", () => {
    explainer.dataset.chosen = "yes";
    renderExplain();
  });
  $("#explain-method").addEventListener("change", renderExplain);
  selectTab(state.mode);
  render();

  for (const tab of $$(".tabs button")) {
    tab.addEventListener("click", () => {
      stop();
      state.mode = tab.dataset.mode;
      state.game = null;
      state.hold = false;
      selectTab(state.mode);
      showError(null);
      render();
      if (state.mode === "dashboard") guarded(openDashboard);
      else {
        stopFollowing();
        if (location.hash) history.replaceState(null, "", location.pathname);
      }
    });
  }

  $("#setup").addEventListener("submit", (event) => {
    event.preventDefault();
    guarded(start);
  });

  $("input[name=record]").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (!file) return;
    guarded(async () => {
      let record;
      try {
        record = JSON.parse(await file.text());
      } catch {
        throw new Error("that file is not JSON");
      }
      load(await api("/api/replay", record), "replay");
    });
    event.target.value = "";
  });

  const controls = $("#controls");
  controls.addEventListener("click", (event) => {
    const button = event.target.closest("button");
    if (!button || button.disabled) return;
    const d = button.dataset;
    if (d.go) {
      const playing = state.playing;
      stop();
      if (d.go === "play") {
        if (!playing) {
          if (state.index >= state.game.frames.length - 1) state.index = 0;
          state.playing = true;
          tick();
          return;
        }
      } else if (d.go === "back") show(state.index - 1);
      else if (d.go === "forward") {
        if (state.closing) state.closing = false;
        else show(state.index + 1);
      }
      else if (d.go === "hand-back") show(jumpHand(state.index, -1));
      else if (d.go === "hand-forward") show(jumpHand(state.index, 1));
      render();
    } else if (d.download !== undefined) {
      download();
    } else if (d.continue !== undefined) {
      state.hold = false;
      tick();
    } else if (d.skip !== undefined) {
      clearTimeout(timer);
      // Up to the next showdown, or to the person's turn.
      let i = state.index;
      const frames = state.game.frames;
      while (i < state.target && frames[i + 1].phase !== "showdown") i++;
      if (i < state.target) {
        i++;
        state.hold = i < state.target;
      }
      show(i);
    } else if (d.act) {
      guarded(() => send({ action: d.act }));
    } else if (d.step) {
      setStake(Number($("[data-stones]", controls).value) + Number(d.step));
    } else if (d.envido !== undefined) {
      const input = $("[data-stones]", controls);
      const stones = Number(input.value);
      if (!(stones >= Number(input.min) && stones <= Number(input.max))) {
        showError(`Bet between ${input.min} and ${input.max} stones.`);
        return;
      }
      guarded(() => send({ action: "envido", stones }));
    } else if (d.discard !== undefined) {
      const hand = frame().hands[0];
      const cards = [...state.selected].map((i) => [hand[i].number, hand[i].suit]);
      guarded(() => send({ action: "discard", cards }));
    } else if (d.review !== undefined) {
      guarded(async () => load(await api("/api/replay", state.game.record), "replay"));
    } else if (d.again !== undefined) {
      guarded(start);
    }
  });
  controls.addEventListener("input", (event) => {
    if (event.target.matches("[data-scrub]")) {
      stop();
      show(Number(event.target.value));
    } else if (event.target.matches("[data-stones]")) {
      $("[data-envido]").innerHTML = envidoLabel(frame(), Number(event.target.value) || 0);
    }
  });
  controls.addEventListener("change", (event) => {
    if (event.target.matches("[data-speed]")) state.speed = Number(event.target.value);
  });

  document.addEventListener("keydown", (event) => {
    if (!state.game || state.mode === "play" || event.target.closest("input, select")) return;
    const keys = {
      ArrowLeft: "back", ArrowRight: "forward", " ": "play",
      PageUp: "hand-back", PageDown: "hand-forward",
    };
    const go = keys[event.key];
    if (!go) return;
    event.preventDefault();
    $(`[data-go="${go}"]`)?.click();
  });
}

// The address is read once every script of the page has run: dashboard.js comes
// after this one, and the agents may be loaded before it.
const loaded = new Promise((resolve) => {
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", resolve, { once: true });
  else resolve();
});
setup().then(() => loaded).then(() => guarded(openFromAddress)).catch(showError);
