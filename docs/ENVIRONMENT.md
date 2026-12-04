# Environment design

This document describes how the game in [RULES.md](RULES.md) becomes a simulation that agents can play. The engine, the agent interface, the baseline agents, the game runner, the tournament and the observation encoding are implemented; rewards and the framework adapters are a **proposal**, and the point under [Open decisions](#open-decisions) is still to be settled.

## Goals

- **Correct** — every game the environment produces is a legal game under RULES.md, and every legal game can be produced.
- **Reproducible** — a seed fully determines the deals, so any game can be replayed.
- **Agent-agnostic** — a heuristic, a search algorithm and a neural network all plug in through the same interface.
- **Fast** — training needs millions of hands, so simulating a hand must be cheap.

## What makes mus hard to model

- **Imperfect information.** A player sees 4 of the 16 cards in play.
- **A hidden teammate.** Partners share a reward but not their cards, so cooperation has to happen through the betting itself.
- **Four linked bets on one hand.** The same four cards are bet on four times; a bet in grande reveals information that matters in pares and juego.
- **Score-dependent play.** The right action depends on how close each pair is to the target. The órdago in particular is only understandable in the context of the game score, so a hand cannot be treated as an independent episode without losing something.
- **Four players, two teams.** Most theory for imperfect-information games covers two players; the team structure here weakens those guarantees.

## Layers

The project is written in Python. The engine is kept separate from any framework, so the choice of RL library does not leak into the rules.

Agents talk to the environment through the project's own interface, not through a third-party API. Adapters to PettingZoo (for RL libraries) and OpenSpiel (for its CFR and search implementations) will be added in the wrapper layer when a milestone needs them.

| Layer | Responsibility |
| --- | --- |
| Rules engine | Game state, legal actions, transitions, scoring. No dependencies on RL frameworks. |
| Rust core | The rules engine again, compiled, for search and training. See [Engine performance](#engine-performance). |
| Environment wrapper | Exposes the engine through the agent interface, encodes observations, and hosts the framework adapters. |
| Agents | Map an observation and a set of legal actions to an action. |
| Runner | Plays games and tournaments, logs results. |

## Episode structure

Three levels are available, and different uses want different ones:

| Level | Ends when | Suited to |
| --- | --- | --- |
| Hand | The four lances are scored | Fast experiments, heuristic tuning |
| Game | A pair reaches the target | Training and evaluation that respect score-dependent play |
| Match | A pair wins best-of-N games | Tournaments |

The engine works at the game level. A single hand can be simulated by starting from a given score, and the tournament plays matches: see [STRATEGIES.md](STRATEGIES.md#evaluation).

## Turn order

Agents act one at a time. Two points of the rules need to be made sequential:

- **Declarations** in pares and juego are forced by the cards, so the engine makes them automatically. They are events agents observe, not actions agents choose.
- **Responding to a bet.** In real play either opponent may answer. The engine asks the opponents in turn order, starting after the bettor: the first may accept, raise, or decline; if they decline, the second gets the same choice; the bet is rejected only if both decline. A single joint decision per pair would be simpler, but it would remove the partner-coordination problem.

## Observations

An observation is a structured, immutable object holding everything a player at the table would legitimately know. Neural agents read it as a vector: see [Encoding](#encoding).

| Item | Notes |
| --- | --- |
| Own hand | Four cards. Suits can be dropped, since they never matter. |
| Seat relative to the mano | Determines speaking order and ties. |
| Score of both pairs | And the game target. |
| Current phase | Mus, grande, chica, pares, juego or punto. |
| Mus history | How many cards each player discarded in each round, and who stopped the mus. Part of the hand's history. |
| Own discards | The cards this player threw away. |
| Declarations | Who declared pares and juego. |
| History | Every action in the current hand, in order, each with the lance it belongs to, including lances already closed. |
| Current stake | The amount on the table and the amount already accepted. |
| Legal actions | Every action the engine accepts now. |

Hidden: the other three hands, the stock, and other players' discards.

When a hand ends, every agent is told what the table saw: the four hands, the stones scored and the new score. The hands are left out if the game ended on a rejected bet, since they were never shown. Agents that model the other players use this; the rest ignore it.

## Actions

| Phase | Actions |
| --- | --- |
| Mus | `mus`, `no mus` |
| Discard | Any non-empty subset of the four cards — 15 options |
| Betting, no bet open | `paso`, `envido N`, `órdago` |
| Betting, bet open | `quiero`, `no quiero`, `envido N`, `órdago` |
| Betting, órdago open | `quiero`, `no quiero` |

`envido N` opens a bet of N stones, or raises the open bet by N, for any N from 2 up to what keeps the bet within the game target.

**Bet sizes are not restricted.** Every agent is offered every legal size, as a player at a real table is. An agent that finds the full range too hard to learn may limit itself to a few sizes, but that is its own choice and its own cost: all agents play the same game, and one that uses the whole range is not held back.

Illegal actions are never offered: the list of legal actions is authoritative, and submitting any other action is an error rather than a penalty.

## Encoding

`noaimus.env.encoding` turns an observation into a vector of 195 numbers for neural agents, and the legal actions into a mask over a fixed list of 60 actions. Every number and every action has a name, in `FEATURES` and `ACTIONS`, so that an attribution over the vector, or a policy over the actions, can be read by a human: `named(encode(observation))` gives the features that are not zero, by name.

The encoding is from the point of view of the seat that acts, and uses nothing but its observation. The other seats are named by where they sit from it: `next` speaks after it, then its `partner`, then `previous`. Every number is between 0 and 1: stones as a share of 40, cards of a rank as a share of 4, a move as a quarter, so a seat's moves in a lance count up to four.

| Group | Features |
| --- | --- |
| Rules | 8 reyes; a target of 40 |
| Seat | Its place from the mano: mano, second, third or postre |
| Score | Each pair's stones, ours first |
| Phase | Mus, discard, or the lance being bet |
| Hand | The cards of each rank; the points; par, medias or duples; juego |
| Strength | The hand's strength in each lance, as the hand-strength agent computes it |
| Thrown | The cards of each rank this seat threw away in the hand |
| Mus | Mus rounds played; each seat's cards discarded in the last round; who cut the mus |
| Declared | Whether each of the others has pares and juego, once declared |
| Lances | For each lance and each seat, its paso, envido, órdago, quiero and no quiero, and the stones it raised; and what the lance left in the pot |
| Bet | Whether a bet is open, its stake, what it is worth if rejected, and whether it is an órdago |

Cards are counted by rank, never by number or suit, so hands the rules cannot tell apart encode the same: in 8 reyes a 3 is counted as a king and a 2 as an as. The history of the hand is summed up as counts per seat and lance rather than kept in order; within a lance, the order can mostly be read back from the turn order, and a recurrent model can still be given the moves one at a time.

The actions are `mus`, `no mus`, the 15 discards, `paso`, `envido 2` to `envido 40`, `órdago`, `quiero` and `no quiero`. A discard is named by the places of the cards it throws in the hand sorted from the highest rank down, `ordered_hand`, so `discard 1` always throws the highest card. `action_index` and `action_at` turn an action into its index and back, and `legal_mask` marks the legal ones.

Once the strength tables are built, which takes a moment on first use, encoding an observation takes about 90 µs and its mask about 50 µs.

## Rewards

Both partners always receive the same reward. Candidate signals:

| Signal | Advantage | Drawback |
| --- | --- | --- |
| Game result (+1 / −1) | Exactly the real objective | Sparse; a game is many hands long |
| Stone difference per hand | Dense, low variance | Ignores the score, so it misjudges órdagos and end-game play |
| Change in estimated win probability | Dense and score-aware | Needs a win-probability model first |

The game result is the reference objective. Anything else is a training aid and should be validated against it.

## Configuration

| Parameter | Values | Default |
| --- | --- | --- |
| Kings | `8 reyes`, `4 reyes` | `8 reyes` |
| Game target | 30, 40 | 40 |
| Starting score | Any legal score | 0–0 |
| Starting mano | Seat, or random | Random |
| Seed | Integer | None (random) |

## Logging and replay

A game is recorded as its configuration, its seed and the sequence of actions taken, and saved as a JSON file. That is enough to replay it exactly, inspect an agent's decisions, and compare two agents on identical deals.

```sh
uv run noaimus play --log game.json   # play against agents from the terminal
uv run noaimus replay game.json       # show a saved game with every hand face up
uv run noaimus watch --seed 1         # watch agents play, one decision at a time
uv run noaimus serve                  # all of the above in the browser
```

## Web app

`noaimus serve` serves a page on `127.0.0.1` (port 8000 by default) and opens it in the browser. It has four modes:

| Mode | What it does |
| --- | --- |
| Play | The person plays seat 0 against agents, seeing only their own hand. The game stops at each showdown and on every one of the person's turns. |
| Watch | Two agents play each other with every hand face up. The game can be played automatically at a chosen speed, or stepped through a move or a hand at a time, in either direction. |
| Replay | A saved game record is shown the same way as a watched game. |
| Dashboard | Run logs, saved tournaments and the checks of the explanations, as charts and tables. See below. |

The server keeps the game; the page only draws it. A game is sent to the page as frames, each a snapshot of the table: one for each deal, one after each action, and one for each showdown, which shows the hands as they were scored. A watched or replayed game is sent whole. A game being played is sent as it goes, and the person's actions are checked against the legal actions on the server. In play mode, a frame holds no hand but the person's own until the table is shown them at a showdown. Any game played or watched can be downloaded as a game record.

### Explanation mode

Under the table and its controls, in Play, Watch and Replay, any agent can be chosen to explain the decision shown: what it would play there and why, as `agent.explain` gives it (see [Explanations](STRATEGIES.md#explanations)). Watch starts with `ppo-v1` in both pairs, explained by itself, so a watched game shows a network's reasons from the first move; elsewhere explanations are off until an agent is chosen, and once one is chosen it stays chosen across the modes. The page shows the move it suggests, its reasons in a sentence, and the numbers behind them: the actions it weighed with their probabilities or values, the quantities its rules compared or the features that moved a network most, the card swaps that would change a network's mind, and the hands a search imagined the others held. A network's attributions are by Shapley values unless integrated gradients are chosen beside the agent. In a game watched or replayed, every hand is face up, so any seat's decision is explained, and the move actually played is shown beside the suggestion. In a game being played, only the person's own turns are explained, so that no explanation gives away a card the person cannot see. The agent is built afresh for each decision, from the seed the seat would have had, and remembers nothing of earlier hands.

### Dashboard

The dashboard finds run logs (`.jsonl`), saved tournaments (`.json`) and the results of the checks of the explanations in the runs directory, `runs/` unless `serve --runs` names another, and in the directories below it. The server computes every number, with the same code as `noaimus report`, and the page draws them, in four sections:

| Section | Shows |
| --- | --- |
| Overview | Every agent of every saved tournament in one ranking, from one set of ratings fitted to all their matches together; `cfr-v2` is counted as `cfr`, the same policy. Choosing an agent opens its page: its rank, how it did against each opponent, and its training runs and tournaments |
| Training runs | The run logs, with their method and how they ended; a run opens on how strong it got |
| Tournaments | The saved tournaments, with their agents; a tournament file can also be opened from anywhere on disk |
| Explanations | Every check of the explanations with a verdict in words, and the numbers behind each below |

A tournament shows:

| View | Shows |
| --- | --- |
| Ranking | Each team's rating and win rate as a dot on its 95% interval, and its stones per hand |
| Head to head | How often each team beats each other one, as a heatmap from red (never) through grey (even) to blue (always) |
| Lances | The stones per hand each team wins or loses in each lance, as bars either side of zero |
| Way of playing | How often each team says mus, bets, goes órdago, bluffs and accepts |

A run log opens on a summary: how its last and best checkpoints did against the reference opponents together, and its hardest and easiest opponents. Below are how it improved, the training statistics that tell whether training was healthy, smoothed and explained, with the rest folded away, its settings, and the evaluation of any of its checkpoints. Every training chart can be drawn against the step or against the time spent training:

| Chart | Shows | For |
| --- | --- | --- |
| Win rate and stones per hand | From each evaluation, against all the reference opponents together, with the 95% interval, and against each | Every run that evaluates its checkpoints |
| Fitness of each trial | The fitness of every set of parameters tried, and which were kept | Tuning |
| How each parameter moves | Every value tried, and the best so far | Tuning |
| Training statistics | Each statistic the run logs, such as a loss or a policy entropy, as a chart of its own | Any run that logs them |
| Rating of each checkpoint | The ratings fitted to the games the checkpoints played against each other, with the 95% interval | Self-play |
| Opponent pool | Which agents and checkpoints were in the pool, and when | Self-play |
| How it plays over training | How often it cuts the mus, accepts and bluffs, and how often it bets, raises and goes órdago in each lance | Every run that evaluates its checkpoints |

Every chart has its values in a table under it. Clicking a point of a chart opens the evaluation of its checkpoint.

On the Explanations page, the results of the [checks of the explanations](STRATEGIES.md#checking-the-explanations) in `runs/explanations/` each get a verdict: passes, partly or fails, by the thresholds in `web/overview.py`. Below them, faithfulness, robustness and the comparison across networks trained with other seeds show each measure as a dot at its mean over the decisions, on a line from the 10th to the 90th percentile; the probes show how well each concept is read from the inputs and from each hidden layer, of the trained network and of one with its weights drawn at random.

- **Following a run.** While a run's log has no `end` record, the page checks it every few seconds and draws it again when it has changed, keeping the place on the page, the tables left open and the checkpoint chosen. Unless one was chosen, the latest evaluation is shown. A run that dies without logging how it ended looks the same as one still going, so the page says when the log last changed.
- **Comparing runs.** Other runs, or the same run with other seeds, can be drawn on the same charts as the one shown: their win rate and stones per hand against all the reference opponents or against one of them, and the training statistics they all log. A run keeps its colour while others are added or removed. Curves are only comparable between runs evaluated with the same settings and rules, and the page warns when they were not.
- **Replaying games.** An evaluation lists the games of its first deals against each opponent, both ways round. Any of them is played again from its seed, which gives the very game of the evaluation, and opens in Replay with every hand face up. Only a game the evaluation played can be asked for, and only if the checkpoint's agent can be built on this machine: a run's log is kept in git but most of its policies are not (see [Keeping runs](STRATEGIES.md#keeping-runs)), and the page says so when one is missing. The opponents of an evaluation only play the checkpoint, so an evaluation is shown from the checkpoint's side: its win rate and stones against all the opponents and against each, its lances and its way of playing, but no ranking. The address names the file shown and the runs compared with it, as `#dashboard/<file>?compare=<run>,<run>`, so a view can be bookmarked.

The app uses the standard library only: `http.server` on the Python side, and plain HTML, CSS and JavaScript with no build step on the page.

## Engine performance

Search and training play far more hands than a tournament, so the rules engine also exists in Rust, in `core/`, built as the extension module `noaimus._core`. `noaimus.core.FastGame` wraps it in the interface of the Python engine's `Game`, and plays the very same games: the core reimplements Python's Mersenne Twister and `shuffle`, so a seed deals the same cards, and the same actions lead to the same states. Tests play both engines side by side from random seeds, rules and starting scores, comparing the whole state after every action, the stock and the discard pile included.

The Python engine stays the specification: it is the one to read, and a rule changes there and in the core together. The environment, the runner and the browser app use it; search agents use the core.

Beyond `Game`'s interface, the core gives search what it needs: a copy of a game that costs almost nothing, and a way to deal the hidden cards differently, to try out one way they might lie. Code that needs speed works on `FastGame.raw` with actions as integer codes, since turning every legal action into a Python object costs more than the step itself.

Measured on one core of the development machine, playing uniformly random legal actions:

| | Actions per second | Hands per second | Copying a game |
| --- | --- | --- | --- |
| Python engine | 74,000 | 6,500 | 3,200 per second, with `deepcopy` |
| `FastGame`, from Python | 150,000 | 13,000 | |
| Core, with integer codes from Python | 720,000 | | 5.8 million per second |
| Core, from Rust | 1,500,000 | 130,000 | |

So a search agent should play its rollouts inside the core rather than step it from Python. The core therefore also holds what search needs to do so: a copy of the expert heuristic, checked to make the same decisions as `ExpertAgent` from the same parameters and seed, and worlds, which deal the cards a seat has not seen from what its observation shows; see [STRATEGIES.md](STRATEGIES.md#determinised-monte-carlo).

## Open decisions

| Decision | Options | Notes |
| --- | --- | --- |
| Señas | Not modelled, or an optional signalling channel between partners | Changes the game substantially; best treated as a later experiment. |
