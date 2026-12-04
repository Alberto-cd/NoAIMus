# Roadmap

Milestones are in dependency order. Milestones 0 to 9 are done; milestone 10 has not been started.

## Releases

Each release is cut from `develop` through a `release/<version>` branch and tagged on `main`, as described in [CONTRIBUTING.md](CONTRIBUTING.md). A release ships when its milestones meet their "done when" criteria. Fixes to a released version go out as patch releases (`0.x.y`).

| Version | Milestones | What it delivers | Status |
| --- | --- | --- | --- |
| 0.1.0 | 0 to 3 | Rules engine, baseline agents, terminal and browser play, replays, and the tournament harness | Released |
| 0.2.0 | 4 | Training and evaluation dashboard | Released |
| 0.3.0 | 5 | Tuned heuristic agent | Released |
| 0.4.0 | 6 | Search and game-theoretic agents | Released |
| 0.5.0 | 7 | Reinforcement learning agents | Released |
| 0.6.0 | 8 | Explanations in the browser app | Released |
| 1.0.0 | 9 | Full tournament and written analysis; agent interface and log format considered stable | Released |
| next minor | 10 | LAN multiplayer server | Not started |

Milestone 10 does not depend on milestones 4 to 9, so it takes whichever minor version is next when it is finished, and the versions after it shift up by one.

## 0. Foundations

- [x] Choose the language and framework: Python 3.12, with a custom agent interface
- [x] Set up the repository: version control, project layout, tests, linting
- [x] Choose a license: MIT

## 1. Rules engine

- [x] Deck, card ranks and values for 8 reyes and 4 reyes
- [x] Hand comparison for grande, chica, pares, juego and punto, including ties by position
- [x] Mus phase: discards, redeal, reshuffle when the stock runs out
- [x] Betting rounds: envido, raises, órdago, accept, reject
- [x] Scoring in lance order, with the game ending as soon as the target is reached
- [x] Seeded, reproducible deals
- [x] Tests covering each rule in [docs/RULES.md](docs/RULES.md)

**Done when:** complete games can be simulated from a seed and every rule has a test.

## 2. Environment and baselines

- [x] Agent interface: observations, legal actions, actions
- [x] Environment wrapper around the engine
- [x] Random, passive and hand-strength agents
- [x] Game log and replay
- [x] A way for a human to play against agents from the terminal
- [x] A browser app to play against agents, watch them and replay saved games

**Done when:** four agents can play a full game through the public interface and the game can be replayed from its log.

## 3. Evaluation harness

- [x] Tournament runner with duplicate deals and seat swapping
- [x] Metrics: win rate with confidence intervals, stone difference, per-lance breakdown
- [x] Head-to-head matrix and ratings
- [x] Expert heuristic agent as the reference opponent

**Done when:** one command produces a comparison table for all existing agents.

## 4. Training and evaluation dashboard

Shows how agents improve while they train and how they compare once evaluated, so a run can be followed as it goes and compared with earlier runs afterwards. The tuning and training in milestones 5 and 7 report through it.

- [x] Run log: a file that a training run appends to as it goes, with its config, seed, steps, metrics and checkpoints
- [x] Evaluation during training: every few checkpoints, a fixed tournament against the reference opponents, on the same duplicate deals so curves from different runs can be compared
- [x] Dashboard page in the browser app that opens run logs and saved tournaments
- [x] Training curves: win rate with its confidence band and stones per hand against each reference opponent, by step and by time
- [x] Neural agents: loss, policy entropy and the other training statistics
- [x] Tuning: fitness per generation or trial, and how each parameter moves
- [x] Self-play: rating of each checkpoint against earlier ones, and which agents are in the opponent pool over time
- [x] Evaluation: ranking with intervals, the head-to-head matrix as a heatmap and the per-lance breakdown, for any saved tournament
- [x] Way of playing over training: how often an agent cuts mus, bets, raises and goes órdago in each lance, so changes in style show next to changes in strength
- [x] Comparing runs: curves from several runs or seeds on the same chart
- [x] Live updates while a run is in progress
- [x] From any checkpoint, open a sample of its games in the replay viewer

**Done when:** a training run can be followed live in the browser app, and any saved run or tournament can be opened there and compared with others.

## 5. Optimization

- [x] Parametrised heuristic agent: the expert, with bluff frequencies by lance
- [x] Evolutionary tuning against a mixed opponent pool: a (1+1) evolution strategy and CMA-ES, scored by stones per hand or by matches won

**Done when:** a tuned agent beats the untuned expert, with the 95% interval of its win rate above 50%, on deals not used in tuning, and the run that found it can be repeated from its seed.

## 6. Game-theoretic and search

- [x] The rules engine in Rust, playing the same games as the Python engine, with cheap copies and hidden cards that can be dealt again
- [x] Determinised Monte Carlo agent, looking ahead for stones this hand or, as an option, for the game
- [x] Information-set MCTS agent
- [x] CFR on an abstracted single hand, with its exploitability shown in the dashboard

**Done when:** with a fixed time for each decision, the strongest search agent beats the tuned expert, with the 95% interval of its win rate above 50%, on deals not used to build it; the other search agents are ranked against it; and CFR's exploitability is shown falling as it trains.

The agents turned out to go round in a circle, so no one agent is strongest against all: at 0.1 s a decision, `ismcts-chance`, the strongest search before CFR, beats the tuned expert in 71.2% of games (67.0% to 75.1%), and so does every search that models the expert, while the searches that model CFR lose to it and rank first overall. See [Search agents ranked](docs/STRATEGIES.md#search-agents-ranked).

## 7. Reinforcement learning

- [x] Observation encoding for neural agents, with named features so attributions can be read by a human
- [x] Self-play training loop, with search agents in the opponent pool
- [x] At least one agent that beats the expert heuristic and the strongest search agent

`ppo-v2`, trained by self-play with PPO, beats `tuned-expert` in 59.0% of games (55.2% to 62.7%), `expert` in 55.2% (51.7% to 58.7%) and `determinised-cfr`, the first of the search ranking, in 59.5% (55.3% to 63.6%), on deals not used in training; it holds the CFR policies even and loses to the first network, `ppo-v1`. See [Self-play](docs/STRATEGIES.md#self-play).

## 8. Explainability

Shows why an agent makes each decision, so a human can learn to play mus from it. Explanations for neural agents are the priority.

- [x] Common explanation interface: each agent returns its decision together with an explanation
- [x] Heuristic agents: the rule that fired and the thresholds it compared against
- [x] Search agents: value and visit count per legal action, and the sampled hands behind them
- [x] Neural agents: feature attribution (integrated gradients, SHAP) over the observation encoding
- [x] Neural agents: counterfactuals, for example how the decision changes if one card is swapped
- [x] Neural agents: probes for concepts in the hidden layers, such as hand strength or the partner's likely hand
- [x] Faithfulness checks: explanations change when the weights are randomised, and removing the top-attributed features changes the decision
- [x] Robustness checks: explanations stay the same under changes that should not matter, such as changing card suits or swapping cards that are equivalent in 8 reyes (3 for a king, 2 for an ace)
- [x] Robustness checks: explanations agree across random seeds of the explanation method and across neural agents trained with different seeds (closely across seeds of the method; only in part across networks, as found in docs/STRATEGIES.md)
- [x] Explanation mode in the browser app: choose an agent and see its suggested move and explanation at every decision, while playing or replaying a game

**Done when:** for any agent the player chooses, the browser app explains each of its decisions, and the explanations for neural agents pass the faithfulness and robustness checks.

## 9. Analysis

- [x] Full tournament across every strategy
- [x] Written analysis: which strategies win, where, and why

`runs/everyone.json.gz` plays all 29 agents against every other on 200 deals from seed 7001. `ppo-v3`, `ppo-v2`'s recipe with `random` in its pool, tops it, winning 70% of its games, and no agent beats it with its whole interval above 50%. Which strategies win where, and why, is in [docs/STRATEGIES.md](docs/STRATEGIES.md); the case study of why `ppo-v2` loses to `random`, what its explanations show, and `ppo-v3`, trained to fix it, is [analysis/walkthrough.ipynb](analysis/walkthrough.ipynb).

The sensitivity of the results to the rule variant was left out of 1.0.0, and is under [Later, if worthwhile](#later-if-worthwhile).

## 10. LAN multiplayer server

Builds on the browser app from milestone 2 and does not depend on milestones 4 to 9, so it can be done at any point.

- [ ] Server that hosts tables on the local network
- [ ] Seats filled by any mix of humans and agents
- [ ] Lobby: create a table, join it, choose a seat and the agents for empty seats
- [ ] Hidden information enforced by the server: each client only receives its own observation
- [ ] Reconnecting after a dropped connection
- [ ] Every game saved in the existing log format, so it can be replayed

**Done when:** four people on different machines on the same network can play a game together, or with agents in the empty seats.

## Later, if worthwhile

- Señas as a communication channel between partners
- Mixed-pair experiments: how well each strategy plays with an unfamiliar partner
- Sensitivity of the results to the rule variant: the round-robin again with 4 reyes, or to 30 stones

## Open decisions

These block or shape the milestones above. The reasoning behind each is in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md#open-decisions).

| Decision | Blocks |
| --- | --- |
| Whether to model señas | Nothing yet |
