# Roadmap

Milestones are in dependency order. Milestones 0 to 3 are done; the rest have not been started.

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

## 4. Optimization

- [ ] Parametrised heuristic agent
- [ ] Evolutionary and/or Bayesian tuning against a mixed opponent pool

## 5. Reinforcement learning

- [ ] Observation encoding for neural agents
- [ ] Self-play training loop
- [ ] At least one agent that beats the expert heuristic

## 6. Game-theoretic and search

- [ ] Determinised Monte Carlo agent
- [ ] Information-set MCTS agent
- [ ] CFR on an abstracted or single-hand version of the game

## 7. Analysis

- [ ] Full tournament across every strategy
- [ ] Written report: which strategies win, where, and why
- [ ] Sensitivity of the results to the rule variant

## Later, if worthwhile

- Señas as a communication channel between partners
- Mixed-pair experiments: how well each strategy plays with an unfamiliar partner

## Open decisions

These block or shape the milestones above. The reasoning behind each is in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md#open-decisions).

| Decision | Blocks |
| --- | --- |
| Engine performance approach | Milestone 5 |
| Whether to model señas | Nothing yet |
