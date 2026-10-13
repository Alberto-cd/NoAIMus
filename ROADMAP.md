# Roadmap

Milestones are in dependency order. None has been started.

## 0. Foundations

- [ ] Choose the language and framework (see open decisions below)
- [ ] Set up the repository: version control, project layout, tests, linting
- [ ] Choose a license

## 1. Rules engine

- [ ] Deck, card ranks and values for 8 reyes and 4 reyes
- [ ] Hand comparison for grande, chica, pares, juego and punto, including ties by position
- [ ] Mus phase: discards, redeal, reshuffle when the stock runs out
- [ ] Betting rounds: envido, raises, órdago, accept, reject
- [ ] Scoring in lance order, with the game ending as soon as the target is reached
- [ ] Seeded, reproducible deals
- [ ] Tests covering each rule in [docs/RULES.md](docs/RULES.md)

**Done when:** complete games can be simulated from a seed and every rule has a test.

## 2. Environment and baselines

- [ ] Agent interface: observations, legal-action mask, actions
- [ ] Environment wrapper around the engine
- [ ] Random, passive and hand-strength agents
- [ ] Game log and replay
- [ ] A way for a human to play against agents from the terminal

**Done when:** four agents can play a full game through the public interface and the game can be replayed from its log.

## 3. Evaluation harness

- [ ] Tournament runner with duplicate deals and seat swapping
- [ ] Metrics: win rate with confidence intervals, stone difference, per-lance breakdown
- [ ] Head-to-head matrix and ratings
- [ ] Expert heuristic agent as the reference opponent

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
- A graphical interface for playing against the agents

## Open decisions

These block or shape the milestones above. The reasoning behind each is in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md#open-decisions).

| Decision | Blocks |
| --- | --- |
| Language and framework | Milestone 0 |
| License | Milestone 0 |
| Bet response order | Milestone 1 |
| Raise sizes | Milestone 2 |
| Observation encoding | Milestone 2 |
| Engine performance approach | Milestone 5 |
| Whether to model señas | Nothing yet |
