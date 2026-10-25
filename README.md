# NoAIMus

***No hay mus.*** AI agents that play Spanish mus.

The name is a pun on *"no hay mus"*, the call that ends the card-swapping and starts the play — *hay* and *AI* sound the same in Spanish.

NoAIMus is a simulation environment for the Spanish card game **mus**, built to pit different playing strategies against each other and measure which ones play best.

> **Status: early development.** The rules engine, the agent interface and the rule-based baseline agents are implemented; a person can play against them from the terminal or the browser, and a tournament compares them with each other. A dashboard in the browser follows training runs as they go and compares them. Searches over many deals of the unseen cards, an information-set Monte Carlo tree search and a determinised Monte Carlo search, beat the expert with its parameters tuned by CMA-ES in about three games out of four. A policy found by counterfactual regret minimisation (CFR) for an abstraction of one hand beats those searches, and searches that model the others as that policy rank first of all, though the tuned expert beats them; the agents go round in a circle, and the one that comes nearest to beating them all is a CFR policy trained partly against the tuned expert. Nothing has been trained by reinforcement learning yet. The documents below describe what the project will be; anything marked *open decision* has not been settled.

## What this project is

Mus is a four-player partnership card game with hidden hands, four separate betting rounds per deal, and bluffing. That combination — imperfect information, a teammate whose cards you cannot see, and a bet (the *órdago*) that can end the whole game at once — makes it a hard and interesting testbed for decision-making algorithms.

NoAIMus has three parts:

1. **Environment** — a rules engine that simulates complete mus games, with the rule variant configurable.
2. **Strategies** — agents that play in the environment, from simple baselines to learned policies.
3. **Analysis** — tournaments and metrics that compare strategies against each other.

## Planned strategies

| Family | Examples | Needs training |
| --- | --- | --- |
| Rule-based baselines | Random agent, hand-crafted heuristics | No |
| Reinforcement learning | Self-play policy-gradient and value-based agents | Yes |
| Game-theoretic / search | CFR variants, Monte Carlo sampling, information-set MCTS | Some |
| Optimization | Evolutionary or Bayesian tuning of parametrised heuristics | Yes |

Where a strategy needs training, the repo will include the training code and the configuration used, so results can be reproduced.

## Rule variants

The environment supports the common variants through configuration:

| Option | Values | Default |
| --- | --- | --- |
| Kings | 8 reyes (3s count as kings, 2s as aces) or 4 reyes | 8 reyes |
| Game target | 30 or 40 stones | 40 |

See [docs/RULES.md](docs/RULES.md) for the full rules as the environment implements them.

## Documentation

| Document | Contents |
| --- | --- |
| [docs/RULES.md](docs/RULES.md) | The rules of mus as implemented: deck, phases, betting, scoring |
| [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md) | Environment design: observations, actions, rewards, configuration |
| [docs/STRATEGIES.md](docs/STRATEGIES.md) | Strategy families, training, and how strategies are compared |
| [ROADMAP.md](ROADMAP.md) | Milestones and open decisions |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute |

## Getting started

With [uv](https://docs.astral.sh/uv/) installed, play a game against the baseline agents, then look back at it with every hand face up:

```sh
uv run noaimus play --log game.json
uv run noaimus replay game.json
```

Watch two agents play each other, one decision at a time and with every hand face up. Enter moves on to the next decision:

```sh
uv run noaimus watch --agents expert hand-strength --seed 1
```

Or do all of this in the browser, on a table with the cards drawn. `serve` opens a page where you can play against agents, watch them play each other at the speed you choose, and step back and forth through a saved game:

```sh
uv run noaimus serve
```

Agents play each other through `play_game`. The seed fixes every deal:

```python
from noaimus.agents import HandStrengthAgent, RandomAgent
from noaimus.runner import play_game

agents = [HandStrengthAgent(), RandomAgent(1), HandStrengthAgent(), RandomAgent(2)]
record = play_game(agents, seed=1)
print(f"pair {record.winner} wins {record.scores[0]}-{record.scores[1]}")
```

Compare every agent with every other. The tables that come out are explained in [docs/STRATEGIES.md](docs/STRATEGIES.md#evaluation):

```sh
uv run noaimus tournament --seed 1 --save results.json
uv run noaimus report results.json
```

Tune a parametrised agent, logging the run as it goes: the hand-strength agent's thresholds with a (1+1) evolution strategy, or the expert's parameters with CMA-ES. The log holds every trial, checkpoint and evaluation; see [docs/STRATEGIES.md](docs/STRATEGIES.md#tuning):

```sh
uv run noaimus tune runs/hand-strength.jsonl --trials 100 --seed 1
uv run noaimus tune runs/expert.jsonl --method cma-es --generations 100 --seed 1
```

`noaimus serve` shows the runs and tournaments saved in `runs/` in its Dashboard tab: the ranking with its intervals, the head-to-head matrix as a heatmap, the stones won in each lance, and the evaluation of every checkpoint of a run.

To set up a development environment, see [CONTRIBUTING.md](CONTRIBUTING.md#setup).

## License

[MIT](LICENSE).
