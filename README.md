# NoAIMus

***No hay mus.*** AI agents that play Spanish mus.

The name is a pun on *"no hay mus"*, the call that ends the card-swapping and starts the play — *hay* and *AI* sound the same in Spanish.

NoAIMus is a simulation environment for the Spanish card game **mus**, built to pit different playing strategies against each other and measure which ones play best.

> **Status.** The rules engine, the agent interface and agents of every planned kind are implemented: rule-based baselines, a hand-written expert tuned by CMA-ES, policies found by counterfactual regret minimisation (CFR), determinised Monte Carlo and information-set Monte Carlo tree searches, and neural networks trained by PPO self-play. A person can play against any of them in the terminal or the browser, and have any decision explained. Tournaments rank them; the strongest are the networks and the searches that model the others as a CFR policy, and the agents go round in a circle rather than one beating all. A dashboard in the browser follows training runs, ranks every agent in a round-robin of all of them, and shows whether the explanations can be trusted. Anything marked *open decision* in the documents below has not been settled.

## What this project is

Mus is a four-player partnership card game with hidden hands, four separate betting rounds per deal, and bluffing. That combination — imperfect information, a teammate whose cards you cannot see, and a bet (the *órdago*) that can end the whole game at once — makes it a hard and interesting testbed for decision-making algorithms.

NoAIMus has three parts:

1. **Environment** — a rules engine that simulates complete mus games, with the rule variant configurable.
2. **Strategies** — agents that play in the environment, from simple baselines to learned policies.
3. **Analysis** — tournaments and metrics that compare strategies against each other.

## Strategies

| Family | Examples | Needs training |
| --- | --- | --- |
| Rule-based baselines | Random agent, hand-crafted heuristics | No |
| Reinforcement learning | Self-play policy-gradient and value-based agents | Yes |
| Game-theoretic / search | CFR variants, Monte Carlo sampling, information-set MCTS | Some |
| Optimization | Evolutionary or Bayesian tuning of parametrised heuristics | Yes |

Where a strategy needs training, the repo includes the training code and the configuration used, and [docs/REPRODUCING.md](docs/REPRODUCING.md) gives the command behind every result.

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
| [docs/REPRODUCING.md](docs/REPRODUCING.md) | How to make every result again: the command, the time and how exactly it reproduces |
| [analysis/walkthrough.ipynb](analysis/walkthrough.ipynb) | A case study from end to end: why `ppo-v2` beats the experts yet loses to a random player, what its explanations show, whether they can be trusted, and `ppo-v3`, trained to fix it |
| [ROADMAP.md](ROADMAP.md) | Milestones and open decisions |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to contribute |

## Getting started

With [uv](https://docs.astral.sh/uv/) installed (the first run builds the Rust core, with the Rust pinned in `rust-toolchain.toml`; see [docs/REPRODUCING.md](docs/REPRODUCING.md#setting-up)), play a game against the baseline agents, then look back at it with every hand face up:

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

The notebook [analysis/walkthrough.ipynb](analysis/walkthrough.ipynb) goes through one case study from end to end: the data, how the networks were trained and evaluated, their explanations and the checks of them, and what they led to. It is saved with its results; to run it again, in a few minutes:

```sh
uv run --group notebook jupyter lab analysis/walkthrough.ipynb
```

To set up a development environment, see [CONTRIBUTING.md](CONTRIBUTING.md#setup).

## License

[MIT](LICENSE).
