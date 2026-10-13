# NoAIMus

***No hay mus.*** AI agents that play Spanish mus.

The name is a pun on *"no hay mus"*, the call that ends the card-swapping and starts the play — *hay* and *AI* sound the same in Spanish.

NoAIMus is a simulation environment for the Spanish card game **mus**, built to pit different playing strategies against each other and measure which ones play best.

> **Status: early development.** The rules engine is implemented and can simulate complete games; there are no agents yet. The documents below describe what the project will be; anything marked *open decision* has not been settled.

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

There are no agents to run yet, but the rules engine can be driven directly. This plays a game with random actions:

```python
import random

from noaimus.engine import Game, Phase

game = Game(seed=1)
while game.phase is not Phase.FINISHED:
    game.step(random.choice(game.legal_actions()))
print(f"pair {game.winner} wins {game.scores[0]}-{game.scores[1]}")
```

To set up a development environment, see [CONTRIBUTING.md](CONTRIBUTING.md#setup).

## License

[MIT](LICENSE).
