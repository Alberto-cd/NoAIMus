"""Probes: what a network's hidden layers know, read by linear regression.

See "Probes" in docs/STRATEGIES.md. A concept, such as how strong the partner's
hand is, is read from the network's inputs and from each of its hidden layers by
ridge regression, fitted on the decisions of some games and scored on those of
others. A concept read better from a hidden layer than from the inputs is one
the network works out; the same layer of a network with its weights drawn anew
shows how much any such layer would make of the inputs.

`python -m noaimus.runner.probes` probes `ppo-v2` and saves what it found in
`runs/explanations/probes.json`.
"""

import json
import random
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from noaimus.agents import AGENTS, TUNED_EXPERT, ExpertAgent, Network, NeuralAgent
from noaimus.engine import Card, GameConfig, Lance, lance_key
from noaimus.env import Agent, Environment, Observation, encode
from noaimus.env.strength import strength

type Floats = npt.NDArray[np.float64]

RESULTS = Path("runs") / "explanations" / "probes.json"

# The concepts probed, each computed from the seat's observation and the four
# hands by seat, the hidden ones included.
_Concept = Callable[[Observation, tuple[tuple[Card, ...], ...]], float]


def _partner(
    observation: Observation, hands: tuple[tuple[Card, ...], ...]
) -> tuple[Card, ...]:
    return hands[(observation.seat + 2) % 4]


def _opponents(
    observation: Observation, hands: tuple[tuple[Card, ...], ...]
) -> list[tuple[Card, ...]]:
    return [hands[(observation.seat + offset) % 4] for offset in (1, 3)]


CONCEPTS: dict[str, _Concept] = {
    # Seen: a feature of the encoding, to show that a probe can read one.
    "own strength in grande": lambda o, h: strength(o.hand, Lance.GRANDE, o.kings),
    # Hidden: the partner's hand and the opponents'.
    "partner's strength in grande": lambda o, h: strength(
        _partner(o, h), Lance.GRANDE, o.kings
    ),
    "partner's strength in chica": lambda o, h: strength(
        _partner(o, h), Lance.CHICA, o.kings
    ),
    "partner has pares": lambda o, h: float(
        lance_key(Lance.PARES, _partner(o, h), o.kings) is not None
    ),
    "partner has juego": lambda o, h: float(
        lance_key(Lance.JUEGO, _partner(o, h), o.kings) is not None
    ),
    "best opponent's strength in grande": lambda o, h: max(
        strength(hand, Lance.GRANDE, o.kings) for hand in _opponents(o, h)
    ),
}


def probe_data(
    network: Network, games: int, seed: int = 0
) -> tuple[Floats, dict[str, Floats], npt.NDArray[np.int64]]:
    """The encoded observations at the network's decisions in `games` games of
    one pair of it against tuned experts, the value of every concept at each,
    and the game each came from."""
    rng = random.Random(seed)
    features: list[npt.NDArray[np.float32]] = []
    values: dict[str, list[float]] = {name: [] for name in CONCEPTS}
    played: list[int] = []
    for game in range(games):
        pair = game % 2
        agents: list[Agent] = [
            NeuralAgent(network, rng.randrange(2**32))
            if seat % 2 == pair
            else ExpertAgent(TUNED_EXPERT, rng.randrange(2**32))
            for seat in range(4)
        ]
        environment = Environment(GameConfig(), rng.randrange(2**32))
        while (seat := environment.current_player) is not None:
            observation = environment.observation()
            hands = tuple(environment.game.hands)
            # Mid-discard a hand is short of cards, and has no strength.
            whole = all(len(hand) == 4 for hand in hands)
            if seat % 2 == pair and len(observation.legal_actions) > 1 and whole:
                features.append(encode(observation))
                for name, concept in CONCEPTS.items():
                    values[name].append(concept(observation, hands))
                played.append(game)
            environment.step(agents[seat].act(observation))
    return (
        np.stack(features).astype(np.float64),
        {name: np.array(v) for name, v in values.items()},
        np.array(played),
    )


def layers(network: Network, features: Floats) -> dict[str, Floats]:
    """The inputs and the output of each hidden layer of the policy, by name."""
    found = {"inputs": features}
    activation = torch.from_numpy(features.astype(np.float32))
    body = list(network.body)
    with torch.no_grad():
        for i in range(0, len(body), 2):
            activation = body[i + 1](body[i](activation))
            found[f"hidden layer {i // 2 + 1}"] = activation.double().numpy()
    return found


# The strengths of the ridge penalty tried, the best chosen on the training games.
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


def _fit_and_score(
    inputs: Floats,
    target: Floats,
    fit: npt.NDArray[np.bool_],
    scored: npt.NDArray[np.bool_],
    alpha: float,
) -> float:
    """The R² on the `scored` rows of a ridge regression fitted on the `fit`
    rows, the inputs standardised by those."""
    mean, scale = inputs[fit].mean(axis=0), inputs[fit].std(axis=0)
    scale[scale == 0] = 1
    x = np.hstack([(inputs - mean) / scale, np.ones((len(inputs), 1))])
    penalty = alpha * np.eye(x.shape[1])
    penalty[-1, -1] = 0
    weights = np.linalg.solve(x[fit].T @ x[fit] + penalty, x[fit].T @ target[fit])
    truth = target[scored]
    residual = float(((truth - x[scored] @ weights) ** 2).sum())
    total = float(((truth - truth.mean()) ** 2).sum())
    return 1 - residual / total if total else 0.0


def ridge_score(
    inputs: Floats,
    target: Floats,
    train: npt.NDArray[np.bool_],
    folds: npt.NDArray[np.int64],
) -> float:
    """The R² on the rows outside `train` of a ridge regression fitted on those
    in it, its penalty the one of `ALPHAS` that does best when each of the
    training `folds` is held out in turn."""

    def held_out(alpha: float) -> float:
        return float(
            np.mean(
                [
                    _fit_and_score(
                        inputs,
                        target,
                        train & (folds != k),
                        train & (folds == k),
                        alpha,
                    )
                    for k in np.unique(folds[train])
                ]
            )
        )

    best = max(ALPHAS, key=held_out)
    return _fit_and_score(inputs, target, train, ~train, best)


def probe(network: Network, games: int = 200, seed: int = 0) -> dict[str, Any]:
    """The R² of every concept read from every layer, on the decisions of a
    quarter of the games, fitted on the rest."""
    features, values, played = probe_data(network, games, seed)
    # A quarter of the games is scored; the rest, in three folds, choose the
    # penalty and fit the probe.
    train = played % 4 != 0
    folds = played % 4
    trained = layers(network, features)
    fresh = Network.initial(
        seed + 1, network.hidden, network.bets, separate=network.separate
    )
    control = layers(fresh, features)
    found: dict[str, Any] = {
        "decisions": len(features),
        "games": games,
        "decisions scored": int((~train).sum()),
    }
    for name, target in values.items():
        scores = {
            layer: ridge_score(x, target, train, folds) for layer, x in trained.items()
        }
        for layer, x in control.items():
            if layer != "inputs":
                scores[f"{layer}, weights drawn anew"] = ridge_score(
                    x, target, train, folds
                )
        found[name] = scores
    return found


def main() -> None:
    agent = AGENTS["ppo-v2"](0)
    assert isinstance(agent, NeuralAgent)
    found = probe(agent.network)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(found, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found, indent=2, ensure_ascii=False))
    print(f"Saved to {RESULTS}.")


if __name__ == "__main__":
    main()
