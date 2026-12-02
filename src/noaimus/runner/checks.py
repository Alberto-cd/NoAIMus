"""Whether a network's explanations can be trusted.

See "Checking the explanations" in docs/STRATEGIES.md. Every check is run on the
decisions a network makes in games against tuned experts, and compares feature
attributions (see `noaimus.agents.attribution`) over the features that differ
from the typical observation, the only ones an attribution can credit.

`python -m noaimus.runner.checks faithfulness|robustness|seeds` runs a check on
`ppo-v2`, or for `seeds` on it and the networks trained like it with other
seeds, prints what it found and saves it to `runs/explanations/`.
"""

import json
import random
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

from noaimus.agents import AGENTS, TUNED_EXPERT, ExpertAgent, Network, NeuralAgent
from noaimus.agents.attribution import (
    integrated_gradients,
    log_odds,
    shapley,
    typical,
)
from noaimus.engine import Card, Discard, GameConfig, Kings, Suit, rank
from noaimus.env import Agent, Environment, Observation, encode, legal_mask

type Floats = npt.NDArray[np.float64]
type Attribute = Callable[[Network, Observation, int], Floats]

# Where the checks keep what they found.
RESULTS = Path("runs") / "explanations"


def decisions(network: Network, games: int, seed: int = 0) -> list[Observation]:
    """The observations at which the network chose among several actions, in
    `games` games of one pair of it against tuned experts."""
    rng = random.Random(seed)
    seen: list[Observation] = []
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
            if seat % 2 == pair and len(observation.legal_actions) > 1:
                seen.append(observation)
            environment.step(agents[seat].act(observation))
    return seen


def chosen(network: Network, observation: Observation) -> int:
    """The action the network likes most, the one its explanations are about."""
    features = torch.from_numpy(encode(observation))[None]
    mask = torch.from_numpy(legal_mask(observation))[None]
    with torch.no_grad():
        log_probs, _ = network(features, mask)
    return int(log_probs[0].argmax())


def by_gradients(network: Network, observation: Observation, action: int) -> Floats:
    return integrated_gradients(
        network, encode(observation), legal_mask(observation), action
    )


def by_shapley(seed: int = 0) -> Attribute:
    def attribute(network: Network, observation: Observation, action: int) -> Floats:
        return shapley(
            network, encode(observation), legal_mask(observation), action, seed=seed
        )

    return attribute


def moved(observation: Observation) -> npt.NDArray[np.bool_]:
    """The features that differ from the typical observation."""
    differs: npt.NDArray[np.bool_] = encode(observation) != typical()
    return differs


def spearman(first: Floats, second: Floats) -> float:
    """The rank correlation of two attributions; 1 if both are constant."""
    if len(first) < 2:
        return 1.0
    ranks = [np.argsort(np.argsort(values)).astype(float) for values in (first, second)]
    if ranks[0].std() == 0 or ranks[1].std() == 0:
        return 1.0 if np.array_equal(first, second) else 0.0
    return float(np.corrcoef(ranks[0], ranks[1])[0, 1])


def top_overlap(first: Floats, second: Floats, k: int) -> float:
    """The share of the k features largest in size that two attributions share."""
    k = min(k, len(first))
    if k == 0:
        return 1.0
    tops = [set(np.argsort(-np.abs(values))[:k]) for values in (first, second)]
    return len(tops[0] & tops[1]) / k


def _summary(values: Sequence[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "low": float(np.percentile(array, 10)),
        "high": float(np.percentile(array, 90)),
        "count": len(array),
    }


def randomised(network: Network, seed: int, layers: str) -> Network:
    """The network with the weights of `layers`, "heads" or "all", drawn anew."""
    fresh = Network.initial(
        seed, network.hidden, network.bets, separate=network.separate
    )
    if layers == "heads":
        state = network.state_dict()
        for name, value in fresh.state_dict().items():
            if name.startswith(("policy.", "value.")):
                state[name] = value
        fresh.load_state_dict(state)
    return fresh


def faithfulness(
    network: Network, observations: Sequence[Observation], seed: int = 0
) -> dict[str, Any]:
    """Two tests of whether the attributions follow the network.

    Randomisation: attributions for the network with its weights drawn anew,
    its heads only or all of them, should be unlike its own; the rank
    correlation of the two is reported. Deletion: setting the k features with
    the largest attributions to their typical value should move the log-odds of
    the action more than setting k features at random among those that moved.
    """
    rng = np.random.default_rng(seed)
    base = typical()
    heads, everything = (
        randomised(network, seed, layers) for layers in ("heads", "all")
    )
    found: dict[str, Any] = {"decisions": len(observations)}
    for method, attribute in (
        ("integrated gradients", by_gradients),
        ("shapley", by_shapley()),
    ):
        same_heads, same_all = [], []
        deleted: dict[int, tuple[list[float], list[float]]] = {
            k: ([], []) for k in (1, 3, 5)
        }
        for observation in observations:
            action = chosen(network, observation)
            features = encode(observation)
            mask = legal_mask(observation)
            changed = moved(observation)
            if changed.sum() < 2:
                continue
            own = attribute(network, observation, action)
            same_heads.append(
                spearman(own[changed], attribute(heads, observation, action)[changed])
            )
            same_all.append(
                spearman(
                    own[changed], attribute(everything, observation, action)[changed]
                )
            )
            odds = _odds(network, features[None], mask, action)[0]
            indices = np.flatnonzero(changed)
            ordered = indices[np.argsort(-np.abs(own[indices]))]
            for k, (top, chance) in deleted.items():
                if k > len(indices):
                    continue
                cut = features.copy()
                cut[ordered[:k]] = base[ordered[:k]]
                drawn = features.copy()
                picked = rng.choice(indices, k, replace=False)
                drawn[picked] = base[picked]
                after = _odds(network, np.stack([cut, drawn]), mask, action)
                top.append(abs(float(odds - after[0])))
                chance.append(abs(float(odds - after[1])))
        found[method] = {
            "rank correlation with heads randomised": _summary(same_heads),
            "rank correlation with all randomised": _summary(same_all),
            "change in log-odds deleting the top features": {
                str(k): _summary(top) for k, (top, _) in deleted.items()
            },
            "change in log-odds deleting random features": {
                str(k): _summary(chance) for k, (_, chance) in deleted.items()
            },
        }
    return found


def _odds(
    network: Network,
    features: npt.NDArray[np.float32],
    mask: npt.NDArray[np.bool_],
    action: int,
) -> Floats:
    with torch.no_grad():
        values = log_odds(
            network, torch.from_numpy(features), torch.from_numpy(mask)[None], action
        )
    result: Floats = values.double().numpy()
    return result


def recoloured(observation: Observation, shift: int) -> Observation:
    """The observation with every suit moved round by `shift`."""
    suits = list(Suit)

    def moved_card(card: Card) -> Card:
        return Card(card.number, suits[(suits.index(card.suit) + shift) % 4])

    hand = tuple(moved_card(card) for card in observation.hand)
    discards = tuple(
        frozenset(moved_card(card) for card in cards) for cards in observation.discards
    )
    legal = tuple(
        Discard(frozenset(moved_card(c) for c in a.cards))
        if isinstance(a, Discard)
        else a
        for a in observation.legal_actions
    )
    return replace(observation, hand=hand, discards=discards, legal_actions=legal)


def equivalent(observation: Observation) -> Observation | None:
    """In 8 reyes, the observation with one king or as of the hand swapped for a
    card of the same rank and another number, a 3 for a rey or a 2 for an as,
    that the seat neither holds nor threw; None if there is no such swap."""
    if observation.kings is not Kings.EIGHT or observation.discards:
        return None
    partners = {12: 3, 3: 12, 1: 2, 2: 1}
    held = set(observation.hand)
    for card in observation.hand:
        if card.number not in partners:
            continue
        for suit in Suit:
            other = Card(partners[card.number], suit)
            if other in held:
                continue
            assert rank(other, observation.kings) == rank(card, observation.kings)
            hand = tuple(other if c == card else c for c in observation.hand)
            legal = tuple(
                Discard(frozenset(other if c == card else c for c in a.cards))
                if isinstance(a, Discard)
                else a
                for a in observation.legal_actions
            )
            return replace(observation, hand=hand, legal_actions=legal)
    return None


def robustness(network: Network, observations: Sequence[Observation]) -> dict[str, Any]:
    """Whether the attributions stay the same under changes that should not
    matter: the suits of the cards, a card swapped for one of the same rank in
    8 reyes, and the seed of the sampled Shapley values."""
    found: dict[str, Any] = {"decisions": len(observations)}
    for method, attribute in (
        ("integrated gradients", by_gradients),
        ("shapley", by_shapley()),
    ):
        suits, ranks = [], []
        for observation in observations:
            action = chosen(network, observation)
            own = attribute(network, observation, action)
            other = recoloured(observation, 1)
            suits.append(float(np.abs(own - attribute(network, other, action)).max()))
            swapped = equivalent(observation)
            if swapped is not None:
                ranks.append(
                    float(np.abs(own - attribute(network, swapped, action)).max())
                )
        found[method] = {
            "largest change with the suits moved": max(suits),
            "largest change with a card of the same rank": max(ranks, default=0.0),
            "decisions with a card of the same rank to swap": len(ranks),
        }
    agreement, overlap, methods = [], [], []
    for observation in observations:
        changed = moved(observation)
        if changed.sum() < 2:
            continue
        action = chosen(network, observation)
        first = by_shapley(0)(network, observation, action)[changed]
        second = by_shapley(1)(network, observation, action)[changed]
        agreement.append(spearman(first, second))
        overlap.append(top_overlap(first, second, 5))
        gradients = by_gradients(network, observation, action)[changed]
        methods.append(spearman(first, gradients))
    found["shapley, seed 0 against seed 1"] = {
        "rank correlation": _summary(agreement),
        "share of the top 5 in common": _summary(overlap),
    }
    found["shapley against integrated gradients"] = {
        "rank correlation": _summary(methods)
    }
    return found


def across_networks(
    networks: Sequence[Network], observations: Sequence[Observation]
) -> dict[str, Any]:
    """How alike the attributions of networks trained alike with other seeds
    are, for the same decisions and the action the first network chose."""
    found: dict[str, Any] = {"decisions": len(observations), "networks": len(networks)}
    for method, attribute in (
        ("integrated gradients", by_gradients),
        ("shapley", by_shapley()),
    ):
        agreement, overlap, same = [], [], []
        for observation in observations:
            changed = moved(observation)
            if changed.sum() < 2:
                continue
            action = chosen(networks[0], observation)
            first = attribute(networks[0], observation, action)[changed]
            for other in networks[1:]:
                same.append(float(chosen(other, observation) == action))
                values = attribute(other, observation, action)[changed]
                agreement.append(spearman(first, values))
                overlap.append(top_overlap(first, values, 5))
        found[method] = {
            "rank correlation": _summary(agreement),
            "share of the top 5 in common": _summary(overlap),
            "share of decisions where they choose alike": _summary(same),
        }
    return found


def _save(name: str, found: dict[str, Any]) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(found, indent=2, ensure_ascii=False) + "\n", "utf-8")
    print(json.dumps(found, indent=2, ensure_ascii=False))
    print(f"Saved to {path}.")


def main(argv: Sequence[str]) -> None:
    check = argv[0] if argv else "faithfulness"
    network = AGENTS["ppo-v2"](0)
    assert isinstance(network, NeuralAgent)
    seen = decisions(network.network, games=20)
    if check == "faithfulness":
        _save("faithfulness", faithfulness(network.network, seen))
    elif check == "robustness":
        _save("robustness", robustness(network.network, seen))
    elif check == "seeds":
        others = [Path("runs") / f"ppo-v2-seed{seed}-1000000.pt" for seed in (2, 3)]
        networks = [network.network, *(Network.load(path) for path in others)]
        _save("seeds", across_networks(networks, seen))
    else:
        raise SystemExit("the check is faithfulness, robustness or seeds")


if __name__ == "__main__":
    main(sys.argv[1:])
