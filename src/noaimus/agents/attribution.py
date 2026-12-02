"""How much each feature of the encoding moved a network's decision.

See "Explanations" in docs/STRATEGIES.md. Both methods say how the log-odds of
one action, log p / (1 - p), change from a baseline observation to the one seen,
and share that change among the features: their attributions add up to it.
Log-odds, unlike the probability, still move when a policy is all but sure.

The baseline is the typical observation unless another is given, so that what
every position shares, such as the rules, is credited with nothing.
"""

from dataclasses import replace
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch

from noaimus.agents.neural import Network
from noaimus.engine import NUMBERS, Card, Discard, Phase, Suit, rank
from noaimus.env import (
    FEATURES,
    Counterfactual,
    Observation,
    action_at,
    encode,
    legal_mask,
)

type Floats = npt.NDArray[np.float64]


# The typical observation, which `noaimus.runner.typical` computes.
TYPICAL = Path(__file__).parent / "data" / "typical.npy"


@cache
def typical() -> npt.NDArray[np.float32]:
    """The mean encoded observation, over every decision with a choice in 40
    games between tuned experts, with the default rules."""
    mean: npt.NDArray[np.float32] = np.load(TYPICAL)
    if mean.shape != (len(FEATURES),):
        raise ValueError(f"{TYPICAL} is for another encoding")
    return mean


# Probabilities are kept this far from 0 and 1, so that log-odds stay finite.
_EDGE = 1e-6


def log_odds(
    network: Network, features: torch.Tensor, mask: torch.Tensor, action: int
) -> torch.Tensor:
    """The log-odds of the action for each row of a batch of features."""
    log_probs, _ = network(features, mask.expand(len(features), -1))
    p = log_probs[:, action].exp().clamp(_EDGE, 1 - _EDGE)
    odds: torch.Tensor = torch.log(p) - torch.log1p(-p)
    return odds


def integrated_gradients(
    network: Network,
    features: npt.NDArray[np.float32],
    mask: npt.NDArray[np.bool_],
    action: int,
    *,
    baseline: npt.NDArray[np.float32] | None = None,
    steps: int = 64,
) -> Floats:
    """Each feature's share of the change in the action's log-odds.

    The gradient is averaged along the straight line from the baseline to the
    features, at the midpoints of `steps` equal parts, and multiplied by how far
    the feature moved. The shares add up to the change within the error of that
    average, which falls as `steps` grows.
    """
    seen = torch.from_numpy(features)
    start = torch.from_numpy(typical() if baseline is None else baseline)
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    path = (start + alphas[:, None] * (seen - start)).requires_grad_(True)
    legal = torch.from_numpy(mask)[None]
    odds = log_odds(network, path, legal, action)
    (gradients,) = torch.autograd.grad(odds.sum(), path)
    shares: Floats = ((seen - start) * gradients.mean(dim=0)).double().numpy()
    return shares


def shapley(
    network: Network,
    features: npt.NDArray[np.float32],
    mask: npt.NDArray[np.bool_],
    action: int,
    *,
    baseline: npt.NDArray[np.float32] | None = None,
    permutations: int = 16,
    seed: int = 0,
) -> Floats:
    """Each feature's Shapley value for the action's log-odds, sampled.

    In each of `permutations` random orders the features are switched from the
    baseline to their value one at a time, and each is credited with the change
    it makes. Every order shares out the whole change, so the values add up to
    it exactly; the order is drawn from `seed`.
    """
    rng = np.random.default_rng(seed)
    size = len(features)
    start = typical() if baseline is None else baseline
    legal = torch.from_numpy(mask)[None]
    values = np.zeros(size)
    # Only the features that differ from the baseline can change anything.
    moved = np.flatnonzero(features != start)
    for _ in range(permutations):
        order = rng.permutation(moved)
        steps = np.repeat(start[None], len(order) + 1, axis=0)
        for i, feature in enumerate(order):
            steps[i + 1 :, feature] = features[feature]
        with torch.no_grad():
            odds = log_odds(network, torch.from_numpy(steps), legal, action)
        values[order] += np.diff(odds.double().numpy())
    shares: Floats = values / permutations
    return shares


def counterfactuals(
    network: Network, observation: Observation, action: int
) -> tuple[Counterfactual, ...]:
    """What the network would do with each card of the hand swapped, one at a
    time, for a card of each other rank it might have held.

    The card put in is one the seat neither holds nor threw away this hand, of
    the first suit that has one. Swapping cards of the same rank changes
    nothing, so each rank in the hand is swapped once, for its first card.
    """
    kings = observation.kings
    hand = observation.hand
    seen = set(hand) | {card for cards in observation.discards for card in cards}
    # One number for each rank: the card of that number where there is one, so
    # that in 8 reyes a king is a rey rather than a 3.
    ranks: dict[int, int] = {}
    for number in NUMBERS:
        held = rank(Card(number, Suit.OROS), kings)
        if held == number or held not in ranks:
            ranks[held] = number
    swapped: list[tuple[Card, Card, Observation]] = []
    done: set[int] = set()
    for out in hand:
        held = rank(out, kings)
        if held in done:
            continue
        done.add(held)
        for other, number in ranks.items():
            if other == held:
                continue
            into = next((c for s in Suit if (c := Card(number, s)) not in seen), None)
            if into is None:
                continue
            cards = tuple(into if card == out else card for card in hand)
            legal = observation.legal_actions
            if observation.phase is Phase.DISCARD:
                legal = tuple(
                    Discard(frozenset(chosen))
                    for size in range(1, 5)
                    for chosen in combinations(cards, size)
                )
            changed = replace(observation, hand=cards, legal_actions=legal)
            swapped.append((out, into, changed))
    if not swapped:
        return ()
    features = torch.from_numpy(np.stack([encode(o) for _, _, o in swapped]))
    masks = torch.from_numpy(np.stack([legal_mask(o) for _, _, o in swapped]))
    with torch.no_grad():
        log_probs, _ = network(features, masks)
    chances = log_probs.exp().numpy()
    return tuple(
        Counterfactual(
            out,
            into,
            action_at(int(np.argmax(row)), changed),
            float(row[action]),
        )
        for (out, into, changed), row in zip(swapped, chances, strict=True)
    )
