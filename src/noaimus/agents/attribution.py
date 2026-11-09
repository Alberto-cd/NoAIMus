"""How much each feature of the encoding moved a network's decision.

See "Explanations" in docs/STRATEGIES.md. Both methods say how the log-odds of
one action, log p / (1 - p), change from a baseline observation to the one seen,
and share that change among the features: their attributions add up to it.
Log-odds, unlike the probability, still move when a policy is all but sure.

The baseline is the typical observation unless another is given, so that what
every position shares, such as the rules, is credited with nothing.
"""

import random
from functools import cache

import numpy as np
import numpy.typing as npt
import torch

from noaimus.agents.neural import Network
from noaimus.agents.tuned import TUNED_EXPERT
from noaimus.engine import GameConfig
from noaimus.env import Environment, encode

type Floats = npt.NDArray[np.float64]


@cache
def typical(games: int = 40) -> npt.NDArray[np.float32]:
    """The mean encoded observation, over every decision with a choice in
    `games` games between tuned experts, with the default rules."""
    from noaimus.agents.expert import ExpertAgent

    rng = random.Random(0)
    encoded = []
    for seed in range(games):
        agents = [ExpertAgent(TUNED_EXPERT, rng.randrange(2**32)) for _ in range(4)]
        environment = Environment(GameConfig(), seed)
        while (seat := environment.current_player) is not None:
            seen = environment.observation()
            if len(seen.legal_actions) > 1:
                encoded.append(encode(seen))
            environment.step(agents[seat].act(seen))
    mean: npt.NDArray[np.float32] = np.mean(encoded, axis=0, dtype=np.float32)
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
