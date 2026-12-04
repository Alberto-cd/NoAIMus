"""A policy and value network over the observation encoding, played as an agent.

See "Reinforcement learning" in docs/STRATEGIES.md.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import torch
from torch import nn

from noaimus.engine import Action
from noaimus.env import (
    ACTIONS,
    FEATURES,
    Agent,
    Explanation,
    Factor,
    Observation,
    Option,
    action_at,
    action_text,
    card_text,
    encode,
    legal_mask,
)

# The networks of the runs described in docs/STRATEGIES.md, by name.
NETWORKS = {
    version: Path(__file__).parent / "data" / f"ppo-{version}.pt"
    for version in ("v1", "v2", "v3")
}

# The bet sizes a network bets unless it is made with others, besides órdago.
BETS = (2, 5, 10)
# The hidden layers unless a network is made with others.
HIDDEN = (256, 256)
# What a masked-out action's logit is set to: low enough that its probability is
# zero, and finite, so that nothing turns into NaN.
_MASKED = -1e9


class Decision(NamedTuple):
    """One decision of an agent, as training needs it."""

    features: npt.NDArray[np.float32]
    mask: npt.NDArray[np.bool_]
    action: int
    # The log-probability the policy gave the action, and its value estimate.
    log_prob: float
    value: float


class Network(nn.Module):
    """A multilayer perceptron with a policy head and a value head.

    The hidden layers are rectified linear units. The policy head gives a logit
    for each of `ACTIONS`; the value head estimates what the rest of the game is
    worth to the seat that acts. The network plays only the bet sizes in `bets`,
    besides órdago. With `separate`, the value head has hidden layers of its own,
    of the same sizes, rather than sharing the policy's.
    """

    def __init__(
        self,
        hidden: Sequence[int] = HIDDEN,
        bets: Sequence[int] = BETS,
        *,
        separate: bool = False,
    ):
        super().__init__()
        if not hidden or min(hidden) < 1:
            raise ValueError("the network has at least one hidden layer")
        self.hidden = tuple(hidden)
        self.bets = tuple(sorted(bets))
        if any(size not in range(2, 41) for size in self.bets):
            raise ValueError("a bet is of 2 to 40 stones")
        self.separate = separate
        self.body = _body(self.hidden)
        self.value_body = _body(self.hidden) if separate else None
        width = self.hidden[-1]
        self.policy = nn.Linear(width, len(ACTIONS))
        self.value = nn.Linear(width, 1)
        # The policy starts near uniform over what it may play.
        nn.init.normal_(self.policy.weight, std=0.01 / width**0.5)
        nn.init.zeros_(self.policy.bias)
        allowed = [
            not name.startswith("envido ") or int(name.split()[1]) in self.bets
            for name in ACTIONS
        ]
        self.allowed: torch.Tensor
        self.register_buffer("allowed", torch.tensor(allowed), persistent=False)

    @classmethod
    def initial(
        cls,
        seed: int,
        hidden: Sequence[int] = HIDDEN,
        bets: Sequence[int] = BETS,
        *,
        separate: bool = False,
    ) -> "Network":
        """A new network, its weights drawn from `seed`."""
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            return cls(hidden, bets, separate=separate)

    def playable(self, mask: torch.Tensor) -> torch.Tensor:
        """The actions in a batch of legal masks that the network may play.

        If none of the legal actions is one the network plays, it may play any.
        """
        playable = mask & self.allowed
        return torch.where(playable.any(dim=1, keepdim=True), playable, mask)

    def forward(
        self, features: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """For a batch: the log-probability of every action, and the values."""
        last = self.body(features)
        logits = self.policy(last).masked_fill(~self.playable(mask), _MASKED)
        valued = last if self.value_body is None else self.value_body(features)
        return torch.log_softmax(logits, dim=1), self.value(valued)[:, 0]

    def save(self, path: Path) -> None:
        """Save the weights, with the names of the features and actions they
        were trained for, so a changed encoding cannot be loaded by mistake."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "hidden": list(self.hidden),
                "bets": list(self.bets),
                "separate": self.separate,
                "features": list(FEATURES),
                "actions": list(ACTIONS),
                "weights": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "Network":
        saved: dict[str, Any] = torch.load(path, weights_only=True)
        if tuple(saved["features"]) != FEATURES or tuple(saved["actions"]) != ACTIONS:
            raise ValueError(f"{path} was trained for another encoding")
        # Networks saved before the option had their value share the body.
        separate = bool(saved.get("separate", False))
        network = cls(saved["hidden"], saved["bets"], separate=separate)
        network.load_state_dict(saved["weights"])
        return network


def _body(hidden: Sequence[int]) -> nn.Sequential:
    layers: list[nn.Module] = []
    width = len(FEATURES)
    for size in hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        width = size
    return nn.Sequential(*layers)


class NeuralAgent(Agent):
    """Plays a network's policy, drawing each choice from its seed.

    With `greedy`, it plays the action the policy likes most instead. With
    `record`, it keeps every decision it draws in `decisions`, for training; a
    decision with only one legal action is played without being kept.

    Asked to explain, it gives the probability of every action it might have
    played and the features that moved the one it chose most, by integrated
    gradients from the typical observation, or by sampled Shapley values if
    `attribution` is "shapley".
    """

    def __init__(
        self,
        network: Network,
        seed: int = 0,
        *,
        greedy: bool = False,
        record: bool = False,
        attribution: str = "integrated gradients",
    ) -> None:
        if attribution not in ("integrated gradients", "shapley"):
            raise ValueError("attribution is 'integrated gradients' or 'shapley'")
        self.network = network
        self.greedy = greedy
        self.attribution = attribution
        self._rng = np.random.default_rng(seed)
        self.decisions: list[Decision] | None = [] if record else None

    def act(self, observation: Observation) -> Action:
        if len(observation.legal_actions) == 1:
            return observation.legal_actions[0]
        return action_at(self._decide(observation).action, observation)

    def _decide(self, observation: Observation) -> Decision:
        features = encode(observation)
        mask = legal_mask(observation)
        with torch.inference_mode():
            log_probs, values = self.network(
                torch.from_numpy(features)[None], torch.from_numpy(mask)[None]
            )
        chances = log_probs[0].numpy()
        if self.greedy:
            index = int(np.argmax(chances))
        else:
            # The first action whose share of the total passes a uniform draw:
            # never one of probability zero, whose share adds nothing.
            cumulative = np.cumsum(np.exp(chances.astype(np.float64)))
            drawn = self._rng.random() * cumulative[-1]
            index = int(np.searchsorted(cumulative, drawn, side="right"))
        decision = Decision(
            features, mask, index, float(chances[index]), float(values[0])
        )
        if self.decisions is not None:
            self.decisions.append(decision)
        return decision

    def explain(self, observation: Observation, top: int = 6) -> Explanation:
        """The policy's odds, and the `top` features that moved the choice most."""
        from noaimus.agents.attribution import (
            counterfactuals,
            integrated_gradients,
            shapley,
        )

        if len(observation.legal_actions) == 1:
            (only,) = observation.legal_actions
            return Explanation(only, "Plays the only legal action.")
        decision = self._decide(observation)
        action = action_at(decision.action, observation)
        with torch.inference_mode():
            log_probs, _ = self.network(
                torch.from_numpy(decision.features)[None],
                torch.from_numpy(decision.mask)[None],
            )
        chances = log_probs[0].exp().numpy()
        options = tuple(
            Option(action_at(int(i), observation), {"probability": float(chances[i])})
            for i in np.flatnonzero(chances > 1e-4)
        )
        attribute = integrated_gradients if self.attribution != "shapley" else shapley
        shares = attribute(
            self.network, decision.features, decision.mask, decision.action
        )
        strongest = np.argsort(-np.abs(shares))[:top]
        factors = tuple(
            Factor(FEATURES[i], float(decision.features[i]), weight=float(shares[i]))
            for i in strongest
            if shares[i] != 0
        )
        chance = float(chances[decision.action])
        named = [f"{f.name} ({f.weight:+.1f})" for f in factors[:3] if f.weight]
        because = f"; in log-odds, most moved by {', '.join(named)}" if named else ""
        summary = (
            f"Plays {action_text(action)}, which its policy gives a {chance:.0%} "
            f"chance{because}. The value it sees in the position is "
            f"{decision.value:+.2f}."
        )
        swaps = counterfactuals(self.network, observation, decision.action)
        # The swap that would most change its mind, if any would.
        turning = [c for c in swaps if c.action != action]
        if turning:
            most = min(turning, key=lambda c: c.chance)
            summary += (
                f" With {card_text(most.into)} in place of {card_text(most.out)}, "
                f"it would most likely play {action_text(most.action)}."
            )
        return Explanation(action, summary, factors, options, counterfactuals=swaps)
