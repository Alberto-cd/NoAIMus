"""Agents: map an observation and a set of legal actions to an action."""

from collections.abc import Callable, Mapping
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

from noaimus._core import RawPolicy
from noaimus.agents.baselines import (
    Distribution,
    HandStrengthAgent,
    PassiveAgent,
    RandomAgent,
    Thresholds,
    exponential,
    uniform,
)
from noaimus.agents.cfr import POLICY, CFRAgent
from noaimus.agents.determinised import DeterminisedAgent
from noaimus.agents.expert import EXPERT_RANGES, ExpertAgent, ExpertParameters
from noaimus.agents.human import HumanAgent, parse_action
from noaimus.agents.ismcts import ISMCTSAgent
from noaimus.agents.strength import Odds, odds, strength
from noaimus.agents.tuned import TUNED_EXPERT
from noaimus.env import Agent


@cache
def _policy() -> RawPolicy:
    """The checked-in CFR policy, loaded once for all the agents that use it."""
    return RawPolicy.load(POLICY)


# The agents that can be chosen by name. Each is built from a seed, which the
# deterministic ones ignore.
AGENTS: dict[str, Callable[[int], Agent]] = {
    "random": RandomAgent,
    "random-low": lambda seed: RandomAgent(seed, exponential(bet=0.5)),
    "passive": lambda seed: PassiveAgent(),
    "hand-strength": lambda seed: HandStrengthAgent(),
    "expert": lambda seed: ExpertAgent(),
    "tuned-expert": lambda seed: ExpertAgent(TUNED_EXPERT, seed),
    "determinised": lambda seed: DeterminisedAgent(seed),
    "determinised-game": lambda seed: DeterminisedAgent(seed, objective="game"),
    "determinised-chance": lambda seed: DeterminisedAgent(seed, objective="chance"),
    "ismcts": lambda seed: ISMCTSAgent(seed),
    "ismcts-game": lambda seed: ISMCTSAgent(seed, objective="game"),
    "ismcts-chance": lambda seed: ISMCTSAgent(seed, objective="chance"),
    "cfr": lambda seed: CFRAgent(seed=seed),
    "determinised-cfr": lambda seed: DeterminisedAgent(
        seed, objective="chance", blueprint=_policy()
    ),
    "ismcts-cfr": lambda seed: ISMCTSAgent(
        seed, objective="chance", blueprint=_policy()
    ),
}

# The agents that take parameters, which a tuning run searches over and a
# checkpoint records. Each builds, from the parameters, an agent from a seed.
PARAMETRISED: dict[str, Callable[[Mapping[str, Any]], Callable[[int], Agent]]] = {
    "hand-strength": lambda params: (
        lambda seed: HandStrengthAgent(Thresholds(**params))
    ),
    "expert": lambda params: lambda seed: ExpertAgent(ExpertParameters(**params), seed),
    "cfr": lambda params: lambda seed: CFRAgent(Path(params["policy"]), seed),
}

# The parametrised agents a tuning run can search over: their default
# parameters, and the values each may take.
TUNABLE: dict[str, tuple[Mapping[str, float], Mapping[str, tuple[float, float]]]] = {
    "hand-strength": (
        asdict(Thresholds()),
        dict.fromkeys(asdict(Thresholds()), (0.0, 1.0)),
    ),
    "expert": (asdict(ExpertParameters()), EXPERT_RANGES),
}

__all__ = [
    "AGENTS",
    "EXPERT_RANGES",
    "PARAMETRISED",
    "TUNABLE",
    "TUNED_EXPERT",
    "CFRAgent",
    "DeterminisedAgent",
    "Distribution",
    "ExpertAgent",
    "ExpertParameters",
    "HandStrengthAgent",
    "HumanAgent",
    "ISMCTSAgent",
    "Odds",
    "PassiveAgent",
    "RandomAgent",
    "Thresholds",
    "exponential",
    "odds",
    "parse_action",
    "strength",
    "uniform",
]
