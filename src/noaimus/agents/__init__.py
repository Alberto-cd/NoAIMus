"""Agents: map an observation and a set of legal actions to an action."""

from collections.abc import Callable, Mapping
from typing import Any

from noaimus.agents.baselines import (
    Distribution,
    HandStrengthAgent,
    PassiveAgent,
    RandomAgent,
    Thresholds,
    exponential,
    uniform,
)
from noaimus.agents.expert import EXPERT_RANGES, ExpertAgent, ExpertParameters
from noaimus.agents.human import HumanAgent, parse_action
from noaimus.agents.strength import Odds, odds, strength
from noaimus.env import Agent

# The agents that can be chosen by name. Each is built from a seed, which the
# deterministic ones ignore.
AGENTS: dict[str, Callable[[int], Agent]] = {
    "random": RandomAgent,
    "random-low": lambda seed: RandomAgent(seed, exponential(bet=0.5)),
    "passive": lambda seed: PassiveAgent(),
    "hand-strength": lambda seed: HandStrengthAgent(),
    "expert": lambda seed: ExpertAgent(),
}

# The agents that take parameters, which a tuning run searches over and a
# checkpoint records. Each builds, from the parameters, an agent from a seed.
PARAMETRISED: dict[str, Callable[[Mapping[str, Any]], Callable[[int], Agent]]] = {
    "hand-strength": lambda params: (
        lambda seed: HandStrengthAgent(Thresholds(**params))
    ),
    "expert": lambda params: lambda seed: ExpertAgent(ExpertParameters(**params), seed),
}

__all__ = [
    "AGENTS",
    "EXPERT_RANGES",
    "PARAMETRISED",
    "Distribution",
    "ExpertAgent",
    "ExpertParameters",
    "HandStrengthAgent",
    "HumanAgent",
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
