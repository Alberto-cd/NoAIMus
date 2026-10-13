"""Agents: map an observation and a set of legal actions to an action."""

from collections.abc import Callable

from noaimus.agents.baselines import (
    Distribution,
    HandStrengthAgent,
    PassiveAgent,
    RandomAgent,
    exponential,
    uniform,
)
from noaimus.agents.expert import ExpertAgent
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

__all__ = [
    "AGENTS",
    "Distribution",
    "ExpertAgent",
    "HandStrengthAgent",
    "HumanAgent",
    "Odds",
    "PassiveAgent",
    "RandomAgent",
    "exponential",
    "odds",
    "parse_action",
    "strength",
    "uniform",
]
