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
from noaimus.agents.cfr import POLICIES, CFRAgent
from noaimus.agents.determinised import DeterminisedAgent
from noaimus.agents.expert import EXPERT_RANGES, ExpertAgent, ExpertParameters
from noaimus.agents.human import HumanAgent, parse_action
from noaimus.agents.ismcts import ISMCTSAgent
from noaimus.agents.neural import NETWORKS, Network, NeuralAgent
from noaimus.agents.tuned import RUN1_STONES, RUN2_POOL, RUN3_SELF, TUNED_EXPERT
from noaimus.env import Agent
from noaimus.env.strength import Odds, odds, strength


@cache
def _policy(version: str = "v2") -> RawPolicy:
    """A checked-in CFR policy, loaded once for all the agents that use it."""
    return RawPolicy.load(POLICIES[version])


@cache
def _network(version: str) -> Network:
    """A checked-in neural network, loaded once for all the agents that use it."""
    return Network.load(NETWORKS[version])


# The agents that can be chosen by name. Each is built from a seed, which the
# deterministic ones ignore.
AGENTS: dict[str, Callable[[int], Agent]] = {
    "random": RandomAgent,
    "random-low": lambda seed: RandomAgent(seed, exponential(bet=0.5)),
    "passive": lambda seed: PassiveAgent(),
    "hand-strength": lambda seed: HandStrengthAgent(),
    "expert": lambda seed: ExpertAgent(),
    "tuned-expert": lambda seed: ExpertAgent(TUNED_EXPERT, seed),
    # The other tuning runs of "Tuned agents" in docs/STRATEGIES.md, under the
    # names runs/tuned-runs.json gives them; run 4 is tuned-expert.
    "run1-stones": lambda seed: ExpertAgent(RUN1_STONES, seed),
    "run2-pool": lambda seed: ExpertAgent(RUN2_POOL, seed),
    "run3-self": lambda seed: ExpertAgent(RUN3_SELF, seed),
    "determinised": lambda seed: DeterminisedAgent(seed),
    # The determinised agent as it was developed: first with every deal that fits
    # the declarations as likely, then with deals weighed by the others' moves,
    # both playing the best average.
    "determinised-uniform": lambda seed: DeterminisedAgent(
        seed, slip=None, confidence=None
    ),
    "determinised-weighed": lambda seed: DeterminisedAgent(seed, confidence=None),
    "determinised-game": lambda seed: DeterminisedAgent(seed, objective="game"),
    "determinised-chance": lambda seed: DeterminisedAgent(seed, objective="chance"),
    # A fifth of the worlds, for opponent pools that play many games.
    "determinised-chance-20": lambda seed: DeterminisedAgent(
        seed, worlds=20, objective="chance"
    ),
    "ismcts": lambda seed: ISMCTSAgent(seed),
    "ismcts-game": lambda seed: ISMCTSAgent(seed, objective="game"),
    "ismcts-chance": lambda seed: ISMCTSAgent(seed, objective="chance"),
    # ISMCTS as it was developed, playing the action it tried most.
    "ismcts-unanchored": lambda seed: ISMCTSAgent(seed, confidence=None),
    "ismcts-chance-unanchored": lambda seed: ISMCTSAgent(
        seed, objective="chance", confidence=None
    ),
    "cfr": lambda seed: CFRAgent(_policy(), seed),
    # The CFR policies by the version of their abstraction.
    "cfr-v1": lambda seed: CFRAgent(_policy("v1"), seed),
    "cfr-v2": lambda seed: CFRAgent(_policy("v2"), seed),
    "cfr-rnr": lambda seed: CFRAgent(_policy("rnr"), seed),
    "cfr-full": lambda seed: CFRAgent(_policy("full"), seed),
    # The neural agents, by the run that trained them.
    "ppo-v1": lambda seed: NeuralAgent(_network("v1"), seed),
    "ppo-v2": lambda seed: NeuralAgent(_network("v2"), seed),
    # ppo-v2's recipe with `random` among the fixed opponents of the pool.
    "ppo-v3": lambda seed: NeuralAgent(_network("v3"), seed),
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
    "cfr": lambda params: _cfr_team(Path(params["policy"])),
    "neural": lambda params: _neural_team(Path(params["policy"])),
}


def _cfr_team(path: Path) -> Callable[[int], Agent]:
    # Loaded once for every agent built: a policy takes far longer to load
    # than a game takes to play.
    policy = RawPolicy.load(path)
    return lambda seed: CFRAgent(policy, seed)


def _neural_team(path: Path) -> Callable[[int], Agent]:
    network = Network.load(path)
    return lambda seed: NeuralAgent(network, seed)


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
    "Network",
    "NeuralAgent",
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
