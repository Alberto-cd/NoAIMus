"""The policy found by counterfactual regret minimisation.

See "Counterfactual regret minimisation" in docs/STRATEGIES.md.
"""

import random
from pathlib import Path

from noaimus._core import RawPolicy
from noaimus.agents.expert import ExpertAgent, ExpertParameters
from noaimus.agents.tuned import TUNED_EXPERT
from noaimus.core import decode, position
from noaimus.engine import Action
from noaimus.env import Agent, Observation

_DATA = Path(__file__).parent / "data"

# The policies of the runs described in docs/STRATEGIES.md, by name. Each file
# says which version of the abstraction it is for.
POLICIES = {
    "v1": _DATA / "cfr-v1.policy",
    "v2": _DATA / "cfr-v2.policy",
    "rnr": _DATA / "cfr-rnr.policy",
    "full": _DATA / "cfr-full.policy",
}

# The policy `cfr` plays.
POLICY = POLICIES["v2"]


class CFRAgent(Agent):
    """Plays a policy that CFR found for an abstraction of one hand.

    It plays only the choices of the policy's abstraction: so many mus rounds,
    so many bet sizes and raises, and the cards thrown as the expert throws
    them, as `fallback` would. It also falls back on the expert wherever the
    policy never met what it sees. It draws its mixed choices from its seed.
    """

    def __init__(
        self,
        policy: RawPolicy | Path = POLICY,
        seed: int = 0,
        fallback: ExpertParameters = TUNED_EXPERT,
    ) -> None:
        self.policy = (
            policy if isinstance(policy, RawPolicy) else RawPolicy.load(policy)
        )
        self._rng = random.Random(seed)
        self._fallback = ExpertAgent(fallback, seed)
        # How many decisions it took from the policy, and how many from the expert.
        self.decided = {"policy": 0, "fallback": 0}

    def act(self, observation: Observation) -> Action:
        if len(observation.legal_actions) == 1:
            return observation.legal_actions[0]
        key = [self._rng.getrandbits(32), self._rng.getrandbits(32)]
        code = self.policy.act(position(observation), key)
        if code is not None:
            action = decode(code)
            if action in observation.legal_actions:
                self.decided["policy"] += 1
                return action
        self.decided["fallback"] += 1
        return self._fallback.act(observation)
