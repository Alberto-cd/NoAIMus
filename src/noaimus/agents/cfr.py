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

# The policy of the run described in docs/STRATEGIES.md.
POLICY = Path(__file__).parent / "data" / "cfr.policy"


class CFRAgent(Agent):
    """Plays a policy that CFR found for an abstraction of one hand.

    In the abstraction, the mus is asked for at most once a hand, every bet is
    of 2 stones and is raised at most once, and the cards are thrown as the
    expert throws them. So it never asks for mus a second time in a hand, never
    bets other sizes and discards as `expert`, the fallback, would; it also falls
    back on the expert wherever the policy never met what it sees. It draws its
    mixed choices from its seed.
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
