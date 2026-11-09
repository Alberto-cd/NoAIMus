"""The policy found by counterfactual regret minimisation.

See "Counterfactual regret minimisation" in docs/STRATEGIES.md.
"""

import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from noaimus._core import RawPolicy, RawPosition
from noaimus.agents.expert import ExpertAgent, ExpertParameters
from noaimus.agents.tuned import TUNED_EXPERT
from noaimus.core import decode, position
from noaimus.engine import Action, Phase
from noaimus.env import Agent, Explanation, Observation, Option
from noaimus.env.text import action_text

_DATA = Path(__file__).parent / "data"

# The policies of the runs described in docs/STRATEGIES.md, by name. Each file
# says which version of the abstraction it is for.
POLICIES = {
    "v1": _DATA / "cfr-v1.policy",
    "v2": _DATA / "cfr-v2.policy",
    "rnr": _DATA / "cfr-rnr.policy",
    "full": _DATA / "cfr-full.policy",
}

# How many draws of the policy estimate its odds in an explanation.
ODDS_DRAWS = 400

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

    def _odds(self, seen: RawPosition) -> tuple[Option, ...]:
        """How often the policy plays each action here, from `ODDS_DRAWS` draws
        with keys of their own, which leave the agent's seed alone."""
        counts: Counter[int] = Counter()
        for draw in range(ODDS_DRAWS):
            code = self.policy.act(seen, [draw, 0x0DD5])
            if code is not None:
                counts[code] += 1
        return tuple(
            Option(decode(code), {"probability": count / ODDS_DRAWS})
            for code, count in counts.most_common()
        )

    def explain(self, observation: Observation) -> Explanation:
        """The policy's odds at its information set, or the expert's reasons
        where it plays as the expert."""
        if len(observation.legal_actions) == 1:
            (only,) = observation.legal_actions
            return Explanation(only, "Plays the only legal action.")
        key = [self._rng.getrandbits(32), self._rng.getrandbits(32)]
        seen = position(observation)
        code = self.policy.act(seen, key)
        if code is not None:
            action = decode(code)
            if action in observation.legal_actions:
                self.decided["policy"] += 1
                options = self._odds(seen)
                chance = next(
                    (o.scores["probability"] for o in options if o.action == action),
                    0.0,
                )
                summary = (
                    f"Plays {action_text(action)}, which its CFR policy plays about "
                    f"{chance:.0%} of the time where it stands: the policy mixes its "
                    f"choices so that no one can read its hand from them."
                )
                return Explanation(action, summary, options=options)
        self.decided["fallback"] += 1
        fallback = self._fallback.explain(observation)
        reason = (
            "it throws its cards as the expert does"
            if observation.phase is Phase.DISCARD
            else "its policy never met this situation"
        )
        return replace(
            fallback, summary=f"Plays as the expert, since {reason}. {fallback.summary}"
        )
