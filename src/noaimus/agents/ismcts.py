"""Information-set Monte Carlo tree search.

See "Information-set MCTS" in docs/STRATEGIES.md.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import astuple

from noaimus._core import RawPolicy, ismcts
from noaimus.agents.cfr import CFRAgent
from noaimus.agents.determinised import Objective, sampled_worlds, value_text
from noaimus.agents.expert import ExpertAgent, ExpertParameters
from noaimus.agents.tuned import TUNED_EXPERT
from noaimus.core import decode, encode, position
from noaimus.engine import Action
from noaimus.env import Agent, Explanation, Factor, Observation, Option
from noaimus.env.text import action_text


class ISMCTSAgent(Agent):
    """Searches a tree of its own decisions in the rest of the hand, over many deals
    of the cards it cannot see, and plays the action it tried most.

    Each iteration deals a world as `DeterminisedAgent` does, weighed by the
    others' moves if `slip` is given, and follows the tree in it: at each of its
    own decisions, an action chosen by UCB1, and between them the others' moves,
    played by the expert in the world dealt. A node of the tree is what it has
    seen by then, so it plans its later decisions in the hand, a bet now and what
    to do if it is raised, without knowing more than it would. Below the tree the
    experts play out, to the end of the hand or of the game as `objective` says.

    It plays what the expert of the rollouts would, unless the action it tried
    most has a mean better than that one's by more than `confidence` standard
    errors: picking the best of noisy averages, at the root and at each of its
    own decisions below, otherwise favours the lines whose outcomes vary most.
    With no `confidence`, it plays the action it tried most.

    It searches for `seconds` per decision, or `iterations` iterations if no time
    is given, and bets only the sizes in `bets`, besides órdago.

    With a `blueprint`, a CFR policy takes the expert's place everywhere: in
    reading the others' moves, in playing them and the rollouts, and as the
    choice it starts from; the expert remains wherever the policy has nothing
    to say.

    If no deal it can make fits what it has seen, which can happen after many
    mus rounds have left few cards unseen, it plays the choice it starts from
    and counts it in `unsearched`.
    """

    def __init__(
        self,
        seed: int = 0,
        *,
        seconds: float | None = 0.1,
        iterations: int = 1000,
        objective: Objective = "stones",
        rollout: ExpertParameters = TUNED_EXPERT,
        bets: Sequence[int] = (2, 5),
        slip: float | None = 0.1,
        exploration: float = 0.7,
        confidence: float | None = 2.0,
        blueprint: RawPolicy | None = None,
    ) -> None:
        if iterations < 1:
            raise ValueError("at least one iteration is run")
        self.seconds, self.iterations, self.objective = seconds, iterations, objective
        self.rollout, self.bets, self.slip = rollout, tuple(bets), slip
        self.exploration, self.confidence = exploration, confidence
        self._rng = random.Random(seed)
        self.blueprint = blueprint
        # The decisions it could not search, and played as `_usual` would.
        self.unsearched = 0
        self._usual: Agent = (
            ExpertAgent(rollout, seed)
            if blueprint is None
            else CFRAgent(blueprint, seed, rollout)
        )

    @property
    def name(self) -> str:
        budget = (
            f"{self.seconds:g}s" if self.seconds else f"{self.iterations} iterations"
        )
        model = "" if self.blueprint is None else ", cfr"
        return f"{type(self).__name__}({self.objective}, {budget}{model})"

    def act(self, observation: Observation) -> Action:
        return self._search(observation)[0]

    def explain(self, observation: Observation) -> Explanation:
        """How often each action was tried at the root and how it did, and
        some of the deals the search dealt."""
        action, _, tried, key = self._search(observation)
        played = action_text(action)
        if not tried:
            if key is None:
                return Explanation(action, "Plays the only legal action.")
            summary = (
                f"Plays {played}, as the expert would: no deal of the hidden cards "
                f"fits all it has seen, so it could not search."
            )
            return Explanation(action, summary)
        assert key is not None
        options = tuple(
            Option(
                decode(code),
                {
                    "visits": visits,
                    "mean value": mean,
                    "standard deviation": math.sqrt(variance),
                },
            )
            for code, visits, mean, variance in tried
        )
        total = sum(t[1] for t in tried)
        stats = {o.action: o.scores for o in options}
        mine = stats.get(action, {"visits": 0, "mean value": 0.0})
        most = max(options, key=lambda o: (o.scores["visits"], o.scores["mean value"]))
        tries = f"in {mine['visits']:.0f} of {total} iterations"
        value = value_text(mine["mean value"], self.objective)
        if action == most.action:
            summary = (
                f"Plays {played}: it tried it most, {tries}, and it came to "
                f"{value} on average."
            )
        else:
            summary = (
                f"Plays {played}, as the expert would: it tried "
                f"{action_text(most.action)} most, but it came to "
                f"{value_text(most.scores['mean value'], self.objective)} against "
                f"{value} {tries}, not enough better to be sure."
            )
        factors = (
            Factor("iterations", total),
            Factor(f"visits of {played}", mine["visits"]),
            Factor(f"mean value of {played}", mine["mean value"]),
        )
        worlds = sampled_worlds(
            observation, key, self.rollout, self.slip, self.blueprint
        )
        return Explanation(action, summary, factors, options, worlds)

    def _search(
        self, observation: Observation
    ) -> tuple[Action, Action, list[tuple[int, int, float, float]], list[int] | None]:
        """The action, the expert's, what the search tried at its root, and its
        key."""
        if len(observation.legal_actions) == 1:
            (only,) = observation.legal_actions
            return only, only, [], None
        usual = self._usual.act(observation)
        key = [self._rng.getrandbits(32), self._rng.getrandbits(32)]
        try:
            tried, _, _ = ismcts(
                position(observation),
                list(astuple(self.rollout)),
                self.objective,
                self.iterations if self.seconds is None else 10**9,
                self.seconds,
                key,
                self.slip,
                list(self.bets),
                self.exploration,
                self.blueprint,
            )
        except ValueError:
            self.unsearched += 1
            return usual, usual, [], key
        # The action tried most, the better on average if two were tried as often.
        code, visits, mean, variance = max(tried, key=lambda t: (t[1], t[2]))
        if self.confidence is None:
            return decode(code), usual, tried, key
        found = {t[0]: t for t in tried}.get(encode(usual))
        if found is None or code == found[0]:
            return decode(code), usual, tried, key
        _, usual_visits, usual_mean, usual_variance = found
        if min(visits, usual_visits) < 2:
            return usual, usual, tried, key
        error = math.sqrt(variance / visits + usual_variance / usual_visits)
        better = mean - usual_mean > self.confidence * error
        return (decode(code) if better else usual), usual, tried, key
