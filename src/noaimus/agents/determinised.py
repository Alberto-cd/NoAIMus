"""Determinised Monte Carlo: the first search agent.

See "Game-theoretic and search" in docs/STRATEGIES.md.
"""

import random
from collections.abc import Sequence
from dataclasses import astuple
from typing import Literal

import numpy as np

from noaimus._core import RawPolicy, deal_worlds, search
from noaimus.agents.cfr import CFRAgent
from noaimus.agents.expert import ExpertAgent, ExpertParameters
from noaimus.agents.tuned import TUNED_EXPERT
from noaimus.core import CARDS, encode, position
from noaimus.engine import Action, Card, Envido
from noaimus.env import Agent, Explanation, Factor, Observation, Option
from noaimus.env.text import action_text

type Objective = Literal["stones", "game", "chance"]
type Worlds = tuple[tuple[tuple[Card, ...], ...], ...]

# How many of the worlds a search deals an explanation shows.
SHOWN_WORLDS = 5


def sampled_worlds(
    observation: Observation,
    key: list[int],
    rollout: ExpertParameters,
    slip: float | None,
    blueprint: RawPolicy | None,
) -> Worlds:
    """Worlds dealt from the observation as a search with `key` deals them."""
    dealt = deal_worlds(
        position(observation),
        list(astuple(rollout)),
        SHOWN_WORLDS,
        key,
        slip,
        blueprint,
    )
    return tuple(
        tuple(tuple(CARDS[card] for card in hand) for hand in world) for world in dealt
    )


def value_text(value: float, objective: Objective) -> str:
    """A searched value as a player reads it."""
    if objective == "stones":
        return f"{value:+.2f} stones"
    return f"a {value:.0%} chance of winning the game"


class DeterminisedAgent(Agent):
    """Tries each action in many deals of the cards it cannot see, and plays the
    one that does best on average.

    Each deal gives the other players hands at random from the unseen cards,
    respecting the pares and juego they declared; in every deal each candidate
    action is played out by the expert in all four seats. `objective` is what a
    playout is scored by: the stones won less those lost by the end of the hand,
    or whether the game is won. It searches `worlds` deals, or as many as fit in
    `seconds` if that is given, and bets only the sizes in `bets`, besides órdago.

    With a `slip`, it reads the others' moves in the current round: it keeps each
    deal with the probability that players who play as the expert would have made
    them, holding those hands, `slip` being the chance of a move the expert would
    not make. Without one, every deal that fits the declarations is as likely.

    It starts from what the expert of the rollouts would play, and plays the
    action that does best only if it beats that one by more than `confidence`
    standard errors, the two compared deal by deal. Picking the best of noisy
    averages otherwise favours the actions whose outcomes vary most, like órdago.
    With no `confidence`, it plays the best on average.

    It assumes everyone, itself included, plays as the expert after this
    decision, so it cannot plan a bluff.

    With a `blueprint`, a CFR policy takes the expert's place everywhere: in
    reading the others' moves, in the rollouts, and as the choice it starts
    from; the expert remains wherever the policy has nothing to say.

    If no deal it can make fits what it has seen, which can happen after many
    mus rounds have left few cards unseen, it plays the choice it starts from
    and counts it in `unsearched`.
    """

    def __init__(
        self,
        seed: int = 0,
        *,
        worlds: int = 100,
        seconds: float | None = None,
        objective: Objective = "stones",
        rollout: ExpertParameters = TUNED_EXPERT,
        bets: Sequence[int] = (2, 5),
        slip: float | None = 0.1,
        confidence: float | None = 2.0,
        blueprint: RawPolicy | None = None,
    ) -> None:
        if worlds < 1:
            raise ValueError("at least one world is searched")
        self.worlds, self.seconds, self.objective = worlds, seconds, objective
        self.rollout, self.bets, self.slip = rollout, tuple(bets), slip
        self.confidence = confidence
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
        budget = f"{self.seconds:g}s" if self.seconds else f"{self.worlds} worlds"
        reads = "uniform" if self.slip is None else f"slip={self.slip:g}"
        model = "" if self.blueprint is None else ", cfr"
        return f"{type(self).__name__}({self.objective}, {budget}, {reads}{model})"

    def act(self, observation: Observation) -> Action:
        return self._search(observation)[0]

    def explain(self, observation: Observation) -> Explanation:
        """Each action's mean value over the deals searched, against the
        expert's choice, and some of the deals."""
        action, usual, options, values, key = self._search(observation)
        played = action_text(action)
        if values is None:
            if key is None:
                return Explanation(action, f"Plays {played}: it weighs nothing else.")
            summary = (
                f"Plays {played}, as the expert would: no deal of the hidden cards "
                f"fits all it has seen, so it could not search."
            )
            return Explanation(action, summary)
        assert key is not None
        dealt = len(values)
        means = values.mean(axis=0)
        errors = values.std(axis=0, ddof=1) / np.sqrt(dealt) if dealt > 1 else 0 * means
        weighed = tuple(
            Option(o, {"mean value": float(m), "standard error": float(e)})
            for o, m, e in zip(options, means, errors, strict=True)
        )
        mine = float(means[options.index(action)])
        theirs = float(means[options.index(usual)])
        best = options[int(np.argmax(means))]
        found = f"over {dealt} deals of the hidden cards"
        if action != usual:
            summary = (
                f"Plays {played} rather than the expert's {action_text(usual)}: "
                f"{found} it came to {value_text(mine, self.objective)}, against "
                f"{value_text(theirs, self.objective)}, enough better to be sure."
            )
        elif best != usual:
            summary = (
                f"Plays {played}, as the expert would: {found} "
                f"{action_text(best)} came to "
                f"{value_text(float(means.max()), self.objective)}, against "
                f"{value_text(mine, self.objective)}, but not by enough to be sure."
            )
        else:
            summary = (
                f"Plays {played}, as the expert would: {found} it came to "
                f"{value_text(mine, self.objective)}, the best of every action."
            )
        factors = (
            Factor("deals searched", dealt),
            Factor(f"mean value of {played}", mine),
        )
        worlds = sampled_worlds(
            observation, key, self.rollout, self.slip, self.blueprint
        )
        return Explanation(action, summary, factors, weighed, worlds)

    def _search(
        self, observation: Observation
    ) -> tuple[Action, Action, list[Action], np.ndarray | None, list[int] | None]:
        """The action, the expert's, the options weighed, their values in each
        deal, and the search's key."""
        usual = self._usual.act(observation)
        options = self.candidates(observation.legal_actions)
        if usual not in options:
            options.append(usual)
        if len(options) == 1:
            return options[0], usual, options, None, None
        key = [self._rng.getrandbits(32), self._rng.getrandbits(32)]
        try:
            searched = search(
                position(observation),
                [encode(action) for action in options],
                list(astuple(self.rollout)),
                self.objective,
                self.worlds,
                self.seconds,
                key,
                self.slip,
                self.blueprint,
            )
        except ValueError:
            self.unsearched += 1
            return usual, usual, options, None, key
        values = np.array(searched)
        # The first of the best, in the engine's order of the legal actions.
        best = int(np.argmax(values.mean(axis=0)))
        if self.confidence is None:
            return options[best], usual, options, values, key
        gain = values[:, best] - values[:, options.index(usual)]
        if len(gain) < 2:
            return usual, usual, options, values, key
        error = gain.std(ddof=1) / np.sqrt(len(gain))
        sure = gain.mean() > self.confidence * error
        return (options[best] if sure else usual), usual, options, values, key

    def candidates(self, legal: Sequence[Action]) -> list[Action]:
        """The legal actions it considers."""
        return [a for a in legal if not isinstance(a, Envido) or a.stones in self.bets]
