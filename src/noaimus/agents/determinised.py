"""Determinised Monte Carlo: the first search agent.

See "Game-theoretic and search" in docs/STRATEGIES.md.
"""

import random
from collections.abc import Sequence
from dataclasses import astuple
from typing import Literal

import numpy as np

from noaimus._core import search
from noaimus.agents.expert import ExpertAgent, ExpertParameters
from noaimus.agents.tuned import TUNED_EXPERT
from noaimus.core import encode, position
from noaimus.engine import Action, Envido
from noaimus.env import Agent, Observation

type Objective = Literal["stones", "game", "chance"]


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

    It assumes everyone, itself included, plays as the expert after this
    decision, so it cannot plan a bluff.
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
        confidence: float = 2.0,
    ) -> None:
        if worlds < 1:
            raise ValueError("at least one world is searched")
        self.worlds, self.seconds, self.objective = worlds, seconds, objective
        self.rollout, self.bets, self.slip = rollout, tuple(bets), slip
        self.confidence = confidence
        self._rng = random.Random(seed)
        self._expert = ExpertAgent(rollout, seed)

    @property
    def name(self) -> str:
        budget = f"{self.seconds:g}s" if self.seconds else f"{self.worlds} worlds"
        reads = "uniform" if self.slip is None else f"slip={self.slip:g}"
        return f"{type(self).__name__}({self.objective}, {budget}, {reads})"

    def act(self, observation: Observation) -> Action:
        usual = self._expert.act(observation)
        options = self.candidates(observation.legal_actions)
        if usual not in options:
            options.append(usual)
        if len(options) == 1:
            return options[0]
        values = np.array(
            search(
                position(observation),
                [encode(action) for action in options],
                list(astuple(self.rollout)),
                self.objective,
                self.worlds,
                self.seconds,
                [self._rng.getrandbits(32), self._rng.getrandbits(32)],
                self.slip,
            )
        )
        # The first of the best, in the engine's order of the legal actions.
        best = int(np.argmax(values.mean(axis=0)))
        gain = values[:, best] - values[:, options.index(usual)]
        if len(gain) < 2:
            return usual
        error = gain.std(ddof=1) / np.sqrt(len(gain))
        return options[best] if gain.mean() > self.confidence * error else usual

    def candidates(self, legal: Sequence[Action]) -> list[Action]:
        """The legal actions it considers."""
        return [a for a in legal if not isinstance(a, Envido) or a.stones in self.bets]
