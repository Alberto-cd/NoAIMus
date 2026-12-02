"""The untrained baselines.

See "Rule-based baselines" in docs/STRATEGIES.md.
"""

import math
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from noaimus.engine import (
    Action,
    Discard,
    Envido,
    Lance,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
    lance_key,
    rank,
)
from noaimus.env import Agent, Explanation, Factor, Observation, Option
from noaimus.env.strength import strength
from noaimus.env.text import action_text, hand_text

# From this many stones at stake, no raise is made, and accepting takes a hand
# worth raising with.
_BIG_BET = 6


@dataclass(frozen=True, slots=True)
class Thresholds:
    """When the hand-strength agent acts, as the probability of beating one
    opposing hand. Each is between 0 and 1.
    """

    # A lance counts towards cutting the mus with a hand at least this strong;
    # the mus is cut with two such lances.
    strong: float = 0.6
    bet: float = 0.7
    accept: float = 0.6
    # Raises, and accepts a bet of at least six stones.
    raise_: float = 0.85
    accept_ordago: float = 0.95

    def __post_init__(self) -> None:
        if not all(0 <= value <= 1 for value in asdict(self).values()):
            raise ValueError("a threshold is a probability, between 0 and 1")


# The weight a random agent gives each legal action, in the same order.
type Distribution = Callable[[Sequence[Action]], Sequence[float]]


def uniform(actions: Sequence[Action]) -> Sequence[float]:
    """Every legal action is as likely as any other.

    Each bet size is an action of its own, so most choices are large bets.
    """
    return [1.0] * len(actions)


def exponential(rate: float = 0.5, bet: float | None = None) -> Distribution:
    """Small bets are likelier than large ones.

    Each stone added to a bet multiplies its weight by exp(-rate), starting from
    the weight of any other action for a bet of 2. An órdago counts as one stone
    more than the largest bet allowed.

    `bet` is the probability of betting or raising whenever that is possible; the
    other actions share the rest equally. Left as None, how often it bets follows
    from the weights above.
    """
    if bet is not None and not 0 <= bet <= 1:
        raise ValueError("a probability is between 0 and 1")

    def weights(actions: Sequence[Action]) -> Sequence[float]:
        sizes = [action.stones for action in actions if isinstance(action, Envido)]
        ordago = max(sizes, default=1) + 1
        result = [
            math.exp(-rate * (action.stones - 2))
            if isinstance(action, Envido)
            else math.exp(-rate * (ordago - 2))
            if isinstance(action, Ordago)
            else 1.0
            for action in actions
        ]
        bets = [isinstance(action, Envido | Ordago) for action in actions]
        if bet is None or all(bets) or not any(bets):
            return result
        betting = sum(w for w, is_bet in zip(result, bets, strict=True) if is_bet)
        others = bets.count(False)
        return [
            bet * w / betting if is_bet else (1 - bet) / others
            for w, is_bet in zip(result, bets, strict=True)
        ]

    # The name the agent is logged under, so that a record states the settings.
    weights.__name__ = f"exponential(rate={rate}, bet={bet})"
    return weights


class RandomAgent(Agent):
    """Picks a legal action at random, uniformly unless given a distribution."""

    def __init__(self, seed: int, distribution: Distribution = uniform) -> None:
        self._rng = random.Random(seed)
        self._distribution = distribution

    @property
    def name(self) -> str:
        chosen = getattr(self._distribution, "__name__", "custom")
        return f"{type(self).__name__}({chosen})"

    def act(self, observation: Observation) -> Action:
        actions = observation.legal_actions
        return self._rng.choices(actions, self._distribution(actions))[0]

    def explain(self, observation: Observation) -> Explanation:
        """The chance it gave each legal action; its cards play no part."""
        actions = observation.legal_actions
        weights = self._distribution(actions)
        total = sum(weights)
        action = self._rng.choices(actions, weights)[0]
        options = tuple(
            Option(a, {"probability": w / total})
            for a, w in zip(actions, weights, strict=True)
        )
        chance = next(o.scores["probability"] for o in options if o.action == action)
        summary = (
            f"Chose {action_text(action)} at random, as it does one time in "
            f"{1 / chance:.0f}: it never looks at its cards."
        )
        return Explanation(action, summary, options=options)


class PassiveAgent(Agent):
    """Never bets and accepts nothing; it keeps the cards it is dealt."""

    def act(self, observation: Observation) -> Action:
        for action in (Paso(), NoQuiero(), NoMus()):
            if action in observation.legal_actions:
                return action
        # It never asks for mus, so it discards only if someone else's game is
        # being explained: the fewest cards it can, the first of them.
        return observation.legal_actions[0]

    def explain(self, observation: Observation) -> Explanation:
        action = self.act(observation)
        summary = {
            Paso(): "Passes, as it always does.",
            NoQuiero(): "Declines, as it always does.",
            NoMus(): "Cuts the mus, to keep the cards it was dealt.",
        }.get(action, "Throws as few cards as it can.")
        return Explanation(action, summary)


class HandStrengthAgent(Agent):
    """Bets and accepts on the strength of its own hand, with fixed thresholds.

    It never bluffs, and ignores its position, the score and what the others did.
    """

    def __init__(self, thresholds: Thresholds | None = None) -> None:
        self.thresholds = thresholds or Thresholds()

    @property
    def name(self) -> str:
        if self.thresholds == Thresholds():
            return type(self).__name__
        # A record of a tuned agent states its thresholds.
        settings = ", ".join(f"{k}={v:g}" for k, v in asdict(self.thresholds).items())
        return f"{type(self).__name__}({settings})"

    def act(self, observation: Observation) -> Action:
        match observation.phase:
            case Phase.MUS:
                strong = _strong_lances(observation, self.thresholds.strong)
                return NoMus() if strong >= 2 else Mus()
            case Phase.DISCARD:
                return _discard(observation)
            case _:
                return _bet(observation, self.thresholds)

    def explain(self, observation: Observation) -> Explanation:
        """The threshold its hand's strength was compared with."""
        t = self.thresholds
        match observation.phase:
            case Phase.MUS:
                strong = _strong_lances(observation, t.strong)
                factor = Factor("lances it is strong in", strong, threshold=2)
                if strong >= 2:
                    summary = (
                        f"Cuts the mus: its hand beats {t.strong:.0%} of hands in "
                        f"{strong} lances, and it cuts with two."
                    )
                    return Explanation(NoMus(), summary, (factor,))
                summary = (
                    f"Asks for mus: its hand beats {t.strong:.0%} of hands in only "
                    f"{strong} of the lances, and it cuts with two."
                )
                return Explanation(Mus(), summary, (factor,))
            case Phase.DISCARD:
                thrown = _discard(observation)
                summary = f"Throws {hand_text(thrown.cards)}: it keeps only kings."
                return Explanation(thrown, summary)
            case _:
                action, summary, factor = _reasoned_bet(observation, t)
                return Explanation(action, summary, (factor,))


def _strong_lances(observation: Observation, threshold: float) -> int:
    hand, kings = observation.hand, observation.kings
    juego = lance_key(Lance.JUEGO, hand, kings) is not None
    lances = (
        Lance.GRANDE,
        Lance.CHICA,
        Lance.PARES,
        Lance.JUEGO if juego else Lance.PUNTO,
    )
    return sum(strength(hand, lance, kings) >= threshold for lance in lances)


def _discard(observation: Observation) -> Discard:
    """Keep the kings and throw the rest."""
    hand, kings = observation.hand, observation.kings
    thrown = [card for card in hand if rank(card, kings) != 12]
    if not thrown:
        # At least one card has to go.
        thrown = [hand[0]]
    return Discard(frozenset(thrown))


def _bet(observation: Observation, thresholds: Thresholds) -> Action:
    return _reasoned_bet(observation, thresholds)[0]


def _reasoned_bet(
    observation: Observation, thresholds: Thresholds
) -> tuple[Action, str, Factor]:
    """The bet, the sentence that says why, and the threshold it compared."""
    assert observation.lance is not None
    lance = observation.lance.value
    held = strength(observation.hand, observation.lance, observation.kings)
    bet = observation.bet
    beats = f"its hand beats {held:.0%} of hands in {lance}"
    action: Action
    if bet is None:
        threshold, word = thresholds.bet, "bets"
        action = Envido(2) if held >= threshold else Paso()
    elif bet.ordago:
        threshold, word = thresholds.accept_ordago, "accepts an órdago"
        action = Quiero() if held >= threshold else NoQuiero()
    elif bet.stake >= _BIG_BET:
        threshold, word = thresholds.raise_, f"accepts a bet of {_BIG_BET} or more"
        action = Quiero() if held >= threshold else NoQuiero()
    elif held >= thresholds.raise_:
        threshold, word = thresholds.raise_, "raises"
        action = Envido(2)
    else:
        threshold, word = thresholds.accept, "accepts"
        action = Quiero() if held >= threshold else NoQuiero()
    above = held >= threshold
    compared = "at least" if above else "less than"
    verb = {Paso(): "Passes", Quiero(): "Accepts", NoQuiero(): "Declines"}.get(
        action, "Raises" if bet is not None else "Bets"
    )
    summary = f"{verb}: {beats}, {compared} the {threshold:.0%} it {word} with."
    return action, summary, Factor(f"strength in {lance}", held, threshold=threshold)
