"""The untrained baselines.

See "Rule-based baselines" in docs/STRATEGIES.md.
"""

import math
import random
from collections.abc import Callable, Sequence

from noaimus.agents.strength import strength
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
from noaimus.env import Agent, Observation

# Hand-strength thresholds, as the probability of beating one opposing hand.
_STRONG = 0.6
_BET = 0.7
_ACCEPT = 0.6
_RAISE = 0.85
_ACCEPT_ORDAGO = 0.95
# From this many stones at stake, no raise is made, and accepting takes a hand
# worth raising with.
_BIG_BET = 6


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


class PassiveAgent(Agent):
    """Never bets and accepts nothing; it keeps the cards it is dealt."""

    def act(self, observation: Observation) -> Action:
        for action in (Paso(), NoQuiero()):
            if action in observation.legal_actions:
                return action
        return NoMus()


class HandStrengthAgent(Agent):
    """Bets and accepts on the strength of its own hand, with fixed thresholds.

    It never bluffs, and ignores its position, the score and what the others did.
    """

    def act(self, observation: Observation) -> Action:
        match observation.phase:
            case Phase.MUS:
                return NoMus() if _strong_lances(observation) >= 2 else Mus()
            case Phase.DISCARD:
                return _discard(observation)
            case _:
                return _bet(observation)


def _strong_lances(observation: Observation) -> int:
    hand, kings = observation.hand, observation.kings
    juego = lance_key(Lance.JUEGO, hand, kings) is not None
    lances = (
        Lance.GRANDE,
        Lance.CHICA,
        Lance.PARES,
        Lance.JUEGO if juego else Lance.PUNTO,
    )
    return sum(strength(hand, lance, kings) >= _STRONG for lance in lances)


def _discard(observation: Observation) -> Discard:
    """Keep the kings and throw the rest."""
    hand, kings = observation.hand, observation.kings
    thrown = [card for card in hand if rank(card, kings) != 12]
    if not thrown:
        # At least one card has to go.
        thrown = [hand[0]]
    return Discard(frozenset(thrown))


def _bet(observation: Observation) -> Action:
    assert observation.lance is not None
    held = strength(observation.hand, observation.lance, observation.kings)
    bet = observation.bet
    if bet is None:
        return Envido(2) if held >= _BET else Paso()
    if bet.ordago:
        return Quiero() if held >= _ACCEPT_ORDAGO else NoQuiero()
    if bet.stake >= _BIG_BET:
        return Quiero() if held >= _RAISE else NoQuiero()
    if held >= _RAISE:
        return Envido(2)
    return Quiero() if held >= _ACCEPT else NoQuiero()
