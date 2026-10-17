"""How strong a hand is in a lance, computed exactly by enumeration."""

from collections import Counter
from collections.abc import Sequence
from functools import cache
from itertools import combinations_with_replacement
from math import comb, prod
from typing import NamedTuple

from noaimus.engine import Card, Kings, Lance, Suit, full_deck, lance_key, rank


class Odds(NamedTuple):
    """How a hand fares against one random opposing hand in a lance.

    The opposing hand is drawn from the 36 cards the player does not hold. `win`
    and `tie` are probabilities among the opposing hands that take part in the
    lance: those with pares in pares, with juego in juego, and without juego in
    punto. `part` is the probability that the opposing hand is one of those.
    """

    win: float
    tie: float
    part: float


def odds(hand: Sequence[Card], lance: Lance, kings: Kings) -> Odds:
    """The hand's odds in the lance. All zero if the hand takes no part in it."""
    return _odds(tuple(sorted(rank(card, kings) for card in hand)), lance, kings)


def strength(hand: Sequence[Card], lance: Lance, kings: Kings) -> float:
    """The probability that the hand beats one random opposing hand in the lance.

    The opposing hand is one of those that take part in the lance, as in `Odds`.
    A tie counts as half a win, since who wins it depends on the seats. A hand
    that takes no part has strength 0.
    """
    win, tie, _ = odds(hand, lance, kings)
    return win + tie / 2


@cache
def _odds(ranks: tuple[int, ...], lance: Lance, kings: Kings) -> Odds:
    # Only ranks matter, so hands are enumerated as multisets of ranks, each
    # weighted by the number of ways of drawing it.
    keys = _keys(lance, kings)
    own = keys[ranks]
    if own is None:
        return Odds(0.0, 0.0, 0.0)
    left = Counter(rank(card, kings) for card in full_deck())
    left.subtract(ranks)
    wins = ties = part = total = 0
    for other, key in keys.items():
        ways = prod(comb(left[r], n) for r, n in Counter(other).items())
        total += ways
        if key is None:
            continue
        part += ways
        if own > key:
            wins += ways
        elif own == key:
            ties += ways
    return Odds(wins / part, ties / part, part / total)


@cache
def _keys(lance: Lance, kings: Kings) -> dict[tuple[int, ...], tuple[int, ...] | None]:
    """Every hand as sorted ranks, with its key in the lance if it takes part."""
    ranks = sorted({rank(card, kings) for card in full_deck()})
    keys: dict[tuple[int, ...], tuple[int, ...] | None] = {}
    for hand in combinations_with_replacement(ranks, 4):
        cards = _cards(hand)
        juego = lance_key(Lance.JUEGO, cards, kings) is not None
        punto = lance is Lance.PUNTO
        keys[hand] = None if punto and juego else lance_key(lance, cards, kings)
    return keys


def _cards(ranks: Sequence[int]) -> list[Card]:
    # A card whose number is a rank has that rank, with either kings option.
    return [Card(r, Suit.OROS) for r in ranks]
