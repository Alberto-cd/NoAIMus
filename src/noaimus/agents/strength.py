"""How strong a hand is in a lance, computed exactly by enumeration."""

from collections import Counter
from collections.abc import Sequence
from functools import cache
from itertools import combinations_with_replacement
from math import comb, prod

from noaimus.engine import Card, Kings, Lance, Suit, full_deck, lance_key, rank


def strength(hand: Sequence[Card], lance: Lance, kings: Kings) -> float:
    """The probability that the hand beats one random opposing hand in the lance.

    The opposing hand is drawn from the 36 cards the player does not hold, among
    the hands that take part in the lance: those with pares in pares, with juego
    in juego, and without juego in punto. A tie counts as half a win, since who
    wins it depends on the seats. A hand that takes no part has strength 0.
    """
    return _strength(tuple(sorted(rank(card, kings) for card in hand)), lance, kings)


@cache
def _strength(ranks: tuple[int, ...], lance: Lance, kings: Kings) -> float:
    # Only ranks matter, so hands are enumerated as multisets of ranks, each
    # weighted by the number of ways of drawing it.
    own = lance_key(lance, _cards(ranks), kings)
    if own is None:
        return 0.0
    left = Counter(rank(card, kings) for card in full_deck())
    left.subtract(ranks)
    wins = total = 0.0
    for other in combinations_with_replacement(sorted(left), 4):
        ways = prod(comb(left[r], n) for r, n in Counter(other).items())
        key = lance_key(lance, _cards(other), kings)
        if not ways or key is None:
            continue
        juego = lance_key(Lance.JUEGO, _cards(other), kings) is not None
        if lance is Lance.PUNTO and juego:
            continue
        total += ways
        wins += ways * (1.0 if own > key else 0.5 if own == key else 0.0)
    return wins / total


def _cards(ranks: Sequence[int]) -> list[Card]:
    # A card whose number is a rank has that rank, with either kings option.
    return [Card(r, Suit.OROS) for r in ranks]
