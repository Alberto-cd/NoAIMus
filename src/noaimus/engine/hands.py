"""Hand comparison for the four lances.

See "The four lances" in docs/RULES.md.
"""

from collections import Counter
from collections.abc import Sequence
from enum import Enum, IntEnum

from noaimus.engine.cards import Card, Kings, rank, value

# Juego totals from worst to best.
_JUEGO_ORDER = (33, 34, 35, 36, 37, 40, 32, 31)


class Lance(Enum):
    GRANDE = "grande"
    CHICA = "chica"
    PARES = "pares"
    JUEGO = "juego"
    PUNTO = "punto"


class ParesKind(IntEnum):
    """The pares combinations. The value is both the strength and the bonus."""

    PAR = 1
    MEDIAS = 2
    DUPLES = 3


def turn_order(first: int) -> tuple[int, ...]:
    """The four seats in turn order, starting with `first`."""
    return tuple((first + i) % 4 for i in range(4))


def pair_of(seat: int) -> int:
    """The pair a seat belongs to. Partners sit opposite each other."""
    return seat % 2


def points(hand: Sequence[Card], kings: Kings) -> int:
    """The sum of the point values of the cards."""
    return sum(value(card, kings) for card in hand)


def pares(
    hand: Sequence[Card], kings: Kings
) -> tuple[ParesKind, tuple[int, ...]] | None:
    """The pares combination in the hand and the ranks that form it, highest first."""
    counts = Counter(rank(card, kings) for card in hand)
    paired = sorted((r for r, n in counts.items() if n >= 2), reverse=True)
    if not paired:
        return None
    if len(paired) == 2:
        return ParesKind.DUPLES, tuple(paired)
    count = counts[paired[0]]
    if count == 4:
        return ParesKind.DUPLES, (paired[0], paired[0])
    kind = ParesKind.MEDIAS if count == 3 else ParesKind.PAR
    return kind, (paired[0],)


def lance_key(
    lance: Lance, hand: Sequence[Card], kings: Kings
) -> tuple[int, ...] | None:
    """How good the hand is in the lance: the greater key wins.

    None if the hand takes no part in the lance, for lack of pares or juego.
    """
    match lance:
        case Lance.GRANDE:
            return tuple(sorted((rank(card, kings) for card in hand), reverse=True))
        case Lance.CHICA:
            return tuple(-r for r in sorted(rank(card, kings) for card in hand))
        case Lance.PARES:
            found = pares(hand, kings)
            return None if found is None else (found[0], *found[1])
        case Lance.JUEGO:
            total = points(hand, kings)
            return (_JUEGO_ORDER.index(total),) if total >= 31 else None
        case Lance.PUNTO:
            return (points(hand, kings),)


def lance_bonus(lance: Lance, hand: Sequence[Card], kings: Kings) -> int:
    """The stones the hand itself is worth to the pair that wins the lance."""
    match lance:
        case Lance.PARES:
            found = pares(hand, kings)
            return 0 if found is None else int(found[0])
        case Lance.JUEGO:
            total = points(hand, kings)
            if total < 31:
                return 0
            return 3 if total == 31 else 2
        case _:
            return 0


def lance_winner(
    lance: Lance, hands: Sequence[Sequence[Card]], mano: int, kings: Kings
) -> int | None:
    """The seat holding the best hand in the lance, or None if no hand takes part.

    Ties are won by the player closest to the mano in turn order.
    """
    winner = None
    best: tuple[int, ...] | None = None
    for seat in turn_order(mano):
        key = lance_key(lance, hands[seat], kings)
        if key is not None and (best is None or key > best):
            winner, best = seat, key
    return winner
