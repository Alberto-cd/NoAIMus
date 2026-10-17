"""The Spanish deck, and each card's rank and point value.

See "Players and deck" in docs/RULES.md.
"""

from dataclasses import dataclass
from enum import Enum

NUMBERS = (1, 2, 3, 4, 5, 6, 7, 10, 11, 12)


class Suit(Enum):
    OROS = "oros"
    COPAS = "copas"
    ESPADAS = "espadas"
    BASTOS = "bastos"


class Kings(Enum):
    """The kings option: whether 3s count as kings and 2s as aces."""

    EIGHT = "8 reyes"
    FOUR = "4 reyes"


@dataclass(frozen=True, slots=True)
class Card:
    number: int
    suit: Suit

    def __post_init__(self) -> None:
        if self.number not in NUMBERS:
            raise ValueError(f"no card has the number {self.number}")


def full_deck() -> list[Card]:
    """The 40 cards, in a fixed order."""
    return [Card(number, suit) for suit in Suit for number in NUMBERS]


def rank(card: Card, kings: Kings) -> int:
    """The card's rank for grande, chica and pares; a higher rank is a higher card."""
    if kings is Kings.EIGHT:
        if card.number == 3:
            return 12
        if card.number == 2:
            return 1
    return card.number


def value(card: Card, kings: Kings) -> int:
    """The card's point value for juego and punto."""
    return min(rank(card, kings), 10)
