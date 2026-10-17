"""Cards, actions and results as text, for the terminal and for replays.

Cards are written as their number, or A, S, C, R for as, sota, caballo and rey.
Suits never matter, so they are left out.
"""

from collections.abc import Iterable

from noaimus.engine import (
    Action,
    Award,
    Card,
    Discard,
    Envido,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Quiero,
)
from noaimus.env.observation import Discarded, PublicAction

_SYMBOLS = {1: "A", 10: "S", 11: "C", 12: "R"}


def card_text(card: Card) -> str:
    return _SYMBOLS.get(card.number, str(card.number))


def hand_text(cards: Iterable[Card]) -> str:
    """The cards from highest number to lowest."""
    ordered = sorted(cards, key=lambda card: card.number, reverse=True)
    return " ".join(card_text(card) for card in ordered)


def action_text(action: Action | PublicAction, staked: int = 0) -> str:
    """The action as said at the table.

    `staked` is the bet open when the action was taken, so that a raise reads as
    one rather than as a second opening bet.
    """
    match action:
        case Mus():
            return "mus"
        case NoMus():
            return "no mus"
        case Discard(cards):
            return f"discards {hand_text(cards)}"
        case Discarded(count):
            return f"discards {count}"
        case Paso():
            return "paso"
        case Envido(stones) if staked:
            return f"{stones} más (to {staked + stones})"
        case Envido(stones):
            return f"envido {stones}"
        case Ordago():
            return "órdago"
        case Quiero():
            return "quiero"
        case NoQuiero():
            return "no quiero"


def award_text(award: Award) -> str:
    return f"pair {award.pair} +{award.stones} ({award.lance.value})"
