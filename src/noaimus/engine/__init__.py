"""Rules engine: game state, legal actions, transitions and scoring.

Depends on the standard library only. See docs/RULES.md for the specification.
"""

from noaimus.engine.cards import NUMBERS, Card, Kings, Suit, full_deck, rank, value
from noaimus.engine.game import (
    Action,
    Award,
    Bet,
    Discard,
    Envido,
    Game,
    GameConfig,
    IllegalActionError,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
)
from noaimus.engine.hands import (
    Lance,
    ParesKind,
    lance_bonus,
    lance_key,
    lance_winner,
    pair_of,
    pares,
    points,
    turn_order,
)

__all__ = [
    "NUMBERS",
    "Action",
    "Award",
    "Bet",
    "Card",
    "Discard",
    "Envido",
    "Game",
    "GameConfig",
    "IllegalActionError",
    "Kings",
    "Lance",
    "Mus",
    "NoMus",
    "NoQuiero",
    "Ordago",
    "ParesKind",
    "Paso",
    "Phase",
    "Quiero",
    "Suit",
    "full_deck",
    "lance_bonus",
    "lance_key",
    "lance_winner",
    "pair_of",
    "pares",
    "points",
    "rank",
    "turn_order",
    "value",
]
