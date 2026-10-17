"""What a player legitimately knows.

See "Observations" in docs/ENVIRONMENT.md.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from noaimus.engine import (
    Action,
    Award,
    Bet,
    Card,
    Envido,
    Kings,
    Lance,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
)


@dataclass(frozen=True, slots=True)
class Discarded:
    """A discard as the table sees it: how many cards, not which."""

    count: int


type PublicAction = Mus | NoMus | Discarded | Paso | Envido | Ordago | Quiero | NoQuiero


@dataclass(frozen=True, slots=True)
class Move:
    """An action taken at the table."""

    seat: int
    action: PublicAction
    # The lance being bet, or None during the mus phase.
    lance: Lance | None


@dataclass(frozen=True, slots=True)
class Observation:
    """The game as seen from one seat, when it is that seat's turn.

    Seats and pairs are numbered as in the engine: seats 0 and 2 are pair 0, seats
    1 and 3 are pair 1.
    """

    seat: int
    hand: tuple[Card, ...]
    mano: int
    kings: Kings
    target: int
    scores: tuple[int, int]
    hand_number: int
    phase: Phase
    lance: Lance | None
    # The bet waiting for an answer, if any.
    bet: Bet | None
    # Per lance closed, what its winner collects besides hand bonuses.
    pots: Mapping[Lance, int]
    # By seat, who declared pares and juego; None until the declaration is made.
    pares_declared: tuple[bool, ...] | None
    juego_declared: tuple[bool, ...] | None
    # Every action of the current hand, in order.
    history: tuple[Move, ...]
    # The cards this seat threw away in each mus round of the current hand.
    discards: tuple[frozenset[Card], ...]
    # Every action the engine accepts now. Submitting any other is an error.
    legal_actions: tuple[Action, ...]


@dataclass(frozen=True, slots=True)
class HandSummary:
    """What everyone at the table knows once a hand is over."""

    hand_number: int
    mano: int
    # The four hands by seat. None if the game ended on a rejected bet, in which
    # case they were never shown.
    hands: tuple[tuple[Card, ...], ...] | None
    awards: tuple[Award, ...]
    scores: tuple[int, int]
    # The pair that won the game on this hand, if any.
    winner: int | None
