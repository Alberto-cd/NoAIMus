"""Observations as vectors and actions as indices, for neural agents.

See "Encoding" in docs/ENVIRONMENT.md. Every number in an encoded observation has
a name, in `FEATURES`, so an attribution over the vector can be read by a human.

The encoding is from the point of view of the seat that acts. The other seats are
named by where they sit from it: `next` speaks after it, then its `partner`, then
`previous`. Cards are counted by rank, never by suit or number, so hands that the
rules cannot tell apart encode the same: in 8 reyes a 3 is a king and a 2 an as.
"""

from collections.abc import Iterator
from itertools import combinations

import numpy as np
import numpy.typing as npt

from noaimus.engine import (
    Action,
    Card,
    Discard,
    Envido,
    Kings,
    Lance,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    ParesKind,
    Paso,
    Phase,
    Quiero,
    lance_key,
    pares,
    points,
    rank,
)
from noaimus.env.observation import Discarded, Observation, PublicAction
from noaimus.env.strength import strength

# The other seats, by how far round the table they sit from the one acting.
SEATS = ("me", "next", "partner", "previous")
# Ranks as the text of a card of that rank: in 8 reyes there are no 2s or 3s.
_RANKS = {1: "A", 2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 10: "S"}
_RANKS |= {11: "C", 12: "R"}
_LANCES = tuple(Lance)
_POSITIONS = ("mano", "second", "third", "postre")
_KINDS = ("paso", "envido", "órdago", "quiero", "no quiero")
_PARES = {ParesKind.PAR: "par", ParesKind.MEDIAS: "medias"}
_PARES[ParesKind.DUPLES] = "duples"
# Normalisers: a score or a stake as a share of the largest target.
_MAX_TARGET = 40
# Mus rounds and cards counted up to these, then capped.
_ROUNDS = 4
_THROWN = 4


def _feature_names() -> Iterator[str]:
    yield "rules: 8 reyes"
    yield "rules: target 40"
    for position in _POSITIONS:
        yield f"seat: {position}"
    yield "score: us"
    yield "score: them"
    yield "phase: mus"
    yield "phase: discard"
    for lance in _LANCES:
        yield f"phase: {lance.value}"
    for symbol in _RANKS.values():
        yield f"hand: {symbol}"
    yield "hand: points"
    for name in _PARES.values():
        yield f"hand: {name}"
    yield "hand: juego"
    for lance in _LANCES:
        yield f"strength: {lance.value}"
    for symbol in _RANKS.values():
        yield f"thrown: {symbol}"
    yield "mus: rounds"
    for seat in SEATS:
        yield f"mus: {seat} discarded"
        yield f"mus: {seat} cut"
    for seat in SEATS[1:]:
        for declared in ("pares", "juego"):
            yield f"declared: {seat} has {declared}"
            yield f"declared: {seat} has no {declared}"
    for lance in _LANCES:
        for seat in SEATS:
            for kind in _KINDS:
                yield f"{lance.value}: {seat} {kind}"
            yield f"{lance.value}: {seat} raised"
        yield f"{lance.value}: pot"
    yield "bet: open"
    yield "bet: stake"
    yield "bet: standing"
    yield "bet: órdago"


FEATURES: tuple[str, ...] = tuple(_feature_names())
_INDEX = {name: i for i, name in enumerate(FEATURES)}


def encode(observation: Observation) -> npt.NDArray[np.float32]:
    """The observation as a vector of `len(FEATURES)` numbers, each in [0, 1].

    Counts and stones are scaled to that range: a score or a stake as a share of
    40 stones, a count of cards of a rank as a share of 4.
    """
    vector = np.zeros(len(FEATURES), dtype=np.float32)

    def put(name: str, value: float = 1.0) -> None:
        vector[_INDEX[name]] = value

    seen = observation
    me = seen.seat
    kings = seen.kings
    put("rules: 8 reyes", seen.kings is Kings.EIGHT)
    put("rules: target 40", seen.target == 40)
    put(f"seat: {_POSITIONS[(me - seen.mano) % 4]}")
    put("score: us", seen.scores[me % 2] / _MAX_TARGET)
    put("score: them", seen.scores[1 - me % 2] / _MAX_TARGET)
    if seen.phase is Phase.BETTING and seen.lance is not None:
        put(f"phase: {seen.lance.value}")
    elif seen.phase is Phase.DISCARD:
        put("phase: discard")
    elif seen.phase is Phase.MUS:
        put("phase: mus")

    hand = seen.hand
    for symbol, count in _rank_counts(hand, kings).items():
        put(f"hand: {symbol}", count / 4)
    put("hand: points", points(hand, kings) / _MAX_TARGET)
    combination = pares(hand, kings)
    if combination is not None:
        put(f"hand: {_PARES[combination[0]]}")
    put("hand: juego", lance_key(Lance.JUEGO, hand, kings) is not None)
    for lance in _LANCES:
        put(f"strength: {lance.value}", strength(hand, lance, kings))
    thrown = [card for cards in seen.discards for card in cards]
    for symbol, count in _rank_counts(thrown, kings).items():
        put(f"thrown: {symbol}", min(count, _THROWN) / _THROWN)

    discards = 0
    for move in seen.history:
        seat = SEATS[(move.seat - me) % 4]
        match move.action:
            case Discarded(count):
                discards += 1
                put(f"mus: {seat} discarded", count / 4)
            case NoMus():
                put(f"mus: {seat} cut")
            case Mus():
                pass
            case action if move.lance is not None:
                _count_bet(vector, move.lance, seat, action)
    put("mus: rounds", min(discards // 4, _ROUNDS) / _ROUNDS)

    for name, declared in (
        ("pares", seen.pares_declared),
        ("juego", seen.juego_declared),
    ):
        if declared is None:
            continue
        for offset in (1, 2, 3):
            has = declared[(me + offset) % 4]
            put(f"declared: {SEATS[offset]} has {'' if has else 'no '}{name}")
    for lance, stones in seen.pots.items():
        put(f"{lance.value}: pot", stones / _MAX_TARGET)

    bet = seen.bet
    if bet is not None:
        put("bet: open")
        put("bet: stake", bet.stake / _MAX_TARGET)
        put("bet: standing", bet.standing / _MAX_TARGET)
        put("bet: órdago", bet.ordago)
    return vector


def _count_bet(
    vector: npt.NDArray[np.float32],
    lance: Lance,
    seat: str,
    action: PublicAction,
) -> None:
    """Add one move of a lance to the vector."""
    match action:
        case Paso():
            kind = "paso"
        case Envido(stones):
            kind = "envido"
            vector[_INDEX[f"{lance.value}: {seat} raised"]] += stones / _MAX_TARGET
        case Ordago():
            kind = "órdago"
        case Quiero():
            kind = "quiero"
        case NoQuiero():
            kind = "no quiero"
        case _:
            raise ValueError(f"{action} is not a move of a lance")
    # A seat speaks at most a few times in a lance; each move counts a quarter.
    slot = _INDEX[f"{lance.value}: {seat} {kind}"]
    vector[slot] = min(vector[slot] + 0.25, 1.0)


def _rank_counts(cards: list[Card] | tuple[Card, ...], kings: Kings) -> dict[str, int]:
    counts: dict[str, int] = {}
    for card in cards:
        symbol = _RANKS[rank(card, kings)]
        counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def named(vector: npt.NDArray[np.float32]) -> dict[str, float]:
    """The features of an encoded observation that are not zero, by name."""
    return {FEATURES[i]: float(vector[i]) for i in np.flatnonzero(vector)}


# Actions. A discard is named by the places of the cards thrown in the hand as
# `ordered_hand` sorts it, so the same index throws the same kind of card.
_DISCARDS = tuple(
    places for size in range(1, 5) for places in combinations(range(4), size)
)
_BET_SIZES = range(2, _MAX_TARGET + 1)


def _action_names() -> Iterator[str]:
    yield "mus"
    yield "no mus"
    for places in _DISCARDS:
        yield "discard " + " ".join(str(place + 1) for place in places)
    yield "paso"
    for stones in _BET_SIZES:
        yield f"envido {stones}"
    yield "órdago"
    yield "quiero"
    yield "no quiero"


ACTIONS: tuple[str, ...] = tuple(_action_names())
_ACTION_INDEX = {name: i for i, name in enumerate(ACTIONS)}


def ordered_hand(observation: Observation) -> tuple[Card, ...]:
    """The hand from the highest rank to the lowest, as discards are numbered.

    Cards of the same rank are put in a fixed order by number and suit, so the
    order depends on the cards only.
    """
    kings = observation.kings
    return tuple(
        sorted(
            observation.hand,
            key=lambda card: (-rank(card, kings), -card.number, card.suit.value),
        )
    )


def action_index(action: Action, observation: Observation) -> int:
    """The index in `ACTIONS` of one of the observation's legal actions."""
    match action:
        case Mus():
            name = "mus"
        case NoMus():
            name = "no mus"
        case Discard(cards):
            hand = ordered_hand(observation)
            places = [hand.index(card) + 1 for card in sorted(cards, key=hand.index)]
            name = "discard " + " ".join(map(str, places))
        case Paso():
            name = "paso"
        case Envido(stones):
            name = f"envido {stones}"
        case Ordago():
            name = "órdago"
        case Quiero():
            name = "quiero"
        case NoQuiero():
            name = "no quiero"
    return _ACTION_INDEX[name]


def action_at(index: int, observation: Observation) -> Action:
    """The action at `index` in `ACTIONS`, for the observation's hand.

    The action is not checked against the legal ones: see `legal_mask`.
    """
    name = ACTIONS[index]
    if name.startswith("discard "):
        hand = ordered_hand(observation)
        places = name.removeprefix("discard ").split()
        return Discard(frozenset(hand[int(place) - 1] for place in places))
    if name.startswith("envido "):
        return Envido(int(name.removeprefix("envido ")))
    simple: dict[str, Action] = {
        "mus": Mus(),
        "no mus": NoMus(),
        "paso": Paso(),
        "órdago": Ordago(),
        "quiero": Quiero(),
        "no quiero": NoQuiero(),
    }
    return simple[name]


def legal_mask(observation: Observation) -> npt.NDArray[np.bool_]:
    """Which of `ACTIONS` are legal now."""
    mask = np.zeros(len(ACTIONS), dtype=np.bool_)
    for action in observation.legal_actions:
        mask[action_index(action, observation)] = True
    return mask
