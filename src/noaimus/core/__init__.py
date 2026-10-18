"""The rules engine run by the Rust core in core/, for search and training.

`FastGame` has the interface of `noaimus.engine.Game` and plays the same games:
the same seed deals the same cards, and the same actions lead to the same states.
The Python engine stays the readable reference; tests check that the two agree.
Search code that needs speed works on `FastGame.raw`, with actions as integer codes.
"""

import secrets
from collections.abc import Sequence

from noaimus._core import RawGame, RawPosition, play_random
from noaimus.engine import (
    Action,
    Award,
    Bet,
    Card,
    Discard,
    Envido,
    GameConfig,
    IllegalActionError,
    Kings,
    Lance,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
    full_deck,
)
from noaimus.env.observation import Discarded, Observation

# A card's index in the core is its index here.
CARDS: tuple[Card, ...] = tuple(full_deck())
_INDEX = {card: i for i, card in enumerate(CARDS)}
_LANCES = tuple(Lance)
_PHASES = tuple(Phase)
_KINDS: tuple[type, ...] = (Mus, NoMus, Discard, Paso, Envido, Ordago, Quiero, NoQuiero)
_SIMPLE = {
    kind: code for code, kind in enumerate(_KINDS) if kind not in (Discard, Envido)
}


def encode(action: Action) -> int:
    """The core's code for an action."""
    match action:
        case Discard(cards):
            return 2 | sum(1 << _INDEX[card] for card in cards) << 4
        case Envido(stones):
            return 4 | stones << 4
        case _:
            return _SIMPLE[type(action)]


def decode(code: int) -> Action:
    """The action a core code stands for."""
    kind, arg = _KINDS[code & 0xF], code >> 4
    if kind is Discard:
        return Discard(frozenset(card for i, card in enumerate(CARDS) if arg >> i & 1))
    if kind is Envido:
        return Envido(arg)
    action: Action = kind()
    return action


def seed_key(seed: int | None) -> list[int]:
    """The seed as `random.Random` uses it: its absolute value in 32-bit words.

    A seed of None is drawn at random, as `random.Random(None)` would.
    """
    n = abs(seed) if seed is not None else secrets.randbits(128)
    words = [
        (n >> shift) & 0xFFFFFFFF for shift in range(0, max(n.bit_length(), 1), 32)
    ]
    return words


def position(observation: Observation) -> RawPosition:
    """What the observing seat knows, as the core's search takes it."""
    o = observation
    history = [
        (move.seat, 8 | move.action.count << 4)
        if isinstance(move.action, Discarded)
        else (move.seat, encode(move.action))
        for move in o.history
    ]
    return RawPosition(
        o.kings is Kings.EIGHT,
        o.target,
        o.scores,
        o.mano,
        o.seat,
        [_INDEX[card] for card in o.hand],
        history,
        [sum(1 << _INDEX[card] for card in cards) for cards in o.discards],
        o.pares_declared,
        o.juego_declared,
    )


class FastGame:
    """A game in the Rust core, with the interface of `noaimus.engine.Game`."""

    def __init__(
        self,
        config: GameConfig | None = None,
        seed: int | None = None,
        *,
        stock: Sequence[Card] | None = None,
    ) -> None:
        if stock is not None and sorted(map(_INDEX.__getitem__, stock)) != list(
            range(len(CARDS))
        ):
            raise ValueError("the stock must hold each of the 40 cards once")
        self.config = config or GameConfig()
        self.raw = RawGame(
            self.config.kings is Kings.EIGHT,
            self.config.target,
            self.config.starting_score,
            self.config.starting_mano,
            seed_key(seed),
            None if stock is None else [_INDEX[card] for card in stock],
        )
        self.actions: list[tuple[int, Action]] = []

    def clone(self) -> "FastGame":
        """An independent copy, which deals the same cards from here on."""
        copy = object.__new__(FastGame)
        copy.config, copy.raw = self.config, self.raw.copy()
        copy.actions = list(self.actions)
        return copy

    @property
    def current_player(self) -> int | None:
        return self.raw.current_player

    def legal_actions(self) -> tuple[Action, ...]:
        return tuple(decode(code) for code in self.raw.legal_actions())

    def step(self, action: Action) -> None:
        """Apply the current player's action."""
        seat = self.raw.current_player
        try:
            code = encode(action)
            self.raw.step(code)
        except (KeyError, ValueError, OverflowError, TypeError) as error:
            raise IllegalActionError(f"{action} is not legal in this state") from error
        assert seat is not None
        self.actions.append((seat, action))

    @property
    def phase(self) -> Phase:
        return _PHASES[self.raw.phase]

    @property
    def lance(self) -> Lance | None:
        lance = self.raw.lance
        return None if lance is None else _LANCES[lance]

    @property
    def bet(self) -> Bet | None:
        bet = self.raw.bet
        return None if bet is None else Bet(*bet)

    @property
    def pots(self) -> dict[Lance, int]:
        return {_LANCES[lance]: pot for lance, pot in self.raw.pots}

    @property
    def scores(self) -> list[int]:
        return list(self.raw.scores)

    @property
    def mano(self) -> int:
        return self.raw.mano

    @property
    def winner(self) -> int | None:
        return self.raw.winner

    @property
    def hand_number(self) -> int:
        return self.raw.hand_number

    @property
    def hands(self) -> list[tuple[Card, ...]]:
        return [tuple(CARDS[i] for i in hand) for hand in self.raw.hands]

    @property
    def awards(self) -> list[Award]:
        return [
            Award(hand, _LANCES[lance], pair, stones)
            for hand, lance, pair, stones in self.raw.awards()
        ]

    @property
    def discard_counts(self) -> list[dict[int, int]]:
        return [dict(counts) for counts in self.raw.discard_counts]

    @property
    def pares_declared(self) -> tuple[bool, ...] | None:
        declared = self.raw.pares_declared
        return None if declared is None else tuple(declared)

    @property
    def juego_declared(self) -> tuple[bool, ...] | None:
        declared = self.raw.juego_declared
        return None if declared is None else tuple(declared)

    @property
    def stock(self) -> list[Card]:
        """The cards still to be drawn, top card first."""
        return [CARDS[i] for i in self.raw.stock]

    @property
    def pile(self) -> list[Card]:
        """The discarded cards, in the order they were thrown."""
        return [CARDS[i] for i in self.raw.pile]


__all__ = [
    "CARDS",
    "FastGame",
    "decode",
    "encode",
    "play_random",
    "position",
    "seed_key",
]
