"""A game of mus: the deal, the mus phase, the four betting rounds and the scoring.

See docs/RULES.md from "Structure of a hand" onwards.
"""

import random
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from itertools import combinations

from noaimus.engine.cards import Card, Kings, full_deck
from noaimus.engine.hands import (
    Lance,
    lance_bonus,
    lance_key,
    lance_winner,
    pair_of,
    turn_order,
)

_NEXT_LANCE = {
    Lance.GRANDE: Lance.CHICA,
    Lance.CHICA: Lance.PARES,
    Lance.PARES: Lance.JUEGO,
}


class IllegalActionError(ValueError):
    """An action was submitted that is not legal in the current state."""


@dataclass(frozen=True, slots=True)
class Mus:
    pass


@dataclass(frozen=True, slots=True)
class NoMus:
    pass


@dataclass(frozen=True, slots=True)
class Discard:
    cards: frozenset[Card]


@dataclass(frozen=True, slots=True)
class Paso:
    pass


@dataclass(frozen=True, slots=True)
class Envido:
    """Open a bet of `stones`, or raise the open bet by `stones`."""

    stones: int = 2


@dataclass(frozen=True, slots=True)
class Ordago:
    pass


@dataclass(frozen=True, slots=True)
class Quiero:
    pass


@dataclass(frozen=True, slots=True)
class NoQuiero:
    pass


type Action = Mus | NoMus | Discard | Paso | Envido | Ordago | Quiero | NoQuiero


class Phase(Enum):
    MUS = "mus"
    DISCARD = "discard"
    BETTING = "betting"
    FINISHED = "finished"


@dataclass(frozen=True, slots=True)
class GameConfig:
    kings: Kings = Kings.EIGHT
    target: int = 40
    starting_score: tuple[int, int] = (0, 0)
    # None draws the first mano from the seed.
    starting_mano: int | None = None

    def __post_init__(self) -> None:
        if self.target not in (30, 40):
            raise ValueError("the game target is 30 or 40 stones")
        if not all(0 <= score < self.target for score in self.starting_score):
            raise ValueError("a starting score is between 0 and the game target")
        if self.starting_mano is not None and self.starting_mano not in range(4):
            raise ValueError("seats are numbered 0 to 3")


@dataclass(frozen=True, slots=True)
class Bet:
    """A bet waiting for an answer from the opposing pair."""

    bettor: int
    # What the lance is played for if the bet is accepted. Unused for an órdago.
    stake: int
    # What the bettor's pair takes at once if the bet is rejected.
    standing: int
    ordago: bool = False


@dataclass(frozen=True, slots=True)
class Award:
    """Stones scored by a pair, in the order they were counted."""

    hand: int
    lance: Lance
    pair: int
    stones: int


class Game:
    """The state of one game, advanced one action at a time.

    Seats are numbered 0 to 3 in turn order; seats 0 and 2 are pair 0, seats 1 and 3
    are pair 1. The seed determines every deal, so a game can be replayed from its
    seed and `actions`.

    `stock` fixes the deck for the first hand, top card first. Cards are dealt four
    at a time, starting with the mano.
    """

    def __init__(
        self,
        config: GameConfig | None = None,
        seed: int | None = None,
        *,
        stock: Sequence[Card] | None = None,
    ) -> None:
        if stock is not None and sorted(stock, key=_card_order) != sorted(
            full_deck(), key=_card_order
        ):
            raise ValueError("the stock must hold each of the 40 cards once")
        self.config = config or GameConfig()
        self._rng = random.Random(seed)
        self.scores = list(self.config.starting_score)
        mano = self.config.starting_mano
        self.mano = self._rng.randrange(4) if mano is None else mano
        self.winner: int | None = None
        self.hand_number = 0
        self.actions: list[tuple[int, Action]] = []
        self.awards: list[Award] = []
        # The seats still to act, in order.
        self._queue: list[int] = []
        # The seats taking part in the current lance.
        self._players: list[int] = []
        self._start_hand(stock)

    @property
    def current_player(self) -> int | None:
        """The seat that acts next, or None once the game is over."""
        return self._queue[0] if self._queue else None

    @property
    def pots(self) -> dict[Lance, int]:
        """Per lance closed, what its winner collects besides hand bonuses."""
        return dict(self._pots)

    def legal_actions(self) -> tuple[Action, ...]:
        match self.phase:
            case Phase.MUS:
                return (Mus(), NoMus())
            case Phase.DISCARD:
                hand = self.hands[self._queue[0]]
                return tuple(
                    Discard(frozenset(cards))
                    for size in range(1, 5)
                    for cards in combinations(hand, size)
                )
            case Phase.BETTING:
                return self._legal_bets()
            case Phase.FINISHED:
                return ()

    def step(self, action: Action) -> None:
        """Apply the current player's action."""
        if action not in self.legal_actions():
            raise IllegalActionError(f"{action} is not legal in this state")
        seat = self._queue[0]
        self.actions.append((seat, action))
        match action:
            case Mus():
                self._queue.pop(0)
                if not self._queue:
                    self.phase = Phase.DISCARD
                    self._queue = list(turn_order(self.mano))
                    self.discard_counts.append({})
            case NoMus():
                self._start_lance(Lance.GRANDE)
            case Discard(cards):
                self._discard(seat, cards)
            case Paso():
                self._queue.pop(0)
                if not self._queue:
                    en_paso = self.lance in (Lance.GRANDE, Lance.CHICA)
                    self._close_lance(1 if en_paso else 0)
            case Envido(stones):
                previous = self.bet.stake if self.bet else 0
                self._open_bet(Bet(seat, previous + stones, max(previous, 1)))
            case Ordago():
                previous = self.bet.stake if self.bet else 0
                self._open_bet(Bet(seat, previous, max(previous, 1), ordago=True))
            case Quiero():
                self._accept_bet()
            case NoQuiero():
                self._queue.pop(0)
                if not self._queue:
                    self._reject_bet()

    def _start_hand(self, stock: Sequence[Card] | None = None) -> None:
        if stock is None:
            stock = full_deck()
            self._rng.shuffle(stock)
        # The top of the stock is the end of the list.
        self._stock = list(reversed(stock))
        self._pile: list[Card] = []
        self.hands: list[tuple[Card, ...]] = [()] * 4
        for seat in turn_order(self.mano):
            self.hands[seat] = self._draw(4)
        # Per mus round, the number of cards each seat discarded.
        self.discard_counts: list[dict[int, int]] = []
        self.pares_declared: tuple[bool, ...] | None = None
        self.juego_declared: tuple[bool, ...] | None = None
        self.lance: Lance | None = None
        self.bet: Bet | None = None
        # Per lance played, what its winner collects at the end besides hand bonuses.
        self._pots: dict[Lance, int] = {}
        self.phase = Phase.MUS
        self._queue = list(turn_order(self.mano))

    def _draw(self, count: int) -> tuple[Card, ...]:
        cards = []
        for _ in range(count):
            if not self._stock:
                self._stock, self._pile = self._pile, []
                self._rng.shuffle(self._stock)
            cards.append(self._stock.pop())
        return tuple(cards)

    def _discard(self, seat: int, cards: frozenset[Card]) -> None:
        self.hands[seat] = tuple(c for c in self.hands[seat] if c not in cards)
        # Sorted so that a later reshuffle does not depend on set iteration order.
        self._pile.extend(sorted(cards, key=_card_order))
        self.discard_counts[-1][seat] = len(cards)
        self._queue.pop(0)
        if not self._queue:
            for player in turn_order(self.mano):
                self.hands[player] += self._draw(4 - len(self.hands[player]))
            self.phase = Phase.MUS
            self._queue = list(turn_order(self.mano))

    def _start_lance(self, lance: Lance) -> None:
        self.phase = Phase.BETTING
        self.lance = lance
        self.bet = None
        kings = self.config.kings
        players = [
            seat
            for seat in turn_order(self.mano)
            if lance_key(lance, self.hands[seat], kings) is not None
        ]
        if lance is Lance.PARES:
            self.pares_declared = tuple(seat in players for seat in range(4))
        elif lance is Lance.JUEGO:
            self.juego_declared = tuple(seat in players for seat in range(4))
        if not players:
            # No one has pares: the lance is skipped. No one has juego: punto.
            self._start_lance(Lance.JUEGO if lance is Lance.PARES else Lance.PUNTO)
        elif len({pair_of(seat) for seat in players}) == 1:
            self._close_lance(0)
        else:
            self._players = players
            self._queue = list(players)

    def _legal_bets(self) -> tuple[Action, ...]:
        if self.bet is None:
            actions: list[Action] = [Paso()]
            staked = 0
        elif self.bet.ordago:
            return (Quiero(), NoQuiero())
        else:
            actions = [Quiero(), NoQuiero()]
            staked = self.bet.stake
        actions += [Envido(n) for n in range(2, self.config.target - staked + 1)]
        actions.append(Ordago())
        return tuple(actions)

    def _open_bet(self, bet: Bet) -> None:
        self.bet = bet
        self._queue = [
            seat
            for seat in turn_order(bet.bettor)
            if seat in self._players and pair_of(seat) != pair_of(bet.bettor)
        ]

    def _accept_bet(self) -> None:
        assert self.bet is not None and self.lance is not None
        if self.bet.ordago:
            pair = pair_of(self._lance_winner(self.lance))
            self._award(pair, self.config.target - self.scores[pair], self.lance)
        else:
            self._close_lance(self.bet.stake)

    def _reject_bet(self) -> None:
        assert self.bet is not None and self.lance is not None
        self._award(pair_of(self.bet.bettor), self.bet.standing, self.lance)
        if self.winner is None:
            self._close_lance(0)

    def _close_lance(self, pot: int) -> None:
        assert self.lance is not None
        self.bet = None
        # Winning punto is always worth 1 stone, on top of any accepted bet.
        self._pots[self.lance] = pot + (1 if self.lance is Lance.PUNTO else 0)
        if self.lance in _NEXT_LANCE:
            self._start_lance(_NEXT_LANCE[self.lance])
        else:
            self._score_hand()

    def _score_hand(self) -> None:
        for lance, pot in self._pots.items():
            pair = pair_of(self._lance_winner(lance))
            bonuses = sum(
                lance_bonus(lance, self.hands[seat], self.config.kings)
                for seat in (pair, pair + 2)
            )
            if pot + bonuses:
                self._award(pair, pot + bonuses, lance)
            if self.winner is not None:
                return
        self.mano = (self.mano + 1) % 4
        self.hand_number += 1
        self._start_hand()

    def _lance_winner(self, lance: Lance) -> int:
        winner = lance_winner(lance, self.hands, self.mano, self.config.kings)
        assert winner is not None
        return winner

    def _award(self, pair: int, stones: int, lance: Lance) -> None:
        self.awards.append(Award(self.hand_number, lance, pair, stones))
        # Stones beyond the target are ignored.
        self.scores[pair] = min(self.scores[pair] + stones, self.config.target)
        if self.scores[pair] == self.config.target:
            self.winner = pair
            self.phase = Phase.FINISHED
            self.bet = None
            self._queue = []


def _card_order(card: Card) -> tuple[str, int]:
    return card.suit.value, card.number
