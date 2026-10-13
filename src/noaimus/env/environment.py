"""The environment: a game seen through observations.

See docs/ENVIRONMENT.md.
"""

from collections.abc import Sequence

from noaimus.engine import (
    Action,
    Card,
    Discard,
    Game,
    GameConfig,
    NoQuiero,
)
from noaimus.env.observation import (
    Discarded,
    HandSummary,
    Move,
    Observation,
    PublicAction,
)


class Environment:
    """A game that hands each player only what that player may know.

    `game` is the engine underneath, with every hand visible. It is there for the
    runner and for tests; an agent is given observations and nothing else.
    """

    def __init__(
        self,
        config: GameConfig | None = None,
        seed: int | None = None,
        *,
        stock: Sequence[Card] | None = None,
    ) -> None:
        self.game = Game(config, seed, stock=stock)
        # One summary per hand that has ended, in order.
        self.summaries: list[HandSummary] = []
        self._history: list[Move] = []
        self._discards: list[list[frozenset[Card]]] = [[] for _ in range(4)]

    @property
    def current_player(self) -> int | None:
        """The seat that acts next, or None once the game is over."""
        return self.game.current_player

    def observation(self) -> Observation:
        """What the current player knows."""
        game = self.game
        seat = game.current_player
        if seat is None:
            raise ValueError("the game is over, so no one is to act")
        return Observation(
            seat=seat,
            hand=game.hands[seat],
            mano=game.mano,
            kings=game.config.kings,
            target=game.config.target,
            scores=(game.scores[0], game.scores[1]),
            hand_number=game.hand_number,
            phase=game.phase,
            lance=game.lance,
            bet=game.bet,
            pots=game.pots,
            pares_declared=game.pares_declared,
            juego_declared=game.juego_declared,
            history=tuple(self._history),
            discards=tuple(self._discards[seat]),
            legal_actions=game.legal_actions(),
        )

    def step(self, action: Action) -> None:
        """Apply the current player's action."""
        game = self.game
        seat = game.current_player
        if seat is None:
            raise ValueError("the game is over, so no one is to act")
        hand_number, mano, lance = game.hand_number, game.mano, game.lance
        # Only a discard changes the hands, and a discard never ends a hand.
        hands = tuple(game.hands)
        counted = len(game.awards)
        game.step(action)

        public: PublicAction
        if isinstance(action, Discard):
            self._discards[seat].append(action.cards)
            public = Discarded(len(action.cards))
        else:
            public = action
        self._history.append(Move(seat, public, lance))

        if game.winner is None and game.hand_number == hand_number:
            return
        awards = tuple(game.awards[counted:])
        # A rejected bet that reaches the target ends the game before the count.
        unseen = (
            game.winner is not None
            and isinstance(action, NoQuiero)
            and len(awards) == 1
        )
        self.summaries.append(
            HandSummary(
                hand_number=hand_number,
                mano=mano,
                hands=None if unseen else hands,
                awards=tuple(a for a in game.awards if a.hand == hand_number),
                scores=(game.scores[0], game.scores[1]),
                winner=game.winner,
            )
        )
        self._history = []
        self._discards = [[] for _ in range(4)]
