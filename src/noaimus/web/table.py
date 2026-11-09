"""A game told as frames: snapshots of the table that the browser steps through.

A frame is plain JSON. There is one for the deal of every hand, one after every
action, and one for the showdown that ends each hand, which shows the hands as
they were when the hand was scored.
"""

from typing import Any

from noaimus.engine import Action, Card, Discard
from noaimus.env import Discarded, Environment, action_text
from noaimus.runner.log import encode_action

type Frame = dict[str, Any]


class Table:
    """Steps a game and keeps every frame of it.

    `viewer` is the seat the frames are seen from: the other hands stay face down
    until the table is shown them. None shows every hand face up.
    """

    def __init__(self, environment: Environment, viewer: int | None = None) -> None:
        self.environment = environment
        self.viewer = viewer
        self.frames: list[Frame] = []
        # The current hand's moves, as the viewer saw them.
        self._log: list[dict[str, Any]] = []
        self.frames.append(self._frame())

    def step(self, action: Action) -> None:
        """Take the current player's action and add the frames it leads to."""
        environment = self.environment
        game = environment.game
        seat = environment.current_player
        assert seat is not None
        hands_over = len(environment.summaries)
        before = self._frame()
        hands = tuple(game.hands)
        staked = game.bet.stake if game.bet else 0
        environment.step(action)

        shown: Action | Discarded = action
        if isinstance(action, Discard) and not self._sees(seat):
            shown = Discarded(len(action.cards))
        last = {
            "seat": seat,
            "kind": encode_action(action)["action"],
            "text": action_text(shown, staked),
        }
        self._log.append({**last, "lance": before["lance"] or "mus"})

        summaries = environment.summaries[hands_over:]
        if not summaries:
            self.frames.append(self._frame(last))
            return
        summary = summaries[0]
        if self.viewer is None:
            shown_hands = [_cards(hand) for hand in hands]
        elif summary.hands is not None:
            shown_hands = [_cards(hand) for hand in summary.hands]
        else:
            shown_hands = before["hands"]
        self.frames.append(
            {
                **before,
                "phase": "showdown",
                "turn": None,
                "bet": None,
                "hands": shown_hands,
                "last": last,
                "log": list(self._log),
                "awards": [
                    {"lance": a.lance.value, "pair": a.pair, "stones": a.stones}
                    for a in summary.awards
                ],
                "scores": list(summary.scores),
                "winner": summary.winner,
                "moves": len(game.actions),
            }
        )
        self._log = []
        if summary.winner is None:
            self.frames.append(self._frame())

    def _sees(self, seat: int) -> bool:
        return self.viewer is None or seat == self.viewer

    def _frame(self, last: dict[str, Any] | None = None) -> Frame:
        game = self.environment.game
        bet = game.bet
        return {
            "hand": game.hand_number,
            "mano": game.mano,
            "scores": list(game.scores),
            "phase": game.phase.value,
            "lance": game.lance.value if game.lance else None,
            "turn": game.current_player,
            "bet": None
            if bet is None
            else {
                "bettor": bet.bettor,
                "stake": bet.stake,
                "standing": bet.standing,
                "ordago": bet.ordago,
            },
            "pots": {lance.value: stones for lance, stones in game.pots.items()},
            "declared": {
                "pares": _listed(game.pares_declared),
                "juego": _listed(game.juego_declared),
            },
            "hands": [
                _cards(hand) if self._sees(seat) else [None] * len(hand)
                for seat, hand in enumerate(game.hands)
            ],
            "last": last,
            "log": list(self._log),
            "awards": [],
            "winner": game.winner,
            # How many actions the game has seen: the position of the frame.
            "moves": len(game.actions),
        }


def encode_card(card: Card) -> dict[str, Any]:
    return {"number": card.number, "suit": card.suit.value}


def _cards(hand: tuple[Card, ...]) -> list[dict[str, Any] | None]:
    """The cards from highest number to lowest, as the terminal shows them."""
    ordered = sorted(hand, key=lambda card: card.number, reverse=True)
    return [encode_card(card) for card in ordered]


def _listed(flags: tuple[bool, ...] | None) -> list[bool] | None:
    return None if flags is None else list(flags)
