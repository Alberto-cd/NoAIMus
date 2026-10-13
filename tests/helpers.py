"""Shorthand for setting up deals in tests.

Cards are written as their number, or A, S, C, R for as, sota, caballo and rey:
"R R C 7" is two kings, a caballo and a seven. Suits never matter, so they are
assigned automatically.
"""

from collections import Counter
from typing import Any

from noaimus.engine import (
    Action,
    Card,
    Discard,
    Game,
    GameConfig,
    Kings,
    NoMus,
    Paso,
    Suit,
    full_deck,
)
from noaimus.env import Environment

_NUMBERS = {"A": 1, "S": 10, "C": 11, "R": 12}
_SUITS = list(Suit)


# Seat 0 wins grande and pares, seat 1 wins chica, seat 3 wins juego with 31.
# Pares are held by seats 0 and 1; juego by seats 0 (37) and 3.
STANDARD = ("R R C 7", "A A 4 5", "S 7 6 5", "R C S A")

# No one has pares or juego. Seat 0 wins grande and punto, seat 2 wins chica.
NOTHING = ("R 7 6 5", "C 7 6 4", "S 5 4 A", "7 6 5 4")


def _number(symbol: str) -> int:
    return _NUMBERS.get(symbol) or int(symbol)


def cards(*texts: str) -> list[list[Card]]:
    """One list of cards per text, never using the same card twice."""
    used: Counter[int] = Counter()
    result = []
    for text in texts:
        hand = []
        for symbol in text.split():
            number = _number(symbol)
            hand.append(Card(number, _SUITS[used[number]]))
            used[number] += 1
        result.append(hand)
    return result


def hand(text: str) -> list[Card]:
    return cards(text)[0]


def _setup(
    hands: tuple[str, ...],
    mano: int = 0,
    top: str = "",
    kings: Kings = Kings.EIGHT,
    target: int = 40,
    score: tuple[int, int] = (0, 0),
) -> tuple[GameConfig, list[Card]]:
    *dealt, drawn = cards(*hands, top)
    stock = [card for i in range(4) for card in dealt[(mano + i) % 4]] + drawn
    stock += [card for card in full_deck() if card not in stock]
    config = GameConfig(
        kings=kings, target=target, starting_score=score, starting_mano=mano
    )
    return config, stock


def deal(*hands: str, **options: Any) -> Game:
    """A game in which seat i is dealt `hands[i]` and `top` is drawn next.

    The options are `mano`, `top`, `kings`, `target` and `score`.
    """
    config, stock = _setup(hands, **options)
    return Game(config, seed=0, stock=stock)


def table(*hands: str, **options: Any) -> Environment:
    """Like `deal`, as an environment."""
    config, stock = _setup(hands, **options)
    return Environment(config, seed=0, stock=stock)


def play(game: Game, *actions: Action) -> None:
    for action in actions:
        game.step(action)


def passes(game: Game, count: int) -> None:
    play(game, *[Paso()] * count)


def lances(*hands: str, **options: Any) -> Game:
    """Like `deal`, with the mus phase already over."""
    game = deal(*hands, **options)
    game.step(NoMus())
    return game


def discard(game: Game, text: str) -> Discard:
    """The current player's discard of the cards in `text`."""
    assert game.current_player is not None
    held = list(game.hands[game.current_player])
    chosen = []
    for symbol in text.split():
        card = next(c for c in held if c.number == _number(symbol))
        held.remove(card)
        chosen.append(card)
    return Discard(frozenset(chosen))


def numbers(game: Game, seat: int) -> list[int]:
    return sorted(card.number for card in game.hands[seat])


def all_cards(game: Game) -> list[Card]:
    """Every card in the game, wherever it is."""
    held = [card for hand in game.hands for card in hand]
    return held + game._stock + game._pile
