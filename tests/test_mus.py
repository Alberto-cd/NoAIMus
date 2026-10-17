import pytest

from helpers import STANDARD, all_cards, deal, discard, numbers, play
from noaimus.engine import (
    Discard,
    IllegalActionError,
    Lance,
    Mus,
    NoMus,
    Paso,
    Phase,
    full_deck,
)


def test_each_player_is_dealt_four_cards() -> None:
    game = deal(*STANDARD, mano=2)
    assert [numbers(game, seat) for seat in range(4)] == [
        [7, 11, 12, 12],
        [1, 1, 4, 5],
        [5, 6, 7, 10],
        [1, 10, 11, 12],
    ]
    assert len(set(all_cards(game))) == 40


@pytest.mark.parametrize("mano", range(4))
def test_the_mano_speaks_first_and_the_rest_follow_in_turn_order(mano: int) -> None:
    game = deal(*STANDARD, mano=mano)
    assert game.phase is Phase.MUS
    spoke = []
    for _ in range(4):
        spoke.append(game.current_player)
        game.step(Mus())
    assert spoke == [(mano + i) % 4 for i in range(4)]


def test_in_the_mus_phase_a_player_says_mus_or_no_hay_mus() -> None:
    game = deal(*STANDARD)
    assert game.legal_actions() == (Mus(), NoMus())
    with pytest.raises(IllegalActionError):
        game.step(Paso())


def test_one_no_hay_mus_ends_the_phase_with_the_cards_everyone_holds() -> None:
    game = deal(*STANDARD)
    hands = list(game.hands)
    play(game, Mus(), Mus(), NoMus())
    assert game.phase is Phase.BETTING
    assert game.lance is Lance.GRANDE
    assert game.hands == hands


def test_if_all_four_say_mus_each_discards_between_one_and_four_cards() -> None:
    game = deal(*STANDARD)
    play(game, Mus(), Mus(), Mus(), Mus())
    assert game.phase is Phase.DISCARD
    assert game.current_player == 0
    options = game.legal_actions()
    assert len(options) == len(set(options)) == 15
    for option in options:
        assert isinstance(option, Discard)
        assert 1 <= len(option.cards) <= 4
        assert option.cards <= set(game.hands[0])
    with pytest.raises(IllegalActionError):
        game.step(Discard(frozenset()))
    with pytest.raises(IllegalActionError):
        game.step(Discard(frozenset(game.hands[1][:1])))


def test_each_player_is_dealt_as_many_cards_as_they_discarded() -> None:
    game = deal(*STANDARD, top="4 4 6 6 6")
    play(game, Mus(), Mus(), Mus(), Mus())
    play(game, discard(game, "7"))
    play(game, discard(game, "4 5"))
    play(game, discard(game, "S"))
    play(game, discard(game, "A"))
    assert [numbers(game, seat) for seat in range(4)] == [
        [4, 11, 12, 12],
        [1, 1, 4, 6],
        [5, 6, 6, 7],
        [6, 10, 11, 12],
    ]
    assert sorted(all_cards(game), key=repr) == sorted(full_deck(), key=repr)


def test_how_many_cards_each_player_discarded_is_recorded() -> None:
    game = deal(*STANDARD)
    play(game, Mus(), Mus(), Mus(), Mus())
    play(game, discard(game, "7"))
    play(game, discard(game, "4 5"))
    play(game, discard(game, "S 7 6 5"))
    play(game, discard(game, "A"))
    assert game.discard_counts == [{0: 1, 1: 2, 2: 4, 3: 1}]


@pytest.mark.parametrize("mano", range(4))
def test_the_mus_phase_starts_again_after_the_discards(mano: int) -> None:
    game = deal(*STANDARD, mano=mano)
    play(game, Mus(), Mus(), Mus(), Mus())
    for _ in range(4):
        game.step(game.legal_actions()[0])
    assert game.phase is Phase.MUS
    assert game.current_player == mano
    play(game, Mus(), Mus(), Mus(), Mus())
    assert len(game.discard_counts) == 2


def test_when_the_stock_runs_out_the_discards_are_shuffled_into_a_new_one() -> None:
    game = deal(*STANDARD)
    # Each round uses 16 of the 24 cards left after the deal, so the second
    # round exhausts the stock.
    for stock_left in (8, 24, 8):
        play(game, Mus(), Mus(), Mus(), Mus())
        for seat in range(4):
            game.step(Discard(frozenset(game.hands[seat])))
        assert len(game._stock) == stock_left
        assert all(len(hand) == 4 for hand in game.hands)
        assert sorted(all_cards(game), key=repr) == sorted(full_deck(), key=repr)
    game.step(NoMus())
    assert game.lance is Lance.GRANDE
