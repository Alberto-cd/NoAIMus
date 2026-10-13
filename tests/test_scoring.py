import pytest

from helpers import NOTHING, STANDARD, all_cards, lances, passes, play
from noaimus.engine import (
    Award,
    Envido,
    Lance,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
)

GRANDE, CHICA, PARES, JUEGO, PUNTO = Lance


def test_a_hand_is_counted_in_lance_order() -> None:
    game = lances(*STANDARD)
    passes(game, 4 + 4 + 2 + 2)
    assert game.awards == [
        Award(hand=0, lance=GRANDE, pair=0, stones=1),
        Award(hand=0, lance=CHICA, pair=1, stones=1),
        Award(hand=0, lance=PARES, pair=0, stones=1),
        Award(hand=0, lance=JUEGO, pair=1, stones=3),
    ]
    assert game.scores == [2, 4]


def test_grande_and_chica_en_paso_are_worth_1_stone() -> None:
    game = lances(*NOTHING)
    passes(game, 4 + 4 + 4)
    assert game.awards[:2] == [Award(0, GRANDE, 0, 1), Award(0, CHICA, 0, 1)]


def test_a_rejected_bet_leaves_nothing_to_count_in_grande_at_the_end() -> None:
    game = lances(*STANDARD)
    play(game, Paso(), Envido(), NoQuiero(), NoQuiero())
    passes(game, 4 + 2 + 2)
    assert [a for a in game.awards if a.lance is GRANDE] == [Award(0, GRANDE, 1, 1)]


def test_the_pares_winners_score_the_bonuses_of_both_partners() -> None:
    # Seat 0 has a par and seat 2 medias; seat 1 has a par and loses to the medias.
    game = lances("R R C 7", "A A 4 5", "S S S 5", "R C 7 A")
    passes(game, 4 + 4 + 3)
    assert [a for a in game.awards if a.lance is PARES] == [Award(0, PARES, 0, 3)]


def test_pares_en_paso_add_nothing_beyond_the_bonuses() -> None:
    game = lances(*STANDARD)
    passes(game, 4 + 4 + 2 + 2)
    assert Award(0, PARES, 0, 1) in game.awards


def test_an_accepted_pares_bet_is_added_to_the_bonuses() -> None:
    game = lances(*STANDARD)
    passes(game, 8)
    play(game, Envido(), Quiero())
    passes(game, 2)
    assert Award(0, PARES, 0, 3) in game.awards


def test_after_a_rejected_pares_bet_the_winners_still_score_their_bonuses() -> None:
    game = lances(*STANDARD)
    passes(game, 8)
    play(game, Paso(), Envido(), NoQuiero())
    passes(game, 2)
    assert [a for a in game.awards if a.lance is PARES] == [
        Award(0, PARES, 1, 1),
        Award(0, PARES, 0, 1),
    ]


def test_a_pair_alone_in_having_pares_scores_its_bonuses() -> None:
    # Seats 0, 2 and 3 have juego.
    game = lances("R R C 7", "C S 6 4", "S S 6 5", "R C S A")
    passes(game, 4 + 4 + 3)
    assert Award(0, PARES, 0, 2) in game.awards


def test_juego_is_worth_3_for_31_and_2_for_any_other() -> None:
    # Seat 3 wins with 31; seat 0 loses with 37 and scores nothing for it.
    game = lances(*STANDARD)
    passes(game, 4 + 4 + 2 + 2)
    assert [a for a in game.awards if a.lance is JUEGO] == [Award(0, JUEGO, 1, 3)]

    # Seats 0 and 2 have 37 and 35, and no opponent has juego.
    game = lances("R R C 7", "A A 4 5", "S S S 5", "R C 7 A")
    passes(game, 4 + 4 + 3)
    assert [a for a in game.awards if a.lance is JUEGO] == [Award(0, JUEGO, 0, 4)]


def test_an_accepted_juego_bet_is_added_to_the_bonuses() -> None:
    game = lances(*STANDARD)
    passes(game, 10)
    play(game, Envido(4), Quiero())
    assert game.awards[-1] == Award(0, JUEGO, 1, 7)


def test_punto_en_paso_is_worth_1_stone() -> None:
    game = lances(*NOTHING)
    passes(game, 4 + 4 + 4)
    assert game.awards[-1] == Award(0, PUNTO, 0, 1)
    assert game.scores == [3, 0]


def test_an_accepted_punto_bet_is_worth_the_stake_and_1_more() -> None:
    game = lances(*NOTHING)
    passes(game, 8)
    play(game, Envido(), Quiero())
    assert game.awards[-1] == Award(0, PUNTO, 0, 3)


def test_after_a_rejected_punto_bet_the_winners_still_score_1() -> None:
    game = lances(*NOTHING)
    passes(game, 8)
    play(game, Paso(), Envido(), NoQuiero(), NoQuiero())
    assert [a for a in game.awards if a.lance is PUNTO] == [
        Award(0, PUNTO, 1, 1),
        Award(0, PUNTO, 0, 1),
    ]


def test_the_game_ends_the_moment_a_pair_reaches_the_target() -> None:
    # Pair 0 goes out on grande; the 4 stones pair 1 holds are never counted.
    game = lances(*STANDARD, score=(39, 37))
    passes(game, 4 + 4 + 2 + 2)
    assert game.phase is Phase.FINISHED
    assert game.winner == 0
    assert game.scores == [40, 37]
    assert game.awards == [Award(0, GRANDE, 0, 1)]


def test_a_later_lance_cannot_overtake_an_earlier_one() -> None:
    game = lances(*STANDARD, score=(38, 39))
    passes(game, 4 + 4 + 2 + 2)
    assert game.winner == 1
    assert game.scores == [39, 40]
    assert [a.lance for a in game.awards] == [GRANDE, CHICA]


def test_a_rejected_bet_can_end_the_game_in_the_middle_of_a_hand() -> None:
    game = lances(*STANDARD, score=(0, 39))
    play(game, Paso(), Envido(), NoQuiero(), NoQuiero())
    assert game.phase is Phase.FINISHED
    assert game.winner == 1
    assert game.lance is GRANDE
    assert game.current_player is None


def test_stones_beyond_the_target_are_ignored() -> None:
    game = lances(*STANDARD, score=(38, 0))
    play(game, Envido(5), Quiero())
    passes(game, 4 + 2 + 2)
    assert game.winner == 0
    assert game.scores == [40, 0]


@pytest.mark.parametrize("target", [30, 40])
def test_the_game_target_is_30_or_40_stones(target: int) -> None:
    game = lances(*STANDARD, target=target, score=(target - 2, 0))
    passes(game, 4 + 4 + 2 + 2)
    assert game.winner == 0
    assert game.scores[0] == target

    game = lances(*STANDARD, target=target)
    play(game, Ordago(), Quiero())
    assert game.scores == [target, 0]


@pytest.mark.parametrize("mano", range(4))
def test_the_mano_moves_one_seat_to_the_right_after_every_hand(mano: int) -> None:
    game = lances(*NOTHING, mano=mano)
    passes(game, 4 + 4 + 4)
    assert game.winner is None
    assert game.hand_number == 1
    assert game.mano == (mano + 1) % 4
    assert game.phase is Phase.MUS
    assert game.current_player == game.mano
    assert len(set(all_cards(game))) == 40
    assert all(len(hand) == 4 for hand in game.hands)
