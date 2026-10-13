import pytest

from helpers import NOTHING, STANDARD, lances, passes, play
from noaimus.engine import (
    Bet,
    Envido,
    IllegalActionError,
    Lance,
    Mus,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
)


@pytest.mark.parametrize("mano", range(4))
def test_the_mano_speaks_first_in_a_betting_round(mano: int) -> None:
    game = lances(*STANDARD, mano=mano)
    spoke = []
    for _ in range(4):
        spoke.append(game.current_player)
        game.step(Paso())
    assert spoke == [(mano + i) % 4 for i in range(4)]


def test_the_lances_are_played_in_order() -> None:
    game = lances(*STANDARD)
    played = []
    while game.hand_number == 0:
        if game.lance not in played:
            played.append(game.lance)
        game.step(Paso())
    assert played == [Lance.GRANDE, Lance.CHICA, Lance.PARES, Lance.JUEGO]


def test_with_no_bet_open_a_player_passes_or_bets() -> None:
    game = lances(*STANDARD)
    actions = game.legal_actions()
    assert Paso() in actions and Envido() in actions and Ordago() in actions
    for action in (Quiero(), NoQuiero(), Mus()):
        with pytest.raises(IllegalActionError):
            game.step(action)


def test_with_a_bet_open_a_player_accepts_rejects_or_raises() -> None:
    game = lances(*STANDARD)
    game.step(Envido())
    actions = game.legal_actions()
    assert Quiero() in actions and NoQuiero() in actions
    assert Envido() in actions and Ordago() in actions
    with pytest.raises(IllegalActionError):
        game.step(Paso())


def test_envido_opens_a_bet_of_2_stones_by_default() -> None:
    game = lances(*STANDARD)
    game.step(Envido())
    assert game.bet == Bet(bettor=0, stake=2, standing=1)


def test_an_opening_bet_is_at_least_2_stones_and_at_most_the_game_target() -> None:
    game = lances(*STANDARD, target=30)
    sizes = [a.stones for a in game.legal_actions() if isinstance(a, Envido)]
    assert sizes == list(range(2, 31))
    for stones in (0, 1, 31):
        with pytest.raises(IllegalActionError):
            game.step(Envido(stones))


def test_a_raise_is_at_least_2_stones_and_keeps_the_bet_within_the_target() -> None:
    game = lances(*STANDARD)
    game.step(Envido(30))
    sizes = [a.stones for a in game.legal_actions() if isinstance(a, Envido)]
    assert sizes == list(range(2, 11))
    game.step(Envido(9))
    assert not any(isinstance(a, Envido) for a in game.legal_actions())
    assert Ordago() in game.legal_actions()


def test_if_everyone_passes_nothing_is_scored_until_the_end_of_the_hand() -> None:
    game = lances(*STANDARD)
    passes(game, 4)
    assert game.lance is Lance.CHICA
    assert game.scores == [0, 0]


@pytest.mark.parametrize(("bettor", "responders"), [(0, [1, 3]), (1, [2, 0])])
def test_the_opponents_answer_a_bet_in_turn_order_after_the_bettor(
    bettor: int, responders: list[int]
) -> None:
    game = lances(*STANDARD)
    passes(game, bettor)
    game.step(Envido())
    answered = []
    for _ in range(2):
        answered.append(game.current_player)
        game.step(NoQuiero())
    assert answered == responders


def test_a_bet_is_rejected_only_when_both_opponents_decline() -> None:
    game = lances(*STANDARD)
    play(game, Envido(), NoQuiero())
    assert game.bet is not None
    assert game.scores == [0, 0]
    game.step(NoQuiero())
    assert game.lance is Lance.CHICA
    assert game.bet is None


def test_a_rejected_opening_bet_gives_the_bettors_1_stone_at_once() -> None:
    for stones in (2, 10):
        game = lances(*STANDARD)
        play(game, Envido(stones), NoQuiero(), NoQuiero())
        assert game.scores == [1, 0]


def test_either_opponent_may_accept_a_bet() -> None:
    game = lances(*STANDARD)
    play(game, Envido(), Quiero())
    assert game.lance is Lance.CHICA

    game = lances(*STANDARD)
    play(game, Envido(), NoQuiero(), Quiero())
    assert game.lance is Lance.CHICA


def test_an_accepted_bet_is_scored_at_the_end_of_the_hand() -> None:
    game = lances(*STANDARD)
    play(game, Envido(5), Quiero())
    assert game.scores == [0, 0]
    passes(game, 4 + 2 + 2)
    # Grande 5, pares 1 against chica 1, juego 3.
    assert game.scores == [6, 4]


def test_a_raise_adds_to_the_bet_and_is_answered_by_the_other_pair() -> None:
    game = lances(*STANDARD)
    play(game, Envido(), Envido(5))
    assert game.bet == Bet(bettor=1, stake=7, standing=2)
    assert game.current_player == 2
    game.step(NoQuiero())
    assert game.current_player == 0


def test_the_second_opponent_may_raise_after_the_first_declines() -> None:
    game = lances(*STANDARD)
    play(game, Envido(), NoQuiero(), Envido(3))
    assert game.bet == Bet(bettor=3, stake=5, standing=2)
    assert game.current_player == 0


def test_a_rejected_raise_gives_the_raisers_the_bet_that_stood_before() -> None:
    game = lances(*STANDARD)
    play(game, Envido(), Envido(5), NoQuiero(), NoQuiero())
    assert game.scores == [0, 2]

    game = lances(*STANDARD)
    play(game, Envido(3), Envido(2), Envido(4), NoQuiero(), NoQuiero())
    assert game.scores == [5, 0]


def test_an_accepted_raise_is_played_for_the_whole_bet() -> None:
    game = lances(*STANDARD)
    play(game, Envido(), Envido(5), NoQuiero(), Quiero())
    passes(game, 4 + 2 + 2)
    assert game.scores == [8, 4]


def test_an_ordago_can_only_be_accepted_or_rejected() -> None:
    game = lances(*STANDARD)
    game.step(Ordago())
    assert game.legal_actions() == (Quiero(), NoQuiero())
    assert game.current_player == 1


@pytest.mark.parametrize(
    ("before", "winner"),
    [
        ([], 0),  # grande, won by seat 0
        ([Paso()] * 4, 1),  # chica, won by seat 1
        ([Paso()] * 8, 0),  # pares, won by seat 0
        ([Paso()] * 10, 1),  # juego, won by seat 3
    ],
)
def test_an_accepted_ordago_gives_the_game_to_the_winner_of_the_lance(
    before: list[Paso], winner: int
) -> None:
    game = lances(*STANDARD, score=(3, 7))
    play(game, *before, Ordago(), Quiero())
    assert game.phase is Phase.FINISHED
    assert game.winner == winner
    assert game.scores[winner] == 40
    assert game.scores[1 - winner] == (3, 7)[1 - winner]
    assert game.current_player is None
    assert game.legal_actions() == ()
    with pytest.raises(IllegalActionError):
        game.step(Paso())


def test_a_rejected_ordago_is_treated_like_any_rejected_bet() -> None:
    game = lances(*STANDARD)
    play(game, Ordago(), NoQuiero(), NoQuiero())
    assert game.scores == [1, 0]
    assert game.lance is Lance.CHICA

    game = lances(*STANDARD)
    play(game, Envido(4), Ordago(), NoQuiero(), NoQuiero())
    assert game.scores == [0, 4]


def test_pares_and_juego_are_declared_before_their_betting() -> None:
    game = lances(*STANDARD)
    assert game.pares_declared is None
    passes(game, 8)
    assert game.pares_declared == (True, True, False, False)
    assert game.juego_declared is None
    passes(game, 2)
    assert game.lance is Lance.JUEGO
    assert game.juego_declared == (True, False, False, True)


def test_a_player_without_pares_takes_no_part_in_the_pares_betting() -> None:
    game = lances(*STANDARD)
    passes(game, 8)
    assert game.current_player == 0
    game.step(Paso())
    assert game.current_player == 1
    # Seat 3 has no pares, so seat 1 alone answers for the pair.
    play(game, Envido(), NoQuiero())
    assert game.lance is Lance.JUEGO
    assert game.scores == [0, 1]


def test_a_player_without_juego_takes_no_part_in_the_juego_betting() -> None:
    game = lances(*STANDARD)
    passes(game, 10)
    assert game.current_player == 0
    game.step(Envido())
    assert game.current_player == 3
    game.step(NoQuiero())
    assert game.hand_number == 1


def test_if_no_one_has_pares_the_lance_is_skipped() -> None:
    game = lances(*NOTHING)
    passes(game, 8)
    assert game.pares_declared == (False, False, False, False)
    assert game.lance is not Lance.PARES
    passes(game, 4)
    assert not [award for award in game.awards if award.lance is Lance.PARES]


def test_if_only_one_pair_has_pares_there_is_no_betting() -> None:
    # Seats 0 and 2 are partners.
    game = lances("R R C 7", "C S 6 4", "S S 6 5", "R C S A")
    passes(game, 8)
    assert game.pares_declared == (True, False, True, False)
    assert game.lance is Lance.JUEGO


def test_if_only_one_pair_has_juego_there_is_no_betting() -> None:
    game = lances("R R C 7", "A A 4 5", "S 7 6 5", "R C 6 A")
    passes(game, 10)
    assert game.hand_number == 1
    assert game.phase is Phase.MUS


def test_if_no_one_has_juego_all_four_play_punto() -> None:
    game = lances(*NOTHING, mano=1)
    passes(game, 8)
    assert game.juego_declared == (False, False, False, False)
    assert game.lance is Lance.PUNTO
    spoke = []
    for _ in range(4):
        spoke.append(game.current_player)
        game.step(Paso())
    assert spoke == [1, 2, 3, 0]
    assert game.hand_number == 1
