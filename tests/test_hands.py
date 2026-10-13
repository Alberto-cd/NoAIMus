import itertools

import pytest

from helpers import cards, hand
from noaimus.engine import (
    Kings,
    Lance,
    ParesKind,
    lance_bonus,
    lance_key,
    lance_winner,
    pares,
    points,
)


def beats(lance: Lance, better: str, worse: str, kings: Kings = Kings.EIGHT) -> bool:
    first, second = (lance_key(lance, hand(h), kings) for h in (better, worse))
    assert first is not None and second is not None
    return first > second


def winner(lance: Lance, *hands: str, mano: int = 0) -> int | None:
    return lance_winner(lance, cards(*hands), mano, Kings.EIGHT)


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        ("R 4 4 A", "C C C C"),  # the highest card decides
        ("R C 4 A", "R S S S"),  # then the second highest
        ("R R 7 5", "R R 7 4"),  # and so on to the last
        ("3 4 4 A", "C C C C"),  # a 3 is a king
    ],
)
def test_grande_is_won_by_the_highest_cards(better: str, worse: str) -> None:
    assert beats(Lance.GRANDE, better, worse)


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        ("A R R R", "4 4 4 4"),  # the lowest card decides
        ("A 4 R R", "A 5 5 5"),  # then the second lowest
        ("A A 4 6", "A A 4 7"),  # and so on to the last
        ("2 R R R", "4 4 4 4"),  # a 2 is an ace
    ],
)
def test_chica_is_won_by_the_lowest_cards(better: str, worse: str) -> None:
    assert beats(Lance.CHICA, better, worse)


def test_4_reyes_threes_and_twos_are_ordinary_cards() -> None:
    assert beats(Lance.GRANDE, "4 4 4 4", "3 3 3 3", Kings.FOUR)
    assert beats(Lance.CHICA, "A R R R", "2 2 2 2", Kings.FOUR)
    assert beats(Lance.CHICA, "2 R R R", "3 3 3 3", Kings.FOUR)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("R C S 7", None),
        ("R R S 7", (ParesKind.PAR, (12,))),
        ("R R R 7", (ParesKind.MEDIAS, (12,))),
        ("R R 7 7", (ParesKind.DUPLES, (12, 7))),
        ("7 R 7 R", (ParesKind.DUPLES, (12, 7))),
        ("R R R R", (ParesKind.DUPLES, (12, 12))),  # four of a kind counts as duples
        ("R 3 S 7", (ParesKind.PAR, (12,))),  # a rey and a 3 are the same rank
        ("A 2 S 7", (ParesKind.PAR, (1,))),  # so are an as and a 2
        ("R 3 A 2", (ParesKind.DUPLES, (12, 1))),
    ],
)
def test_pares_combinations(
    text: str, expected: tuple[ParesKind, tuple[int, ...]] | None
) -> None:
    assert pares(hand(text), Kings.EIGHT) == expected


def test_4_reyes_a_rey_and_a_3_are_not_a_pair() -> None:
    assert pares(hand("R 3 A 2"), Kings.FOUR) is None


def test_pares_bonuses_are_1_for_a_par_2_for_medias_3_for_duples() -> None:
    bonuses = [
        lance_bonus(Lance.PARES, hand(h), Kings.EIGHT)
        for h in ("R C S 7", "R R S 7", "R R R 7", "R R 7 7")
    ]
    assert bonuses == [0, 1, 2, 3]


@pytest.mark.parametrize(
    ("better", "worse"),
    [
        ("A A 4 4", "R R R 7"),  # duples beat medias
        ("A A A 4", "R R C 7"),  # medias beat a par
        ("R R 4 5", "C C 7 6"),  # same combination: the higher rank wins
        ("C C C A", "S S S R"),
        ("R R 4 4", "C C S S"),  # duples: the higher pair first
        ("R R 5 5", "R R 4 4"),  # then the lower
        ("R R R R", "R R C C"),
    ],
)
def test_pares_ranking(better: str, worse: str) -> None:
    assert beats(Lance.PARES, better, worse)


def test_a_hand_without_pares_takes_no_part_in_pares() -> None:
    assert lance_key(Lance.PARES, hand("R C S 7"), Kings.EIGHT) is None
    assert winner(Lance.PARES, "R C S 7", "C S 7 6", "S 7 6 5", "7 6 5 4") is None


def test_juego_needs_31_points_or_more() -> None:
    assert points(hand("R C S A"), Kings.EIGHT) == 31
    assert lance_key(Lance.JUEGO, hand("R C S A"), Kings.EIGHT) is not None
    assert points(hand("R C 6 4"), Kings.EIGHT) == 30
    assert lance_key(Lance.JUEGO, hand("R C 6 4"), Kings.EIGHT) is None


def test_juego_ranks_31_32_40_37_36_35_34_33() -> None:
    hands = [
        "R C S A",  # 31
        "R C S 2",  # 31 again in 8 reyes, 32 in 4 reyes
        "R R C S",  # 40
        "R C S 7",  # 37
        "R C S 6",  # 36
        "R C S 5",  # 35
        "R C S 4",  # 34
        "R C S 3",  # 40 in 8 reyes, 33 in 4 reyes
    ]
    totals = [points(hand(h), Kings.FOUR) for h in hands]
    assert totals == [31, 32, 40, 37, 36, 35, 34, 33]
    for better, worse in itertools.pairwise(hands):
        assert beats(Lance.JUEGO, better, worse, Kings.FOUR)


def test_juego_bonuses_are_3_for_31_and_2_for_any_other() -> None:
    bonuses = [
        lance_bonus(Lance.JUEGO, hand(h), Kings.EIGHT)
        for h in ("R C 6 4", "R C S A", "R C S 4", "R R C S")
    ]
    assert bonuses == [0, 3, 2, 2]


def test_punto_is_won_by_the_highest_total() -> None:
    assert beats(Lance.PUNTO, "R C 6 4", "R C 5 4")
    assert beats(Lance.PUNTO, "7 7 6 6", "R 7 4 4")


@pytest.mark.parametrize("lance", [Lance.GRANDE, Lance.CHICA, Lance.PARES, Lance.PUNTO])
@pytest.mark.parametrize("mano", range(4))
def test_ties_are_won_by_the_player_closest_to_the_mano(
    lance: Lance, mano: int
) -> None:
    # Seats 0 and 3 hold nothing; seats 1 and 2 tie.
    hands = ["C S 6 5", "R R 4 A", "R R 4 A", "C S 6 5"]
    expected = 2 if mano == 2 else 1
    if lance is Lance.PUNTO:
        hands = ["R 6 5 4", "R S 6 4", "R S 6 4", "R 6 5 4"]
    assert winner(lance, *hands, mano=mano) == expected


def test_the_mano_wins_all_their_ties() -> None:
    hands = ["R C S A"] * 4
    for lance in (Lance.GRANDE, Lance.CHICA, Lance.JUEGO):
        for mano in range(4):
            assert winner(lance, *hands, mano=mano) == mano
