import pytest

from noaimus.engine import NUMBERS, Card, Kings, Suit, full_deck, rank, value


def by_number(kings: Kings) -> dict[int, tuple[int, int]]:
    return {
        n: (rank(Card(n, Suit.OROS), kings), value(Card(n, Suit.OROS), kings))
        for n in NUMBERS
    }


def test_the_deck_is_the_40_card_spanish_deck() -> None:
    deck = full_deck()
    assert len(deck) == len(set(deck)) == 40
    for suit in Suit:
        assert sorted(c.number for c in deck if c.suit is suit) == list(NUMBERS)


def test_there_are_no_eights_or_nines() -> None:
    for number in (0, 8, 9, 13):
        with pytest.raises(ValueError):
            Card(number, Suit.OROS)


def test_suits_never_matter() -> None:
    for kings in Kings:
        for number in NUMBERS:
            assert len({rank(Card(number, suit), kings) for suit in Suit}) == 1
            assert len({value(Card(number, suit), kings) for suit in Suit}) == 1


def test_8_reyes_threes_are_kings_and_twos_are_aces() -> None:
    table = by_number(Kings.EIGHT)
    assert table[3] == table[12]
    assert table[2] == table[1]


def test_8_reyes_ranks_and_values() -> None:
    table = by_number(Kings.EIGHT)
    # Rey and 3, caballo, sota, 7, 6, 5, 4, as and 2.
    ranks = [table[n][0] for n in (12, 11, 10, 7, 6, 5, 4, 1)]
    assert ranks == sorted(ranks, reverse=True)
    assert len(set(ranks)) == 8
    assert [table[n][1] for n in (12, 3, 11, 10, 7, 6, 5, 4, 1, 2)] == [
        10,
        10,
        10,
        10,
        7,
        6,
        5,
        4,
        1,
        1,
    ]


def test_4_reyes_every_card_keeps_its_own_rank_and_value() -> None:
    table = by_number(Kings.FOUR)
    order = (12, 11, 10, 7, 6, 5, 4, 3, 2, 1)
    ranks = [table[n][0] for n in order]
    assert ranks == sorted(ranks, reverse=True)
    assert len(set(ranks)) == 10
    assert [table[n][1] for n in order] == [10, 10, 10, 7, 6, 5, 4, 3, 2, 1]
