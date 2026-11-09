import random
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest

from helpers import STANDARD, table
from noaimus.engine import (
    Card,
    Discard,
    Envido,
    GameConfig,
    Kings,
    Mus,
    NoMus,
    Paso,
    Quiero,
    Suit,
)
from noaimus.env import (
    ACTIONS,
    FEATURES,
    Environment,
    Observation,
    action_at,
    action_index,
    encode,
    legal_mask,
    named,
    ordered_hand,
)


def observations(seeds: range, kings: Kings = Kings.EIGHT) -> Iterator[Observation]:
    """Every observation of random games, mostly with small actions."""
    rng = random.Random(0)
    for seed in seeds:
        environment = Environment(GameConfig(kings=kings), seed)
        while environment.current_player is not None:
            seen = environment.observation()
            yield seen
            environment.step(rng.choice(seen.legal_actions[:6]))


def test_every_feature_and_action_has_its_own_name() -> None:
    assert len(set(FEATURES)) == len(FEATURES)
    assert len(set(ACTIONS)) == len(ACTIONS)
    # Two choices of the mus, fifteen discards, paso, envido 2 to 40, órdago,
    # quiero and no quiero.
    assert len(ACTIONS) == 2 + 15 + 1 + 39 + 3


@pytest.mark.parametrize("kings", Kings)
def test_every_feature_is_between_zero_and_one(kings: Kings) -> None:
    for seen in observations(range(10), kings):
        vector = encode(seen)
        assert vector.shape == (len(FEATURES),)
        assert vector.dtype == np.float32
        assert vector.min() >= 0
        assert vector.max() <= 1


@pytest.mark.parametrize("kings", Kings)
def test_every_legal_action_has_an_index_that_gives_it_back(kings: Kings) -> None:
    for seen in observations(range(10), kings):
        mask = legal_mask(seen)
        assert mask.sum() == len(seen.legal_actions)
        for action in seen.legal_actions:
            index = action_index(action, seen)
            assert mask[index]
            assert action_at(index, seen) == action


def test_the_state_of_the_table_is_read_from_the_seat_that_acts() -> None:
    environment = table(*STANDARD, mano=1, score=(12, 30), kings=Kings.FOUR)
    environment.step(Mus())
    seen = environment.observation()
    assert seen.seat == 2
    features = named(encode(seen))
    assert "rules: 8 reyes" not in features
    assert features["rules: target 40"] == 1
    assert features["seat: second"] == 1
    assert features["score: us"] == pytest.approx(12 / 40)
    assert features["score: them"] == pytest.approx(30 / 40)
    assert features["phase: mus"] == 1
    # Seat 2 holds S 7 6 5: no pares, 28 points.
    assert features["hand: S"] == features["hand: 7"] == pytest.approx(0.25)
    assert features["hand: points"] == pytest.approx(28 / 40)
    assert not {"hand: par", "hand: medias", "hand: duples", "hand: juego"} & set(
        features
    )
    assert "strength: pares" not in features
    assert 0 < features["strength: punto"] < 1


def test_a_three_is_a_king_and_a_two_an_as_only_in_8_reyes() -> None:
    def hand_features(hand: str, kings: Kings) -> dict[str, float]:
        environment = table(hand, *STANDARD[1:], mano=0, kings=kings)
        return {
            name: value
            for name, value in named(encode(environment.observation())).items()
            if name.startswith("hand: ")
        }

    eight = hand_features("3 2 7 4", Kings.EIGHT)
    assert eight == hand_features("R A 7 4", Kings.EIGHT)
    assert eight["hand: R"] == eight["hand: A"] == pytest.approx(0.25)
    four = hand_features("3 2 7 4", Kings.FOUR)
    assert four["hand: 3"] == four["hand: 2"] == pytest.approx(0.25)


def test_suits_are_not_encoded() -> None:
    environment = table(*STANDARD, mano=0)
    seen = environment.observation()
    others = {Suit.OROS: Suit.COPAS, Suit.COPAS: Suit.ESPADAS}
    others |= {Suit.ESPADAS: Suit.BASTOS, Suit.BASTOS: Suit.OROS}
    recoloured = replace(
        seen, hand=tuple(Card(card.number, others[card.suit]) for card in seen.hand)
    )
    assert np.array_equal(encode(seen), encode(recoloured))


def test_the_others_are_named_by_where_they_sit_from_the_seat_that_acts() -> None:
    environment = table(*STANDARD, mano=0)
    environment.step(NoMus())
    # Grande: seat 0 passes, seat 1 bets 5, seat 2 accepts.
    environment.step(Paso())
    environment.step(Envido(5))
    environment.step(Quiero())
    # Chica: seat 0 is to speak.
    seen = environment.observation()
    assert seen.seat == 0
    features = named(encode(seen))
    assert features["mus: me cut"] == 1
    assert features["grande: me paso"] == pytest.approx(0.25)
    assert features["grande: next envido"] == pytest.approx(0.25)
    assert features["grande: next raised"] == pytest.approx(5 / 40)
    assert features["grande: partner quiero"] == pytest.approx(0.25)
    assert features["grande: pot"] == pytest.approx(5 / 40)
    assert features["phase: chica"] == 1
    # Chica: seat 0 bets, so seat 1 sees the bet as made by `previous`.
    environment.step(Envido(2))
    seen = environment.observation()
    assert seen.seat == 1
    features = named(encode(seen))
    assert features["chica: previous envido"] == pytest.approx(0.25)
    assert features["bet: open"] == 1
    assert features["bet: stake"] == pytest.approx(2 / 40)
    assert features["bet: standing"] == pytest.approx(1 / 40)
    assert features["mus: previous cut"] == 1


def test_declarations_are_seen_once_they_are_made() -> None:
    environment = table(*STANDARD, mano=0)
    environment.step(NoMus())
    for _ in range(8):
        environment.step(Paso())
    # Pares: held by seats 0 and 1 only.
    seen = environment.observation()
    assert seen.seat == 0
    features = named(encode(seen))
    assert features["declared: next has pares"] == 1
    assert features["declared: partner has no pares"] == 1
    assert features["declared: previous has no pares"] == 1
    assert not any("juego" in name for name in features if "declared" in name)


def test_the_mus_rounds_and_the_cards_thrown_are_counted() -> None:
    environment = table(*STANDARD, mano=0)
    for _ in range(4):
        environment.step(Mus())
    throws = ("R", "A A", "S 7 6", "R C S A")
    for text in throws:
        seat = environment.current_player
        assert seat is not None
        held = list(environment.game.hands[seat])
        thrown = []
        for symbol in text.split():
            number = {"A": 1, "S": 10, "C": 11, "R": 12}.get(symbol) or int(symbol)
            card = next(c for c in held if c.number == number)
            held.remove(card)
            thrown.append(card)
        environment.step(Discard(frozenset(thrown)))
    seen = environment.observation()
    assert seen.seat == 0
    features = named(encode(seen))
    assert features["mus: rounds"] == pytest.approx(1 / 4)
    assert features["mus: me discarded"] == pytest.approx(1 / 4)
    assert features["mus: next discarded"] == pytest.approx(2 / 4)
    assert features["mus: partner discarded"] == pytest.approx(3 / 4)
    assert features["mus: previous discarded"] == 1
    assert features["thrown: R"] == pytest.approx(1 / 4)


def test_a_discard_is_numbered_by_places_in_the_hand_from_the_highest() -> None:
    environment = table("4 R A C", *STANDARD[1:], mano=0)
    for _ in range(4):
        environment.step(Mus())
    seen = environment.observation()
    hand = ordered_hand(seen)
    assert [card.number for card in hand] == [12, 11, 4, 1]
    king, _, four, ace = hand
    assert action_at(ACTIONS.index("discard 1"), seen) == Discard(frozenset({king}))
    assert action_index(Discard(frozenset({ace, four})), seen) == ACTIONS.index(
        "discard 3 4"
    )


def test_the_encoding_uses_only_what_the_observation_shows() -> None:
    # Two deals that differ only in the other hands encode the same for seat 0.
    first = table(*STANDARD, mano=0).observation()
    second = table(STANDARD[0], "R R 7 7", "C C 6 5", "S S 4 4", mano=0)
    assert first.hand == second.observation().hand
    assert np.array_equal(encode(first), encode(second.observation()))
