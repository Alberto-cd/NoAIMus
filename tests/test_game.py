import random

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import all_cards
from noaimus.engine import (
    Card,
    Envido,
    Game,
    GameConfig,
    Kings,
    Ordago,
    Phase,
    Suit,
    full_deck,
)


def play_randomly(game: Game, policy_seed: int) -> None:
    """Play the game to the end with random actions.

    Large bets and órdagos are made only now and then, so that games last several
    hands.
    """
    policy = random.Random(policy_seed)
    while game.phase is not Phase.FINISHED:
        assert game.current_player in range(4)
        assert len(set(all_cards(game))) == 40
        assert all(0 <= score < game.config.target for score in game.scores)
        actions = game.legal_actions()
        small = [
            action
            for action in actions
            if not isinstance(action, Ordago)
            and not (isinstance(action, Envido) and action.stones > 5)
        ]
        game.step(policy.choice(actions if policy.random() < 0.05 else small))


@settings(max_examples=100, deadline=None)
@given(
    seed=st.integers(0, 2**32),
    kings=st.sampled_from(Kings),
    target=st.sampled_from([30, 40]),
    mano=st.none() | st.integers(0, 3),
)
def test_complete_games_can_be_simulated_from_a_seed(
    seed: int, kings: Kings, target: int, mano: int | None
) -> None:
    game = Game(GameConfig(kings=kings, target=target, starting_mano=mano), seed)
    play_randomly(game, seed)
    assert game.winner in (0, 1)
    assert game.scores[game.winner] == target
    assert game.scores[1 - game.winner] < target
    assert game.current_player is None


def test_a_seed_fully_determines_the_deals() -> None:
    first, second = Game(seed=7), Game(seed=7)
    assert first.mano == second.mano
    play_randomly(first, 1)
    play_randomly(second, 1)
    assert first.hand_number > 0
    assert first.actions == second.actions
    assert first.awards == second.awards
    assert first.hands == second.hands


def test_a_game_can_be_replayed_from_its_seed_and_actions() -> None:
    original = Game(GameConfig(kings=Kings.FOUR, target=30), seed=11)
    play_randomly(original, 2)
    replay = Game(original.config, seed=11)
    for seat, action in original.actions:
        assert replay.current_player == seat
        replay.step(action)
    assert replay.awards == original.awards
    assert replay.scores == original.scores
    assert replay.winner == original.winner


def test_different_seeds_give_different_deals() -> None:
    deals = {tuple(Game(GameConfig(starting_mano=0), seed).hands) for seed in range(20)}
    assert len(deals) == 20


def test_the_starting_score_and_mano_can_be_set() -> None:
    game = Game(GameConfig(starting_score=(12, 30), starting_mano=3), seed=0)
    assert game.scores == [12, 30]
    assert game.mano == 3
    assert game.current_player == 3


@pytest.mark.parametrize(
    "options",
    [
        {"target": 35},
        {"starting_score": (40, 0)},
        {"starting_score": (0, -1)},
        {"target": 30, "starting_score": (30, 0)},
        {"starting_mano": 4},
    ],
)
def test_an_invalid_configuration_is_refused(options: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        GameConfig(**options)  # type: ignore[arg-type]


def test_a_fixed_stock_must_be_the_whole_deck() -> None:
    deck = full_deck()
    with pytest.raises(ValueError):
        Game(stock=deck[:-1])
    with pytest.raises(ValueError):
        Game(stock=[*deck[:-1], Card(12, Suit.OROS)])
    assert Game(stock=deck).hands[Game(stock=deck, seed=0).mano]
