"""The Rust core plays exactly the games the Python engine plays."""

import random
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from noaimus.core import CARDS, FastGame, decode, encode, play_random, seed_key
from noaimus.engine import (
    Action,
    Discard,
    Envido,
    Game,
    GameConfig,
    IllegalActionError,
    Kings,
    Mus,
    NoMus,
    Ordago,
    Paso,
    Quiero,
    full_deck,
)

# Every action that could be submitted, legal or not, to check that the engines
# refuse the same ones.
_PROBES: tuple[Action, ...] = (
    Mus(),
    NoMus(),
    Paso(),
    Quiero(),
    Ordago(),
    Envido(1),
    Envido(2),
    Envido(40),
    Envido(300),
    Discard(frozenset()),
    Discard(frozenset(CARDS[:2])),
)


def _state(game: Game | FastGame) -> tuple[Any, ...]:
    if isinstance(game, Game):
        stock, pile = list(reversed(game._stock)), game._pile
    else:
        stock, pile = game.stock, game.pile
    return (
        game.current_player,
        game.legal_actions(),
        game.phase,
        game.lance,
        game.bet,
        game.pots,
        list(game.scores),
        game.mano,
        game.winner,
        game.hand_number,
        game.hands,
        game.awards,
        game.discard_counts,
        game.pares_declared,
        game.juego_declared,
        game.actions,
        stock,
        pile,
    )


def _choose(rng: random.Random, actions: tuple[Action, ...]) -> Action:
    # One kind of action at random, then one of that kind, so that games are long
    # enough to ask for mus many times and run out the stock. An órdago ends the
    # game when it is accepted, so it is rare.
    if Mus() in actions and rng.random() < 0.85:
        return Mus()
    kinds = sorted({type(a).__name__ for a in actions})
    if len(kinds) > 1 and rng.random() < 0.95:
        kinds = [kind for kind in kinds if kind != "Ordago"]
    kind = rng.choice(kinds)
    if kind == "Envido" and rng.random() < 0.8:
        return Envido(2)
    return rng.choice([a for a in actions if type(a).__name__ == kind])


configs = st.builds(
    GameConfig,
    kings=st.sampled_from(Kings),
    target=st.sampled_from((30, 40)),
    starting_score=st.tuples(st.integers(0, 29), st.integers(0, 29)),
    starting_mano=st.none() | st.integers(0, 3),
)


@settings(max_examples=150, deadline=None)
@given(
    config=configs,
    seed=st.integers(-(2**80), 2**80),
    choices=st.integers(0, 2**32),
    shuffled=st.booleans(),
)
def test_both_engines_play_the_same_game(
    config: GameConfig, seed: int, choices: int, shuffled: bool
) -> None:
    stock = full_deck()
    random.Random(choices).shuffle(stock)
    fixed = stock if shuffled else None
    python, fast = Game(config, seed, stock=fixed), FastGame(config, seed, stock=fixed)
    rng = random.Random(choices)
    for _ in range(600):
        assert _state(fast) == _state(python)
        if python.current_player is None:
            break
        for probe in _PROBES:
            legal = probe in python.legal_actions()
            assert _refused(fast, probe) == (not legal)
        action = _choose(rng, python.legal_actions())
        python.step(action)
        fast.step(action)


def _refused(game: FastGame, action: Action) -> bool:
    copy = game.clone()
    try:
        copy.step(action)
    except IllegalActionError:
        return True
    return False


def test_a_seed_deals_as_in_the_python_engine_whatever_its_size() -> None:
    for seed in (0, 1, -7, 2**32, 2**64 + 3, 10**30):
        assert FastGame(seed=seed).hands == Game(seed=seed).hands


def test_seed_key_matches_random_seeding() -> None:
    assert seed_key(0) == [0]
    assert seed_key(-5) == [5]
    assert seed_key(2**32 + 1) == [1, 1]


def test_stepping_a_clone_leaves_the_original_as_it_was() -> None:
    game = FastGame(seed=3)
    copy = game.clone()
    copy.step(NoMus())
    assert _state(game) == _state(FastGame(seed=3))


def test_a_clone_continues_exactly_as_the_original() -> None:
    rng = random.Random(1)
    game = FastGame(seed=11)
    while game.hand_number == 0 and game.current_player is not None:
        game.step(_choose(rng, game.legal_actions()))
    copy = game.clone()
    for _ in range(200):
        if game.current_player is None:
            break
        action = _choose(rng, game.legal_actions())
        game.step(action)
        copy.step(action)
        assert _state(copy) == _state(game)


def test_illegal_actions_are_refused() -> None:
    game = FastGame(seed=0)
    with pytest.raises(IllegalActionError):
        game.step(Paso())
    assert game.actions == []


def test_codes_round_trip() -> None:
    game = Game(seed=5)
    game.step(Mus())
    game.step(Mus())
    game.step(Mus())
    game.step(Mus())
    for action in (*game.legal_actions(), Envido(37), Ordago(), Quiero()):
        assert decode(encode(action)) == action


def test_set_cards_redeals_what_is_hidden() -> None:
    game = FastGame(seed=2)
    raw = game.raw
    cards = list(range(40))
    raw.set_cards([cards[0:4], cards[4:8], cards[8:12], cards[12:16]], cards[16:])
    assert list(raw.hands[1]) == [4, 5, 6, 7]
    assert list(raw.stock) == cards[16:]
    with pytest.raises(ValueError, match="missing"):
        raw.set_cards([cards[0:4]] * 4, cards[16:])
    with pytest.raises(ValueError, match="number of cards"):
        raw.set_cards([cards[0:3], cards[3:7], cards[7:11], cards[11:15]], cards[15:])


def test_random_games_can_be_timed() -> None:
    steps, hands = play_random(20, [0])
    assert steps > 0 and hands >= 20
