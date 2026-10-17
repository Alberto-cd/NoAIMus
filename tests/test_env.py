import random
from dataclasses import fields, is_dataclass

import pytest

from helpers import NOTHING, STANDARD, cards, discard, table
from noaimus.engine import (
    Bet,
    Card,
    Discard,
    Envido,
    GameConfig,
    IllegalActionError,
    Kings,
    Lance,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Phase,
    Quiero,
)
from noaimus.env import Discarded, Environment, Move


def steps(environment: Environment, *actions: object) -> None:
    for action in actions:
        environment.step(action)  # type: ignore[arg-type]


def cards_in(thing: object) -> set[Card]:
    """Every card held anywhere inside an object."""
    if isinstance(thing, Card):
        return {thing}
    if isinstance(thing, dict):
        thing = [*thing.keys(), *thing.values()]
    elif is_dataclass(thing):
        thing = [getattr(thing, field.name) for field in fields(thing)]
    if isinstance(thing, list | tuple | set | frozenset):
        return set().union(*(cards_in(part) for part in thing))
    return set()


@pytest.mark.parametrize("kings", Kings)
def test_a_player_never_sees_a_card_of_another_player(kings: Kings) -> None:
    # Not the partner's cards either: all a player is shown, anywhere in the
    # observation, are the cards they hold and the ones they threw away.
    rng = random.Random(0)
    for seed in range(20):
        environment = Environment(GameConfig(kings=kings), seed)
        thrown: list[set[Card]] = [set() for _ in range(4)]
        while (seat := environment.current_player) is not None:
            seen = environment.observation()
            assert seen.hand == environment.game.hands[seat]
            assert cards_in(seen) == set(seen.hand) | thrown[seat]
            hands_over = len(environment.summaries)
            # Mostly small actions, so that the games last many hands.
            action = rng.choice(seen.legal_actions[:6])
            if isinstance(action, Discard):
                thrown[seat] |= action.cards
            environment.step(action)
            if len(environment.summaries) > hands_over:
                thrown = [set() for _ in range(4)]


def test_a_player_sees_their_own_hand_and_the_state_of_the_table() -> None:
    environment = table(*STANDARD, mano=1, score=(12, 30), kings=Kings.FOUR)
    seen = environment.observation()
    assert seen.seat == 1
    assert sorted(c.number for c in seen.hand) == [1, 1, 4, 5]
    assert seen.mano == 1
    assert seen.kings is Kings.FOUR
    assert seen.target == 40
    assert seen.scores == (12, 30)
    assert seen.hand_number == 0
    assert seen.phase is Phase.MUS
    assert seen.lance is None
    assert seen.history == ()


def test_the_legal_actions_are_the_ones_the_engine_accepts() -> None:
    environment = table(*STANDARD)
    assert environment.observation().legal_actions == (Mus(), NoMus())
    environment.step(NoMus())
    assert environment.observation().legal_actions == (environment.game.legal_actions())


def test_every_bet_size_is_offered() -> None:
    # Raise sizes are not restricted: an agent may bet any amount the rules allow.
    environment = table(*STANDARD)
    environment.step(NoMus())
    offered = environment.observation().legal_actions
    assert [a.stones for a in offered if isinstance(a, Envido)] == list(range(2, 41))
    environment.step(Envido(30))
    offered = environment.observation().legal_actions
    assert [a.stones for a in offered if isinstance(a, Envido)] == list(range(2, 11))


def test_the_others_see_how_many_cards_were_discarded_but_not_which() -> None:
    environment = table(*STANDARD)
    steps(environment, Mus(), Mus(), Mus(), Mus())
    environment.step(discard(environment.game, "C 7"))
    seen = environment.observation()
    assert seen.seat == 1
    assert seen.history[-1] == Move(0, Discarded(2), None)
    assert seen.discards == ()


def test_a_player_remembers_their_own_discards() -> None:
    environment = table(*STANDARD)
    steps(environment, Mus(), Mus(), Mus(), Mus())
    thrown = discard(environment.game, "C 7")
    environment.step(thrown)
    for text in ("4 5", "S", "A"):
        environment.step(discard(environment.game, text))
    seen = environment.observation()
    assert seen.seat == 0
    assert seen.discards == (thrown.cards,)
    assert len(seen.hand) == 4


def test_the_history_says_which_lance_each_action_belongs_to() -> None:
    environment = table(*STANDARD)
    steps(environment, NoMus(), Paso(), Envido(2), NoQuiero(), NoQuiero(), Paso())
    assert environment.observation().history == (
        Move(0, NoMus(), None),
        Move(0, Paso(), Lance.GRANDE),
        Move(1, Envido(2), Lance.GRANDE),
        Move(2, NoQuiero(), Lance.GRANDE),
        Move(0, NoQuiero(), Lance.GRANDE),
        Move(0, Paso(), Lance.CHICA),
    )


def test_the_open_bet_is_visible() -> None:
    environment = table(*STANDARD)
    steps(environment, NoMus(), Envido(3))
    seen = environment.observation()
    assert seen.seat == 1
    assert seen.lance is Lance.GRANDE
    assert seen.bet == Bet(bettor=0, stake=3, standing=1)


def test_accepted_stakes_and_declarations_are_visible() -> None:
    environment = table(*STANDARD)
    steps(environment, NoMus(), Envido(4), Quiero())
    steps(environment, Paso(), Paso(), Paso(), Paso())
    seen = environment.observation()
    assert seen.lance is Lance.PARES
    assert seen.pots == {Lance.GRANDE: 4, Lance.CHICA: 1}
    assert seen.pares_declared == (True, True, False, False)
    assert seen.juego_declared is None


def test_a_finished_hand_is_summarised_with_the_hands_shown() -> None:
    environment = table(*NOTHING)
    steps(environment, NoMus(), *[Paso()] * 12)
    (summary,) = environment.summaries
    assert summary.hand_number == 0
    assert summary.mano == 0
    assert summary.hands is not None
    assert [list(held) for held in summary.hands] == cards(*NOTHING)
    assert sum(award.stones for award in summary.awards) == 3
    assert summary.scores == (3, 0)
    assert summary.winner is None


def test_a_new_hand_starts_with_an_empty_history() -> None:
    environment = table(*NOTHING)
    steps(environment, NoMus(), *[Paso()] * 12)
    seen = environment.observation()
    assert seen.hand_number == 1
    assert seen.mano == 1
    assert seen.history == ()
    assert seen.pots == {}


def test_the_hands_stay_hidden_when_a_rejected_bet_ends_the_game() -> None:
    environment = table(*STANDARD, score=(39, 0))
    steps(environment, NoMus(), Envido(2), NoQuiero(), NoQuiero())
    (summary,) = environment.summaries
    assert summary.winner == 0
    assert summary.hands is None


def test_the_hands_are_shown_when_an_ordago_is_accepted() -> None:
    environment = table(*STANDARD)
    steps(environment, NoMus(), Ordago(), Quiero())
    (summary,) = environment.summaries
    assert summary.winner == 0
    assert summary.hands is not None


def test_the_hands_are_shown_when_the_count_ends_the_game() -> None:
    # The last bet is rejected, which does not reach the target; the count does.
    environment = table(*NOTHING, score=(37, 0))
    steps(environment, NoMus(), *[Paso()] * 8, Envido(2), NoQuiero(), NoQuiero())
    (summary,) = environment.summaries
    assert summary.winner == 0
    assert len(summary.awards) == 3
    assert summary.hands is not None


def test_an_illegal_action_is_an_error_and_changes_nothing() -> None:
    environment = table(*STANDARD)
    with pytest.raises(IllegalActionError):
        environment.step(Paso())
    assert environment.observation().history == ()
    assert environment.current_player == 0


def test_no_one_observes_or_acts_once_the_game_is_over() -> None:
    environment = table(*STANDARD)
    steps(environment, NoMus(), Ordago(), Quiero())
    assert environment.current_player is None
    with pytest.raises(ValueError):
        environment.observation()
    with pytest.raises(ValueError):
        environment.step(Paso())
