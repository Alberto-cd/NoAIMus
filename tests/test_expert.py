import random
from itertools import combinations

import pytest

from helpers import cards, hand, table
from noaimus.agents import (
    AGENTS,
    EXPERT_RANGES,
    PARAMETRISED,
    ExpertAgent,
    ExpertParameters,
    odds,
    strength,
)
from noaimus.engine import (
    Action,
    Discard,
    Envido,
    GameConfig,
    Kings,
    Lance,
    Mus,
    NoMus,
    NoQuiero,
    Ordago,
    Paso,
    Quiero,
    full_deck,
    lance_key,
)
from noaimus.env import Environment
from noaimus.runner import Team, play_game, play_pairing

# Hands for the other three seats, none of which has pares or juego.
OTHERS = ("C 7 6 4", "S 5 4 A", "7 6 5 4")


def opening(text: str, agent: ExpertAgent | None = None, **options: object) -> Action:
    """What the expert at seat 0, the mano, does first in grande with the hand."""
    environment = table(text, *OTHERS, **options)
    environment.step(NoMus())
    return (agent or ExpertAgent()).act(environment.observation())


def answer(
    text: str, bet: Action, agent: ExpertAgent | None = None, **options: object
) -> Action:
    """What the expert at seat 1 answers when seat 0, the mano, bets in grande."""
    environment = table("C C S 4", text, "S 7 6 5", "S 6 5 A", **options)
    environment.step(NoMus())
    environment.step(bet)
    return (agent or ExpertAgent()).act(environment.observation())


def juego_against_a_bet(mano: int) -> Environment:
    """Seat 0 holds 31 and has to answer a bet in juego by seat 3, who has 31 too."""
    environment = table("R C S A", "7 6 5 4", "7 6 5 4", "R C S A", mano=mano)
    environment.step(NoMus())
    while environment.game.lance is not Lance.JUEGO:
        environment.step(Paso())
    while environment.current_player != 3:
        environment.step(Paso())
    environment.step(Envido(2))
    return environment


@pytest.mark.parametrize("lance", [Lance.GRANDE, Lance.PARES, Lance.PUNTO])
@pytest.mark.parametrize("kings", Kings)
def test_odds_count_the_opposing_hands_beaten_and_tied(
    lance: Lance, kings: Kings
) -> None:
    own = hand("R R 5 4")
    key = lance_key(lance, own, kings)
    assert key is not None
    wins = ties = part = total = 0
    for other in combinations([c for c in full_deck() if c not in own], 4):
        total += 1
        other_key = lance_key(lance, other, kings)
        juego = lance_key(Lance.JUEGO, other, kings) is not None
        if other_key is None or (lance is Lance.PUNTO and juego):
            continue
        part += 1
        wins += key > other_key
        ties += key == other_key
    found = odds(own, lance, kings)
    assert found == pytest.approx((wins / part, ties / part, part / total))
    assert strength(own, lance, kings) == pytest.approx(found.win + found.tie / 2)


def test_a_hand_that_takes_no_part_in_a_lance_has_no_odds() -> None:
    assert odds(hand("R C 7 4"), Lance.PARES, Kings.EIGHT) == (0, 0, 0)
    # A hand with juego does not play punto.
    assert odds(hand("R R R A"), Lance.PUNTO, Kings.EIGHT) == (0, 0, 0)


def test_the_expert_cuts_the_mus_with_a_good_hand() -> None:
    agent = ExpertAgent()
    for text in ("R R R A", "R R 6 5", "R C S A"):
        assert agent.act(table(text, *OTHERS).observation()) == NoMus()
    for text in ("C 7 6 5", "R S 7 6", "C C 5 4"):
        assert agent.act(table(text, *OTHERS).observation()) == Mus()


@pytest.mark.parametrize(
    ("held", "kept"),
    [
        # A king is kept, and so is a sota next to it.
        ("R S 6 5", "R S"),
        # Two kings and an as are a card away from 31.
        ("R R A 5", "R R A"),
        # A pair of aces is kept for chica and pares.
        ("A A 6 5", "A A"),
        ("7 6 5 4", ""),
    ],
)
def test_the_expert_keeps_the_cards_worth_keeping(held: str, kept: str) -> None:
    environment = table(held, *OTHERS)
    for _ in range(4):
        environment.step(Mus())
    thrown = ExpertAgent().act(environment.observation())
    assert isinstance(thrown, Discard)
    left = set(environment.game.hands[0]) - thrown.cards
    assert sorted(card.number for card in left) == sorted(
        card.number for card in cards(kept)[0]
    )


def test_the_expert_bets_with_a_strong_hand() -> None:
    assert opening("R R 7 5") == Envido(2)
    assert opening("C S 7 5") == Paso()


def test_the_expert_bets_with_less_when_it_speaks_last() -> None:
    assert opening("R S 7 5") == Paso()
    environment = table("S 7 6 4", "7 6 5 4", "C 6 5 4", "R S 7 5")
    environment.step(NoMus())
    for _ in range(3):
        environment.step(Paso())
    assert ExpertAgent().act(environment.observation()) == Envido(2)


def test_the_expert_answers_a_bet_by_the_strength_of_its_hand() -> None:
    answers = {
        text: answer(text, Envido(2)) for text in ("R R C 7", "R C S 7", "7 6 5 4")
    }
    assert answers == {"R R C 7": Envido(2), "R C S 7": Quiero(), "7 6 5 4": NoQuiero()}


def test_the_expert_needs_a_better_hand_for_a_bigger_bet() -> None:
    assert answer("R C S 7", Envido(2)) == Quiero()
    assert answer("R C S 7", Envido(10)) == NoQuiero()
    assert answer("R R C 7", Envido(10)) == Quiero()


def test_the_expert_wins_its_ties_only_with_those_who_speak_after_it() -> None:
    # 31 against 31: the nearest to the mano wins.
    agent = ExpertAgent()
    assert agent.act(juego_against_a_bet(mano=0).observation()) == Envido(2)
    assert agent.act(juego_against_a_bet(mano=3).observation()) == NoQuiero()


def test_the_expert_accepts_when_declining_would_lose_the_game() -> None:
    assert answer("7 6 5 4", Envido(2)) == NoQuiero()
    assert answer("7 6 5 4", Envido(2), score=(39, 0)) == Quiero()
    assert answer("7 6 5 4", Ordago(), score=(39, 0)) == Quiero()


def test_the_expert_accepts_an_ordago_more_readily_when_it_is_losing() -> None:
    # Seat 1 answers, so its pair has the second score.
    assert answer("R C S 7", Ordago()) == NoQuiero()
    assert answer("R C S 7", Ordago(), score=(30, 5)) == Quiero()
    assert answer("R R C 7", Ordago()) == Quiero()
    assert answer("R R C 7", Ordago(), score=(5, 30)) == NoQuiero()


def test_the_expert_calls_ordago_when_little_else_can_save_the_game() -> None:
    assert opening("R R C 7", score=(5, 36)) == Ordago()
    assert opening("R R C 7", score=(36, 5)) == Envido(2)
    assert opening("C S 7 5", score=(5, 36)) == Paso()


def test_the_expert_plays_complete_games_in_every_variant() -> None:
    config = GameConfig(kings=Kings.FOUR, target=30)
    for seed in range(3):
        agents = [AGENTS["expert" if seat % 2 else "random"](seed) for seat in range(4)]
        record = play_game(agents, config, seed=seed)
        assert record.scores[record.winner] == 30


def test_the_expert_beats_the_hand_strength_agent() -> None:
    expert, other = (Team(name, AGENTS[name]) for name in ("expert", "hand-strength"))
    pairing = play_pairing(expert, other, seeds=range(50))
    assert sum(match.winner == 0 for match in pairing.matches) > 55


def test_the_expert_with_its_own_parameters_is_the_expert() -> None:
    built = PARAMETRISED["expert"]({})
    for seed in range(3):
        agents = [ExpertAgent() if seat % 2 else built(seed) for seat in range(4)]
        assert play_game(agents, seed=seed) == play_game(
            [ExpertAgent() for _ in range(4)], seed=seed
        )
    assert built(0).name == "ExpertAgent"


def test_the_parameters_change_how_the_expert_plays() -> None:
    timid = ExpertAgent(ExpertParameters(bet=0.9))
    assert opening("R R 7 5") == Envido(2)
    assert opening("R R 7 5", timid) == Paso()
    assert timid.name == "ExpertAgent(bet=0.9)"


def test_the_expert_bluffs_as_often_as_it_is_told() -> None:
    always = ExpertAgent(ExpertParameters(bluff_grande=1.0))
    assert opening("C S 7 5", always) == Envido(2)
    # Only in the lances it is told to.
    assert opening("C S 7 5", ExpertAgent(ExpertParameters(bluff_chica=1.0))) == Paso()
    sometimes = [
        opening("C S 7 5", ExpertAgent(ExpertParameters(bluff_grande=0.3), seed))
        for seed in range(200)
    ]
    assert 40 < sometimes.count(Envido(2)) < 80


def test_the_expert_bluffs_the_same_way_from_the_same_seed() -> None:
    parameters = ExpertParameters(bluff_grande=0.5, bluff_pares=0.5)
    games = [
        play_game([ExpertAgent(parameters, seat) for seat in range(4)], seed=7)
        for _ in range(2)
    ]
    assert games[0] == games[1]


@pytest.mark.parametrize(
    "wrong", [{"bet": 1.5}, {"cut": -1.0}, {"margin": -2.0}, {"scale": 0.0}]
)
def test_the_expert_takes_parameters_only_within_their_range(
    wrong: dict[str, float],
) -> None:
    with pytest.raises(ValueError):
        ExpertParameters(**wrong)


def test_the_expert_raises_only_as_far_as_the_rules_allow() -> None:
    # A bet of 39 stones leaves no room to raise in a game to 40.
    eager = ExpertAgent(ExpertParameters(big_bet=40.0))
    assert answer("R R C 7", Envido(39), agent=eager) == Quiero()


def test_the_expert_plays_legal_games_with_any_parameters_in_range() -> None:
    rng = random.Random(0)
    for seed in range(20):
        parameters = [
            ExpertParameters(
                **{name: rng.uniform(*span) for name, span in EXPERT_RANGES.items()}
            )
            for _ in range(2)
        ]
        agents = [ExpertAgent(parameters[seat % 2], seat) for seat in range(4)]
        record = play_game(agents, seed=seed)
        assert max(record.scores) == 40


def test_the_tuned_expert_beats_the_expert() -> None:
    tuned, expert = (Team(name, AGENTS[name]) for name in ("tuned-expert", "expert"))
    pairing = play_pairing(tuned, expert, seeds=range(200))
    # About 61% of 400; 55% would be well outside its measured interval.
    assert sum(match.winner == 0 for match in pairing.matches) > 220
