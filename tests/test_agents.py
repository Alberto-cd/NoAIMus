import math
from itertools import combinations

import pytest

from helpers import STANDARD, cards, hand, table
from noaimus.agents import (
    AGENTS,
    PARAMETRISED,
    HandStrengthAgent,
    PassiveAgent,
    RandomAgent,
    Thresholds,
    exponential,
    strength,
)
from noaimus.engine import (
    Discard,
    Envido,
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
from noaimus.env import Agent
from noaimus.runner import play_game, replay

# Agents that search at every decision, and so play one game a side against the
# random agent instead of every pairing.
_SEARCHING = {name for name in AGENTS if name.startswith(("determinised", "ismcts"))}
_QUICK = [name for name in AGENTS if name not in _SEARCHING]


@pytest.mark.parametrize("first", _QUICK)
@pytest.mark.parametrize("second", _QUICK)
def test_every_baseline_plays_complete_games(first: str, second: str) -> None:
    for seed in range(5):
        agents = [AGENTS[first if seat % 2 == 0 else second](seed) for seat in range(4)]
        record = play_game(agents, seed=seed)
        assert record.scores[record.winner] == 40


@pytest.mark.parametrize("searching", sorted(_SEARCHING))
def test_every_search_agent_plays_complete_games(searching: str) -> None:
    for seed, pair in enumerate((0, 1)):
        names = [searching if seat % 2 == pair else "random" for seat in range(4)]
        record = play_game([AGENTS[name](seed) for name in names], seed=seed)
        assert record.scores[record.winner] == 40


def test_the_random_agent_is_reproducible_from_its_seed() -> None:
    def game() -> object:
        return play_game([RandomAgent(seat) for seat in range(4)], seed=5)

    assert game() == game()


def test_the_random_agent_plays_every_kind_of_action() -> None:
    played = set()
    for seed in range(30):
        record = play_game([RandomAgent(seed + seat) for seat in range(4)], seed=seed)
        played |= {type(action) for _, action in record.actions}
    assert played == {Mus, NoMus, Discard, Paso, Envido, Ordago, Quiero, NoQuiero}


def test_the_random_agent_takes_a_distribution() -> None:
    environment = table(*STANDARD)
    environment.step(NoMus())
    agent = RandomAgent(0, lambda actions: [a == Envido(7) for a in actions])
    assert agent.act(environment.observation()) == Envido(7)


def test_a_random_agent_is_named_after_its_distribution() -> None:
    assert RandomAgent(0).name == "RandomAgent(uniform)"
    assert AGENTS["random-low"](0).name == "RandomAgent(exponential(rate=0.5, bet=0.5))"
    assert RandomAgent(0, exponential(1.0)).name == (
        "RandomAgent(exponential(rate=1.0, bet=None))"
    )


def test_the_exponential_distribution_favours_small_bets() -> None:
    weights = exponential(rate=0.5)([Paso(), Envido(2), Envido(3), Envido(4), Ordago()])
    assert weights[:2] == [1.0, 1.0]
    assert weights[2] == pytest.approx(math.exp(-0.5))
    assert weights[3] == pytest.approx(math.exp(-1.0))
    # An órdago is one stone beyond the largest bet.
    assert weights[4] == pytest.approx(math.exp(-1.5))
    assert exponential()([Quiero(), NoQuiero()]) == [1.0, 1.0]


def test_how_often_the_exponential_distribution_bets_can_be_set() -> None:
    weights = exponential(bet=0.2)(
        [Quiero(), NoQuiero(), Envido(2), Envido(3), Ordago()]
    )
    assert weights[:2] == pytest.approx([0.4, 0.4])
    assert sum(weights[2:]) == pytest.approx(0.2)
    assert weights[3] / weights[2] == pytest.approx(math.exp(-0.5))
    # With nothing to bet, the setting changes nothing.
    assert exponential(bet=0.2)([Mus(), NoMus()]) == [1.0, 1.0]
    assert exponential(bet=0.0)([Paso(), Envido(2)]) == [1.0, 0.0]
    with pytest.raises(ValueError):
        exponential(bet=1.5)


def test_random_games_last_longer_with_small_bets() -> None:
    def hands(name: str) -> int:
        total = 0
        for seed in range(20):
            agents = [AGENTS[name](seed + seat) for seat in range(4)]
            total += replay(play_game(agents, seed=seed)).game.hand_number + 1
        return total

    assert hands("random-low") > 2 * hands("random")


def test_the_passive_agent_never_bets_and_accepts_nothing() -> None:
    for seed in range(10):
        agents: list[Agent] = [
            PassiveAgent(),
            RandomAgent(seed),
            PassiveAgent(),
            RandomAgent(seed + 1),
        ]
        record = play_game(agents, seed=seed)
        own = {action for seat, action in record.actions if seat % 2 == 0}
        assert own <= {NoMus(), Paso(), NoQuiero()}


@pytest.mark.parametrize("lance", [Lance.GRANDE, Lance.CHICA, Lance.PARES, Lance.PUNTO])
@pytest.mark.parametrize("kings", Kings)
def test_strength_is_the_share_of_opposing_hands_beaten(
    lance: Lance, kings: Kings
) -> None:
    own = hand("R R 5 4")
    key = lance_key(lance, own, kings)
    assert key is not None
    wins = total = 0.0
    for other in combinations([c for c in full_deck() if c not in own], 4):
        other_key = lance_key(lance, other, kings)
        if other_key is None:
            continue
        if lance is Lance.PUNTO and lance_key(Lance.JUEGO, other, kings) is not None:
            continue
        total += 1
        wins += 1 if key > other_key else 0.5 if key == other_key else 0
    assert strength(own, lance, kings) == pytest.approx(wins / total)


def test_the_best_hands_are_nearly_certain_to_win() -> None:
    assert strength(hand("R R R R"), Lance.GRANDE, Kings.EIGHT) > 0.99
    assert strength(hand("A A A A"), Lance.CHICA, Kings.EIGHT) > 0.99
    assert strength(hand("R R R R"), Lance.PARES, Kings.EIGHT) > 0.99
    # Many hands with juego hold 31, and a tie counts as half a win.
    assert strength(hand("R R R A"), Lance.JUEGO, Kings.EIGHT) > 0.8


def test_a_hand_that_takes_no_part_in_a_lance_has_no_strength() -> None:
    assert strength(hand("R C 7 4"), Lance.PARES, Kings.EIGHT) == 0
    assert strength(hand("7 6 5 4"), Lance.JUEGO, Kings.EIGHT) == 0


def test_threes_are_kings_only_with_eight_kings() -> None:
    threes = hand("3 3 3 3")
    assert strength(threes, Lance.GRANDE, Kings.EIGHT) > 0.99
    assert strength(threes, Lance.GRANDE, Kings.FOUR) < 0.1


def test_hand_strength_cuts_the_mus_with_a_good_hand() -> None:
    agent = HandStrengthAgent()
    assert agent.act(table("R R R A", *STANDARD[1:]).observation()) == NoMus()
    assert agent.act(table("C 7 6 5", *STANDARD[1:]).observation()) == Mus()


def test_hand_strength_keeps_its_kings_when_it_discards() -> None:
    environment = table("R S 6 5", "C 7 6 4", "S 5 4 A", "7 6 5 4")
    agent = HandStrengthAgent()
    for _ in range(4):
        environment.step(Mus())
    (king,) = cards("R")[0]
    thrown = agent.act(environment.observation())
    assert isinstance(thrown, Discard)
    assert thrown.cards == frozenset(environment.game.hands[0]) - {king}


def test_hand_strength_bets_only_with_a_strong_hand() -> None:
    agent = HandStrengthAgent()
    strong = table("R R R C", "A A 4 5", "S 7 6 5", "R C S A")
    strong.step(NoMus())
    assert agent.act(strong.observation()) == Envido(2)
    weak = table("S 7 6 5", "A A 4 5", "R R R C", "R C S A")
    weak.step(NoMus())
    assert agent.act(weak.observation()) == Paso()


def test_hand_strength_answers_a_bet_by_the_strength_of_its_hand() -> None:
    agent = HandStrengthAgent()
    # Seat 1 answers a bet in grande with the best, a good and a bad hand.
    answers = {}
    for text in ("R R R R", "R C S 7", "7 6 5 4"):
        environment = table("C C S 4", text, "S 7 6 5", "S 6 5 A")
        environment.step(NoMus())
        environment.step(Envido(2))
        answers[text] = agent.act(environment.observation())
    assert answers == {"R R R R": Envido(2), "R C S 7": Quiero(), "7 6 5 4": NoQuiero()}


def test_hand_strength_needs_a_better_hand_for_a_bigger_bet() -> None:
    agent = HandStrengthAgent()
    answers = []
    for bet in (Envido(2), Envido(20), Ordago()):
        environment = table("C C S 4", "R C S 7", "S 7 6 5", "S 6 5 A")
        environment.step(NoMus())
        environment.step(bet)
        answers.append(agent.act(environment.observation()))
    assert answers == [Quiero(), NoQuiero(), NoQuiero()]


def test_hand_strength_acts_on_the_thresholds_it_is_given() -> None:
    environment = table("R R R C", "A A 4 5", "S 7 6 5", "R C S A")
    environment.step(NoMus())
    observation = environment.observation()
    assert HandStrengthAgent().act(observation) == Envido(2)
    assert HandStrengthAgent(Thresholds(bet=1.0)).act(observation) == Paso()


def test_a_threshold_is_a_probability() -> None:
    with pytest.raises(ValueError):
        Thresholds(accept=1.5)


def test_tuned_thresholds_are_in_the_agents_name() -> None:
    assert HandStrengthAgent().name == "HandStrengthAgent"
    assert HandStrengthAgent(Thresholds(bet=0.75)).name == (
        "HandStrengthAgent(strong=0.6, bet=0.75, accept=0.6, raise_=0.85, "
        "accept_ordago=0.95)"
    )


def test_a_parametrised_agent_is_built_from_its_parameters() -> None:
    agent = PARAMETRISED["hand-strength"]({"bet": 0.8})(0)
    assert isinstance(agent, HandStrengthAgent)
    assert agent.thresholds == Thresholds(bet=0.8)
