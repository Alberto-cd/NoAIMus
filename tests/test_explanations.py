import random
from collections.abc import Iterator

import pytest

from helpers import STANDARD, table
from noaimus.agents import AGENTS, ExpertAgent, HandStrengthAgent
from noaimus.engine import Discard, Envido, GameConfig, NoMus, NoQuiero, Paso
from noaimus.env import Environment, Observation

_SEARCHING = {name for name in AGENTS if name.startswith(("determinised", "ismcts"))}


def observations(games: int) -> Iterator[Observation]:
    """Every observation of some games between random players."""
    rng = random.Random(0)
    for seed in range(games):
        environment = Environment(GameConfig(), seed)
        while environment.current_player is not None:
            seen = environment.observation()
            yield seen
            environment.step(rng.choice(seen.legal_actions[:6]))


@pytest.mark.parametrize("name", sorted(set(AGENTS) - _SEARCHING))
def test_an_explanation_makes_the_decision_the_agent_makes(name: str) -> None:
    # The same agent from the same seed decides the same, whether asked to act
    # or to explain, decision after decision.
    acting, explaining = AGENTS[name](3), AGENTS[name](3)
    for seen in observations(4):
        explained = explaining.explain(seen)
        assert explained.action == acting.act(seen)
        assert explained.action in seen.legal_actions
        assert explained.summary


def test_the_expert_says_what_its_hand_is_worth_when_it_cuts_the_mus() -> None:
    seen = table(*STANDARD, mano=0).observation()
    explained = ExpertAgent().explain(seen)
    assert explained.action == NoMus()
    assert explained.summary.startswith("Cuts the mus")
    (factor,) = explained.factors
    assert factor.threshold == 4.0
    assert factor.value >= factor.threshold


def test_the_expert_compares_its_chance_with_what_a_bet_makes_worth_risking() -> None:
    environment = table(*STANDARD, mano=0, score=(12, 30))
    for action in (NoMus(), Paso(), Envido(5)):
        environment.step(action)
    # Seat 2 holds S 7 6 5 against a bet of 5 in grande.
    explained = ExpertAgent().explain(environment.observation())
    assert explained.action == NoQuiero()
    assert explained.summary.startswith("Declines envido 5")
    chance = explained.factors[0]
    assert chance.name == "chance of winning grande"
    assert chance.threshold is not None
    assert chance.value < chance.threshold


def test_the_expert_weighs_every_discard() -> None:
    environment = table(*STANDARD, mano=0)
    for _ in range(4):
        environment.step(environment.game.legal_actions()[0])
    seen = environment.observation()
    explained = ExpertAgent().explain(seen)
    assert isinstance(explained.action, Discard)
    assert len(explained.options) == 15
    best = max(o.scores["worth after the draw"] for o in explained.options)
    assert explained.factors[0].value == best


def test_a_tuned_expert_says_when_it_bluffs() -> None:
    always = ExpertAgent(
        ExpertAgent().parameters.__class__(bluff_grande=1.0, bet=1.0, steal=1.0)
    )
    environment = table(*STANDARD, mano=0)
    environment.step(NoMus())
    explained = always.explain(environment.observation())
    assert explained.action == Envido(2)
    assert explained.summary.startswith("Bluffs")


def test_hand_strength_names_the_threshold_it_compared() -> None:
    environment = table(*STANDARD, mano=0)
    environment.step(NoMus())
    explained = HandStrengthAgent().explain(environment.observation())
    (factor,) = explained.factors
    assert factor.name == "strength in grande"
    assert factor.threshold == 0.7


def test_a_random_agent_gives_the_chance_of_every_action() -> None:
    seen = table(*STANDARD, mano=0).observation()
    explained = AGENTS["random"](0).explain(seen)
    assert len(explained.options) == len(seen.legal_actions)
    total = sum(o.scores["probability"] for o in explained.options)
    assert total == pytest.approx(1)
