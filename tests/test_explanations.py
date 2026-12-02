import random
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch

from helpers import STANDARD, table
from noaimus.agents import (
    AGENTS,
    DeterminisedAgent,
    ExpertAgent,
    HandStrengthAgent,
    ISMCTSAgent,
    NeuralAgent,
)
from noaimus.agents.attribution import (
    counterfactuals,
    integrated_gradients,
    log_odds,
    shapley,
    typical,
)
from noaimus.engine import (
    Discard,
    Envido,
    GameConfig,
    NoMus,
    NoQuiero,
    Paso,
    Quiero,
)
from noaimus.env import (
    ACTIONS,
    FEATURES,
    Environment,
    Observation,
    encode,
    legal_mask,
)
from noaimus.runner.typical import typical_observation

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


def _decision() -> tuple[NeuralAgent, Observation]:
    environment = table(*STANDARD, mano=0, score=(12, 30))
    for action in (NoMus(), Paso(), Envido(5)):
        environment.step(action)
    agent = AGENTS["ppo-v2"](0)
    assert isinstance(agent, NeuralAgent)
    return agent, environment.observation()


def _change(agent: NeuralAgent, seen: Observation, action: int) -> float:
    """How far the action's log-odds move from the typical observation."""
    mask = torch.from_numpy(legal_mask(seen))[None]
    both = torch.from_numpy(np.stack([encode(seen), typical()]))
    with torch.no_grad():
        odds = log_odds(agent.network, both, mask, action)
    return float(odds[0] - odds[1])


def test_integrated_gradients_share_out_the_change_in_log_odds() -> None:
    agent, seen = _decision()
    action = ACTIONS.index("no quiero")
    shares = integrated_gradients(
        agent.network, encode(seen), legal_mask(seen), action, steps=512
    )
    assert shares.sum() == pytest.approx(_change(agent, seen, action), abs=0.05)


def test_shapley_values_share_out_the_change_in_log_odds_exactly() -> None:
    agent, seen = _decision()
    action = ACTIONS.index("no quiero")
    features = encode(seen)
    values = shapley(agent.network, features, legal_mask(seen), action)
    assert values.sum() == pytest.approx(_change(agent, seen, action), abs=1e-3)
    # A feature at its typical value is credited with nothing.
    assert not values[features == typical()].any()


def test_a_network_names_the_features_that_moved_its_choice() -> None:
    agent, seen = _decision()
    explained = agent.explain(seen)
    assert explained.action == NoQuiero()
    assert len(explained.factors) == 6
    weights = [abs(f.weight or 0) for f in explained.factors]
    assert weights == sorted(weights, reverse=True)
    assert all(f.name in FEATURES for f in explained.factors)
    total = sum(o.scores["probability"] for o in explained.options)
    assert total == pytest.approx(1, abs=1e-3)


@pytest.mark.parametrize(
    "build",
    [
        lambda seed: DeterminisedAgent(seed, worlds=12, objective="chance"),
        lambda seed: ISMCTSAgent(seed, seconds=None, iterations=40),
    ],
    ids=["determinised", "ismcts"],
)
def test_a_search_explains_the_decision_it_makes(build: Any) -> None:
    acting, explaining = build(5), build(5)
    explained_any = False
    for seen in observations(1):
        explained = explaining.explain(seen)
        assert explained.action == acting.act(seen)
        if not explained.options:
            continue
        explained_any = True
        assert explained.action in {o.action for o in explained.options}
        assert len(explained.worlds) == 5
        for world in explained.worlds:
            # Its own hand as it is, and no card dealt twice.
            assert world[seen.seat] == seen.hand
            dealt = [card for hand in world for card in hand]
            assert len(set(dealt)) == 16
    assert explained_any


def test_the_typical_observation_kept_is_the_one_computed() -> None:
    assert np.array_equal(typical(), typical_observation())


def test_a_network_says_which_card_would_change_its_mind() -> None:
    agent, seen = _decision()
    explained = agent.explain(seen)
    swaps = explained.counterfactuals
    # S 7 6 5 has four ranks, each swapped for the seven others of 8 reyes.
    assert len(swaps) == 4 * 7
    for swap in swaps:
        assert swap.out in seen.hand
        assert swap.into not in seen.hand
    turned = [s for s in swaps if s.action == Quiero()]
    assert {s.into.number for s in turned} == {12}
    assert "With R in place of" in explained.summary


def test_counterfactual_discards_throw_cards_of_the_changed_hand() -> None:
    environment = table(*STANDARD, mano=0)
    for _ in range(4):
        environment.step(environment.game.legal_actions()[0])
    seen = environment.observation()
    network = AGENTS["ppo-v2"](0)
    assert isinstance(network, NeuralAgent)
    action = int(np.argmax(legal_mask(seen)))
    for swap in counterfactuals(network.network, seen, action):
        changed = {swap.into if card == swap.out else card for card in seen.hand}
        assert isinstance(swap.action, Discard)
        assert swap.action.cards <= changed


def test_a_cfr_policy_gives_how_often_it_plays_each_choice() -> None:
    environment = table(*STANDARD, mano=0, score=(12, 30))
    for action in (NoMus(), Paso(), Envido(5)):
        environment.step(action)
    explained = AGENTS["cfr"](0).explain(environment.observation())
    assert "CFR policy" in explained.summary
    total = sum(o.scores["probability"] for o in explained.options)
    assert total == pytest.approx(1)
    assert explained.action in {o.action for o in explained.options}
    chances = [o.scores["probability"] for o in explained.options]
    assert chances == sorted(chances, reverse=True)
