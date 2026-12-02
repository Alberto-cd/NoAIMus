import numpy as np
import pytest

from helpers import STANDARD, table
from noaimus.agents import AGENTS, Network, NeuralAgent
from noaimus.engine import Kings, NoMus, rank
from noaimus.env import encode
from noaimus.runner.checks import (
    across_networks,
    decisions,
    equivalent,
    faithfulness,
    randomised,
    recoloured,
    robustness,
    spearman,
    top_overlap,
)


def _network() -> Network:
    agent = AGENTS["ppo-v2"](0)
    assert isinstance(agent, NeuralAgent)
    return agent.network


def test_rank_correlation_and_top_overlap() -> None:
    a = np.array([0.1, -2.0, 0.5, 3.0])
    assert spearman(a, a) == pytest.approx(1)
    assert spearman(a, -a) == pytest.approx(-1)
    assert top_overlap(a, a, 2) == 1
    assert top_overlap(a, np.array([0.0, 0.1, 2.0, 3.0]), 2) == 0.5


def test_a_network_decides_in_games_against_experts() -> None:
    seen = decisions(_network(), games=2)
    assert seen
    assert all(len(o.legal_actions) > 1 for o in seen)


def test_suits_and_cards_of_the_same_rank_encode_alike() -> None:
    environment = table("R 3 C 7", *STANDARD[1:], mano=0)
    seen = environment.observation()
    assert np.array_equal(encode(seen), encode(recoloured(seen, 1)))
    swapped = equivalent(seen)
    assert swapped is not None
    assert swapped.hand != seen.hand
    held = sorted(rank(c, Kings.EIGHT) for c in seen.hand)
    assert sorted(rank(c, Kings.EIGHT) for c in swapped.hand) == held
    assert np.array_equal(encode(seen), encode(swapped))


def test_randomising_the_heads_keeps_the_hidden_layers() -> None:
    network = _network()
    heads = randomised(network, 1, "heads")
    trained, fresh = network.state_dict(), heads.state_dict()
    for name, weight in trained.items():
        same = bool((fresh[name] == weight).all())
        assert same == (not name.startswith(("policy.", "value.")))


def test_the_explanations_follow_the_network() -> None:
    network = _network()
    seen = decisions(network, games=1)[:12]
    found = faithfulness(network, seen)
    for method in ("integrated gradients", "shapley"):
        result = found[method]
        assert result["rank correlation with all randomised"]["mean"] < 0.5
        top = result["change in log-odds deleting the top features"]["1"]["mean"]
        drawn = result["change in log-odds deleting random features"]["1"]["mean"]
        assert top > drawn


def test_the_explanations_ignore_what_should_not_matter() -> None:
    network = _network()
    environment = table(*STANDARD, mano=0)
    environment.step(NoMus())
    seen = [environment.observation(), *decisions(network, games=1)[:6]]
    found = robustness(network, seen)
    for method in ("integrated gradients", "shapley"):
        assert found[method]["largest change with the suits moved"] == 0
        assert found[method]["largest change with a card of the same rank"] == 0
    assert found["shapley, seed 0 against seed 1"]["rank correlation"]["mean"] > 0.7


def test_a_network_agrees_with_itself_and_not_with_noise() -> None:
    network = _network()
    seen = decisions(network, games=1)[:8]
    same = across_networks([network, network], seen)
    assert same["integrated gradients"]["rank correlation"]["mean"] == pytest.approx(1)
    noise = across_networks([network, randomised(network, 3, "all")], seen)
    assert noise["integrated gradients"]["rank correlation"]["mean"] < 0.5
