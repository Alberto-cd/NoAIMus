import numpy as np
import pytest

from noaimus.agents import AGENTS, NeuralAgent
from noaimus.runner.probes import CONCEPTS, layers, probe, probe_data, ridge_score


def _network() -> NeuralAgent:
    agent = AGENTS["ppo-v2"](0)
    assert isinstance(agent, NeuralAgent)
    return agent


def test_a_probe_reads_a_linear_concept_and_not_noise() -> None:
    rng = np.random.default_rng(0)
    inputs = rng.normal(size=(400, 5))
    target = inputs @ np.array([1.0, -2.0, 0.0, 0.5, 0.0])
    train = np.arange(400) % 4 != 0
    folds = np.arange(400) % 4
    assert ridge_score(inputs, target, train, folds) > 0.99
    noise = rng.normal(size=400)
    assert ridge_score(inputs, noise, train, folds) < 0.1


def test_every_concept_is_measured_at_every_decision() -> None:
    features, values, played = probe_data(_network().network, games=2)
    assert features.shape == (len(played), 195)
    assert set(values) == set(CONCEPTS)
    for value in values.values():
        assert value.shape == (len(played),)
    found = layers(_network().network, features)
    assert list(found) == ["inputs", "hidden layer 1", "hidden layer 2"]
    assert found["hidden layer 1"].shape == (len(played), 256)


def test_what_the_network_sees_is_read_from_its_layers() -> None:
    found = probe(_network().network, games=4)
    own = found["own strength in grande"]
    assert own["inputs"] == pytest.approx(1, abs=0.01)
    assert own["hidden layer 1"] > 0.8
