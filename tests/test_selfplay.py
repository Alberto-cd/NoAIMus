import random
from pathlib import Path

import numpy as np
import pytest
import torch

from noaimus.agents import AGENTS, PARAMETRISED, Network, NeuralAgent
from noaimus.engine import Action, Envido, GameConfig
from noaimus.env import Environment, encode, legal_mask
from noaimus.runner.runs import EvaluationSettings, load_run
from noaimus.training import SELF, SelfPlaySettings, train_selfplay
from noaimus.training.selfplay import (
    Batch,
    _chance,
    _Game,
    batch_of,
    play_game,
    update,
)


def decisions(count: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Encoded observations and legal masks from random games."""
    rng = random.Random(seed)
    features: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    game = 0
    while len(features) < count:
        environment = Environment(GameConfig(), game)
        while environment.current_player is not None and len(features) < count:
            seen = environment.observation()
            if len(seen.legal_actions) > 1:
                features.append(encode(seen))
                masks.append(legal_mask(seen))
            environment.step(rng.choice(seen.legal_actions[:8]))
        game += 1
    return np.stack(features), np.stack(masks)


def test_an_update_makes_the_actions_with_advantage_likelier() -> None:
    network = Network.initial(0, hidden=(32,))
    features, masks = decisions(64)
    tensors = torch.from_numpy(features), torch.from_numpy(masks)
    with torch.no_grad():
        log_probs, values = network(*tensors)
    generator = torch.Generator().manual_seed(0)
    actions = torch.multinomial(log_probs.exp(), 1, generator=generator)[:, 0]
    taken = log_probs.gather(1, actions[:, None])[:, 0]
    advantages = torch.where(torch.arange(64) % 2 == 0, 1.0, -1.0)
    batch = Batch(*tensors, actions, taken, advantages, values, values)
    optimiser = torch.optim.Adam(network.parameters(), lr=1e-3)
    update(network, optimiser, batch, SelfPlaySettings(epochs=8), generator)
    with torch.no_grad():
        after = network(*tensors)[0].gather(1, actions[:, None])[:, 0]
    change = after - taken
    assert float(change[::2].mean()) > 0 > float(change[1::2].mean())


def test_a_network_is_saved_and_loaded_whole(tmp_path: Path) -> None:
    network = Network.initial(3, hidden=(16, 8), bets=(2, 7))
    network.save(tmp_path / "network.pt")
    loaded = Network.load(tmp_path / "network.pt")
    assert loaded.bets == (2, 7)
    assert loaded.hidden == (16, 8)
    for name, weight in network.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], weight)


def test_a_network_for_another_encoding_is_not_loaded(tmp_path: Path) -> None:
    network = Network.initial(3, hidden=(4,))
    network.save(tmp_path / "network.pt")
    saved = torch.load(tmp_path / "network.pt", weights_only=True)
    saved["features"] = saved["features"][:-1]
    torch.save(saved, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="another encoding"):
        Network.load(tmp_path / "old.pt")


def test_the_agent_plays_only_legal_actions_and_its_own_bet_sizes() -> None:
    network = Network.initial(1, hidden=(16,), bets=(2, 5))
    for game in range(5):
        environment = Environment(GameConfig(), game)
        agents = [NeuralAgent(network, seat + 10 * game) for seat in range(4)]
        while (seat := environment.current_player) is not None:
            seen = environment.observation()
            action = agents[seat].act(seen)
            assert action in seen.legal_actions
            if isinstance(action, Envido):
                assert action.stones in (2, 5)
            environment.step(action)


def test_the_agent_draws_its_choices_from_its_seed() -> None:
    network = Network.initial(1, hidden=(16,))

    def actions(seed: int) -> list[Action]:
        environment = Environment(GameConfig(), 7)
        agents = [NeuralAgent(network, seed + seat) for seat in range(4)]
        played: list[Action] = []
        while (seat := environment.current_player) is not None:
            action = agents[seat].act(environment.observation())
            played.append(action)
            environment.step(action)
        return played

    assert actions(0) == actions(0)
    assert actions(0) != actions(100)


def test_the_rewards_of_a_game_add_up_to_its_result() -> None:
    # Less the chance of winning at the start, which nothing a seat does changes.
    network = Network.initial(2, hidden=(16,))
    config = GameConfig()
    for seed in range(6):
        played = play_game(network, _Game(seed, 0, SELF), config)
        starts = [_chance(config, pair, Environment(config, seed)) for pair in (0, 1)]
        for trajectory in played.trajectories:
            pair = trajectory.seat % 2
            won = played.won if pair == 0 else not played.won
            total = float(trajectory.rewards.sum())
            assert total == pytest.approx(won - starts[pair], abs=1e-5)


def test_advantages_are_undiscounted_and_end_with_the_game() -> None:
    network = Network.initial(2, hidden=(16,))
    played = play_game(network, _Game(1, 1, "random"), GameConfig())
    assert len(played.trajectories) == 2
    batch = batch_of(played.trajectories, gae=1.0)
    first = played.trajectories[0]
    # With no discount and lambda 1, the return is every reward still to come.
    expected = np.cumsum(first.rewards[::-1])[::-1]
    returns = batch.returns[: len(expected)].numpy()
    assert returns == pytest.approx(expected, abs=1e-5)


SMALL = SelfPlaySettings(
    games=24,
    games_per_update=12,
    checkpoint_every=12,
    hidden=(16,),
    opponents=("random", "passive"),
    minibatch=256,
)
EVALUATION = EvaluationSettings(opponents=("random",), deals=2)


def test_a_run_logs_its_checkpoints_leagues_and_pool(tmp_path: Path) -> None:
    last = train_selfplay(tmp_path / "run.jsonl", SMALL, seed=4, evaluation=EVALUATION)
    run = load_run(tmp_path / "run.jsonl")
    assert run.method == "self-play"
    assert run.status == "finished"
    assert [c.step for c in run.checkpoints] == [0, 12, 24]
    assert [e.step for e in run.evaluations] == [0, 12, 24]
    assert [league.step for league in run.leagues] == [12, 24]
    assert run.pools[-1].members == (
        SELF,
        "step 0",
        "step 12",
        "step 24",
        "random",
        "passive",
    )
    assert {"policy loss", "entropy", "explained variance"} <= set(run.stats[0].values)
    assert last == tmp_path / "run-24.pt"
    team = PARAMETRISED["neural"](run.checkpoints[-1].params)
    assert isinstance(team(0), NeuralAgent)


def test_a_run_is_the_same_with_any_number_of_workers(tmp_path: Path) -> None:
    settings = SelfPlaySettings(
        games=16,
        games_per_update=16,
        checkpoint_every=16,
        evaluate_every=10,
        hidden=(16,),
        opponents=("random",),
    )
    runs = []
    for workers in (1, 2):
        path = tmp_path / f"run-{workers}.jsonl"
        last = train_selfplay(
            path, settings, seed=5, evaluation=EVALUATION, workers=workers
        )
        runs.append(Network.load(last))
    for name, weight in runs[0].state_dict().items():
        assert torch.equal(runs[1].state_dict()[name], weight), name


def test_a_separate_value_is_saved_and_loaded_whole(tmp_path: Path) -> None:
    network = Network.initial(3, hidden=(16,), separate=True)
    assert network.value_body is not None
    network.save(tmp_path / "network.pt")
    loaded = Network.load(tmp_path / "network.pt")
    assert loaded.separate
    for name, weight in network.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], weight)


def test_an_annealed_run_lowers_its_learning_rate(tmp_path: Path) -> None:
    settings = SelfPlaySettings(
        games=24,
        games_per_update=8,
        checkpoint_every=100,
        hidden=(16,),
        opponents=("random",),
        anneal=True,
        separate_value=True,
    )
    train_selfplay(tmp_path / "run.jsonl", settings, seed=6, evaluation=EVALUATION)
    rates = [s.values["learning rate"] for s in load_run(tmp_path / "run.jsonl").stats]
    assert rates == pytest.approx([3e-4, 2e-4, 1e-4])


def test_the_first_trained_network_plays_by_name() -> None:
    agent = AGENTS["ppo-v1"](0)
    environment = Environment(GameConfig(), 3)
    while (seat := environment.current_player) is not None:
        seen = environment.observation()
        action = agent.act(seen) if seat == 0 else seen.legal_actions[0]
        assert action in seen.legal_actions
        environment.step(action)
