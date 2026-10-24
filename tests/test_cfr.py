"""CFR on an abstraction of one hand, its policy and its training run."""

from dataclasses import astuple
from pathlib import Path

import pytest

from noaimus._core import RawCfr, RawPolicy
from noaimus.agents import AGENTS, PARAMETRISED, TUNED_EXPERT, CFRAgent
from noaimus.engine import Envido, Mus
from noaimus.env import Environment
from noaimus.runner.runs import EvaluationSettings, load_run
from noaimus.training import CfrSettings, policy_path, train_cfr


@pytest.fixture(scope="module")
def trained() -> RawCfr:
    cfr = RawCfr(True, 40, list(astuple(TUNED_EXPERT)), [3])
    cfr.train(150_000)
    return cfr


def _play(policy: RawPolicy, seeds: range) -> list[CFRAgent]:
    """Games of two CFR agents against the tuned expert; the CFR agents."""
    agents = []
    for seed in seeds:
        env = Environment(seed=seed)
        ours = [CFRAgent(policy, seed), CFRAgent(policy, seed + 1)]
        seats = [ours[0], AGENTS["tuned-expert"](0), ours[1], AGENTS["tuned-expert"](1)]
        actions = []
        while env.current_player is not None:
            observation = env.observation()
            action = seats[observation.seat].act(observation)
            assert action in observation.legal_actions
            actions.append((observation.seat, observation, action))
            env.step(action)
        agents += ours
        for seat, observation, action in actions:
            if seat % 2 == 0:
                # The abstraction bets 2 or 5 stones, and asks for mus in at
                # most two rounds of a hand.
                if isinstance(action, Envido):
                    assert action.stones in (2, 5)
                if action == Mus():
                    assert len(observation.discards) < 2
    return agents


def test_the_policy_knows_what_a_seat_sees_in_real_games(trained: RawCfr) -> None:
    # The keys built from an observation are those training built from the
    # game, so the policy decides nearly everything once it has trained a while.
    agents = _play(trained.policy(), range(6))
    decided = sum(a.decided["policy"] for a in agents)
    fallback = sum(a.decided["fallback"] for a in agents)
    assert decided > 0
    assert fallback <= 0.1 * (decided + fallback)


def test_an_untrained_policy_falls_back_on_the_expert() -> None:
    empty = RawCfr(True, 40, list(astuple(TUNED_EXPERT)), [0]).policy()
    agents = _play(empty, range(1))
    assert all(a.decided["policy"] == 0 for a in agents)


def test_a_policy_is_saved_and_loaded(trained: RawCfr, tmp_path: Path) -> None:
    policy = trained.policy()
    path = tmp_path / "p.policy"
    policy.save(path)
    loaded = RawPolicy.load(path)
    # Only the information sets where a seat played the strategy are kept.
    assert loaded.infosets == policy.infosets <= trained.infosets
    # The probabilities are kept to 1/255, so the same draws mostly agree.
    original = _play(policy, range(2))
    again = _play(loaded, range(2))
    assert [a.decided for a in original] == [a.decided for a in again]


def test_training_is_the_same_on_any_number_of_threads(tmp_path: Path) -> None:
    files = []
    for threads in (1, 3):
        cfr = RawCfr(True, 40, list(astuple(TUNED_EXPERT)), [5], threads)
        cfr.train(5_000)
        files.append(tmp_path / f"{threads}.policy")
        cfr.policy().save(files[-1])
    assert files[0].read_bytes() == files[1].read_bytes()


def test_a_file_that_is_not_a_policy_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "bad.policy"
    path.write_bytes(b"not a policy at all")
    with pytest.raises(OSError, match="not a CFR policy"):
        RawPolicy.load(path)


def test_training_makes_the_policy_harder_to_exploit(trained: RawCfr) -> None:
    untrained = RawCfr(True, 40, list(astuple(TUNED_EXPERT)), [3])
    before = sum(untrained.exploitability(20_000, 10_000, [1])) - 1
    after = sum(trained.exploitability(20_000, 10_000, [1])) - 1
    assert after < before


def test_a_run_logs_exploitability_checkpoints_and_evaluations(tmp_path: Path) -> None:
    log = tmp_path / "cfr.jsonl"
    settings = CfrSettings(
        iterations=4_000,
        checkpoint_every=2_000,
        evaluate_every=2,
        response=1_000,
        response_hands=1_000,
    )
    evaluation = EvaluationSettings(opponents=("passive",), deals=2)
    last = train_cfr(log, settings, seed=4, evaluation=evaluation)
    run = load_run(log)
    assert run.method == "cfr"
    assert [s.step for s in run.stats] == [0, 2_000, 4_000]
    assert all("exploitability" in s.values for s in run.stats)
    assert [c.step for c in run.checkpoints] == [0, 2_000, 4_000]
    # The first and the last are evaluated, and every second between.
    assert [e.step for e in run.evaluations] == [0, 4_000]
    assert last == policy_path(log, 4_000) and last.exists()
    # A checkpoint plays again from its log, as the dashboard plays it.
    agent = PARAMETRISED["cfr"](run.checkpoints[-1].params)(0)
    assert isinstance(agent, CFRAgent)
