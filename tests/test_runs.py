import shutil
from pathlib import Path

import pytest

from noaimus.agents import Thresholds
from noaimus.agents.cfr import POLICIES
from noaimus.engine import GameConfig, Kings
from noaimus.runner import (
    EvaluationSettings,
    RunLog,
    evaluation_game,
    load_run,
    run_from_text,
    standings,
)
from noaimus.runner.cli import main
from noaimus.training import TuningSettings, tune

QUICK = EvaluationSettings(opponents=("passive", "random"), deals=2, seed=4)


def log(path: Path, **settings: object) -> RunLog:
    return RunLog(
        path,
        method="test",
        config=GameConfig(kings=Kings.FOUR, target=30),
        seed=7,
        settings=settings,
        evaluation=QUICK,
    )


def test_a_run_log_is_read_back_as_it_was_written(tmp_path: Path) -> None:
    path = tmp_path / "runs" / "first.jsonl"
    with log(path, rate=0.1) as run:
        run.stats(1, {"loss": 0.5})
        run.trial(1, {"bet": 0.7}, 0.25, True)
        checkpoint = run.checkpoint(1, "hand-strength", {"bet": 0.7})
        evaluation = run.evaluate(checkpoint)
        run.pool(1, ["step 1", "expert"])
    read = load_run(path)
    assert (read.name, read.method, read.seed) == ("first", "test", 7)
    assert read.config == GameConfig(kings=Kings.FOUR, target=30)
    assert read.settings == {"rate": 0.1}
    assert read.evaluation == QUICK
    assert [s.values for s in read.stats] == [{"loss": 0.5}]
    assert [(t.params, t.fitness, t.accepted) for t in read.trials] == [
        ({"bet": 0.7}, 0.25, True)
    ]
    assert read.checkpoints == (checkpoint,)
    assert read.evaluations == (evaluation,)
    assert [p.members for p in read.pools] == [("step 1", "expert")]
    assert read.status == "finished"


def test_a_league_plays_a_checkpoint_against_earlier_ones(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with log(path) as run:
        first = run.checkpoint(0, "hand-strength", {})
        second = run.checkpoint(1, "hand-strength", {"bet": 0.9})
        before = run.seconds
        league = run.league(second, [first])
        # Like an evaluation, a league's time is left out of the run's.
        assert run.seconds - before < 0.01
        with pytest.raises(ValueError):
            run.league(first, [])
    assert league.tournament.teams == ("step 1", "step 0")
    assert league.tournament.deals == QUICK.deals
    assert load_run(path).leagues == (league,)


def test_a_checkpoint_is_evaluated_against_the_reference_opponents(
    tmp_path: Path,
) -> None:
    with log(tmp_path / "run.jsonl") as run:
        checkpoint = run.checkpoint(0, "hand-strength", {})
        evaluation = run.evaluate(checkpoint)
    tournament = evaluation.tournament
    assert tournament.teams == ("step 0", "passive", "random")
    assert (tournament.deals, tournament.seed) == (2, 4)
    assert tournament.config == GameConfig(kings=Kings.FOUR, target=30)
    assert standings(tournament)["step 0"].matches == 8


def test_every_run_is_evaluated_on_the_same_deals(tmp_path: Path) -> None:
    def evaluated(name: str) -> object:
        with log(tmp_path / name) as run:
            evaluation = run.evaluate(run.checkpoint(0, "hand-strength", {}))
        return evaluation.tournament

    assert evaluated("first.jsonl") == evaluated("second.jsonl")


def test_a_checkpoint_builds_the_agent_it_was_taken_of(tmp_path: Path) -> None:
    with log(tmp_path / "run.jsonl") as run:
        run.checkpoint(3, "hand-strength", {"bet": 0.9})
    (checkpoint,) = load_run(tmp_path / "run.jsonl").checkpoints
    assert checkpoint.id == "step 3"
    agent = checkpoint.team().agent(0)
    assert getattr(agent, "thresholds", None) == Thresholds(bet=0.9)


def test_a_run_log_is_never_written_over(tmp_path: Path) -> None:
    log(tmp_path / "run.jsonl").close()
    with pytest.raises(FileExistsError):
        log(tmp_path / "run.jsonl")


def test_a_checkpoint_needs_an_agent_that_can_be_built_again(tmp_path: Path) -> None:
    with log(tmp_path / "run.jsonl") as run:
        with pytest.raises(ValueError):
            run.checkpoint(0, "passive", {})
        run.checkpoint(0, "hand-strength", {})
        with pytest.raises(ValueError):
            run.checkpoint(0, "hand-strength", {})


def test_a_run_still_going_is_read_as_far_as_it_is_written(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    run = log(path)
    run.stats(1, {"loss": 0.5})
    run.stats(2, {"loss": 0.4})
    text = path.read_text(encoding="utf-8")
    read = run_from_text(text)
    assert [s.step for s in read.stats] == [1, 2]
    assert read.status is None
    # A record cut off half way through being written is left out.
    cut = text[: text.rindex('"loss"')]
    assert [s.step for s in run_from_text(cut).stats] == [1]
    run.close()


def test_a_run_ends_with_how_it_ended(tmp_path: Path) -> None:
    with pytest.raises(KeyboardInterrupt), log(tmp_path / "stopped.jsonl"):
        raise KeyboardInterrupt
    with pytest.raises(RuntimeError), log(tmp_path / "failed.jsonl"):
        raise RuntimeError
    assert load_run(tmp_path / "stopped.jsonl").status == "stopped"
    assert load_run(tmp_path / "failed.jsonl").status == "failed"


def test_the_times_of_a_run_leave_out_its_evaluations(tmp_path: Path) -> None:
    slow = EvaluationSettings(opponents=("expert",), deals=10)
    run = RunLog(
        tmp_path / "run.jsonl",
        method="test",
        config=GameConfig(),
        seed=0,
        settings={},
        evaluation=slow,
    )
    before = run.seconds
    run.evaluate(run.checkpoint(0, "hand-strength", {}))
    assert run.seconds - before < 0.01
    run.close()


def test_records_of_an_unknown_kind_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with log(path) as run:
        run.stats(1, {"loss": 0.5})
    text = path.read_text(encoding="utf-8")
    newer = text.replace(
        '{"type": "stats"', '{"type": "attention", "heads": 4}\n{"type": "stats"'
    )
    assert run_from_text(newer).stats == run_from_text(text).stats


def test_a_run_log_of_an_unknown_version_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    log(path).close()
    text = path.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        run_from_text(text.replace('"version": 1', '"version": 2'))
    with pytest.raises(ValueError):
        run_from_text('{"type": "stats"}\n')


def tuned(path: Path, seed: int = 1) -> Thresholds:
    settings = TuningSettings(
        trials=4, deals=2, opponents=("random-low",), checkpoint_every=2
    )
    return Thresholds(**tune(path, settings, seed=seed, evaluation=QUICK))


def test_a_tuning_run_logs_every_trial_and_its_checkpoints(tmp_path: Path) -> None:
    best = tuned(tmp_path / "run.jsonl")
    run = load_run(tmp_path / "run.jsonl")
    assert run.method == "tuning"
    assert run.settings["agent"] == "hand-strength"
    assert [t.step for t in run.trials] == [1, 2, 3, 4]
    assert [s.step for s in run.stats] == [1, 2, 3, 4]
    assert [c.step for c in run.checkpoints] == [0, 2, 4]
    assert [e.step for e in run.evaluations] == [0, 2, 4]
    # The first checkpoint is the agent untuned, and the last the best found.
    assert Thresholds(**run.checkpoints[0].params) == Thresholds()
    assert Thresholds(**run.checkpoints[-1].params) == best
    assert run.status == "finished"


def test_a_tuning_run_keeps_only_the_trials_that_did_better(tmp_path: Path) -> None:
    tuned(tmp_path / "run.jsonl")
    run = load_run(tmp_path / "run.jsonl")
    best = Thresholds()
    for trial, stats in zip(run.trials, run.stats, strict=True):
        assert trial.accepted == (trial.fitness > stats.values["best fitness"])
        if trial.accepted:
            best = Thresholds(**trial.params)
    assert Thresholds(**run.checkpoints[-1].params) == best


def test_a_tuning_run_is_reproducible_from_its_seed(tmp_path: Path) -> None:
    def trials(name: str, seed: int) -> list[object]:
        tuned(tmp_path / name, seed)
        run = load_run(tmp_path / name)
        return [(t.params, t.fitness) for t in run.trials]

    first = trials("a.jsonl", 1)
    assert trials("b.jsonl", 1) == first
    assert trials("c.jsonl", 2) != first


def test_checkpoints_are_evaluated_every_so_often(tmp_path: Path) -> None:
    settings = TuningSettings(
        trials=5, deals=1, opponents=("passive",), checkpoint_every=1, evaluate_every=2
    )
    tune(tmp_path / "run.jsonl", settings, seed=0, evaluation=QUICK)
    run = load_run(tmp_path / "run.jsonl")
    assert [c.step for c in run.checkpoints] == [0, 1, 2, 3, 4, 5]
    # The first and the last are always evaluated.
    assert [e.step for e in run.evaluations] == [0, 2, 4, 5]


def test_the_tune_command_logs_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run.jsonl"
    arguments = [
        "tune",
        str(path),
        "--trials",
        "2",
        "--deals",
        "1",
        "--opponents",
        "passive",
        "--evaluation-opponents",
        "random",
        "--evaluation-deals",
        "1",
        "--seed",
        "3",
        "--target",
        "30",
    ]
    main(arguments)
    out = capsys.readouterr().out
    assert "Seed 3" in out
    assert "Best parameters" in out
    run = load_run(path)
    assert (run.seed, run.config.target) == (3, 30)
    assert run.evaluation.opponents == ("random",)
    assert len(run.trials) == 2
    # An existing log is left as it is.
    with pytest.raises(SystemExit):
        main(arguments)


def test_a_game_of_an_evaluation_is_played_again_as_it_was(tmp_path: Path) -> None:
    settings = EvaluationSettings(opponents=("random", "expert"), deals=2, best_of=3)
    path = tmp_path / "run.jsonl"
    with RunLog(
        path,
        method="test",
        config=GameConfig(target=30),
        seed=0,
        settings={},
        evaluation=settings,
    ) as run:
        run.evaluate(run.checkpoint(0, "hand-strength", {"bet": 0.8}))
    read = load_run(path)
    for pairing in read.evaluations[0].tournament.pairings:
        for match in pairing.matches:
            for game in match.games:
                record = evaluation_game(
                    read, "step 0", pairing.teams[1], game.seed, match.swapped
                )
                # The record is by seat; the result in the order of the pairing.
                winner = 1 - record.winner if match.swapped else record.winner
                scores = record.scores[::-1] if match.swapped else record.scores
                assert (winner, scores) == (game.winner, game.scores)
                assert record.config.target == 30
                first = 1 if match.swapped else 0
                assert record.agents[first] == record.agents[first + 2] == "step 0"
                assert record.agents[1 - first] == pairing.teams[1]


def test_only_a_game_the_evaluation_played_is_played_again(tmp_path: Path) -> None:
    path = tmp_path / "run.jsonl"
    with log(path) as run:
        run.evaluate(run.checkpoint(0, "hand-strength", {}))
        run.checkpoint(1, "hand-strength", {})
    read = load_run(path)
    game = read.evaluations[0].tournament.pairings[0].matches[0].games[0]
    evaluation_game(read, "step 0", "passive", game.seed, False)
    for checkpoint, opponent, seed, swapped in (
        ("step 1", "passive", game.seed, False),  # not evaluated
        ("step 0", "expert", game.seed, False),  # not an opponent
        ("step 0", "passive", game.seed + 1, False),  # not a seed it played
    ):
        with pytest.raises(LookupError):
            evaluation_game(read, checkpoint, opponent, seed, swapped)


def test_a_game_cannot_be_played_again_without_the_checkpoints_policy(
    tmp_path: Path,
) -> None:
    # As on a machine that has the run's log but not the checkpoint's policy.
    policy = tmp_path / "step.policy"
    shutil.copy(POLICIES["v1"], policy)
    path = tmp_path / "run.jsonl"
    with RunLog(
        path, method="test", config=GameConfig(), seed=0, settings={}, evaluation=QUICK
    ) as run:
        run.evaluate(run.checkpoint(0, "cfr", {"policy": policy.as_posix()}))
    read = load_run(path)
    game = read.evaluations[0].tournament.pairings[0].matches[0].games[0]
    evaluation_game(read, "step 0", "passive", game.seed, False)
    policy.unlink()
    with pytest.raises(LookupError, match="not on this machine"):
        evaluation_game(read, "step 0", "passive", game.seed, False)
