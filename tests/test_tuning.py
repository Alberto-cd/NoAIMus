from pathlib import Path

import numpy as np
import pytest

from noaimus.agents import EXPERT_RANGES, ExpertParameters
from noaimus.engine import GameConfig
from noaimus.runner import EvaluationSettings, load_run
from noaimus.runner.cli import main
from noaimus.training import CmaSettings, TuningSettings, fitness_of, tune
from noaimus.training.cma import CMA

QUICK = EvaluationSettings(opponents=("passive",), deals=1, seed=4)


def test_cma_es_finds_the_top_of_a_hill() -> None:
    top = np.array([0.3, -1.2, 2.0, 0.5])
    search = CMA([0.0] * 4, 0.5, np.random.default_rng(0))
    for _ in range(150):
        points = search.ask()
        search.tell(points, [-float(np.sum((p - top) ** 2)) for p in points])
    assert np.allclose(search.mean, top, atol=1e-3)
    assert search.sigma < 0.01


def test_cma_es_finds_the_top_of_a_narrow_slanted_ridge() -> None:
    # The two coordinates matter a thousand times differently, along a diagonal.
    def height(p: np.ndarray) -> float:
        along, across = p[0] + p[1], p[0] - p[1]
        return -float(along**2 + 1000 * across**2)

    search = CMA([1.0, 2.0], 0.5, np.random.default_rng(1))
    for _ in range(300):
        points = search.ask()
        search.tell(points, [height(p) for p in points])
    assert np.allclose(search.mean, 0, atol=1e-3)


def test_cma_es_is_told_about_the_whole_generation() -> None:
    search = CMA([0.0, 0.0], 0.5, np.random.default_rng(0), population=6)
    points = search.ask()
    assert len(points) == 6
    with pytest.raises(ValueError):
        search.tell(points[:5], [0.0] * 5)
    with pytest.raises(ValueError):
        CMA([0.0], 0.5, np.random.default_rng(0), population=1)


def tuned(path: Path, workers: int = 1, seed: int = 1) -> dict[str, float]:
    settings = CmaSettings(
        generations=3,
        population=4,
        deals=1,
        opponents=("random-low",),
        checkpoint_every=2,
    )
    return tune(path, settings, seed=seed, evaluation=QUICK, workers=workers)


def test_a_cma_es_run_logs_every_generation_and_its_mean(tmp_path: Path) -> None:
    best = tuned(tmp_path / "run.jsonl")
    run = load_run(tmp_path / "run.jsonl")
    assert run.settings["optimiser"] == "cma-es"
    assert run.settings["agent"] == "expert"
    assert run.settings["ranges"]["cut"] == list(EXPERT_RANGES["cut"])
    # Four points and the mean in each generation; only the mean is kept.
    assert [t.step for t in run.trials] == [1] * 5 + [2] * 5 + [3] * 5
    assert [t.accepted for t in run.trials] == ([False] * 4 + [True]) * 3
    assert [s.step for s in run.stats] == [1, 2, 3]
    assert [c.step for c in run.checkpoints] == [0, 2, 3]
    # The first checkpoint is the agent untuned, and the last the mean found.
    assert ExpertParameters(**run.checkpoints[0].params) == ExpertParameters()
    assert run.checkpoints[-1].params == best
    assert run.trials[4].params == pytest.approx(run.checkpoints[0].params)


def test_cma_es_keeps_every_parameter_within_its_range(tmp_path: Path) -> None:
    tuned(tmp_path / "run.jsonl")
    for trial in load_run(tmp_path / "run.jsonl").trials:
        ExpertParameters(**trial.params)
    # The bluffs start at 0, the edge of their range, and move away from it.
    tried = [t.params["bluff_grande"] for t in load_run(tmp_path / "run.jsonl").trials]
    assert max(tried) > 0


def test_a_cma_es_run_is_the_same_in_any_number_of_processes(
    tmp_path: Path,
) -> None:
    def trials(name: str, workers: int, seed: int = 1) -> list[object]:
        tuned(tmp_path / name, workers, seed)
        return [(t.params, t.fitness) for t in load_run(tmp_path / name).trials]

    first = trials("a.jsonl", 1)
    assert trials("b.jsonl", 2) == first
    assert trials("c.jsonl", 1, seed=2) != first


def test_the_one_plus_one_strategy_can_tune_the_expert(tmp_path: Path) -> None:
    settings = TuningSettings(
        agent="expert", trials=2, deals=1, opponents=("passive",), checkpoint_every=2
    )
    best = tune(tmp_path / "run.jsonl", settings, seed=0, evaluation=QUICK)
    ExpertParameters(**best)
    assert load_run(tmp_path / "run.jsonl").settings["optimiser"] == "1+1-es"


@pytest.mark.parametrize(
    "wrong",
    [{"agent": "passive"}, {"population": 1}, {"generations": 0}, {"step_size": 0}],
)
def test_a_cma_es_run_needs_sensible_settings(wrong: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CmaSettings(**wrong)  # type: ignore[arg-type]


def test_the_tune_command_runs_cma_es(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "run.jsonl"
    main(
        [
            "tune",
            str(path),
            "--method",
            "cma-es",
            "--generations",
            "2",
            "--population",
            "3",
            "--deals",
            "1",
            "--opponents",
            "passive",
            "--evaluation-opponents",
            "random",
            "--evaluation-deals",
            "1",
            "--workers",
            "1",
            "--seed",
            "3",
        ]
    )
    out = capsys.readouterr().out
    assert "generation    2" in out
    assert "Best parameters" in out
    run = load_run(path)
    assert run.settings["agent"] == "expert"
    assert len(run.trials) == 8


def test_fitness_is_the_stones_per_hand_or_the_share_of_matches_won() -> None:
    def fitness(measure: str) -> float:
        return fitness_of(
            "expert", {}, ("passive",), 3, GameConfig(), 5, fitness=measure
        )

    assert 0 <= fitness("wins") <= 1
    assert fitness("stones") != fitness("wins")
    with pytest.raises(ValueError):
        CmaSettings(fitness="luck")


def test_cma_es_tunes_against_itself_and_not_the_random_agent() -> None:
    assert CmaSettings().opponents == ("hand-strength", "expert", "self")


def test_the_opponent_self_is_the_agent_as_tuned_so_far() -> None:
    def fitness(itself: dict[str, float], measure: str = "stones") -> float:
        return fitness_of(
            "expert", {}, ("self",), 5, GameConfig(), 3, measure, itself=itself
        )

    # Against an exact copy of itself, on duplicate deals, it breaks even.
    assert fitness({}, "wins") == pytest.approx(0.5)
    assert fitness({}) == pytest.approx(0.0)
    assert fitness({"bet": 1.0, "steal": 1.0}) != pytest.approx(0.0)


def test_a_run_can_tune_against_itself(tmp_path: Path) -> None:
    for settings in (
        CmaSettings(generations=2, population=3, deals=1),
        TuningSettings(agent="expert", trials=2, deals=1, opponents=("self",)),
    ):
        path = tmp_path / f"{type(settings).__name__}.jsonl"
        tune(path, settings, seed=0, evaluation=QUICK)
        assert "self" in load_run(path).settings["opponents"]
