"""Tuning the hand-strength agent's thresholds with a (1+1) evolution strategy.

See "Tuning" in docs/STRATEGIES.md.
"""

import random
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from noaimus.agents import AGENTS, PARAMETRISED, Thresholds
from noaimus.engine import GameConfig
from noaimus.runner.metrics import standings
from noaimus.runner.runs import EvaluationSettings, RunLog, Trial
from noaimus.runner.tournament import Team, play_evaluation

_AGENT = "hand-strength"


@dataclass(frozen=True, slots=True)
class TuningSettings:
    trials: int = 100
    # The deals each trial is played on, each twice against every opponent.
    deals: int = 20
    # The opponents a trial is played against. Tuning against one would make an
    # agent that only beats that one.
    opponents: tuple[str, ...] = ("random-low", "hand-strength", "expert")
    # The standard deviation of the change made to each threshold.
    step_size: float = 0.05
    # A checkpoint is taken every this many trials, and every this many
    # checkpoints is evaluated. The first and the last are always both.
    checkpoint_every: int = 10
    evaluate_every: int = 1

    def __post_init__(self) -> None:
        unknown = [name for name in self.opponents if name not in AGENTS]
        if unknown:
            raise ValueError(f"there is no agent called {unknown[0]!r}")
        if min(self.trials, self.deals, self.checkpoint_every) < 1:
            raise ValueError("trials, deals and checkpoints come one or more at a time")
        if self.evaluate_every < 1 or not self.opponents or self.step_size <= 0:
            raise ValueError("a tuning run needs opponents and a step to take")


def tune(
    path: Path,
    settings: TuningSettings,
    config: GameConfig | None = None,
    *,
    seed: int,
    evaluation: EvaluationSettings | None = None,
    on_trial: Callable[[Trial], None] | None = None,
) -> Thresholds:
    """Tune the thresholds, logging the run to `path`, and return the best found.

    Each trial changes every threshold of the best set so far at random, and
    plays the new set and the best on the same deals, fresh for every trial,
    against the opponents. The new set is kept if it wins more stones per hand.
    """
    config = config or GameConfig()
    rng = random.Random(seed)
    best = Thresholds()
    with RunLog(
        path,
        method="tuning",
        config=config,
        seed=seed,
        settings={
            **asdict(settings),
            "agent": _AGENT,
            "opponents": list(settings.opponents),
        },
        evaluation=evaluation or EvaluationSettings(),
    ) as log:
        log.evaluate(log.checkpoint(0, _AGENT, asdict(best)))
        checkpoints = 1
        for step in range(1, settings.trials + 1):
            candidate = _changed(best, settings.step_size, rng)
            deals = rng.randrange(2**32)
            fitness = _fitness(candidate, settings, config, deals)
            incumbent = _fitness(best, settings, config, deals)
            accepted = fitness > incumbent
            trial = log.trial(step, asdict(candidate), fitness, accepted)
            log.stats(step, {"best fitness": incumbent})
            if on_trial is not None:
                on_trial(trial)
            if accepted:
                best = candidate
            last = step == settings.trials
            if step % settings.checkpoint_every and not last:
                continue
            checkpoint = log.checkpoint(step, _AGENT, asdict(best))
            if checkpoints % settings.evaluate_every == 0 or last:
                log.evaluate(checkpoint)
            checkpoints += 1
    return best


def _changed(thresholds: Thresholds, size: float, rng: random.Random) -> Thresholds:
    return Thresholds(
        **{
            name: min(1.0, max(0.0, value + rng.gauss(0, size)))
            for name, value in asdict(thresholds).items()
        }
    )


def _fitness(
    thresholds: Thresholds, settings: TuningSettings, config: GameConfig, seed: int
) -> float:
    """The stones per hand the thresholds win against the opponents."""
    params: Mapping[str, float] = asdict(thresholds)
    candidate = Team("candidate", PARAMETRISED[_AGENT](params))
    opponents = [Team(name, AGENTS[name]) for name in settings.opponents]
    tournament = play_evaluation(
        candidate, opponents, config, deals=settings.deals, seed=seed
    )
    return standings(tournament)["candidate"].stones
