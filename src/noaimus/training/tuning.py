"""Tuning a parametrised agent, with a (1+1) evolution strategy or with CMA-ES.

See "Tuning" in docs/STRATEGIES.md.
"""

import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from noaimus.agents import AGENTS, PARAMETRISED, TUNABLE
from noaimus.engine import GameConfig
from noaimus.runner.metrics import standings
from noaimus.runner.runs import EvaluationSettings, RunLog, Trial
from noaimus.runner.tournament import Team, play_evaluation
from noaimus.training.cma import CMA

type Parameters = dict[str, float]

# The opponents a run is tuned against unless it says otherwise. Tuning against
# one would make an agent that only beats that one.
POOL = ("random-low", "hand-strength", "expert")

# An opponent that is the agent itself, as the run has it so far: the best set
# of a (1+1) run, or the mean of a CMA-ES generation.
SELF = "self"

# CMA-ES also plays itself. Without the random agent it learns to read every
# bet as a weak signal, which a player who bets at random punishes; as the
# only player in the pool who bluffs wildly, it teaches the agent to read
# every órdago as a bluff. With a quarter of the weight it does neither.
CMA_POOL = ("hand-strength", "expert", SELF, "random-low")

# What a set of parameters is scored by: the stones won per hand, which varies
# less, or the share of matches won, which is what counts. They part ways for an
# agent that calls órdago, since an órdago wins a game but scores no stones.
FITNESS = ("stones", "wins")


@dataclass(frozen=True, slots=True)
class TuningSettings:
    """A (1+1) evolution strategy: one change at a time, kept if it does better."""

    agent: str = "hand-strength"
    trials: int = 100
    # The deals each trial is played on, each twice against every opponent.
    deals: int = 20
    opponents: tuple[str, ...] = POOL
    fitness: str = "stones"
    # The standard deviation of the change made to each parameter, as a share
    # of the values it may take.
    step_size: float = 0.05
    # A checkpoint is taken every this many trials, and every this many
    # checkpoints is evaluated. The first and the last are always both.
    checkpoint_every: int = 10
    evaluate_every: int = 1

    def __post_init__(self) -> None:
        _check(self.agent, self.opponents, self.step_size, self.evaluate_every)
        if self.fitness not in FITNESS:
            raise ValueError(f"fitness is one of {', '.join(FITNESS)}")
        if min(self.trials, self.deals, self.checkpoint_every) < 1:
            raise ValueError("trials, deals and checkpoints come one or more at a time")


@dataclass(frozen=True, slots=True)
class CmaSettings:
    """CMA-ES: a generation of changes at a time, and the mean moved towards the
    best of them.
    """

    agent: str = "expert"
    generations: int = 100
    # The points of a generation; if 0, the usual 4 + 3 ln n for n parameters.
    population: int = 0
    # The deals every point of a generation is played on, each twice against
    # every opponent.
    deals: int = 20
    opponents: tuple[str, ...] = CMA_POOL
    fitness: str = "wins"
    # The initial standard deviation of the search, as a share of the values
    # each parameter may take.
    step_size: float = 0.2
    # A checkpoint is taken every this many generations, and every this many
    # checkpoints is evaluated. The first and the last are always both.
    checkpoint_every: int = 10
    evaluate_every: int = 1

    def __post_init__(self) -> None:
        _check(self.agent, self.opponents, self.step_size, self.evaluate_every)
        if self.fitness not in FITNESS:
            raise ValueError(f"fitness is one of {', '.join(FITNESS)}")
        if min(self.generations, self.deals, self.checkpoint_every) < 1:
            raise ValueError(
                "generations, deals and checkpoints come one or more at a time"
            )
        if self.population == 1 or self.population < 0:
            raise ValueError("a generation has at least two points")


def _check(
    agent: str, opponents: Sequence[str], step_size: float, evaluate_every: int
) -> None:
    if agent not in TUNABLE:
        raise ValueError(f"there is no agent called {agent!r} that can be tuned")
    unknown = [name for name in opponents if name not in AGENTS and name != SELF]
    if unknown:
        raise ValueError(f"there is no agent called {unknown[0]!r}")
    if evaluate_every < 1 or not opponents or step_size <= 0:
        raise ValueError("a tuning run needs opponents and a step to take")


def tune(
    path: Path,
    settings: TuningSettings | CmaSettings,
    config: GameConfig | None = None,
    *,
    seed: int,
    evaluation: EvaluationSettings | None = None,
    on_trial: Callable[[Trial], None] | None = None,
    workers: int = 1,
) -> Parameters:
    """Tune the agent's parameters, logging the run to `path`, and return the
    best found.

    The parameters start from the agent's defaults. `workers` processes play
    the points of a CMA-ES generation side by side; the run is the same with
    any number of them.
    """
    config = config or GameConfig()
    with RunLog(
        path,
        method="tuning",
        config=config,
        seed=seed,
        settings=_logged(settings),
        evaluation=evaluation or EvaluationSettings(),
    ) as log:
        if isinstance(settings, CmaSettings):
            return _cma(log, settings, config, seed, on_trial, workers)
        return _one_plus_one(log, settings, config, seed, on_trial)


def _logged(settings: TuningSettings | CmaSettings) -> dict[str, object]:
    """The settings as the log states them, with the ranges searched."""
    defaults, ranges = TUNABLE[settings.agent]
    return {
        "optimiser": "cma-es" if isinstance(settings, CmaSettings) else "1+1-es",
        **asdict(settings),
        "opponents": list(settings.opponents),
        "ranges": {name: list(ranges[name]) for name in defaults},
    }


def _one_plus_one(
    log: RunLog,
    settings: TuningSettings,
    config: GameConfig,
    seed: int,
    on_trial: Callable[[Trial], None] | None,
) -> Parameters:
    """Each trial changes every parameter of the best set so far at random, and
    plays the new set and the best on the same deals, fresh for every trial,
    against the opponents. The new set is kept if it wins more stones per hand.
    """
    agent = settings.agent
    space = _Space(agent)
    rng = random.Random(seed)
    best = space.defaults
    log.evaluate(log.checkpoint(0, agent, best))
    checkpoints = 1
    for step in range(1, settings.trials + 1):
        candidate = space.values(
            [x + rng.gauss(0, settings.step_size) for x in space.position(best)],
            clamp=True,
        )
        deals = rng.randrange(2**32)
        fitness, incumbent = (
            fitness_of(
                agent,
                params,
                settings.opponents,
                settings.deals,
                config,
                deals,
                settings.fitness,
                itself=best,
            )
            for params in (candidate, best)
        )
        accepted = fitness > incumbent
        trial = log.trial(step, candidate, fitness, accepted)
        log.stats(step, {"best fitness": incumbent})
        if on_trial is not None:
            on_trial(trial)
        if accepted:
            best = candidate
        last = step == settings.trials
        if step % settings.checkpoint_every and not last:
            continue
        checkpoint = log.checkpoint(step, agent, best)
        if checkpoints % settings.evaluate_every == 0 or last:
            log.evaluate(checkpoint)
        checkpoints += 1
    return best


def _cma(
    log: RunLog,
    settings: CmaSettings,
    config: GameConfig,
    seed: int,
    on_trial: Callable[[Trial], None] | None,
    workers: int,
) -> Parameters:
    """Each generation plays its points and the mean they were drawn around on
    the same deals, fresh for every generation, and moves the mean towards the
    points that won the most stones per hand. The mean is the run's best guess,
    so it is what is kept and checkpointed.
    """
    agent = settings.agent
    space = _Space(agent)
    rng = np.random.default_rng(seed)
    search = CMA(
        space.position(space.defaults),
        settings.step_size,
        rng,
        settings.population or None,
    )
    log.evaluate(log.checkpoint(0, agent, space.defaults))
    checkpoints = 1
    with _pool(workers) as play:
        for step in range(1, settings.generations + 1):
            points = search.ask()
            tried = [space.values(point) for point in points]
            mean = space.values(search.mean)
            deals = int(rng.integers(2**32))
            fitness = play(
                [
                    (
                        agent,
                        p,
                        settings.opponents,
                        settings.deals,
                        config,
                        deals,
                        settings.fitness,
                        mean,
                    )
                    for p in [*tried, mean]
                ]
            )
            for params, value in zip(tried, fitness[:-1], strict=True):
                trial = log.trial(step, params, value, accepted=False)
                if on_trial is not None:
                    on_trial(trial)
            trial = log.trial(step, mean, fitness[-1], accepted=True)
            if on_trial is not None:
                on_trial(trial)
            log.stats(step, {"mean fitness": fitness[-1], "step size": search.sigma})
            search.tell(points, fitness[:-1])
            last = step == settings.generations
            if step % settings.checkpoint_every and not last:
                continue
            checkpoint = log.checkpoint(step, agent, space.values(search.mean))
            if checkpoints % settings.evaluate_every == 0 or last:
                log.evaluate(checkpoint)
            checkpoints += 1
    return space.values(search.mean)


class _Space:
    """The values an agent's parameters may take, as a cube of side 1.

    A position outside the cube is reflected back into it, so that a search can
    move freely and a parameter at the edge of its range can still be moved
    away from it in either direction.
    """

    def __init__(self, agent: str) -> None:
        defaults, ranges = TUNABLE[agent]
        self.defaults: Parameters = dict(defaults)
        self._ranges = [ranges[name] for name in self.defaults]

    def position(self, params: Mapping[str, float]) -> list[float]:
        return [
            (params[name] - low) / (high - low)
            for name, (low, high) in zip(self.defaults, self._ranges, strict=True)
        ]

    def values(self, position: Iterable[float], *, clamp: bool = False) -> Parameters:
        values = {}
        for name, x, (low, high) in zip(
            self.defaults, position, self._ranges, strict=True
        ):
            x = float(x)
            if clamp:
                x = min(1.0, max(0.0, x))
            else:
                x %= 2
                x = 2 - x if x > 1 else x
            values[name] = min(high, max(low, low + x * (high - low)))
        return values


type _Game = tuple[
    str, Parameters, tuple[str, ...], int, GameConfig, int, str, Parameters
]


@contextmanager
def _pool(workers: int) -> Iterator[Callable[[list[_Game]], list[float]]]:
    """A way to find the fitness of many sets of parameters, in `workers`
    processes at once.
    """
    if workers <= 1:
        yield lambda games: [fitness_of(*game) for game in games]
        return
    with ProcessPoolExecutor(workers) as executor:
        yield lambda games: list(executor.map(_fitness_of, games))


def _fitness_of(game: _Game) -> float:
    return fitness_of(*game)


def fitness_of(
    agent: str,
    params: Mapping[str, float],
    opponents: Sequence[str],
    deals: int,
    config: GameConfig,
    seed: int,
    fitness: str = "stones",
    itself: Mapping[str, float] | None = None,
) -> float:
    """How well the agent with the parameters does against the opponents, on
    `deals` deals drawn from the seed: the stones it wins per hand, or the share
    of matches it wins. The opponent "self" is the agent with the parameters
    `itself`.
    """
    candidate = Team("candidate", PARAMETRISED[agent](params))
    tournament = play_evaluation(
        candidate,
        [
            Team(name, PARAMETRISED[agent](itself or {}))
            if name == SELF
            else Team(name, AGENTS[name])
            for name in opponents
        ],
        config,
        deals=deals,
        seed=seed,
    )
    standing = standings(tournament)["candidate"]
    return standing.win_rate.value if fitness == "wins" else standing.stones
