"""Training runs as log files.

A run appends to its log as it goes, one JSON object per line, so that the log
can be read while the run is still writing it. See "Run logs" in
docs/STRATEGIES.md.
"""

import contextlib
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import IO, Any, Self

from noaimus.agents import AGENTS, PARAMETRISED
from noaimus.engine import GameConfig
from noaimus.runner.game import GameRecord
from noaimus.runner.log import decode_config, encode_config
from noaimus.runner.provenance import provenance
from noaimus.runner.results import decode_tournament, encode_tournament
from noaimus.runner.tournament import Team, Tournament, play_evaluation, record_game

_VERSION = 1

# The reference opponents a checkpoint is evaluated against unless a run says
# otherwise: every baseline, from the strongest down.
REFERENCE = ("expert", "hand-strength", "random-low", "random", "passive")


@dataclass(frozen=True, slots=True)
class EvaluationSettings:
    """The fixed tournament every checkpoint of a run is evaluated in.

    Two runs evaluated with the same settings play the same deals against the
    same opponents, so their curves can be compared. The seed is the
    evaluation's own, not the run's, for that reason.
    """

    opponents: tuple[str, ...] = REFERENCE
    deals: int = 100
    seed: int = 0
    best_of: int = 1

    def __post_init__(self) -> None:
        unknown = [name for name in self.opponents if name not in AGENTS]
        if unknown:
            raise ValueError(f"there is no agent called {unknown[0]!r}")
        if not self.opponents:
            raise ValueError("an evaluation takes at least one opponent")

    def play(self, candidate: Team, config: GameConfig | None = None) -> Tournament:
        opponents = [Team(name, AGENTS[name]) for name in self.opponents]
        return play_evaluation(
            candidate,
            opponents,
            config,
            deals=self.deals,
            seed=self.seed,
            best_of=self.best_of,
        )


@dataclass(frozen=True, slots=True)
class Stats:
    """Training statistics at a step, such as a loss, by name."""

    step: int
    seconds: float
    values: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class Trial:
    """A set of parameters tried by a tuning run, and how well it did."""

    step: int
    seconds: float
    params: Mapping[str, float]
    fitness: float
    # Whether the run kept it as its best so far.
    accepted: bool


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """The agent as it was at a step, which can be built again from the log."""

    id: str
    step: int
    seconds: float
    # A name in PARAMETRISED, and the parameters to build it with.
    agent: str
    params: Mapping[str, Any]

    def team(self) -> Team:
        """Two copies of the agent, under the checkpoint's id."""
        return Team(self.id, PARAMETRISED[self.agent](self.params))


@dataclass(frozen=True, slots=True)
class Evaluation:
    """A checkpoint's evaluation tournament, at the step of the checkpoint."""

    checkpoint: str
    step: int
    seconds: float
    tournament: Tournament


@dataclass(frozen=True, slots=True)
class League:
    """A checkpoint of a self-play run against earlier ones, at its step.

    The ratings of a run's checkpoints are fitted to all its leagues together.
    """

    checkpoint: str
    step: int
    seconds: float
    tournament: Tournament


@dataclass(frozen=True, slots=True)
class Pool:
    """The opponents a self-play run trains against from a step on."""

    step: int
    seconds: float
    # Checkpoint ids, or names in AGENTS.
    members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Run:
    """Everything a run's log holds, as far as it has been written."""

    name: str
    # How the agent is trained, such as "tuning".
    method: str
    config: GameConfig
    seed: int
    # The method's own settings.
    settings: Mapping[str, Any]
    evaluation: EvaluationSettings
    # When the run started, in UTC and ISO 8601.
    started: str
    stats: tuple[Stats, ...] = ()
    trials: tuple[Trial, ...] = ()
    checkpoints: tuple[Checkpoint, ...] = ()
    evaluations: tuple[Evaluation, ...] = ()
    leagues: tuple[League, ...] = ()
    pools: tuple[Pool, ...] = ()
    # How the run ended, "finished", "stopped" or "failed", and after how many
    # seconds. None while it is still going, or if it died without saying.
    status: str | None = None
    seconds: float | None = None
    # The code that made the run, as `provenance` gives it; None in logs from
    # before it was recorded.
    code: Mapping[str, Any] | None = None


class RunLog:
    """The log a run writes as it goes. Every record is on disk once written.

    Times are the seconds the run has spent training, counted from its start
    without the time taken by evaluations, so that runs evaluated more or less
    often can be compared by time. Used as a context manager, the log is closed
    with the way the run ended.
    """

    def __init__(
        self,
        path: Path,
        *,
        method: str,
        config: GameConfig,
        seed: int,
        settings: Mapping[str, Any],
        evaluation: EvaluationSettings,
        name: str | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A log is never written over: it may hold a run that took hours.
        self._file: IO[str] = path.open("x", encoding="utf-8")
        self._started = time.perf_counter()
        # The seconds spent on evaluations, which the run's times leave out.
        self._evaluating = 0.0
        self.config = config
        self.evaluation = evaluation
        self._checkpoints: set[str] = set()
        self._write(
            {
                "type": "run",
                "version": _VERSION,
                "name": name or path.stem,
                "method": method,
                "config": encode_config(config),
                "seed": seed,
                "settings": dict(settings),
                "evaluation": {
                    **asdict(evaluation),
                    "opponents": list(evaluation.opponents),
                },
                "started": datetime.now(UTC).isoformat(timespec="seconds"),
                "code": provenance(),
            }
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if kind is None:
            self.close("finished")
        elif issubclass(kind, KeyboardInterrupt):
            self.close("stopped")
        else:
            self.close("failed")

    @property
    def seconds(self) -> float:
        """The seconds spent training since the run started."""
        return time.perf_counter() - self._started - self._evaluating

    @contextlib.contextmanager
    def aside(self) -> Iterator[None]:
        """Leave the time spent in the block out of the run's, as an
        evaluation's is: for measuring the agent rather than training it."""
        started = time.perf_counter()
        try:
            yield
        finally:
            self._evaluating += time.perf_counter() - started

    def stats(self, step: int, values: Mapping[str, float]) -> Stats:
        stats = Stats(step, self.seconds, dict(values))
        self._write({"type": "stats", **asdict(stats)})
        return stats

    def trial(
        self, step: int, params: Mapping[str, float], fitness: float, accepted: bool
    ) -> Trial:
        trial = Trial(step, self.seconds, dict(params), fitness, accepted)
        self._write({"type": "trial", **asdict(trial)})
        return trial

    def checkpoint(
        self, step: int, agent: str, params: Mapping[str, Any]
    ) -> Checkpoint:
        if agent not in PARAMETRISED:
            raise ValueError(f"there is no parametrised agent called {agent!r}")
        checkpoint = Checkpoint(f"step {step}", step, self.seconds, agent, params)
        if checkpoint.id in self._checkpoints:
            raise ValueError(f"there is already a checkpoint at step {step}")
        self._checkpoints.add(checkpoint.id)
        self._write({"type": "checkpoint", **asdict(checkpoint)})
        return checkpoint

    def evaluate(self, checkpoint: Checkpoint) -> Evaluation:
        """Play the checkpoint's evaluation tournament and log it."""
        started = time.perf_counter()
        tournament = self.evaluation.play(checkpoint.team(), self.config)
        self._evaluating += time.perf_counter() - started
        evaluation = Evaluation(
            checkpoint.id, checkpoint.step, checkpoint.seconds, tournament
        )
        self._write(
            {
                "type": "evaluation",
                "checkpoint": evaluation.checkpoint,
                "step": evaluation.step,
                "seconds": evaluation.seconds,
                "tournament": encode_tournament(tournament),
            }
        )
        return evaluation

    def league(self, checkpoint: Checkpoint, earlier: Sequence[Checkpoint]) -> League:
        """Play the checkpoint against earlier ones and log it.

        The league is played on the evaluation's deals, and its time is left
        out of the run's like an evaluation's.
        """
        if not earlier:
            raise ValueError("a league takes at least one earlier checkpoint")
        started = time.perf_counter()
        tournament = play_evaluation(
            checkpoint.team(),
            [other.team() for other in earlier],
            self.config,
            deals=self.evaluation.deals,
            seed=self.evaluation.seed,
            best_of=self.evaluation.best_of,
        )
        self._evaluating += time.perf_counter() - started
        league = League(checkpoint.id, checkpoint.step, checkpoint.seconds, tournament)
        self._write(
            {
                "type": "league",
                "checkpoint": league.checkpoint,
                "step": league.step,
                "seconds": league.seconds,
                "tournament": encode_tournament(tournament),
            }
        )
        return league

    def pool(self, step: int, members: Sequence[str]) -> Pool:
        pool = Pool(step, self.seconds, tuple(members))
        self._write({"type": "pool", **asdict(pool), "members": list(members)})
        return pool

    def close(self, status: str = "finished") -> None:
        if self._file.closed:
            return
        self._write({"type": "end", "status": status, "seconds": self.seconds})
        self._file.close()

    def _write(self, record: dict[str, Any]) -> None:
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        # A reader following the run sees every record as soon as it is logged.
        self._file.flush()


def evaluation_game(
    run: Run, checkpoint: str, opponent: str, seed: int, swapped: bool
) -> GameRecord:
    """Play again a game of a checkpoint's evaluation, and return its record.

    Only a game the evaluation played can be asked for: the seed is that of a
    game the checkpoint played against the opponent, with the checkpoint at
    seats 1 and 3 if `swapped`.
    """
    evaluation = next((e for e in run.evaluations if e.checkpoint == checkpoint), None)
    if evaluation is None:
        raise LookupError(f"{checkpoint} was not evaluated")
    played = any(
        game.seed == seed
        for pairing in evaluation.tournament.pairings
        if pairing.teams == (checkpoint, opponent)
        for match in pairing.matches
        if match.swapped == swapped
        for game in match.games
    )
    if not played:
        raise LookupError(f"{checkpoint} played no such game against {opponent}")
    agent = next(c for c in run.checkpoints if c.id == checkpoint)
    try:
        team = agent.team()
    except FileNotFoundError as error:
        # A run's log is kept on every machine, but most of its policies only
        # on the one that trained it.
        raise LookupError(
            f"{checkpoint} cannot be played again here: its agent's files are "
            f"not on this machine ({dict(agent.params)})"
        ) from error
    return record_game(
        team,
        Team(opponent, AGENTS[opponent]),
        run.config,
        seed=seed,
        swapped=swapped,
    )


def run_from_text(text: str) -> Run:
    """The run in a log's text. A last line still being written is left out.

    Records of a type this version does not know are skipped, so that newer
    methods can log more than older readers show.
    """
    lines = text.split("\n")
    # Everything after the last line break may be half written.
    complete, partial = lines[:-1], lines[-1]
    records = [json.loads(line) for line in complete if line.strip()]
    if partial.strip():
        with contextlib.suppress(json.JSONDecodeError):
            records.append(json.loads(partial))
    if not records or records[0].get("type") != "run":
        raise ValueError("a run log starts with the run it is the log of")
    header = records[0]
    if header["version"] != _VERSION:
        raise ValueError(f"unknown run log version {header['version']}")
    evaluation = header["evaluation"]
    found: dict[str, list[Any]] = {
        kind: []
        for kind in ("stats", "trial", "checkpoint", "evaluation", "league", "pool")
    }
    status, seconds = None, None
    for record in records[1:]:
        kind = record.pop("type")
        if kind == "end":
            status, seconds = record["status"], record["seconds"]
        elif kind in found:
            found[kind].append(_decode(kind, record))
    return Run(
        name=header["name"],
        method=header["method"],
        config=decode_config(header["config"]),
        seed=header["seed"],
        settings=header["settings"],
        evaluation=EvaluationSettings(
            opponents=tuple(evaluation["opponents"]),
            deals=evaluation["deals"],
            seed=evaluation["seed"],
            best_of=evaluation["best_of"],
        ),
        started=header["started"],
        code=header.get("code"),
        stats=tuple(found["stats"]),
        trials=tuple(found["trial"]),
        checkpoints=tuple(found["checkpoint"]),
        evaluations=tuple(found["evaluation"]),
        leagues=tuple(found["league"]),
        pools=tuple(found["pool"]),
        status=status,
        seconds=seconds,
    )


def load_run(path: Path) -> Run:
    return run_from_text(path.read_text(encoding="utf-8"))


def _decode(kind: str, record: dict[str, Any]) -> object:
    match kind:
        case "stats":
            return Stats(**record)
        case "trial":
            return Trial(**record)
        case "checkpoint":
            return Checkpoint(**record)
        case "evaluation" | "league":
            played = Evaluation if kind == "evaluation" else League
            return played(
                record["checkpoint"],
                record["step"],
                record["seconds"],
                decode_tournament(record["tournament"]),
            )
        case _:
            return Pool(record["step"], record["seconds"], tuple(record["members"]))
