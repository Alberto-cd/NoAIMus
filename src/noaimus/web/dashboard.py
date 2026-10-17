"""The dashboard: run logs and saved tournaments, as the page draws them.

The metrics are computed here, with the same code as the tables of `noaimus
report`, so the page and the terminal always agree. The page only draws them.
"""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from noaimus.engine import Lance
from noaimus.runner.log import encode_config
from noaimus.runner.metrics import (
    Behaviour,
    Estimate,
    Standing,
    head_to_head,
    ratings,
    standings,
)
from noaimus.runner.results import decode_tournament
from noaimus.runner.runs import Run, load_run
from noaimus.runner.tournament import Tournament


class FileError(LookupError):
    """A file the dashboard does not have, or cannot read."""


@dataclass(frozen=True, slots=True)
class _Stamp:
    """What tells two versions of a file apart without reading it."""

    modified: int
    size: int


class Library:
    """The run logs and saved tournaments in a directory and the ones below it.

    A file is only ever opened by a name that the listing gave, so no request
    can reach outside the directory. What was read from a file is kept until
    the file changes.
    """

    def __init__(self, root: Path | None) -> None:
        self.root = root
        self._kinds: dict[Path, tuple[_Stamp, str | None]] = {}
        self._runs: dict[Path, tuple[_Stamp, Run]] = {}

    def files(self) -> list[dict[str, Any]]:
        """Every run log and tournament, the most recently changed first."""
        if self.root is None or not self.root.is_dir():
            return []
        found: list[tuple[int, dict[str, Any]]] = []
        for path in self.root.rglob("*.json*"):
            relative = path.relative_to(self.root)
            if any(part.startswith(".") for part in relative.parts):
                continue
            if not path.is_file() or path.suffix not in (".json", ".jsonl"):
                continue
            stat = path.stat()
            kind = self._kind(path, _Stamp(stat.st_mtime_ns, stat.st_size))
            if kind is None:
                continue
            modified = datetime.fromtimestamp(stat.st_mtime, UTC)
            file = {
                "name": relative.as_posix(),
                "kind": kind,
                "modified": modified.isoformat(timespec="seconds"),
                "bytes": stat.st_size,
            }
            found.append((stat.st_mtime_ns, file))
        found.sort(key=lambda item: (-item[0], item[1]["name"]))
        return [file for _, file in found]

    def run(self, name: str) -> Run:
        path = self._path(name, "run")
        stamp = _stamp(path)
        cached = self._runs.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            run = load_run(path)
        except (KeyError, TypeError, ValueError) as error:
            raise FileError(f"{name} is not a run log that can be read") from error
        self._runs[path] = (stamp, run)
        return run

    def tournament(self, name: str) -> Tournament:
        path = self._path(name, "tournament")
        try:
            return decode_tournament(json.loads(path.read_text(encoding="utf-8")))
        except (KeyError, TypeError, ValueError) as error:
            raise FileError(f"{name} is not a tournament that can be read") from error

    def _path(self, name: str, kind: str) -> Path:
        listed = {file["name"]: file["kind"] for file in self.files()}
        if listed.get(name) != kind:
            raise FileError(f"there is no {kind} called {name}")
        assert self.root is not None
        return self.root / name

    def _kind(self, path: Path, stamp: _Stamp) -> str | None:
        """Whether the file is a run log, a tournament, or neither."""
        cached = self._kinds.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        kind = None
        try:
            with path.open(encoding="utf-8") as file:
                if path.suffix == ".jsonl":
                    first = json.loads(file.readline())
                    kind = "run" if first.get("type") == "run" else None
                else:
                    data = json.load(file)
                    kind = "tournament" if "pairings" in data else None
        except (OSError, UnicodeDecodeError, ValueError, AttributeError, TypeError):
            pass
        self._kinds[path] = (stamp, kind)
        return kind


def run_view(run: Run) -> dict[str, Any]:
    """The run's settings, how far it has got, and its checkpoints."""
    return {
        "kind": "run",
        "name": run.name,
        "method": run.method,
        "config": encode_config(run.config),
        "seed": run.seed,
        "settings": dict(run.settings),
        "evaluation": {
            **asdict(run.evaluation),
            "opponents": list(run.evaluation.opponents),
        },
        "started": run.started,
        "status": run.status,
        "seconds": run.seconds,
        "trials": len(run.trials),
        # The last step the run has logged anything about.
        "steps": max(
            [s.step for s in run.stats]
            + [t.step for t in run.trials]
            + [c.step for c in run.checkpoints],
            default=0,
        ),
        "checkpoints": [
            {
                "id": c.id,
                "step": c.step,
                "seconds": c.seconds,
                "agent": c.agent,
                "params": dict(c.params),
            }
            for c in run.checkpoints
        ],
        "evaluations": [
            {"checkpoint": e.checkpoint, "step": e.step, "seconds": e.seconds}
            for e in run.evaluations
        ],
    }


def evaluation_view(run: Run, checkpoint: str) -> dict[str, Any]:
    """How a checkpoint did against all its opponents, and against each.

    The opponents of an evaluation only play the checkpoint, so everything is
    seen from the checkpoint's side: ranking them would compare teams that never
    met.
    """
    for evaluation in run.evaluations:
        if evaluation.checkpoint == checkpoint:
            break
    else:
        raise FileError(f"{checkpoint} of {run.name} was not evaluated")
    tournament = evaluation.tournament
    pairs = head_to_head(tournament)
    opponents = [team for team in tournament.teams if team != checkpoint]
    return {
        "kind": "evaluation",
        "checkpoint": checkpoint,
        "step": evaluation.step,
        "config": encode_config(tournament.config),
        "seed": tournament.seed,
        "deals": tournament.deals,
        "best_of": tournament.best_of,
        "lances": [lance.value for lance in Lance],
        "overall": _standing(standings(tournament)[checkpoint]),
        "opponents": [
            {"name": name, **_standing(pairs[checkpoint, name])} for name in opponents
        ],
    }


def tournament_view(tournament: Tournament) -> dict[str, Any]:
    """The ranking, the head-to-head matrix, the lances and the way of playing."""
    table, rated, pairs = (
        standings(tournament),
        ratings(tournament),
        head_to_head(tournament),
    )
    teams = sorted(tournament.teams, key=lambda team: -rated[team].value)
    return {
        "kind": "tournament",
        "config": encode_config(tournament.config),
        "seed": tournament.seed,
        "deals": tournament.deals,
        "best_of": tournament.best_of,
        "lances": [lance.value for lance in Lance],
        "teams": [
            {"name": team, "rating": _estimate(rated[team]), **_standing(table[team])}
            for team in teams
        ],
        # By row and column in the order of the ranking: how the team of the
        # row did against the team of the column, or None if they never met.
        "head_to_head": [
            [
                None
                if (row, column) not in pairs
                else {
                    "win_rate": _estimate(pairs[row, column].win_rate),
                    "stones": pairs[row, column].stones,
                    "matches": pairs[row, column].matches,
                }
                for column in teams
            ]
            for row in teams
        ],
    }


def _standing(standing: Standing) -> dict[str, Any]:
    return {
        "win_rate": _estimate(standing.win_rate),
        "stones": standing.stones,
        "matches": standing.matches,
        "games": standing.games,
        "lances": {lance.value: standing.lances[lance] for lance in Lance},
        "behaviour": _behaviour(standing.behaviour),
    }


def _behaviour(behaviour: Behaviour) -> dict[str, Any]:
    return {
        **asdict(behaviour),
        # Cutting the mus is not saying mus, when asked.
        "cuts": None if behaviour.mus is None else 1 - behaviour.mus,
        "lances": {
            lance.value: asdict(rates) for lance, rates in behaviour.lances.items()
        },
    }


def _estimate(estimate: Estimate) -> dict[str, float]:
    return estimate._asdict()


def _stamp(path: Path) -> _Stamp:
    try:
        stat = path.stat()
    except OSError as error:
        raise FileError(f"{path.name} cannot be read") from error
    return _Stamp(stat.st_mtime_ns, stat.st_size)
