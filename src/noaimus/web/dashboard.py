"""The dashboard: run logs, saved tournaments and the checks of the
explanations, as the page draws them.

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
    pooled_ratings,
    ratings,
    standings,
)
from noaimus.runner.results import decode_tournament, read_text
from noaimus.runner.runs import Run, load_run
from noaimus.runner.tournament import Tournament
from noaimus.web.overview import explanations_view, overview_view

# The deals of an evaluation whose games are offered to be replayed.
_SAMPLE_DEALS = 3


class FileError(LookupError):
    """A file the dashboard does not have, or cannot read."""


@dataclass(frozen=True, slots=True)
class _Stamp:
    """What tells two versions of a file apart without reading it."""

    modified: int
    size: int


# The round-robin of every agent, `noaimus.runner.everyone`'s file: when the
# runs directory holds it, the overview ranks the agents by it alone and the
# dashboard lists no other tournament.
ROUND_ROBIN = "everyone.json.gz"


class Library:
    """The run logs and saved tournaments in a directory and the ones below it.

    A file is only ever opened by a name that the listing gave, so no request
    can reach outside the directory. What was read from a file is kept until
    the file changes.
    """

    def __init__(self, root: Path | None) -> None:
        self.root = root
        self._kinds: dict[Path, tuple[_Stamp, str | None, dict[str, Any]]] = {}
        self._runs: dict[Path, tuple[_Stamp, Run]] = {}
        self._views: dict[Path, tuple[_Stamp, dict[str, Any]]] = {}
        self._tournaments: dict[Path, tuple[_Stamp, Tournament]] = {}
        self._overview: tuple[tuple[tuple[str, _Stamp], ...], dict[str, Any]] | None = (
            None
        )

    def files(self) -> list[dict[str, Any]]:
        """Every run log and tournament, the most recently changed first."""
        if self.root is None or not self.root.is_dir():
            return []
        found: list[tuple[int, dict[str, Any]]] = []
        for path in self.root.rglob("*.json*"):
            relative = path.relative_to(self.root)
            if any(part.startswith(".") for part in relative.parts):
                continue
            if not path.is_file() or not path.name.endswith(
                (".json", ".jsonl", ".json.gz")
            ):
                continue
            stat = path.stat()
            kind, about = self._kind(path, _Stamp(stat.st_mtime_ns, stat.st_size))
            if kind is None:
                continue
            modified = datetime.fromtimestamp(stat.st_mtime, UTC)
            file = {
                "name": relative.as_posix(),
                "kind": kind,
                "modified": modified.isoformat(timespec="seconds"),
                "bytes": stat.st_size,
                **about,
            }
            if kind == "tournament":
                file["round_robin"] = file["name"] == ROUND_ROBIN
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

    def run_view(self, name: str) -> dict[str, Any]:
        """The run's `run_view`, which is worked out again only once it changes.

        Its `version` changes whenever the log does, so a page following a run
        can ask whether there is anything new.
        """
        path = self._path(name, "run")
        run = self.run(name)
        stamp = self._runs[path][0]
        cached = self._views.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        view = {**run_view(run), "version": f"{stamp.modified}-{stamp.size}"}
        self._views[path] = (stamp, view)
        return view

    def version(self, name: str) -> str:
        """What tells this version of a file from the next, without reading it."""
        stamp = _stamp(self._path(name, "run"))
        return f"{stamp.modified}-{stamp.size}"

    def check(self, name: str) -> dict[str, Any]:
        """The results of a check of the explanations, as `check_view` gives them."""
        path = self._path(name, "check")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return check_view(name, data)
        except (KeyError, TypeError, ValueError) as error:
            raise FileError(f"{name} is not a check that can be read") from error

    def tournament(self, name: str) -> Tournament:
        path = self._path(name, "tournament")
        stamp = _stamp(path)
        cached = self._tournaments.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        try:
            tournament = decode_tournament(json.loads(read_text(path)))
        except (KeyError, TypeError, ValueError) as error:
            raise FileError(f"{name} is not a tournament that can be read") from error
        self._tournaments[path] = (stamp, tournament)
        return tournament

    def overview(self) -> dict[str, Any]:
        """Every agent ranked together, as `overview_view` gives them: by the
        round-robin when there is one, otherwise by every saved tournament
        pooled; worked out again only once one changes."""
        if self.root is None:
            return overview_view({})
        root = self.root
        names = [f["name"] for f in self.files() if f["kind"] == "tournament"]
        if ROUND_ROBIN in names:
            names = [ROUND_ROBIN]
        stamps = tuple((name, _stamp(root / name)) for name in names)
        if self._overview is not None and self._overview[0] == stamps:
            return self._overview[1]
        tournaments = {}
        for name in names:
            try:
                tournaments[name] = self.tournament(name)
            except FileError:
                continue
        view = {
            **overview_view(tournaments),
            "source": ROUND_ROBIN if names == [ROUND_ROBIN] else None,
        }
        self._overview = (stamps, view)
        return view

    def explanations(self) -> dict[str, Any]:
        """The results of every check of the explanations, as
        `explanations_view` gives them; of each kind, the most recent file."""
        found: dict[str, dict[str, Any]] = {}
        shown: dict[str, dict[str, Any]] = {}
        for file in self.files():
            if file["kind"] != "check":
                continue
            assert self.root is not None
            try:
                data = json.loads(
                    (self.root / file["name"]).read_text(encoding="utf-8")
                )
                view = check_view(file["name"], data)
            except (OSError, KeyError, TypeError, ValueError):
                continue
            if view["check"] not in found:
                found[view["check"]] = data
                shown[view["check"]] = view
        try:
            summary = explanations_view(found)
        except (KeyError, TypeError, ValueError) as error:
            raise FileError("the checks of the explanations cannot be read") from error
        return {**summary, "checks": shown}

    def _path(self, name: str, kind: str) -> Path:
        listed = {file["name"]: file["kind"] for file in self.files()}
        if listed.get(name) != kind:
            raise FileError(f"there is no {kind} called {name}")
        assert self.root is not None
        return self.root / name

    def _kind(self, path: Path, stamp: _Stamp) -> tuple[str | None, dict[str, Any]]:
        """Whether the file is a run log, a tournament, a check of the
        explanations, or none of them, and what the listing says of it: a run's
        method and how it ended, a tournament's teams and deals."""
        cached = self._kinds.get(path)
        if cached is not None and cached[0] == stamp:
            return cached[1], cached[2]
        kind: str | None = None
        about: dict[str, Any] = {}
        try:
            if path.suffix == ".jsonl":
                with path.open(encoding="utf-8") as file:
                    first = json.loads(file.readline())
                if first.get("type") == "run":
                    kind = "run"
                    about = {"method": first.get("method"), **_ending(path)}
            else:
                data = json.loads(read_text(path))
                if "pairings" in data:
                    kind = "tournament"
                    about = {"teams": list(data["teams"]), "deals": data["deals"]}
                elif check_kind(data) is not None:
                    kind = "check"
        except (
            OSError,
            EOFError,
            UnicodeDecodeError,
            ValueError,
            AttributeError,
            TypeError,
        ):
            pass
        self._kinds[path] = (stamp, kind, about)
        return kind, about


def _ending(path: Path) -> dict[str, Any]:
    """How a run log ended, from its last record: its status and the seconds
    it trained, or nothing while it is still going."""
    with path.open("rb") as file:
        file.seek(0, 2)
        size = file.tell()
        file.seek(max(0, size - 4096))
        lines = file.read().decode("utf-8", errors="replace").strip().splitlines()
    try:
        last = json.loads(lines[-1]) if lines else {}
    except ValueError:
        return {}
    if last.get("type") != "end":
        return {}
    return {"status": last.get("status"), "seconds": last.get("seconds")}


def check_kind(data: object) -> str | None:
    """Which check of the explanations a file holds the results of, as
    `python -m noaimus.runner.checks` and `noaimus.runner.probes` save them:
    "faithfulness", "robustness", "seeds" or "probes"; None for any other."""
    if not isinstance(data, dict) or "decisions" not in data:
        return None
    if "networks" in data:
        return "seeds"
    if "decisions scored" in data:
        return "probes"
    if "shapley, seed 0 against seed 1" in data:
        return "robustness"
    method = data.get("integrated gradients")
    if isinstance(method, dict) and "rank correlation with all randomised" in method:
        return "faithfulness"
    return None


def check_view(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """The results of a check, with every summary over decisions given as an
    estimate: its mean as the value, and the 10th and 90th percentiles."""
    check = check_kind(data)
    if check is None:
        raise ValueError(f"{name} holds no check of the explanations")
    return {"kind": "check", "check": check, "name": name, "results": _estimates(data)}


def _estimates(data: Any) -> Any:
    if isinstance(data, dict):
        if {"mean", "low", "high", "count"} <= data.keys():
            return {
                "value": data["mean"],
                "low": data["low"],
                "high": data["high"],
                "count": data["count"],
            }
        return {key: _estimates(value) for key, value in data.items()}
    return data


def run_view(run: Run) -> dict[str, Any]:
    """The run's settings, how far it has got, and how it improved.

    Every series is given by step and by the seconds spent training, so the
    page can draw it against either.
    """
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
        "code": None if run.code is None else dict(run.code),
        "status": run.status,
        "seconds": run.seconds,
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
        "curves": [
            _curve(e.checkpoint, e.tournament) | _at(e) for e in run.evaluations
        ],
        "trials": [
            {**_at(t), "fitness": t.fitness, "accepted": t.accepted, "params": t.params}
            for t in run.trials
        ],
        "best": _best(run),
        "stats": _stats(run),
        "ratings": _league_ratings(run),
        "pools": [{**_at(pool), "members": list(pool.members)} for pool in run.pools],
    }


def _at(record: Any) -> dict[str, Any]:
    """When a record was logged: its step and the seconds of training before it."""
    return {"step": record.step, "seconds": record.seconds}


def _curve(checkpoint: str, tournament: Tournament) -> dict[str, Any]:
    """A point of the training curves: how a checkpoint did in its evaluation."""
    overall = standings(tournament)[checkpoint]
    pairs = head_to_head(tournament)
    return {
        "checkpoint": checkpoint,
        "overall": {"win_rate": _estimate(overall.win_rate), "stones": overall.stones},
        "opponents": {
            name: {
                "win_rate": _estimate(pairs[checkpoint, name].win_rate),
                "stones": pairs[checkpoint, name].stones,
            }
            for name in tournament.teams
            if name != checkpoint
        },
        "behaviour": _behaviour(overall.behaviour),
    }


def _best(run: Run) -> list[dict[str, Any]]:
    """The best parameters a tuning run has found, after each of its trials.

    Before the first trial they are those of the run's first checkpoint.
    """
    if not run.trials:
        return []
    best: list[dict[str, Any]] = []
    current = None
    if run.checkpoints and run.checkpoints[0].step < run.trials[0].step:
        first = run.checkpoints[0]
        current = dict(first.params)
        best.append({**_at(first), "params": current})
    for trial in run.trials:
        if trial.accepted:
            current = dict(trial.params)
        if current is not None:
            best.append({**_at(trial), "params": current})
    return best


def _stats(run: Run) -> dict[str, list[dict[str, Any]]]:
    """Each training statistic, by name, in the order the run logged them."""
    series: dict[str, list[dict[str, Any]]] = {}
    for stats in run.stats:
        for name, value in stats.values.items():
            series.setdefault(name, []).append({**_at(stats), "value": value})
    return series


def _league_ratings(run: Run) -> list[dict[str, Any]]:
    """The rating of every checkpoint a self-play run has played in its leagues.

    The ratings are fitted to all the leagues together, so they are on one
    scale, averaging 1500 over the checkpoints.
    """
    if not run.leagues:
        return []
    rated = pooled_ratings([league.tournament for league in run.leagues])
    when = {c.id: c for c in run.checkpoints}
    return sorted(
        (
            {
                "checkpoint": name,
                "step": when[name].step,
                "seconds": when[name].seconds,
                "rating": _estimate(rating),
            }
            for name, rating in rated.items()
            if name in when
        ),
        key=lambda point: point["step"],
    )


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
        "games": _sample(tournament, checkpoint),
    }


def _sample(tournament: Tournament, checkpoint: str) -> list[dict[str, Any]]:
    """The games of the first few deals against each opponent, both ways round.

    Each is seen from the checkpoint's side, and can be played again by its
    seed to be replayed.
    """
    games = []
    for pairing in tournament.pairings:
        if pairing.teams[0] != checkpoint:
            continue
        for number, match in enumerate(pairing.matches[: 2 * _SAMPLE_DEALS]):
            for game in match.games:
                games.append(
                    {
                        "opponent": pairing.teams[1],
                        "deal": number // 2 + 1,
                        "swapped": match.swapped,
                        "seed": game.seed,
                        "won": game.winner == 0,
                        "scores": list(game.scores),
                        "hands": game.hands,
                    }
                )
    return games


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
