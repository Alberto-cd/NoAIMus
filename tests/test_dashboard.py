import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from noaimus.agents import AGENTS
from noaimus.engine import GameConfig, Lance
from noaimus.runner import (
    Checkpoint,
    EvaluationSettings,
    RunLog,
    Team,
    evaluation_game,
    head_to_head,
    load_run,
    load_tournament,
    play_tournament,
    ratings,
    save,
    save_tournament,
    standings,
    tournament_to_json,
)
from noaimus.runner.game import play_game
from noaimus.training import TuningSettings, tune
from noaimus.web import App
from noaimus.web.dashboard import Library, evaluation_view, run_view, tournament_view
from noaimus.web.overview import explanations_view, overview_view

EVALUATION = EvaluationSettings(opponents=("passive", "random"), deals=2, seed=4)


def small_tournament() -> Any:
    names = ("hand-strength", "random-low", "passive")
    return play_tournament([Team(n, AGENTS[n]) for n in names], deals=4, seed=1)


def small_run(path: Path) -> None:
    settings = TuningSettings(
        trials=2, deals=1, opponents=("passive",), checkpoint_every=1
    )
    tune(path, settings, seed=1, evaluation=EVALUATION)


@pytest.fixture
def runs(tmp_path: Path) -> Path:
    """A runs directory with a run, a tournament, and files that are neither."""
    small_run(tmp_path / "tuning.jsonl")
    (tmp_path / "older").mkdir()
    save_tournament(small_tournament(), tmp_path / "older" / "baselines.json")
    agents = [AGENTS["passive"](seat) for seat in range(4)]
    save(play_game(agents, seed=1), tmp_path / "game.json")
    (tmp_path / "notes.json").write_text("not json", encoding="utf-8")
    (tmp_path / "other.jsonl").write_text('{"type": "x"}\n', encoding="utf-8")
    (tmp_path / ".hidden").mkdir()
    save_tournament(small_tournament(), tmp_path / ".hidden" / "secret.json")
    return tmp_path


def get(app: App, path: str) -> tuple[int, dict[str, Any]]:
    status, _, body = app.handle("GET", path)
    return status, json.loads(body)


def test_the_library_lists_run_logs_and_tournaments_only(runs: Path) -> None:
    files = Library(runs).files()
    assert {(f["name"], f["kind"]) for f in files} == {
        ("tuning.jsonl", "run"),
        ("older/baselines.json", "tournament"),
    }


def test_a_gzipped_tournament_is_saved_listed_and_read(tmp_path: Path) -> None:
    tournament = small_tournament()
    save_tournament(tournament, tmp_path / "big.json.gz")
    save_tournament(tournament, tmp_path / "again.json.gz")
    first = (tmp_path / "big.json.gz").read_bytes()
    assert first[:2] == b"\x1f\x8b"
    library = Library(tmp_path)
    assert {(f["name"], f["kind"]) for f in library.files()} == {
        ("big.json.gz", "tournament"),
        ("again.json.gz", "tournament"),
    }
    assert library.tournament("big.json.gz") == tournament
    assert load_tournament(tmp_path / "big.json.gz") == tournament
    # The same tournament gives the same bytes, whatever the file is called.
    assert first == (tmp_path / "again.json.gz").read_bytes()


def test_the_library_lists_the_most_recently_changed_first(runs: Path) -> None:
    library = Library(runs)
    os.utime(runs / "tuning.jsonl", (1000, 1000))
    os.utime(runs / "older" / "baselines.json", (2000, 2000))
    assert [f["name"] for f in library.files()] == [
        "older/baselines.json",
        "tuning.jsonl",
    ]
    os.utime(runs / "tuning.jsonl", (3000, 3000))
    assert library.files()[0]["name"] == "tuning.jsonl"


def test_without_a_directory_there_is_nothing_to_list(tmp_path: Path) -> None:
    assert Library(None).files() == []
    assert Library(tmp_path / "missing").files() == []


def test_only_a_listed_file_is_opened(runs: Path) -> None:
    library = Library(runs)
    assert library.tournament("older/baselines.json") == small_tournament()
    for name in ("game.json", ".hidden/secret.json", "../x.json", "tuning.jsonl"):
        with pytest.raises(LookupError):
            library.tournament(name)
    with pytest.raises(LookupError):
        library.run("older/baselines.json")


def test_a_run_is_read_again_only_once_it_changes(runs: Path) -> None:
    library = Library(runs)
    run = library.run("tuning.jsonl")
    assert library.run("tuning.jsonl") is run
    with (runs / "tuning.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"type": "stats", "step": 9, "seconds": 1.0, "values": {}}\n')
    assert library.run("tuning.jsonl").stats[-1].step == 9


def test_a_tournament_view_has_the_numbers_of_the_report() -> None:
    tournament = small_tournament()
    view = tournament_view(tournament)
    table, rated, pairs = (
        standings(tournament),
        ratings(tournament),
        head_to_head(tournament),
    )
    names = [team["name"] for team in view["teams"]]
    # Best first, as in the report.
    assert names == sorted(tournament.teams, key=lambda t: -rated[t].value)
    for team in view["teams"]:
        name = team["name"]
        assert team["rating"]["value"] == rated[name].value
        assert team["win_rate"] == table[name].win_rate._asdict()
        assert team["stones"] == table[name].stones
        assert sum(team["lances"].values()) == pytest.approx(team["stones"])
    for i, row in enumerate(names):
        for j, column in enumerate(names):
            cell = view["head_to_head"][i][j]
            if row == column:
                assert cell is None
            else:
                assert cell["win_rate"]["value"] == pairs[row, column].win_rate.value
    json.dumps(view)


def test_an_evaluation_is_seen_from_the_checkpoints_side(runs: Path) -> None:
    run = load_run(runs / "tuning.jsonl")
    view = evaluation_view(run, "step 2")
    tournament = run.evaluations[-1].tournament
    pairs = head_to_head(tournament)
    assert view["checkpoint"] == "step 2"
    assert [o["name"] for o in view["opponents"]] == ["passive", "random"]
    for opponent in view["opponents"]:
        assert opponent["stones"] == pairs["step 2", opponent["name"]].stones
    overall = standings(tournament)["step 2"]
    assert view["overall"]["win_rate"] == overall.win_rate._asdict()
    with pytest.raises(LookupError):
        evaluation_view(run, "step 7")


def test_a_run_view_shows_how_far_the_run_has_got(runs: Path) -> None:
    view = run_view(load_run(runs / "tuning.jsonl"))
    assert (view["method"], view["status"], view["steps"]) == ("tuning", "finished", 2)
    assert [c["id"] for c in view["checkpoints"]] == ["step 0", "step 1", "step 2"]
    assert [e["checkpoint"] for e in view["evaluations"]] == [
        "step 0",
        "step 1",
        "step 2",
    ]
    assert view["evaluation"]["opponents"] == ["passive", "random"]
    json.dumps(view)


def test_the_app_serves_the_dashboard(runs: Path) -> None:
    app = App(runs)
    status, files = get(app, "/api/files")
    assert status == 200
    assert files["root"] == str(runs)
    status, run = get(app, "/api/run?file=tuning.jsonl")
    assert status == 200 and run["kind"] == "run"
    status, evaluation = get(
        app, "/api/run/evaluation?file=tuning.jsonl&checkpoint=step%201"
    )
    assert status == 200 and evaluation["checkpoint"] == "step 1"
    status, tournament = get(app, "/api/tournament?file=older%2Fbaselines.json")
    assert status == 200 and len(tournament["teams"]) == 3


def test_the_app_refuses_files_it_does_not_list(runs: Path) -> None:
    app = App(runs)
    assert get(app, "/api/tournament?file=..%2F..%2Fetc%2Fpasswd")[0] == 404
    assert get(app, "/api/run?file=older%2Fbaselines.json")[0] == 404
    assert get(app, "/api/run/evaluation?file=tuning.jsonl&checkpoint=x")[0] == 404
    assert get(app, "/api/run")[0] == 400
    assert get(App(), "/api/files")[1] == {"root": None, "files": []}


def test_a_tournament_sent_by_the_page_is_shown() -> None:
    tournament = small_tournament()
    app = App()
    status, _, body = app.handle(
        "POST", "/api/tournament", tournament_to_json(tournament).encode()
    )
    assert status == 200
    assert json.loads(body) == json.loads(json.dumps(tournament_view(tournament)))
    status, _, body = app.handle("POST", "/api/tournament", b'{"seed": 1}')
    assert status == 400


def self_play(path: Path) -> None:
    """A made-up self-play run, as a neural agent's training would log it."""
    with RunLog(
        path,
        method="self-play",
        config=GameConfig(),
        seed=0,
        settings={},
        evaluation=EVALUATION,
    ) as log:
        earlier: list[Checkpoint] = []
        for step in (0, 10, 20):
            log.stats(step, {"loss": 1.0 / (step + 1), "policy entropy": 1.5})
            checkpoint = log.checkpoint(
                step, "hand-strength", {"bet": 0.9 - step / 100}
            )
            if earlier:
                log.league(checkpoint, earlier)
            earlier.append(checkpoint)
            log.pool(step, ["random-low", *(c.id for c in earlier)])
            log.evaluate(checkpoint)


def test_a_run_view_has_a_point_of_the_curves_per_evaluation(runs: Path) -> None:
    run = load_run(runs / "tuning.jsonl")
    view = run_view(run)
    assert [c["step"] for c in view["curves"]] == [0, 1, 2]
    for curve, evaluation in zip(view["curves"], run.evaluations, strict=True):
        tournament = evaluation.tournament
        overall = standings(tournament)[evaluation.checkpoint]
        assert curve["overall"]["stones"] == overall.stones
        assert set(curve["opponents"]) == {"passive", "random"}
        assert overall.behaviour.mus is not None
        assert curve["behaviour"]["cuts"] == pytest.approx(1 - overall.behaviour.mus)
        assert set(curve["behaviour"]["lances"]) <= {lance.value for lance in Lance}
        assert curve["seconds"] == evaluation.seconds


def test_a_run_view_follows_the_best_parameters_of_a_tuning_run(runs: Path) -> None:
    run = load_run(runs / "tuning.jsonl")
    view = run_view(run)
    assert [t["step"] for t in view["trials"]] == [1, 2]
    # From the untuned agent, then after every trial.
    assert [b["step"] for b in view["best"]] == [0, 1, 2]
    assert view["best"][0]["params"] == run.checkpoints[0].params
    assert view["best"][-1]["params"] == run.checkpoints[-1].params
    assert set(view["stats"]) == {"best fitness"}


def test_a_run_view_shows_the_statistics_and_ratings_of_self_play(
    tmp_path: Path,
) -> None:
    self_play(tmp_path / "self-play.jsonl")
    view = run_view(load_run(tmp_path / "self-play.jsonl"))
    assert set(view["stats"]) == {"loss", "policy entropy"}
    assert [p["value"] for p in view["stats"]["loss"]] == [1.0, 1 / 11, 1 / 21]
    assert [r["checkpoint"] for r in view["ratings"]] == [
        "step 0",
        "step 10",
        "step 20",
    ]
    assert sum(r["rating"]["value"] for r in view["ratings"]) / 3 == pytest.approx(1500)
    assert [p["members"] for p in view["pools"]][-1] == [
        "random-low",
        "step 0",
        "step 10",
        "step 20",
    ]
    assert view["trials"] == view["best"] == []
    json.dumps(view)


def test_a_run_view_is_worked_out_again_only_once_the_run_changes(
    runs: Path,
) -> None:
    library = Library(runs)
    view = library.run_view("tuning.jsonl")
    assert library.run_view("tuning.jsonl") is view
    with (runs / "tuning.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"type": "stats", "step": 9, "seconds": 1.0, "values": {}}\n')
    assert library.run_view("tuning.jsonl") is not view


def test_an_evaluation_offers_a_sample_of_its_games(runs: Path) -> None:
    run = load_run(runs / "tuning.jsonl")
    view = evaluation_view(run, "step 2")
    games = view["games"]
    # Every deal of a small evaluation, against both opponents, both ways round.
    assert len(games) == 2 * 2 * 2
    assert {g["opponent"] for g in games} == {"passive", "random"}
    assert {g["swapped"] for g in games} == {False, True}
    for game in games:
        record = evaluation_game(
            run, "step 2", game["opponent"], game["seed"], game["swapped"]
        )
        seats = 1 if game["swapped"] else 0
        assert game["won"] == (record.winner == seats)


def test_the_app_replays_a_game_of_an_evaluation(runs: Path) -> None:
    app = App(runs)
    game = evaluation_view(load_run(runs / "tuning.jsonl"), "step 1")["games"][0]
    query = (
        f"file=tuning.jsonl&checkpoint=step%201&opponent={game['opponent']}"
        f"&seed={game['seed']}&swapped={int(game['swapped'])}"
    )
    status, told = get(app, f"/api/run/game?{query}")
    assert status == 200
    assert told["seed"] == game["seed"]
    assert told["frames"][-1]["phase"] == "showdown"
    assert "step 1" in told["seats"]
    status, _ = get(app, f"/api/run/game?{query.replace('seed=', 'seed=1')}")
    assert status == 404
    assert get(app, f"/api/run/game?{query.replace('seed=', 'seed=x')}")[0] == 400


def test_a_page_following_a_run_is_told_when_nothing_changed(runs: Path) -> None:
    app = App(runs)
    _, view = get(app, "/api/run?file=tuning.jsonl")
    version = view["version"]
    assert get(app, f"/api/run?file=tuning.jsonl&since={version}")[1] == {
        "unchanged": True
    }
    with (runs / "tuning.jsonl").open("a", encoding="utf-8") as file:
        file.write('{"type": "stats", "step": 9, "seconds": 1.0, "values": {}}\n')
    _, fresh = get(app, f"/api/run?file=tuning.jsonl&since={version}")
    assert fresh["version"] != version
    assert fresh["steps"] == 9


CHECKS = Path(__file__).parents[1] / "runs" / "explanations"


def test_the_checks_of_the_explanations_are_listed_and_shown(tmp_path: Path) -> None:
    (tmp_path / "explanations").mkdir()
    for name in ("faithfulness", "robustness", "seeds", "probes"):
        text = (CHECKS / f"{name}.json").read_text(encoding="utf-8")
        (tmp_path / "explanations" / f"{name}.json").write_text(text, encoding="utf-8")
    (tmp_path / "other.json").write_text('{"decisions": 3}', encoding="utf-8")
    files = {f["name"]: f["kind"] for f in Library(tmp_path).files()}
    assert files == {
        f"explanations/{name}.json": "check"
        for name in ("faithfulness", "robustness", "seeds", "probes")
    }
    app = App(tmp_path)
    for name in ("faithfulness", "robustness", "seeds", "probes"):
        status, view = get(app, f"/api/check?file=explanations%2F{name}.json")
        assert status == 200
        assert view["kind"] == "check" and view["check"] == name
    _, seeds = get(app, "/api/check?file=explanations%2Fseeds.json")
    correlation = seeds["results"]["shapley"]["rank correlation"]
    assert set(correlation) == {"value", "low", "high", "count"}
    assert correlation["low"] <= correlation["value"] <= correlation["high"]
    assert get(app, "/api/check?file=other.json")[0] == 404


def test_the_overview_ranks_every_agent_of_every_tournament(runs: Path) -> None:
    overview = App(runs).handle("GET", "/api/overview")
    view = json.loads(overview[2])
    assert overview[0] == 200 and view["tournaments"] == 1
    names = [agent["name"] for agent in view["agents"]]
    assert sorted(names) == ["hand-strength", "passive", "random-low"]
    ratings = [agent["rating"]["value"] for agent in view["agents"]]
    assert ratings == sorted(ratings, reverse=True)
    assert {agent["family"] for agent in view["agents"]} == {"Heuristic", "Baseline"}


def test_the_overview_ranks_by_the_round_robin_when_there_is_one(runs: Path) -> None:
    tournament = small_tournament()
    first = tournament.pairings[0]
    save_tournament(
        replace(tournament, teams=first.teams, pairings=(first,)),
        runs / "everyone.json.gz",
    )
    view = Library(runs).overview()
    assert view["source"] == "everyone.json.gz" and view["tournaments"] == 1
    assert sorted(a["name"] for a in view["agents"]) == sorted(first.teams)
    listed = {f["name"]: f.get("round_robin") for f in Library(runs).files()}
    assert listed["everyone.json.gz"] is True
    assert listed["older/baselines.json"] is False


def test_the_overview_counts_an_agent_saved_under_two_names_once() -> None:
    tournament = small_tournament()
    renamed = overview_view({"a": tournament, "b": _renamed(tournament)})
    assert "cfr-v2" not in {agent["name"] for agent in renamed["agents"]}
    cfr = next(agent for agent in renamed["agents"] if agent["name"] == "cfr")
    assert cfr["tournaments"] == ["b"] and cfr["family"] == "CFR"


def _renamed(tournament: Any) -> Any:
    def name(team: str) -> str:
        return "cfr-v2" if team == "passive" else team

    pairings = tuple(
        replace(p, teams=(name(p.teams[0]), name(p.teams[1])))
        for p in tournament.pairings
    )
    teams = tuple(name(t) for t in tournament.teams)
    return replace(tournament, teams=teams, pairings=pairings)


def test_the_explanations_page_gives_a_verdict_for_each_check() -> None:
    checks = {
        name: json.loads((CHECKS / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("faithfulness", "robustness", "seeds", "probes")
    }
    verdicts = explanations_view(checks)["verdicts"]
    assert [v["status"] for v in verdicts] == ["pass", "pass", "pass", "partly", "info"]
    families = [v["family"] for v in verdicts]
    assert families == ["faithfulness"] + ["robustness"] * 3 + ["probes"]
    noisy = json.loads(json.dumps(checks["faithfulness"]))
    noisy["shapley"]["rank correlation with all randomised"]["mean"] = 0.9
    assert explanations_view({"faithfulness": noisy})["verdicts"][0]["status"] == "fail"


def test_an_agent_has_its_results_against_each_opponent(runs: Path) -> None:
    view = Library(runs).overview()
    agent = next(a for a in view["agents"] if a["name"] == "hand-strength")
    assert {r["name"] for r in agent["against"]} == {"passive", "random-low"}
    assert sum(r["matches"] for r in agent["against"]) == agent["matches"]
    for record in agent["against"]:
        assert 0 <= record["win_rate"] <= 1
