import itertools
import json
import threading
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from noaimus.agents import PassiveAgent, RandomAgent
from noaimus.engine import Envido, GameConfig, NoMus
from noaimus.env import Agent, Environment
from noaimus.runner import play_game, to_json
from noaimus.runner.cli import main
from noaimus.web import App, Table, make_server
from noaimus.web.table import encode_card


def post(app: App, path: str, data: Any) -> tuple[int, dict[str, Any]]:
    status, _, body = app.handle("POST", path, json.dumps(data).encode())
    return status, json.loads(body)


def told(seed: int, viewer: int | None = None) -> Table:
    agents: list[Agent] = [RandomAgent(seed + seat) for seat in range(4)]
    record = play_game(agents, seed=seed)
    table = Table(Environment(record.config, record.seed), viewer)
    for _, action in record.actions:
        table.step(action)
    return table


def test_a_told_game_has_a_frame_per_action_deal_and_showdown() -> None:
    table = told(1)
    game = table.environment.game
    hands = game.hand_number + 1
    frames = table.frames
    # The action that ends a hand leads to its showdown, not to a frame of its own.
    assert len(frames) == len(game.actions) + hands
    assert sum(not f["last"] for f in frames) == hands
    assert sum(f["phase"] == "showdown" for f in frames) == hands
    assert frames[-1]["phase"] == "showdown"
    assert frames[-1]["winner"] == game.winner
    assert frames[-1]["scores"] == game.scores
    # The scores never change but at a showdown.
    for before, after in itertools.pairwise(frames):
        if after["phase"] != "showdown":
            assert after["scores"] == before["scores"]


def test_a_showdown_shows_the_hands_that_were_scored() -> None:
    table = told(2)
    for i, frame in enumerate(table.frames):
        if frame["phase"] == "showdown":
            # The frame before is the last state of the hand, before its last move.
            assert frame["hands"] == table.frames[i - 1]["hands"]
            assert frame["log"][-1]["seat"] == frame["last"]["seat"]
            assert sum(a["stones"] for a in frame["awards"]) > 0


def test_a_raise_is_told_as_one() -> None:
    table = Table(Environment(GameConfig(), 0))
    table.step(NoMus())
    table.step(Envido(2))
    table.step(Envido(3))
    assert [move["text"] for move in table.frames[-1]["log"]] == [
        "no mus",
        "envido 2",
        "3 más (to 5)",
    ]


def test_a_viewer_sees_no_hand_but_their_own_until_the_showdown() -> None:
    face_up = told(3)
    seen = told(3, viewer=1)
    assert len(seen.frames) == len(face_up.frames)
    for mine, everyone in zip(seen.frames, face_up.frames, strict=True):
        assert mine["hands"][1] == everyone["hands"][1]
        if mine["phase"] != "showdown":
            for seat in (0, 2, 3):
                assert mine["hands"][seat] == [None] * len(everyone["hands"][seat])
        for move, true_move in zip(mine["log"], everyone["log"], strict=True):
            if move["kind"] == "discard" and move["seat"] != 1:
                assert move["text"] != true_move["text"]
                assert move["text"].startswith("discards ")
            else:
                assert move == true_move


def test_the_page_and_its_files_are_served() -> None:
    app = App()
    status, kind, body = app.handle("GET", "/")
    assert status == 200 and kind.startswith("text/html")
    for name in ("app.js", "charts.js", "dashboard.js", "style.css"):
        assert f"/static/{name}".encode() in body
        assert app.handle("GET", f"/static/{name}")[0] == 200
    assert app.handle("GET", "/static/../app.py")[0] == 404
    assert app.handle("GET", "/static/index.html")[0] == 404
    status, _, body = app.handle("GET", "/api/options")
    assert "expert" in json.loads(body)["agents"]


def test_a_watched_game_replays_to_the_same_frames() -> None:
    app = App()
    request = {"first": "expert", "second": "random", "seed": 5, "target": 30}
    status, watched = post(app, "/api/watch", request)
    assert status == 200
    assert watched["seats"] == ["expert", "random", "expert", "random"]
    assert watched["config"]["target"] == 30
    assert watched["frames"][-1]["winner"] == watched["record"]["winner"]
    status, replayed = post(app, "/api/replay", watched["record"])
    assert status == 200
    assert replayed["frames"] == watched["frames"]


def test_a_saved_record_can_be_replayed() -> None:
    agents: list[Agent] = [
        PassiveAgent(),
        RandomAgent(1),
        PassiveAgent(),
        RandomAgent(2),
    ]
    record = play_game(agents, GameConfig(target=30), seed=4)
    status, replayed = post(App(), "/api/replay", json.loads(to_json(record)))
    assert status == 200
    assert replayed["seats"] == list(record.agents)
    assert replayed["frames"][-1]["scores"] == list(record.scores)


@pytest.mark.parametrize(
    "record",
    [{}, {"version": 1}, {"tampered": True}, "not a record"],
)
def test_what_is_not_a_record_is_refused(record: Any) -> None:
    status, answer = post(App(), "/api/replay", record)
    assert status == 400
    assert answer["error"]


def test_a_record_that_does_not_add_up_is_refused() -> None:
    app = App()
    _, watched = post(app, "/api/watch", {"seed": 6})
    record = watched["record"]
    record["winner"] = 1 - record["winner"]
    assert post(app, "/api/replay", record)[0] == 400


@pytest.mark.parametrize(
    "request_",
    [
        {"first": "nobody"},
        {"kings": "6"},
        {"target": 50},
        {"seed": "twelve"},
    ],
)
def test_a_bad_setup_is_refused(request_: dict[str, Any]) -> None:
    status, answer = post(App(), "/api/watch", request_)
    assert status == 400
    assert answer["error"]


def test_bad_requests_are_answered_with_an_error() -> None:
    app = App()
    assert app.handle("POST", "/api/watch", b"{nope")[0] == 400
    assert app.handle("GET", "/api/nothing")[0] == 404
    assert app.handle("DELETE", "/")[0] == 405
    assert post(app, "/api/play/unknown", {"action": {"action": "mus"}})[0] == 404


def test_a_person_plays_a_game_to_the_end() -> None:
    app = App()
    status, game = post(app, "/api/play", {"partner": "expert", "seed": 7})
    assert status == 200
    assert game["seats"] == ["you", "expert", "expert", "expert"]
    key, frames = game["id"], game["frames"]
    while game["record"] is None:
        # The person is always the next to act until the game is over.
        assert frames[-1]["turn"] == 0
        assert game["legal"]
        # The first legal action: mus, a single-card discard, paso or quiero.
        request = {"action": game["legal"][0], "since": len(frames)}
        status, game = post(app, f"/api/play/{key}", request)
        assert status == 200
        frames += game["frames"]
    assert not game["legal"]
    assert frames[-1]["winner"] == game["record"]["winner"]
    for frame in frames:
        if frame["phase"] != "showdown":
            hidden = [[None] * len(hand) for hand in frame["hands"][1:]]
            assert frame["hands"][1:] == hidden
    status, replayed = post(app, "/api/replay", game["record"])
    assert status == 200
    assert replayed["frames"][-1]["scores"] == frames[-1]["scores"]


def test_a_person_cannot_act_out_of_turn_or_illegally() -> None:
    app = App()
    _, game = post(app, "/api/play", {"seed": 2})
    path = f"/api/play/{game['id']}"
    assert game["legal"] == [{"action": "mus"}, {"action": "no mus"}]
    for action in ({"action": "paso"}, {"action": "envido", "stones": 2}):
        status, answer = post(app, path, {"action": action})
        assert status == 400
        assert answer["error"] == "that action is not allowed now"
    assert post(app, path, {"action": {"action": "shuffle"}})[0] == 400
    assert post(app, path, {})[0] == 400
    # Nothing was taken, so the person is still to choose.
    status, game = post(app, path, {"action": {"action": "no mus"}})
    assert status == 200


def test_the_server_answers_over_http() -> None:
    server = make_server(port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{url}/api/options") as response:
            assert "expert" in json.load(response)["agents"]
        request = urllib.request.Request(
            f"{url}/api/watch", json.dumps({"seed": 9}).encode(), method="POST"
        )
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["seed"] == 9
    finally:
        server.shutdown()
        server.server_close()


def test_serve_starts_the_web_app(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, bool, Path]] = []
    monkeypatch.setattr(
        "noaimus.runner.cli.serve",
        lambda port, browser, runs: calls.append((port, browser, runs)),
    )
    main(["serve", "--port", "9000", "--no-browser"])
    main(["serve", "--runs", "elsewhere"])
    assert calls == [(9000, False, Path("runs")), (8000, True, Path("elsewhere"))]


def test_cards_are_sent_by_number_and_suit() -> None:
    card = Environment(seed=1).game.hands[0][0]
    assert encode_card(card) == {"number": card.number, "suit": card.suit.value}


def test_every_frame_says_how_many_moves_led_to_it() -> None:
    table = told(3)
    frames = table.frames
    assert frames[0]["moves"] == 0
    assert frames[-1]["moves"] == len(table.environment.game.actions)
    for frame in frames:
        if frame["last"] is not None and frame["phase"] != "showdown":
            assert frame["moves"] >= 1


def test_any_decision_of_a_told_game_is_explained() -> None:
    app = App()
    _, game = post(
        app, "/api/watch", {"first": "expert", "second": "ppo-v2", "seed": 4}
    )
    record = game["record"]
    for frame in game["frames"][:12]:
        if frame["turn"] is None or frame["phase"] == "showdown":
            continue
        request = {"agent": "expert", "record": record, "moves": frame["moves"]}
        status, explained = post(app, "/api/explain", request)
        assert status == 200
        assert explained["seat"] == frame["turn"]
        assert explained["summary"]
    status, explained = post(
        app, "/api/explain", {"agent": "ppo-v2", "record": record, "moves": 0}
    )
    assert status == 200
    assert explained["options"] and explained["factors"]
    assert explained["counterfactuals"]


def test_a_game_being_played_is_explained_only_at_the_persons_turn() -> None:
    app = App()
    _, game = post(app, "/api/play", {"seed": 7})
    key = game["id"]
    status, explained = post(app, "/api/explain", {"agent": "expert", "game": key})
    assert status == 200
    assert explained["seat"] == 0
    # Only the person's turns are ever explained: the others' cards stay hidden.
    for _ in range(5):
        if game["record"] is not None:
            break
        status, explained = post(app, "/api/explain", {"agent": "ppo-v2", "game": key})
        assert status == 200
        assert explained["seat"] == 0
        _, game = post(app, f"/api/play/{key}", {"action": game["legal"][0]})
    assert post(app, "/api/explain", {"agent": "expert", "game": "nope"})[0] == 404


def test_a_position_that_is_not_in_the_record_is_refused() -> None:
    app = App()
    _, game = post(app, "/api/watch", {"seed": 4})
    record = game["record"]
    for moves in (-1, len(record["actions"]) + 1, len(record["actions"])):
        request = {"agent": "expert", "record": record, "moves": moves}
        assert post(app, "/api/explain", request)[0] == 400


def test_a_network_is_explained_by_the_attribution_asked_for() -> None:
    app = App()
    _, game = post(
        app, "/api/watch", {"first": "ppo-v2", "second": "expert", "seed": 4}
    )
    request = {"agent": "ppo-v2", "record": game["record"], "moves": 0}
    weights = {}
    for method in ("integrated gradients", "shapley"):
        status, explained = post(
            app, "/api/explain", {**request, "attribution": method}
        )
        assert status == 200
        assert explained["attribution"] == method
        weights[method] = [f["weight"] for f in explained["factors"]]
    assert weights["integrated gradients"] != weights["shapley"]
    status, _ = post(app, "/api/explain", {**request, "attribution": "lime"})
    assert status == 400
    _, explained = post(app, "/api/explain", {**request, "agent": "expert"})
    assert explained["attribution"] is None
