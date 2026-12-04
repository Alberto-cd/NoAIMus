"""The web app: games for the browser to play, watch and replay.

Everything is JSON over a handful of routes, all answered by `App.handle`:

    GET  /                the page
    GET  /static/<file>   its scripts and styles
    GET  /api/options     the agents that can be chosen
    GET  /api/files       the run logs and saved tournaments the dashboard can open
    GET  /api/run?file=<name>
                          a run log: its settings, progress and checkpoints
    GET  /api/run?file=<name>&since=<version>
                          the same, or {"unchanged": true} if the log is still
                          at that version
    GET  /api/run/evaluation?file=<name>&checkpoint=<id>
                          the evaluation of one of its checkpoints
    GET  /api/run/game?file=<name>&checkpoint=<id>&opponent=<name>&seed=<n>
                 &swapped=<0|1>
                          a game of that evaluation, played again to be replayed
    GET  /api/tournament?file=<name>
                          a saved tournament
    GET  /api/check?file=<name>
                          the results of a check of the explanations
    GET  /api/overview    every agent of the saved tournaments, ranked together
    GET  /api/explanations
                          every check of the explanations, with its verdict
    POST /api/tournament  the same, for a tournament sent by the page
    POST /api/watch       play a game between agents and return all of it
    POST /api/replay      tell a saved game record
    POST /api/play        start a game against agents
    POST /api/play/<id>   take the person's action, and let the agents answer
    POST /api/explain     what an agent would do in a position, and why: of a
                          game record after some of its moves, or of a game
                          being played when it is the person's turn

Run logs, tournaments and the checks of the explanations are found in the
directory the app is given, and in the directories below it; see `dashboard.py`.

A watched or replayed game is sent whole, as frames (see `table.py`), so the page
can step through it in either direction. A game being played is sent as it goes:
the person sends an action with the number of frames the page already has, and
gets back the frames that followed.
"""

import contextlib
import json
import random
import threading
import uuid
from collections import OrderedDict
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

from noaimus.agents import AGENTS
from noaimus.engine import Action, GameConfig, Kings
from noaimus.env import Agent, Environment
from noaimus.runner.game import GameRecord, agent_seeds, play_game, replay
from noaimus.runner.log import (
    decode_action,
    encode_action,
    encode_config,
    from_json,
    to_json,
)
from noaimus.runner.results import decode_tournament
from noaimus.runner.runs import evaluation_game
from noaimus.web.dashboard import (
    FileError,
    Library,
    evaluation_view,
    tournament_view,
)
from noaimus.web.explain import ATTRIBUTIONS, explain_position, position_in
from noaimus.web.table import Table

# Games being played, oldest first. The oldest are dropped past this many.
_MAX_GAMES = 32

_STATIC = {
    "app.js": "text/javascript",
    "charts.js": "text/javascript",
    "dashboard.js": "text/javascript",
    "style.css": "text/css",
}

# The dashboard's routes that read the files in the runs directory.
_DASHBOARD = {
    "/api/files",
    "/api/run",
    "/api/run/evaluation",
    "/api/run/game",
    "/api/tournament",
    "/api/check",
    "/api/overview",
    "/api/explanations",
}

type Response = tuple[int, str, bytes]


class RequestError(ValueError):
    """A request the app cannot act on. The message is shown to the person."""


class NotFoundError(LookupError):
    """A request for something the app does not have."""


class PlayedGame:
    """A game between the person, at seat 0, and three agents."""

    def __init__(
        self, partner: str, opponents: str, config: GameConfig, seed: int
    ) -> None:
        _, right, opposite, left = agent_seeds(seed)
        self.seed = seed
        self.names = ["you", opponents, partner, opponents]
        self.agents: list[Agent | None] = [
            None,
            AGENTS[opponents](right),
            AGENTS[partner](opposite),
            AGENTS[opponents](left),
        ]
        self.table = Table(Environment(config, seed), viewer=0)
        self._play_agents()

    def act(self, action: Action) -> None:
        """Take the person's action, then the agents' until the person is next."""
        environment = self.table.environment
        if environment.current_player != 0:
            raise RequestError("it is not your turn")
        if action not in environment.game.legal_actions():
            raise RequestError("that action is not allowed now")
        self._take(action)
        self._play_agents()

    def legal_actions(self) -> list[dict[str, Any]]:
        environment = self.table.environment
        if environment.current_player != 0:
            return []
        return [encode_action(a) for a in environment.game.legal_actions()]

    def record(self) -> GameRecord | None:
        """The record of the game once it is over."""
        game = self.table.environment.game
        if game.winner is None:
            return None
        return GameRecord(
            config=game.config,
            seed=self.seed,
            agents=("human", *self.names[1:]),
            actions=tuple(game.actions),
            scores=(game.scores[0], game.scores[1]),
            winner=game.winner,
        )

    def _play_agents(self) -> None:
        environment = self.table.environment
        while (seat := environment.current_player) not in (0, None):
            agent = self.agents[seat]
            assert agent is not None
            self._take(agent.act(environment.observation()))

    def _take(self, action: Action) -> None:
        environment = self.table.environment
        hands_over = len(environment.summaries)
        self.table.step(action)
        for summary in environment.summaries[hands_over:]:
            for agent in self.agents:
                if agent is not None:
                    agent.hand_ended(summary)


class App:
    """Answers the page's requests. Safe to call from several threads.

    `runs` is the directory of run logs and tournaments for the dashboard.
    """

    def __init__(self, runs: Path | None = None) -> None:
        self._games: OrderedDict[str, PlayedGame] = OrderedDict()
        self._lock = threading.Lock()
        self._library = Library(runs)
        self._library_lock = threading.Lock()

    def warm(self) -> None:
        """Work out the dashboard's overview now, which takes a while the first
        time, so that the page does not wait for it."""
        with self._library_lock, contextlib.suppress(FileError):
            self._library.overview()

    def handle(self, method: str, path: str, body: bytes = b"") -> Response:
        """The status, content type and body that answer a request."""
        path, _, query = path.partition("?")
        try:
            if method == "GET":
                return self._get(path, parse_qs(query))
            if method == "POST":
                try:
                    data = json.loads(body or b"{}")
                except json.JSONDecodeError as error:
                    raise RequestError("the request is not valid JSON") from error
                if not isinstance(data, dict):
                    raise RequestError("the request is not a JSON object")
                return _json(self._post(path, data))
        except RequestError as error:
            return _json({"error": str(error)}, 400)
        except FileError as error:
            return _json({"error": str(error)}, 404)
        except NotFoundError:
            return _json({"error": "not found"}, 404)
        return _json({"error": "method not allowed"}, 405)

    def _get(self, path: str, query: dict[str, list[str]]) -> Response:
        if path == "/":
            return 200, "text/html; charset=utf-8", _static("index.html")
        if path.startswith("/static/"):
            name = path.removeprefix("/static/")
            if name not in _STATIC:
                raise NotFoundError(name)
            return 200, f"{_STATIC[name]}; charset=utf-8", _static(name)
        if path == "/api/options":
            return _json({"agents": list(AGENTS)})
        if path in _DASHBOARD:
            with self._library_lock:
                return _json(self._dashboard(path, query))
        raise NotFoundError(path)

    def _dashboard(self, path: str, query: dict[str, list[str]]) -> dict[str, Any]:
        library = self._library
        if path == "/api/files":
            root = None if library.root is None else str(library.root)
            return {"root": root, "files": library.files()}
        if path == "/api/overview":
            return library.overview()
        if path == "/api/explanations":
            return library.explanations()
        name = _query(query, "file")
        if path == "/api/run":
            since = query.get("since", [None])[0]
            if since is not None and since == library.version(name):
                return {"unchanged": True}
            return library.run_view(name)
        if path == "/api/run/game":
            try:
                seed = int(_query(query, "seed"))
                swapped = _query(query, "swapped") in ("1", "true")
            except ValueError as error:
                raise RequestError("the seed is a whole number") from error
            try:
                record = evaluation_game(
                    library.run(name),
                    _query(query, "checkpoint"),
                    _query(query, "opponent"),
                    seed,
                    swapped,
                )
            except LookupError as error:
                raise FileError(str(error)) from error
            return _told(record, list(record.agents))
        if path == "/api/run/evaluation":
            return evaluation_view(library.run(name), _query(query, "checkpoint"))
        if path == "/api/tournament":
            return tournament_view(library.tournament(name))
        if path == "/api/check":
            return library.check(name)
        raise NotFoundError(path)

    def _post(self, path: str, data: dict[str, Any]) -> dict[str, Any]:
        if path == "/api/watch":
            return self._watch(data)
        if path == "/api/replay":
            return self._replay(data)
        if path == "/api/play":
            return self._start(data)
        if path == "/api/tournament":
            try:
                tournament = decode_tournament(data)
            except (KeyError, TypeError, ValueError) as error:
                raise RequestError("that file is not a saved tournament") from error
            return tournament_view(tournament)
        if path.startswith("/api/play/"):
            return self._act(path.removeprefix("/api/play/"), data)
        if path == "/api/explain":
            return self._explain(data)
        raise NotFoundError(path)

    def _explain(self, data: dict[str, Any]) -> dict[str, Any]:
        name = _agent(data, "agent")
        attribution = str(data.get("attribution", "integrated gradients"))
        if attribution not in ATTRIBUTIONS:
            raise RequestError("attribution is 'integrated gradients' or 'shapley'")
        if "game" in data:
            # A game being played is explained only from the person's seat, at
            # the person's turn: the others' cards stay hidden.
            with self._lock:
                game = self._games.get(str(data["game"]))
                if game is None:
                    raise NotFoundError(str(data["game"]))
                environment = game.table.environment
                if environment.current_player != 0:
                    raise RequestError("only your own turn is explained")
                return explain_position(name, environment, game.seed, attribution)
        try:
            record = from_json(json.dumps(data["record"]))
            environment = position_in(record, int(data["moves"]))
        except (KeyError, TypeError, ValueError) as error:
            raise RequestError("that is not a position of a game record") from error
        if environment.current_player is None:
            raise RequestError("the game is over, so there is no decision to explain")
        return explain_position(name, environment, record.seed, attribution)

    def _watch(self, data: dict[str, Any]) -> dict[str, Any]:
        first, second = _agent(data, "first"), _agent(data, "second")
        config, seed = _config(data), _seed(data)
        seeds = agent_seeds(seed)
        names = [(first, second)[seat % 2] for seat in range(4)]
        agents = [AGENTS[name](seeds[seat]) for seat, name in enumerate(names)]
        record = play_game(agents, config, seed=seed)
        return _told(record, names)

    def _replay(self, data: dict[str, Any]) -> dict[str, Any]:
        try:
            record = from_json(json.dumps(data))
            replay(record)
        except (KeyError, TypeError, ValueError) as error:
            raise RequestError("that file is not a game record") from error
        return _told(record, list(record.agents))

    def _start(self, data: dict[str, Any]) -> dict[str, Any]:
        game = PlayedGame(
            _agent(data, "partner"),
            _agent(data, "opponents"),
            _config(data),
            _seed(data),
        )
        key = uuid.uuid4().hex
        with self._lock:
            self._games[key] = game
            while len(self._games) > _MAX_GAMES:
                self._games.popitem(last=False)
        return {
            "id": key,
            "seed": game.seed,
            "config": encode_config(game.table.environment.game.config),
            "seats": game.names,
            **_progress(game, 0),
        }

    def _act(self, key: str, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            game = self._games.get(key)
        if game is None:
            raise NotFoundError(key)
        try:
            action = decode_action(data["action"])
            since = int(data.get("since", 0))
        except (KeyError, TypeError, ValueError) as error:
            raise RequestError("the action is not understood") from error
        with self._lock:
            game.act(action)
            return _progress(game, since)


def _progress(game: PlayedGame, since: int) -> dict[str, Any]:
    record = game.record()
    return {
        "since": since,
        "frames": game.table.frames[since:],
        "legal": game.legal_actions(),
        "record": None if record is None else json.loads(to_json(record)),
    }


def _told(record: GameRecord, names: list[str]) -> dict[str, Any]:
    """A finished game, every frame of it, with every hand face up."""
    table = Table(Environment(record.config, record.seed))
    for _, action in record.actions:
        table.step(action)
    return {
        "seed": record.seed,
        "config": encode_config(record.config),
        "seats": names,
        "frames": table.frames,
        "record": json.loads(to_json(record)),
    }


def _query(query: dict[str, list[str]], field: str) -> str:
    values = query.get(field)
    if not values:
        raise RequestError(f"the request does not say which {field}")
    return values[0]


def _agent(data: dict[str, Any], field: str) -> str:
    name = data.get(field, "expert")
    if name not in AGENTS:
        raise RequestError(f"there is no agent called {name!r}")
    return str(name)


def _config(data: dict[str, Any]) -> GameConfig:
    kings = {"8": Kings.EIGHT, "4": Kings.FOUR}.get(str(data.get("kings", "8")))
    target = data.get("target", 40)
    if kings is None or target not in (30, 40):
        raise RequestError("a game is played with 8 or 4 kings, to 30 or 40")
    return GameConfig(kings=kings, target=target)


def _seed(data: dict[str, Any]) -> int:
    seed = data.get("seed")
    if seed is None or seed == "":
        return random.randrange(2**32)
    try:
        return int(seed)
    except (TypeError, ValueError) as error:
        raise RequestError("the seed is a whole number") from error


def _static(name: str) -> bytes:
    return (resources.files("noaimus.web") / "static" / name).read_bytes()


def _json(payload: dict[str, Any], status: int = 200) -> Response:
    body = json.dumps(payload, ensure_ascii=False).encode()
    return status, "application/json; charset=utf-8", body
