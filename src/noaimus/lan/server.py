"""Serving tables to the local network over WebSockets.

The page is served over plain HTTP, and talks to the server over one WebSocket
at /ws. The first message on it is a hello, with the token the page was given
before if it has one, how many frames of its game it already holds, and the
join code if the server was started with one:

    {"type": "hello", "token": <text> | null, "since": <n>, "code": <text>}

The server answers with a welcome, then sends the lobby, the room and the frames
as they change. Every other message is described in `lobby.py`. A connection
that does not start with a hello is closed with code 1008, and one with the
wrong join code with code 4003, so the page knows to ask for it.

The lobby is only ever touched from the event loop. Agents think on a worker
thread, so a slow search agent at one table does not hold up the others, and
their moves are taken back on the loop.
"""

import asyncio
import contextlib
import email.utils
import http
import json
import logging
import secrets
import socket
from importlib import resources
from pathlib import Path
from typing import Any

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response

from noaimus.lan.lobby import Lobby, Player, Seen
from noaimus.lan.room import Room, RoomError

_log = logging.getLogger(__name__)

# How long a new connection has to say hello, in seconds.
_HELLO_TIMEOUT = 10

# The close code for a wrong join code, and how long to wait before sending it,
# in seconds, so that codes cannot be guessed quickly.
WRONG_CODE = 4003
_WRONG_CODE_DELAY = 1.0

# The files of the page, by path: the package they are in, the file and its type.
_FILES = {
    "/": ("noaimus.lan", "index.html", "text/html"),
    "/static/style.css": ("noaimus.web", "style.css", "text/css"),
}


class _Session:
    """One open connection, and the messages waiting to be sent on it."""

    def __init__(self, connection: ServerConnection, player: Player) -> None:
        self.connection = connection
        self.player = player
        self.seen = Seen()
        self.outbox: asyncio.Queue[dict[str, Any]] = asyncio.Queue()


class LanServer:
    """The lobby, the connections to it and the agents playing at its tables.

    `code`, if given, is the join code every page must send to connect.
    """

    def __init__(self, games: Path | None = None, code: str | None = None) -> None:
        self.lobby = Lobby(games)
        self.code = code
        self._sessions: set[_Session] = set()
        self._driving: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()

    async def start(self, host: str, port: int) -> Server:
        """Start listening. Port 0 picks a free port."""
        return await serve(
            self._session, host, port, process_request=self._http, max_size=2**16
        )

    def _http(self, connection: ServerConnection, request: Request) -> Response | None:
        path = request.path.partition("?")[0]
        if path == "/ws":
            return None
        if path not in _FILES:
            return connection.respond(http.HTTPStatus.NOT_FOUND, "not found\n")
        package, name, kind = _FILES[path]
        body = (resources.files(package) / "static" / name).read_bytes()
        headers = Headers(
            [
                ("Date", email.utils.formatdate(usegmt=True)),
                ("Content-Type", f"{kind}; charset=utf-8"),
                ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store"),
            ]
        )
        return Response(200, "OK", headers, body)

    async def _session(self, connection: ServerConnection) -> None:
        try:
            raw = await asyncio.wait_for(connection.recv(), _HELLO_TIMEOUT)
            hello = json.loads(raw)
            if not isinstance(hello, dict) or hello.get("type") != "hello":
                raise ValueError("the first message is a hello")
            token = hello.get("token")
            since = hello.get("since", 0)
            if not isinstance(since, int):
                raise ValueError("since is a number")
        except (TimeoutError, ValueError, ConnectionClosed):
            await connection.close(1008, "say hello first")
            return
        if not self._admits(hello.get("code")):
            await asyncio.sleep(_WRONG_CODE_DELAY)
            await connection.close(WRONG_CODE, "wrong join code")
            return

        player = self.lobby.connect(token if isinstance(token, str) else None)
        session = _Session(connection, player)
        self.lobby.resume(player, session.seen, since)
        self._sessions.add(session)
        writer = asyncio.create_task(self._write(session))
        session.outbox.put_nowait(
            {
                "type": "welcome",
                "token": player.token,
                "player": player.id,
                "name": player.name,
            }
        )
        self._sync()
        try:
            async for raw in connection:
                try:
                    self.lobby.handle(player, json.loads(raw))
                except (RoomError, ValueError) as error:
                    message = str(error) if isinstance(error, RoomError) else None
                    session.outbox.put_nowait(
                        {"type": "error", "error": message or "not understood"}
                    )
                self._drive()
                self._sync()
        except ConnectionClosed:
            pass
        finally:
            self._sessions.discard(session)
            writer.cancel()
            self.lobby.disconnect(player)
            self._sync()

    def _admits(self, code: object) -> bool:
        if self.code is None:
            return True
        if not isinstance(code, str):
            return False
        return secrets.compare_digest(code.encode(), self.code.encode())

    async def _write(self, session: _Session) -> None:
        with contextlib.suppress(ConnectionClosed):
            while True:
                message = await session.outbox.get()
                await session.connection.send(json.dumps(message, ensure_ascii=False))

    def _sync(self) -> None:
        """Queue for every connection what has changed since it was last sent."""
        for session in self._sessions:
            for message in self.lobby.updates(session.player, session.seen):
                session.outbox.put_nowait(message)

    def _drive(self) -> None:
        """Let the agents play at every table where it is an agent's turn."""
        for room in self.lobby.rooms.values():
            if room.key not in self._driving and room.agent_turn() is not None:
                self._driving.add(room.key)
                task = asyncio.create_task(self._play_agents(room))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    async def _play_agents(self, room: Room) -> None:
        try:
            while (turn := room.agent_turn()) is not None:
                seat, agent, observation = turn
                action = await asyncio.to_thread(agent.act, observation)
                room.take(seat, action)
                self.lobby.finished(room)
                self._sync()
        except Exception:
            _log.exception("an agent failed at table %s", room.key)
        finally:
            self._driving.discard(room.key)


def lan_addresses() -> list[str]:
    """The addresses this computer is likely reached at on the local network."""
    addresses: set[str] = set()
    # No packet is sent: connecting a UDP socket only picks the interface.
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    with contextlib.suppress(OSError), probe:
        probe.connect(("192.0.2.1", 9))
        addresses.add(probe.getsockname()[0])
    with contextlib.suppress(OSError):
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            addresses.add(str(info[4][0]))
    return sorted(a for a in addresses if not a.startswith("127."))


def serve_lan(
    host: str = "0.0.0.0",
    port: int = 8001,
    *,
    games: Path | None = None,
    code: str | None = None,
) -> None:
    """Serve tables to the network until interrupted.

    With a `code`, only those who know it can join.
    """

    async def run() -> None:
        server = await LanServer(games, code).start(host, port)
        bound = server.sockets[0].getsockname()[1]
        hosts = lan_addresses() if host in ("0.0.0.0", "") else [host]
        print("NoAIMus tables are open. Players on this network can join at:")
        for address in hosts or ["127.0.0.1"]:
            print(f"  http://{address}:{bound}/")
        if code is None:
            print("Anyone on the network can join: --code asks for a join code.")
        else:
            print("Players need the join code to come in.")
        if games is not None:
            print(f"Finished games are saved in {games}/.")
        print("Press Ctrl+C to stop.")
        await server.serve_forever()

    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(run())
    print("\nStopped.")
