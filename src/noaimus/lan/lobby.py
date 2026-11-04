"""The people on the server, the rooms they make, and the messages they send.

Everything here is synchronous and knows nothing of sockets: `server.py` passes
each message in and sends each person what `updates` says they have not seen.

A person is known by two ids. The token is secret: the browser keeps it and
sends it back to take up its seat again after a dropped connection. The public
id is what everyone else sees, in the seats of a room.

Messages from the page are JSON objects with a "type":

    {"type": "name", "name": <text>}          choose the name shown at tables
    {"type": "create", "kings": "8" | "4", "target": 30 | 40}
                                              make a room, and enter it
    {"type": "enter", "room": <id>}           enter a room to sit at it
    {"type": "leave"}                         go back to the lobby
    {"type": "sit", "seat": <0-3>}            take a seat in the room
    {"type": "stand"}                         give it up
    {"type": "agent", "seat": <0-3>, "agent": <name> | null}
                                              (the host) seat an agent, or remove it
    {"type": "start"}                         (the host) start the game
    {"type": "act", "action": <action>}       take an action in the game

Messages to the page:

    {"type": "welcome", "token", "player", "name"}
    {"type": "lobby", "rooms": [...], "agents": [...]}
    {"type": "room", "room": {...} | null, "host": bool}
    {"type": "frames", "room", "since", "frames", "legal", "record"}
    {"type": "error", "error": <text>}
"""

import json
import secrets
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from noaimus.agents import AGENTS
from noaimus.engine import Action, GameConfig, Kings
from noaimus.lan.room import Room, RoomError, State
from noaimus.runner.log import decode_action, save, to_json

# Rooms kept at once. Past this, finished rooms nobody is in are dropped first.
MAX_ROOMS = 64
MAX_NAME = 24


class LobbyError(RoomError):
    """A message the lobby cannot act on. The message is shown to the person."""


@dataclass(slots=True)
class Player:
    token: str
    id: str
    name: str
    room: str | None = None
    connections: int = 0


@dataclass(slots=True)
class Seen:
    """What one connection has been sent, so it is sent only what changed."""

    # The room and how many of its frames were sent.
    frames: tuple[str, int] | None = None
    # The last lobby, room and legal actions sent, as JSON.
    sent: dict[str, str] = field(default_factory=dict)


class Lobby:
    """Every person and every room on the server.

    `games` is the directory each finished game is saved to, as a game record.
    """

    def __init__(self, games: Path | None = None) -> None:
        self.games = games
        self.players: dict[str, Player] = {}
        self.rooms: OrderedDict[str, Room] = OrderedDict()
        self._saved: set[str] = set()

    # Connections.

    def connect(self, token: str | None = None) -> Player:
        """The person with that token, or a new person if it is not known."""
        player = self.players.get(token or "")
        if player is None:
            player = Player(
                token=secrets.token_urlsafe(16),
                id=secrets.token_hex(4),
                name=f"Player {len(self.players) + 1}",
            )
            self.players[player.token] = player
        player.connections += 1
        return player

    def disconnect(self, player: Player) -> None:
        player.connections -= 1

    # Messages.

    def handle(self, player: Player, message: Any) -> None:
        """Act on a message from a person. Raises `LobbyError` if it cannot."""
        if not isinstance(message, dict):
            raise LobbyError("a message is a JSON object")
        kind = message.get("type")
        if kind == "name":
            self._name(player, message.get("name"))
        elif kind == "create":
            self._create(player, message)
        elif kind == "enter":
            self._enter(player, message.get("room"))
        elif kind == "leave":
            self._leave(player)
        elif kind == "sit":
            room = self._room_of(player)
            room.sit(player.id, player.name, _seat(message))
        elif kind == "stand":
            self._room_of(player).stand(player.id)
        elif kind == "agent":
            agent = message.get("agent")
            if agent is not None and not isinstance(agent, str):
                raise LobbyError("an agent is chosen by name")
            self._room_of(player).set_agent(player.id, _seat(message), agent)
        elif kind == "start":
            self._start(player)
        elif kind == "act":
            room = self._room_of(player)
            room.act(player.id, _action(message))
            self.finished(room)
        else:
            raise LobbyError(f"unknown message type {kind!r}")

    def finished(self, room: Room) -> None:
        """Save the room's game if it has just ended."""
        record = room.record()
        if record is None or room.key in self._saved:
            return
        self._saved.add(room.key)
        if self.games is not None:
            self.games.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
            save(record, self.games / f"{stamp}-{room.key}.json")

    # What each person is to be sent.

    def updates(self, player: Player, seen: Seen) -> list[dict[str, Any]]:
        """The messages the person has not yet been sent, and marks them sent."""
        messages: list[dict[str, Any]] = []
        lobby = self.lobby_view()
        if _changed(seen, "lobby", lobby):
            messages.append(lobby)
        room = self.rooms.get(player.room or "")
        view = {
            "type": "room",
            "room": None if room is None else room.view(),
            "host": room is not None and room.host == player.id,
        }
        if _changed(seen, "room", view):
            messages.append(view)
        seat = None if room is None else room.seat_of(player.id)
        if room is None or seat is None or room.state is State.WAITING:
            seen.frames = None
            return messages
        frames = room.frames(seat)
        since = seen.frames[1] if seen.frames and seen.frames[0] == room.key else 0
        legal = room.legal(seat)
        record = room.record()
        update = {
            "type": "frames",
            "room": room.key,
            "since": since,
            "frames": frames[since:],
            "legal": legal,
            "record": None if record is None else json.loads(to_json(record)),
        }
        # Send it if there are new frames, or if what the person may do changed.
        legal_changed = _changed(seen, "legal", legal)
        if since < len(frames) or legal_changed:
            messages.append(update)
        seen.frames = (room.key, len(frames))
        return messages

    def lobby_view(self) -> dict[str, Any]:
        return {
            "type": "lobby",
            "rooms": [
                {**room.view(), "host": self._name_of(room.host)}
                for room in self.rooms.values()
            ],
            "agents": list(AGENTS),
        }

    def resume(self, player: Player, seen: Seen, since: int) -> None:
        """Start the person's frames at `since`: the page already has the rest."""
        if player.room is not None and since > 0:
            seen.frames = (player.room, since)

    # The messages, one by one.

    def _name(self, player: Player, name: Any) -> None:
        if not isinstance(name, str) or not name.strip():
            raise LobbyError("a name is some text")
        player.name = name.strip()[:MAX_NAME]
        for room in self.rooms.values():
            room.rename(player.id, player.name)

    def _create(self, player: Player, message: dict[str, Any]) -> None:
        self._leave(player)
        if len(self.rooms) >= MAX_ROOMS:
            self._drop_finished()
        if len(self.rooms) >= MAX_ROOMS:
            raise LobbyError("the server has as many tables as it can hold")
        key = secrets.token_hex(3)
        while key in self.rooms:
            key = secrets.token_hex(3)
        self.rooms[key] = Room(key, player.id, _config(message))
        player.room = key

    def _enter(self, player: Player, key: Any) -> None:
        if not isinstance(key, str) or key not in self.rooms:
            raise LobbyError("there is no such table")
        if player.room == key:
            return
        room = self.rooms[key]
        if room.state is not State.WAITING and room.seat_of(player.id) is None:
            raise LobbyError("the game at that table has already started")
        self._leave(player)
        player.room = key

    def _leave(self, player: Player) -> None:
        room = self.rooms.get(player.room or "")
        if room is None:
            player.room = None
            return
        if room.state is State.PLAYING and room.seat_of(player.id) is not None:
            raise LobbyError("your game is still being played")
        if room.state is State.WAITING:
            room.stand(player.id)
        player.room = None
        self._tidy(room)

    def _start(self, player: Player) -> None:
        room = self._room_of(player)
        room.start(player.id)
        # Whoever is in the room without a seat goes back to the lobby.
        for other in self.players.values():
            if other.room == room.key and room.seat_of(other.id) is None:
                other.room = None

    def _room_of(self, player: Player) -> Room:
        room = self.rooms.get(player.room or "")
        if room is None:
            raise LobbyError("you are not at a table")
        return room

    def _tidy(self, room: Room) -> None:
        """Drop a room nobody is in, unless its game is still being played."""
        if room.state is State.PLAYING:
            return
        if any(p.room == room.key for p in self.players.values()):
            if room.state is State.WAITING and room.host not in self._ids_in(room):
                # The host left: the room passes to someone still in it.
                room.host = next(iter(self._ids_in(room)))
            return
        del self.rooms[room.key]

    def _ids_in(self, room: Room) -> list[str]:
        return [p.id for p in self.players.values() if p.room == room.key]

    def _drop_finished(self) -> None:
        for room in list(self.rooms.values()):
            if room.state is State.OVER and not any(
                p.room == room.key and p.connections for p in self.players.values()
            ):
                for player in self.players.values():
                    if player.room == room.key:
                        player.room = None
                del self.rooms[room.key]

    def _name_of(self, id: str) -> str:
        for player in self.players.values():
            if player.id == id:
                return player.name
        return "?"


def _changed(seen: Seen, field: str, value: Any) -> bool:
    text = json.dumps(value, sort_keys=True)
    if seen.sent.get(field) == text:
        return False
    seen.sent[field] = text
    return True


def _seat(message: dict[str, Any]) -> int:
    seat = message.get("seat")
    if not isinstance(seat, int) or isinstance(seat, bool):
        raise LobbyError("a seat is a number from 0 to 3")
    return seat


def _action(message: dict[str, Any]) -> Action:
    try:
        return decode_action(message["action"])
    except (KeyError, TypeError, ValueError) as error:
        raise LobbyError("the action is not understood") from error


def _config(message: dict[str, Any]) -> GameConfig:
    kings = {"8": Kings.EIGHT, "4": Kings.FOUR}.get(str(message.get("kings", "8")))
    target = message.get("target", 40)
    if kings is None or target not in (30, 40):
        raise LobbyError("a game is played with 8 or 4 kings, to 30 or 40")
    return GameConfig(kings=kings, target=target)
