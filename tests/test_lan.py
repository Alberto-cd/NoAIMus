import asyncio
import json
import random
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from websockets.asyncio.client import ClientConnection, connect

from noaimus.engine import GameConfig
from noaimus.lan import (
    WRONG_CODE,
    LanServer,
    Lobby,
    LobbyError,
    Player,
    Room,
    RoomError,
    Seen,
)
from noaimus.runner import load, replay
from noaimus.runner.cli import main
from noaimus.runner.log import decode_action


def drive(lobby: Lobby, room: Room) -> None:
    """Let the agents play, as the server does, but on this thread."""
    while (turn := room.agent_turn()) is not None:
        seat, agent, observation = turn
        room.take(seat, agent.act(observation))
        lobby.finished(room)


def table(
    lobby: Lobby, people: int, agent: str = "passive"
) -> tuple[Room, list[Player]]:
    """A started room with `people` people in the first seats and agents after."""
    players = [lobby.connect() for _ in range(people)]
    for i, player in enumerate(players):
        lobby.handle(player, {"type": "name", "name": f"P{i}"})
    host = players[0]
    lobby.handle(host, {"type": "create"})
    room = next(iter(lobby.rooms.values()))
    for seat, player in enumerate(players):
        lobby.handle(player, {"type": "enter", "room": room.key})
        lobby.handle(player, {"type": "sit", "seat": seat})
    for seat in range(people, 4):
        lobby.handle(host, {"type": "agent", "seat": seat, "agent": agent})
    lobby.handle(host, {"type": "start"})
    drive(lobby, room)
    return room, players


def small(action: dict[str, Any]) -> bool:
    return bool(action["action"] != "ordago" and action.get("stones", 2) <= 2)


def play_out(lobby: Lobby, room: Room, players: list[Player]) -> list[list[Any]]:
    """Play the game to the end, every person taking a random legal action.

    Returns every message each person was sent.
    """
    rng = random.Random(0)
    seen = [Seen() for _ in players]
    sent: list[list[Any]] = [[] for _ in players]
    while True:
        moved = False
        for i, player in enumerate(players):
            for message in lobby.updates(player, seen[i]):
                sent[i].append(message)
                if message["type"] == "frames" and message["legal"]:
                    # Small bets only, so the game lasts several hands.
                    legal = [a for a in message["legal"] if small(a)]
                    action = rng.choice(legal)
                    lobby.handle(player, {"type": "act", "action": action})
                    drive(lobby, room)
                    moved = True
        if not moved:
            return sent


def test_a_room_fills_its_seats_with_people_and_agents() -> None:
    room = Room("r", "host", GameConfig())
    room.sit("host", "Ana", 0)
    room.sit("host", "Ana", 2)
    assert room.seats[0] is None and room.seat_of("host") == 2
    with pytest.raises(RoomError, match="taken"):
        room.sit("other", "Bea", 2)
    room.set_agent("host", 1, "expert")
    with pytest.raises(RoomError, match="person is sitting"):
        room.set_agent("host", 2, "expert")
    with pytest.raises(RoomError, match="only the person who made"):
        room.set_agent("other", 3, "expert")
    with pytest.raises(RoomError, match="no agent called"):
        room.set_agent("host", 3, "nobody")
    with pytest.raises(RoomError, match="every seat"):
        room.start("host")
    room.set_agent("host", 0, "expert")
    room.set_agent("host", 3, "expert")
    room.start("host")
    with pytest.raises(RoomError, match="already started"):
        room.stand("host")


def test_a_game_needs_a_person_at_the_table() -> None:
    room = Room("r", "host", GameConfig())
    for seat in range(4):
        room.set_agent("host", seat, "passive")
    with pytest.raises(RoomError, match="at least one person"):
        room.start("host")


def test_four_people_play_and_each_sees_only_their_own_hand(tmp_path: Path) -> None:
    lobby = Lobby(tmp_path)
    room, players = table(lobby, 4)
    sent = play_out(lobby, room, players)
    record = room.record()
    assert record is not None
    assert record.agents == ("P0", "P1", "P2", "P3")
    for seat, messages in enumerate(sent):
        frames = [f for m in messages if m["type"] == "frames" for f in m["frames"]]
        assert frames[-1]["winner"] == record.winner
        for frame in frames:
            if frame["phase"] == "showdown":
                continue
            for other, hand in enumerate(frame["hands"]):
                assert (other == seat) == (None not in hand)
    # The game is saved, and replays to the same end.
    (path,) = tmp_path.glob("*.json")
    saved = load(path)
    assert saved == record
    assert replay(saved).game.scores == list(record.scores)


def test_no_one_is_sent_the_seed_or_anothers_token_while_it_matters() -> None:
    lobby = Lobby()
    room, players = table(lobby, 2)
    sent = play_out(lobby, room, players)
    for i, messages in enumerate(sent):
        other = players[1 - i].token
        over = False
        for message in messages:
            text = json.dumps(message)
            assert other not in text
            over = over or '"state": "over"' in text or message.get("record")
            if not over:
                assert f'"seed": {room.seed}' not in text
    final = [m for m in sent[0] if m["type"] == "room"][-1]
    assert final["room"]["state"] == "over"
    assert final["room"]["seed"] == room.seed


def test_a_person_cannot_act_for_another_or_out_of_turn() -> None:
    lobby = Lobby()
    room, players = table(lobby, 2)
    turn = room.turn
    assert turn in (0, 1)
    waiting = players[1 - turn]
    with pytest.raises(RoomError, match="not your turn"):
        lobby.handle(waiting, {"type": "act", "action": {"action": "mus"}})
    with pytest.raises(LobbyError, match="not understood"):
        lobby.handle(players[turn], {"type": "act", "action": {"action": "shuffle"}})
    with pytest.raises(LobbyError, match="still being played"):
        lobby.handle(players[turn], {"type": "leave"})
    stranger = lobby.connect()
    with pytest.raises(LobbyError, match="already started"):
        lobby.handle(stranger, {"type": "enter", "room": room.key})


def test_a_person_who_reconnects_takes_up_their_seat_again() -> None:
    lobby = Lobby()
    room, players = table(lobby, 1)
    first = players[0]
    seen = Seen()
    (frames,) = [m for m in lobby.updates(first, seen) if m["type"] == "frames"]
    lobby.disconnect(first)
    lobby.handle(first, {"type": "act", "action": frames["legal"][0]})
    drive(lobby, room)

    again = lobby.connect(first.token)
    assert again is first
    resumed = Seen()
    held = len(frames["frames"])
    lobby.resume(again, resumed, held)
    (update,) = [m for m in lobby.updates(again, resumed) if m["type"] == "frames"]
    assert update["since"] == held
    assert update["frames"] == room.frames(0)[held:]
    assert lobby.connect("forged").id != first.id


def test_the_lobby_lists_rooms_and_hands_them_on() -> None:
    lobby = Lobby()
    host, guest = lobby.connect(), lobby.connect()
    lobby.handle(host, {"type": "create", "kings": "4", "target": 30})
    (key,) = lobby.rooms
    lobby.handle(guest, {"type": "enter", "room": key})
    (listed,) = lobby.lobby_view()["rooms"]
    assert listed["config"]["kings"] == "4 reyes" and listed["config"]["target"] == 30
    lobby.handle(host, {"type": "leave"})
    assert lobby.rooms[key].host == guest.id
    lobby.handle(guest, {"type": "leave"})
    assert not lobby.rooms
    bad_messages: list[Any] = [
        {"type": "create", "target": 25},
        {"type": "sit"},
        {"type": "x"},
        [],
    ]
    for bad in bad_messages:
        with pytest.raises(LobbyError):
            lobby.handle(host, bad)


async def send(connection: ClientConnection, message: dict[str, Any]) -> None:
    await connection.send(json.dumps(message))


async def until(connection: ClientConnection, kind: str) -> dict[str, Any]:
    while True:
        message = json.loads(await asyncio.wait_for(connection.recv(), 10))
        assert message["type"] != "error", message
        if message["type"] == kind:
            return dict(message)


def test_a_game_is_played_over_websockets(tmp_path: Path) -> None:
    async def scenario() -> None:
        server = await LanServer(tmp_path).start("127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/ws"
        try:
            async with connect(url) as connection:
                await send(connection, {"type": "hello"})
                welcome = await until(connection, "welcome")
                await send(connection, {"type": "create"})
                await send(connection, {"type": "sit", "seat": 0})
                for seat in (1, 2, 3):
                    agent = {"type": "agent", "seat": seat, "agent": "expert"}
                    await send(connection, agent)
                await send(connection, {"type": "start"})
                frames = await until(connection, "frames")
                # A dropped connection: the same token takes up the seat again.
                held = len(frames["frames"])
            async with connect(url) as connection:
                hello = {"type": "hello", "token": welcome["token"], "since": held}
                await send(connection, hello)
                again = await until(connection, "welcome")
                assert again["player"] == welcome["player"]
                frames = await until(connection, "frames")
                assert frames["since"] == held
                while frames["record"] is None:
                    if frames["legal"]:
                        action = frames["legal"][0]
                        await send(connection, {"type": "act", "action": action})
                    frames = await until(connection, "frames")
                record = frames["record"]
                assert decode_action(record["actions"][0])
            page = await asyncio.to_thread(
                lambda: urllib.request.urlopen(f"http://127.0.0.1:{port}/").read()
            )
            assert b"NoAIMus" in page
        finally:
            server.close()
            await server.wait_closed()
        (path,) = tmp_path.glob("*.json")
        assert load(path).winner == record["winner"]

    asyncio.run(scenario())


def test_a_connection_must_say_hello_first() -> None:
    async def scenario() -> None:
        server = await LanServer().start("127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        try:
            async with connect(f"ws://127.0.0.1:{port}/ws") as connection:
                await send(connection, {"type": "create"})
                await connection.wait_closed()
                assert connection.close_code == 1008
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(scenario())


def test_only_those_with_the_join_code_come_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("noaimus.lan.server._WRONG_CODE_DELAY", 0)

    async def scenario() -> None:
        server = await LanServer(code="mus2026").start("127.0.0.1", 0)
        url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}/ws"
        try:
            for code in (None, "wrong", 2026):
                async with connect(url) as connection:
                    await send(connection, {"type": "hello", "code": code})
                    await connection.wait_closed()
                    assert connection.close_code == WRONG_CODE
            async with connect(url) as connection:
                await send(connection, {"type": "hello", "code": "mus2026"})
                assert (await until(connection, "welcome"))["token"]
        finally:
            server.close()
            await server.wait_closed()

    asyncio.run(scenario())


def test_lan_starts_the_server(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int, Path, str | None]] = []
    monkeypatch.setattr(
        "noaimus.runner.cli.serve_lan",
        lambda host, port, games, code: calls.append((host, port, games, code)),
    )
    main(["lan"])
    main(["lan", "--host", "192.168.1.5", "--port", "9001", "--games", "here"])
    main(["lan", "--code", "mus2026"])
    assert calls == [
        ("0.0.0.0", 8001, Path("games"), None),
        ("192.168.1.5", 9001, Path("here"), None),
        ("0.0.0.0", 8001, Path("games"), "mus2026"),
    ]
