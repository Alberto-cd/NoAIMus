"""A table on the network: four seats, each held by a person or an agent.

A room waits while its seats are filled, then plays one game. The game is kept
once for every person at the table, each seen from their own seat (see
`noaimus.web.table`), so the frames a person is sent never hold a hand but their
own until the table is shown it at a showdown. The engine plays the same game
from the same seed and actions, so the copies never drift apart.

The seed is drawn here and kept from everyone until the game is over: with it,
anyone could deal every hand.
"""

import random
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from noaimus.agents import AGENTS
from noaimus.engine import Action, GameConfig
from noaimus.env import Agent, Environment, Observation
from noaimus.runner.game import GameRecord, agent_seeds
from noaimus.runner.log import encode_action, encode_config
from noaimus.web.table import Frame, Table


class RoomError(ValueError):
    """A request the room cannot act on. The message is shown to the person."""


class State(StrEnum):
    WAITING = "waiting"
    PLAYING = "playing"
    OVER = "over"


@dataclass(frozen=True, slots=True)
class Seat:
    """Who holds a seat: a person, by their player id, or an agent, by name."""

    name: str
    player: str | None = None

    @property
    def agent(self) -> bool:
        return self.player is None


class Room:
    """One table and the game played at it.

    `host` is the player id of the person who made the room: only they choose the
    agents and start the game.
    """

    def __init__(
        self, key: str, host: str, config: GameConfig, seed: int | None = None
    ) -> None:
        self.key = key
        self.host = host
        self.config = config
        self.seed = random.randrange(2**32) if seed is None else seed
        self.seats: list[Seat | None] = [None] * 4
        self.state = State.WAITING
        self._environment: Environment | None = None
        self._agents: list[Agent | None] = [None] * 4
        self._tables: dict[int, Table] = {}

    # Filling the seats.

    def sit(self, player: str, name: str, seat: int) -> None:
        """Seat a person, moving them if they already hold another seat."""
        self._waiting()
        _check_seat(seat)
        if self.seats[seat] is not None and self.seats[seat] != Seat(name, player):
            raise RoomError("that seat is taken")
        self.stand(player)
        self.seats[seat] = Seat(name, player)

    def stand(self, player: str) -> None:
        """Free the person's seat, if they hold one."""
        self._waiting()
        seat = self.seat_of(player)
        if seat is not None:
            self.seats[seat] = None

    def rename(self, player: str, name: str) -> None:
        seat = self.seat_of(player)
        if seat is not None:
            self.seats[seat] = Seat(name, player)

    def set_agent(self, by: str, seat: int, agent: str | None) -> None:
        """Put an agent in an empty seat, or take one out, by name."""
        self._hosted(by)
        self._waiting()
        _check_seat(seat)
        held = self.seats[seat]
        if held is not None and not held.agent:
            raise RoomError("a person is sitting there")
        if agent is not None and agent not in AGENTS:
            raise RoomError(f"there is no agent called {agent!r}")
        self.seats[seat] = None if agent is None else Seat(agent)

    def seat_of(self, player: str) -> int | None:
        for seat, held in enumerate(self.seats):
            if held is not None and held.player == player:
                return seat
        return None

    @property
    def players(self) -> list[str]:
        """The people seated, by player id."""
        return [s.player for s in self.seats if s is not None and s.player]

    # Playing.

    def start(self, by: str) -> None:
        self._hosted(by)
        self._waiting()
        if any(seat is None for seat in self.seats):
            raise RoomError("every seat needs a person or an agent")
        if not self.players:
            raise RoomError("a game needs at least one person at the table")
        seeds = agent_seeds(self.seed)
        for seat, held in enumerate(self.seats):
            assert held is not None
            if held.agent:
                self._agents[seat] = AGENTS[held.name](seeds[seat])
            else:
                environment = Environment(self.config, self.seed)
                self._tables[seat] = Table(environment, viewer=seat)
        self._environment = Environment(self.config, self.seed)
        self.state = State.PLAYING

    @property
    def turn(self) -> int | None:
        """The seat to act, or None if no game is being played."""
        if self._environment is None:
            return None
        return self._environment.current_player

    def agent_turn(self) -> tuple[int, Agent, Observation] | None:
        """The agent to act and what it sees, if it is an agent's turn."""
        seat = self.turn
        if seat is None or (agent := self._agents[seat]) is None:
            return None
        assert self._environment is not None
        return seat, agent, self._environment.observation()

    def act(self, player: str, action: Action) -> None:
        """Take a person's action."""
        seat = self.seat_of(player)
        if self.state is not State.PLAYING or seat is None:
            raise RoomError("you are not playing at this table")
        if self.turn != seat:
            raise RoomError("it is not your turn")
        self.take(seat, action)

    def take(self, seat: int, action: Action) -> None:
        """Take the action of the seat to act."""
        environment = self._environment
        if environment is None or self.turn != seat:
            raise RoomError("it is not that seat's turn")
        if action not in environment.game.legal_actions():
            raise RoomError("that action is not allowed now")
        hands_over = len(environment.summaries)
        environment.step(action)
        for table in self._tables.values():
            table.step(action)
        for summary in environment.summaries[hands_over:]:
            for agent in self._agents:
                if agent is not None:
                    agent.hand_ended(summary)
        if environment.game.winner is not None:
            self.state = State.OVER

    def frames(self, seat: int) -> list[Frame]:
        """Every frame of the game, as the person at `seat` sees it."""
        table = self._tables.get(seat)
        return [] if table is None else table.frames

    def legal(self, seat: int) -> list[dict[str, Any]]:
        """The actions the seat can take now: none unless it is its turn."""
        if self._environment is None or self.turn != seat:
            return []
        return [encode_action(a) for a in self._environment.game.legal_actions()]

    def record(self) -> GameRecord | None:
        """The record of the game once it is over."""
        if self._environment is None:
            return None
        game = self._environment.game
        if game.winner is None:
            return None
        return GameRecord(
            config=game.config,
            seed=self.seed,
            agents=tuple(seat.name for seat in self.seats if seat is not None),
            actions=tuple(game.actions),
            scores=(game.scores[0], game.scores[1]),
            winner=game.winner,
        )

    def view(self) -> dict[str, Any]:
        """The room as everyone may see it: never the seed while it matters."""
        return {
            "id": self.key,
            "state": self.state.value,
            "config": encode_config(self.config),
            "seats": [
                None
                if seat is None
                else {"name": seat.name, "agent": seat.agent, "player": seat.player}
                for seat in self.seats
            ],
            "seed": self.seed if self.state is State.OVER else None,
        }

    def _waiting(self) -> None:
        if self.state is not State.WAITING:
            raise RoomError("the game has already started")

    def _hosted(self, by: str) -> None:
        if by != self.host:
            raise RoomError("only the person who made the table can do that")


def _check_seat(seat: int) -> None:
    if seat not in range(4):
        raise RoomError("a table has seats 0 to 3")
