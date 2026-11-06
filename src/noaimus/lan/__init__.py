"""Tables on the local network: people on different computers play together.

See "LAN server" in docs/ENVIRONMENT.md. Unlike `noaimus.web`, this package uses
a third-party library, `websockets`, so the page hears of every move at once.
"""

from noaimus.lan.lobby import Lobby, LobbyError, Player, Seen
from noaimus.lan.room import Room, RoomError, Seat, State
from noaimus.lan.server import WRONG_CODE, LanServer, lan_addresses, serve_lan

__all__ = [
    "WRONG_CODE",
    "LanServer",
    "Lobby",
    "LobbyError",
    "Player",
    "Room",
    "RoomError",
    "Seat",
    "Seen",
    "State",
    "lan_addresses",
    "serve_lan",
]
