"""Web app: play, watch and replay games in the browser.

Standard library only. See "Web app" in docs/ENVIRONMENT.md.
"""

from noaimus.web.app import App, PlayedGame, RequestError
from noaimus.web.server import make_server, serve
from noaimus.web.table import Frame, Table

__all__ = [
    "App",
    "Frame",
    "PlayedGame",
    "RequestError",
    "Table",
    "make_server",
    "serve",
]
