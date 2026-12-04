"""Serving the web app on this computer."""

import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from noaimus.web.app import App

# The largest request body accepted, which is plenty for a game record.
_MAX_BODY = 4 * 1024 * 1024


def make_server(
    host: str = "127.0.0.1", port: int = 8000, *, runs: Path | None = None
) -> ThreadingHTTPServer:
    """A server for the app, not yet started. Port 0 picks a free port.

    `runs` is the directory the dashboard finds run logs and tournaments in.
    """
    app = App(runs)
    threading.Thread(target=app.warm, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self._answer(*app.handle("GET", self.path))

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > _MAX_BODY:
                self._answer(413, "text/plain", b"request too large")
                return
            self._answer(*app.handle("POST", self.path, self.rfile.read(length)))

        def _answer(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            # One line per request would bury the address the server prints.
            pass

    return ThreadingHTTPServer((host, port), Handler)


def serve(
    host: str = "127.0.0.1",
    port: int = 8000,
    *,
    browser: bool = True,
    runs: Path | None = None,
) -> None:
    """Serve the app until interrupted, opening it in the browser if asked."""
    with make_server(host, port, runs=runs) as server:
        url = f"http://{host}:{server.server_address[1]}/"
        print(f"NoAIMus is at {url}. Press Ctrl+C to stop.")
        if browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
