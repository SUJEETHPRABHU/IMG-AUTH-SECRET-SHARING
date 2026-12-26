#!/usr/bin/env python3
"""Launch IMG AUTH as a single-process desktop application."""
from __future__ import annotations

import socket
import threading
import webbrowser
from pathlib import Path

from werkzeug.serving import make_server

from app import app


ROOT = Path(__file__).resolve().parent


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class DesktopRuntime:
    def __init__(self) -> None:
        self.server = None
        self.thread = None
        self.port = None

    def start(self) -> str:
        if self.server is not None:
            raise RuntimeError("Desktop runtime is already running")
        self.port = find_free_port()
        self.server = make_server(
            "127.0.0.1",
            self.port,
            app,
            threaded=True,
        )
        self.thread = threading.Thread(
            target=self.server.serve_forever,
            name="imgauth-desktop-server",
            daemon=True,
        )
        self.thread.start()
        return f"http://127.0.0.1:{self.port}/"

    def stop(self) -> None:
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
        if self.thread is not None:
            self.thread.join(timeout=5)
        self.server = None
        self.thread = None


def launch() -> None:
    runtime = DesktopRuntime()
    url = runtime.start()
    try:
        import webview

        window = webview.create_window(
            "IMG AUTH - Secure Image Sharing",
            url,
            width=1280,
            height=820,
            min_size=(960, 640),
            text_select=False,
        )
        webview.start(debug=False)
    except (ImportError, Exception) as exc:
        # Browser fallback keeps desktop operation usable if WebView2 is absent.
        webbrowser.open(url, new=1, autoraise=True)
        print(f"IMG AUTH is running at {url}")
        print("Close this terminal window or press Ctrl+C to stop.")
        try:
            runtime.thread.join()
        except KeyboardInterrupt:
            pass
    finally:
        runtime.stop()


if __name__ == "__main__":
    launch()
