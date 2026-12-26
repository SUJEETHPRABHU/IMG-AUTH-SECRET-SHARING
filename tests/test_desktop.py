import threading
import urllib.request

from desktop import DesktopRuntime, find_free_port


def test_find_free_port_is_loopback_usable():
    port = find_free_port()
    assert isinstance(port, int)
    assert 1 <= port <= 65535


def test_desktop_runtime_starts_and_stops():
    runtime = DesktopRuntime()
    url = runtime.start()
    try:
        assert url.startswith("http://127.0.0.1:")
        assert runtime.thread is not None
        assert runtime.thread.is_alive()
        with urllib.request.urlopen(url, timeout=5) as response:
            assert response.status == 200
            assert b"IMG AUTH" in response.read()
    finally:
        runtime.stop()
    assert runtime.server is None
    assert runtime.thread is None


def test_desktop_runtime_rejects_double_start():
    runtime = DesktopRuntime()
    runtime.start()
    try:
        try:
            runtime.start()
        except RuntimeError as exc:
            assert "already running" in str(exc)
        else:
            raise AssertionError("Second start should fail")
    finally:
        runtime.stop()
