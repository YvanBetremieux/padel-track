import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from padel import __main__ as start

ROOT = Path(__file__).resolve().parent.parent


def launch(data, port):
    return subprocess.Popen(
        [sys.executable, "-u", "-m", "padel", "--no-browser", "--port", str(port)], cwd=ROOT, text=True,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "PADEL_DATA": str(data)},
    )  # fmt: skip


def answers(port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(100):
        try:
            return b"Padel Track" in opener.open(f"http://127.0.0.1:{port}/", timeout=2).read()
        except OSError:
            time.sleep(0.1)
    return False


def test_busy_port_moves_on_and_second_launch_finds_the_first(tmp_path):
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        taken = other.getsockname()[1]
        first = launch(tmp_path, taken)
        try:
            assert f"Le port {taken} est pris" in (line := first.stdout.readline()), line
            port = int(line.rstrip(".\n").split()[-1])
            assert port > taken and answers(port)
            second = launch(tmp_path, taken)
            assert f"déjà ouvert : http://127.0.0.1:{port}/" in second.communicate(timeout=20)[0]
        finally:
            first.terminate()
            first.wait(10)
    # Une fois fermé, le verrou est libéré.
    third = launch(tmp_path, port)
    try:
        assert answers(port)
    finally:
        third.terminate()
        third.wait(10)


def test_leaving_does_not_wait_for_a_video_still_open(tmp_path):
    (tmp_path / "1").mkdir()
    with (tmp_path / "1" / "lecture.mp4").open("wb") as f:
        f.truncate(50_000_000)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    for key in (signal.SIGINT, signal.SIGTSTP):  # Ctrl+C, puis Ctrl+Z, qui le figeait en gardant sa place
        app = launch(tmp_path, port)
        try:
            assert answers(port)
            with socket.create_connection(("127.0.0.1", port)) as browser:
                browser.sendall(f"GET /api/videos/1/lecture.mp4 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
                assert b"200 OK" in browser.recv(200)
                app.send_signal(key)
                assert "Traceback" not in app.communicate(timeout=8)[0]
        finally:
            app.kill()


def test_a_frozen_one_is_replaced(tmp_path, monkeypatch):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = launch(tmp_path, port)
    try:
        assert answers(port) and start.take(tmp_path) == f"http://127.0.0.1:{port}/"
        app.send_signal(signal.SIGSTOP)
        monkeypatch.setattr(start, "answers", lambda *_: False)
        with start.take(tmp_path):
            assert app.wait(5) == -signal.SIGKILL
    finally:
        app.kill()
