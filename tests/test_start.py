import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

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
