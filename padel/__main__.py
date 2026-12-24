"""Démarre le logiciel et ouvre la page : `uv run python -m padel`."""

import argparse
import fcntl
import socket
import threading
import time
import webbrowser
from pathlib import Path
from typing import TextIO

import uvicorn

from padel import store

PORT = 8917


def in_use(port: int) -> bool:
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def free_port(wanted: int) -> int:
    """Le port voulu, ou le premier libre après lui si un autre logiciel l'occupe."""
    for port in range(wanted, min(wanted + 50, 65536)):
        if not in_use(port):
            return port
    raise SystemExit(f"Aucun port libre à partir de {wanted}. Choisis-en un autre avec --port.")


def open_when_ready(port: int) -> None:
    """Attend que le serveur réponde : le tout premier démarrage peut être lent."""
    for _ in range(600):
        if in_use(port):
            webbrowser.open(f"http://127.0.0.1:{port}/")
            return
        time.sleep(0.2)


def claim(home: Path) -> TextIO | str:
    """Verrouille ce dossier de données, ou rend l'adresse du Padel Track qui l'utilise déjà."""
    home.mkdir(parents=True, exist_ok=True)
    lock = (home / "ouvert.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except BlockingIOError:
        lock.seek(0)
        return f"http://127.0.0.1:{lock.read().strip() or PORT}/"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse locale de vidéos de padel.")
    parser.add_argument("--port", type=int, default=PORT, help="le suivant est pris s'il est occupé")
    parser.add_argument("--no-browser", action="store_true", help="n'ouvre pas le navigateur")
    args = parser.parse_args()

    old = store.older_data()
    for home in filter(None, (old, store.DATA)):
        # Un seul Padel Track à la fois sur les mêmes données. Le verrou disparaît avec le processus.
        lock = claim(home)
        if isinstance(lock, str):
            print(f"Padel Track est déjà ouvert : {lock}")
            if not args.no_browser:
                webbrowser.open(lock)
            return
        if home == old:
            print(f"Tes matchs sont maintenant gardés dans {store.DATA}, d'une version à l'autre.")
            store.adopt(old)
    with lock:
        port = free_port(args.port)
        lock.truncate(0)
        lock.write(str(port))
        lock.flush()

        if port != args.port:
            print(f"Le port {args.port} est pris par un autre logiciel, j'utilise le {port}.")
        if not args.no_browser:
            threading.Thread(target=open_when_ready, args=[port], daemon=True).start()
        print(f"\n  Padel Track : http://127.0.0.1:{port}/\n  Laisse cette fenêtre ouverte. Ctrl+C pour quitter.\n", flush=True)
        uvicorn.run("padel.app:app", host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
