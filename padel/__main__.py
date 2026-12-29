"""Démarre le logiciel et ouvre la page : `uv run python -m padel`."""

import argparse
import asyncio
import fcntl
import logging
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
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


def answers(url: str, patience: float = 20) -> bool:
    """Ce Padel Track déjà ouvert répond-il encore ? Figé ou en pause, il garde sa place sans plus rien faire."""
    limit = time.monotonic() + patience
    while time.monotonic() < limit:
        try:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=max(0.1, limit - time.monotonic())).close()
            return True
        except urllib.error.HTTPError:
            return True
        except OSError:  # il démarre peut-être
            time.sleep(0.2)
    return False


def claim(home: Path) -> TextIO | tuple[str, int | None]:
    """Verrouille ce dossier de données, ou rend l'adresse et le numéro du Padel Track qui l'utilise déjà."""
    home.mkdir(parents=True, exist_ok=True)
    lock = (home / "ouvert.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock
    except BlockingIOError:
        lock.seek(0)
        port, pid = [*lock.read().split(), None, None][:2]  # les versions d'avant n'écrivaient pas leur numéro
        return f"http://127.0.0.1:{port or PORT}/", int(pid) if pid else None


def take(home: Path) -> TextIO | str:
    """Verrouille ce dossier, en refermant le Padel Track qui l'occupe s'il ne répond plus. Rend son adresse s'il répond."""
    lock = claim(home)
    if not isinstance(lock, tuple):
        return lock
    url = lock[0]
    if answers(url, 2):
        return url
    print("Padel Track est déjà ouvert, j'attends sa réponse (20 secondes au plus).", flush=True)
    if answers(url):
        return url
    lock = claim(home)  # il a pu se fermer entre-temps
    if not isinstance(lock, tuple):
        return lock
    pid = lock[1]
    if pid is None or "padel" not in subprocess.run(["ps", "-o", "command=", "-p", str(pid)], capture_output=True, text=True).stdout:
        raise SystemExit("Padel Track est déjà ouvert mais ne répond plus. Pour le fermer :\n  pkill -9 -f 'Padel Track.command|-m padel'")
    print("Il ne répond plus : je le ferme et je le rouvre. Rien n'est perdu.", flush=True)
    try:
        os.kill(pid, signal.SIGKILL)  # en pause, il ne peut pas se fermer lui-même ; ses tâches s'arrêtent avec lui
    except ProcessLookupError:
        pass
    for _ in range(50):
        lock = claim(home)
        if not isinstance(lock, tuple):
            return lock
        time.sleep(0.1)
    raise SystemExit("Impossible de fermer l'ancien Padel Track. Redémarre le Mac, puis relance-le.")


def cut_short(record: logging.LogRecord) -> bool:
    """Une vidéo coupée parce qu'on quitte n'est pas une erreur à montrer."""
    return bool(record.exc_info and isinstance(record.exc_info[1], asyncio.CancelledError)) or "graceful shutdown" in record.getMessage()


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse locale de vidéos de padel.")
    parser.add_argument("--port", type=int, default=PORT, help="le suivant est pris s'il est occupé")
    parser.add_argument("--no-browser", action="store_true", help="n'ouvre pas le navigateur")
    args = parser.parse_args()

    old = store.older_data()
    for home in filter(None, (old, store.DATA)):
        # Un seul Padel Track à la fois sur les mêmes données. Le verrou disparaît avec le processus.
        lock = take(home)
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
        lock.write(f"{port} {os.getpid()}")
        lock.flush()

        if port != args.port:
            print(f"Le port {args.port} est pris par un autre logiciel, j'utilise le {port}.")
        if not args.no_browser:
            threading.Thread(target=open_when_ready, args=[port], daemon=True).start()
        print(f"\n  Padel Track : http://127.0.0.1:{port}/\n  Laisse cette fenêtre ouverte. Ctrl+C pour quitter.\n", flush=True)
        # Ctrl+Z ne ferait que le figer, en gardant sa place : il quitte aussi.
        signal.signal(signal.SIGTSTP, lambda *_: os.kill(os.getpid(), signal.SIGINT))
        # Une vidéo ouverte dans le navigateur ne finit jamais de se charger : Ctrl+C l'attendrait pour toujours.
        logging.getLogger("uvicorn.error").addFilter(lambda record: not cut_short(record))
        uvicorn.run("padel.app:app", host="127.0.0.1", port=port, log_level="warning", timeout_graceful_shutdown=1)


if __name__ == "__main__":
    main()
