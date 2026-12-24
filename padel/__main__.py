"""Démarre le logiciel et ouvre la page : `uv run python -m padel`."""

import argparse
import socket
import threading
import webbrowser

import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse locale de vidéos de padel.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="n'ouvre pas le navigateur")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}/"
    with socket.socket() as probe:
        busy = probe.connect_ex(("127.0.0.1", args.port)) == 0
    if busy:
        print(f"Padel Track tourne déjà : {url}")
        if not args.no_browser:
            webbrowser.open(url)
        return
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"\n  Padel Track : {url}\n  Laisse cette fenêtre ouverte. Ctrl+C pour quitter.\n", flush=True)
    uvicorn.run("padel.app:app", host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
