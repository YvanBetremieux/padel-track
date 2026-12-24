"""Base SQLite locale et dossiers de travail. Tout est dans `data/`, hors de git."""

import json
import os
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DATA = Path(os.environ.get("PADEL_DATA") or Path(__file__).resolve().parent.parent / "data")

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, path TEXT NOT NULL,
    info TEXT NOT NULL, content TEXT NOT NULL, calibration TEXT,
    players TEXT NOT NULL DEFAULT '["Joueur 1", "Joueur 2", "Joueur 3", "Joueur 4"]',
    sensitivity REAL NOT NULL DEFAULT 0,
    match_start REAL NOT NULL DEFAULT 0,     -- ce qui précède (échauffement) est ignoré
    created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE,
    kind TEXT NOT NULL, params TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'attente',  -- attente, en cours, pause, fini, erreur
    progress REAL NOT NULL DEFAULT 0, message TEXT NOT NULL DEFAULT '',
    result TEXT, created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS frames (
    video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE, t REAL NOT NULL, people TEXT NOT NULL,
    PRIMARY KEY (video_id, t)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS proposals (
    video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE, start REAL NOT NULL, end REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS points (
    id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE,
    start REAL NOT NULL, end REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'propose',  -- propose, valide, supprime
    manual INTEGER NOT NULL DEFAULT 0,
    player INTEGER, outcome TEXT,            -- gagnant, directe, provoquee
    near_team INTEGER NOT NULL DEFAULT 1, near_swap INTEGER NOT NULL DEFAULT 0,
    far_swap INTEGER NOT NULL DEFAULT 0, locked INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS points_by_video ON points (video_id, start);
CREATE TABLE IF NOT EXISTS undo (
    id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE, points TEXT NOT NULL
);
"""


@contextmanager
def db() -> Iterator[sqlite3.Connection]:
    DATA.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATA / "padel.db", timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def setup() -> None:
    with db() as c:
        c.execute("PRAGMA journal_mode = WAL")
        c.executescript(SCHEMA)
        # Bases créées avant l'ajout du début de match.
        if "match_start" not in [r["name"] for r in c.execute("PRAGMA table_info(videos)")]:
            c.execute("ALTER TABLE videos ADD COLUMN match_start REAL NOT NULL DEFAULT 0")


def folder(video_id: int) -> Path:
    path = DATA / str(video_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_video(c: sqlite3.Connection, video_id: int) -> dict | None:
    row = c.execute("SELECT * FROM videos WHERE id = ?", [video_id]).fetchone()
    if row is None:
        return None
    video = dict(row)
    for key in ("info", "content", "calibration", "players"):
        video[key] = json.loads(video[key]) if video[key] else None
    return video


def add_job(c: sqlite3.Connection, video_id: int, kind: str, params: dict | None = None) -> int:
    return c.execute(
        "INSERT INTO jobs (video_id, kind, params) VALUES (?, ?, ?)", [video_id, kind, json.dumps(params or {})]
    ).lastrowid
