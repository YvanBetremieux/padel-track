"""Base SQLite locale et dossiers de travail.

Ils sont rangés hors du dossier du logiciel : une nouvelle copie retrouve les matchs déjà ajoutés.
"""

import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOME = Path.home() / ("Library/Application Support/Padel Track" if sys.platform == "darwin" else ".local/share/padel-track")
DATA = Path(os.environ.get("PADEL_DATA") or HOME)

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, path TEXT NOT NULL,
    info TEXT NOT NULL, content TEXT NOT NULL, calibration TEXT,
    players TEXT NOT NULL DEFAULT '["Joueur 1", "Joueur 2", "Joueur 3", "Joueur 4"]',
    sensitivity REAL NOT NULL DEFAULT 0,
    match_start REAL NOT NULL DEFAULT 0,     -- ce qui précède (échauffement) est ignoré
    margin_before REAL, margin_after REAL,   -- secondes gardées autour des points ; NULL : réglage d'office
    learned INTEGER NOT NULL DEFAULT 1,      -- utiliser ce que les corrections ont appris
    cut_from INTEGER NOT NULL DEFAULT 0,     -- nombre de points dont la découpe actuelle a appris
    frames_by TEXT,                          -- modèle qui a analysé les images gardées
    ahead INTEGER NOT NULL DEFAULT 0,        -- points à garder d'avance pendant qu'on valide ; 0 : rien d'automatique
    by_hand INTEGER NOT NULL DEFAULT 0,      -- découpé à la main : le logiciel n'ajoute plus de points
    copy_of INTEGER REFERENCES videos ON DELETE SET NULL,  -- match recommencé à part : l'original
    ball INTEGER NOT NULL DEFAULT 1,         -- suivre la balle toute seule après chaque analyse
    camera TEXT,                             -- où est la caméra, retrouvée d'après les joueurs (voir flight.py)
    golden INTEGER,                          -- 1 : point en or, 0 : avantages ; NULL : d'après les points
    tally TEXT,                              -- chaque score du tableau incrusté dans la vidéo (voir tally.py) ; NULL : pas encore lu
    tally_team INTEGER,                      -- équipe de sa première ligne, 0 ou 1 ; -1 : ne pas s'en servir ; NULL : d'après les points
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
CREATE TABLE IF NOT EXISTS balls (           -- passages où la balle a été cherchée, sans chevauchement
    video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE, start REAL NOT NULL, end REAL NOT NULL,
    path TEXT NOT NULL,                      -- [instant, x, y, 1 : vue ou 0 : devinée entre deux images]
    flights TEXT,                            -- vols en 3D (voir flight.py) ; NULL : pas encore calculés
    model INTEGER NOT NULL DEFAULT 1,        -- réseau qui l'a suivie (voir ball.py)
    spots BLOB,                              -- tout ce qui pouvait être la balle, avec sa note
    PRIMARY KEY (video_id, start)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS learned (sound INTEGER PRIMARY KEY, report TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS proposals (
    video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE, start REAL NOT NULL, end REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS points (
    id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE,
    start REAL NOT NULL, end REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'propose',  -- propose, valide, supprime ; rien : pas de point à cet instant, quelqu'un l'a dit
    manual INTEGER NOT NULL DEFAULT 0,
    winner INTEGER,                          -- équipe qui gagne, 0 ou 1, quand on n'a dit que ça
    player INTEGER, outcome TEXT,            -- gagnant, directe, provoquee, double_faute, a_remettre ; une faute est au joueur qui la commet
    forced_by INTEGER,                       -- adversaire qui a provoqué la faute, si on l'a dit
    first_fault INTEGER NOT NULL DEFAULT 0,  -- première balle de service ratée
    server INTEGER, score TEXT,              -- serveur, et score avant ce point, quand on les a corrigés
    sure INTEGER NOT NULL DEFAULT 0,         -- quelqu'un a confirmé que c'est bien un point, et pas le précédent en double
    named INTEGER NOT NULL DEFAULT 0,        -- quelqu'un a dit qui est qui à ce point : 1 pour les joueurs 1 et 2, 2 pour 3 et 4
    doubt INTEGER,                           -- pareil, mais pour demander ; NULL : pas encore regardé
    opens INTEGER,                           -- 1 : ce point commence un jeu, 0 : il continue celui d'avant, quand on l'a dit
    ends INTEGER,                            -- le jeu finit avec ce point, gagné par cette équipe (0 ou 1), quand on l'a dit
    near_team INTEGER NOT NULL DEFAULT 1, near_swap INTEGER NOT NULL DEFAULT 0,
    far_swap INTEGER NOT NULL DEFAULT 0, locked INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS points_by_video ON points (video_id, start);
CREATE TABLE IF NOT EXISTS undo (
    id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos ON DELETE CASCADE, points TEXT NOT NULL
);
"""


@contextmanager
def db(alone: bool = False) -> Iterator[sqlite3.Connection]:
    """`alone` : lire puis écrire sans qu'un autre processus change les points entre les deux."""
    DATA.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATA / "padel.db", timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            if alone:
                connection.execute("BEGIN IMMEDIATE")
            yield connection
    finally:
        connection.close()


def older_data(root: Path = ROOT) -> Path | None:
    """Données d'une version qui les rangeait encore dans son propre dossier, ici ou dans une copie voisine."""
    if os.environ.get("PADEL_DATA") or (DATA / "padel.db").exists():
        return None
    found = [p for p in (root / "data/padel.db", *root.parent.glob("padel-track*/data/padel.db")) if p.exists()]
    return max(found, key=lambda p: p.stat().st_mtime).parent if found else None


def adopt(old: Path) -> None:
    """Déplace d'anciennes données ici. La base part en dernier : interrompu, le déplacement reprend au lancement suivant."""
    DATA.mkdir(parents=True, exist_ok=True)
    for item in sorted(old.iterdir(), key=lambda p: p.name == "padel.db"):
        if item.name != "ouvert.lock" and not (DATA / item.name).exists():
            # D'un disque à l'autre c'est une copie : sous un nom provisoire tant qu'elle n'est pas complète.
            partial = DATA / f"{item.name}.partiel"
            if partial.is_dir():
                shutil.rmtree(partial)
            shutil.move(item, partial)
            partial.rename(DATA / item.name)


CUT = 3  # version de la découpe automatique, à augmenter quand elle change


def setup() -> bool:
    """Crée ou complète la base. Rend True si ses points viennent d'une découpe plus ancienne."""
    with db() as c:
        c.execute("PRAGMA journal_mode = WAL")
        c.executescript(SCHEMA)
        for table, column, kind in [
            ("videos", "match_start", "REAL NOT NULL DEFAULT 0"),
            ("videos", "margin_before", "REAL"),
            ("videos", "margin_after", "REAL"),
            ("videos", "learned", "INTEGER NOT NULL DEFAULT 1"),
            ("videos", "cut_from", "INTEGER NOT NULL DEFAULT 0"),
            ("videos", "frames_by", "TEXT"),
            ("videos", "ahead", "INTEGER NOT NULL DEFAULT 0"),
            ("videos", "by_hand", "INTEGER NOT NULL DEFAULT 0"),
            ("videos", "copy_of", "INTEGER REFERENCES videos ON DELETE SET NULL"),
            ("points", "forced_by", "INTEGER"),
            ("points", "first_fault", "INTEGER NOT NULL DEFAULT 0"),
            ("points", "server", "INTEGER"),
            ("points", "score", "TEXT"),
            ("videos", "golden", "INTEGER"),
            ("videos", "tally", "TEXT"),
            ("videos", "tally_team", "INTEGER"),
            ("videos", "ball", "INTEGER NOT NULL DEFAULT 1"),
            ("videos", "camera", "TEXT"),
            ("balls", "flights", "TEXT"),
            ("balls", "model", "INTEGER NOT NULL DEFAULT 1"),
            ("balls", "spots", "BLOB"),
            ("points", "winner", "INTEGER"),
            ("points", "sure", "INTEGER NOT NULL DEFAULT 0"),
            ("points", "opens", "INTEGER"),
            ("points", "ends", "INTEGER"),
            ("points", "named", "INTEGER NOT NULL DEFAULT 0"),
            ("points", "doubt", "INTEGER"),
        ]:
            if column not in [r["name"] for r in c.execute(f"PRAGMA table_info({table})")]:
                c.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
        old = c.execute("PRAGMA user_version").fetchone()[0] < CUT
        c.execute(f"PRAGMA user_version = {CUT}")
        return old


def folder(video_id: int) -> Path:
    path = DATA / str(video_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_video(c: sqlite3.Connection, video_id: int) -> dict | None:
    row = c.execute("SELECT * FROM videos WHERE id = ?", [video_id]).fetchone()
    if row is None:
        return None
    video = dict(row)
    for key in ("info", "content", "calibration", "players", "tally"):
        video[key] = json.loads(video[key]) if video[key] else None
    return video


def add_job(c: sqlite3.Connection, video_id: int, kind: str, params: dict | None = None) -> int:
    return c.execute(
        "INSERT INTO jobs (video_id, kind, params) VALUES (?, ?, ?)", [video_id, kind, json.dumps(params or {})]
    ).lastrowid
