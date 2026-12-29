"""Qui commet la faute : lequel des deux joueurs de l'équipe qui perd le point.

Trois indices, chacun positif quand il désigne le premier des deux joueurs : dans l'image, la balle passe plus près de lui ;
sur le terrain, elle arrive plus près de lui ; il est le dernier des deux à avoir frappé.
"""

import json
import sqlite3
import warnings

import numpy as np

from padel.flight import BLIND, LONGEST, Camera, Flight
from padel.tracks import Tracks

SPAN = 4.0  # secondes de balle regardées à la fin du point
REACH = 0.45  # hauteurs de joueur : plus près que ça au moment d'une frappe, c'est lui qui frappe
WEIGHTS = np.array([0.6, 0.78, 0.85])  # appris sur les 70 fautes notées d'un match, remplacés dès que tes notes suffisent
ENOUGH = 40  # fautes notées pour apprendre des tiennes
FOLDS = 10


class Scene:
    """Un match analysé : la balle, les frappes et les joueurs, prêts à être interrogés point par point."""

    def __init__(self, c: sqlite3.Connection, video: dict, tracks: Tracks, hits: np.ndarray):
        camera = Camera(np.array(json.loads(video["camera"])), tuple(video["content"]))
        rows = c.execute("SELECT path, flights FROM balls WHERE video_id = ? ORDER BY start", [video["id"]]).fetchall()
        seen = sorted(p[:3] for r in rows for p in json.loads(r["path"]) if p[3])
        away = lambda p: np.linalg.norm(np.subtract(p, camera.place)) > BLIND
        found = [Flight(*f) for r in rows if r["flights"] for f in json.loads(r["flights"])]
        self.ball = np.array(seen, float).reshape(-1, 3)
        self.flights = sorted((f for f in found if f.sound() and away(f.a) and away(f.b)), key=lambda f: f.t0)
        self.starts = np.array([f.t0 for f in self.flights])
        self.tracks, self.hits = tracks, np.sort(hits)

    def _around(self, what: np.ndarray, t: np.ndarray, width: int = 3) -> np.ndarray:
        """Valeur au milieu des images voisines de chaque instant : un joueur mal vu sur une image ne compte pas."""
        at = np.searchsorted(self.tracks.t, t)[:, None] + np.arange(-width, width + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.nanmedian(what[np.clip(at, 0, len(what) - 1)], 1)

    def gaps(self, balls: np.ndarray) -> np.ndarray:
        """Écart dans l'image entre la balle et chacun des quatre joueurs, en hauteurs de joueur."""
        x1, y1, x2, y2 = np.moveaxis(self._around(self.tracks.box, balls[:, 0]), 2, 0)
        x, y, tall = balls[:, 1:2], balls[:, 2:3], y2 - y1
        out = np.hypot(np.maximum(0, np.maximum(x1 - x, x - x2)), np.maximum(0, np.maximum(y1 - y, y - y2)))
        return np.where(tall > 5, out / np.where(tall > 5, tall, 1), 9.0)

    def contacts(self, start: float, end: float) -> list[tuple[float, int]]:
        """Frappes entendues où la balle est vue contre un joueur : instant, place du joueur."""
        hits = self.hits[slice(*np.searchsorted(self.hits, [start, end]))]
        if not len(hits) or not len(self.ball):
            return []
        after = np.searchsorted(self.ball[:, 0], hits)
        before, after = np.maximum(after - 1, 0), np.minimum(after, len(self.ball) - 1)
        apart = lambda k: np.abs(self.ball[k, 0] - hits)
        k = np.where(apart(before) < apart(after), before, after)
        gaps = self.gaps(self.ball[k])
        return [(float(t), int(g.argmin())) for t, g, far in zip(hits, gaps, apart(k)) if far < 0.12 and g.min() < REACH]

    def clues(self, start: float, end: float) -> np.ndarray:
        """Les trois indices si le côté proche perd, puis si c'est le côté opposé."""
        out, first, last = np.zeros((2, 3)), *np.searchsorted(self.ball[:, 0], [start, end + 0.5])
        if first == last:
            return out
        gone, touched = min(self.ball[last - 1, 0], end), self.contacts(start, end + 0.3)
        balls = self.ball[max(first, np.searchsorted(self.ball[:, 0], gone - SPAN)) : last]
        gaps = self.gaps(balls)
        near = range(*np.searchsorted(self.starts, [start - 1.5 - LONGEST, end]))
        arrivals = [f for f in (self.flights[k] for k in near) if f.t1 > start - 1.5]
        for side in (0, 1):
            pair, theirs = [2 * side, 2 * side + 1], [t for t, slot in touched if slot // 2 != side]
            # Seulement ce qui suit la dernière frappe d'en face : la balle est alors pour l'un des deux.
            since = theirs[-1] + 0.2 if theirs and 0.5 < gone - theirs[-1] < SPAN else gone - SPAN
            late = gaps[(balls[:, 0] >= since) & (balls[:, 0] <= gone)]
            if len(late):
                closest = np.minimum(late[:, pair].min(0), 2)
                out[side, 0] = closest[1] - closest[0]
            for f in reversed(arrivals):
                if (f.b[1] > 10) == bool(side):
                    apart = np.hypot(*(self._around(self.tracks.pos, np.array([f.t1]))[0, pair] - np.array(f.b[:2])).T)
                    if np.isfinite(apart).all():
                        out[side, 1] = np.clip(apart[1] - apart[0], -4, 4) / 2
                        break
            if ours := [slot for _, slot in touched if slot // 2 == side]:
                out[side, 2] = 1 if ours[-1] == pair[0] else -1
        return out


def fit(clues: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Poids des indices. `first` : était-ce le premier des deux joueurs ? Avec peu d'exemples, ils restent prudents."""
    w, sign = np.zeros(clues.shape[1]), 2.0 * first - 1
    for _ in range(12):
        p = 1 / (1 + np.exp(-sign * (clues @ w)))
        slope = clues.T @ (sign * (1 - p)) - w
        w = w + np.linalg.solve((clues * (p * (1 - p))[:, None]).T @ clues + np.eye(len(w)), slope)
    return w


def tried(clues: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Chance donnée au premier joueur pour chaque faute notée, sans l'avoir apprise : par dixièmes, chacun son tour."""
    out, turn = np.zeros(len(first)), np.arange(len(first)) % FOLDS
    for k in range(FOLDS):
        out[turn == k] = 1 / (1 + np.exp(-clues[turn == k] @ fit(clues[turn != k], first[turn != k])))
    return out
