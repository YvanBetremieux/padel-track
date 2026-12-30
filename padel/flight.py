"""Trajectoires de la balle en 3D, et côté qui perd le point.

Une seule caméra ne voit pas la profondeur. Mais entre deux contacts, une balle ne fait que voler : son arc dans l'image
ne correspond qu'à un seul vol possible. La caméra elle-même est retrouvée d'après les joueurs : leurs pieds sont au sol,
à un endroit connu, et leur tête environ 1,78 m plus haut.
"""

import json
import sqlite3
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from padel.store import db, get_video
from padel.tracks import Tracks
from padel.video import Box

SCALE = 1280  # largeur d'image à laquelle se rapportent les pixels de ce module
TALL = 1.78  # mètres
SAMPLE = 2500  # joueurs vus, tirés au sort, pour retrouver la caméra
WORST = 6.0  # pixels : au-delà, la caméra retrouvée n'explique pas ce qu'on voit

GRAVITY, DRAG = np.array([0, 0, -9.81]), 0.018
NOISE = 2.0  # pixels d'erreur habituels sur la balle
CUT = 30.0  # prix d'un contact de plus
LONGEST = 3.0  # secondes de vol
LOW = 0.35  # mètres : plus bas, la balle touche le sol
BLIND = 3.0  # mètres : ce qui bouge à peine, loin, ressemble à une balle qui vole juste devant la caméra
AT, SPREAD = np.array([5, 10, 1.5, 0, 0, 0]), np.array([6, 8, 3, 8, 14, 7])  # vol dont on ne sait rien : départ et vitesse


@dataclass
class Camera:
    """Focale, décalage vertical du centre, distorsion, orientation et place. Longueurs en demi-diagonales d'image."""

    q: np.ndarray
    content: Box

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.content
        self.zoom = SCALE / (x2 - x1)
        self.radius = float(np.hypot(x2 - x1, y2 - y1) / 2)
        self.focal, shift, self.k, self.k2 = self.q[:4]
        self.center = np.array([(x1 + x2) / 2, (y1 + y2) / 2 + shift * self.radius])
        self.turn, self.place = Rotation.from_rotvec(self.q[4:7]).as_matrix(), self.q[7:10]
        self.pixels = self.focal * self.radius * self.zoom  # par radian, à l'échelle du module

    def flat(self, pixels: np.ndarray) -> np.ndarray:
        """Ce que verrait une caméra parfaite, à un mètre."""
        d = (np.asarray(pixels, float).reshape(-1, 2) - self.center) / self.radius
        r2 = (d**2).sum(1, keepdims=True)
        return d / (1 + self.k * r2 + self.k2 * r2**2) / self.focal

    def see(self, world: np.ndarray) -> np.ndarray:
        seen = (world - self.place) @ self.turn.T
        return seen[:, :2] / seen[:, 2:]

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Direction de chaque pixel, dans le repère du terrain."""
        flat = self.flat(pixels)
        d = np.c_[flat, np.ones(len(flat))] @ self.turn
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    @classmethod
    def find(cls, tracks: Tracks, content: Box) -> "Camera | None":
        """La caméra qui explique où l'on voit les pieds et la tête des joueurs. None si aucune ne convient."""
        x1, y1, x2, y2 = content
        box, pos = tracks.box.reshape(-1, 4).astype(float), tracks.pos.reshape(-1, 2).astype(float)
        with np.errstate(invalid="ignore"):  # en entier dans l'image, et dans le terrain
            ok = np.isfinite(box).all(1) & np.isfinite(pos).all(1) & (box[:, 3] < y2 - 0.011 * (y2 - y1)) & (box[:, 1] > y1 + 3)
            ok &= (pos[:, 1] > 1.5) & (pos[:, 1] < 20) & (np.abs(pos[:, 0] - 5) < 5)
        box, pos = box[ok], pos[ok]
        if len(box) < SAMPLE // 5:
            return None
        depth = np.clip((pos[:, 1] - 1).astype(int), 0, 18)  # autant de joueurs près que loin
        weight = 1 / np.bincount(depth, minlength=19)[depth]
        chosen = np.random.default_rng(0).choice(len(box), min(SAMPLE, len(box)), p=weight / weight.sum(), replace=False)
        box, pos = box[chosen], pos[chosen]
        middle = (box[:, 0] + box[:, 2]) / 2
        feet, heads = np.c_[middle, box[:, 3]], np.c_[middle, box[:, 1]]
        ground, tops = np.c_[pos, np.zeros(len(pos))], np.c_[pos, np.full(len(pos), TALL)]

        def gaps(q: np.ndarray) -> np.ndarray:
            c = cls(q, content)
            low, high = ((c.see(w) - c.flat(p)) * c.pixels for w, p in ((ground, feet), (tops, heads)))
            return np.r_[low.ravel(), 0.3 * high[:, 1], 100 * q[1]]  # une tête se baisse, un pied reste au sol

        down = 0.35  # radians : elle regarde vers le bas, dans l'axe du terrain
        look = np.array([[1, 0, 0], [0, -np.sin(down), -np.cos(down)], [0, np.cos(down), -np.sin(down)]])
        starts = [np.r_[f, 0, -0.3, 0, Rotation.from_matrix(look).as_rotvec(), 5, -1, 3] for f in (0.8, 1.05, 1.3)]
        tries = [least_squares(gaps, q, x_scale="jac", loss="soft_l1", f_scale=2, max_nfev=80) for q in starts]
        # Une focale presque nulle réduit tous les écarts à rien : à écarter avant de choisir, pas après.
        likely = [r for r in tries if 0.3 < r.x[0] < 4 and 1 < r.x[9] < 12 and -15 < r.x[8] < 5]
        if not likely:
            return None
        q = min(likely, key=lambda r: r.cost).x
        error = np.median(np.hypot(*gaps(q)[: 2 * len(pos)].reshape(-1, 2).T))
        return cls(q, content) if error < WORST else None


@dataclass
class Flight:
    """Un vol, d'un contact à l'autre. Départ et arrivée en mètres : largeur, longueur, hauteur."""

    t0: float
    t1: float
    a: tuple[float, float, float]
    b: tuple[float, float, float]
    error: float  # pixels
    count: int  # images

    def sound(self) -> bool:
        """Est-ce une balle qui vole dans ce terrain ? Sinon c'est autre chose, ou une erreur."""
        speed = np.linalg.norm(np.subtract(self.b, self.a)) / max(self.t1 - self.t0, 1e-3)
        inside = all(abs(x - 5) < 6.5 and -1 < y < 21 for x, y, _ in (self.a, self.b))
        return bool(self.error < 2 * NOISE and self.count >= 6 and 3 < speed < 40 and inside)

    def lands(self) -> float:
        """Longueur où la balle toucherait le sol si rien ne l'arrêtait."""
        span, down = max(self.t1 - self.t0, 1e-3), -GRAVITY[2]
        rise = (self.b[2] - self.a[2]) / span - down * span / 2  # vitesse verticale à la fin du vol
        left = (rise + (rise**2 + 2 * down * max(self.b[2], 0)) ** 0.5) / down
        return float(self.b[1] + (self.b[1] - self.a[1]) / span * left)

    def to_list(self) -> list:
        a, b = (np.round(p, 2).tolist() for p in (self.a, self.b))
        return [round(self.t0, 3), round(self.t1, 3), a, b, round(self.error, 1), self.count]


class _Path:
    """Les positions vues à la suite, à découper en vols."""

    def __init__(self, camera: Camera, seen: np.ndarray):
        self.camera, self.t, self.xy = camera, seen[:, 0], seen[:, 1:3] * camera.zoom
        self.ray = camera.rays(seen[:, 1:3])
        self.across = np.eye(3) - self.ray[:, :, None] * self.ray[:, None, :]  # écart à la ligne de visée
        self.memo: dict[tuple[int, int], tuple[float, Flight]] = {}

    def solve(self, i: int, j: int) -> tuple[float, Flight]:
        """Le vol qui passe au mieux par les images i à j, et ce qu'il coûte."""
        if (i, j) in self.memo:
            return self.memo[i, j]
        t = self.t[i : j + 1] - self.t[i]
        across, ray, n = self.across[i : j + 1], self.ray[i : j + 1], len(t)
        toward = np.einsum("nij,j->ni", across, self.camera.place)
        depth, fall, error = np.full(n, 11.0), 0.5 * GRAVITY * t[:, None] ** 2, None
        hold = 0.3 / SPREAD
        for _ in range(4):
            weight = self.camera.pixels / NOISE / np.maximum(depth, 2)
            rows = np.concatenate([across, across * t[:, None, None]], 2) * weight[:, None, None]
            right = (toward - np.einsum("nij,nj->ni", across, fall)) * weight[:, None]
            if error is not None:  # une position aberrante ne tord pas le vol
                trust = np.sqrt(np.minimum(1, 3 / np.maximum(np.linalg.norm(error, axis=1), 1e-9)))
                rows, right = rows * trust[:, None, None], right * trust[:, None]
            z = np.linalg.lstsq(np.r_[rows.reshape(-1, 6), np.diag(hold)], np.r_[right.ravel(), hold * AT], rcond=None)[0]
            start, speed = z[:3], z[3:]
            path = start + speed * t[:, None] + fall
            away = path - self.camera.place
            error = np.einsum("nij,nj->ni", across, away) * weight[:, None]
            depth = np.einsum("ni,ni->n", away, ray)
            if n > 5:
                fall = _fall(speed, t)
        size = np.linalg.norm(error, axis=1)
        x, y, z = path.T
        cost = np.minimum(size**2, 16).sum() + 40 * max(0, -z.min() - 0.2) + 60 * max(0, -z.min() - 0.3)
        cost += max(0, np.linalg.norm(speed) - 45) + 5 * max(0, z.max() - 10)
        out = np.maximum(0, np.maximum(-x - 0.3, x - 10.3)) + np.maximum(0, np.maximum(0.2 - y, y - 20.3))
        cost += 60 * min(out.max(), 3)
        flight = Flight(float(self.t[i]), float(self.t[j]), tuple(path[0]), tuple(path[-1]), float(np.median(size) * NOISE), n)
        self.memo[i, j] = cost, flight
        return self.memo[i, j]

    def corners(self, window: float = 0.16, bend: float = 60, gap: float = 0.5) -> list[list[int]]:
        """Images où la balle a pu toucher quelque chose, par morceau suivi sans trou.

        Au fond du terrain, un rebond ne plie presque pas la trajectoire : mieux vaut en proposer trop, `flights` trie.
        """
        t, xy, n = self.t, self.xy, len(self.t)
        turn = np.zeros(n)
        for k in range(n):
            low, high = np.searchsorted(t, [t[k] - window, t[k] + window + 1e-9])
            if k + 1 - low >= 3 and high - k >= 3:
                turn[k] = np.hypot(*(_slope(t[k:high], xy[k:high]) - _slope(t[low : k + 1], xy[low : k + 1])))
        out, first = [], 0
        for end in [*(np.flatnonzero(np.diff(t) > gap) + 1), n]:
            inside = [
                k for k in range(first + 1, end - 1)
                if (turn[k] > bend and turn[k] >= turn[max(first, k - 2) : k + 3].max()) or t[k + 1] - t[k] > 0.13 or t[k] - t[k - 1] > 0.13
            ]  # fmt: skip
            out.append([first, *inside, int(end) - 1])
            first = int(end)
        return out

    def flights(self) -> list[Flight]:
        """Les vols les plus vraisemblables : le moins de contacts possible, sans trahir les positions."""
        out = []
        for nodes in self.corners():
            if nodes[-1] - nodes[0] < 4:
                continue
            best, back = [0.0] + [np.inf] * (len(nodes) - 1), [0] * len(nodes)
            for y in range(1, len(nodes)):
                for x in range(y - 1, -1, -1):
                    i, j = nodes[x], nodes[y]
                    if x < y - 1 and self.t[j] - self.t[i] > LONGEST:
                        break
                    cost = best[x] + CUT + (self.solve(i, j)[0] if j - i >= 4 else 16.0 * (j - i))
                    if cost < best[y]:
                        best[y], back[y] = cost, x
            y, part = len(nodes) - 1, []
            while y > 0:
                if nodes[y] - nodes[back[y]] >= 4:
                    part.append(self.solve(nodes[back[y]], nodes[y])[1])
                y = back[y]
            out += part[::-1]
        return out


def _slope(t: np.ndarray, x: np.ndarray) -> np.ndarray:
    d = t - t.mean()
    return d @ (x - x.mean(0)) / (d @ d)


def _fall(speed: np.ndarray, t: np.ndarray, steps: int = 24) -> np.ndarray:
    """Écart à la ligne droite, avec la pesanteur et l'air qui freine."""
    grid = np.linspace(0, t[-1], steps)
    dt, now, off, out = grid[1], speed.copy(), np.zeros(3), np.zeros((steps, 3))
    for m in range(1, steps):
        pull = GRAVITY - DRAG * min(np.linalg.norm(now), 45) * now
        off = off + (now - speed) * dt + 0.5 * pull * dt * dt
        now = now + pull * dt
        out[m] = off
    return np.stack([np.interp(t, grid, out[:, k]) for k in range(3)], 1)


def flights(camera: Camera, path: list) -> list[Flight]:
    """Vols d'un passage suivi : [instant, x, y, vue]. Les positions devinées ne comptent pas."""
    seen = np.array([p[:3] for p in path if p[3]], float).reshape(-1, 3)
    return _Path(camera, seen).flights() if len(seen) >= 5 else []


def ending(found: list[Flight], camera: Camera, end: float) -> tuple[int, str] | None:
    """Côté qui perd le point (0 : proche, 1 : opposé) d'après le dernier passage du filet, et ce qui l'indique.

    « sol » : la balle a rebondi chez lui. « vitre » : elle y est arrivée sans rebond, c'est donc l'autre qui perd.
    « dehors » : perdue de vue en l'air, elle filait au-delà du fond, donc pareil. « vol » : perdue de vue avant.
    """
    away = lambda p: np.linalg.norm(np.subtract(p, camera.place)) > BLIND
    sure = [f for f in found if f.t0 < end and f.sound() and away(f.a) and away(f.b)]
    ends = sorted((t, p, f.lands()) for f in sure for t, p in ((f.t0, f.a), (f.t1, f.b)))
    sides = [(p, int(p[1] > 10), lands) for _, p, lands in ends if abs(p[1] - 10) > 1]  # au filet, le côté ne veut rien dire
    crossed = [there for here, there in zip(sides, sides[1:]) if here[1] != there[1]]
    if not crossed:
        return None
    (x, y, z), side, lands = crossed[-1]
    if z < LOW:
        return side, "sol"
    if not 1 <= y <= 19 or abs(x - 5) > 4.7:
        return 1 - side, "vitre"
    if lands > 20 if side else lands < 0:
        return 1 - side, "dehors"
    return side, "vol"


# --- Dans la base -----------------------------------------------------------------------------------


def waiting(c: sqlite3.Connection, video_id: int) -> list[float]:
    """Passages où la balle est suivie, mais pas encore ses vols."""
    return [r["start"] for r in c.execute("SELECT start FROM balls WHERE video_id = ? AND flights IS NULL ORDER BY start", [video_id])]


def work_out(video_id: int, tracks: Tracks, on_part=lambda part: None) -> None:
    """Calcule les vols qui manquent. Sans caméra convaincante, il n'y en a aucun."""
    with db() as c:
        video, todo = get_video(c, video_id), waiting(c, video_id)
    if not todo:
        return
    if video["camera"]:
        camera = Camera(np.array(json.loads(video["camera"])), tuple(video["content"]))
    else:
        camera = Camera.find(tracks, tuple(video["content"]))
    for i, start in enumerate(todo):
        with db() as c:
            row = c.execute("SELECT path FROM balls WHERE video_id = ? AND start = ?", [video_id, start]).fetchone()
        found = flights(camera, json.loads(row["path"])) if camera and row else []
        with db() as c:
            if camera and not i:
                c.execute("UPDATE videos SET camera = ? WHERE id = ?", [json.dumps(camera.q.tolist()), video_id])
            c.execute("UPDATE balls SET flights = ? WHERE video_id = ? AND start = ?", [json.dumps([f.to_list() for f in found]), video_id, start])
        on_part((i + 1) / len(todo))


def retry(c: sqlite3.Connection) -> list[int]:
    """Matchs où la balle est suivie, mais dont la caméra n'avait pas été trouvée : leurs vols sont à refaire."""
    lost = "SELECT id FROM videos WHERE camera IS NULL AND id IN (SELECT video_id FROM balls)"
    c.execute(f"UPDATE balls SET flights = NULL WHERE video_id IN ({lost})")
    return [r["id"] for r in c.execute(lost)]


def forget(c: sqlite3.Connection, video_id: int) -> None:
    """Le terrain a changé : la caméra et les vols sont à refaire."""
    c.execute("UPDATE videos SET camera = NULL WHERE id = ?", [video_id])
    c.execute("UPDATE balls SET flights = NULL WHERE video_id = ?", [video_id])


_read: dict[int, tuple] = {}  # par match : ce qui a été lu, ses vols, et la fin déjà trouvée de chaque extrait


def endings(c: sqlite3.Connection, video: dict, points: list[dict]) -> dict[int, tuple[int, str]]:
    """Pour chaque point où la balle le montre : l'équipe qui le perd, 0 ou 1, et ce qui l'indique."""
    if not video["camera"]:
        return {}
    rows = c.execute("SELECT flights FROM balls WHERE video_id = ? AND flights IS NOT NULL ORDER BY start", [video["id"]])
    source = video["camera"], tuple(video["content"]), [r["flights"] for r in rows]
    if video["id"] not in _read or _read[video["id"]][0] != source:  # demandé à chaque correction : ne refaire que ce qui a changé
        found = [Flight(*f) for row in source[2] for f in json.loads(row)]
        _read[video["id"]] = source, found, np.array([f.t0 for f in found]), {}
    _, found, starts, known = _read[video["id"]]
    camera, out = Camera(np.array(json.loads(video["camera"])), tuple(video["content"])), {}
    for p in points:
        span = p["start"], p["end"]
        if span not in known:
            first, last = np.searchsorted(starts, [p["start"] - 1.5 - LONGEST, p["end"]])
            known[span] = ending([f for f in found[first:last] if f.t1 > p["start"] - 1.5], camera, p["end"])
        if known[span]:
            side, how = known[span]
            out[p["id"]] = (p["near_team"] - 1 if side == 0 else 2 - p["near_team"], how)
    return out
