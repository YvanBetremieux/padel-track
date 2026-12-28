"""Suivi de la balle : ce qui est plus jaune que le fond et vient de bouger, trié par un petit réseau, puis relié."""

import json
import sqlite3
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from itertools import batched
from pathlib import Path

import numpy as np
from PIL import Image

from padel.video import Box, read_frames, to_rgb

WEIGHTS = Path(__file__).with_name("ball.npz")  # appris sur de vrais échanges, sans aucune image dedans
WIDTH, TICK = 1280, 0.04  # largeur d'image et temps entre deux images quand le réseau a appris
FPS = 30  # au-delà, une image sur deux suffit
REACH = 3  # images voisines regardées de chaque côté
BATCH, PATCH = 16, 20  # images par lot, demi-côté des vignettes jugées
MOST = 30  # candidats par image


def network():
    from torch import nn

    def block(a: int, b: int, stride: int) -> list:
        return [nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU()]

    return nn.Sequential(
        *block(12, 24, 1), *block(24, 32, 2), *block(32, 48, 2), *block(48, 64, 2),
        nn.AvgPool2d(3, 2), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, 3),
    )  # fmt: skip


class Ball:
    """Sorties du réseau : autre chose, balle en jeu, balle tenue en main."""

    def __init__(self, content: Box, device: str | None = None, weights: Path = WEIGHTS):
        import torch

        self.torch, self.content, self.note = torch, content, ""
        self.spent, self.count = Counter(), 0  # secondes de calcul par étape, et images lues
        self.scale = (content[2] - content[0]) / WIDTH
        self.size = WIDTH, round((content[3] - content[1]) / self.scale)
        with np.load(weights) as data:
            self.weights = {k: torch.from_numpy(data[k]) for k in data.files}
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        if device != "cpu":
            try:  # une puce graphique peut refuser un calcul, ou le faire de travers sans le dire
                if not np.allclose(self._load("cpu"), self._load(device), atol=0.05):
                    raise RuntimeError("résultat différent du processeur")
                return
            except Exception as error:  # noqa: BLE001 : mieux vaut un calcul lent que rien du tout
                self.note = f"{device} indisponible, calcul sur processeur ({type(error).__name__} : {str(error)[:200]})"
        self._load("cpu")

    def _load(self, device: str) -> np.ndarray:
        """Prépare le réseau, et rend ce qu'il voit sur une image d'essai : un point jaune qui avance."""
        self.device, self.net = device, network()
        missing = self.net.load_state_dict(self.weights, strict=False)
        if missing.unexpected_keys or any("num_batches" not in k for k in missing.missing_keys):
            raise ValueError("Le modèle de la balle ne correspond pas à cette version du logiciel.")
        self.net.eval().to(device)
        blank = np.full((BATCH + 2 * REACH, self.size[1], WIDTH, 3), (40, 90, 200), np.uint8)
        for i, image in enumerate(blank):
            image[200:206, 200 + 30 * i : 206 + 30 * i] = (220, 230, 60)
        self._background(blank)
        index, xy, score = self._candidates(blank)
        if not len(index):
            raise RuntimeError("résultat vide")
        return np.c_[index, xy, score]

    def _images(self, path: Path, start: float, end: float, fps: float) -> Iterator[tuple[float, np.ndarray]]:
        x1, y1, x2, y2 = self.content
        for t, frame in read_frames(path, start, end, fps):
            rgb = to_rgb(frame)[y1:y2, x1:x2]
            if (rgb.shape[1], rgb.shape[0]) != self.size:
                rgb = np.asarray(Image.fromarray(rgb).resize(self.size, Image.Resampling.BILINEAR))
            yield t, rgb

    def follow(
        self, path: Path, start: float, end: float, on_time: Callable[[float], None] = lambda t: None
    ) -> list[tuple[float, float, float, bool]]:
        """Instant, position (pixels de la vidéo) et « vue ou devinée entre deux images », là où la balle est suivie."""
        mark = time.perf_counter()
        # Le fond de l'image : ce qui ne bouge pas. La caméra est fixe.
        samples = [rgb for _, rgb in self._images(path, start, end, min(FPS, 50 / (end - start)))]
        if len(samples) < 3:
            return []
        self._background(np.stack(samples))
        del samples
        self._lap("fond", mark)
        times: list[float] = []
        found = [np.empty((0, 4))]
        for first, images in self._windows(self._images(path, start, end, FPS), times):
            mark = time.perf_counter()
            index, xy, score = self._candidates(images)
            found.append(np.c_[index + first, xy, score])
            self._lap("recherche", mark)
            on_time(times[-1])
        self.count += len(times)
        mark = time.perf_counter()
        rows, (left, top) = np.concatenate(found), self.content[:2]
        line = link(np.array(times), rows[:, 0].astype(int), rows[:, 1:3], rows[:, 3])
        self._lap("trajectoire", mark)
        return [
            (round(times[i], 3), round(x * self.scale + left, 1), round(y * self.scale + top, 1), seen)
            for i, x, y, seen in line
        ]

    def _lap(self, name: str, mark: float) -> None:
        self.spent[name] += time.perf_counter() - mark

    def _windows(self, images: Iterable, times: list[float]) -> Iterator[tuple[int, np.ndarray]]:
        """Lots d'images avec leurs voisines, et rang de la première jugée. Aux deux bouts, l'image est répétée."""
        kept: list[np.ndarray] = []
        judged = 0
        for group in batched(images, BATCH):
            times += [t for t, _ in group]
            new = [rgb for _, rgb in group]
            kept = (kept or [new[0]] * REACH) + new
            if len(kept) > 2 * REACH:
                yield judged, np.stack(kept)
                judged += len(kept) - 2 * REACH
                kept = kept[-2 * REACH :]
        if kept:
            yield judged, np.stack(kept + [kept[-1]] * REACH)

    def _blur(self, maps, sigma: float):
        """Flou gaussien. Une image par canal : quatre fois plus rapide sur processeur que l'une après l'autre."""
        torch, half, count = self.torch, round(4 * sigma), len(maps)
        x = torch.arange(-half, half + 1, dtype=torch.float32, device=self.device)
        k = torch.exp(-(x**2) / (2 * sigma**2))
        k = (k[:, None] * k / k.sum() ** 2).repeat(count, 1, 1, 1)
        functional = torch.nn.functional
        return functional.conv2d(functional.pad(maps[None], (half,) * 4, mode="reflect"), k, groups=count)[0]

    def _wide(self, maps):
        """Flou large, calculé sur une image quatre fois plus petite : le résultat est le même à l'œil et au calcul."""
        functional = self.torch.nn.functional
        small = self._blur(functional.avg_pool2d(maps[None], 4)[0], 1.2)
        return functional.interpolate(small[None], size=maps.shape[1:], mode="bilinear", align_corners=False)[0]

    def _background(self, samples: np.ndarray) -> None:
        self.still = np.partition(samples, len(samples) // 2, axis=0)[len(samples) // 2]
        level = yellow(self.still)
        change = np.stack([np.abs(yellow(image) - level) for image in samples])
        noise = np.partition(change, len(change) // 2, axis=0)[len(change) // 2]
        self.level = self._send(level)
        self.noise = self._blur(self._send(noise)[None], 2)

    def _send(self, array: np.ndarray):
        return self.torch.from_numpy(array.astype(np.float32)).to(self.device)

    def _candidates(self, window: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rang de l'image dans le lot, position, et avis du réseau (0 : une chance sur deux) pour chaque balle possible."""
        torch = self.torch
        with torch.no_grad():
            images = torch.from_numpy(window).to(self.device).float()
            red, green, blue = images.unbind(-1)
            extra = torch.minimum(red, green) - blue - self.level
            glow = ((self._blur(extra, 1.2) - self._wide(extra)) / (4 + 3 * self.noise)).cpu().numpy()
        k, y, x, fresh = peaks(glow)
        red, green, blue = window[k, y, x].astype(np.float32).T
        hue = np.minimum((green - blue) / 40, (green - red + 15) / 15)  # la peau est plus rouge
        worth = np.clip(fresh, 0, 6) + 3 * np.clip(hue, -1, 1)
        order = np.lexsort((-worth, k))
        place = np.arange(len(order)) - np.searchsorted(k[order], k[order])
        keep = np.sort(order[place < MOST])
        k, y, x = k[keep], y[keep], x[keep]
        score = self._judge(window, k, y, x)
        likely = score > np.log(0.12 / 0.88)
        return k[likely] - REACH, np.c_[x, y][likely].astype(float), score[likely]

    def _judge(self, window: np.ndarray, k: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        torch, count = self.torch, len(k)
        if not count:
            return np.empty(0)
        around = np.arange(-PATCH, PATCH)
        rows = np.clip(y[:, None] + around, 0, window.shape[1] - 1)[:, :, None]
        cols = np.clip(x[:, None] + around, 0, window.shape[2] - 1)[:, None, :]
        shots = [window[(k + step)[:, None, None], rows, cols] for step in (-2, 0, 2)]
        patches = np.concatenate([*shots, self.still[rows, cols]], -1).transpose(0, 3, 1, 2)
        if self.device != "cpu":  # une puce graphique prépare ses calculs pour chaque taille de lot : toujours les mêmes
            patches = np.concatenate([patches, np.zeros((-count % 128, *patches.shape[1:]), np.uint8)])
        with torch.no_grad():
            out = self.net(self._send(patches) / 127.5 - 1).cpu().double().numpy()[:count]
        return out[:, 1] - np.logaddexp(out[:, 0], out[:, 2])


def yellow(image: np.ndarray) -> np.ndarray:
    """Du rouge et du vert, sans bleu : fort pour la balle, négatif pour un terrain bleu."""
    return np.minimum(image[..., 0], image[..., 1]).astype(np.int16) - image[..., 2]


def peaks(glow: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pixels plus jaunes que leurs voisins, et que le même endroit juste avant et juste après."""
    edge = np.pad(glow, ((0, 0), (4, 4), (4, 4)), constant_values=-np.inf)

    def around(k: np.ndarray, y: np.ndarray, x: np.ndarray, half: int) -> np.ndarray:
        step = np.arange(4 - half, 5 + half)
        return edge[k[:, None, None], (y[:, None] + step)[:, :, None], (x[:, None] + step)[:, None, :]].max((1, 2))

    k, y, x = np.nonzero(glow[REACH:-REACH] > 0.7)
    k = k + REACH
    for half in (1, 4):  # d'abord les voisins immédiats, qui écartent presque tout
        top = glow[k, y, x] >= around(k, y, x, half)
        k, y, x = k[top], y[top], x[top]
    past = np.maximum(around(k - REACH, y, x, 3), around(k + REACH, y, x, 3))
    fresh = glow[k, y, x] - np.maximum(past, 0)
    new = fresh > 0.2
    return k[new], y[new], x[new], fresh[new]


GAP = 8  # images manquantes que l'on accepte de deviner
START, FAR = 2.2, 95.0  # prix d'une nouvelle trajectoire, et pixels par image au-delà desquels ce n'est plus la balle
SHORT = 5  # une trajectoire plus courte est un reflet


def link(t: np.ndarray, index: np.ndarray, xy: np.ndarray, score: np.ndarray) -> list[tuple[int, float, float, bool]]:
    """Suite de positions la plus crédible : bien notées, sans à-coups ni trous. Rend rang d'image, x, y, vue."""
    n, tick = len(index), t / TICK
    score = np.clip(score, -3, 3)
    value, speed, before = np.zeros(n), np.zeros((n, 2)), np.full(n, -1)
    linked = np.zeros(n, bool)  # suit la même balle que `before`, ou en commence une autre après elle
    best, best_at = 0.0, -1
    first = np.searchsorted(index, np.arange(len(t) + 1))
    for frame in range(len(t)):
        a, b = first[frame], first[frame + 1]
        if a == b:
            continue
        j = np.arange(first[np.searchsorted(tick, tick[frame] - GAP - 0.5)], a)
        for i in range(a, b):
            value[i], before[i] = best - START, best_at
            if len(j):
                gap = tick[frame] - tick[index[j]]
                move = (xy[i] - xy[j]) / gap[:, None]
                pace, jolt = np.hypot(*move.T), np.hypot(*(move - speed[j]).T)
                jolt = np.where(linked[j], jolt, np.minimum(jolt, 10))
                cost = 0.25 * np.maximum(gap - 1, 0) + 6 * (pace > FAR) + np.minimum(jolt / 22, 2.2) + 0.6 * np.minimum(pace / FAR, 1)
                k = int((value[j] - cost).argmax())
                if value[j[k]] - cost[k] > value[i]:
                    value[i], before[i], linked[i], speed[i] = value[j[k]] - cost[k], j[k], True, move[k]
            value[i] += score[i]
        top = a + int(value[a:b].argmax())
        if value[top] > best:
            best, best_at = float(value[top]), top
    runs: list[list[int]] = [[]]
    i = best_at
    while i >= 0:
        runs[-1].append(i)
        if not linked[i]:
            runs.append([])
        i = before[i]
    out = []
    for run in reversed(runs):
        if len(run) < SHORT:
            continue
        run = run[::-1]
        frames = np.arange(index[run[0]], index[run[-1]] + 1)
        x, y = (np.interp(t[frames], t[index[run]], xy[run, axis]) for axis in (0, 1))
        out += zip(frames.tolist(), x.tolist(), y.tolist(), np.isin(frames, index[run]).tolist())
    return out


AROUND = 1.5  # secondes cherchées en plus de chaque côté d'un point : on peut l'allonger un peu sans tout refaire


def followed(c: sqlite3.Connection, video_id: int, start: float = 0, end: float = 1e9) -> list[list]:
    """Positions connues de la balle : [instant, x, y, vue]."""
    rows = c.execute(
        "SELECT path FROM balls WHERE video_id = ? AND end > ? AND start < ? ORDER BY start", [video_id, start, end]
    )
    return [p for r in rows for p in json.loads(r["path"]) if start <= p[0] < end]


def runs(path: list[list], pause: float = 0.3) -> list[list[float]]:
    """Début et fin de chaque moment où la balle est suivie."""
    out: list[list[float]] = []
    for t, *_ in path:
        if out and t - out[-1][1] <= pause:
            out[-1][1] = t
        else:
            out.append([t, t])
    return out


def missing(c: sqlite3.Connection, video_id: int, points: list[dict], length: float) -> list[tuple[float, float]]:
    """Passage à lire pour chaque point où la balle n'a pas encore été cherchée d'un bout à l'autre."""
    known = [tuple(r) for r in c.execute("SELECT start, end FROM balls WHERE video_id = ? ORDER BY start", [video_id])]
    out = []
    for p in points:
        start, end = max(0.0, p["start"]), min(p["end"], length)
        at = start
        for a, b in known:
            if a <= at + 0.1:
                at = max(at, b)
        if end - start < 0.2 or at >= end - 0.1:
            continue
        # Les bords s'arrêtent à ce qui est déjà connu pour les points voisins.
        low = max([start - AROUND, 0.0, *(b for _, b in known if b <= start)])
        high = min([end + AROUND, length, *(a for a, _ in known if a >= end)])
        out.append((round(low, 3), round(high, 3)))
    return out


PIECE = 30.0  # secondes lues d'un coup entre les points : une pause ne fait pas perdre plus que ça


def between(c: sqlite3.Connection, video_id: int, start: float, end: float) -> list[tuple[float, float]]:
    """Tout ce qui n'a pas encore été regardé dans [start, end], par petits morceaux."""
    out, at = [], start
    known = c.execute("SELECT start, end FROM balls WHERE video_id = ? AND end > ? AND start < ? ORDER BY start", [video_id, start, end])
    for a, b in [*map(tuple, known), (end, end)]:
        if a - at > 0.5:
            cuts = np.linspace(at, a, int(np.ceil((a - at) / PIECE)) + 1).round(3).tolist()
            out += zip(cuts, cuts[1:])
        at = max(at, b)
    return out


def todo(c: sqlite3.Connection, video: dict, points: list[dict], span: tuple[float, float] | None) -> tuple[list, list]:
    """Passages à lire : ceux des points, puis tout le reste de la partie analysée, pauses comprises."""
    return missing(c, video["id"], points, video["info"]["duration"]), between(c, video["id"], *span) if span else []


def length(spans: list[tuple[float, float]], rest: list[tuple[float, float]]) -> float:
    """Secondes de vidéo qui restent à lire. Les points sont aussi dans le reste, sauf hors de la partie analysée."""
    return max(sum(b - a for a, b in spans), sum(b - a for a, b in rest))


def keep(c: sqlite3.Connection, video_id: int, start: float, end: float, path: list[tuple]) -> None:
    """Enregistre un passage. Ce qu'on en savait déjà est remplacé."""
    old = c.execute("SELECT * FROM balls WHERE video_id = ? AND end > ? AND start < ?", [video_id, start, end]).fetchall()
    rows = [(start, end, [[t, x, y, int(seen)] for t, x, y, seen in path])]
    for r in old:
        for a, b in ((r["start"], start), (end, r["end"])):
            if b - a > 0.1:
                rows.append((a, b, [p for p in json.loads(r["path"]) if a <= p[0] < b]))
        c.execute("DELETE FROM balls WHERE video_id = ? AND start = ?", [video_id, r["start"]])
    c.executemany("INSERT INTO balls (video_id, start, end, path) VALUES (?, ?, ?, ?)", [(video_id, a, b, json.dumps(p)) for a, b, p in rows])
