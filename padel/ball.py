"""Suivi de la balle : un réseau la cherche dans l'image entière, puis ce qu'il a vu est relié en trajectoires."""

import json
import sqlite3
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from itertools import batched
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter

from padel.video import Box, read_frames, to_rgb

WEIGHTS = Path(__file__).with_name("ball.npz")  # appris sur de vrais échanges, sans aucune image dedans
MODEL = 2  # à augmenter avec chaque nouveau réseau : ce qui a été suivi avec l'ancien est alors refait
WIDTH, TICK = 1280, 0.04  # largeur d'image et temps entre deux images quand le réseau a appris
FPS = 30  # au-delà, une image sur deux suffit
REACH = 2  # il voit l'image, celle d'avant et celle d'après, à cette distance
BATCH, CELL = 8, 4  # images par lot, pixels par case de sa réponse
MOST = 12  # candidats par image
LEAST, KEPT, FAINT = -3.0, -1.5, -0.9  # notes les plus basses : regardées, gardées pour plus tard, reliées
SURER = 2.2  # il a appris à être trop prudent : ses notes sont trop proches de zéro


def network():
    import torch
    from torch import nn

    def block(a: int, b: int, stride: int = 1) -> nn.Module:
        return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU())

    class Net(nn.Module):
        """Quatre étages, chacun deux fois plus petit, puis deux remontées. Rend une note par case, et où dans la case."""

        def __init__(self, a: int = 24, b: int = 40, c: int = 64, d: int = 96):
            super().__init__()
            self.e1, self.e2 = nn.Sequential(block(12, a, 2), block(a, a)), nn.Sequential(block(a, b, 2), block(b, b))
            self.e3, self.e4 = nn.Sequential(block(b, c, 2), block(c, c)), nn.Sequential(block(c, d, 2), block(d, d), block(d, d))
            self.u3, self.f3, self.u2, self.f2 = nn.Conv2d(d, c, 1), block(c, c), nn.Conv2d(c, b, 1), block(b, b)
            self.out = nn.Conv2d(b, 3, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            def up(small: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
                return nn.functional.interpolate(small, size=like.shape[-2:], mode="nearest")

            fine = self.e2(self.e1(x))
            middle = self.e3(fine)
            middle = self.f3(middle + up(self.u3(self.e4(middle)), middle))
            return self.out(self.f2(fine + up(self.u2(middle), fine)))

    return Net()


class Ball:
    def __init__(self, content: Box, device: str | None = None, weights: Path = WEIGHTS):
        import torch

        self.torch, self.content, self.note = torch, content, ""
        self.spent, self.count = Counter(), 0  # secondes de calcul par étape, et images lues
        self.scale = (content[2] - content[0]) / WIDTH
        self.size = WIDTH, round((content[3] - content[1]) / self.scale)
        with np.load(weights) as data:
            self.weights = {k: torch.from_numpy(data[k].astype(np.float32)) for k in data.files}
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        if device != "cpu":  # une puce graphique peut refuser un calcul, ou le faire de travers sans le dire
            right = self._load("cpu", torch.float32)
            for kind in (torch.float16, torch.float32):  # le premier va plus vite
                try:
                    if np.allclose(right, self._load(device, kind), atol=0.2):
                        self.note = ""
                        return
                    self.note = f"{device} indisponible, calcul sur processeur (résultat différent)"
                except Exception as error:  # noqa: BLE001 : mieux vaut un calcul lent que rien du tout
                    self.note = f"{device} indisponible, calcul sur processeur ({type(error).__name__} : {str(error)[:200]})"
        self._load("cpu", torch.float32)

    def _load(self, device: str, kind) -> np.ndarray:
        """Prépare le réseau, et rend ses notes sur quelques images d'essai : un point jaune qui avance."""
        self.device, self.kind, self.net = device, kind, network()
        missing = self.net.load_state_dict(self.weights, strict=False)
        if missing.unexpected_keys or any("num_batches" not in k for k in missing.missing_keys):
            raise ValueError("Le modèle de la balle ne correspond pas à cette version du logiciel.")
        self.net.eval().to(device, kind, memory_format=self.torch.channels_last)
        self.still = np.full((self.size[1], WIDTH, 3), (40, 90, 200), np.uint8)
        window = np.stack([self.still] * (2 + 2 * REACH))
        for i, image in enumerate(window):
            image[200:210, 200 + 30 * i : 210 + 30 * i] = (220, 230, 60)
        return self._look(window)[:, 0]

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
        """Instant, position (pixels de la vidéo) et « vue ou devinée entre deux images », là où la balle est suivie.

        `spots` garde aussi tout ce qui pouvait être la balle : mieux relier ne demandera pas de relire la vidéo.
        """
        self.spots = np.empty((0, 4), "f4")  # instant, x, y, note
        mark = time.perf_counter()
        # Le fond de l'image : ce qui ne bouge pas. La caméra est fixe.
        samples = np.stack([rgb for _, rgb in self._images(path, start, end, min(FPS, 50 / (end - start)))] or [self.still])
        if len(samples) < 3:
            return []
        self.still = np.partition(samples, len(samples) // 2, axis=0)[len(samples) // 2]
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
        t = np.array(times)
        rows = rows[~resting(t, rows[:, 0].astype(int), rows[:, 1:3])]
        kept, rows = rows[rows[:, 3] > KEPT], rows[rows[:, 3] > FAINT]
        spots = np.c_[t[kept[:, 0].astype(int)], kept[:, 1:3] * self.scale + (left, top), kept[:, 3]]
        self.spots = np.c_[spots[:, :1].round(3), spots[:, 1:].round(1)].astype("f4")
        line = link(t, rows[:, 0].astype(int), rows[:, 1:3], rows[:, 3] * SURER)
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

    def _look(self, window: np.ndarray) -> np.ndarray:
        """Réponse du réseau pour chaque image du lot qui a ses deux voisines : note, et place fine dans la case."""
        torch = self.torch
        with torch.inference_mode():
            images = torch.from_numpy(window).to(self.device).permute(0, 3, 1, 2)
            still = torch.from_numpy(self.still).to(self.device).permute(2, 0, 1)[None].expand(len(images) - 2 * REACH, -1, -1, -1)
            around = [images[: -2 * REACH], images[REACH:-REACH], images[2 * REACH :], still]
            x = torch.cat(around, 1).to(self.kind, memory_format=torch.channels_last) / 127.5 - 1
            return self.net(x).float().cpu().numpy()

    def _candidates(self, window: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rang de l'image dans le lot, position, et note du réseau pour chaque balle possible."""
        note, right, down = self._look(window).transpose(1, 0, 2, 3)
        k, y, x = peaks(note)
        place = np.c_[x + 0.5 + right[k, y, x], y + 0.5 + down[k, y, x]] * CELL
        return k, place, note[k, y, x]


def peaks(note: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Meilleures cases de chaque image, plus fortes que leurs voisines."""
    k, y, x = np.nonzero((note > LEAST) & (note == maximum_filter(note, (1, 5, 5), mode="constant", cval=-np.inf)))
    order = np.lexsort((-note[k, y, x], k))
    keep = np.sort(order[np.arange(len(order)) - np.searchsorted(k[order], k[order]) < MOST])
    return k[keep], y[keep], x[keep]


STAY, NEAR, MOSTLY = 0.48, 2.5, 0.7  # secondes, pixels, et part de ce temps où quelque chose est au même endroit


def resting(t: np.ndarray, index: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Ce qui ne bouge pas, avant comme après : une balle posée au sol, une lumière. En vol, une balle ne s'arrête jamais."""
    if len(t) < 2 or not len(index):
        return np.zeros(len(index), bool)
    reach = max(1, round(STAY / float(np.median(np.diff(t)))))
    rank = np.arange(len(index)) - np.searchsorted(index, index)
    spots = np.full((len(t), rank.max() + 1, 2), np.nan)
    spots[index, rank] = xy
    counts = []
    for way in (-1, 1):  # avant, après
        same, most = np.ones(spots.shape[:2]), np.ones(len(t))
        for step in range(1, reach + 1):
            here, there = (spots[step:], spots[:-step]) if way < 0 else (spots[:-step], spots[step:])
            with np.errstate(invalid="ignore"):
                close = (np.hypot(*np.moveaxis(here[:, :, None] - there[:, None], -1, 0)) < NEAR).any(2)
            rows = slice(step, None) if way < 0 else slice(None, -step)
            same[rows] += close
            most[rows] += 1
        counts.append(same / most[:, None] >= MOSTLY)
    return (counts[0] & counts[1])[index, rank] & (len(t) > reach)


GAP = 8  # images manquantes que l'on accepte de deviner
START, FAR = 2.2, 150.0  # prix d'une nouvelle trajectoire, et pixels par image au-delà desquels ce n'est plus la balle
SWERVE, EASE = 22.0, 0.6  # changement de vitesse accepté, en pixels par image, et part de la vitesse en plus : de près, tout va plus vite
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
                cost = 0.25 * np.maximum(gap - 1, 0) + 6 * (pace > FAR) + np.minimum(jolt / (SWERVE + EASE * pace), 2.2) + 0.6 * np.minimum(pace / FAR, 1)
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


def done(c: sqlite3.Connection, video_id: int) -> list[tuple[float, float]]:
    """Passages déjà regardés par le réseau actuel."""
    return [tuple(r) for r in c.execute("SELECT start, end FROM balls WHERE video_id = ? AND model = ? ORDER BY start", [video_id, MODEL])]


def missing(c: sqlite3.Connection, video_id: int, points: list[dict], length: float) -> list[tuple[float, float]]:
    """Passage à lire pour chaque point où la balle n'a pas encore été cherchée d'un bout à l'autre."""
    known = done(c, video_id)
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
    known = [(a, b) for a, b in done(c, video_id) if b > start and a < end]
    for a, b in [*known, (end, end)]:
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


def twins(c: sqlite3.Connection, video_id: int) -> list[int]:
    """Ce match, et ceux qui montrent les mêmes images et où la balle a été suivie par un ancien réseau : inutile de tout relire."""
    return [video_id] + [r["id"] for r in c.execute(
        "SELECT DISTINCT o.id FROM videos v JOIN videos o ON o.path = v.path AND o.content = v.content AND o.id != v.id AND o.ball"
        " JOIN balls b ON b.video_id = o.id AND b.model < ? WHERE v.id = ?", [MODEL, video_id])]  # fmt: skip


def keep(c: sqlite3.Connection, video_id: int, start: float, end: float, path: list[tuple], spots: np.ndarray | None = None) -> None:
    """Enregistre un passage. Ce qu'on en savait déjà est remplacé."""
    new = [[t, x, y, int(seen)] for t, x, y, seen in path]
    for video in twins(c, video_id):
        old = c.execute("SELECT * FROM balls WHERE video_id = ? AND end > ? AND start < ?", [video, start, end]).fetchall()
        rows = [(start, end, new, MODEL, pack(spots))]
        for r in old:
            for a, b in ((r["start"], start), (end, r["end"])):
                if b - a > 0.1:
                    held = unpack(r["spots"])
                    rows.append((a, b, [p for p in json.loads(r["path"]) if a <= p[0] < b], r["model"], pack(held[(held[:, 0] >= a) & (held[:, 0] < b)])))
            c.execute("DELETE FROM balls WHERE video_id = ? AND start = ?", [video, r["start"]])
        c.executemany(
            "INSERT INTO balls (video_id, start, end, path, model, spots) VALUES (?, ?, ?, ?, ?, ?)",
            [(video, a, b, json.dumps(p), model, held) for a, b, p, model, held in rows],
        )


def pack(spots: np.ndarray | None) -> bytes | None:
    return None if spots is None or not len(spots) else zlib.compress(np.asarray(spots, "<f4").T.tobytes())


def unpack(held: bytes | None) -> np.ndarray:
    return np.frombuffer(zlib.decompress(held), "<f4").reshape(4, -1).T if held else np.empty((0, 4), "f4")
