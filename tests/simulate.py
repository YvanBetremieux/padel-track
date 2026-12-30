"""Match simulé pour les tests : caméra grand angle derrière la vitre, 4 joueurs, passants, son des frappes.

    uv run python tests/simulate.py videos/simulation.mp4

Sert à vérifier la chaîne avec une vérité connue. Ne dit rien de la qualité sur une vraie vidéo.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw

SHIRTS = {1: (28, 30, 36), 2: (52, 40, 60), 3: (200, 40, 45), 4: (60, 120, 215)}
SKIN, SHORTS = (205, 160, 130), (25, 25, 30)


@dataclass
class Camera:
    width: int = 1920
    height: int = 864
    bars: tuple[int, int] = (96, 0)  # bandes noires à gauche et à droite, en haut et en bas
    position: tuple[float, float, float] = (5.2, -1.2, 3.1)
    pitch: float = np.radians(20)
    focal: float = 0.7  # par rapport à la demi-diagonale
    k: float = -0.28

    @property
    def content(self):
        return self.bars[0], self.bars[1], self.width - self.bars[0], self.height - self.bars[1]

    def project(self, points) -> np.ndarray:
        p = np.asarray(points, float).reshape(-1, 3) - self.position
        c, s = np.cos(self.pitch), np.sin(self.pitch)
        depth = p[:, 1] * c - p[:, 2] * s
        down = -p[:, 2] * c - p[:, 1] * s
        x1, y1, x2, y2 = self.content
        radius = np.hypot(x2 - x1, y2 - y1) / 2
        with np.errstate(all="ignore"):
            u = np.c_[p[:, 0], down] / np.where(depth > 0.15, depth, np.nan)[:, None] * self.focal
            u *= 2 / (1 + np.sqrt(1 - 4 * self.k * (u**2).sum(1, keepdims=True)))
        return u * radius + [(x1 + x2) / 2, (y1 + y2) / 2]


@dataclass
class Match:
    duration: float = 100
    rallies: list = field(default_factory=lambda: [(6, 15), (24, 31), (41, 54), (66, 74), (83, 93)])
    side_change: float = 58  # les équipes échangent leurs côtés
    seed: int = 1
    fps: int = 25

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        step = 1 / self.fps
        self.t = np.arange(0, self.duration, step)
        home = {1: (2.6, 3.5), 2: (7.4, 3.5), 3: (7.4, 16.5), 4: (2.6, 16.5)}
        self.pos = {}
        for player, spot in home.items():
            p, goal, until, speed = np.array(spot, float), np.array(spot, float), 0.0, 1.0
            path = []
            for t in self.t:
                hx, hy = spot if t < self.side_change else (10 - spot[0], 20 - spot[1])
                playing = any(a <= t < b for a, b in self.rallies)
                if t >= until or (self.side_change <= t < self.side_change + step):
                    if playing:
                        goal = np.array([hx + rng.uniform(-1.7, 1.7), hy + rng.uniform(-2.3, 2.3)])
                        speed, until = rng.uniform(2.2, 4.2), t + rng.uniform(0.5, 1.1)
                    else:
                        goal = np.array([hx + rng.uniform(-0.6, 0.6), hy + rng.uniform(-0.6, 0.6)])
                        speed, until = rng.uniform(0.3, 0.9), t + rng.uniform(1.5, 3)
                if self.side_change <= t < self.rallies[3][0] - 1:
                    goal, speed = np.array([hx, hy]), 3.0
                gap = goal - p
                far = np.hypot(*gap)
                p = p + gap * min(1, speed * step / max(far, 1e-9))
                path.append(p)
            self.pos[player] = np.array(path)
        self.hits = np.sort(np.concatenate([np.arange(a + 0.2, b, 1.15) + rng.uniform(-0.15, 0.15) for a, b in self.rallies]))

    def near_team(self, t: float) -> int:
        return 1 if t < self.side_change else 2


def unhurried(seed: int = 1) -> Match:
    """Même match, mais avec une vraie pause autour du changement de côté."""
    return Match(duration=108, rallies=[(6, 15), (24, 31), (41, 54), (75, 83), (91, 99)], side_change=62, seed=seed)


class Realistic(Match):
    """Match avec de vraies mises en jeu, pour mesurer si les points sont gardés en entier.

    Entre deux points on marche, puis tout le monde attend presque immobile. Le serveur sert du fond et monte
    souvent au filet. Les lobs ralentissent le jeu au milieu d'un échange. À la fin, la balle sort ou meurt
    pendant que les joueurs regardent. `rallies` va de l'engagement à la balle morte.

    `rules` : le même joueur sert tout un jeu, en changeant de côté à chaque point, et rate des premières balles.
    """

    def __init__(
        self, duration: float = 600, seed: int = 1, neighbours: float = 0, lively: float = 0, rules: bool = False
    ):
        self.duration, self.seed, self.fps, self.side_change = duration, seed, 25, np.inf
        rng = np.random.default_rng(seed)
        self.t = np.arange(0, duration, 1 / self.fps)
        goals = {n: [] for n in range(1, 5)}  # (instant, but, vitesse)
        home = {1: (2.6, 3.0), 2: (7.4, 3.0), 3: (7.4, 17.0), 4: (2.6, 17.0)}
        depth = {1: 1, 2: 1, 3: -1, 4: -1}
        self.rallies, hits, t = [], [], 3.0
        self.faults, game, left, right = [], -1, 0, True
        while True:
            # Marche, ramassage de balle, retour en place.
            walk = rng.uniform(4, 12)
            for n in goals:
                for at in np.arange(t, t + walk * 0.7, 2.5):
                    goals[n].append((at, np.array(home[n]) + rng.uniform(-2.2, 2.2, 2), rng.uniform(0.6, 1.4)))
            if rules and not left:
                game, left, right = game + 1, int(rng.integers(4, 9)), True
            server = (1, 3, 2, 4)[game % 4] if rules else int(rng.integers(1, 5))
            mate = {1: 2, 2: 1, 3: 4, 4: 3}[server]
            for n in goals:
                y = 2.6 if n == server or n not in (server, mate) else 7.2
                spot = np.array([home[n][0] + rng.uniform(-0.6, 0.6), y if depth[n] > 0 else 20 - y])
                if rules and n == server:
                    spot[0] = 5 + (1.4 if right else -1.4) * depth[n] + rng.uniform(-0.2, 0.2)
                    ready = spot
                goals[n].append((t + walk * 0.7, spot, rng.uniform(1.0, 1.6)))
            serve = t + walk + rng.choice([2, 3, 5] if rules else [0.6, 2, 4])
            if rules:
                left, right = left - 1, not right
                if rng.random() < 0.25:  # première balle ratée : il monte, revient, et ressert du même endroit
                    hits.append(serve)
                    self.faults.append(serve)
                    goals[server].append((serve + 0.3, np.array([home[server][0], 10 - depth[server] * 4.0]), 2.5))
                    goals[server].append((serve + 1.5, ready, 1.8))
                    serve += rng.uniform(8, 12)
            # Échange.
            count = int(rng.choice([1, 2, 4, 7, 11, 16], p=[0.08, 0.12, 0.2, 0.25, 0.2, 0.15]))
            hit, last = serve, serve
            if rng.random() < 0.7:
                goals[server].append((serve + 0.3, np.array([home[server][0], 10 - depth[server] * 3.0]), rng.uniform(2.2, 3.5)))
            for k in range(count):
                hits.append(hit)
                last = hit
                lob = rng.random() < 0.2
                gap = rng.uniform(2.2, 3.2) if lob else rng.uniform(0.9, 1.5)
                side = (server in (1, 2)) == (k % 2 == 1)  # équipe qui jouera la balle suivante : proche ?
                hitter = int(rng.choice([1, 2] if side else [3, 4]))
                for n in goals:
                    here = goals[n][-1][1]
                    reach = rng.uniform(1.0, 3.2) if n == hitter else rng.uniform(0, 1.2)
                    angle = rng.uniform(0, 2 * np.pi)
                    spot = here + reach * np.array([np.cos(angle), np.sin(angle)])
                    low, high = (0.8, 8.8) if depth[n] > 0 else (11.2, 19.2)
                    spot = np.array([np.clip(spot[0], 0.7, 9.3), np.clip(spot[1], low, high)])
                    pace = rng.uniform(1.0, 1.8) if lob else rng.uniform(2.0, 4.0)
                    if k < count - 1 or (n == hitter and rng.random() < 0.5):
                        goals[n].append((hit + rng.uniform(0.2, 0.5), spot, pace))
                hit += gap
            dead = last + rng.uniform(1.0, 2.4)
            if dead + 8 > duration:
                break
            self.rallies.append((serve - 0.4, dead))
            t = dead + rng.uniform(0.5, 2)
            if lively and rng.random() < lively:
                t = self._fetch(rng, goals, hits, t)
        hits = [h for h in hits if h < (self.rallies[-1][1] if self.rallies else 0)]
        others = rng.uniform(0, duration, rng.poisson(neighbours * duration))  # frappes des terrains voisins
        self.hits = np.sort(np.r_[hits, others])
        self.pos = {}
        for n, spots in goals.items():
            spots.sort(key=lambda g: g[0])
            p, path, k, goal, speed = np.array(home[n], float), [], 0, np.array(home[n], float), 1.0
            for now in self.t:
                while k < len(spots) and spots[k][0] <= now:
                    goal, speed, k = spots[k][1], spots[k][2], k + 1
                gap = goal - p
                p = p + gap * min(1, speed / self.fps / max(np.hypot(*gap), 1e-9))
                path.append(p + 0.05 * np.sin([now * 1.7 + n, now * 1.3 + 2 * n]))
            self.pos[n] = np.array(path)


    def _fetch(self, rng, goals, hits, t: float) -> float:
        """Pause animée : on court chercher une balle, on la renvoie, les autres bougent. Rend la fin de l'agitation."""
        t += rng.uniform(1, 5)
        runners = rng.permutation([1, 2, 3, 4])[: rng.integers(1, 4)]
        for step in range(rng.integers(2, 5)):
            for n in goals:
                near = goals[n][-1][1][1] < 10
                spot = np.array([rng.uniform(0.7, 9.3), rng.uniform(0.8, 9.2) if near else rng.uniform(10.8, 19.2)])
                goals[n].append((t, spot, rng.uniform(1.8, 3.2) if n in runners else rng.uniform(0.6, 1.4)))
            if rng.random() < 0.6:  # la balle est renvoyée, ou rebondit
                hits.append(t + rng.uniform(0.3, 2))
            t += rng.uniform(1.2, 3)
        return t + rng.uniform(3, 7)


def _person(draw, cam, x, y, shirt, phase, moving):
    scale = np.diff(cam.project([(x - 0.5, y, 0.9), (x + 0.5, y, 0.9)])[:, 0])[0]
    if not np.isfinite(scale):
        return
    swing = 0.22 * np.sin(phase) if moving else 0.08

    def at(dx, z):
        return tuple(cam.project([(x + dx, y, z)])[0])

    def limb(points, width, color):
        pts = [at(*p) for p in points]
        if not np.isfinite(pts).all():
            return
        w = max(1, int(width * scale))
        draw.line(pts, fill=color, width=w, joint="curve")
        for px, py in pts:
            draw.ellipse([px - w / 2, py - w / 2, px + w / 2, py + w / 2], fill=color)

    for s in (-1, 1):
        limb([(s * 0.1, 0.88), (s * (0.13 + swing), 0.48), (s * (0.12 + swing), 0.08)], 0.12, SKIN)
        limb([(s * 0.1, 0.9), (s * (0.12 + swing * 0.8), 0.6)], 0.17, SHORTS)
        limb([(s * (0.12 + swing), 0.05), (s * (0.2 + swing), 0.04)], 0.09, (235, 235, 235))
        limb([(s * 0.2, 1.42), (s * 0.34, 1.15), (s * (0.3 + swing), 0.95)], 0.09, SKIN)
        limb([(s * 0.2, 1.42), (s * 0.29, 1.25)], 0.12, shirt)
    limb([(0, 0.98), (0, 1.36)], 0.36, shirt)
    limb([(0, 1.5), (0, 1.6)], 0.1, SKIN)
    limb([(0, 1.66), (0, 1.68)], 0.2, SKIN)
    limb([(-0.02, 1.75), (0.02, 1.75)], 0.17, (50, 35, 25))


def frame(cam: Camera, match: Match, i: int) -> np.ndarray:
    t = match.t[i]
    image = Image.new("RGB", (cam.width, cam.height), (62, 66, 74))
    draw = ImageDraw.Draw(image)

    def area(corners, color):
        ring = np.concatenate([np.linspace(a, b, 30) for a, b in zip(corners, [*corners[1:], corners[0]])])
        pts = cam.project(ring)
        pts = pts[np.isfinite(pts).all(1)]
        if len(pts) > 2:
            draw.polygon([tuple(p) for p in pts], fill=color)

    def line(a, b, color, width):
        pts = cam.project(np.linspace(a, b, 60))
        pts = pts[np.isfinite(pts).all(1)]
        draw.line([tuple(p) for p in pts], fill=color, width=width)

    area([(-14, -2, 0), (24, -2, 0), (24, 32, 0), (-14, 32, 0)], (96, 98, 102))
    for dx in (-12, 12):
        area([(dx, 0, 0), (dx + 10, 0, 0), (dx + 10, 20, 0), (dx, 20, 0)], (30, 84, 150))
    area([(0, -0.3, 0), (10, -0.3, 0), (10, 20, 0), (0, 20, 0)], (28, 92, 178))
    for a, b in [((0, 3.05, 0), (10, 3.05, 0)), ((0, 16.95, 0), (10, 16.95, 0)), ((5, 3.05, 0), (5, 16.95, 0))]:
        line(a, b, (240, 240, 240), 3)
    # Passants derrière la vitre du fond, et un joueur du terrain voisin.
    _person(draw, cam, (t * 0.7) % 14 - 2, 22.5, (120, 160, 90), t * 6, True)
    _person(draw, cam, 15 + np.sin(t), 12, (230, 230, 230), t * 7, True)
    for z in (0.03, 3):
        line((0, 20, z), (10, 20, z), (25, 25, 28), 3)
    for x in np.linspace(0, 10, 6):
        line((x, 20, 0), (x, 20, 3), (25, 25, 28), 2)
    for y in (4, 8, 12, 16, 20):
        for x in (0, 10):
            line((x, y, 0), (x, y, 3), (25, 25, 28), 2)
    playing = any(a <= t < b for a, b in match.rallies)
    order = sorted(match.pos, key=lambda n: -match.pos[n][i][1])
    net_done = False
    for n in [*order, None]:
        if not net_done and (n is None or match.pos[n][i][1] < 10):
            for z in np.linspace(0.05, 0.85, 9):
                line((0, 10, z), (10, 10, z), (40, 44, 52), 1)
            line((0, 10, 0.9), (10, 10, 0.9), (245, 245, 245), 4)
            net_done = True
        if n is not None:
            x, y = match.pos[n][i]
            _person(draw, cam, x, y, SHIRTS[n], t * (11 if playing else 5) + n, True)
    draw.rectangle([cam.bars[0] + 16, cam.bars[1] + 14, cam.bars[0] + 210, cam.bars[1] + 62], fill=(15, 15, 18))
    draw.text((cam.bars[0] + 26, cam.bars[1] + 20), "TEAM A  0\nTEAM B  0", fill=(255, 255, 255))
    pixels = np.asarray(image).astype(np.int16)
    pixels = pixels + np.random.default_rng(i).normal(0, 3, pixels.shape[:2])[..., None].astype(np.int16)
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)
    x1, y1, x2, y2 = cam.content
    framed = np.zeros_like(pixels)
    framed[y1:y2, x1:x2] = pixels[y1:y2, x1:x2]
    return framed


def _jpeg(args):
    import io

    buffer = io.BytesIO()
    Image.fromarray(frame(*args)).save(buffer, "JPEG", quality=93)
    return buffer.getvalue()


def write(path: Path, match: Match, cam: Camera | None = None, sound: bool = True, every: int = 1) -> None:
    import io

    cam = cam or Camera()
    path.parent.mkdir(parents=True, exist_ok=True)
    ticks = Fraction(1, 90_000)
    jitter = np.random.default_rng(3).uniform(-0.3, 0.3, len(match.t)) / match.fps
    with av.open(str(path), "w") as out, ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:  # « fork » se bloque parfois quand av a ses propres fils
        video = out.add_stream("libx264", rate=match.fps, options={"preset": "veryfast", "crf": "20"})
        context = video.codec_context
        context.width, context.height, context.pix_fmt, context.time_base = cam.width, cam.height, "yuv420p", ticks
        audio = out.add_stream("aac", rate=16_000, layout="mono") if sound else None
        index = range(0, len(match.t), every)
        for i, data in zip(index, pool.map(_jpeg, [(cam, match, i) for i in index], chunksize=8)):
            image = av.VideoFrame.from_image(Image.open(io.BytesIO(data)))
            image.pts, image.time_base = round(max(0, match.t[i] + (jitter[i] if i else 0)) / ticks), ticks
            out.mux(video.encode(image))
        out.mux(video.encode(None))
        if audio:
            rate = 16_000
            rng = np.random.default_rng(2)
            wave = rng.normal(0, 0.01, int(match.duration * rate))
            for hit in match.hits:
                at = int(hit * rate)
                burst = rng.normal(0, 0.5, 900) * np.exp(-np.arange(900) / 180)
                wave[at : at + 900] += burst[: len(wave) - at]
            samples = (np.clip(wave, -1, 1) * 32767).astype(np.int16)
            block = av.AudioFrame.from_ndarray(samples[None], format="s16", layout="mono")
            block.sample_rate, block.pts, block.time_base = rate, 0, Fraction(1, rate)
            out.mux(audio.encode(block))
            out.mux(audio.encode(None))


if __name__ == "__main__":
    write(Path(sys.argv[1]), Match())
