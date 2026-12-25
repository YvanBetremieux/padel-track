"""Découpe d'après les règles du jeu : un point commence par un service.

Au service, chacun a sa place et attend : le serveur au fond, son partenaire au filet, les deux autres au fond. Puis le
serveur frappe et monte. Il change de côté à chaque point, mais ressert du même côté après une première balle ratée, et
l'autre équipe sert au jeu suivant. On cherche la suite de services qui explique le mieux tout le match : ce qui ne
commence pas par un service n'est pas un point.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d, uniform_filter1d

from padel.tracks import RATE, SLOTS, WALK, Activity, speeds

MATE = (1, 0, 3, 2)
THRESHOLD = 3.6  # force à partir de laquelle un service en est un
SIDE = 1.6  # ce que vaut le changement de côté, pour ou contre
FAULT, GAME, SWAP = 1.0, 1.2, 2.5  # prix d'une faute de service, d'un nouveau jeu, du partenaire qui sert
PAUSE = 5.0  # secondes, au moins, entre la fin d'un point et le service suivant
SHORTEST, LONGEST = 1.6, 100.0  # secondes
AGAIN = 4.5, 35.0  # secondes entre une première balle ratée et la seconde
AHEAD = 240.0  # secondes : au-delà, deux services ne sont plus comparés
FEWEST, LEGIBLE = 6, 0.5  # vrais matchs : 0,62 à 0,86 ; joueurs simulés qui servent dans le désordre : 0 à 0,38
LEAST = 3  # points par jeu, au moins : 4 en vrai, dont un peut nous échapper
RUNUP = 0.8  # secondes entre la mise en mouvement et ce qu'on montre avant

# Joue-t-on ? Régression sur un vrai match vérifié à la main (39 points). Dans l'ordre : accélérations autour, après et
# avant l'instant ; courses de même ; joueur le plus rapide (seul à courir, il va chercher la balle) ; frappes ; constante.
PLAY = {
    True: (0.8, 2.15, 1.0, 0.6, 1.6, 0.7, -1.5, 0.25, 1.0, 0.25, -3.8),
    False: (0.85, 2.4, 1.15, 0.65, 1.45, 0.55, -1.8, -2.4),
}
WEIGHT = 0.13  # d'un instant à l'autre, c'est presque la même information


@dataclass
class Point:
    start: float  # le serveur se met en mouvement
    end: float
    server: int
    force: float
    x: float  # d'où il sert, en largeur


def _around(x: np.ndarray, seconds: float) -> np.ndarray:
    return uniform_filter1d(x, int(seconds * RATE), axis=0)


def _before(x: np.ndarray, seconds: float) -> np.ndarray:
    n = int(seconds * RATE)
    return uniform_filter1d(x, n, axis=0, origin=n // 2 - (n % 2 == 0))


def _after(x: np.ndarray, seconds: float) -> np.ndarray:
    n = int(seconds * RATE)
    return uniform_filter1d(x, n, axis=0, origin=-(n // 2))


def forces(a: Activity) -> tuple[np.ndarray, np.ndarray]:
    """À quel point chaque joueur semble servir à chaque instant, et depuis combien la figure est tenue."""
    depth = np.abs(a.pos[:, :, 1] - 10)
    depth = np.where(np.isfinite(depth), depth, 5.5)  # joueur perdu de vue : ni au fond, ni au filet
    back, net = 1 / (1 + np.exp((5.8 - depth) / 0.45)), 1 / (1 + np.exp((depth - 4.8) / 0.45))
    behind = 1 / (1 + np.exp((6.5 - depth) / 0.25))  # le serveur est derrière la ligne de service, à 6,95 m du filet
    calm = 1 / (1 + np.exp((a.pace - 0.75) / 0.15))
    held, rise = np.zeros((2, len(depth), SLOTS))
    for s, mate in enumerate(MATE):
        others = back[:, 2] * back[:, 3] if s < 2 else back[:, 0] * back[:, 1]
        held[:, s] = _before(behind[:, s] * net[:, mate] * others * calm, 1.6)
        n = int(3.6 * RATE)
        rise[:, s] = np.clip(depth[:, s] - minimum_filter1d(depth[:, s], n, origin=-(n // 2)), 0, 3) / 3
    onset = np.clip(_after(a.pace, 2.4) - _before(a.pace, 1.6), 0, 1)
    struck = np.full(len(depth), 0.5)
    if a.sound:
        k = np.searchsorted(a.hits, a.grid - 0.6)
        struck = (np.r_[a.hits, np.inf][k] <= a.grid + 0.8).astype(float)
    return 3 * np.minimum(held / 0.6, 1) + 1.6 * rise + (0.8 * struck + 1.5 * onset)[:, None], held


def playing(a: Activity) -> np.ndarray:
    """Positif quand on joue, négatif quand on ne joue pas, entre -3 et 3."""
    v = speeds(a.pos)
    known = np.isfinite(v)
    seen, v = np.maximum(known.sum(1), 1), np.where(known, np.minimum(v, 5), 0)

    def unit(x: np.ndarray) -> np.ndarray:  # d'un match à l'autre, la caméra et le suivi ne tremblent pas autant
        return x / max(np.percentile(_around(x, 2), 85), 1e-3)

    jolts = unit(np.abs(np.diff(v, axis=0, prepend=v[:1])).sum(1) * RATE / seen)
    runs = unit(np.clip(v - WALK, 0, 1.5).sum(1) / seen)
    x = [f(y, s) for y in (jolts, runs) for f, s in ((_around, 2), (_after, 3), (_before, 3))] + [_around(unit(v.max(1)), 2)]
    if a.sound:
        count = np.histogram(a.hits, np.r_[a.grid, a.grid[-1] + 1 / RATE])[0].astype(float)
        x += [np.minimum(f(count / count.mean(), 3), 4) for f in (_around, _before, _after)]
    return np.clip(np.stack([*x, np.ones(len(v))], 1) @ np.array(PLAY[a.sound]), -3, 3)


def _turned(one: float, two: float) -> float:
    """1 si le serveur a changé de côté entre ces deux services, -1 s'il est resté, 0 si on ne sait pas."""
    return float(np.clip((abs(one - two) - 0.7) / 0.35, -1, 1)) if np.isfinite(one + two) else 0.0


def read(a: Activity, sensitivity: float = 0) -> list[Point]:
    """La suite de points la plus vraisemblable. `sensitivity` : de -1 (points plus courts, plus séparés) à 1."""
    if len(a.grid) < 10 * RATE:
        return []
    force, held = forces(a)
    peak = (force == maximum_filter1d(force, 2 * int(1.25 * RATE) + 1, axis=0)) & (force > THRESHOLD - 0.8) & (held > 0.12)
    serves = []
    for i, s in np.argwhere(peak):
        x = a.pos[max(0, i - 2 * RATE) : max(1, i - 1), s, 0]  # pendant qu'il attend, avant qu'il ne monte
        x = x[np.isfinite(x)]
        serves.append((int(i), int(s), float(force[i, s] - THRESHOLD), float(np.median(x)) if len(x) else np.nan))
    points = _best(a, serves, sensitivity)
    return _best(a, _at_their_spots(a, serves, points), sensitivity)


def _at_their_spots(a: Activity, serves: list, points: list[Point]) -> list:
    """Pendant son jeu, un joueur sert de deux endroits, toujours les mêmes : ailleurs, il fait autre chose."""
    games: list[list[Point]] = []
    for p in points:
        if games and games[-1][-1].server == p.server:
            games[-1].append(p)
        else:
            games.append([p])
    out = []
    for t, s, own, x in serves:
        now = float(a.grid[t])
        for game in games:
            if len(game) >= 5 and game[0].server == s and game[0].start - 1 <= now <= game[-1].start + 1 and np.isfinite(x):
                spots = [np.nanmedian([p.x for p in game[k::2]]) for k in (0, 1)]
                own -= float(np.clip(2 * (min(abs(x - y) for y in spots) - 0.7), 0, 2))
        out.append((t, s, own, x))
    return out


def _best(a: Activity, serves: list, sensitivity: float) -> list[Point]:
    gain = np.r_[0, np.cumsum(WEIGHT * (playing(a) + 0.4 * sensitivity))]
    pause, shortest = int((PAUSE + sensitivity) * RATE), int(SHORTEST * RATE)
    # De la fin vers le début : le mieux qu'on puisse faire à partir de ce service, si c'est un point ou une faute.
    n = len(serves)
    best, then, ends = np.zeros((n, 2)), np.full((n, 2, 2), -1), np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        t, s, own, x = serves[i]
        first = t + shortest
        run = gain[first : first + int(LONGEST * RATE)] - gain[t]
        run = run if len(run) else np.zeros(1)
        top = np.maximum.accumulate(run)
        last = np.maximum.accumulate(np.where(run >= top, np.arange(len(run)), 0))  # où finir pour l'atteindre
        value, end, again = top[-1], last[-1], -np.inf
        for j in range(i + 1, n):
            u, server, _, z = serves[j]
            if u - t > AHEAD * RATE:
                break
            kind = int(best[j, 1] > best[j, 0])
            if u - pause >= first:
                if server == s:
                    link = SIDE * _turned(x, z)
                else:
                    link = -SWAP if server == MATE[s] else -GAME
                k = min(u - pause - first, len(run) - 1)
                if (total := top[k] + link + best[j, kind]) > value:
                    value, end, then[i, 0] = total, last[k], (j, kind)
            if server == s and AGAIN[0] <= (u - t) / RATE <= AGAIN[1]:
                if (total := best[j, kind] - SIDE * _turned(x, z)) > again:
                    again, then[i, 1] = total, (j, kind)
        best[i], ends[i] = (own + value, own - FAULT + again), min(first + end, len(a.grid) - 1)
    points = []
    i, kind = np.unravel_index(np.argmax(best), best.shape) if n else (-1, 0)
    while i >= 0:
        t, s, own, x = serves[i]
        if kind == 0:
            points.append(Point(float(a.grid[t]), float(a.grid[ends[i]]), s, own, x))
        i, kind = then[i, kind]
    return points


def legible(points: list[Point]) -> bool:
    """Les services se lisent-ils assez bien pour s'y fier ? Cela dépend de la caméra et des habitudes des joueurs."""
    return len(points) >= FEWEST and order(points) >= LEGIBLE


def order(points: list[Point]) -> float:
    """Part des services nets et conformes aux règles : le serveur change de côté, ou l'autre équipe sert, après un jeu."""
    good, game = 0, LEAST  # le début du match, ou de ce qu'on en a, peut tomber au milieu d'un jeu
    for one, two in zip(points, points[1:]):
        if one.server == two.server:
            follows, game = _turned(one.x, two.x) > 0, game + 1
        else:
            follows, game = one.server // 2 != two.server // 2 and game >= LEAST, 1
        good += follows and two.force > 0.8
    return good / max(len(points) - 1, 1)


def sides(points: list[Point]) -> list[int | None]:
    """D'où part chaque service, vu du serveur : 0 à droite, 1 à gauche, None si on ne sait pas.

    Chacun a ses deux endroits, plus ou moins loin du milieu : la limite passe entre les deux.
    """
    middle = {}
    for s in range(SLOTS):
        x = np.array([p.x for p in points if p.server == s and np.isfinite(p.x)])
        middle[s] = 5.0
        if len(x) >= 4:
            limit = float(np.median(x))
            for _ in range(5):
                low, high = x[x <= limit], x[x > limit]
                if not len(high):
                    break
                limit = float(np.median(low) + np.median(high)) / 2
            if len(high) and np.median(high) - np.median(low) > 0.7:
                middle[s] = limit
    away = [(p.x - middle[p.server]) * (1 if p.server < 2 else -1) for p in points]  # en face, tout est retourné
    return [None if not abs(d) > 0.3 else int(d < 0) for d in away]


def spans(points: list[Point]) -> list[tuple[float, float]]:
    return [(p.start - RUNUP, p.end) for p in points]
