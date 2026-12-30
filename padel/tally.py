"""Le tableau de score incrusté dans la vidéo : le trouver, le lire, et savoir quand il change.

Certains systèmes de club dessinent dans un coin une ligne par équipe : son nom, ses sets gagnés, puis ses jeux dans une
case blanche. Les joueurs le remplissent, ou pas. Lu une fois pour toutes, il dit au score quels jeux ont été gagnés.
"""

from collections.abc import Callable
from functools import cache
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy import ndimage

from padel.video import to_rgb

# digits.npz : 0 à 9 dessinés avec Anton, Bebas Neue, Oswald, Roboto, Roboto Condensed, Inter, Montserrat et Barlow Condensed,
# toutes libres. Ce ne sont que des dessins, pas un modèle.
TALL, WIDE = 24, 16  # taille à laquelle les chiffres sont comparés
ALIKE, APART = 0.72, 0.04  # ressemblance minimale à un chiffre, et écart avec le deuxième choix
STEP = 20.0  # secondes entre deux lectures
BRIEF = 45.0  # un score affiché moins longtemps est une faute de frappe, ou un chiffre avant l'autre

Shown = tuple[int, int, int, int]  # sets de A et de B, jeux de A et de B


def fitted(glyph: np.ndarray) -> np.ndarray:
    """Le chiffre à la taille des dessins, centré, sans le déformer."""
    wide = int(np.clip(round(TALL * glyph.shape[1] / glyph.shape[0]), 3, WIDE))
    small = Image.fromarray(np.uint8(np.clip(glyph, 0, 1) * 255)).resize((wide, TALL), Image.BILINEAR)
    out, left = np.zeros((TALL, WIDE)), (WIDE - wide) // 2
    out[:, left : left + wide] = np.asarray(small, float) / 255
    return out


def _plain(x: np.ndarray) -> np.ndarray:
    x = x - x.mean(axis=-1, keepdims=True)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)


@cache
def _drawings() -> tuple[np.ndarray, np.ndarray]:
    """Chaque chiffre dans plusieurs polices, plus ou moins flou, gras et décalé, comme la vidéo peut le rendre."""
    drawn = np.load(Path(__file__).with_name("digits.npz"))["digits"].astype(float) / 255
    looks, values = [], []
    for font in drawn:
        for value, shape in enumerate(font):
            room = np.pad(shape, 12)
            for blur in (1.5, 3.5, 5.5):
                soft = ndimage.gaussian_filter(room, blur)
                for level in (0.35, 0.5, 0.65):  # le blanc bave sur le noir, ou l'inverse
                    sharp = np.clip((soft / soft.max() - level) / 0.5 + 0.5, 0, 1)
                    base = fitted(_boxed(sharp))
                    for dy, dx in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
                        looks.append(ndimage.shift(base, (dy * 0.6, dx * 0.6), order=1).ravel())
                        values.append(value)
    return _plain(np.array(looks)), np.array(values)


def _boxed(ink: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(ink > 0.5)
    return ink[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def digit(cell: np.ndarray, most: int = 9) -> int | None:
    """Le chiffre seul au milieu de cette case, clair sur foncé ou l'inverse. None si on n'en est pas sûr."""
    ink = np.abs(cell - np.median(cell))
    peak = np.percentile(ink, 99)
    if peak < 60:
        return None
    ink = np.clip(ink / peak, 0, 1)
    ys, xs = np.nonzero(ink > 0.5)
    top, bottom, left, right = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    tall, wide = cell.shape
    if top == 0 or left == 0 or bottom == tall or right == wide or not 0.3 < (bottom - top) / tall < 0.85:
        return None
    if abs((left + right) / 2 - wide / 2) > 0.2 * wide or abs((top + bottom) / 2 - tall / 2) > 0.2 * tall:
        return None
    looks, values = _drawings()
    alike = looks @ _plain(fitted(ink[top:bottom, left:right]).ravel())
    score = np.array([alike[values == value].max() for value in range(most + 1)])
    first, second = np.argsort(score)[::-1][:2]
    return int(first) if score[first] > ALIKE and score[first] - score[second] > APART else None


def _frames(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Rectangles pleins, à un chiffre près : gauche, haut, droite, bas.

    Un projecteur blanc derrière le bord droit prolonge parfois la case : sa largeur se mesure en haut et en bas.
    """
    out = []
    run = lambda line: len(line) if line.all() else int(np.argmin(line))
    for ys, xs in ndimage.find_objects(ndimage.label(mask)[0]):
        tall, part = ys.stop - ys.start, mask[ys, xs]
        if tall < 12 or part.shape[1] < 12:
            continue
        wide = min(run(part[1]), run(part[-2]))
        part = part[:, :wide]
        if not 0.6 < wide / tall < 2 or part.mean() < 0.55:
            continue
        if np.concatenate([part[1], part[-2], part[:, 1], part[:, -2]]).mean() > 0.95:
            out.append((xs.start, ys.start, xs.start + wide, ys.stop))
    return out


def locate(gray: np.ndarray) -> tuple[float, ...] | None:
    """Où est le tableau : gauche, haut, largeur et hauteur d'une case blanche, puis nombre et largeur des cases foncées."""
    white = _frames(gray > 215)
    for a in white:
        wide, tall = a[2] - a[0], a[3] - a[1]
        pair = next((b for b in white if 0 <= b[1] - a[3] < 0.2 * tall and abs(a[0] - b[0]) < 3 and abs(b[3] - b[1] - tall) < 0.12 * tall + 2), None)
        if pair is None:
            continue
        # À gauche, des cases foncées à peu près de même largeur, jusqu'au trait clair qui les sépare du nom.
        room = gray[a[1] + 2 : pair[3] - 2, max(0, a[0] - round(5.5 * wide)) : a[0] - 1]
        if room.shape[1] < wide or np.median(room[:, -wide:]) > 110:
            continue
        lit = (room > np.median(room[:, -wide:]) + 35).mean(axis=0) > 0.9
        line = next((room.shape[1] - k for k in np.flatnonzero(lit)[::-1] if room.shape[1] - k > 0.6 * wide), None)
        if line is None:
            continue
        count = max(1, round(line / wide))
        return a[0], a[1], wide, (pair[3] - a[1]) / 2, count, line / count
    return None


def agree(places: list[tuple[float, ...]]) -> tuple[float, ...] | None:
    """Le tableau ne bouge pas : l'endroit où la plupart des images le voient."""
    near = lambda a, b: abs(a[0] - b[0]) < 4 and abs(a[1] - b[1]) < 4 and a[4] == b[4]
    same = max(([b for b in places if near(a, b)] for a in places), key=len, default=[])
    return tuple(np.median(same, axis=0)) if len(same) >= 2 else None


def cells(place: tuple[float, ...]) -> list[list[tuple[int, int, int, int]]]:
    """Case des sets et case des jeux, pour chaque équipe, sans leurs bords."""
    left, top, wide, tall, count, dark = place
    edge = max(2, 0.07 * wide)
    out = []
    for y in (top, top + tall):
        up, down = round(y + edge), round(y + tall - edge)
        out.append([(round(left - count * dark + edge), up, round(left - (count - 1) * dark - edge), down), (round(left + edge), up, round(left + wide - edge), down)])
    return out


def look(gray: np.ndarray, places: list) -> Shown | None:
    """Sets et jeux affichés. Entre les deux, d'éventuelles cases donnent les jeux des sets finis : on n'en a pas besoin."""
    dark, light = zip(*[[np.median(gray[y1:y2, x1:x2]) for x1, y1, x2, y2 in row] for row in places])
    if max(dark) > 130 or min(light) < 180:  # le tableau s'est élargi, ou n'est plus là
        return None
    (sa, ga), (sb, gb) = [[digit(gray[y1:y2, x1:x2], most) for (x1, y1, x2, y2), most in zip(row, (3, 9))] for row in places]
    return None if None in (sa, sb, ga, gb) else (sa, sb, ga, gb)


def _views(path: Path) -> Callable[[float], tuple[float, np.ndarray] | None]:
    """Donne l'image complète la plus proche avant cet instant, en gris : rien d'autre à décoder, donc c'est rapide."""
    container = av.open(str(path))
    stream = container.streams.video[0]
    origin = (container.start_time or 0) / av.time_base

    def view(t: float) -> tuple[float, np.ndarray] | None:
        container.seek(int((t + origin) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            if frame.pts is not None:
                gray = to_rgb(frame).mean(axis=2) if frame.rotation else frame.to_ndarray(format="gray")
                return float(frame.pts * stream.time_base) - origin, gray.astype(float)
        return None

    return view


def follow(path: Path, duration: float, on_time: Callable[[float], None] = lambda t: None) -> list[list]:
    """Chaque score affiché : [vu depuis, dernière fois où l'on voyait le précédent, sets de A, de B, jeux de A, de B].

    Vide s'il n'y a pas de tableau dans la vidéo.
    """
    view = _views(path)
    seen = [found[1] for k in range(12) if (found := view(duration * (k + 0.5) / 12))]
    place = agree([p for gray in seen if (p := locate(gray))])
    if place is None:
        return []
    boxes = cells(place)

    def read(t: float) -> tuple[float, Shown | None]:
        found = view(t)
        if found is None:
            return t, None
        at, gray = found
        shown = look(gray, boxes)
        if shown is None and (other := locate(gray)):  # une case de plus après un set, par exemple
            shown = look(gray, cells(other))
        return at, shown

    out, last = [], None
    for t in np.arange(0, duration, STEP):
        on_time(float(t))
        at, shown = read(float(t))
        if shown is None:
            continue
        if last is None:
            out.append([round(at, 1), round(at, 1), *shown])
        elif shown != last[1]:
            _narrow(read, last, (at, shown), out)
        last = at, shown
    return out


def _narrow(read: Callable, before: tuple, after: tuple, out: list) -> None:
    """Entre deux lectures différentes, cherche l'instant de chaque changement."""
    middle = (before[0] + after[0]) / 2
    at, shown = read(middle) if after[0] - before[0] > 2 else (before[0], None)
    if shown is None or not before[0] < at < after[0]:
        out.append([round(after[0], 1), round(before[0], 1), *after[1]])
        return
    if shown != before[1]:
        _narrow(read, before, (at, shown), out)
    if shown != after[1]:
        _narrow(read, (at, shown), after, out)


def ahead(a: Shown, b: Shown) -> bool:
    """Peut-on passer de `a` à `b` en jouant ? Les jeux repartent de zéro à chaque set."""
    if a[:2] == b[:2]:
        return a[2] <= b[2] and a[3] <= b[3]
    return a[0] <= b[0] and a[1] <= b[1]


def history(changes: list[list]) -> list[tuple[float, Shown]]:
    """La suite de scores la plus longue qui puisse se jouer, sans les fautes de frappe. Vide si personne ne l'a rempli."""
    ends = [c[0] for c in changes[1:]] + [float("inf")]
    held = [(c[0], tuple(c[2:])) for c, end in zip(changes, ends) if end - c[0] > BRIEF]
    best: list[list] = []
    for t, shown in held:
        chain = max((b for b in best if b[-1][1] != shown and ahead(b[-1][1], shown)), key=len, default=[])
        best.append([*chain, (t, shown)])
    chain = max(best, key=len, default=[])
    return chain if len(chain) > 1 else []
