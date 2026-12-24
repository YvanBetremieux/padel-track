"""Calibration : passage image <-> terrain (en mètres), avec correction de la distorsion.

Repère du terrain : x de gauche à droite vu de la caméra (0 à 10 m), y du côté proche au côté opposé
(0 à 20 m), filet à y = 10.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from padel.video import Box

WIDTH, LENGTH, NET, SERVICE = 10.0, 20.0, 10.0, 6.95

_CROSSING = "Au croisement de la ligne blanche et du bord du terrain."
_NET = "Au sol, là où le bas du filet rejoint le bord du terrain. Pas le poteau s'il est à l'extérieur."
_CORNER = "Au sol, dans l'angle des vitres du fond, à travers le filet."
_EDGE = "N'importe où sur ce bord, entre la ligne de service et le bas de l'image. Le plus bas possible."

# Nom, conseil, x, y. Sans y : un endroit quelconque du bord. Les coins côté caméra sont presque toujours hors de
# l'image : les demander poussait à les deviner, et deux coins devinés suffisaient à fausser tout le terrain.
LANDMARKS: dict[str, tuple[str, str, float, float | None]] = {
    "serv_pg": ("Ligne de service proche, bord gauche", _CROSSING, 0, NET - SERVICE),
    "serv_pc": ("Ligne de service proche, au centre", "Au croisement des deux lignes blanches. La ligne centrale "
                "dépasse un peu : ne vise pas son bout.", 5, NET - SERVICE),
    "serv_pd": ("Ligne de service proche, bord droit", _CROSSING, 10, NET - SERVICE),
    "bord_pg": ("Bord gauche, de ton côté", _EDGE, 0, None),
    "bord_pd": ("Bord droit, de ton côté", _EDGE, 10, None),
    "filet_g": ("Filet, bord gauche", _NET, 0, NET),
    "filet_c": ("Filet, au centre", "Au sol, là où la ligne centrale passe sous le filet.", 5, NET),
    "filet_d": ("Filet, bord droit", _NET, 10, NET),
    "serv_og": ("Ligne de service opposée, bord gauche", _CROSSING, 0, NET + SERVICE),
    "serv_oc": ("Ligne de service opposée, au centre", "Au croisement des deux lignes blanches.", 5, NET + SERVICE),
    "serv_od": ("Ligne de service opposée, bord droit", _CROSSING, 10, NET + SERVICE),
    "coin_og": ("Coin opposé gauche", _CORNER, 0, 20),
    "coin_od": ("Coin opposé droit", _CORNER, 10, 20),
}  # fmt: skip
EXACT = {name: (x, y) for name, (_, _, x, y) in LANDMARKS.items() if y is not None}
# Retenue sur la courbure, le décalage du centre et le 2e coefficient : ils ne servent que si les repères l'exigent.
PRIOR = np.array([0.5, 60, 15])
MIN_POINTS = 6  # sans compter les bords, qui ne donnent qu'une information sur deux

LINES = {
    "contour": [(0, 0), (10, 0), (10, 20), (0, 20), (0, 0)],
    "filet": [(0, NET), (10, NET)],
    "service proche": [(0, NET - SERVICE), (10, NET - SERVICE)],
    "service opposé": [(0, NET + SERVICE), (10, NET + SERVICE)],
    "centre": [(5, NET - SERVICE), (5, NET + SERVICE)],
}


@dataclass
class Court:
    """Homographie terrain -> image idéale, puis distorsion radiale : idéal = observé / (1 + k r² + k2 r⁴)."""

    matrix: np.ndarray
    k: float
    center: tuple[float, float]
    radius: float
    k2: float = 0.0

    def to_image(self, points) -> np.ndarray:
        """Pixels de la vidéo pour des points (x, y) en mètres. NaN derrière la caméra."""
        p = np.asarray(points, float).reshape(-1, 2)
        with np.errstate(all="ignore"):
            h = np.c_[p, np.ones(len(p))] @ self.matrix.T
            u = np.where(h[:, 2:] > 1e-6, h[:, :2] / h[:, 2:], np.nan)
            ideal = np.hypot(*u.T)
            d = self._observed(ideal)
            scale = np.where(ideal > 1e-9, d / ideal, 1.0)
        return u * scale[:, None] * self.radius + self.center

    def _observed(self, ideal: np.ndarray) -> np.ndarray:
        """Distance au centre dans l'image, pour une distance sans distorsion. NaN au-delà du champ de l'objectif."""
        d = np.linspace(0, 4, 2001)
        bend = 1 + self.k * d**2 + self.k2 * d**4
        with np.errstate(all="ignore"):
            table = d / bend
        valid = np.r_[True, (bend[1:] > 1e-6) & (np.diff(table) > 0)]
        size = len(d) if valid.all() else int(np.argmin(valid))
        r = np.interp(ideal, table[:size], d[:size], right=np.nan)
        for _ in range(3):  # Newton : l'interpolation seule n'est pas assez lisse pour l'ajustement
            slope = 1 - ideal * (2 * self.k * r + 4 * self.k2 * r**3)
            r = r - (r - ideal * (1 + self.k * r**2 + self.k2 * r**4)) / slope
        return r

    def to_court(self, pixels) -> np.ndarray:
        """Mètres sur le terrain pour des pixels au sol."""
        d = (np.asarray(pixels, float).reshape(-1, 2) - self.center) / self.radius
        r2 = (d**2).sum(1, keepdims=True)
        u = d / (1 + self.k * r2 + self.k2 * r2**2)
        h = np.c_[u, np.ones(len(u))] @ np.linalg.inv(self.matrix).T
        with np.errstate(all="ignore"):
            # Le signe de h[2] s'inverse au-dessus de l'horizon : ces pixels ne sont pas au sol.
            return np.where(h[:, 2:] > 1e-9, h[:, :2] / h[:, 2:], np.nan)

    def to_dict(self) -> dict:
        return {"matrix": self.matrix.tolist(), "k": self.k, "k2": self.k2, "center": list(self.center),
                "radius": self.radius}  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> "Court":
        return cls(np.array(d["matrix"]), d["k"], tuple(d["center"]), d["radius"], d.get("k2", 0.0))

    def lines(self) -> dict[str, list[list[float]]]:
        """Lignes du terrain en pixels, courbées par la distorsion, pour contrôle visuel."""
        out = {}
        for name, corners in LINES.items():
            path = np.concatenate([np.linspace(a, b, 24) for a, b in zip(corners, corners[1:])])
            pixels = self.to_image(path)
            near = np.hypot(*((pixels - self.center) / self.radius).T) < 2.5
            out[name] = pixels[near].round(1).tolist()
        return out

    def views(self, content: Box) -> list[Box]:
        """Parties de l'image à analyser : tout le terrain, puis un zoom sur la moitié opposée.

        Sans ce zoom, les joueurs du fond ne font plus que quelques pixels de large pour le modèle.
        """
        return [self._view(content, 0), self._view(content, NET - 1)]

    def _view(self, content: Box, y_from: float) -> Box:
        x, y = (g.ravel() for g in np.meshgrid(np.linspace(0, WIDTH, 11), np.linspace(y_from, LENGTH, 21)))
        foot = self.to_image(np.c_[x, y])
        meter = np.hypot(*(self.to_image(np.c_[x + 0.5, y]) - self.to_image(np.c_[x - 0.5, y])).T)
        ok = np.isfinite(foot).all(1) & np.isfinite(meter)
        foot, meter = foot[ok], meter[ok]
        # 2,3 m au-dessus du sol pour garder les têtes, 80 cm autour des pieds.
        x1, x2 = (foot[:, 0] - 0.8 * meter).min(), (foot[:, 0] + 0.8 * meter).max()
        y1, y2 = (foot[:, 1] - 2.3 * meter).min(), (foot[:, 1] + 0.3 * meter).max()
        return (
            int(max(content[0], x1)),
            int(max(content[1], y1)),
            int(min(content[2], x2)),
            int(min(content[3], y2)),
        )


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Transformation linéaire directe, avec normalisation pour la stabilité."""

    def normalizer(p: np.ndarray) -> np.ndarray:
        s = np.sqrt(2) / max(np.hypot(*(p - p.mean(0)).T).mean(), 1e-9)
        return np.array([[s, 0, -s * p[:, 0].mean()], [0, s, -s * p[:, 1].mean()], [0, 0, 1]])

    ts, td = normalizer(src), normalizer(dst)
    a = np.c_[src, np.ones(len(src))] @ ts.T
    b = np.c_[dst, np.ones(len(dst))] @ td.T
    zero = np.zeros_like(a)
    rows = np.r_[np.c_[a, zero, -b[:, :1] * a], np.c_[zero, a, -b[:, 1:2] * a]]
    h = np.linalg.inv(td) @ np.linalg.svd(rows)[2][-1].reshape(3, 3) @ ts
    h /= np.linalg.norm(h)
    return h if (np.c_[src, np.ones(len(src))] @ h[2]).mean() > 0 else -h


def fit(points: dict[str, tuple[float, float]], content: Box) -> tuple[Court, dict[str, float]]:
    """Calibre à partir des repères cliqués. Rend le terrain et l'erreur en pixels de chaque repère."""
    exact = [name for name in points if name in EXACT]
    edges = [name for name in points if name not in EXACT]
    if len(exact) < MIN_POINTS:
        raise ValueError(f"Il faut au moins {MIN_POINTS} repères, sans compter les bords.")
    world = np.array([EXACT[name] for name in exact], float)
    if len(np.unique(world[:, 1])) < 3 or len(np.unique(world[:, 0])) < 2:
        raise ValueError("Répartis les repères : il en faut à gauche et à droite, sur au moins 3 profondeurs.")
    pixels = np.array([points[name] for name in exact], float)
    edge_pixels = np.array([points[name] for name in edges], float).reshape(-1, 2)
    edge_x = np.array([LANDMARKS[name][2] for name in edges], float)
    middle = np.array([(content[0] + content[2]) / 2, (content[1] + content[3]) / 2])
    radius = float(np.hypot(content[2] - content[0], content[3] - content[1]) / 2)

    def court_of(params: np.ndarray) -> Court:
        center = (float(middle[0]), float(middle[1] + params[10] * radius))
        return Court(params[:9].reshape(3, 3), float(params[9]), center, radius, float(params[11]))

    def gaps(court: Court) -> np.ndarray:
        # Un point de bord est comparé au point du bord situé à la même profondeur.
        beside = np.c_[edge_x, court.to_court(edge_pixels)[:, 1]]
        return np.r_[court.to_image(world) - pixels, court.to_image(beside) - edge_pixels]

    def residuals(params: np.ndarray) -> np.ndarray:
        gap = np.nan_to_num(gaps(court_of(params)), nan=1e3).ravel()
        # Rappels très faibles : échelle de la matrice, et objectif centré sans distorsion si rien n'indique le contraire.
        return np.r_[gap, 100 * (np.linalg.norm(params[:9]) - 1), PRIOR * params[9:]]

    d = (pixels - middle) / radius
    r2 = (d**2).sum(1, keepdims=True)
    starts = [np.r_[_homography(world, d / (1 + k * r2)).ravel(), k, 0, 0] for k in np.linspace(-0.8, 0.1, 10)]
    best = min(starts, key=lambda params: np.square(residuals(params)).sum())
    lower, upper = np.r_[np.full(9, -np.inf), -1.5, -0.25, -1.5], np.r_[np.full(9, np.inf), 0.5, 0.25, 1.5]
    court = court_of(least_squares(residuals, best, bounds=(lower, upper), x_scale="jac", max_nfev=400).x)
    errors = np.hypot(*gaps(court).T)
    if not np.isfinite(errors).all():
        raise ValueError("Calibration impossible avec ces repères : vérifie qu'aucun n'est inversé.")
    return court, {name: round(float(e), 1) for name, e in zip(exact + edges, errors)}


def suspect(points: dict[str, tuple[float, float]], content: Box, errors: dict[str, float]) -> str | None:
    """Repère mal placé : celui sans lequel tous les autres s'accordent.

    Ce n'est pas forcément celui qui a la plus grande erreur : un repère faux déplace ses voisins.
    """
    limit = (content[2] - content[0]) / 135
    if max(errors.values()) <= limit:
        return None
    without = {}
    for name in points:
        try:
            _, rest = fit({k: v for k, v in points.items() if k != name}, content)
        except (ValueError, np.linalg.LinAlgError):
            continue
        without[name] = float(np.sqrt(np.mean(np.square(list(rest.values())))))
    return min(without, key=without.get) if without else max(errors, key=errors.get)
