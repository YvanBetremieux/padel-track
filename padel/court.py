"""Calibration : passage image <-> terrain (en mètres), avec correction de la distorsion.

Repère du terrain : x de gauche à droite vu de la caméra (0 à 10 m), y du côté proche au côté opposé
(0 à 20 m), filet à y = 10.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from padel.video import Box

WIDTH, LENGTH, NET, SERVICE = 10.0, 20.0, 10.0, 6.95

LANDMARKS: dict[str, tuple[str, float, float]] = {
    "coin_pg": ("Coin proche gauche", 0, 0),
    "coin_pd": ("Coin proche droit", 10, 0),
    "serv_pg": ("Ligne de service proche, bord gauche", 0, NET - SERVICE),
    "serv_pc": ("Ligne de service proche, au centre", 5, NET - SERVICE),
    "serv_pd": ("Ligne de service proche, bord droit", 10, NET - SERVICE),
    "filet_g": ("Pied du filet, à gauche", 0, NET),
    "filet_d": ("Pied du filet, à droite", 10, NET),
    "serv_og": ("Ligne de service opposée, bord gauche", 0, NET + SERVICE),
    "serv_oc": ("Ligne de service opposée, au centre", 5, NET + SERVICE),
    "serv_od": ("Ligne de service opposée, bord droit", 10, NET + SERVICE),
    "coin_og": ("Coin opposé gauche", 0, 20),
    "coin_od": ("Coin opposé droit", 10, 20),
}
MIN_POINTS = 6

LINES = {
    "contour": [(0, 0), (10, 0), (10, 20), (0, 20), (0, 0)],
    "filet": [(0, NET), (10, NET)],
    "service proche": [(0, NET - SERVICE), (10, NET - SERVICE)],
    "service opposé": [(0, NET + SERVICE), (10, NET + SERVICE)],
    "centre": [(5, NET - SERVICE), (5, NET + SERVICE)],
}


@dataclass
class Court:
    """Homographie terrain -> image idéale, puis distorsion radiale (modèle de division, un paramètre)."""

    matrix: np.ndarray
    k: float
    center: tuple[float, float]
    radius: float

    def to_image(self, points) -> np.ndarray:
        """Pixels de la vidéo pour des points (x, y) en mètres. NaN derrière la caméra."""
        p = np.asarray(points, float).reshape(-1, 2)
        with np.errstate(all="ignore"):
            h = np.c_[p, np.ones(len(p))] @ self.matrix.T
            u = np.where(h[:, 2:] > 1e-6, h[:, :2] / h[:, 2:], np.nan)
            r2 = (u**2).sum(1, keepdims=True)
            # Solution de r = d / (1 + k d²) ; vaut 1 quand k ou r tend vers 0.
            scale = 2 / (1 + np.sqrt(1 - 4 * self.k * r2))
        return u * scale * self.radius + self.center

    def to_court(self, pixels) -> np.ndarray:
        """Mètres sur le terrain pour des pixels au sol."""
        d = (np.asarray(pixels, float).reshape(-1, 2) - self.center) / self.radius
        u = d / (1 + self.k * (d**2).sum(1, keepdims=True))
        h = np.c_[u, np.ones(len(u))] @ np.linalg.inv(self.matrix).T
        with np.errstate(all="ignore"):
            # Le signe de h[2] s'inverse au-dessus de l'horizon : ces pixels ne sont pas au sol.
            return np.where(h[:, 2:] > 1e-9, h[:, :2] / h[:, 2:], np.nan)

    def to_dict(self) -> dict:
        return {"matrix": self.matrix.tolist(), "k": self.k, "center": list(self.center), "radius": self.radius}

    @classmethod
    def from_dict(cls, d: dict) -> "Court":
        return cls(np.array(d["matrix"]), d["k"], tuple(d["center"]), d["radius"])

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
    if len(points) < MIN_POINTS:
        raise ValueError(f"Il faut au moins {MIN_POINTS} repères.")
    world = np.array([LANDMARKS[name][1:] for name in points], float)
    if len(np.unique(world[:, 1])) < 3 or len(np.unique(world[:, 0])) < 2:
        raise ValueError("Répartis les repères : il en faut à gauche et à droite, sur au moins 3 profondeurs.")
    pixels = np.array(list(points.values()), float)
    center = ((content[0] + content[2]) / 2, (content[1] + content[3]) / 2)
    radius = float(np.hypot(content[2] - content[0], content[3] - content[1]) / 2)
    d = (pixels - center) / radius
    r2 = (d**2).sum(1, keepdims=True)

    def residuals(params: np.ndarray) -> np.ndarray:
        court = Court(params[:9].reshape(3, 3), params[9], center, radius)
        gap = np.nan_to_num(court.to_image(world) - pixels, nan=1e3).ravel()
        # Rappels très faibles : échelle de la matrice, et distorsion nulle si les repères n'en disent rien.
        return np.r_[gap, 100 * (np.linalg.norm(params[:9]) - 1), 0.5 * params[9]]

    starts = []
    for k in np.linspace(-0.8, 0.1, 10):
        params = np.r_[_homography(world, d / (1 + k * r2)).ravel(), k]
        starts.append((np.square(residuals(params)).sum(), params))
    best = min(starts, key=lambda s: s[0])[1]
    lower, upper = np.r_[np.full(9, -np.inf), -1.5], np.r_[np.full(9, np.inf), 0.3]
    solution = least_squares(residuals, best, bounds=(lower, upper), x_scale="jac", max_nfev=400).x
    court = Court(solution[:9].reshape(3, 3), float(solution[9]), center, radius)
    errors = np.hypot(*(court.to_image(world) - pixels).T)
    if not np.isfinite(errors).all():
        raise ValueError("Calibration impossible avec ces repères : vérifie qu'aucun n'est inversé.")
    return court, {name: round(float(e), 1) for name, e in zip(points, errors)}
