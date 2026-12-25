"""Apprend la découpe à partir des points vérifiés par l'utilisateur, tous matchs confondus.

Deux petits modèles (régressions logistiques) :
- le tri regarde chaque passage proposé en entier, et écarte ceux qui ressemblent à ce que l'utilisateur supprime ;
- l'autre refait la découpe : il estime à chaque instant si l'on joue, d'après le placement des joueurs, leur vitesse
  et les frappes, quelques secondes avant et après.
Aucun n'est utilisé s'il n'épargne pas nettement des corrections, sur des points mis de côté pendant l'apprentissage.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

from padel.tracks import RATE, WALK, Activity, rallies, speeds, widen

MINIMUM = 20  # points vérifiés avant un premier essai
MATCHES = 10  # les plus récents, pour rester rapide
FOLDS = 5
FRAMES = 30_000  # instants gardés pour l'apprentissage, au plus : au-delà, c'est plus lent sans être meilleur
SHRINK = 0.02  # retient le modèle quand il y a peu de points
WINDOWS = ((-10, -6), (-6, -3.5), (-3.5, -2), (-2, -1), (-1, -0.3), (-0.3, 0.3),
           (0.3, 1), (1, 2), (2, 3.5), (3.5, 6), (6, 10))  # fmt: skip
CHOICES = [(cost, bias) for cost in (0.5, 1.0, 2.0, 3.0) for bias in (-0.7, 0.0, 0.7)]
Spans = list[tuple[float, float]]


# --- Ce que le modèle regarde -----------------------------------------------------------------------


def features(a: Activity) -> np.ndarray:
    """Une ligne par instant : chaque mesure, moyennée sur des fenêtres autour de lui."""
    v = np.minimum(speeds(a.pos), 5)
    known = np.isfinite(v)
    seen = np.maximum(known.sum(1), 1)
    v0 = np.where(known, v, 0)
    columns = [v0.sum(1) / seen, v0.max(1), np.where(known, v, 9).min(1), np.clip(v0 - WALK, 0, 1.5).sum(1) / seen]
    # Distance au filet. À l'engagement, le serveur est au fond et son partenaire au filet.
    depth = np.abs(a.pos[:, :, 1] - 10)
    back, front = np.fmax(depth[:, ::2], depth[:, 1::2]), np.fmin(depth[:, ::2], depth[:, 1::2])
    for x in (back, front, back - front):  # sans distinguer les côtés : le service passe de l'un à l'autre
        columns += [np.fmax(x[:, 0], x[:, 1]), np.fmin(x[:, 0], x[:, 1])]
    if a.sound:
        around = np.r_[-np.inf, a.hits, np.inf]
        k = np.searchsorted(around, a.grid, side="right")
        columns += [np.minimum(a.grid - around[k - 1], 8), np.minimum(around[k] - a.grid, 8)]
        columns.append(np.histogram(a.hits, np.r_[a.grid, a.grid[-1] + 1 / RATE])[0])
    columns.append(a.score)
    x = np.array(columns, float).T
    x = np.where(np.isfinite(x), x, np.nanmean(np.where(np.isfinite(x), x, np.nan), axis=0))
    x = np.nan_to_num(x)
    total, n = np.vstack([np.zeros(x.shape[1]), np.cumsum(x, 0)]), len(x)
    out = []
    for start, end in WINDOWS:
        low = np.clip(np.arange(n) + round(start * RATE), 0, n - 1)
        high = np.maximum(np.clip(np.arange(n) + round(end * RATE) + 1, 1, n), low + 1)
        out.append((total[high] - total[low]) / (high - low)[:, None])
    x = np.hstack(out)
    # Chaque match est comparé à lui-même : une salle plus bruyante ou un jeu plus lent ne décale pas tout.
    return np.clip((x - x.mean(0)) / (x.std(0) + 1e-3), -4, 4).astype(np.float32)


def _bend(x: np.ndarray) -> np.ndarray:
    """Ajoute deux coudes à chaque mesure : « très calme » et « très vif » comptent autrement que la moyenne."""
    return np.hstack([x, np.maximum(x - 0.5, 0), np.maximum(-x - 0.5, 0), np.ones((len(x), 1), np.float32)])


@dataclass
class Model:
    weights: np.ndarray
    cost: float = 1.0  # prix d'un passage du jeu à la pause : plus haut, moins de points mais plus longs
    bias: float = 0.0

    def odds(self, x: np.ndarray) -> np.ndarray:
        """Positif : on joue. Négatif : pause."""
        return _bend(x) @ self.weights

    def rallies(self, a: Activity, sensitivity: float = 0) -> Spans:
        if len(a.grid) < 3 * RATE:
            return []
        return decode(self.odds(features(a)), a.grid, self.cost, self.bias + sensitivity)

    def to_dict(self) -> dict:
        return {"weights": np.round(self.weights.astype(float), 5).tolist(), "cost": self.cost, "bias": self.bias}

    @classmethod
    def from_dict(cls, d: dict) -> "Model":
        return cls(np.array(d["weights"], np.float32), d["cost"], d["bias"])


def fit(x: np.ndarray, playing: np.ndarray) -> Model:
    if len(x) > FRAMES:
        keep = np.linspace(0, len(x) - 1, FRAMES).astype(int)
        x, playing = x[keep], playing[keep]
    x = _bend(x)
    sign = np.where(playing, 1, -1).astype(np.float32)

    def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
        w = w.astype(np.float32)
        margin = np.clip(sign * (x @ w), -30, 30)
        pull = np.r_[SHRINK * w[:-1], 0]
        slope = pull - x.T @ (sign / (1 + np.exp(margin))) / len(x)
        return float(np.logaddexp(0, -margin).mean() + 0.5 * w @ pull), slope.astype(float)

    best = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 150})
    return Model(best.x.astype(np.float32))


def decode(odds: np.ndarray, grid: np.ndarray, cost: float, bias: float) -> Spans:
    """Suite de jeux et de pauses la plus probable, sachant que chaque changement coûte `cost`."""
    gains = ((np.clip(odds, -4, 4) + bias) / RATE).tolist()
    rest, play, back = 0.0, -cost, []
    for gain in gains:
        back.append((play > rest, play >= rest - cost))  # vient-on du jeu ?
        rest, play = max(rest, play), max(play, rest - cost) + gain
    state, spans, last = play > rest, [], None
    for i in range(len(gains) - 1, -1, -1):
        if state and last is None:
            last = i
        previous = back[i][state]
        if last is not None and (not previous or i == 0):
            if state:
                spans.append((float(grid[i]), float(grid[last])))
            last = None
        state = previous
    return [s for s in reversed(spans) if s[1] - s[0] >= 0.6]


# --- Trier les passages proposés --------------------------------------------------------------------

LOST = 3  # perdre un vrai point coûte autant que supprimer 3 passages en trop
HOLD = 3.0  # retient le tri quand il y a peu d'exemples


def _over(x: np.ndarray, low: int, high: int, measure=np.mean) -> float:
    """Mesure de x[low:high], sans les instants où l'on ne sait pas."""
    x = x[max(low, 0) : max(high, low + 1, 1)]
    x = x[np.isfinite(x)]
    return float(measure(x)) if len(x) else np.nan


def traits(a: Activity, spans: Spans) -> np.ndarray:
    """Une ligne par passage : ce qui distingue un point d'une balle qu'on va chercher ou d'un changement de côté."""
    v = np.minimum(speeds(a.pos), 5)
    known = np.isfinite(v)
    seen = np.maximum(known.sum(1), 1)
    v0 = np.where(known, v, 0)
    mean = v0.sum(1) / seen
    jolts = np.abs(np.diff(v0, axis=0, prepend=v0[:1])).sum(1) * RATE / seen
    depth = np.abs(a.pos[:, :, 1] - 10)
    apart = [np.abs(a.pos[:, k, 0] - a.pos[:, k + 1, 0]) for k in (0, 2)]  # entre partenaires
    rows = []
    for start, end in spans:
        i, j = np.searchsorted(a.grid, [start, end])
        j = max(j, i + 2)
        each = np.sort([_over(v[:, slot], i, j) for slot in range(4)])  # du plus calme au plus actif
        row = [np.log1p(end - start), _over(mean, i, j), _over(mean, i, j, np.max), _over(jolts, i, j)]
        row += [each[0], np.nanmax(each) - each[0] if np.isfinite(each[0]) else np.nan]
        # Avant de servir on attend, et chacun est à sa place ; après le point on relâche.
        row += [_over(mean, i - 4 * RATE, i - 1), _over(mean, i - 2 * RATE, i + 1, np.min), _over(mean, j, j + 4 * RATE)]
        row += sorted(_over(depth[:, slot], i - RATE, i + RATE, np.median) for slot in range(4))
        row += [_over(x, i, j) for x in apart] + [_over(depth.ravel(), 4 * i, 4 * j, np.std)]
        row += [_over(a.score, i, j), _over(a.score, i, j, np.max)]
        if a.sound:
            hits = a.hits[(a.hits >= start - 0.1) & (a.hits <= end + 0.1)]
            waits = np.diff(np.r_[start, hits, end])
            row += [np.log1p(len(hits)), len(hits) / (end - start + 1), waits.max(), np.median(waits)]
        rows.append(row)
    return np.array(rows, float).reshape(len(spans), -1)


@dataclass
class Sieve:
    """Reconnaît les passages qui ne sont pas du jeu."""

    weights: np.ndarray
    mean: np.ndarray
    spread: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, real: np.ndarray) -> "Sieve":
        known = np.isfinite(x)
        count = np.maximum(known.sum(0), 1)
        mean = np.where(known, x, 0).sum(0) / count
        spread = np.sqrt((np.where(known, x - mean, 0) ** 2).sum(0) / count) + 1e-3
        sieve = cls(np.zeros(x.shape[1] + 1), mean, spread)
        z, sign = sieve._scale(x), np.where(real, 1, -1)

        def loss(w: np.ndarray) -> tuple[float, np.ndarray]:
            margin, pull = np.clip(sign * (z @ w), -30, 30), np.r_[HOLD * w[:-1], 0]
            return np.logaddexp(0, -margin).sum() + 0.5 * w @ pull, pull - z.T @ (sign / (1 + np.exp(margin)))

        sieve.weights = minimize(loss, sieve.weights, jac=True, method="L-BFGS-B").x
        return sieve

    def _scale(self, x: np.ndarray) -> np.ndarray:
        z = np.clip((x - self.mean) / self.spread, -4, 4)
        return np.c_[np.where(np.isfinite(z), z, 0), np.ones(len(x))]  # une mesure inconnue ne penche d'aucun côté

    def real(self, x: np.ndarray) -> np.ndarray:
        """Ce passage est-il du jeu ? Dans le doute, oui : le supprimer coûte moins que d'avoir perdu un point."""
        return self._scale(x) @ self.weights > -np.log(LOST)

    def keep(self, a: Activity, spans: Spans) -> Spans:
        return [s for s, real in zip(spans, self.real(traits(a, spans))) if real] if spans else []

    def to_dict(self) -> dict:
        return {k: np.round(getattr(self, k), 6).tolist() for k in ("weights", "mean", "spread")}

    @classmethod
    def from_dict(cls, d: dict) -> "Sieve":
        return cls(*(np.array(d[k]) for k in ("weights", "mean", "spread")))


# --- Ce que l'utilisateur lui apprend ---------------------------------------------------------------


@dataclass
class Lesson:
    """Les points validés d'un match, et les intervalles où tout a été vérifié."""

    activity: Activity
    around: tuple[float, float]  # marges de ce match
    sensitivity: float
    truth: Spans
    regions: Spans
    t: np.ndarray = field(init=False)
    x: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        # Ce qui n'a pas été vérifié ne sert à rien ici, et pèserait lourd sur plusieurs matchs.
        t = self.activity.grid
        near = slice(*np.searchsorted(t, [self.regions[0][0] - 15, self.regions[-1][1] + 15]))
        self.t, self.x = t[near], features(self.activity)[near]

    def frames(self) -> tuple[np.ndarray, np.ndarray]:
        """À chaque instant : joue-t-on, et le sait-on vraiment ?"""
        t = self.t
        playing, known = np.zeros(len(t), bool), np.zeros(len(t), bool)
        for a, b in self.regions:
            known |= (t >= a) & (t <= b)
        for a, b in self.truth:
            part = min(1, max(0, b - a - 1) / max(sum(self.around), 1e-6))
            playing |= (t >= a + part * self.around[0]) & (t <= b - part * self.around[1])
        for (_, end), (start, _) in zip(self.truth, self.truth[1:]):
            if start - end < 0.3:  # coupé en deux au même instant : la pause est là, sa longueur est inconnue
                known &= (abs(t - end) < 1) | (abs(t - end) > 4)
                playing &= abs(t - end) >= 1
        return playing, known


def lesson(a: Activity, around: tuple[float, float], sensitivity: float, points: list[dict]) -> Lesson | None:
    """Une suite de points vérifiés sans en sauter dit aussi ce qui manque ou est en trop entre eux."""
    if len(a.grid) < 3 * RATE:
        return None
    low, high = float(a.grid[0]), float(a.grid[-1])
    points = [p for p in points if p["start"] > low - 5 and p["end"] < high + 5]
    truth, regions, going = [], [], False
    for p in points:
        if p["status"] != "propose":
            if going:
                regions[-1] = (regions[-1][0], max(regions[-1][1], p["end"]))
            else:
                regions.append((low if p is points[0] else p["start"], p["end"]))
            if p["status"] == "valide":
                truth.append((p["start"], p["end"]))
        going = p["status"] != "propose"
    return Lesson(a, around, sensitivity, truth, regions) if truth else None


def corrections(spans: Spans, known: Lesson) -> np.ndarray:
    """Ce qu'il aurait fallu reprendre à la main pour chaque point validé, si `spans` avait été proposé."""
    truth, cost = known.truth, np.zeros(len(known.truth))
    touching = [[i for i, (a, b) in enumerate(spans) if min(b, d) - max(a, c) > 0.3] for c, d in truth]
    for k, (start, end) in enumerate(truth):
        mine = touching[k]
        if not mine:
            cost[k] = 3  # l'ajouter, puis placer son début et sa fin
            continue
        joined = [k > 0 and mine[0] in touching[k - 1], k + 1 < len(truth) and mine[-1] in touching[k + 1]]
        # Coupé en deux au même instant, sans retouche : cette borne ne dit pas où le point commence ou finit.
        rough = [k > 0 and start - truth[k - 1][1] < 0.3, k + 1 < len(truth) and truth[k + 1][0] - end < 0.3]
        cost[k] = len(mine) - 1 + 2 * joined[0]  # fusionner ; ou couper, puis retirer la pause
        extras = start - spans[mine[0]][0], spans[mine[-1]][1] - end
        for extra, one, two in zip(extras, joined, rough):
            if not one and not two:  # un bout de point perdu est pire qu'un bout de pause gardé
                cost[k] += np.clip((extra - 1.5) / 4 if extra > 0 else -extra - 0.3, 0, 1)
    middles, seen = np.array([(a + b) / 2 for a, b in truth]), {i for mine in touching for i in mine}
    for i, (a, b) in enumerate(spans):
        if i not in seen and any(a >= low - 1 and b <= high + 1 for low, high in known.regions):
            cost[np.argmin(abs(middles - (a + b) / 2))] += 1  # à supprimer
    return cost


def judged(spans: Spans, known: Lesson) -> np.ndarray:
    """Pour chaque passage : 1 si c'est du jeu, 0 si l'utilisateur n'en a pas voulu, -1 si on ne sait pas."""
    out = np.full(len(spans), -1)
    for i, (a, b) in enumerate(spans):
        common, point = max(((min(b, d) - max(a, c), d - c) for c, d in known.truth), default=(0, 1))
        if common > 0.3:
            # Ne toucher que la marge d'un point ne suffit pas à être du jeu.
            out[i] = 1 if common > 0.5 * (b - a) or common > 0.3 * point else -1
        elif any(a >= low - 1 and b <= high + 1 for low, high in known.regions):
            out[i] = 0
    return out


def _sort(lessons: list[Lesson], found: list[Spans], report: dict) -> list[Spans]:
    """Apprend à écarter les passages qui ne sont pas du jeu. Rend ce qu'il en resterait, chacun jugé sans avoir servi."""
    x = np.concatenate([traits(k.activity, spans) for k, spans in zip(lessons, found) if spans] or [np.zeros((0, 1))])
    label = np.concatenate([judged(spans, k) for k, spans in zip(lessons, found)])
    fold, stays = np.arange(len(x)) * FOLDS // max(len(x), 1), np.ones(len(x), bool)
    for f in range(FOLDS):
        used = (fold != f) & (label >= 0)
        if min((label[used] == 0).sum(), (label[used] == 1).sum()) >= 4:
            stays[fold == f] = Sieve.fit(x[used], label[used] == 1).real(x[fold == f])
    extra, removed, lost = (int(n) for n in ((label == 0).sum(), (~stays & (label == 0)).sum(), (~stays & (label == 1)).sum()))
    report |= {"extra": extra, "removed": removed, "lost": lost}
    if removed - LOST * lost < max(3, 0.25 * extra):
        return found
    report["sieve"] = Sieve.fit(x[label >= 0], label[label >= 0] == 1).to_dict()
    ends = np.cumsum([0, *(len(spans) for spans in found)])
    return [[s for s, ok in zip(spans, stays[a:b]) if ok] for spans, a, b in zip(found, ends, ends[1:])]


def nothing(count: int = 0) -> dict:
    return {"points": count, "before": None, "after": None, "model": None, "sieve": None, "extra": 0, "removed": 0, "lost": 0}


def learn(lessons: list[Lesson]) -> dict:
    """Apprend de ces matchs (tous avec le son, ou tous sans). `sieve` et `model` restent vides s'ils n'aident pas."""
    count = sum(len(x.truth) for x in lessons)
    report = nothing(count)
    if count < MINIMUM:
        return report
    found = [rallies(x.activity, x.sensitivity) for x in lessons]
    usual, sorted_ = (
        np.concatenate([corrections(widen(spans, x.around), x) for spans, x in zip(way, lessons)])
        for way in (found, _sort(lessons, found, report))
    )
    # Chaque cinquième des points est jugé par un modèle qui a appris sur les quatre autres.
    fold = np.arange(count) * FOLDS // count
    frames, owner, k = [x.frames() for x in lessons], [], 0
    for x in lessons:
        middles = np.array([(a + b) / 2 for a, b in x.truth])
        owner.append(fold[k + np.searchsorted((middles[1:] + middles[:-1]) / 2, x.t)])
        k += len(middles)
    odds = [np.zeros(len(x.x)) for x in lessons]
    for f in range(FOLDS):
        model = _fit(lessons, frames, [o != f for o in owner])
        for x, out, o in zip(lessons, odds, owner):
            out[o == f] = model.odds(x.x[o == f])
    costs = {}
    for choice in CHOICES:
        found = [corrections(widen(decode(o, x.t, *choice), x.around), x) for o, x in zip(odds, lessons)]
        costs[choice] = np.concatenate(found)
    aside = sum(min(costs.values(), key=lambda c: c[fold != f].sum())[fold == f].sum() for f in range(FOLDS))
    report |= {"before": round(float(usual.sum()), 1), "after": round(float(aside), 1)}
    if aside < 0.85 * min(usual.sum(), sorted_.sum()) - 1:
        model = _fit(lessons, frames, [np.ones(len(x.x), bool) for x in lessons])
        model.cost, model.bias = min(CHOICES, key=lambda c: costs[c].sum())
        report |= {"model": model.to_dict(), "sieve": None}
    elif report["sieve"]:
        report["after"] = round(float(sorted_.sum()), 1)
    return report


def _fit(lessons: list[Lesson], frames: list[tuple[np.ndarray, np.ndarray]], chosen: list[np.ndarray]) -> Model:
    keep = [known & c for (_, known), c in zip(frames, chosen)]
    return fit(
        np.concatenate([x.x[k] for x, k in zip(lessons, keep)]),
        np.concatenate([playing[k] for (playing, _), k in zip(frames, keep)]),
    )
