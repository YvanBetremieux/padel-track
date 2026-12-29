"""Suivi des 4 joueurs, découpe en points et identité, à partir des détections."""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d
from scipy.optimize import linear_sum_assignment

from padel.court import NET, WIDTH

SLOTS = 4  # 0 et 1 : côté proche ; 2 et 3 : côté opposé
RATE = 5  # pas de la grille régulière utilisée pour l'activité, en Hz
WALK = 1.6  # m/s : au-delà, on court
SILENCE = 6  # secondes sans aucune frappe : ce n'est plus un échange
LOB = 3.3  # secondes entre deux frappes, au plus : au-delà, la suivante n'est plus de cet échange
LULL = 4.5  # secondes de calme possibles au milieu d'un échange ; entre deux points, il y en a davantage


@dataclass
class Tracks:
    t: np.ndarray  # (n,)
    box: np.ndarray  # (n, 4, 4), NaN si le joueur n'est pas vu
    pos: np.ndarray  # (n, 4, 2), en mètres
    lab: np.ndarray  # (n, 4, 3)
    conf: np.ndarray  # (n, 4)

    def save(self, path) -> None:
        """Écrit à côté puis remplace : la page peut lire ce fichier au même moment."""
        partial = Path(path).with_suffix(".partiel.npz")
        np.savez_compressed(partial, **self.__dict__)
        partial.replace(path)

    def before(self, t: float) -> "Tracks":
        n = int(np.searchsorted(self.t, t))
        return Tracks(**{name: value[:n] for name, value in self.__dict__.items()})

    @classmethod
    def load(cls, path) -> "Tracks":
        with np.load(path) as data:
            return cls(**{name: data[name] for name in data.files})


def follow(frames: list[tuple[float, list[dict]]]) -> Tracks:
    """Suivi des 4 joueurs sur toutes ces images."""
    return Follower().add(frames)


class Follower:
    """Relie les détections image par image : 2 emplacements par côté, au plus proche en position et en couleur.

    Les images arrivent dans l'ordre, en plusieurs fois si besoin : ce qui est déjà suivi ne change plus.
    """

    def __init__(self) -> None:
        # Départ : un joueur à gauche et un à droite de chaque côté.
        self.last = np.array([[3, 4], [7, 4], [3, 16], [7, 16]], float)
        self.color = np.full((SLOTS, 3), np.nan)
        self.seen = np.full(SLOTS, -np.inf)
        self.tracks: Tracks | None = None

    def add(self, frames: list[tuple[float, list[dict]]]) -> Tracks:
        new = _extend(frames, self.last, self.color, self.seen)
        if self.tracks is None:
            self.tracks = new
        elif frames:
            pairs = zip(self.tracks.__dict__.items(), new.__dict__.values())
            self.tracks = Tracks(**{name: np.concatenate([old, more]) for (name, old), more in pairs})
        return self.tracks


def _extend(frames: list[tuple[float, list[dict]]], last: np.ndarray, color: np.ndarray, seen: np.ndarray) -> Tracks:
    """Suit ces images à partir de la dernière position, couleur et date de chacun, qu'elle met à jour sur place."""
    n = len(frames)
    out = Tracks(
        np.array([t for t, _ in frames], float),
        np.full((n, SLOTS, 4), np.nan),
        np.full((n, SLOTS, 2), np.nan),
        np.full((n, SLOTS, 3), np.nan),
        np.full((n, SLOTS), np.nan),
    )
    for i, (t, people) in enumerate(frames):
        if not people:
            continue
        p = np.array([[d["x"], d["y"]] for d in people])
        c = np.array([d["lab"] for d in people])
        conf = np.array([d["conf"] for d in people])
        lost = np.minimum(t - seen, 5)
        cost = np.hypot(*(last[:, None] - p[None]).transpose(2, 0, 1))
        # Plus un joueur est perdu depuis longtemps, moins sa dernière position compte.
        reach = 1.2 + 7 * lost
        cost = np.where(cost > reach[:, None], 6 + cost, cost / (1 + lost[:, None]))
        cost += np.nan_to_num(np.linalg.norm(color[:, None] - c[None], axis=2)) * 0.03 + 1.5 * (1 - conf)
        # Chacun reste de son côté du filet pendant un échange ; petite tolérance pour l'imprécision au filet.
        beyond = np.r_[[p[:, 1] - NET] * 2, [NET - p[:, 1]] * 2]
        cost += np.where(beyond > 0.8, 1e3, 4 * np.maximum(beyond, 0))
        for slot, k in zip(*linear_sum_assignment(cost)):
            if cost[slot, k] >= 500 or (cost[slot, k] > 6 and lost[slot] < 0.8):
                continue
            out.box[i, slot], out.pos[i, slot] = people[k]["box"], p[k]
            out.lab[i, slot], out.conf[i, slot] = c[k], conf[k]
            color[slot] = c[k] if np.isnan(color[slot]).any() else 0.9 * color[slot] + 0.1 * c[k]
            last[slot], seen[slot] = p[k], t
    return out


def smooth(tracks: Tracks, max_gap: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Positions lissées sur une grille régulière. Les trous courts sont comblés, les longs restent à NaN."""
    grid = np.arange(tracks.t[0], tracks.t[-1] + 1e-9, 1 / RATE)
    pos = np.full((len(grid), SLOTS, 2), np.nan)
    for slot in range(SLOTS):
        ok = np.isfinite(tracks.pos[:, slot, 0])
        if ok.sum() < 5:
            continue
        t = tracks.t[ok]
        right = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
        hole = (t[right] - t[right - 1] > max_gap) | (grid < t[0]) | (grid > t[-1])
        for axis in range(2):
            line = np.interp(grid, t, tracks.pos[ok, slot, axis])
            line = gaussian_filter1d(median_filter(line, 3, mode="nearest"), 0.2 * RATE)
            pos[:, slot, axis] = np.where(hole, np.nan, line)
    return grid, pos


def speeds(pos: np.ndarray) -> np.ndarray:
    """Vitesse de chaque joueur en m/s, plafonnée : au-delà c'est une erreur de suivi."""
    if len(pos) < 2:
        return np.zeros(pos.shape[:2])
    return np.minimum(np.hypot(*np.moveaxis(np.gradient(pos, 1 / RATE, axis=0), 2, 0)), 7)


def _scaled(x: np.ndarray) -> np.ndarray:
    low, mid, high = np.percentile(x, [10, 50, 90])
    return (x - mid) / max(high - low, 1e-6)


def _otsu(x: np.ndarray) -> float:
    """Seuil qui sépare au mieux les valeurs en deux groupes."""
    s = np.sort(x)
    n = np.arange(1, len(s))
    left = np.cumsum(s)[:-1] / n
    right = (s.sum() - np.cumsum(s)[:-1]) / (len(s) - n)
    best = int(np.argmax(n * (len(s) - n) * (left - right) ** 2))
    return float((s[best] + s[best + 1]) / 2)


@dataclass
class Activity:
    """Ce qui distingue le jeu des pauses, sur une grille régulière à partir du début du match."""

    grid: np.ndarray  # secondes
    pos: np.ndarray  # positions lissées des 4 joueurs, en mètres
    score: np.ndarray  # courses des joueurs, plus densité des frappes s'il y a du son
    pace: np.ndarray  # vitesse moyenne des joueurs, en m/s
    hits: np.ndarray | None  # instants des frappes, si le son est exploitable

    @property
    def sound(self) -> bool:
        return self.hits is not None

    def backwards(self) -> "Activity":
        """Le même match, le temps à l'envers (instants négatifs)."""
        hits = -self.hits[::-1] if self.sound else None
        return Activity(-self.grid[::-1], self.pos[::-1], self.score[::-1], self.pace[::-1], hits)


def activity(tracks: Tracks, hits: np.ndarray | None, begin: float = 0) -> Activity:
    grid, pos = smooth(tracks)
    # L'échauffement est retiré avant tout calcul : ses échanges continus fausseraient le seuil du match.
    grid, pos = grid[grid >= begin], pos[grid >= begin]
    if len(grid) < 3 * RATE:
        return Activity(grid, pos, np.zeros(len(grid)), np.zeros(len(grid)), None)
    v = speeds(pos)
    known = np.isfinite(v)
    seen = np.maximum(known.sum(1), 1)
    # Entre deux points on marche autant qu'en jeu : seules les accélérations au-delà de la marche comptent.
    runs = np.where(known, np.clip(v - WALK, 0, 1.5), 0).sum(1) / seen
    score = _scaled(uniform_filter1d(runs, int(2.4 * RATE)))
    count = np.histogram(hits, np.r_[grid, grid[-1] + 1 / RATE])[0].astype(float) if hits is not None else np.zeros(1)
    sound = count.sum() > max(10, 0.03 * (grid[-1] - grid[0]))
    if sound:
        score = score + _scaled(uniform_filter1d(count, int(3 * RATE)))
    pace = uniform_filter1d(np.where(known, np.minimum(v, 3), 0).sum(1) / seen, 3)
    return Activity(grid, pos, score, pace, np.sort(hits) if sound else None)


def _threshold(a: Activity, sensitivity: float) -> float:
    """Au-dessus de ce score, on joue."""
    low = np.percentile(a.score, 10)
    return low + (0.42 - 0.22 * sensitivity) * (_otsu(a.score) - low)


def cores(a: Activity, sensitivity: float = 0) -> list[tuple[int, int]]:
    """Cœur de chaque échange, en indices de la grille. Un creux court (lob, balle calme) ne coupe pas l'échange."""
    if len(a.score) < 3 * RATE or np.ptp(a.score) < 1e-6:
        return []
    threshold = _threshold(a, sensitivity)
    active = a.score > threshold - 0.08
    if a.sound:
        # Personne n'échange aussi longtemps sans frapper : on marche, on court après une balle, on change de côté.
        around = np.r_[-np.inf, a.hits, np.inf]
        after = np.searchsorted(around, a.grid, side="right")
        silent = around[after] - around[after - 1] > SILENCE
        active &= ~(silent & (np.minimum(around[after] - a.grid, a.grid - around[after - 1]) > 1))
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    merged: list[list[int]] = []
    for start, end in zip(edges[::2], edges[1::2]):
        if a.score[start:end].max() <= threshold + 0.08:
            continue
        if merged and start - merged[-1][1] < LULL * RATE and not (a.sound and _quiet(a, merged[-1][1], start)):
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(int(start), int(end)) for start, end in merged if (end - start) / RATE >= 1.2]


REST = 5.0  # secondes : un reste d'extrait plus court n'est que la fin de la pause


def another(a: Activity, start: float, end: float, before: float = 0) -> float | None:
    """Où commence l'autre point dans [start, end], le reste d'un extrait qui en contenait deux ?

    Rend None s'il n'y a que de la pause. Dans le doute, garde tout le reste : un point en trop s'efface d'une touche.
    """
    i, j = np.searchsorted(a.grid, [start, end])
    if end - start < REST or j - i < 2 * RATE:
        return None
    playing = a.score[i:j] > _threshold(a, -1)
    edges = np.flatnonzero(np.diff(np.r_[0, playing.astype(int), 0]))
    runs = [(x, y) for x, y in zip(edges[::2], edges[1::2]) if y - x >= 1.2 * RATE]
    # On marche ou on ramasse la balle juste après le premier point : l'autre vient après un creux.
    later = [x for x, y in runs if x > 0]
    if not later:
        return start if runs and runs[0][1] >= REST * RATE else None
    serve = later[0]
    still = np.flatnonzero(a.pace[i + max(0, serve - 4 * RATE) : i + serve + 3] < 0.45)
    if len(still):
        serve = min(serve, max(0, serve - 4 * RATE) + int(still[-1]))
    opening = float(a.grid[i + serve])
    if a.sound:
        opening = _to_the_hits(a.hits, opening, opening)[0]
    return max(start, opening - before)


def _quiet(a: Activity, start: int, end: int) -> bool:
    """Ce creux fait-il partie d'un long silence ?"""
    middle = a.grid[(start + end) // 2]
    k = np.searchsorted(a.hits, middle)
    return k in (0, len(a.hits)) or a.hits[k] - a.hits[k - 1] > SILENCE


def _to_the_hits(hits: np.ndarray, start: float, end: float) -> tuple[float, float]:
    """Étend un échange aux frappes qui le prolongent, sans aller loin : les voisins jouent aussi."""
    first, last = start, end
    for hit in hits[(hits > end) & (hits < end + LOB)]:
        if hit - last > LOB:
            break
        last = float(hit)
    for hit in hits[(hits > start - LOB) & (hits < start)][::-1]:
        if first - hit > LOB:
            break
        first = float(hit)
    return first, last


def margins(sound: bool) -> tuple[float, float]:
    """Secondes gardées avant l'engagement et après le point. Sans le son, la dernière balle est plus dure à situer."""
    return 1.5, 2.0 if sound else 3.0


def split_rallies(
    a: Activity, sensitivity: float = 0, around: tuple[float, float] | None = None
) -> list[tuple[float, float]]:
    """Découpe en points, de l'engagement à la balle morte.

    `sensitivity` va de -1 (sépare plus, quitte à couper ou manquer) à 1 (garde plus, quitte à coller deux points).
    """
    return widen(rallies(a, sensitivity), around or margins(a.sound))


def rallies(a: Activity, sensitivity: float = 0) -> list[tuple[float, float]]:
    """Échanges sans marge, de l'engagement à la dernière balle : d'après les services, s'ils se lisent bien."""
    from padel import serves  # ici : il se sert de ce module

    points = serves.read(a, sensitivity)
    return serves.spans(points) if serves.legible(points) else exchanges(a, sensitivity)


def exchanges(a: Activity, sensitivity: float = 0) -> list[tuple[float, float]]:
    """Échanges d'après la seule agitation des joueurs, et les frappes s'il y a du son."""
    spans = []
    for start, end in cores(a, sensitivity):
        # Avant de servir, tout le monde attend presque immobile : le point part de la fin de cette attente.
        first = max(0, start - 4 * RATE)
        still = np.flatnonzero(a.pace[first : start + 3] < 0.45)
        serve = min(start, first + int(still[-1])) if len(still) else start
        opening, closing = float(a.grid[serve]), float(a.grid[min(end, len(a.grid) - 1)])
        if a.sound:
            opening, closing = _to_the_hits(a.hits, opening, closing)
        spans.append((opening, closing))
    return spans


def widen(spans: list[tuple[float, float]], around: tuple[float, float]) -> list[tuple[float, float]]:
    """Ajoute les marges avant et après. Deux points trop proches se partagent l'espace."""
    spans = [[max(0.0, a - around[0]), b + around[1]] for a, b in spans]
    for one, two in zip(spans, spans[1:]):
        if two[0] < one[1]:
            one[1] = two[0] = (one[1] + two[0]) / 2
    return [(round(x, 2), round(y, 2)) for x, y in spans]


def unfinished(a: Activity, start: float, end: float, sensitivity: float = 0) -> tuple[bool, bool]:
    """Les points qui touchent [start, end] sont-ils coupés par le début ou par la fin de ce qui a été analysé ?"""
    inside = [(x, y) for x, y in cores(a, sensitivity) if a.grid[x] < end and a.grid[min(y, len(a.grid) - 1)] > start]
    if not inside:
        return False, False
    # Une pause plus longue qu'un creux est la seule preuve que le point est fini, ou pas encore commencé.
    return inside[0][0] < LULL * RATE, inside[-1][1] > len(a.grid) - LULL * RATE


def compare(proposed: list[tuple[float, float]], truth: list[tuple[float, float]]) -> dict:
    """Points trouvés, manqués et en trop. Trouvé : recouvrement d'au moins 50 % (intersection sur union)."""
    free = list(proposed)
    found, gaps = 0, []
    for a, b in truth:
        scores = [(min(b, d) - max(a, c)) / (max(b, d) - min(a, c)) for c, d in free]
        if scores and max(scores) >= 0.5:
            c, d = free.pop(int(np.argmax(scores)))
            gaps += [abs(a - c), abs(b - d)]
            found += 1
    return {
        "vrais": len(truth),
        "trouves": found,
        "manques": len(truth) - found,
        "en_trop": len(free),
        "ecart_moyen_s": round(float(np.mean(gaps)), 2) if gaps else None,
    }


OPENING = 12.0  # secondes : qui est où se lit au début de l'extrait. Ensuite, on a pu y changer de côté


def _features(tracks: Tracks, start: float, end: float) -> np.ndarray:
    """Par emplacement : couleur Lab du torse (clarté réduite de moitié) et place habituelle, vue du joueur."""
    rows = slice(*np.searchsorted(tracks.t, [start, min(end, start + OPENING)]))
    out = np.full((SLOTS, 4), np.nan)
    for slot in range(SLOTS):
        ok = np.isfinite(tracks.pos[rows, slot, 0])
        if ok.sum() < 3:
            continue
        color = np.median(tracks.lab[rows, slot][ok], axis=0) * [0.5, 1, 1]
        x = np.median(tracks.pos[rows, slot, 0][ok])
        out[slot] = [*color, x if slot < 2 else WIDTH - x]
    return out


SIGMA = np.array([12, 12, 12, 2.5])  # écarts tolérés : couleur, puis mètres


def _cost(feature: np.ndarray, profile: np.ndarray) -> float:
    gap = (feature - profile) / SIGMA
    return float(np.minimum(np.nansum(gap**2), 12)) if np.isfinite(gap).any() else 1.0


def identify(tracks: Tracks, points: list[dict], keep_teams: bool = False) -> None:
    """Associe les emplacements aux joueurs 1-2 (équipe A) et 3-4 (équipe B), et repère les changements de côté.

    Complète chaque point avec `near_team`, `near_swap`, `far_swap`. L'équipe A est celle qui commence côté
    proche, le joueur 1 celui qui y joue le plus souvent à gauche. Les points `locked` ne sont pas modifiés ;
    ceux déjà validés gardent leur côté, et guident leurs voisins. `doubt` marque les changements de côté où deux
    partenaires ont pu être pris l'un pour l'autre : 1 pour les joueurs 1 et 2, 2 pour les joueurs 3 et 4.
    """
    if not points:
        return
    features = [_features(tracks, p["start"], p["end"]) for p in points]
    said = {i: (p["near_team"], p["near_swap"], p["far_swap"]) for i, p in enumerate(points) if p.get("named")}
    first = np.nanmedian(np.array(features[:3]), axis=0) if np.isfinite(features[0]).any() else features[0]
    profile = np.full((4, 4), np.nan)
    for team, slots in enumerate(([0, 1], [2, 3])):
        # Vu du joueur : la gauche du terrain est à x petit des deux côtés après retournement.
        order = sorted(slots, key=lambda s: np.nan_to_num(first[s, 3], nan=5.0 + s))
        profile[2 * team : 2 * team + 2] = first[order]

    def pair(feature, slots, team):
        straight = _cost(feature[slots[0]], profile[2 * team]) + _cost(feature[slots[1]], profile[2 * team + 1])
        crossed = _cost(feature[slots[0]], profile[2 * team + 1]) + _cost(feature[slots[1]], profile[2 * team])
        return (crossed, True) if crossed < straight else (straight, False)

    for _ in range(6):
        near = [[pair(f, (0, 1), 0), pair(f, (0, 1), 1)] for f in features]
        far = [[pair(f, (2, 3), 1), pair(f, (2, 3), 0)] for f in features]
        if keep_teams:
            state = [p["near_team"] - 1 for p in points]
        else:
            cost = np.array([[near[i][s][0] + far[i][s][0] for s in (0, 1)] for i in range(len(points))])
            for i, point in enumerate(points):
                if point.get("locked") or point.get("status") == "valide":
                    cost[i, 2 - point["near_team"]] += 1e6
            state = _viterbi(cost)
        samples: list[list] = [[], [], [], []]
        for i, (point, s) in enumerate(zip(points, state)):
            if not point.get("locked"):
                point.update(near_team=s + 1, near_swap=bool(near[i][s][1]), far_swap=bool(far[i][s][1]))
            for slot, player in enumerate(players_of(point)):
                if np.isfinite(features[i][slot]).all():
                    samples[player - 1].append(features[i][slot])
        updated = np.array([np.median(s, axis=0) if s else profile[k] for k, s in enumerate(samples)])
        if np.allclose(updated, profile, equal_nan=True):
            break
        profile = updated
    for i, (near_team, *swaps) in said.items():  # ce que quelqu'un a dit reste, tant que son équipe est du même côté
        if points[i]["near_team"] != near_team:
            points[i]["named"] = 0
        for team in (1, 2):
            if points[i]["named"] & team:
                points[i][("near_swap", "far_swap")[team != near_team]] = swaps[team != near_team]
    _name(points, np.array(features))


SHADE = 4.0  # d'un côté à l'autre du terrain, l'écart de couleur entre deux partenaires varie d'autant
KEEP = 2.5  # deux partenaires gardent presque toujours leur place, gauche ou droite : 12 fois sur 13
UNSURE = 2.0  # en dessous, la couleur et la place se contredisent sans vainqueur net


def _sort_out(pairs: np.ndarray) -> np.ndarray:
    """Entre deux changements de côté : pour chaque point, le premier emplacement est-il le joueur de droite ?"""
    second = np.nan_to_num(pairs[:, 0, 3], nan=WIDTH / 2) > np.nan_to_num(pairs[:, 1, 3], nan=WIDTH / 2)
    rows = np.arange(len(pairs))
    for _ in range(6):
        left, right = pairs[rows, second * 1], pairs[rows, 1 - second]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            who = np.nanmedian(left, 0), np.nanmedian(right, 0)
        fresh = np.array([_cost(a, who[1]) + _cost(b, who[0]) < _cost(a, who[0]) + _cost(b, who[1]) for a, b in pairs])
        if (fresh == second).all():
            break
        second = fresh
    return second


def _name(points: list[dict], features: np.ndarray) -> None:
    """Qui est qui dans chaque équipe, d'un changement de côté à l'autre.

    Entre deux changements, la place et la couleur suffisent. Au changement, la place ne prouve rien : deux partenaires
    ont pu l'échanger. L'écart de couleur entre les deux, mesuré sur tous les points, dit alors s'il faut les inverser.
    """
    cuts = [0, *(i for i in range(1, len(points)) if points[i]["near_team"] != points[i - 1]["near_team"]), len(points)]
    for point in points:
        point["doubt"] = 0
    for team in (1, 2):
        known, weight, crossed = np.zeros(3), np.zeros(3), False  # crossed : le joueur de gauche est le second de l'équipe
        for a, b in zip(cuts, cuts[1:]):
            near = points[a]["near_team"] == team
            pairs, swap = features[a:b, :2] if near else features[a:b, 2:], "near_swap" if near else "far_swap"
            second = _sort_out(pairs)
            sign = np.where(second, -1, 1)[:, None]
            gaps = (pairs[:, 0, :3] - pairs[:, 1, :3]) * sign
            gaps = gaps[np.isfinite(gaps).all(1)]
            gap = np.median(gaps, 0) if len(gaps) else np.zeros(3)
            spread = SHADE**2 + 1.6 * gaps.var(0) / len(gaps) if len(gaps) > 2 else np.full(3, 1e6)
            told = [i for i in range(a, b) if (points[i].get("named") or 0) & team]  # quelqu'un l'a dit
            if told:
                says = {i: bool(points[i][swap]) != bool(second[i - a]) for i in told}
                crossed = says[told[-1]]
            else:
                says, before = {}, crossed
                proof = 2 * float((gap * known / np.maximum(weight, 1e-9) / (spread + 1 / np.maximum(weight, 1e-9))).sum()) if weight.any() else 0.0
                trust = proof + (-KEEP if before else KEEP) if a else KEEP
                crossed = trust < 0
                if abs(trust) < UNSURE:
                    points[a]["doubt"] |= team
            for i in range(a, b):
                if i not in says and not points[i].get("locked"):
                    side = says[min(told, key=lambda k: abs(k - i))] if told else crossed
                    points[i][swap] = bool(second[i - a]) != side
            known, weight = known + (-gap if crossed else gap) / spread, weight + 1 / spread


def _viterbi(cost: np.ndarray, switch: float = 6) -> list[int]:
    """Suite de côtés la plus probable, un changement devant être nettement justifié."""
    total, back = cost[0] + [0, switch], []
    for row in cost[1:]:
        stay, move = total, total[::-1] + switch
        back.append(np.where(move < stay, [1, 0], [0, 1]))
        total = np.minimum(stay, move) + row
    state = [int(np.argmin(total))]
    for step in reversed(back):
        state.append(int(step[state[-1]]))
    return state[::-1]


def players_of(point: dict) -> list[int]:
    """Numéro du joueur (1 à 4) pour chaque emplacement du suivi."""
    near = [1, 2] if point["near_team"] == 1 else [3, 4]
    far = [3, 4] if point["near_team"] == 1 else [1, 2]
    return (near[::-1] if point["near_swap"] else near) + (far[::-1] if point["far_swap"] else far)


def movement(tracks: Tracks, points: list[dict]) -> dict[int, dict]:
    """Par joueur, sur les points donnés : distance parcourue et part du temps au filet (moins de 4 m)."""
    total = {n: {"distance": 0.0, "net": 0, "seen": 0, "points": 0} for n in range(1, 5)}
    if len(tracks.t) < 2:
        return total
    grid, pos = smooth(tracks)
    v = speeds(pos)
    for point in points:
        rows = slice(*np.searchsorted(grid, [point["start"], point["end"]]))
        for slot, player in enumerate(players_of(point)):
            ok = np.isfinite(v[rows, slot])
            total[player]["distance"] += float(v[rows, slot][ok].sum()) / RATE
            total[player]["net"] += int((np.abs(pos[rows, slot, 1][ok] - NET) < 4).sum())
            total[player]["seen"] += int(ok.sum())
            total[player]["points"] += bool(ok.any())
    return total
