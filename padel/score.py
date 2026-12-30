"""Qui sert, et le score : les règles du padel relient les services lus et l'issue des points.

Le serveur change de côté à chaque point, et l'autre équipe sert dès qu'un jeu est gagné. On cherche donc la suite de
points qui respecte le mieux à la fois les services, les issues notées et ces règles. Quand elle doit s'en écarter, c'est
qu'un point manque, est en double ou a été mal noté : on le signale, sans rien corriger.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
from math import exp, log

from padel.tally import Shown, ahead

MATE = {0: 0, 1: 2, 2: 1, 3: 4, 4: 3}
CALLS = ("0", "15", "30", "40")
BEAM, NEAR = 150, 9.0  # états gardés, et jusqu'à quel écart du meilleur
SURE = 2.5  # écart à partir duquel un score est affiché comme sûr
CERTAIN = 0.95  # à partir de cette probabilité, on tient le gagnant d'un jeu pour connu
DOUBTFUL = 0.8  # en dessous, un extrait que personne n'a vérifié n'est peut-être pas un point
FIRST = 6.5, 35.0  # première balle ratée : secondes du service à la fin de l'extrait, et jusqu'au service suivant

# Ce que coûte chaque entorse. Une issue notée par quelqu'un vaut plus que ce que le logiciel croit voir.
FLIPPED, SKIPPED, TWICE = 4.0, 5.0, 1.0  # issue inversée, extrait qui n'est pas un point, ou qui répète le précédent
HIDDEN, GLIMPSED, INSIDE = 4.0, 1.2, 0.0  # point oublié sans indice, avec un service lu, dans un extrait qui en a deux
CONFIRMED = 20.0  # issue inversée, ou point mis dans un autre jeu, alors que quelqu'un l'a dit
ORDER, AGAIN, UNKNOWN = 4.0, 1.5, 0.7  # serveur hors de son tour ; même équipe qui sert encore au set suivant ; gagnant inconnu
MIDGAME = 2.0  # changer de côté en plein jeu : seul le jeu décisif le permet. Moins cher que d'écarter un extrait pour l'éviter
OFF, GIVEN = 1.5, 3.5  # à chaque point, jeux qui contredisent le tableau de la vidéo ; jeu donné alors que les points ne le disent pas
LATE = 60  # secondes laissées aux joueurs pour remplir le tableau après le dernier point
ASTRAY = 0.15  # au-delà de cette part de points contredits, le tableau ne parle pas de ce match
FALSE = 3.0  # double faute qui n'était que la première balle


@dataclass
class Serve:
    """Un service lu dans les déplacements : qui, de quel côté (0 : droite, 1 : gauche, None : on ne sait pas)."""

    t: float
    player: int
    side: int | None = None
    trust: float = 1.0  # de 0 à 1


@dataclass
class Clip:
    """Un extrait de la liste. `winner` : équipe qui gagne le point (0 ou 1), `server` et `score` : fixés à la main.

    `fault` : double faute, donc perdue par le serveur. `checked` : quelqu'un a vérifié que c'est bien un point.
    Sinon, `real` est la probabilité que c'en soit un. `chance` : probabilité que l'équipe 0 le gagne, d'après la balle.
    `sure` : quelqu'un a répondu que c'est un vrai point, et un nouveau, ou a confirmé son gagnant. `let` : point à remettre, qui ne compte pour personne.
    `opens` : quelqu'un a dit que ce point commence un jeu, ou au contraire qu'il continue le jeu d'avant.
    `ends` : quelqu'un a dit que le jeu finit avec ce point, et quelle équipe l'a gagné (0 ou 1).
    `moved` : les équipes viennent de changer de côté.
    """

    id: int
    start: float
    end: float
    winner: int | None = None
    server: int | None = None
    score: dict | None = None
    serves: list[Serve] = field(default_factory=list)
    fault: bool = False
    checked: bool = True
    chance: float = 0.5
    real: float = 0.95
    sure: bool = False
    let: bool = False
    opens: bool | None = None
    moved: bool = False
    ends: int | None = None

    @property
    def told(self) -> bool:
        """Quelqu'un a vérifié ce point et dit qui le gagne, ou qu'il est à remettre."""
        return self.checked and (self.let or self.winner is not None)


@dataclass
class _Slot:
    """Un point possible. `there` et `gone` : ce que coûte qu'il y en ait un, ou pas."""

    clip: Clip | None
    t: float
    there: float
    gone: float
    winner: int | None = None
    serve: Serve | None = None
    server: int | None = None
    score: dict | None = None
    fault: bool = False
    shown: tuple[Shown | None, Shown | None] | None = None  # tableau de la vidéo au début du point, et ce qu'il dira ensuite
    off: float = OFF  # prix d'un compte qui le contredit


# État avant un point : points de chaque équipe, serveur, serveur du jeu d'avant, jeux de chaque équipe, sets finis.
START = (0, 0, 0, 0, 0, 0, ())


@lru_cache(maxsize=1 << 17)
def server_of(state: tuple) -> int:
    a, b, s, q, ga, gb, _ = state
    if not (ga == gb == 6) or not s:
        return s
    order = (s, MATE[q] or 0, MATE[s], q)  # au jeu décisif : un service, puis deux chacun
    return order[((a + b + 1) // 2) % 4]


@lru_cache(maxsize=1 << 17)
def after(state: tuple, winner: int, golden: bool) -> list[tuple[float, tuple]]:
    """États possibles après un point gagné par cette équipe, avec leur prix."""
    a, b, s, q, ga, gb, sets = state
    tie, points = ga == gb == 6, [a, b]
    points[winner] += 1
    mine, other = points[winner], points[1 - winner]
    if tie:
        won = mine >= 7 and mine - other >= 2
    else:
        won = mine >= 4 and (mine - other >= 2 or golden)
        if mine == other == 4:
            points = [3, 3]
    if not won:
        return [(0.0, (*points, s, q, ga, gb, sets))]
    games = [ga, gb]
    games[winner] += 1
    x, y = games[winner], games[1 - winner]
    over = tie or (x >= 6 and x - y >= 2)
    if over:
        sets, games = (*sets, tuple(games)), [0, 0]
    if not s:
        return [(0.0, (0, 0, 0, 0, *games, sets))]
    foes = (3, 4) if s <= 2 else (1, 2)
    turn = MATE[q]
    if over:  # D'un set à l'autre, une équipe peut changer l'ordre de ses serveurs, et entre amis la même peut resservir.
        return [(0.0 if n in foes else AGAIN, (0, 0, n, s if n in foes else 0, *games, sets)) for n in (1, 2, 3, 4)]
    return [(0.0 if not turn or n == turn else ORDER, (0, 0, n, s, *games, sets)) for n in foes]


@lru_cache(maxsize=1 << 17)
def _tally(ga: int, gb: int, sets: tuple) -> Shown:
    return sum(a > b for a, b in sets), sum(a < b for a, b in sets), ga, gb


@lru_cache(maxsize=1 << 17)
def _off(ga: int, gb: int, sets: tuple, shown: tuple) -> bool:
    """Le tableau est rempli après coup : les vrais jeux sont entre ce qu'il dit et ce qu'il dira."""
    now, (low, high) = _tally(ga, gb, sets), shown
    return not ((low is None or ahead(low, now)) and (high is None or ahead(now, high)))


def _slots(clips: list[Clip], loose: list[Serve], nothing: list[float] = (), shown: list = ()) -> list[_Slot]:
    out, last = [], None
    for clip in clips:
        since = (last.end if last else 0) - 1
        empty = [t for t in nothing if since < t < clip.start]  # quelqu'un a regardé : il ne manque rien ici
        between = [s for s in loose if since < s.t < clip.start and all(abs(s.t - t) > 1 for t in empty)]
        gap = clip.start - last.end if last else 0
        out += [_Slot(None, s.t, GLIMPSED + (1 - s.trust), 0.3 * s.trust, serve=s) for s in between]
        if last and not between and not empty:
            blind = 1 + min(int(gap // 90), 5)  # après une longue absence, plusieurs points ont pu passer
            out += [_Slot(None, last.end + gap / 2, HIDDEN if blind == 1 else 2.5, 0.0) for _ in range(blind)]
        for s in clip.serves[:-1] if not clip.let else ():
            out.append(_Slot(clip, s.t, INSIDE, 1.5, serve=s))
        twice = last is not None and clip.start < last.end - 0.5 and not clip.serves
        main = clip.serves[-1] if clip.serves else None
        there, gone = 0.0, TWICE if twice else FALSE if clip.fault else SKIPPED
        if not clip.checked:
            there, gone = -log(clip.real), min(gone, -log(1 - clip.real))
        if clip.sure or clip.score or clip.server or clip.opens is not None or clip.ends is not None:  # quelqu'un l'a dit, ou en a donné le score ou le serveur : c'est un point
            gone = 1e6
        k = sum(t <= clip.start for t, _ in shown)
        now = (shown[k - 1][1] if k else None, shown[k][1] if k < len(shown) else None) if shown else None
        out.append(_Slot(clip, clip.start, there, gone, clip.winner, main, clip.server, clip.score, clip.fault, now))
        last = clip
    # Rempli juste après le dernier point : le jeu qu'il finit compte aussi.
    if late := [value for t, value in shown if last.start < t < last.end + LATE]:
        out.append(_Slot(None, last.end, 1e6, 0.0, shown=(late[-1], None), off=4 * OFF))
    return out


def _seen(slot: _Slot, state: tuple, golden: bool) -> float:
    """Prix de ce qui a été lu ou fixé, si un point commence dans cet état."""
    cost, server, serve = 0.0, server_of(state), slot.serve
    if slot.server and server:
        cost += 20 * (server != slot.server)
    elif serve and server:
        cost += (1.5 + 2.5 * serve.trust) * (server != serve.player)
    a, b = state[:2]
    if serve and serve.side is not None and not (golden and a == b == 3):  # au point en or, on choisit son côté
        cost += (1 + 2 * serve.trust) * (serve.side != (a + b) % 2)
    return cost


def _set(state: tuple, score: dict) -> tuple:
    return (*score["points"], *state[2:4], *score["games"], state[6])


def _won(state: tuple, winner: int, golden: bool) -> list[tuple[float, tuple]]:
    """Le jeu finit ici pour cette équipe, quels que soient les points."""
    last = (6, 0) if state[4] == state[5] == 6 else (3, 0)
    return after((*(last if winner == 0 else last[::-1]), *state[2:]), winner, golden)


_last: dict[tuple, tuple] = {}  # par règle : le calcul d'avant, étape par étape


def _run(slots: list[_Slot], golden: bool, known: bool, games: tuple[int, int] = (0, 0), shown: tuple = ()):
    """Tous les chemins vraisemblables. Rend les arcs de chaque étape et le meilleur prix total.

    Une correction ne change rien à ce qui la précède : jusque-là, le calcul d'avant est repris tel quel.
    """
    key = golden, known, games, shown
    before, steps, layers = _last.get(key, ([], [], []))
    same = next((k for k, (a, b) in enumerate(zip(slots, before)) if a != b), min(len(slots), len(before)))
    steps, layers = steps[:same], layers[:same]
    if same:
        layer = layers[-1]
    elif known:  # le premier serveur peut être n'importe qui
        layer = {(0, 0, s, 0, *games, ()): 0.0 for s in (1, 2, 3, 4)}
    else:
        layer = {(*START[:4], *games, ()): 0.0}
    for slot in slots[same:]:
        arcs, coming = [], {}
        for state, so_far in layer.items():
            here = _set(state, slot.score) if slot.score else state
            turned = slot.clip and slot.clip.moved and slot.t == slot.clip.start and here[:2] != (0, 0) and not here[4] == here[5] == 6
            midgame = MIDGAME if turned else 0.0  # vrai même si cet extrait n'est pas un point : écarter celui-ci n'arrange rien
            if slot.shown and _off(*here[4:], slot.shown):
                midgame += slot.off
            options = [(slot.gone + midgame, here, None)]
            seen = _seen(slot, here, golden) + slot.there + midgame
            if slot.clip and slot.clip.opens is not None and slot.t == slot.clip.start:
                seen += CONFIRMED * ((here[0] == here[1] == 0) != slot.clip.opens)
            if slot.clip and slot.clip.ends is not None and slot.t == slot.clip.start:  # le jeu finit ici, quoi que disent les points
                w, begun = slot.clip.ends, here[:2] != (0, 0) or here[4] == here[5] == 6
                for more, to in _won(here, w, golden):
                    cost = seen + more + CONFIRMED * (not begun)
                    arcs.append((state, here, to, cost, w))
                    coming[to] = min(coming.get(to, 1e9), so_far + cost)
                continue
            if slot.clip and slot.clip.let:  # joué, donc au tour du bon serveur, mais le score ne bouge pas
                arcs.append((state, here, here, seen, None))
                coming[here] = min(coming.get(here, 1e9), so_far + seen)
                continue
            noted, chance = slot.winner, slot.clip.chance if slot.clip else 0.5
            if noted is None and slot.fault and (server := server_of(here)):
                noted = 1 - (server - 1) // 2
            for w in (0, 1):
                if noted is None:
                    price = UNKNOWN - log(2 * (1 - chance if w else chance))
                else:
                    price = (CONFIRMED if slot.clip.sure else FLIPPED) * (w != noted)
                options += [(seen + price + more, to, w) for more, to in after(here, w, golden)]
                if slot.shown and here[:2] != (0, 0):  # les joueurs ont compté autrement : le jeu finit quand même là
                    options += [(seen + GIVEN + more, to, w) for more, to in _won(here, w, golden) if not _off(*to[4:], slot.shown)]
            for cost, to, winner in options:
                arcs.append((state, here, to, cost, winner))
                if so_far + cost < coming.get(to, 1e9):
                    coming[to] = so_far + cost
        limit = min(coming.values()) + NEAR
        kept = sorted((cost, state) for state, cost in coming.items() if cost <= limit)[:BEAM]
        layer = {state: cost for cost, state in kept}
        steps.append((slot, [arc for arc in arcs if arc[2] in layer]))
        layers.append(layer)
    if len(_last) > 8 and key not in _last:
        _last.clear()
    _last[key] = slots, steps, layers
    return steps, min(layer.values()), layer


def _chances(steps: list, layer: dict) -> list[tuple[float, float]]:
    """Pour chaque extrait, probabilité que l'équipe 0 gagne le point, et que c'en soit un.

    On pèse tous les matchs possibles, pas seulement le meilleur.
    """
    after_, behind = {state: 1.0 for state in layer}, []
    for _, arcs in reversed(steps):
        behind.append(after_)
        now = defaultdict(float)
        for state, _, to, cost, _ in arcs:
            if to in after_:
                now[state] += exp(-cost) * after_[to]
        most = max(now.values())
        after_ = {state: v / most for state, v in now.items()}
    before, out = {state: 1.0 for state in after_}, []
    for (_, arcs), later in zip(steps, reversed(behind)):
        now, won, none = defaultdict(float), [0.0, 0.0], 0.0
        for state, _, to, cost, winner in arcs:
            if state in before and to in later:
                way = before[state] * exp(-cost)
                now[to] += way
                if winner is not None:
                    won[winner] += way * later[to]
                else:
                    none += way * later[to]
        most = max(now.values())
        before = {state: v / most for state, v in now.items()}
        out.append((won[0] / sum(won) if sum(won) else 0.5, sum(won) / (sum(won) + none)))
    return out


def _call(state: tuple, golden: bool) -> list[str]:
    a, b, *_ = state
    if state[4] == state[5] == 6:
        return [str(a), str(b)]
    if a == 4 or b == 4:
        return ["Av.", "40"] if a == 4 else ["40", "Av."]
    return [CALLS[a], CALLS[b]]


def read(clips: list[Clip], loose: list[Serve] = (), golden: bool | None = None, nothing: list[float] = (), shown: list[tuple[float, Shown]] = ()) -> dict:
    """Score avant chaque point, jeux joués et anomalies.

    `golden` : point en or ; None, ce qui colle le mieux. `nothing` : instants où l'on sait qu'il ne manque aucun point.
    `shown` : sets et jeux lus sur le tableau de la vidéo, à chaque changement.
    """
    if not clips:
        return {"golden": bool(golden), "points": {}, "games": [], "sets": [], "alerts": [], "now": None, "cost": 0.0, "used": False}
    rule, slots = golden, _slots(clips, list(loose), nothing, shown)
    # Vidéo lancée en cours de set : on part du score déjà affiché.
    first = next((s.shown[0] for s in slots if s.shown and s.shown[0]), None)
    begun = first[2:] if first and first[:2] == (0, 0) else (0, 0)
    known = any(s.serve or s.server for s in slots)
    if not known:  # sans aucun service, rien ne contredit les notes : on les compte telles quelles
        slots = [s for s in slots if s.clip or s.shown]
        for s in slots:
            s.gone = s.gone if not s.clip or s.gone < SKIPPED and not s.fault else 1e6
    runs = {way: _run(slots, way, known, begun, tuple(shown)) for way in ((False, True) if golden is None else (golden,))}
    # À égalité d'indices, les avantages : la règle historique.
    golden = runs[True][1] < runs[False][1] - 1 if golden is None else golden
    steps, best, layer = runs[golden]
    # Retour en arrière : ce que coûte, au mieux, la fin du match à partir de chaque état.
    rest = {state: 0.0 for state in layer}
    ahead = [rest]
    for _, arcs in reversed(steps):
        rest = {}
        for state, _, to, cost, _ in arcs:
            if to in ahead[-1] and cost + ahead[-1][to] < rest.get(state, 1e9):
                rest[state] = cost + ahead[-1][to]
        ahead.append(rest)
    ahead.reverse()

    out = {"golden": golden, "points": {}, "games": [], "alerts": [], "cost": best, "used": bool(shown)}
    told, astray = {value for _, value in shown}, 0
    state = min(ahead[0], key=lambda s: ahead[0][s])
    so_far = {s: 0.0 for s in ahead[0]}
    game, inside, at = {"clips": [], "from": None}, defaultdict(int), {}
    for (slot, arcs), later, (chance, real) in zip(steps, ahead[1:], _chances(steps, layer)):
        # Prix du meilleur match complet, selon ce qu'on affirme ici : le score est sûr si tout autre coûte nettement plus.
        rivals, coming = defaultdict(lambda: 1e9), {}
        for a, here, to, cost, winner in arcs:
            if a in so_far and to in later:
                total = so_far[a] + cost + later[to]
                for claim in (("points", here[:2], here[4] == here[5] == 6), ("games", here[4:]), ("server", server_of(here)), ("winner", winner)):
                    rivals[claim] = min(rivals[claim], total)
                coming[to] = min(coming.get(to, 1e9), so_far[a] + cost)
        def sure(*claim):
            return min([v for k, v in rivals.items() if k[0] == claim[0] and k != claim], default=1e9) - best >= SURE
        arc = min((x for x in arcs if x[0] == state and x[2] in later), key=lambda x: x[3] + later[x[2]])
        _, here, to, _, winner = arc
        main = slot.clip is not None and slot.t == slot.clip.start
        if winner is not None and not game["clips"]:
            game["from"] = here
        if main:
            out["points"][slot.clip.id] = {
                "server": server_of(here) or None, "sure_server": sure("server", server_of(here)),
                "call": _call(here, golden), "games": list(here[4:6]), "sets": [list(s) for s in here[6]],
                "sure": sure("points", here[:2], here[4] == here[5] == 6), "sure_games": sure("games", here[4:]),
                "counts": winner is not None, "winner": winner, "sure_winner": sure("winner", winner),
                "chance": round(chance, 3), "real": round(real, 3), "game": len(out["games"]),
            }  # fmt: skip
            game["clips"].append(slot.clip.id)
            at[slot.clip.id] = here
            astray += bool(slot.shown) and _off(*here[4:], slot.shown)
        out["alerts"] += [{**a, "game": len(out["games"])} for a in _doubts(slot, winner, here, main, sure("winner", winner), real)]
        inside["points"] += winner is not None
        if winner is not None and to[4:] != here[4:]:
            likely = 1 - chance if winner else chance
            final = [here[0], here[1]]
            final[winner] += 1
            out["games"].append({
                "server": here[2] or None, "winner": winner, "clips": game["clips"], "points": inside["points"],
                "games": list(to[4:6]) if to[6] == here[6] else list(to[6][-1]), "set": len(here[6]),
                "likely": round(likely, 3), "sure": sure("games", here[4:]) and likely >= CERTAIN, "tie": here[4] == here[5] == 6,
                "shown": _tally(*to[4:]) in told or to[6] != here[6] and (*_tally(*here[4:])[:2], *to[6][-1]) in told,
            })  # fmt: skip
            # Un serveur hors de son tour en plein set : le gagnant du jeu qui vient de finir est peut-être faux.
            turn, last = MATE[here[3]], next((c for c in clips if game["clips"] and c.id == game["clips"][-1]), None)
            known_ = {a["id"] for a in out["alerts"] if a["kind"] == "issue"}
            if turn and to[6] == here[6] and to[2] != turn and last and not last.sure and last.id not in known_:
                out["alerts"].append({"kind": "issue", "t": round(last.start, 1), "id": last.id, "game": len(out["games"]) - 1,
                                      "serves": to[2], "turn": turn})  # fmt: skip
            game, inside = {"clips": [], "from": None}, defaultdict(int)
        state, so_far = to, coming
    if astray > ASTRAY * len(clips):
        return read(clips, loose, rule, nothing)
    _as_told(out, clips, at, golden)
    # Le même joueur ressert du même côté juste après : le point a peut-être été remis.
    turn = lambda serves, k: (serves[k].player, serves[k].side) if serves and serves[k].side is not None else None
    again = {a.id: (a, b) for a, b in zip(clips, clips[1:]) if turn(a.serves, -1) and turn(a.serves, -1) == turn(b.serves, 0)}
    for alert in out["alerts"]:
        alert["again"] = alert["id"] in again
        # Arrêté aussitôt après le service, et resservi sans attendre : plutôt une première balle ratée.
        a, b = again.get(alert["id"], (None, None))
        alert["first"] = bool(a) and a.end - a.serves[-1].t < FIRST[0] and b.serves[0].t - a.serves[-1].t < FIRST[1]
    for alert in out["alerts"]:  # dans un jeu dont le score est sûr, ce doute ne change plus rien
        game_ = out["games"][alert["game"]] if alert["game"] < len(out["games"]) else None
        # Sauf si c'est son dernier point : celui qui le gagne gagne le jeu.
        final = alert["kind"] == "issue" and game_ and alert["id"] == game_["clips"][-1]
        alert["settled"] = bool(game_ and (game_["sure"] and not final or game_["said"] or game_["shown"]))
    # Un jeu tout noté qui ne tombe pas juste : une seule question, sauf là où l'on voit ce qui cloche.
    odd = {i for i, g in enumerate(out["games"]) if g["odd"]}
    out["alerts"] = [a for a in out["alerts"] if a["game"] not in odd or a["kind"] in ("oublie", "deux") or a["again"]]
    for i in sorted(odd):
        last = next(c for c in clips if c.id == out["games"][i]["clips"][-1])
        out["alerts"].append({"kind": "jeu", "t": round(last.start, 1), "id": last.id, "game": i, "again": False, "first": False, "settled": False})
    out["sets"] = [list(s) for s in state[6]]
    rival = min((cost for s, cost in so_far.items() if (s[:2], s[4:]) != (state[:2], state[4:])), default=1e9)
    out["now"] = {"server": server_of(state) or None, "call": _call(state, golden), "games": list(state[4:6]),
                  "sets": [list(s) for s in state[6]], "clips": game["clips"], "sure": rival - best >= SURE}  # fmt: skip
    return out


def _as_told(out: dict, clips: list[Clip], at: dict[int, tuple], golden: bool) -> None:
    """Là où le score reste incertain, on compte ce qui est noté, point par point. `odd` : le jeu ne se finit pas là où il devrait."""
    by_id = {c.id: c for c in clips}
    for game in [*out["games"], None]:
        ids = game["clips"] if game else [i for i in out["points"] if out["points"][i]["game"] == len(out["games"])]
        now, won = None, None  # score en cours ; point qui finit le jeu, et pour qui
        said = bool(ids) and by_id[ids[-1]].ends is not None
        for i in ids:
            clip, point = by_id[i], out["points"][i]
            if point["sure"]:
                now, won = (*at[i][:2], 0, 0, *at[i][4:6], ()), None
            elif now and not won:
                point.update(call=_call(now, golden), sure=True)
            if now is None or won or clip.let:
                continue
            if not clip.told:
                now = None
                continue
            to = after(now, clip.winner, golden)[0][1]
            if to[4:] != now[4:]:
                won = {"at": i, "winner": clip.winner, "golden": golden and now[:2] == (3, 3) and not now[4] == now[5] == 6}
            now = to
        if game is None:
            continue
        game.update(said=said, odd=None, given=False)
        if said or not game["shown"] and game["likely"] >= CERTAIN and game["sure"]:
            continue
        found = None
        if won and any(by_id[i].checked and not by_id[i].let for i in ids[ids.index(won["at"]) + 1 :]):
            found = won
        elif now and not won:
            found = {"at": ids[-1], "call": _call(now, golden)}
        elif won and won["winner"] != game["winner"]:
            found = won
        if game["shown"]:  # le tableau de la vidéo l'a dit : rien à demander, même si les points notés disent autre chose
            game.update(likely=1.0, sure=True, given=bool(found))
        else:
            game["odd"] = found


def _doubts(slot: _Slot, winner: int | None, here: tuple, main: bool, sure: bool, real: float) -> list[dict]:
    say = lambda kind, **more: [{"kind": kind, "t": round(slot.t, 1), "id": slot.clip.id if slot.clip else None, **more}]
    if slot.clip is None:
        return say("oublie", winner=winner if sure else None) if winner is not None else []
    if slot.clip.let:
        return []
    if not main:
        return say("deux", winner=winner if sure else None) if winner is not None else []
    if not slot.clip.checked and real < DOUBTFUL:
        return say("faux", sure=real < 0.5)
    if winner is None:
        return say("premiere" if slot.fault else "double") if slot.clip.checked else []
    if slot.winner is not None and winner != slot.winner and not slot.clip.sure and slot.clip.ends is None:
        return say("issue")
    return []
