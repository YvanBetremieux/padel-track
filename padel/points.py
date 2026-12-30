"""Points d'un match : découpe automatique, corrections, annulation, mesure de la découpe et stats."""

import json
import sqlite3
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from padel import blame, flight, learn, score, serves, tally
from padel.store import CUT, db, folder, get_video
from padel.tracks import (
    OPENING, Activity, Tracks, activity, another, compare, identify, margins, movement, players_of, rallies, widen,
)  # fmt: skip

OUTCOMES = {"gagnant": "Coup gagnant", "directe": "Faute directe", "provoquee": "Faute provoquée", "double_faute": "Double faute"}
LET = "a_remettre"  # point rejoué : balle d'un autre terrain, doute sur une balle. Il ne compte pour personne
FIELDS = (
    "id", "start", "end", "status", "manual", "player", "outcome", "forced_by", "first_fault", "server", "score",
    "winner", "sure", "opens", "ends", "near_team", "near_swap", "far_swap", "locked", "named", "doubt",
)  # fmt: skip


SIDED = 2.0  # indices de plus pour dire seul quelle équipe est sur la première ligne du tableau de la vidéo
HAND = 1.0, 1.0  # secondes gardées autour d'un point découpé à la main


class BadEdit(ValueError):
    """Action impossible, avec un message à montrer tel quel."""


def load(c: sqlite3.Connection, video_id: int, *statuses: str) -> list[dict]:
    rows = c.execute(f"SELECT {', '.join(FIELDS)} FROM points WHERE video_id = ? ORDER BY start", [video_id])
    points = [dict(r) for r in rows if not statuses or r["status"] in statuses]
    for p in points:
        p["score"] = json.loads(p["score"]) if p["score"] else None
    return points


def played(c: sqlite3.Connection, video_id: int, *statuses: str) -> list[dict]:
    """Points du match. Ceux de l'échauffement sont mis de côté, jamais effacés : déplacer le début les fait revenir."""
    begin = get_video(c, video_id)["match_start"]
    return [p for p in load(c, video_id, *(statuses or ("propose", "valide", "supprime"))) if p["end"] > begin]


def _save(c: sqlite3.Connection, video_id: int, point: dict) -> None:
    row = {"status": "propose", "manual": 0, "player": None, "outcome": None, "forced_by": None, "first_fault": 0,
           "server": None, "score": None, "winner": None, "sure": 0, "opens": None, "ends": None, "near_team": 1, "near_swap": 0, "far_swap": 0, "locked": 0, "named": 0, "doubt": None, "id": None, **point}  # fmt: skip
    row["score"] = json.dumps(row["score"]) if row["score"] else None
    marks = ", ".join("?" * (len(FIELDS) + 1))
    c.execute(
        f"INSERT OR REPLACE INTO points ({', '.join(FIELDS)}, video_id) VALUES ({marks})",
        [*(row[f] for f in FIELDS), video_id],
    )


def get_tracks(video_id: int) -> Tracks | None:
    path = folder(video_id) / "tracks.npz"
    return _cached(str(path), path.stat().st_mtime_ns) if path.exists() else None


@lru_cache(maxsize=2)
def _cached(path: str, _changed: int) -> Tracks:
    return Tracks.load(path)


def _identify(c: sqlite3.Connection, video_id: int, keep_teams: bool) -> None:
    tracks = get_tracks(video_id)
    if tracks is None:
        return
    points = played(c, video_id, "propose", "valide")
    identify(tracks, points, keep_teams)
    for p in points:
        c.execute(
            "UPDATE points SET near_team = ?, near_swap = ?, far_swap = ?, named = ?, doubt = ? WHERE id = ?",
            [p["near_team"], int(p["near_swap"]), int(p["far_swap"]), p["named"], p["doubt"], p["id"]],
        )


def settle_names(c: sqlite3.Connection, video_id: int) -> None:
    """Revoit qui est qui dans les matchs analysés avant que les échanges de place entre partenaires soient cherchés."""
    if any(p["doubt"] is None for p in played(c, video_id, "propose", "valide")):
        _identify(c, video_id, keep_teams=True)


def settle_sides(c: sqlite3.Connection, video_id: int) -> int:
    """Corrige les longs extraits où les équipes changent de côté après le point : ils étaient pris pour le jeu suivant."""
    points = played(c, video_id, "propose", "valide")
    moved = [
        i for i, p in enumerate(points)
        if i and p["near_team"] != points[i - 1]["near_team"] and p["end"] - p["start"] > OPENING and p["status"] != "valide" and not p["locked"]
    ]  # fmt: skip
    tracks = get_tracks(video_id) if moved else None
    if tracks is None:
        return 0
    fresh, count = [dict(p) for p in points], 0
    identify(tracks, fresh)
    for i in moved:
        around_ = [k for k in (i - 1, i + 1) if k < len(points)]
        if fresh[i]["near_team"] != points[i]["near_team"] and all(fresh[k]["near_team"] == points[k]["near_team"] for k in around_):
            _save(c, video_id, fresh[i])
            count += 1
    return count


def get_activity(c: sqlite3.Connection, video_id: int, tracks: Tracks) -> Activity:
    sound = folder(video_id) / "hits.npy"
    begin = get_video(c, video_id)["match_start"]
    return activity(tracks, np.load(sound) if sound.exists() else None, begin)


def around(video: dict, sound: bool) -> tuple[float, float]:
    """Marges choisies pour ce match, ou celles d'office."""
    if video["by_hand"]:
        return HAND
    before, after = margins(sound)
    return (
        before if video["margin_before"] is None else video["margin_before"],
        after if video["margin_after"] is None else video["margin_after"],
    )


def propose(c: sqlite3.Connection, video: dict, a: Activity, sensitivity: float) -> tuple[list[tuple[float, float]], int]:
    """Découpe automatique, et le nombre de points dont elle a appris (0 : découpe d'office)."""
    known, used = learned(c, a.sound), 0
    if video["learned"] and known["model"]:
        spans, used = learn.Model.from_dict(known["model"]).rallies(a, sensitivity), known["points"]
    else:
        spans = rallies(a, sensitivity)
        if video["learned"] and known["sieve"]:
            spans, used = learn.Sieve.from_dict(known["sieve"]).keep(a, spans), known["points"]
    return widen(spans, around(video, a.sound)), used


def learned(c: sqlite3.Connection, sound: bool) -> dict:
    row = c.execute("SELECT report FROM learned WHERE sound = ?", [int(sound)]).fetchone()
    known = json.loads(row["report"]) if row else {}
    # Ce qui a été appris d'une autre découpe ne vaut plus : comme si rien n'avait été vu, il faut réapprendre.
    return known if known.get("cut") == CUT else {**learn.nothing(), "seen": 0}


def checked(c: sqlite3.Connection) -> int:
    """Points validés dont on peut apprendre. Un match recommencé à part ne compte pas deux fois."""
    originals = "SELECT id FROM videos WHERE copy_of IS NULL"
    return c.execute(f"SELECT count(*) FROM points WHERE status = 'valide' AND video_id IN ({originals})").fetchone()[0]


def due(c: sqlite3.Connection, sound: bool, step: int) -> bool:
    """Y a-t-il au moins `step` points vérifiés de plus, ou de moins, depuis la dernière fois ?"""
    count = checked(c)
    return count >= learn.MINIMUM and abs(count - learned(c, sound)["seen"]) >= step


def teach(sound: bool) -> None:
    """Réapprend à partir des points vérifiés des derniers matchs. Sans le son, ceux qui en ont servent aussi."""
    lessons = []
    with db() as c:
        seen = checked(c)
        for row in c.execute("SELECT id FROM videos WHERE copy_of IS NULL ORDER BY id DESC").fetchall():
            video, tracks = get_video(c, row["id"]), get_tracks(row["id"])
            if tracks is None or len(lessons) == learn.MATCHES:
                continue
            a = get_activity(c, video["id"], tracks)
            if a.sound and not sound:
                a = activity(tracks, None, video["match_start"])
            points = played(c, video["id"])
            if a.sound == sound and (found := learn.lesson(a, around(video, sound), video["sensitivity"], points)):
                lessons.append(found)
    report = learn.learn(lessons) if lessons else learn.nothing()
    with db() as c:
        c.execute("INSERT OR REPLACE INTO learned VALUES (?, ?)", [int(sound), json.dumps({**report, "seen": seen, "cut": CUT})])


def segment(c: sqlite3.Connection, video_id: int, sensitivity: float) -> None:
    """Refait la découpe automatique, sans toucher aux points validés, supprimés ou ajoutés à la main."""
    tracks = get_tracks(video_id)
    if tracks is None:
        raise BadEdit("Lance d'abord l'analyse.")
    video = get_video(c, video_id)
    begin, end = video["match_start"], video["info"]["duration"]
    spans, cut_from = propose(c, video, get_activity(c, video_id, tracks), sensitivity)
    found = [(max(a, begin), min(b, end)) for a, b in spans]
    c.execute("UPDATE videos SET sensitivity = ?, cut_from = ? WHERE id = ?", [sensitivity, cut_from, video_id])
    # La partie vérifiée garde ce qui lui avait été proposé : la découpe ne doit pas être jugée sur ce qu'elle a appris.
    past = (quality(c, video_id) or {"jusqua": 0})["jusqua"]
    c.execute("DELETE FROM proposals WHERE video_id = ? AND start >= ?", [video_id, past])
    c.executemany("INSERT INTO proposals VALUES (?, ?, ?)", [(video_id, a, b) for a, b in found if a >= past])
    withdraw(c, video_id)
    for a, b in [] if video["by_hand"] else unknown(c, video_id, found):
        _save(c, video_id, {"start": a, "end": b})
    _identify(c, video_id, keep_teams=False)


def withdraw(c: sqlite3.Connection, video_id: int) -> None:
    """Retire les points de la découpe automatique que personne n'a vérifiés ni retouchés."""
    c.execute("DELETE FROM points WHERE video_id = ? AND status = 'propose' AND manual = 0", [video_id])


def start_again(c: sqlite3.Connection, video_id: int) -> None:
    """Le match entier est repris du début : seuls restent les points que quelqu'un a vérifiés ou retouchés."""
    withdraw(c, video_id)
    c.execute("DELETE FROM proposals WHERE video_id = ?", [video_id])
    c.execute("DELETE FROM undo WHERE video_id = ?", [video_id])  # annuler ferait revenir les anciens


def publish(c: sqlite3.Connection, video_id: int, spans: list, tracks: Tracks, room: int, cut_from: int) -> list:
    """Ajoute au plus `room` points à la suite, sans rien changer aux autres : on peut être en train de les vérifier.

    Rend les intervalles traités, y compris ceux qui étaient déjà dans la liste.
    """
    before = {p["id"]: p for p in load(c, video_id)}
    used = []
    for a, b in spans:
        if room <= 0:
            break
        a = max([a, *(p["end"] for p in before.values() if p["start"] < a and p["end"] < b)])
        used.append((a, b))
        c.execute("INSERT INTO proposals VALUES (?, ?, ?)", [video_id, a, b])
        for start, end in unknown(c, video_id, [(a, b)]):
            _save(c, video_id, {"start": start, "end": end})
            room -= 1
    # Qui est qui : les nouveaux s'alignent sur les anciens, qui gardent leurs joueurs.
    points = [{**p, "status": "valide", "locked": 1, "named": 3} if p["id"] in before else p for p in played(c, video_id, "propose", "valide")]
    identify(tracks, points)
    for p in points:
        if p["id"] not in before:
            _save(c, video_id, p)
    # Annuler une correction d'avant leur arrivée ne doit pas les faire disparaître.
    new = [p for p in load(c, video_id) if p["id"] not in before]
    for row in c.execute("SELECT id, points FROM undo WHERE video_id = ?", [video_id]).fetchall():
        c.execute("UPDATE undo SET points = ? WHERE id = ?", [json.dumps(json.loads(row["points"]) + new), row["id"]])
    c.execute("UPDATE videos SET cut_from = ? WHERE id = ?", [cut_from, video_id])
    return used


def aside(c: sqlite3.Connection, video_id: int) -> dict | None:
    """Points validés qui ne comptent plus parce que le match commence après eux, et le début qui les ferait revenir."""
    begin = get_video(c, video_id)["match_start"]
    lost = [p for p in load(c, video_id, "valide") if p["end"] <= begin]
    if not lost:
        return None
    tracks = get_tracks(video_id)
    back = min(lost[0]["start"], *([float(tracks.t[0])] if tracks is not None else []), begin)
    return {"count": len(lost), "back": round(max(0.0, back), 2)}


def seen(c: sqlite3.Connection, video_id: int) -> tuple[float, float] | None:
    """Partie analysée du match. L'échauffement n'en fait pas partie."""
    tracks = get_tracks(video_id)
    if tracks is None or not len(tracks.t):
        return None
    span = max(float(tracks.t[0]), get_video(c, video_id)["match_start"]), float(tracks.t[-1])
    return span if span[1] - span[0] > 1 else None


def proposed(c: sqlite3.Connection, video_id: int) -> float:
    """Jusqu'où des points ont déjà été proposés."""
    return c.execute("SELECT coalesce(max(end), 0) FROM proposals WHERE video_id = ?", [video_id]).fetchone()[0]


def unknown(c: sqlite3.Connection, video_id: int, spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Intervalles qui ne recouvrent aucun point validé, supprimé ou retouché à la main."""
    kept = [p for p in load(c, video_id) if p["manual"] or p["status"] != "propose"]
    return [(a, b) for a, b in spans if not any(same(p, a, b) for p in kept)]


def same(point: dict, start: float, end: float) -> bool:
    """Ce point et cet intervalle montrent-ils le même échange, plutôt que deux voisins dont les marges se touchent ?"""
    common = min(end, point["end"]) - max(start, point["start"])
    return common > 0.4 * min(end - start, point["end"] - point["start"])


def remember(c: sqlite3.Connection, video_id: int) -> None:
    c.execute("INSERT INTO undo (video_id, points) VALUES (?, ?)", [video_id, json.dumps(load(c, video_id))])
    c.execute(
        "DELETE FROM undo WHERE video_id = ? AND id NOT IN "
        "(SELECT id FROM undo WHERE video_id = ? ORDER BY id DESC LIMIT 50)",
        [video_id, video_id],
    )


def undo(c: sqlite3.Connection, video_id: int) -> int | None:
    """Revient à l'état précédent et rend le premier point qui a changé."""
    last = c.execute("SELECT * FROM undo WHERE video_id = ? ORDER BY id DESC LIMIT 1", [video_id]).fetchone()
    if last is None:
        raise BadEdit("Rien à annuler.")
    # Ces champs manquent aux états enregistrés avant leur ajout.
    before, restored = load(c, video_id), [
        {"forced_by": None, "first_fault": 0, "server": None, "score": None, "winner": None, "sure": 0, "opens": None, "ends": None, "named": 0, "doubt": None, **p} for p in json.loads(last["points"])
    ]
    c.execute("DELETE FROM points WHERE video_id = ?", [video_id])
    for point in restored:
        _save(c, video_id, point)
    if get_video(c, video_id)["by_hand"]:
        withdraw(c, video_id)
        restored = load(c, video_id)
    c.execute("DELETE FROM undo WHERE id = ?", [last["id"]])
    seen = lambda p: {k: v for k, v in p.items() if k not in ("named", "doubt")}  # ce qui se voit d'un point
    shown = [seen(p) for p in before]
    return next((p["id"] for p in restored if seen(p) not in shown and p["status"] in ("propose", "valide")), None)


def edit(c: sqlite3.Connection, video_id: int, action: str, body: dict) -> int | None:
    """Applique une correction et rend l'identifiant du point à montrer ensuite."""
    if action == "undo":
        return undo(c, video_id)
    points = played(c, video_id, "propose", "valide")
    if action == "add":
        at = float(body["at"])
        if at < get_video(c, video_id)["match_start"]:
            raise BadEdit("Cet instant est avant le début du match.")
        if any(p["start"] <= at < p["end"] for p in points):
            raise BadEdit("Il y a déjà un point ici.")
        limit = min([p["start"] for p in points if p["start"] > at] + [get_video(c, video_id)["info"]["duration"]])
        end = min(float(body.get("end") or at + 8), limit)
        if end - at < 1:
            raise BadEdit("Pas assez de place avant le point suivant.")
        before = [p for p in points if p["end"] <= at]
        remember(c, video_id)
        team = before[-1]["near_team"] if before else points[0]["near_team"] if points else 1
        _save(c, video_id, {"start": at, "end": end, "manual": 1, "near_team": team})
        new = c.execute("SELECT max(id) FROM points WHERE video_id = ?", [video_id]).fetchone()[0]
        _identify(c, video_id, keep_teams=True)
        return new
    if action == "nothing":  # le score croyait qu'il manquait un point ici
        remember(c, video_id)
        _save(c, video_id, {"start": float(body["at"]), "end": float(body["at"]), "status": "rien", "manual": 1})
        return None
    if action == "cut":
        return _cut(c, video_id, points, body)

    index = next((i for i, p in enumerate(points) if p["id"] == body.get("id")), None)
    if index is None:
        raise BadEdit("Ce point n'existe plus.")
    point = points[index]
    after = points[index + 1] if index + 1 < len(points) else None
    target = point["id"]

    if action == "set":
        was = point["start"], point["end"]
        for key in ("player", "outcome", "forced_by", "first_fault", "server", "score", "winner", "sure", "ends", "start", "end"):
            if key in body:
                point[key] = body[key]
        _agree(point, body)
        point["manual"] = 1  # une nouvelle découpe ne doit pas effacer cette correction
        _known(point)
        if point["forced_by"] is not None and not (
            point["outcome"] == "provoquee" and point["player"] and point["forced_by"] in opponents(point["player"])
        ):
            if body.get("forced_by") is not None:
                raise BadEdit("Une faute provoquée l'est par un adversaire de celui qui la commet.")
            point["forced_by"] = None  # le joueur ou l'issue vient de changer : ce choix ne tient plus
        if not 0 <= point["start"] < point["end"] - 0.5:
            raise BadEdit("Le début doit être avant la fin.")
        changed = [point, *_left_out(c, video_id, point, *was)]
    elif action == "stretch":
        before = points[index - 1] if index else None
        _stretch(point, body["edge"], float(body["by"]), before, after, get_video(c, video_id))
        changed = [point]
    elif action == "game":  # ce point commence un jeu, ou finit celui d'avant : le suivant fait donc l'inverse
        point.update(opens=body.get("opens"), manual=1)
        changed = [point]
        if after:
            after["opens"] = None if point["opens"] is None else not point["opens"]
            changed.append({**after, "manual": 1})
    elif action == "validate":
        point["status"] = "valide"
        changed = [point]
    elif action == "delete":
        point["status"] = "supprime"
        changed = [point]
        target = after["id"] if after else points[index - 1]["id"] if index else None
    elif action == "split":
        at = float(body["at"])
        if not point["start"] + 0.5 < at < point["end"] - 0.5:
            raise BadEdit("Place la lecture à l'intérieur du point pour le couper.")
        # L'issue est celle de la dernière balle : elle reste sur la seconde partie. Le service, sur la première.
        changed = [
            {**point, "end": at, "player": None, "outcome": None, "forced_by": None, "winner": None, "sure": 0, "ends": None, "status": "propose", "manual": 1},
            {**point, "id": None, "start": at, "first_fault": 0, "server": None, "score": None, "sure": 0, "status": "propose", "manual": 1},
        ]
    elif action == "merge":
        if after is None:
            raise BadEdit("Pas de point suivant à fusionner.")
        changed = [{**after, "id": point["id"], "start": point["start"], "end": max(point["end"], after["end"]),
                    "first_fault": max(point["first_fault"], after["first_fault"]), "score": point["score"],
                    "server": point["server"] or after["server"],
                    "near_team": point["near_team"], "status": "propose", "manual": 1}]  # fmt: skip
    elif action == "first":  # cet extrait n'est que la première balle, ratée : elle rejoint le point, tel qu'il est noté
        if after is None:
            raise BadEdit("Pas de point suivant auquel réunir cette première balle.")
        changed = [{**after, "id": point["id"], "start": point["start"], "first_fault": 1, "score": point["score"] or after["score"],
                    "server": after["server"] or point["server"], "near_team": point["near_team"],
                    "opens": after["opens"] if point["opens"] is None else point["opens"], "manual": 1}]  # fmt: skip
    elif action == "swap":
        team = body["team"]
        point["manual"] = 1
        if not body.get("onward"):
            _exchange(point, team)
            point["locked"] = 1
            changed = [point]
        else:  # d'ici à la fin
            first, asked = index, False
            while first and points[first - 1]["near_team"] == point["near_team"]:
                first -= 1
            changed = points[first:]
            for i, p in enumerate(changed, first):
                if i > index:
                    asked = bool((p["doubt"] or 0) & team) or (asked and p["near_team"] == points[i - 1]["near_team"])
                else:  # depuis le dernier changement de côté, ce qui précède était donc juste
                    p["doubt"] = (p["doubt"] or 0) & ~team
                if i >= index:
                    _exchange(p, team)
                if not asked:  # au-delà d'un autre changement de côté douteux, la question reste posée
                    p["named"] |= team
    elif action == "names":  # les prénoms de cette équipe sont les bons à ce point
        point.update(named=point["named"] | body["team"], doubt=(point["doubt"] or 0) & ~body["team"], manual=1)
        changed = [point]
    elif action == "flip":
        changed = [{**p, "near_team": 3 - p["near_team"], "locked": 0, "named": 0} for p in points[index:]]
    else:
        raise BadEdit("Action inconnue.")

    remember(c, video_id)
    for p in changed:
        _save(c, video_id, p)
    if action in ("merge", "first"):
        c.execute("DELETE FROM points WHERE id = ?", [after["id"]])
    if action in ("split", "merge", "first", "flip") or (action == "set" and len(changed) > 1):
        _identify(c, video_id, keep_teams=True)
    return target


def _exchange(point: dict, team: int) -> None:
    """Échange les deux joueurs de cette équipe, où qu'elle soit sur le terrain."""
    side = "near_swap" if point["near_team"] == team else "far_swap"
    point[side] = 1 - point[side]


def _agree(point: dict, body: dict) -> None:
    """Le gagnant et l'issue disent la même chose. Sinon, c'est ce qui vient d'être noté qui compte."""
    if point["outcome"] == LET:
        if body.get("player") is None and body.get("winner") is None:
            point.update(player=None, winner=None)
            return
        point["outcome"] = None
    told = winner(point)
    if body.get("winner") is not None and body["winner"] != told:
        point.update(player=None, outcome=None)
    else:
        point["winner"] = told


def _known(point: dict) -> None:
    if point["player"] not in (None, 1, 2, 3, 4) or point["outcome"] not in (None, LET, *OUTCOMES):
        raise BadEdit("Joueur ou issue inconnus.")
    if point.get("winner") not in (None, 0, 1) or point.get("ends") not in (None, 0, 1):
        raise BadEdit("Équipe inconnue.")
    if point.get("server") not in (None, 1, 2, 3, 4):
        raise BadEdit("Serveur inconnu.")
    point["first_fault"] = int(bool(point["first_fault"]))
    point["sure"] = int(bool(point.get("sure")))


def _cut(c: sqlite3.Connection, video_id: int, points: list[dict], body: dict) -> int:
    """Point découpé à la main, du service à la balle morte, donc validé.

    Refait par-dessus un autre, il le remplace et garde qui l'a joué.
    """
    video = get_video(c, video_id)
    if body["end"] <= video["match_start"]:
        raise BadEdit("Cet instant est avant le début du match.")
    if body["end"] - body["start"] < 0.3:
        raise BadEdit("Ce point est trop court.")
    start = max(body["start"] - HAND[0], video["match_start"])
    end = min(body["end"] + HAND[1], video["info"]["duration"])
    old = [p for p in points if same(p, start, end)]
    # Ses marges s'arrêtent aux points voisins.
    for p in points:
        if p not in old and p["start"] < end and p["end"] > start:
            start, end = (p["end"], end) if p["start"] < start else (start, p["start"])
    if end - start < 1:
        raise BadEdit("Il y a déjà un point ici.")
    known = old[0] if len(old) == 1 else {}
    before = [p for p in points if p["end"] <= start] or points[:1]
    point = {
        "id": known.get("id"), "start": round(start, 2), "end": round(end, 2), "status": "valide", "manual": 1,
        "near_team": before[-1]["near_team"] if before else 1,
        **{key: body.get(key, known.get(key)) for key in ("player", "outcome", "winner")},
        "first_fault": body.get("first_fault", known.get("first_fault", 0)),
        "server": known.get("server"), "score": known.get("score"), "opens": known.get("opens"), "ends": known.get("ends"),
    }  # fmt: skip
    _agree(point, body)
    _known(point)
    if all(point[key] == known.get(key) for key in ("player", "outcome")):
        point["forced_by"] = known.get("forced_by")
    remember(c, video_id)
    for p in old:
        c.execute("DELETE FROM points WHERE id = ?", [p["id"]])
    _save(c, video_id, point)
    new = point["id"] or c.execute("SELECT max(id) FROM points WHERE video_id = ?", [video_id]).fetchone()[0]
    _identify(c, video_id, keep_teams=True)
    return new


def _left_out(c: sqlite3.Connection, video_id: int, point: dict, start: float, end: float) -> list[dict]:
    """L'autre point de l'extrait, quand « Fin ici » ou « Début ici » vient de l'en retirer, sans la pause entre les deux."""
    if (point["start"], point["end"]) == (start, end) or (tracks := get_tracks(video_id)) is None:
        return []
    a = get_activity(c, video_id, tracks)
    before, after = around(get_video(c, video_id), a.sound)
    spans = []
    if (t := another(a, point["end"], end, before)) is not None:
        spans.append((t, end))
    if (t := another(a.backwards(), -point["start"], -start, after)) is not None:
        spans.append((start, -t))
    return [{"start": round(a, 2), "end": round(b, 2), "manual": 1, "near_team": point["near_team"]} for a, b in spans]


def _stretch(point: dict, edge: str, by: float, before: dict | None, after: dict | None, video: dict) -> None:
    """Ajoute `by` secondes à un bout du point, ou en retire si c'est négatif, sans mordre sur ses voisins."""
    if edge == "end":
        room = (after["start"] if after else video["info"]["duration"]) - point["end"]
    else:
        room = point["start"] - (before["end"] if before else video["match_start"])
    if by > 0 and room < 0.05:
        if (after if edge == "end" else before) is None:
            raise BadEdit("La vidéo s'arrête là." if edge == "end" else "Le match commence là.")
        raise BadEdit(
            "Le point suivant commence juste après. Rogne d'abord son début."
            if edge == "end"
            else "Le point précédent finit juste avant. Rogne d'abord sa fin."
        )
    by = min(by, max(room, 0))
    if point["end"] - point["start"] + by < 1:
        raise BadEdit("Le point ne peut pas être plus court.")
    point[edge] = round(point[edge] + (by if edge == "end" else -by), 2)
    point["manual"] = 1


def opponents(player: int) -> tuple[int, int]:
    return (3, 4) if player <= 2 else (1, 2)


def quality(c: sqlite3.Connection, video_id: int) -> dict | None:
    """Mesure la découpe automatique sur la partie déjà vérifiée, du début au premier point non traité.

    Ce qui n'a pas été analysé ne compte pas : personne n'y a cherché de points.
    """
    tracks = get_tracks(video_id)
    if tracks is None:
        return None
    seen = float(tracks.t[0]), float(tracks.t[-1])
    rows = [p for p in played(c, video_id) if p["end"] > seen[0] and p["start"] < seen[1]]
    checked = []
    for p in rows:
        if p["status"] == "propose":
            break
        checked.append(p)
    if not any(p["status"] == "valide" for p in checked):
        return None
    limit = max(p["end"] for p in checked)
    proposed = c.execute(
        "SELECT start, end FROM proposals WHERE video_id = ? AND start < ? ORDER BY start", [video_id, limit]
    )
    truth = [(p["start"], p["end"]) for p in checked if p["status"] == "valide"]
    return {"jusqua": limit, **compare([tuple(r) for r in proposed], truth)}


def second_ball(point: dict) -> bool:
    """La première balle de service a-t-elle été ratée ? C'est toujours le cas avant une double faute."""
    return bool(point["first_fault"]) or point["outcome"] == "double_faute"


def winner(point: dict) -> int | None:
    """Équipe qui gagne le point, 0 ou 1, d'après son issue, ou parce que quelqu'un l'a dit."""
    if not (point["player"] and point["outcome"]):
        return point.get("winner")
    team = (point["player"] - 1) // 2
    return team if point["outcome"] == "gagnant" else 1 - team


@lru_cache(maxsize=4)
def _services(video_id: int, begin: float, _tracks: int, _hits: int) -> list[tuple[serves.Point, int | None]]:
    sound = folder(video_id) / "hits.npy"
    a = activity(get_tracks(video_id), np.load(sound) if sound.exists() else None, begin)
    points = serves.read(a)
    return list(zip(points, serves.sides(points))) if serves.legible(points) else []


def services(c: sqlite3.Connection, video_id: int) -> list[tuple[serves.Point, int | None]]:
    """Services lus dans les déplacements, et leur côté. Aucun s'ils ne se lisent pas assez bien."""
    paths = [folder(video_id) / name for name in ("tracks.npz", "hits.npy")]
    if not paths[0].exists():
        return []
    return _services(video_id, get_video(c, video_id)["match_start"], *(p.stat().st_mtime_ns if p.exists() else 0 for p in paths))


# À quel point ce que montre la balle dit vrai : (justes, faux) sur un premier match vérifié à la main, pris pour dix points.
TRUST = {"sol": (7.5, 2.5), "vitre": (5.5, 4.5), "dehors": (7.5, 2.5), "vol": (5.5, 4.5)}
CLEAR = 0.8  # au-delà, le gagnant proposé n'est plus une question : vrai 12 fois sur 13 sur ce match, une fois les jeux connus


def reliable(c: sqlite3.Connection) -> dict[str, tuple[int, int]]:
    """Pour chaque indice de la balle, combien de fois il disait vrai et faux dans les points notés, tous matchs confondus."""
    out = {how: [0, 0] for how in TRUST}
    for row in c.execute("SELECT id FROM videos WHERE copy_of IS NULL AND camera IS NOT NULL ORDER BY id DESC LIMIT ?", [learn.MATCHES]).fetchall():
        noted = [p for p in played(c, row["id"], "valide") if winner(p) is not None and p["outcome"] != "double_faute"]
        lost = flight.endings(c, get_video(c, row["id"]), noted)
        for p in noted:
            if p["id"] in lost:
                team, how = lost[p["id"]]
                out[how][team == winner(p)] += 1
    return {how: tuple(n) for how, n in out.items()}


def hints(c: sqlite3.Connection, video_id: int, points: list[dict]) -> dict[int, dict]:
    """Ce que la balle dit de la fin de chaque point : équipe qui perd, indice, et probabilité que l'équipe 0 gagne."""
    lost = flight.endings(c, get_video(c, video_id), points)
    if not lost:
        return {}
    sure = {how: (a + TRUST[how][0]) / (a + b + sum(TRUST[how])) for how, (a, b) in reliable(c).items()}
    return {i: {"loser": team, "how": how, "chance": sure[how] if team else 1 - sure[how]} for i, (team, how) in lost.items()}


@lru_cache(maxsize=2)
def _scene(video_id: int, *_version) -> blame.Scene:
    with db() as c:
        return blame.Scene(c, get_video(c, video_id), get_tracks(video_id), np.load(folder(video_id) / "hits.npy"))


@lru_cache(maxsize=8192)
def _clues(start: float, end: float, *version) -> np.ndarray:
    return _scene(*version).clues(start, end)


def clues(c: sqlite3.Connection, video_id: int, points: list[dict]) -> dict[int, np.ndarray]:
    """Pour chaque point, ce qui désigne l'un ou l'autre des deux joueurs de chaque côté. Vide sans balle, sans son ou sans caméra."""
    paths = [folder(video_id) / name for name in ("tracks.npz", "hits.npy")]
    camera = get_video(c, video_id)["camera"]
    size = c.execute("SELECT count(flights), total(length(flights)), total(length(path)) FROM balls WHERE video_id = ?", [video_id]).fetchone()
    if not (camera and size[0] and all(p.exists() for p in paths)):
        return {}
    version = video_id, camera, tuple(size), *(p.stat().st_mtime_ns for p in paths)
    return {p["id"]: _clues(p["start"], p["end"], *version) for p in points}


def faults(c: sqlite3.Connection) -> tuple[np.ndarray, list[int]]:
    """Poids des indices, et fautes notées qu'il aurait données au bon joueur sans les avoir apprises : justes, fausses."""
    seen, first = [], []
    for row in c.execute("SELECT id FROM videos WHERE copy_of IS NULL AND camera IS NOT NULL ORDER BY id DESC LIMIT ?", [learn.MATCHES]).fetchall():
        noted = [p for p in played(c, row["id"], "propose", "valide") if p["player"] and p["outcome"] in ("directe", "provoquee")]
        found = clues(c, row["id"], noted)
        for p in noted:
            if p["id"] in found:
                slot = players_of(p).index(p["player"])
                seen.append(found[p["id"]][slot // 2])
                first.append(slot % 2 == 0)
    if not seen:
        return blame.WEIGHTS, [0, 0]
    seen, first, own = np.array(seen), np.array(first), len(seen) >= blame.ENOUGH
    chance = blame.tried(seen, first) if own else 1 / (1 + np.exp(-seen @ blame.WEIGHTS))
    right = int(((chance > 0.5) == first).sum())
    return blame.fit(seen, first) if own else blame.WEIGHTS, [right, len(first) - right]


def culprits(c: sqlite3.Connection, video_id: int, points: list[dict], weights: np.ndarray) -> dict[int, list]:
    """Pour chaque point, si c'est une faute de l'équipe 0, puis si elle est de l'équipe 1 : le joueur probable, et sa chance."""
    out, found = {}, clues(c, video_id, points)
    for p in points:
        if p["id"] not in found:
            continue
        who, sides = players_of(p), []
        for side, chance in enumerate(1 / (1 + np.exp(-found[p["id"]] @ weights))):
            sides.append([who[2 * side + int(chance < 0.5)], round(float(max(chance, 1 - chance)), 2)])
        out[p["id"]] = sorted(sides)  # joueurs 1 et 2, puis 3 et 4
    return out


def _real(read: list[serves.Point], legible: bool) -> float:
    """Probabilité qu'un extrait que personne n'a vérifié soit bien un point.

    Sur trois matchs vérifiés : un service à la fois mal lu et aussitôt fini, 2 fois sur 7 ; les autres, 263 fois sur 267.
    """
    if not legible:
        return 0.95
    return 0.8 if not read else 0.4 if read[-1].force < 1.25 and read[-1].end - read[-1].start < 3 else 0.97


def scoreboard(c: sqlite3.Connection, video_id: int) -> dict:
    """Serveur et score avant chaque point, jeux joués, et endroits où le compte ne tombe pas juste."""
    points, seen = played(c, video_id, "propose", "valide"), services(c, video_id)
    told = hints(c, video_id, points)

    def serve(k: int, point: dict) -> score.Serve:
        found, side = seen[k]
        return score.Serve(found.start, players_of(point)[found.server], side, float(np.clip((found.force + 1) / 2.5, 0.1, 1)))

    clips, free, before = [], list(range(len(seen))), -1.0
    for i, p in enumerate(points):
        # Le début a pu être rogné jusqu'après le service.
        mine = [k for k in free if max(p["start"] - 4, before - 1) <= seen[k][0].start <= p["end"] - 1]
        free = [k for k in free if k not in mine]
        before, read = p["end"], [serve(k, p) for k in mine]
        fault = p["outcome"] == "double_faute"
        if fault and p["player"]:  # c'est le serveur, quelqu'un l'a dit
            side = read[-1].side if read else None
            read = [*read[:-1], score.Serve(p["start"], p["player"], side)]
        if p["first_fault"]:  # la première balle, ratée, n'est pas un autre point
            read = [s for s in read if s is read[-1] or s.player != read[-1].player or read[-1].t - s.t > score.FIRST[1]]
        clips.append(score.Clip(p["id"], p["start"], p["end"], winner(p), p["server"], p["score"], read, fault,
                                p["status"] == "valide" or bool(p["manual"]),
                                told.get(p["id"], {}).get("chance", 0.5), _real([seen[k][0] for k in mine], bool(seen)), bool(p["sure"]), p["outcome"] == LET,
                                None if p["opens"] is None else bool(p["opens"]), i > 0 and p["near_team"] != points[i - 1]["near_team"], p["ends"]))  # fmt: skip
    limit = points[-1]["end"] if points else 0
    loose = [serve(k, min(points, key=lambda p: abs(p["start"] - seen[k][0].start))) for k in free if seen[k][0].start < limit]
    video = get_video(c, video_id)
    golden, nothing = video["golden"], [p["start"] for p in load(c, video_id, "rien")]
    board = _with_tally(video, lambda shown: score.read(clips, loose, None if golden is None else bool(golden), nothing, shown))
    for alert in board["alerts"]:
        if alert["kind"] == "oublie":
            alert["span"] = _forgotten(c, video, points, [seen[k][0] for k in free], alert["t"])
    # Un jeu qui ne tombe pas juste : d'abord ce qui se voit dans la vidéo, sinon une seule question, qui l'a gagné.
    odd = {i for i, game in enumerate(board["games"]) if game["odd"]}
    seen_there = {a["game"] for a in board["alerts"] if a["again"] or a.get("span")}
    board["alerts"] = [a for a in board["alerts"] if not (
        a["kind"] == "jeu" and a["game"] in seen_there or a["kind"] == "oublie" and not a["span"] and a["game"] in odd)]
    by_id = {p["id"]: p for p in points}
    for game in board["games"]:
        game["start"] = by_id[game["clips"][0]]["start"] if game["clips"] else None
    for i, now in board["points"].items():
        hint = told.get(i)
        now["ball"] = hint and {"loser": hint["loser"], "how": hint["how"]}
    return {**board, "ask": _questions(board, by_id), "auto": golden is None, "legible": bool(seen)}


_teams: dict[tuple, int] = {}  # équipe de la première ligne, quand il n'y a plus de doute : le score ne se calcule alors qu'une fois


def _with_tally(video: dict, read: Callable[[list], dict]) -> dict:
    """Le score, aidé du tableau de la vidéo quand il est rempli et qu'on sait quelle équipe est sur sa première ligne."""
    shown, team = tally.history(video["tally"] or []), video["tally_team"]
    if not shown or team == -1:
        return {**read([]), "tally": {"team": team, "auto": False, "used": False, "lost": False} if shown else None}
    known = video["id"], tuple(shown)
    tried = (team,) if team is not None else (_teams[known],) if known in _teams else (0, 1)
    ways = {k: [(t, (b, a, d, e) if k else (a, b, e, d)) for t, (a, b, e, d) in shown] for k in tried}
    boards = {k: read(way) for k, way in ways.items()}
    best = min(boards, key=lambda k: (not boards[k]["used"], boards[k]["cost"]))
    board, other = boards[best], boards.get(1 - best)
    if other and board["used"] and other["cost"] - board["cost"] > 5 * SIDED:
        _teams[known] = best
    # `lost` : sans certitude sur les équipes, mieux vaut demander que compter les jeux à l'envers.
    lost = bool(other and other["used"] and other["cost"] - board["cost"] < SIDED)
    board = read([]) if lost else board
    return {**board, "tally": {"team": best if board["used"] else team, "auto": team is None, "used": board["used"], "lost": lost}}


def _questions(board: dict, points: dict[int, dict]) -> dict[str, list[int]]:
    """Points dont il faut demander le gagnant, les plus incertains d'abord : le dernier de chaque jeu, qui dit qui le gagne, puis les autres."""
    doubt = {
        i: abs(now["chance"] - 0.5) for i, now in board["points"].items()
        if winner(points[i]) is None and points[i]["outcome"] != "double_faute" and now["counts"]
    }  # fmt: skip
    last = {game["clips"][-1] for game in board["games"] if game["clips"] and not game["shown"]}
    return {
        "games": sorted((i for i, d in doubt.items() if i in last and d < score.CERTAIN - 0.5), key=doubt.get),
        "points": sorted((i for i, d in doubt.items() if i not in last and d < CLEAR - 0.5), key=doubt.get),
    }


def counted(c: sqlite3.Connection, video_id: int, board: dict) -> list[dict]:
    """Points du match : ceux que quelqu'un a validés, et les autres quand le score les prend pour des points. Sans ceux à remettre."""
    points = [p for p in played(c, video_id, "propose", "valide") if p["outcome"] != LET]
    return [p for p in points if p["status"] == "valide" or p["manual"] or board["points"][p["id"]]["real"] >= 0.5]


def _forgotten(c: sqlite3.Connection, video: dict, points: list[dict], free: list, t: float) -> list[float] | None:
    """L'extrait à ajouter pour le point oublié dont le service a été lu à cet instant. None si rien n'a été lu, ou sans place."""
    found = next((s for s in free if abs(s.start - t) < 0.1), None)
    if found is None:
        return None
    before, after = around(video, get_activity(c, video["id"], get_tracks(video["id"])).sound)
    low = max([video["match_start"], *(p["end"] for p in points if p["start"] < t)])
    high = min([video["info"]["duration"], *(p["start"] for p in points if p["start"] > t)])
    start, end = max(low, found.start - before), min(high, found.end + after)
    return [round(start, 2), round(end, 2)] if end - start >= 3 else None


def serving(points: list[dict], board: dict) -> dict[int, dict]:
    """Au service, par joueur : points joués, gagnés, premières balles passées."""
    out = {n: {"services": 0, "services_gagnes": 0, "premieres": 0} for n in range(1, 5)}
    for p in points:
        known = board["points"].get(p["id"])
        if not known or not known["server"] or not known["sure_server"] or not known.get("counts"):
            continue
        row, team = out[known["server"]], (known["server"] - 1) // 2
        won = 1 - team if p["outcome"] == "double_faute" else winner(p)
        if won is None:
            continue
        row["services"] += 1
        row["services_gagnes"] += won == team
        row["premieres"] += not second_ball(p)
    return out


def stats(c: sqlite3.Connection, video_id: int) -> dict:
    board = scoreboard(c, video_id)
    points = counted(c, video_id, board)
    names = get_video(c, video_id)["players"]
    tracks = get_tracks(video_id)
    moves = movement(tracks, points) if tracks and points else None
    served = serving(points, board)
    players, teams = [], [sum(winner(p) == team for p in points) for team in (0, 1)]
    for n in range(1, 5):
        mine = [p["outcome"] for p in points if p["player"] == n and p["outcome"]]
        row = {"player": n, "name": names[n - 1], **{o: mine.count(o) for o in OUTCOMES}}
        row["a_provoque"] = sum(p["forced_by"] == n for p in points)
        row.update(served[n])
        if moves and moves[n]["seen"]:
            row["distance"] = round(moves[n]["distance"] / moves[n]["points"], 1)
            row["net"] = round(100 * moves[n]["net"] / moves[n]["seen"])
        players.append(row)
    lengths = [p["end"] - p["start"] for p in points]
    return {
        "players": players,
        "teams": teams,
        "points": len(points),
        "remis": sum(p["outcome"] == LET for p in played(c, video_id, "propose", "valide")),
        "a_valider": sum(p["status"] == "propose" for p in points),
        "sans_gagnant": sum(winner(p) is None for p in points),
        "sans_issue": sum(not (p["player"] and p["outcome"]) for p in points),
        "premieres_ratees": sum(second_ball(p) for p in points),
        "premieres_notees": any(p["first_fault"] for p in points),
        "score": board,
        "sans_provoqueur": sum(p["outcome"] == "provoquee" and p["player"] and not p["forced_by"] for p in points),
        "temps_de_jeu": round(sum(lengths), 1),
        "duree_moyenne": round(sum(lengths) / len(lengths), 1) if lengths else 0,
    }
