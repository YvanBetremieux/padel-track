"""API de bout en bout, sans le modèle : les positions viennent du match simulé."""

import io
import json
import re
import time
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

import padel.store as store
import padel.detect
from padel import points as pts
from padel import serves
from padel.app import app, runner
from padel.audio import hits
from padel.court import EXACT
from padel.detect import downloaded
from padel.learn import lesson
from padel.tracks import Tracks, activity, follow, players_of, split_rallies
from padel.video import content_box, inspect, read_frames
from padel.worker import Job
from simulate import Camera, Match, Realistic, unhurried, write
from test_tracks import detections, whole

SMALL = Camera(width=640, height=288, bars=(32, 0))
CLIP = Match(duration=12, rallies=[(2, 6), (8, 11)], side_change=99)
MATCH = unhurried()


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "Match d'été.mp4"
    write(path, CLIP, SMALL, every=2)
    return path


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path / "data")
    monkeypatch.setenv("PADEL_DATA", str(tmp_path / "data"))
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


def wait(client, video_id, limit=40):
    for _ in range(limit * 10):
        jobs = client.get(f"/api/videos/{video_id}").json()["jobs"]
        assert not [j for j in jobs if j["status"] == "erreur"], jobs
        if all(j["status"] == "fini" for j in jobs):
            return jobs
        time.sleep(0.1)
    raise AssertionError(jobs)


def analysed(client, clip):
    """Vidéo courte, mais avec le suivi du match simulé complet."""
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    follow(detections(MATCH)).save(store.folder(video_id) / "tracks.npz")
    with store.db() as c:
        c.execute("UPDATE videos SET info = json_set(info, '$.duration', 108.0) WHERE id = ?", [video_id])
        pts.segment(c, video_id, 0)
        c.execute("DELETE FROM undo")
    return video_id


def test_video_basics(clip):
    info = inspect(clip)
    assert (info["width"], info["height"], info["has_audio"]) == (640, 288, True)
    assert info["duration"] == pytest.approx(12, abs=0.2)
    assert np.allclose(content_box(clip, 12), SMALL.content, atol=2)
    times = [t for t, _ in read_frames(clip, 3, 9, fps=6)]
    assert 3 <= times[0] < 3.2 and times[-1] < 9
    assert len({int(t * 6 + 1e-6) for t in times}) == len(times) >= 34


def test_resuming_reads_the_remaining_frames_only(clip):
    whole = [t for t, _ in read_frames(clip, 0, 8, fps=6)]
    again = [t for t, _ in read_frames(clip, whole[20] + 1e-3, 8, fps=6)]
    assert set(int(t * 6 + 1e-6) for t in whole[21:]) <= set(int(t * 6 + 1e-6) for t in again)
    assert again[0] > whole[20]


def test_hits_are_heard(clip):
    found = hits(clip)
    assert all(np.abs(found - h).min() < 0.08 for h in CLIP.hits)
    assert len(found) <= len(CLIP.hits) + 2


def test_import_makes_a_light_version_with_the_same_times(client, clip):
    video = client.post("/api/videos", json={"path": f"'{clip}'"}).json()
    wait(client, video["id"])
    light = store.folder(video["id"]) / "lecture.mp4"
    a, b = ([t for t, _ in read_frames(p)] for p in (clip, light))
    assert np.allclose(a, b, atol=2e-3)
    assert client.get(f"/api/videos/{video['id']}/lecture.mp4", headers={"Range": "bytes=0-99"}).status_code == 206
    assert client.post("/api/videos", json={"path": str(clip)}).json()["id"] == video["id"]
    assert client.delete(f"/api/videos/{video['id']}").status_code == 200
    assert clip.exists() and not light.exists()


def test_errors_are_explained(client, tmp_path):
    fake = tmp_path / "texte.mp4"
    fake.write_text("pas une vidéo")
    assert "introuvable" in client.post("/api/videos", json={"path": "/rien.mp4"}).json()["detail"]
    assert "illisible" in client.post("/api/videos", json={"path": str(fake)}).json()["detail"]
    assert client.get("/api/videos/99").status_code == 404


def test_other_websites_are_refused(client):
    assert client.get("/api/videos", headers={"Origin": "https://exemple.fr"}).status_code == 403
    assert client.get("/api/videos", headers={"Host": "exemple.fr"}).status_code == 403


def test_calibration_needed_then_saved(client, clip):
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    assert client.post(f"/api/videos/{video_id}/analyse", json={}).status_code == 400
    x1, y1, x2, y2 = SMALL.content
    spots = {n: SMALL.project([(x, y, 0)])[0] for n, (x, y) in EXACT.items()}
    points = {n: list(p) for n, p in spots.items() if x1 <= p[0] <= x2 and y1 <= p[1] <= y2}
    few = client.post(f"/api/videos/{video_id}/terrain", json={"points": dict(list(points.items())[:3])})
    assert few.status_code == 400
    done = client.post(f"/api/videos/{video_id}/terrain", json={"points": points, "save": True}).json()
    assert max(done["errors"].values()) < 1
    assert client.get(f"/api/videos/{video_id}").json()["calibration"]["points"].keys() == points.keys()


def test_review_edit_undo_and_stats(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}/points"

    def do(action, **body):
        answer = client.post(f"{url}/{action}", json=body)
        assert answer.status_code == 200, answer.text
        return answer.json()

    start = client.get(url).json()["points"]
    assert len(start) >= 5
    first = start[0]["id"]
    do("set", id=first, player=1, outcome="gagnant")
    do("validate", id=first)
    do("set", id=start[1]["id"], player=1, outcome="directe")
    do("validate", id=start[1]["id"])
    stats = client.get(f"/api/videos/{video_id}/stats").json()
    assert stats["teams"] == [1, 1]
    assert stats["players"][0]["gagnant"] == stats["players"][0]["directe"] == 1
    assert stats["players"][0]["distance"] > 5
    assert "Coup gagnant" in client.get(f"/api/videos/{video_id}/points.csv").text

    third = start[2]
    middle = (third["start"] + third["end"]) / 2
    cut = do("split", id=third["id"], at=middle)["points"]
    assert [p["end"] for p in cut if p["id"] == third["id"]] == [middle] and len(cut) == len(start) + 1
    assert len(do("merge", id=third["id"])["points"]) == len(start)
    gone = do("delete", id=third["id"])
    assert third["id"] not in [p["id"] for p in gone["points"]]
    back = do("undo")
    assert back["show"] == third["id"]
    assert client.post(f"{url}/split", json={"id": first, "at": 0}).status_code == 400
    assert client.post(f"{url}/add", json={"at": start[0]["start"] + 1}).status_code == 400

    # La nouvelle découpe garde ce qui a été validé ou retouché.
    again = client.post(f"/api/videos/{video_id}/decoupe", json={"sensitivity": 1}).json()["points"]
    assert {first, start[1]["id"], third["id"]} <= {p["id"] for p in again}
    spans = sorted((p["start"], p["end"]) for p in again)
    assert all(b[0] >= a[1] - 2 for a, b in zip(spans, spans[1:]))


def test_the_winner_can_be_told_in_one_click(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    ids = [p["id"] for p in client.get(f"{url}/points").json()["points"]]

    def put(**body):
        answer = client.post(f"{url}/points/set", json={"id": ids[0], **body})
        assert answer.status_code == 200, answer.text
        point = answer.json()["points"][0]
        return point["winner"], point["player"], point["outcome"]

    assert put(winner=1) == (1, None, None)
    assert client.post(f"{url}/points/set", json={"id": ids[0], "winner": 2}).status_code == 400
    assert put(player=1) == (1, 1, None)
    assert put(outcome="gagnant") == (0, 1, "gagnant")  # l'issue dit le contraire : c'est elle qui vient d'être notée
    assert put(winner=1) == (1, None, None)  # et là, c'est le gagnant
    client.post(f"{url}/points/validate", json={"id": ids[0]})
    stats = client.get(f"{url}/stats").json()
    assert stats["teams"] == [0, 1] and stats["sans_issue"] == len(ids) and stats["sans_gagnant"] == len(ids) - 1
    assert client.get(f"{url}/points.csv").text.splitlines()[1].endswith(";Joueur 3 et Joueur 4;oui")
    client.post(f"{url}/points/undo", json={})
    assert client.post(f"{url}/points/undo", json={}).json()["points"][0]["winner"] == 0


def test_a_replayed_point_is_kept_but_not_counted(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    first, *others = client.get(f"{url}/points").json()["points"]

    def put(**body):
        point = client.post(f"{url}/points/set", json={"id": first["id"], **body}).json()["points"][0]
        return point["winner"], point["player"], point["outcome"]

    assert put(player=1) and put(outcome="gagnant") == (0, 1, "gagnant")
    assert put(outcome="a_remettre") == (None, None, "a_remettre")
    client.post(f"{url}/points/validate", json={"id": first["id"]})
    stats = client.get(f"{url}/stats").json()
    assert stats["remis"] == 1 and stats["points"] == len(others) and stats["teams"] == [0, 0]
    assert len(client.get(f"{url}/points.csv").text.splitlines()) == 1 + len(others)
    assert first["id"] not in sum(stats["score"]["ask"].values(), [])
    assert put(winner=1) == (1, None, None)  # finalement, il compte
    assert put(outcome="a_remettre")[2] == "a_remettre" and put(player=3) == (None, 3, None)


def test_a_point_says_which_game_it_is_in(client, clip):
    url = f"/api/videos/{analysed(client, clip)}/points"
    first, second, *_ = client.get(url).json()["points"]

    def opens(value):
        data = client.post(f"{url}/game", json={"id": first["id"], "opens": value}).json()
        return [p["opens"] for p in data["points"][:2]], data["show"]

    assert opens(True) == ([1, 0], first["id"]) and opens(False) == ([0, 1], first["id"]) and opens(None)[0] == [None, None]
    assert client.post(f"{url}/undo", json={}).json()["points"][0]["opens"] == 0


def test_an_extract_confirmed_as_a_point_stays_confirmed(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}/points"
    first = client.get(url).json()["points"][0]

    def sure():
        return [p["sure"] for p in client.get(url).json()["points"][:2]]

    assert sure() == [0, 0]
    client.post(f"{url}/set", json={"id": first["id"], "sure": True})
    client.post(f"{url}/set", json={"id": first["id"], "winner": 1})
    assert sure() == [1, 0]
    client.post(f"{url}/split", json={"id": first["id"], "at": (first["start"] + first["end"]) / 2})
    assert sure() == [0, 0]  # coupé en deux : la réponse ne vaut plus
    client.post(f"{url}/undo", json={})
    assert sure() == [1, 0]


def test_questions_start_with_the_games(client, clip, monkeypatch):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    with store.db() as c:
        c.execute("DELETE FROM points WHERE video_id = ?", [video_id])
        for k in range(9):
            c.execute("INSERT INTO points (video_id, start, end) VALUES (?, ?, ?)", [video_id, 10 * k + 1, 10 * k + 8])
    ids = [p["id"] for p in client.get(f"{url}/points").json()["points"]]
    lost = {i: (0 if k < 4 else 1, "sol") for k, i in enumerate(ids)}  # la balle : 4 points à l'équipe 1, puis 5 à l'équipe 0
    monkeypatch.setattr("padel.flight.endings", lambda c, video, points: {p["id"]: lost[p["id"]] for p in points})
    monkeypatch.setattr(pts, "services", lambda c, video_id: [])
    board = client.get(f"{url}/points").json()["score"]
    assert [g["winner"] for g in board["games"]] == [1, 0] and sorted(board["ask"]["games"]) == [ids[3], ids[7]]  # rien n'est validé
    assert board["points"][str(ids[0])]["ball"] == {"loser": 0, "how": "sol"} and board["points"][str(ids[0])]["chance"] < 0.3
    for i, team in ((ids[3], 1), (ids[7], 0)):
        data = client.post(f"{url}/points/set", json={"id": i, "winner": team}).json()
    assert data["score"]["ask"]["games"] == [] and ids[3] not in data["score"]["ask"]["points"]
    # Répondre ne valide pas l'extrait : ses bords n'ont pas été vérifiés, et la découpe apprend de ceux qui le sont.
    assert client.get(url).json()["points"] == {"propose": 9, "valide": 0}
    stats = client.get(f"{url}/stats").json()
    assert (stats["points"], stats["a_valider"], stats["teams"], stats["sans_gagnant"]) == (9, 9, [1, 1], 7)
    rows = client.get(f"{url}/points.csv").text.splitlines()
    assert len(rows) == 10 and rows[4].endswith(";Joueur 3 et Joueur 4;non")
    # Un jeu dont le gagnant ne fait plus de doute n'est pas demandé.
    monkeypatch.setattr("padel.score.CERTAIN", 0.5)
    client.post(f"{url}/points/undo", json={})
    assert client.get(f"{url}/points").json()["score"]["ask"]["games"] == []


def test_a_fault_is_given_to_one_of_the_losers(client, clip, monkeypatch):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}/points"
    assert "faults" not in next(iter(client.get(url).json()["score"]["points"].values()))  # sans la balle, rien à proposer
    clue = np.array([[2.0, 0, 0], [-2.0, 0, 0]])  # côté proche : la première place ; côté opposé : la seconde
    monkeypatch.setattr(pts, "clues", lambda c, video_id, points: {p["id"]: clue for p in points})
    with store.db() as c:
        c.execute("UPDATE videos SET camera = '[1, 0, 0, 0, 0, 0, 0, 5, -4, 3]' WHERE id = ?", [video_id])
    data = client.get(url).json()
    point = data["points"][0]
    slots, two = players_of(point), data["score"]["points"][str(point["id"])]["faults"]
    assert [player for player, _ in two] == sorted([slots[0], slots[3]]) and all(chance > 0.7 for _, chance in two)
    assert data["faults"] == [0, 0]
    # Les fautes notées contrôlent ces propositions : la première était juste, la seconde fausse.
    client.post(f"{url}/set", json={"id": point["id"], "player": slots[0], "outcome": "directe"})
    other = data["points"][1]
    data = client.post(f"{url}/set", json={"id": other["id"], "player": players_of(other)[1], "outcome": "provoquee"}).json()
    assert data["faults"] == [1, 1]
    # À partir de quelques dizaines de fautes, ce sont elles qui règlent les indices.
    monkeypatch.setattr("padel.blame.ENOUGH", 2)
    with store.db() as c:
        assert not np.allclose(pts.faults(c)[0], pts.blame.WEIGHTS)


def test_two_partners_are_exchanged_from_here_or_once(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}/points"
    points = client.get(url).json()["points"]
    who = lambda data: [players_of(p) for p in data["points"]]
    other = lambda slots, team: [{2 * team - 1: 2 * team, 2 * team: 2 * team - 1}.get(n, n) for n in slots]
    before, here = [players_of(p) for p in points], points[2]["id"]
    assert points[2]["near_team"] != points[3]["near_team"]  # le changement de côté est dans ce qui suit
    after = client.post(f"{url}/swap", json={"id": here, "team": 1, "onward": True}).json()
    assert who(after) == before[:2] + [other(slots, 1) for slots in before[2:]]
    # Une nouvelle recherche de qui est qui garde ce choix, des deux côtés du point.
    with store.db() as c:
        pts._identify(c, video_id, keep_teams=True)
    assert who(client.get(url).json()) == who(after)
    assert who(client.post(f"{url}/undo", json={}).json()) == before
    once = client.post(f"{url}/swap", json={"id": here, "team": 2}).json()
    assert who(once) == [*before[:2], other(before[2], 2), *before[3:]]


def test_a_doubt_about_names_is_asked_until_someone_answers(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}/points"
    points = client.get(url).json()["points"]
    assert {p["doubt"] for p in points} == {0}
    with store.db() as c:
        c.execute("UPDATE points SET doubt = 3 WHERE id = ?", [points[3]["id"]])
    data = client.post(f"{url}/names", json={"id": points[3]["id"], "team": 1}).json()["points"][3]
    assert (data["doubt"], data["named"]) == (2, 1)
    data = client.post(f"{url}/swap", json={"id": points[3]["id"], "team": 2, "onward": True}).json()["points"][3]
    assert (data["doubt"], data["named"]) == (0, 3)
    # Un match analysé avant que cela existe est revu à l'ouverture, une seule fois.
    with store.db() as c:
        c.execute("UPDATE points SET doubt = NULL, near_swap = 1 - near_swap WHERE id = ?", [points[0]["id"]])
        pts.settle_names(c, video_id)
        fresh = pts.load(c, video_id)[0]
    assert (fresh["doubt"], fresh["near_swap"]) == (0, points[0]["near_swap"])


def test_a_forced_error_names_who_forced_it(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    ids = [p["id"] for p in client.get(f"{url}/points").json()["points"]]

    def put(point, **body):
        answer = client.post(f"{url}/points/set", json={"id": ids[point], **body})
        assert answer.status_code == 200, answer.text
        return next(p for p in answer.json()["points"] if p["id"] == ids[point])

    put(0, player=3, outcome="provoquee")
    assert put(0, forced_by=1)["forced_by"] == 1
    for wrong in (3, 4, 7):  # lui-même, son partenaire, personne
        assert client.post(f"{url}/points/set", json={"id": ids[0], "forced_by": wrong}).status_code == 400
    assert put(0, player=4)["forced_by"] == 1  # même équipe : l'adversaire reste le bon
    assert put(0, player=2)["forced_by"] is None
    assert client.post(f"{url}/points/undo", json={}).json()["points"][0]["forced_by"] == 1
    assert put(0, outcome="directe")["forced_by"] is None
    put(0, player=3, outcome="provoquee", forced_by=1)
    put(1, player=4, outcome="provoquee")
    for i in ids[:2]:
        client.post(f"{url}/points/validate", json={"id": i})

    stats = client.get(f"{url}/stats").json()
    assert stats["teams"] == [2, 0] and stats["sans_provoqueur"] == 1
    assert [p["a_provoque"] for p in stats["players"]] == [1, 0, 0, 0]
    assert [p["provoquee"] for p in stats["players"]] == [0, 0, 1, 1]
    lines = client.get(f"{url}/points.csv").text.splitlines()
    assert ";Joueur 3;Faute provoquée;Joueur 1;;" in lines[1] and ";Joueur 4;Faute provoquée;;;" in lines[2]

    # Coupé en deux, le point garde son issue et son provoqueur sur la seconde partie seulement.
    first = client.get(f"{url}/points").json()["points"][0]
    halves = client.post(f"{url}/points/split", json={"id": ids[0], "at": (first["start"] + first["end"]) / 2}).json()
    assert [p["forced_by"] for p in halves["points"][:2]] == [None, 1]


def test_a_point_can_be_stretched_up_to_its_neighbours(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}/points"
    points = client.get(url).json()["points"]
    first, second, last = points[0], points[1], points[-1]

    def stretch(point, edge, by, status=200):
        answer = client.post(f"{url}/stretch", json={"id": point["id"], "edge": edge, "by": by})
        assert answer.status_code == status, answer.text
        if status == 200:
            now = next(p for p in answer.json()["points"] if p["id"] == point["id"])
            return now["start"], now["end"]
        return answer.json()["detail"]

    client.post(f"{url}/validate", json={"id": first["id"]})
    assert stretch(first, "end", 1) == pytest.approx((first["start"], first["end"] + 1))
    assert stretch(first, "end", -0.5) == pytest.approx((first["start"], first["end"] + 0.5))
    assert client.get(url).json()["points"][0]["status"] == "valide"
    back = client.post(f"{url}/undo", json={}).json()["points"][0]
    assert back["end"] == pytest.approx(first["end"] + 1)

    # Jamais sur le voisin, ni hors de la vidéo.
    assert stretch(first, "end", 30)[1] == second["start"]
    assert "suivant" in stretch(first, "end", 1, 400)
    assert "précédent" in stretch(second, "start", 1, 400)
    assert stretch(second, "start", -0.5)[0] == pytest.approx(second["start"] + 0.5)
    assert stretch(first, "end", 1)[1] == pytest.approx(second["start"] + 0.5)
    assert stretch(first, "start", 30)[0] == 0
    assert "commence là" in stretch(first, "start", 1, 400)
    assert stretch(last, "end", 30)[1] <= 108
    assert "plus court" in stretch(last, "end", -30, 400)

    # La nouvelle découpe ne défait pas ce réglage.
    client.post(f"/api/videos/{video_id}/decoupe", json={"sensitivity": 0.5})
    assert client.get(url).json()["points"][0]["start"] == 0


def test_the_other_point_of_an_extract_is_not_lost(client, clip):
    """Deux points dans un extrait : « Fin ici » garde le premier et rajoute le second, « Début ici » l'inverse."""
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}/points"
    one, two, three = client.get(url).json()["points"][:3]

    def do(action, **body):
        answer = client.post(f"{url}/{action}", json=body)
        assert answer.status_code == 200, answer.text
        return answer.json()["points"]

    count = len(do("merge", id=one["id"]))
    points = do("set", id=one["id"], end=one["end"])
    assert len(points) == count + 1 and points[0]["end"] == one["end"] and points[2]["id"] == three["id"]
    assert one["end"] <= points[1]["start"] <= two["start"] + 1.6 and points[1]["end"] == two["end"]
    assert points[1]["status"] == "propose" and points[1]["near_team"] == two["near_team"]
    assert len(do("undo")) == count  # une seule annulation pour le tout

    points = do("set", id=one["id"], start=two["start"])
    assert len(points) == count + 1 and points[1]["id"] == one["id"]
    assert points[0]["start"] == one["start"] and one["end"] - 2.1 <= points[0]["end"] <= two["start"]

    # Rogner la pause au bout d'un extrait n'invente pas de point.
    count = len(points)
    assert len(do("set", id=three["id"], end=three["end"] - 1.5)) == count
    assert len(do("set", id=three["id"], start=three["start"] + 1)) == count


def test_match_start_sets_the_warm_up_aside(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    before = client.get(f"{url}/points").json()["points"]
    client.post(f"{url}/points/validate", json={"id": before[0]["id"]})  # validé, puis reconnu comme échauffement
    begin = before[1]["end"] + 0.5

    video = client.post(f"{url}/debut", json={"t": begin}).json()
    after = client.get(f"{url}/points").json()["points"]
    assert video["match_start"] == pytest.approx(begin, abs=0.01)
    assert len(after) == len(before) - 2 == video["points"]["propose"] and video["points"]["valide"] == 0
    assert min(p["start"] for p in after) >= begin
    stats = client.get(f"{url}/stats").json()
    assert stats["points"] == stats["a_valider"] == len(after) and stats["sans_gagnant"] == len(after)
    assert client.post(f"{url}/points/add", json={"at": 1}).status_code == 400
    # Le point validé qui ne compte plus est signalé, avec le début qui le ferait revenir.
    aside = client.get(f"{url}/points").json()["aside"]
    assert aside["count"] == 1 and aside["back"] <= before[0]["start"]
    client.post(f"{url}/debut", json={"t": aside["back"]})
    again = client.get(f"{url}/points").json()
    assert again["aside"] is None and before[0]["id"] in [p["id"] for p in again["points"] if p["status"] == "valide"]
    client.post(f"{url}/debut", json={"t": begin})
    after = client.get(f"{url}/points").json()["points"]

    # Une correction non validée survit à un nouveau début, et effacer le début fait tout revenir.
    client.post(f"{url}/points/set", json={"id": after[0]["id"], "player": 2})
    client.post(f"{url}/debut", json={"t": 0})
    back = client.get(f"{url}/points").json()["points"]
    assert len(back) == len(before) and back[0]["status"] == "valide"
    assert [p["player"] for p in back if p["id"] == after[0]["id"]] == [2]
    assert client.post(f"{url}/debut", json={"t": 105}).status_code == 400


def test_analysis_begins_with_the_match(client, clip):
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    wait(client, video_id)
    with store.db() as c:
        c.execute("UPDATE videos SET calibration = ? WHERE id = ?", [json.dumps({"points": {}}), video_id])
    runner.stop()  # seuls les réglages de la tâche comptent ici
    client.post(f"/api/videos/{video_id}/debut", json={"t": 4})
    for body, expected in [({}, (4, True)), ({"start": 1, "duration": 3}, (4, False)), ({"start": 5, "duration": 3}, (5, False))]:
        params = client.post(f"/api/videos/{video_id}/analyse", json=body).json()["jobs"][0]["params"]
        assert (params["start"], params["entier"]) == expected
        with store.db() as c:
            c.execute("DELETE FROM jobs WHERE kind = 'analyse'")


MATCH_300 = Realistic(seed=5, duration=300)


@pytest.fixture
def scanned(client, clip, monkeypatch):
    """Vidéo dont la détection rend le match simulé. Donne son numéro, les intervalles lus, et de quoi analyser."""
    frames, asked = detections(MATCH_300), []

    class Fake:
        device, note, spent = "cpu", "", {}

        def __init__(self, *_):
            pass

        def run(self, _, start, end):
            asked.append((start, end))
            for t, people in frames:
                if start <= t < end:
                    # Terrain « identité » : les pieds, en pixels, sont directement en mètres.
                    boxed = [{**p, "box": [p["x"] - 0.5, p["y"] - 2, p["x"] + 0.5, p["y"]]} for p in people]
                    yield t, [{k: np.asarray(v, float).tolist() for k, v in p.items()} for p in boxed]

    monkeypatch.setattr("padel.detect.Detector", Fake)
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    wait(client, video_id)
    runner.stop()  # les tâches sont lancées ici, dans ce processus
    court = {"matrix": np.eye(3).tolist(), "k": 0, "center": [0, 0], "radius": 1}
    with store.db() as c:
        c.execute("UPDATE videos SET info = json_set(info, '$.duration', 300.0), calibration = ? WHERE id = ?",
                  [json.dumps({"points": {}, "court": court}), video_id])  # fmt: skip
    np.save(store.folder(video_id) / "hits.npy", MATCH_300.hits)

    def analyse(**body):
        asked.clear()
        answer = client.post(f"/api/videos/{video_id}/analyse", json=body)
        assert answer.status_code == 200, answer.text
        Job(answer.json()["jobs"][0]["id"]).run()
        return client.get(f"/api/videos/{video_id}").json()["jobs"][0]["result"]

    return video_id, asked, analyse


def test_a_trial_goes_on_until_the_point_is_over(client, scanned):
    """L'essai commence et finit en plein échange : il doit rendre ces deux points en entier."""
    video_id, asked, analyse = scanned
    long = [r for r in MATCH_300.rallies if r[1] - r[0] > 8]
    first, last = long[1], long[4]
    start, end = first[0] + 4, last[0] + 4
    result = analyse(start=start, duration=end - start)
    points = client.get(f"/api/videos/{video_id}/points").json()["points"]
    assert len(asked) > 1 and result["debut"] < start and result["fin"] > end
    assert points[0]["start"] <= first[0] + 0.2 and points[0]["end"] >= first[1] - 0.2
    assert points[-1]["start"] <= last[0] + 0.2 and points[-1]["end"] >= last[1] - 0.2


def test_an_analysis_can_be_continued(client, scanned):
    """Continuer ne refait rien, garde les points vérifiés, et le match entier ne lit que ce qui manque."""
    video_id, asked, analyse = scanned
    url = f"/api/videos/{video_id}"
    assert client.post(f"{url}/analyse", json={"points": 3}).status_code == 400  # rien à continuer
    trial = analyse(start=40, duration=60)
    points = client.get(f"{url}/points").json()["points"]
    for p in points:
        client.post(f"{url}/points/validate", json={"id": p["id"]})

    longer = analyse(points=3)
    assert longer["debut"] == trial["debut"] and not longer["entier"]
    assert min(a for a, _ in asked) > trial["fin"] - 0.5
    after = client.get(f"{url}/points").json()["points"]
    kept = [p for p in after if p["status"] == "valide"]
    assert [(p["start"], p["end"]) for p in kept] == [(p["start"], p["end"]) for p in points]
    new = after[len(points) :]
    assert len(new) == 3 and new[0]["start"] >= points[-1]["end"] and new[-1]["end"] <= longer["fin"] + 0.2
    assert all(any(p["start"] <= a + 0.2 and p["end"] >= b - 0.2 for a, b in MATCH_300.rallies) for p in new)
    with store.db() as c:
        a = pts.get_activity(c, video_id, pts.get_tracks(video_id))
        assert len(lesson(a, (1.5, 2), 0, pts.played(c, video_id)).truth) == len(points)  # ils servent à apprendre

    whole = analyse()
    assert whole["entier"] and (whole["debut"], whole["fin"]) == (0, 300)
    before, later = [s for s in asked if s[0] < 60], [s for s in asked if s[0] >= 60]
    assert (before[0][0], before[-1][1]) == (0, pytest.approx(trial["debut"], abs=0.5))
    assert later[0][0] >= longer["fin"] - 0.5 and later[-1][1] == 300
    assert all(a[1] == pytest.approx(b[0], abs=0.01) for x in (before, later) for a, b in zip(x, x[1:]))
    final = client.get(f"{url}/points").json()["points"]
    assert {p["id"] for p in points} <= {p["id"] for p in final if p["status"] == "valide"}
    assert all(any(min(p["end"], b) - max(p["start"], a) > 1 for p in final) for a, b in MATCH_300.rallies)
    assert client.post(f"{url}/analyse", json={"points": 3}).status_code == 400  # déjà jusqu'au bout


def test_the_search_for_points_stops_at_the_end_and_survives_a_crash(client, scanned, monkeypatch):
    video_id, asked, analyse = scanned
    trial = analyse(start=0, duration=60)
    run = padel.detect.Detector.run

    def crash(self, source, start, end):
        if len(asked) == 3:
            raise OSError("arrêt")
        yield from run(self, source, start, end)

    monkeypatch.setattr(padel.detect.Detector, "run", crash)
    with pytest.raises(OSError):
        analyse(points=100)
    monkeypatch.setattr(padel.detect.Detector, "run", run)
    asked.clear()
    with store.db() as c:
        Job(c.execute("SELECT max(id) FROM jobs").fetchone()[0]).run()
    result = client.get(f"/api/videos/{video_id}").json()["jobs"][0]["result"]
    assert asked[0][0] > trial["fin"] + 25  # repart de là où il s'était arrêté
    assert result["entier"] and result["fin"] == 300  # moins de 100 points : tout le match est lu


def test_points_arrive_while_others_are_being_checked(client, scanned, monkeypatch):
    """Valider, corriger et annuler pendant la recherche : rien ne se perd, et ce qui est affiché ne bouge pas."""
    video_id, asked, analyse = scanned
    url = f"/api/videos/{video_id}"
    analyse(start=0, duration=60)
    run, seen = padel.detect.Detector.run, []

    def listed():
        return client.get(f"{url}/points").json()["points"]

    def meanwhile(self, source, start, end):
        now = listed()
        for old in seen[-1:]:
            for p in old:
                assert p["id"] in [q["id"] for q in now]
        if len(seen) == 1:
            client.post(f"{url}/points/validate", json={"id": now[0]["id"]})
            client.post(f"{url}/points/stretch", json={"id": now[0]["id"], "edge": "end", "by": -0.5})
        if len(seen) == 5:
            assert len(now) > len(seen[1])  # arrivés depuis la correction, avant de l'annuler
            back = client.post(f"{url}/points/undo", json={}).json()["points"]
            assert [p["id"] for p in back] == [p["id"] for p in now] and back[0]["end"] == now[0]["end"] + 0.5
        seen.append(listed())
        yield from run(self, source, start, end)

    monkeypatch.setattr(padel.detect.Detector, "run", meanwhile)
    before = listed()
    analyse(points=6)
    after = listed()
    assert len(seen) > 5 and len(after) == len(before) + 6
    assert len({len(x) for x in seen}) >= 4  # ils sont arrivés en plusieurs fois
    assert [(p["id"], p["start"], p["end"]) for p in after[: len(before)]] == [(p["id"], p["start"], p["end"]) for p in before]
    assert all(a["end"] <= b["start"] + 0.01 for a, b in zip(after, after[1:]))
    assert after[0]["status"] == "valide"


def test_a_whole_match_gives_its_first_points_early(client, scanned, monkeypatch):
    """Lancé de zéro : on valide le début pendant que la suite s'analyse, même après un arrêt."""
    video_id, asked, analyse = scanned
    url = f"/api/videos/{video_id}"
    monkeypatch.setattr("padel.worker.FIRST", 100)
    monkeypatch.setattr("padel.worker.BACK", 40)
    run, seen = padel.detect.Detector.run, []

    def meanwhile(self, source, start, end):
        now = client.get(f"{url}/points").json()["points"]
        if now and not any(p["status"] == "valide" for p in now):
            client.post(f"{url}/points/validate", json={"id": now[0]["id"]})
        for old in seen[-1:]:  # ce qui est dans la liste y reste, sans bouger
            assert [(p["id"], p["start"], p["end"]) for p in now[: len(old)]] == [(p["id"], p["start"], p["end"]) for p in old]
        seen.append(now)
        if len(seen) == 9:
            raise OSError("arrêt")
        yield from run(self, source, start, end)

    monkeypatch.setattr(padel.detect.Detector, "run", meanwhile)
    with pytest.raises(OSError):
        analyse()
    with store.db() as c:
        job = c.execute("SELECT * FROM jobs ORDER BY id DESC").fetchone()
        assert not json.loads(job["result"])["entier"]  # arrêtée ici, il resterait une suite à chercher
        Job(job["id"]).run()
    points = client.get(f"{url}/points").json()["points"]
    assert not any(seen[:5]) and len(seen[6]) >= 1  # rien avant 100 s, puis au fur et à mesure
    assert len({len(x) for x in seen}) >= 4 and len(points) > len(seen[8])
    assert points[0]["status"] == "valide" and all(a["end"] <= b["start"] + 0.01 for a, b in zip(points, points[1:]))
    assert all(any(min(p["end"], b) - max(p["start"], a) > 1 for p in points) for a, b in MATCH_300.rallies)
    assert client.get(url).json()["jobs"][0]["result"]["entier"]

    # Relancé une fois fini : rien n'est relu, seuls les points non vérifiés sont refaits.
    monkeypatch.setattr(padel.detect.Detector, "run", run)
    assert analyse()["entier"] and not asked
    again = client.get(f"{url}/points").json()["points"]
    assert again[0] == points[0] and abs(len(again) - len(points)) <= 1


def test_a_whole_match_cut_by_hand_gets_no_points(client, scanned):
    video_id, asked, analyse = scanned
    url = f"/api/videos/{video_id}"
    client.post(f"{url}/main", json={"on": True})
    one = client.post(f"{url}/points/cut", json={"start": 5, "end": 9}).json()["show"]
    assert analyse()["entier"]
    assert [p["id"] for p in client.get(f"{url}/points").json()["points"]] == [one]
    assert len(client.post(f"{url}/main", json={"on": False}).json()["jobs"]) and len(client.get(f"{url}/points").json()["points"]) > 5


def test_the_next_points_are_kept_ahead(client, scanned, monkeypatch):
    video_id, asked, analyse = scanned
    url = f"/api/videos/{video_id}"

    def jobs():
        return [(j["status"], j["params"].get("points")) for j in client.get(url).json()["jobs"] if j["kind"] == "analyse"]

    analyse(start=0, duration=60)
    last = analyse(points=3, ahead=True)
    with store.db() as c:
        c.execute("UPDATE jobs SET status = 'fini'")
    points = client.get(f"{url}/points").json()["points"]
    for left in range(len(points) - 1, 1, -1):  # la recherche repart dès qu'il en reste moins de 3
        assert len(jobs()) == 2
        client.post(f"{url}/points/validate", json={"id": points[len(points) - 1 - left]["id"]})
    assert jobs()[0] == ("attente", 3) and len(jobs()) == 3

    # Arrêtée en route, elle garde ce qu'elle a trouvé et ne repart pas toute seule.
    run = padel.detect.Detector.run

    def crash(self, source, start, end):
        if len(client.get(f"{url}/points").json()["points"]) > len(points):
            raise OSError("arrêt")
        yield from run(self, source, start, end)

    monkeypatch.setattr(padel.detect.Detector, "run", crash)
    number = client.get(url).json()["jobs"][0]["id"]
    with pytest.raises(OSError):
        Job(number).run()
    with store.db() as c:
        c.execute("UPDATE jobs SET status = 'erreur' WHERE id = ?", [number])
    client.post(f"/api/taches/{number}/oublier", json={})
    video = client.get(url).json()
    assert video["ahead"] == 0 and video["jobs"][0]["status"] == "fini" and video["jobs"][0]["result"]["fin"] > last["fin"]
    found = client.get(f"{url}/points").json()["points"]
    monkeypatch.setattr(padel.detect.Detector, "run", run)
    analyse(points=2)
    assert len(client.get(f"{url}/points").json()["points"]) == len(found) + 2


def test_what_was_scanned_is_redone_when_court_or_model_changes(client, scanned):
    video_id, asked, analyse = scanned
    analyse(start=40, duration=60)
    analyse(start=40, duration=60)
    assert all(b <= 40 or a >= 100 for a, b in asked)  # seulement les bords, pour finir les points
    analyse(start=40, duration=60, model="small")
    assert asked[0] == (40, 100)
    with store.db() as c:
        c.execute("UPDATE videos SET calibration = json_set(calibration, '$.court.center', json('[0.3, 0]'))")
    analyse(start=40, duration=60, model="small")
    assert asked[0] == (40, 100)


def test_download_is_only_announced_when_the_model_is_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("RF_HOME", str(tmp_path))
    assert not downloaded("nano")
    (tmp_path / "rf-detr-nano.pth").touch()
    assert downloaded("nano") and not downloaded("small")


def test_rhythm_shows_the_pause_between_two_points(client, clip):
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    assert client.get(f"/api/videos/{video_id}/rythme").json()["pace"] == []
    video_id = analysed(client, clip)
    rhythm = client.get(f"/api/videos/{video_id}/rythme").json()
    pace, t = np.array(rhythm["pace"]), rhythm["start"] + rhythm["step"] * np.arange(len(rhythm["pace"]))
    (_, end), (start, _) = MATCH.rallies[:2]
    playing = np.any([(t > a) & (t < b) for a, b in MATCH.rallies], axis=0)
    assert pace[playing].mean() > 1.5 * pace[(t > end + 2) & (t < start - 1)].mean()


def test_corrections_of_a_match_serve_the_next_one(client, clip, tmp_path):
    """Un premier match vérifié de bout en bout, puis un second : appris, utilisé, et débrayable."""
    videos = []
    for seed in (71, 72):
        match = Realistic(seed=seed, duration=700)
        path = tmp_path / f"{seed}.mp4"
        path.write_bytes(clip.read_bytes())
        videos.append(video_id := client.post("/api/videos", json={"path": str(path)}).json()["id"])
        wait(client, video_id)
        follow(detections(match, seed)).save(store.folder(video_id) / "tracks.npz")
        with store.db() as c:
            c.execute("UPDATE videos SET info = json_set(info, '$.duration', 700.0) WHERE id = ?", [video_id])
            pts.segment(c, video_id, 0)
            if seed == 71:
                c.execute("DELETE FROM points")
                rows = [(video_id, a - 1.5, b + 3, "valide") for a, b in match.rallies]
                c.executemany("INSERT INTO points (video_id, start, end, status) VALUES (?, ?, ?, ?)", rows)
    pts.teach(sound=False)
    url = f"/api/videos/{videos[1]}"
    before = client.get(f"{url}/points").json()
    assert before["learning"]["ready"] and before["learning"]["used"] == 0  # rien ne change sans qu'on le demande
    assert before["learning"]["after"] < before["learning"]["before"]
    # Un point déjà vérifié garde ce qui avait été proposé, pour mesurer honnêtement la découpe.
    first = before["points"][0]
    client.post(f"{url}/points/validate", json={"id": first["id"]})
    after = client.post(f"{url}/decoupe", json={"sensitivity": 0}).json()
    assert after["learning"]["used"] == after["learning"]["points"] >= 20
    assert after["points"][0]["status"] == "valide" and after["points"][0]["end"] == first["end"]
    assert after["quality"]["trouves"] == 1 and after["quality"]["ecart_moyen_s"] == 0
    spans = [[(p["start"], p["end"]) for p in x["points"]] for x in (before, after)]
    assert whole(spans[1], match.rallies) > whole(spans[0], match.rallies)
    back = client.post(f"{url}/decoupe", json={"sensitivity": 0, "learned": False}).json()
    assert back["learning"]["used"] == 0 and not back["learning"]["on"]
    assert [(p["start"], p["end"]) for p in back["points"]] == spans[0]


def test_deleting_what_is_not_play_cleans_the_rest_of_the_match(client, clip):
    """L'ancien rapport ne connaît pas le tri : il est refait tout seul, et la suite du match en profite."""
    match = Realistic(seed=82, duration=1500, lively=0.9)
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    wait(client, video_id)
    follow(detections(match, 82)).save(store.folder(video_id) / "tracks.npz")
    url = f"/api/videos/{video_id}"

    def is_play(p):
        return any(min(p["end"], y) - max(p["start"], x) > 0.3 for x, y in match.rallies)

    with store.db() as c:
        c.execute("UPDATE videos SET info = json_set(info, '$.duration', 1500.0) WHERE id = ?", [video_id])
        c.execute("DELETE FROM points")
        pts.segment(c, video_id, 0)
        for p in [p for p in pts.load(c, video_id) if p["end"] < 900]:
            pts._save(c, video_id, {**p, "status": "valide" if is_play(p) else "supprime"})
        seen = pts.checked(c)
        old = {"points": seen, "before": 38, "after": 59, "model": None, "seen": seen}
        c.execute("INSERT INTO learned VALUES (0, ?)", [json.dumps(old)])
    for _ in range(300):
        data = client.get(f"{url}/points").json()
        if data["learning"]["ready"]:
            break
        time.sleep(0.1)
    sorts = data["learning"]["sorts"]
    assert sorts["removed"] > 0.6 * sorts["extra"] > 5 and sorts["lost"] <= 1
    after = client.post(f"{url}/decoupe", json={"sensitivity": 0}).json()
    left = [[p for p in x["points"] if p["status"] == "propose"] for x in (data, after)]
    extra = [sum(not is_play(p) for p in x) for x in left]
    assert extra[1] < 0.5 * extra[0] and len(left[1]) - extra[1] >= len(left[0]) - extra[0] - 1
    back = client.post(f"{url}/decoupe", json={"sensitivity": 0, "learned": False}).json()
    assert len(back["points"]) == len(data["points"])


def test_a_match_can_be_started_over_without_losing_anything(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    wait(client, video_id)
    client.post(f"{url}/noms", json={"players": ["Zoé", "Yann", "Xavier", "Wanda"]})
    first, second = client.get(f"{url}/points").json()["points"][:2]
    client.post(f"{url}/points/validate", json={"id": first["id"]})
    client.post(f"{url}/points/delete", json={"id": second["id"]})
    with store.db() as c:
        c.execute("INSERT INTO frames VALUES (?, 1.5, '[]')", [video_id])
        before = pts.load(c, video_id)

    copy = client.post(f"{url}/recommencer").json()
    assert copy["name"] == "Match d'été (essai 2)" and copy["players"][0] == "Zoé" and copy["ready"] and copy["analysed"]
    assert copy["points"] == {"propose": len(before), "valide": 0}  # le point supprimé est de nouveau proposé
    again = client.post(f"/api/videos/{copy['id']}/recommencer").json()
    assert again["name"] == "Match d'été (essai 3)" and again["copy_of"] == video_id
    # Ce qu'on fait dans l'essai ne change pas l'original, et n'apprend pas deux fois la même chose.
    point = client.get(f"/api/videos/{copy['id']}/points").json()["points"][0]
    client.post(f"/api/videos/{copy['id']}/points/validate", json={"id": point["id"]})
    with store.db() as c:
        assert pts.load(c, video_id) == before and pts.checked(c) == 1
        assert c.execute("SELECT count(*) FROM frames WHERE video_id = ?", [copy["id"]]).fetchone()[0] == 1
    assert client.post("/api/videos", json={"path": str(clip)}).json()["id"] == video_id
    # L'original oublié, l'essai garde sa vidéo et devient un match comme les autres.
    client.delete(url)
    left = client.get(f"/api/videos/{copy['id']}").json()
    assert left["ready"] and left["analysed"] and left["copy_of"] is None and left["points"]["valide"] == 1


def test_only_an_analysed_match_can_be_started_over(client, clip):
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    wait(client, video_id)
    assert client.post(f"/api/videos/{video_id}/recommencer").status_code == 400
    assert client.post("/api/videos/99/recommencer").status_code == 404


def test_a_double_fault_is_the_servers_and_gives_the_point_away(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    ids = [p["id"] for p in client.get(f"{url}/points").json()["points"]]
    said = client.post(f"{url}/points/set", json={"id": ids[0], "player": 3, "outcome": "double_faute"})
    assert said.status_code == 200 and said.json()["points"][0]["outcome"] == "double_faute"
    assert client.post(f"{url}/points/set", json={"id": ids[0], "forced_by": 1}).status_code == 400  # personne ne la provoque
    client.post(f"{url}/points/validate", json={"id": ids[0]})
    stats = client.get(f"{url}/stats").json()
    assert stats["teams"] == [1, 0] and stats["sans_issue"] == stats["a_valider"] == len(ids) - 1
    assert [(p["double_faute"], p["directe"]) for p in stats["players"]] == [(0, 0), (0, 0), (1, 0), (0, 0)]
    assert client.get(f"{url}/points.csv").text.splitlines()[1].endswith("Joueur 3;Double faute;;oui;Joueur 3;0 - 0;0 - 0;Joueur 1 et Joueur 2;oui")
    assert stats["premieres_ratees"] == 1  # avant une double faute, la première balle a forcément été ratée

    wait(client, video_id)
    client.post(f"{url}/export", json={"quoi": "joueurs", "joueurs": [3], "issues": ["double_faute"]})
    wait(client, video_id)
    job = next(j for j in client.get(url).json()["jobs"] if j["kind"] == "export")
    assert job["status"] == "fini" and job["result"]["clips"] == 1
    assert [f.name for f in (store.folder(video_id) / "export").rglob("001_double_faute_*.mp4")]


def test_a_missed_first_serve_stays_with_the_start_of_the_point(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    first = client.get(f"{url}/points").json()["points"][0]

    def do(action, **body):
        answer = client.post(f"{url}/points/{action}", json=body)
        assert answer.status_code == 200, answer.text
        return [p["first_fault"] for p in answer.json()["points"]]

    assert do("set", id=first["id"], first_fault=True)[0] == 1
    assert do("set", id=first["id"], player=1, outcome="gagnant")[0] == 1
    assert do("split", id=first["id"], at=(first["start"] + first["end"]) / 2)[:2] == [1, 0]
    assert do("merge", id=first["id"])[:2] == [1, 0]
    assert do("undo")[:2] == [1, 0] and do("undo")[:2] == [1, 0]
    do("validate", id=first["id"])
    stats = client.get(f"{url}/stats").json()
    assert stats["premieres_ratees"] == 1 and stats["players"][0]["gagnant"] == 1
    assert client.get(f"{url}/points.csv").text.splitlines()[1].endswith("Joueur 1;Coup gagnant;;oui;;0 - 0;0 - 0;Joueur 1 et Joueur 2;oui")
    assert do("set", id=first["id"], first_fault=False)[0] == 0

    client.post(f"{url}/main", json={"on": True})
    last = client.get(f"{url}/points").json()["points"][-1]["end"]
    assert do("cut", start=last + 2, end=last + 5, first_fault=True)[-1] == 1
    assert do("cut", start=last + 2.2, end=last + 5)[-1] == 1  # refait : ce qu'on en a dit reste


def test_an_extract_with_only_the_missed_first_ball_joins_its_point(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    early, point, *others = client.get(f"{url}/points").json()["points"]
    client.post(f"{url}/points/set", json={"id": early["id"], "player": 3, "outcome": "directe"})  # noté à tort comme un point
    client.post(f"{url}/points/set", json={"id": point["id"], "player": 2, "outcome": "gagnant"})
    before = client.post(f"{url}/points/validate", json={"id": point["id"]}).json()["points"]
    joined, *rest = client.post(f"{url}/points/first", json={"id": early["id"]}).json()["points"]
    assert (joined["start"], joined["end"]) == (early["start"], point["end"]) and [p["id"] for p in rest] == [p["id"] for p in others]
    # Ce qui était noté sur le point reste, validation comprise.
    assert [joined[k] for k in ("player", "outcome", "status", "first_fault")] == [2, "gagnant", "valide", 1]
    assert client.post(f"{url}/points/undo", json={}).json()["points"] == before
    assert client.post(f"{url}/points/first", json={"id": before[-1]["id"]}).status_code == 400  # rien ne suit


def test_who_won_a_game_can_be_told_and_forgotten(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    ids = [p["id"] for p in client.get(f"{url}/points").json()["points"]]
    said = client.post(f"{url}/points/set", json={"id": ids[0], "ends": 1}).json()
    game = said["score"]["games"][0]
    assert (game["clips"], game["winner"], game["said"]) == ([ids[0]], 1, True) and said["score"]["points"][ids[1] if ids[1] in said["score"]["points"] else str(ids[1])]["games"] == [0, 1]
    assert client.post(f"{url}/points/set", json={"id": ids[0], "ends": 2}).status_code == 400
    first, second = client.post(f"{url}/points/split", json={"id": ids[0], "at": sum(said["points"][0][k] for k in ("start", "end")) / 2}).json()["points"][:2]
    assert (first["ends"], second["ends"]) == (None, 1)  # c'est la fin de l'extrait qui finit le jeu
    assert client.post(f"{url}/points/merge", json={"id": first["id"]}).json()["points"][0]["ends"] == 1
    assert client.post(f"{url}/points/set", json={"id": first["id"], "ends": None}).json()["points"][0]["ends"] is None


def test_server_and_score_are_proposed_and_can_be_corrected(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    ids = [p["id"] for p in client.get(f"{url}/points").json()["points"]]

    def do(action, status=200, **body):
        answer = client.post(f"{url}/points/{action}", json=body)
        assert answer.status_code == status, answer.text
        return answer.json()

    def score(board, i):
        now = board["score"]["points"][str(ids[i])]
        return now["call"], now.get("games"), now["server"]

    for i, (player, outcome) in enumerate([(1, "gagnant"), (3, "directe"), (2, "directe")]):
        do("set", id=ids[i], player=player, outcome=outcome)
        board = do("validate", id=ids[i])
    assert [score(board, i)[0] for i in range(4)] == [["0", "0"], ["15", "0"], ["30", "0"], ["30", "15"]]
    assert score(board, 4)[1] == [0, 0] and not board["score"]["points"][str(ids[4])]["sure"]  # sans gagnant avant lui, on n'est sûr de rien

    board = do("set", id=ids[0], server=3)
    assert score(board, 0)[2] == score(board, 2)[2] == 3  # le même tout le jeu
    served = client.get(f"{url}/stats").json()["players"]
    assert [(p["services"], p["services_gagnes"]) for p in served] == [(0, 0), (0, 0), (3, 1), (0, 0)]
    do("set", status=400, id=ids[0], server=7)

    board = do("set", id=ids[1], score={"games": [5, 2], "points": [2, 3]})
    assert score(board, 1)[:2] == (["30", "40"], [5, 2]) and score(board, 2)[:2] == (["40", "40"], [5, 2])
    lines = client.get(f"{url}/points.csv").text.splitlines()
    assert lines[0].endswith("serveur;jeux_avant;score_avant;gagne_par;verifie") and "Joueur 3;5 - 2;30 - 40;" in lines[2]
    for games, points in (([7, 2], [0, 0]), ([6, 3], [0, 0]), ([1, 1], [4, 2]), ([0, 0], [-1, 0])):
        assert client.post(f"{url}/points/set", json={"id": ids[1], "score": {"games": games, "points": points}}).status_code == 422
    assert score(do("undo"), 1)[0] == ["15", "0"]

    assert client.get(f"{url}/points").json()["score"]["auto"]
    fixed = client.post(f"{url}/point-en-or", json={"on": True}).json()["score"]
    assert fixed["golden"] and not fixed["auto"]
    assert client.post(f"{url}/point-en-or", json={"on": None}).json()["score"]["auto"]


def test_the_board_shown_in_the_video_is_read_once_and_can_be_set_aside(client, clip):
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    url = f"/api/videos/{video_id}"
    assert sorted(j["kind"] for j in wait(client, video_id)) == ["import", "tableau"]
    assert client.get(url).json()["tally"] == []  # lu : il n'y en a pas dans cette vidéo
    follow(detections(MATCH)).save(store.folder(video_id) / "tracks.npz")
    with store.db() as c:
        c.execute("UPDATE videos SET info = json_set(info, '$.duration', 108.0) WHERE id = ?", [video_id])
        pts.segment(c, video_id, 0)
    assert client.get(f"{url}/points").json()["score"]["tally"] is None
    with store.db() as c:  # un tableau rempli avant le premier point : la vidéo commence en plein set
        c.execute("UPDATE videos SET tally = '[[0, 0, 0, 0, 3, 1], [900, 890, 0, 0, 4, 1]]' WHERE id = ?", [video_id])
    first = lambda board: next(iter(board["points"].values()))["games"]
    for team, games in ((0, [3, 1]), (1, [1, 3]), (-1, [0, 0])):
        board = client.post(f"{url}/tableau", json={"team": team}).json()["score"]
        assert first(board) == games and board["tally"]["used"] == (team >= 0) and not board["tally"]["auto"]
    assert client.post(f"{url}/tableau", json={"team": 2}).status_code == 422
    assert client.post(f"{url}/tableau", json={"team": None}).json()["score"]["tally"]["auto"]
    copy = client.post(f"{url}/recommencer").json()
    assert copy["tally"] == client.get(url).json()["tally"] and not [j for j in copy["jobs"] if j["kind"] == "tableau"]


def test_measures_hold_the_match_and_nothing_personal(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    client.post(f"{url}/noms", json={"players": ["Zoé", "Yann", "Xavier", "Wanda"]})
    first = client.get(f"{url}/points").json()["points"][0]
    client.post(f"{url}/points/validate", json={"id": first["id"]})
    answer = client.get("/api/mesures.zip")
    assert re.search(r'filename="mesures-padel-\d{4}-\d\d-\d\d-\d\dh\d\d\.zip"', answer.headers["content-disposition"])
    bundle = zipfile.ZipFile(io.BytesIO(answer.content))
    assert set(bundle.namelist()) == {f"match-{video_id}/tracks.npz", f"match-{video_id}/match.json"}
    text = bundle.read(f"match-{video_id}/match.json").decode()
    assert not any(word in text for word in ("Zo", "Wanda", "Match d", "mp4", "/"))
    data = json.loads(text)
    assert [p["status"] for p in data["points"]].count("valide") == 1 and len(data["proposals"]) == len(data["points"])
    # Les positions arrondies donnent la même découpe.
    with np.load(io.BytesIO(bundle.read(f"match-{video_id}/tracks.npz"))) as d:
        cut = split_rallies(activity(Tracks(**d), None), 0)
    assert np.allclose(cut, data["proposals"], atol=0.25)


def test_a_new_match_keeps_the_margins_of_the_last_one(client, clip, tmp_path):
    first = analysed(client, clip)
    client.post(f"/api/videos/{first}/decoupe", json={"sensitivity": 0, "after": 5})
    path = tmp_path / "suivant.mp4"
    path.write_bytes(clip.read_bytes())
    second = client.post("/api/videos", json={"path": str(path)}).json()["id"]
    assert client.get(f"/api/videos/{second}/points").json()["margins"]["after"] == 5


def test_margins_can_be_chosen(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    before = client.get(f"{url}/points").json()
    assert before["margins"] == {"before": 1.5, "after": 3.0, "sound": False}
    after = client.post(f"{url}/decoupe", json={"sensitivity": 0, "after": 5}).json()
    assert after["margins"]["after"] == 5 and after["points"][-1]["end"] > before["points"][-1]["end"]


def test_data_of_an_older_copy_is_found(tmp_path, monkeypatch):
    monkeypatch.delenv("PADEL_DATA", raising=False)
    monkeypatch.setattr(store, "DATA", tmp_path / "bibliotheque")
    new, old = tmp_path / "padel-track-main 2", tmp_path / "padel-track-main/data"
    new.mkdir()
    assert store.older_data(new) is None
    (old / "3").mkdir(parents=True)
    (old / "3/lecture.mp4").write_text("film")
    (old / "padel.db").write_text("base")
    assert store.older_data(new) == old
    store.adopt(old)
    assert (store.DATA / "padel.db").read_text() == "base" and (store.DATA / "3/lecture.mp4").read_text() == "film"
    assert store.older_data(new) is None


def test_older_database_and_calibration_still_work(tmp_path, monkeypatch, clip):
    monkeypatch.setattr(store, "DATA", tmp_path)
    recent = ("match_start", "margin_", "learned", "cut_from", "frames_by", "forced_by", "ahead", "by_hand", "copy_of", "first_fault",
              "server INTEGER", "golden")  # fmt: skip
    old = "\n".join(x for x in store.SCHEMA.splitlines() if not any(name in x for name in recent))
    points = {n: list(SMALL.project([(x, y, 0)])[0]) for n, (x, y) in EXACT.items()}
    saved = json.dumps({"points": {**points, "coin_pg": [40, 280]}})  # repère qui n'existe plus
    with store.db() as c:
        c.executescript(old)
        for name, calibration in [("a.mp4", saved), ("b.mp4", None)]:
            c.execute("INSERT INTO videos (name, path, info, content, calibration) VALUES (?, ?, ?, '[0,0,9,9]', ?)",
                      [name, name, json.dumps({"width": 640, "height": 288, "duration": 60}), calibration])  # fmt: skip
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        assert [v["match_start"] for v in c.get("/api/videos").json()] == [0, 0]
        assert c.get("/api/videos/2/terrain/precedent").json()["points"].keys() == EXACT.keys()


def test_a_match_can_be_cut_by_hand_without_analysis(client, clip):
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    url = f"/api/videos/{video_id}"

    def do(action, status=200, **body):
        answer = client.post(f"{url}/points/{action}", json=body)
        assert answer.status_code == status, answer.text
        return answer.json()

    spans = lambda data: [(p["start"], p["end"]) for p in data["points"]]
    assert client.post(f"{url}/main", json={"on": True}).json()["by_hand"] == 1
    one = do("cut", start=2, end=5, outcome="directe")
    assert spans(one) == [(1, 6)] and one["points"][0]["status"] == "valide"
    do("set", id=one["show"], player=2)
    # Le suivant est tout proche : la marge s'arrête au point d'avant, et à la fin de la vidéo.
    two = do("cut", start=6.5, end=11.8, player=3, outcome="gagnant")
    assert spans(two) == [(1, 6), (6, pytest.approx(12, abs=0.2))]
    # Refait : il remplace l'ancien et garde ce qu'on en a dit.
    again = do("cut", start=2.4, end=4.5)
    assert spans(again)[0] == (1.4, 5.5) and again["show"] == one["show"] and len(again["points"]) == 2
    assert (again["points"][0]["player"], again["points"][0]["outcome"]) == (2, "directe")
    assert spans(do("undo")) == spans(two)
    do("cut", 400, start=3, end=3.1)
    do("cut", 400, start=7, end=9, player=7)

    stats = client.get(f"{url}/stats").json()
    assert stats["points"] == 2 and stats["teams"] == [0, 2]
    client.post(f"{url}/export", json={"quoi": "match"})
    assert wait(client, video_id)[0]["result"]["clips"] == 2
    assert client.get(f"{url}/points.csv").status_code == 200
    assert client.get(f"{url}/points").json()["quality"] is None  # rien d'automatique à mesurer


def test_cutting_by_hand_takes_over_from_the_automatic_cut(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"
    first, *others = client.get(f"{url}/points").json()["points"]
    client.post(f"{url}/points/validate", json={"id": first["id"]})
    with store.db() as c:  # une recherche en route s'arrête, une analyse demandée reste
        c.execute("DELETE FROM jobs")
        c.execute("UPDATE videos SET ahead = 5")
        for params in ({"points": 5}, {"entier": True}):
            c.execute("INSERT INTO jobs (video_id, kind, params, status) VALUES (?, 'analyse', ?, 'pause')", [video_id, json.dumps(params)])

    def listed():
        return [p["id"] for p in client.get(f"{url}/points").json()["points"]]

    video = client.post(f"{url}/main", json={"on": True}).json()
    assert video["ahead"] == 0 and [j["params"] for j in video["jobs"]] == [{"entier": True}]
    assert listed() == [first["id"]]
    # Rien ne les ramène : ni une annulation, ni un nouveau début de match, ni la fin d'une analyse.
    client.post(f"{url}/points/undo", json={})
    assert listed() == []
    client.post(f"{url}/debut", json={"t": 1})
    assert listed() == []
    second = others[0]
    cut = client.post(f"{url}/points/cut", json={"start": second["start"] + 1.5, "end": second["end"] - 2}).json()
    assert listed() == [cut["show"]] and cut["quality"]["trouves"] == 1  # et la découpe automatique se mesure dessus
    assert client.post(f"{url}/analyse", json={"points": 5}).status_code == 400
    # Au-delà de ce qui a été analysé, un point découpé à la main n'est pas un point manqué.
    with store.db() as c:
        c.execute("UPDATE videos SET info = json_set(info, '$.duration', 300.0)")
    far = client.post(f"{url}/points/cut", json={"start": 200, "end": 210}).json()
    assert len(listed()) == 2 and far["quality"] == cut["quality"]
    client.post(f"{url}/points/undo", json={})

    # Retour en arrière : les autres points sont proposés à nouveau, celui fait à la main reste.
    client.post(f"{url}/main", json={"on": False})
    back = client.get(f"{url}/points").json()["points"]
    assert len(back) == len(others) + 1
    assert [p["id"] for p in back if p["status"] == "valide"] == [cut["show"]]


def test_flip_applies_from_here_on(client, clip):
    video_id = analysed(client, clip)
    before = client.get(f"/api/videos/{video_id}/points").json()["points"]
    after = client.post(f"/api/videos/{video_id}/points/flip", json={"id": before[2]["id"]}).json()["points"]
    changed = [a["near_team"] != b["near_team"] for a, b in zip(before, after)]
    assert changed == [False, False] + [True] * (len(before) - 2)


def test_quality_compares_with_checked_part(client, clip):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}/points"
    points = client.get(url).json()["points"]
    client.post(f"{url}/validate", json={"id": points[0]["id"]})
    client.post(f"{url}/delete", json={"id": points[1]["id"]})
    q = client.get(url).json()["quality"]
    assert (q["vrais"], q["trouves"], q["manques"], q["en_trop"]) == (1, 1, 0, 1)


def test_export_match_and_player_clips(client, clip):
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    with store.db() as c:
        for start, end, player in [(1, 3, 1), (4, 6, 3), (8, 11, 1)]:
            pts._save(c, video_id, {"start": start, "end": end, "status": "valide", "player": player, "outcome": "gagnant"})
    client.post(f"/api/videos/{video_id}/noms", json={"players": ["Zoé / L'Été", "", "Léa", "Max"]})
    client.post(f"/api/videos/{video_id}/export", json={"quoi": "match"})
    client.post(f"/api/videos/{video_id}/export", json={"quoi": "joueurs", "joueurs": [1]})
    jobs = wait(client, video_id)
    home = store.folder(video_id) / "export"
    assert jobs[0]["result"]["clips"] == 2 and len(list((home / "1-Zoe-L-Ete").glob("*.mp4"))) == 2
    whole = inspect(home / "match sans les pauses.mp4")
    assert whole["duration"] == pytest.approx(7, abs=0.6)
    assert whole["has_audio"] and whole["width"] == SMALL.content[2] - SMALL.content[0]


def test_a_missing_point_is_added_or_dismissed_in_one_click(client, clip, monkeypatch):
    video_id = analysed(client, clip)
    url = f"/api/videos/{video_id}"

    def do(action, **body):
        answer = client.post(f"{url}/points/{action}", json=body)
        assert answer.status_code == 200, answer.text
        return answer.json()

    points = client.get(f"{url}/points").json()["points"][:5]
    with store.db() as c:
        c.execute("DELETE FROM points WHERE start > ?", [points[-1]["start"]])
    # Le même joueur sert tout le jeu, en changeant de côté à chaque point.
    read = [(serves.Point(p["start"] + 1.5, p["end"] - 3, list(players_of(p)).index(1), 2.0, 5.0), i % 2) for i, p in enumerate(points)]
    monkeypatch.setattr(pts, "services", lambda c, v: read)
    for p, player in zip(points, (1, 3, 1, 3, 1)):  # chaque équipe gagne à son tour
        do("set", id=p["id"], player=player, outcome="gagnant")
        board = do("validate", id=p["id"])
    assert board["score"]["alerts"] == []
    board = do("delete", id=points[2]["id"])
    (alert,) = board["score"]["alerts"]
    gone = points[2]
    assert (alert["kind"], alert["id"]) == ("oublie", None) and gone["start"] < alert["t"] < gone["end"]
    assert alert["span"] == pytest.approx([gone["start"], gone["end"]], abs=0.02)  # les mêmes marges que les autres extraits

    said = do("nothing", at=alert["t"])
    assert said["show"] is None and len(said["points"]) == 4 and said["can_undo"]
    assert alert["t"] not in [x["t"] for x in said["score"]["alerts"]]
    assert do("undo")["score"]["alerts"] == [alert]

    added = do("add", at=alert["span"][0], end=alert["span"][1])
    new = next(p for p in added["points"] if p["id"] == added["show"])
    assert [new["start"], new["end"]] == alert["span"] and new["status"] == "propose" and new["manual"]
    assert added["score"]["alerts"] == [] and len(added["points"]) == 5
    # Ce que quelqu'un a dit reste, même quand la découpe est refaite.
    do("undo")
    do("nothing", at=alert["t"])
    again = client.post(f"{url}/decoupe", json={"sensitivity": 0.5}).json()
    assert alert["t"] not in [x["t"] for x in again["score"]["alerts"]]
    assert client.get(url).json()["points"]["valide"] == 4


def test_a_missing_point_without_room_cannot_be_added_blindly(client, clip, monkeypatch):
    video_id = analysed(client, clip)
    monkeypatch.setattr(pts, "services", lambda c, v: [])
    with store.db() as c:
        video, points = store.get_video(c, video_id), pts.load(c, video_id)
        found = serves.Point(points[1]["end"] + 0.5, points[1]["end"] + 9, 0, 2.0, 5.0)
        assert pts._forgotten(c, video, points, [], found.start) is None  # aucun service lu : on ne sait pas où
        near = [points[0], points[1], {**points[2], "start": points[1]["end"] + 2}]
        assert pts._forgotten(c, video, near, [found], found.start) is None
        assert pts._forgotten(c, video, points, [found], round(found.start, 1))[0] == round(points[1]["end"], 2)
