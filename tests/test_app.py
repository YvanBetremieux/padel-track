"""API de bout en bout, sans le modèle : les positions viennent du match simulé."""

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import padel.store as store
from padel import points as pts
from padel.app import app
from padel.audio import hits
from padel.court import LANDMARKS
from padel.tracks import follow
from padel.video import content_box, inspect, read_frames
from simulate import Camera, Match, write
from test_tracks import detections

SMALL = Camera(width=640, height=288, bars=(32, 0))
CLIP = Match(duration=12, rallies=[(2, 6), (8, 11)], side_change=99)
MATCH = Match()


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
        c.execute("UPDATE videos SET info = json_set(info, '$.duration', 100.0) WHERE id = ?", [video_id])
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
    spots = {n: SMALL.project([(x, y, 0)])[0] for n, (_, x, y) in LANDMARKS.items()}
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
