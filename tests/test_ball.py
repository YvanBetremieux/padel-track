"""Suivi de la balle, sur une petite vidéo dessinée : un terrain bleu, un joueur, une balle qui rebondit, puis plus rien."""

import io
import json
import sys
import time
import zipfile
from fractions import Fraction

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

import padel.store as store
from padel import ball
from padel.app import runner
from padel.tracks import Tracks
from padel.worker import Job
from test_app import analysed, client, clip, wait  # noqa: F401

FPS, SIZE, GONE = 25, (640, 360), 2.4  # la balle disparaît à cet instant


def where(t: float) -> tuple[float, float]:
    """Rebonds réguliers, en traversant l'image."""
    phase = (t % 0.8) / 0.8
    return 90 + 190 * t, 290 - 150 * 4 * phase * (1 - phase)


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    path, noise, ticks = tmp_path_factory.mktemp("balle") / "balle.mp4", np.random.default_rng(0), Fraction(1, 90_000)
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=FPS, options={"preset": "veryfast", "crf": "18"})
        stream.width, stream.height, stream.pix_fmt = *SIZE, "yuv420p"
        stream.codec_context.time_base = ticks
        for i in range(4 * FPS):
            t = i / FPS
            image = Image.new("RGB", (2 * SIZE[0], 2 * SIZE[1]), (45, 110, 215))  # dessiné en grand : bords adoucis
            draw = ImageDraw.Draw(image)
            draw.rectangle([0, 0, 1280, 165], fill=(60, 64, 66))
            draw.line([0, 550, 1280, 550], fill=(235, 235, 240), width=7)
            left = 750 + 130 * np.sin(2 * t)
            draw.rectangle([left, 280, left + 75, 500], fill=(28, 30, 40))
            draw.ellipse([left + 15, 220, left + 60, 280], fill=(200, 150, 120))
            if t < GONE:
                x, y = (2 * v for v in where(t))
                draw.ellipse([x - 7.5, y - 7.5, x + 7.5, y + 7.5], fill=(205, 235, 60))
            pixels = np.asarray(image.filter(ImageFilter.GaussianBlur(1.5)).resize(SIZE, Image.Resampling.BOX)).astype(float)
            pixels = np.clip(pixels + noise.normal(0, 2, pixels.shape), 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts, frame.time_base = round(t / ticks), ticks
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return path


def test_follows_the_ball_and_nothing_else(film):
    eye = ball.Ball((0, 0, *SIZE), "cpu")
    path = eye.follow(film, 0, 4)
    t = np.array([p[0] for p in path])
    gap = np.array([np.hypot(x - where(at)[0], y - where(at)[1]) for at, x, y, _ in path])
    assert len(set(t)) == len(t) and np.all(np.diff(t) > 0)
    assert len(path) > 0.8 * GONE * FPS and np.median(gap) < 2 and np.mean(gap < 6) > 0.95
    assert t.max() < GONE + 0.05 and eye.count == 100 and eye.note == ""
    # Tout ce qui pouvait être la balle est gardé, avec les mêmes instants et les mêmes positions.
    seen = [min(np.abs(eye.spots[:, :3] - [at, x, y]).max(1)) < 0.2 for at, x, y, sure in path if sure]
    assert all(seen) and ball.unpack(ball.pack(eye.spots)).tolist() == eye.spots.tolist()


def test_a_part_of_the_video_gives_the_same_ball(film):
    """Une reprise au milieu : instants de la vidéo, pas numéros d'image."""
    path = ball.Ball((0, 0, *SIZE), "cpu").follow(film, 0.9, 2.1)
    assert 0.9 <= path[0][0] < 1.2 and 1.8 < path[-1][0] < 2.1
    assert np.median([np.hypot(x - where(at)[0], y - where(at)[1]) for at, x, y, _ in path]) < 2


def test_black_bars_and_size_do_not_move_the_ball(film, tmp_path):
    """Positions en pixels de la vidéo d'origine, même quand seule une partie de l'image est utile."""
    path = ball.Ball((40, 20, 600, 340), "cpu").follow(film, 0, 2)
    assert np.median([np.hypot(x - where(at)[0], y - where(at)[1]) for at, x, y, _ in path]) < 3


def test_the_most_believable_path_wins():
    rng, times = np.random.default_rng(1), np.arange(80) * 0.04
    rows = []
    for i in range(80):
        if i not in (20, 21, 22, 41) and i < 60:
            rows.append((i, 100 + 12 * i, 300 - 4 * i, 2.0))
        rows += [(i, *rng.uniform(0, 700, 2), -1.0) for _ in range(3)]  # faux candidats, partout
    rows += [(i, 900, 50, 2.0) for i in (70, 71)]  # un reflet : trop court
    data = np.array(sorted(rows, key=lambda r: r[0]))
    found = ball.link(times, data[:, 0].astype(int), data[:, 1:3], data[:, 3])
    assert [i for i, *_ in found] == list(range(60))
    assert np.allclose([(x, y) for _, x, y, _ in found], [(100 + 12 * i, 300 - 4 * i) for i in range(60)])
    assert [i for i, _, _, seen in found if not seen] == [20, 21, 22, 41]


def test_no_candidate_gives_no_path():
    assert ball.link(np.arange(9) * 0.04, np.empty(0, int), np.empty((0, 2)), np.empty(0)) == []


def test_the_chip_is_used_only_when_it_is_right(monkeypatch):
    """Deux façons de calculer sur la puce : la rapide, puis la précise. Le processeur seulement si les deux se trompent."""
    def fake(wrong):
        def load(self, device, kind):
            self.device, self.kind = device, kind
            return np.full((8, 4), 5.0 if device != "cpu" and str(kind) in wrong else 1.0)
        monkeypatch.setattr(ball.Ball, "_load", load)
        eye = ball.Ball((0, 0, *SIZE), "mps")
        return eye.device, str(eye.kind), bool(eye.note)

    half, full = "torch.float16", "torch.float32"
    assert fake([]) == ("mps", half, False)
    assert fake([half]) == ("mps", full, False)
    assert fake([half, full]) == ("cpu", full, True)


def test_what_does_not_move_is_not_the_ball():
    """Une balle posée ou une lumière reste sur place avant et après ; en l'air, même tout en haut, une balle avance."""
    times, rng = np.arange(60) * 0.04, np.random.default_rng(2)
    rows = [(i, 500 + 2 * i, 100 + 0.12 * (i - 30) ** 2) for i in range(60)]  # une cloche, vue de loin
    rows += [(i, *(np.array([200, 300]) + rng.normal(0, 0.4, 2))) for i in range(60) if i % 6]  # posée, parfois cachée
    rows += [(i, 700, 80) for i in (3, 25, 26, 50)]  # des reflets, trop rares pour en juger
    data = np.array(sorted(rows))
    out = ball.resting(times, data[:, 0].astype(int), data[:, 1:])
    lying = np.abs(data[:, 1:] - [200, 300]).max(1) < 5
    assert out[lying].mean() > 0.9 and not out[~lying].any()  # à peine apparue, elle garde le bénéfice du doute
    assert not ball.resting(times, np.empty(0, int), np.empty((0, 2))).any()
    assert not ball.resting(times[:5], np.arange(5), np.tile([200.0, 300], (5, 1))).any()  # trop court pour savoir


def test_only_what_is_missing_is_searched(client, clip):  # noqa: F811
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    points = [{"start": 2.0, "end": 5.0}, {"start": 6.0, "end": 9.0}]
    with store.db() as c:
        assert ball.missing(c, video_id, points, 12) == [(0.5, 6.5), (4.5, 10.5)]
        ball.keep(c, video_id, 0.5, 6.5, [(t / 10, 1.0, 2.0, True) for t in range(5, 65)])
        assert ball.missing(c, video_id, points, 12) == [(4.5, 10.5)]
        ball.keep(c, video_id, 4.5, 10.5, [(t / 10, 3.0, 4.0, False) for t in range(50, 80)])
        assert ball.missing(c, video_id, points, 12) == []
        # Rien en double : le dernier passage lu remplace l'ancien.
        path = ball.followed(c, video_id)
        assert [p[0] for p in path] == sorted({p[0] for p in path}) and {p[1] for p in path if p[0] >= 4.5} == {3.0}
        assert ball.runs(path) == [[0.5, 4.4], [5.0, 7.9]]
        # Un point un peu allongé est encore couvert, un point très allongé est à refaire.
        assert ball.missing(c, video_id, [{"start": 6.0, "end": 10.4}], 12) == []
        assert ball.missing(c, video_id, [{"start": 6.0, "end": 11.5}], 12) == [(4.5, 12)]


def test_what_lies_between_points_is_cut_in_pieces(client, clip):  # noqa: F811
    video_id = client.post("/api/videos", json={"path": str(clip)}).json()["id"]
    with store.db() as c:
        assert ball.between(c, video_id, 10, 80) == [(10, 33.333), (33.333, 56.667), (56.667, 80)]
        ball.keep(c, video_id, 5, 20, [])
        ball.keep(c, video_id, 20.3, 60, [])
        assert ball.between(c, video_id, 10, 80) == [(60, 80)]
        assert ball.between(c, video_id, 0, 80.2) == [(0, 5), (60, 80.2)]
        ball.keep(c, video_id, 60, 80, [])
        assert ball.between(c, video_id, 10, 80) == []


def test_a_better_network_looks_again(client, clip, monkeypatch):  # noqa: F811
    """Ce qu'un ancien réseau a suivi est refait tout seul, une seule fois pour les matchs qui montrent la même vidéo."""
    video_id, seen = analysed(client, clip), [(5.0, 1.0, 2.0, True)]
    wait(client, video_id)
    with store.db() as c:
        c.execute("DELETE FROM balls")
        ball.keep(c, video_id, 0, 9, seen)
        c.execute("UPDATE balls SET model = 1, flights = '[]'")
        # Un point que l'ancien réseau avait regardé d'un bout à l'autre.
        assert ball.missing(c, video_id, [{"start": 2.0, "end": 6.0}], 12) == [(0.5, 7.5)]
        assert ball.between(c, video_id, 0, 9) == [(0, 9)]
    copy, left = (client.post(f"/api/videos/{video_id}/recommencer").json()["id"] for _ in range(2))
    with store.db() as c:
        c.execute("UPDATE videos SET ball = 0 WHERE id = ?", [left])  # abandonnée dans celui-là
        c.execute("DELETE FROM jobs")
    assert client.get(f"/api/videos/{copy}/points").json()["ball"]["again"]
    asked = []
    monkeypatch.setattr("padel.app.add_job", lambda c, video_id, kind: asked.append((video_id, kind)))
    monkeypatch.setattr(runner, "start", lambda: None)
    with client:  # le logiciel redémarre, mis à jour
        assert sorted(asked) == [(video_id, "balle"), (copy, "balle")]
    with store.db() as c:
        ball.keep(c, copy, 0, 6, [(5.5, 7.0, 8.0, True)])
        for one, path, known in ((video_id, 5.5, [(0, 6)]), (copy, 5.5, [(0, 6)]), (left, 5.0, [])):
            assert [p[0] for p in ball.followed(c, one)] == [path] and ball.done(c, one) == known
            assert ball.between(c, one, 0, 9) == ([(6, 9)] if known else [(0, 9)])
        ball.keep(c, copy, 6, 9, [])
        ball.keep(c, copy, 2, 3, [(2.5, 0.0, 0.0, True)])  # tout y est à jour : chacun chez soi
        assert len(ball.followed(c, copy)) == 2 and len(ball.followed(c, video_id)) == 1
    assert not client.get(f"/api/videos/{copy}/points").json()["ball"]["again"]


def match(client, film) -> str:  # noqa: F811
    """La petite vidéo, « analysée » de 0,4 à 3,5 s, avec deux points."""
    video_id = client.post("/api/videos", json={"path": str(film)}).json()["id"]
    wait(client, video_id)
    t = np.arange(0.4, 3.6, 0.16)
    empty = [np.full((len(t), 4, *shape), np.nan, "f4") for shape in ((4,), (2,), (3,), ())]
    Tracks(t, *empty).save(store.folder(video_id) / "tracks.npz")
    with store.db() as c:
        for start, end in ((0.5, 0.9), (2.8, 3.2)):
            c.execute("INSERT INTO points (video_id, start, end, status) VALUES (?, ?, ?, 'valide')", [video_id, start, end])
    return f"/api/videos/{video_id}"


def jobs_of(client, url: str) -> list[dict]:  # noqa: F811
    return [j for j in client.get(url).json()["jobs"] if j["kind"] == "balle"]


def test_the_ball_is_followed_in_points_and_between(client, film):  # noqa: F811
    url = match(client, film)
    todo = client.get(f"{url}/points").json()["ball"]
    assert todo["left"] == 2 and todo["seconds"] > 3 and client.get(f"{url}/balle?start=0&end=4").json() == []
    assert client.post(f"{url}/balle").status_code == client.post(f"{url}/balle").status_code == 200
    assert len(jobs_of(client, url)) == 1  # une seule à la fois
    wait(client, url.split("/")[-1])
    assert client.get(f"{url}/points").json()["ball"] == {"left": 0, "seconds": 0, "again": False}
    (job,) = jobs_of(client, url)
    assert job["result"]["points"] == 2 and job["result"]["vitesse"] > 0
    with store.db() as c:  # aucun joueur dans cette vidéo : pas de caméra, donc pas de vols, et rien à refaire
        assert {r["flights"] for r in c.execute("SELECT flights FROM balls")} == {"[]"}
    path = client.get(f"{url}/balle?start=0&end=2.2").json()
    assert len(path) > 35 and all(np.hypot(x - where(t)[0], y - where(t)[1]) < 8 for t, x, y, _ in path)
    assert client.get(f"{url}/rythme").json()["ball"][0][0] < 0.6
    assert client.post(f"{url}/balle").status_code == 200 and len(jobs_of(client, url)) == 1  # plus rien à faire
    json.dumps(jobs_of(client, url))


def test_the_ball_starts_by_itself_after_an_analysis(client, film, monkeypatch):  # noqa: F811
    url = match(client, film)
    video_id, run = int(url.split("/")[-1]), runner._run

    def analysed_at_once(job_id: int) -> None:  # l'analyse est déjà faite : seul compte ce qui la suit
        with store.db() as c:
            kind = c.execute("SELECT kind FROM jobs WHERE id = ?", [job_id]).fetchone()["kind"]
            c.execute("UPDATE jobs SET status = 'fini', result = '{}' WHERE id = ? AND kind = 'analyse'", [job_id])
        monkeypatch.setattr("padel.app.sys.executable", "/usr/bin/true" if kind == "analyse" else python)
        run(job_id)

    def analyse() -> None:
        with store.db() as c:
            store.add_job(c, video_id, "analyse")
        runner.wake.set()

    python = sys.executable
    monkeypatch.setattr("padel.app.keep_ahead", lambda c, video_id: None)
    monkeypatch.setattr(runner, "_run", analysed_at_once)
    analyse()
    for _ in range(300):
        if (found := jobs_of(client, url)) and found[0]["status"] != "attente":
            break
        time.sleep(0.02)
    assert found
    # Abandonnée, elle ne repart plus toute seule, mais un clic la relance.
    client.post(f"/api/taches/{found[0]['id']}/pause", json={})
    client.post(f"/api/taches/{found[0]['id']}/oublier", json={})
    analyse()
    wait(client, video_id)
    assert not jobs_of(client, url) and client.get(f"{url}/points").json()["ball"]["left"]
    client.post(f"{url}/balle")
    wait(client, video_id)
    assert client.get(f"{url}/points").json()["ball"]["left"] == 0 and client.get(url).json()["ball"] == 1


def test_the_ball_lets_everything_else_go_first(client, film, monkeypatch):  # noqa: F811
    url = match(client, film)
    video_id, order = int(url.split("/")[-1]), []
    runner.stop()
    with store.db() as c:
        ball_id = store.add_job(c, video_id, "balle")
        other = store.add_job(c, video_id, "import")
        c.execute("UPDATE jobs SET status = 'en cours' WHERE id = ?", [ball_id])

    def state(job_id: int) -> str:
        with store.db() as c:
            return c.execute("SELECT status FROM jobs WHERE id = ?", [job_id]).fetchone()[0]

    Job(ball_id).run()
    assert state(ball_id) == state(other) == "attente" and client.get(f"{url}/points").json()["ball"]["left"] == 2

    def quick(job_id: int) -> None:
        order.append(job_id)
        with store.db() as c:
            c.execute("UPDATE jobs SET status = 'fini' WHERE id = ?", [job_id])

    monkeypatch.setattr(runner, "_run", quick)
    runner.start()
    wait(client, video_id)
    assert order == [other, ball_id]


def test_the_ball_follows_into_the_measures_and_a_new_try(client, clip):  # noqa: F811
    video_id = analysed(client, clip)
    wait(client, video_id)
    with store.db() as c:
        ball.keep(c, video_id, 4, 9, [(5.04, 612.5, 88.0, True), (5.08, 640.0, 90.5, False)], np.array([[4.5, 3, 2, 0], [5.04, 612.5, 88, 1.5]]))
        ball.keep(c, video_id, 4, 5, [])  # une partie refaite : le reste garde ce qu'il avait
    bundle = zipfile.ZipFile(io.BytesIO(client.get("/api/mesures.zip").content))
    with np.load(io.BytesIO(bundle.read(f"match-{video_id}/ball.npz"))) as data:
        assert np.allclose(data["path"], [[5.04, 612.5, 88, 1], [5.08, 640, 90.5, 0]])
        assert np.allclose(data["spots"].T, [[5.04, 612.5, 88, 1.5]])
    assert json.loads(bundle.read(f"match-{video_id}/match.json"))["ball"] == [[4, 5], [5, 9]]
    copy = client.post(f"/api/videos/{video_id}/recommencer").json()["id"]
    path = "/api/videos/{}/balle?start=0&end=20"
    assert client.get(path.format(copy)).json() == client.get(path.format(video_id)).json() != []
    client.delete(f"/api/videos/{video_id}")
    with store.db() as c:
        assert [r[0] for r in c.execute("SELECT DISTINCT video_id FROM balls")] == [copy]
