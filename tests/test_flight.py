"""Trajectoires 3D : caméra retrouvée d'après les joueurs, vols simulés dont on connaît la vérité, et fin du point."""

import json

import numpy as np
import pytest

import padel.store as store
from padel import flight
from padel.flight import DRAG, GRAVITY, Camera, Flight, ending, flights
from padel.tracks import Tracks
from simulate import Camera as Lens

LENS = Lens()


@pytest.fixture(scope="module")
def tracks():
    """Des joueurs un peu partout, vus par une caméra dont on connaît la place."""
    rng = np.random.default_rng(1)
    pos = np.stack([rng.uniform(0.5, 9.5, (1500, 4)), rng.uniform([2, 2, 11, 11], [9, 9, 19.5, 19.5], (1500, 4))], 2)
    tall = rng.normal(1.78, 0.06, (1500, 4))
    feet, heads = (LENS.project(np.dstack([pos, z]).reshape(-1, 3)).reshape(1500, 4, 2) for z in (0 * tall, tall))
    box = np.dstack([feet[..., 0] - 20, heads[..., 1], feet[..., 0] + 20, feet[..., 1]]) + rng.normal(0, 1.5, (1500, 4, 4))
    return Tracks(np.arange(1500) / 6, box, pos + rng.normal(0, 0.05, pos.shape), np.zeros((1500, 4, 3)), np.ones((1500, 4)))


@pytest.fixture(scope="module")
def camera(tracks):
    return Camera.find(tracks, LENS.content)


def shot(points: list[tuple[float, tuple]], fps: int = 30) -> list:
    """Ce que voit la caméra d'une balle qui va d'un contact à l'autre, avec la pesanteur et l'air."""
    path = []
    for (t0, a), (t1, b) in zip(points, points[1:]):
        a, b, steps = np.array(a, float), np.array(b, float), 400
        dt, speed = (t1 - t0) / steps, (b - a) / (t1 - t0) - GRAVITY * (t1 - t0) / 2
        for _ in range(6):  # vitesse de départ qui arrive bien en b
            x, v, line = a.copy(), speed.copy(), [a]
            for _ in range(steps):
                pull = GRAVITY - DRAG * np.linalg.norm(v) * v
                x, v = x + v * dt + pull * dt**2 / 2, v + pull * dt
                line.append(x)
            speed += (b - x) / (t1 - t0)
        for t in np.arange(np.ceil(t0 * fps), t1 * fps) / fps:
            path.append((t, *LENS.project([line[int((t - t0) / dt)]])[0], 1))
    noise = np.random.default_rng(2).normal(0, 0.8, (len(path), 2))
    return [[t, x + dx, y + dy, s] for (t, x, y, s), (dx, dy) in zip(path, noise)]


def test_the_camera_is_found_from_the_players(camera, tracks):
    assert np.abs(camera.place - LENS.position).max() < 0.25
    assert Camera.find(Tracks(tracks.t[:50], tracks.box[:50], tracks.pos[:50], tracks.lab[:50], tracks.conf[:50]), LENS.content) is None


RALLY = [(0.0, (3, 3, 1)), (0.8, (7, 14, 0)), (1.3, (8, 18, 1)), (2.2, (3, 5, 0))]  # frappe, rebond, frappe, rebond


def test_flights_come_out_in_metres(camera):
    found = [f for f in flights(camera, shot(RALLY)) if f.sound()]
    for (t0, a), (t1, b) in (RALLY[:2], RALLY[2:]):  # le vol d'une demi-seconde au fond est trop court pour être mesuré
        f = next(f for f in found if abs(f.t0 - t0) < 0.1 and abs(f.t1 - t1) < 0.1)
        assert np.linalg.norm(np.subtract(f.a, a)) < 1.2 and np.linalg.norm(np.subtract(f.b, b)) < 1.2


def test_the_side_of_the_last_bounce_is_found(camera):
    rng, right = np.random.default_rng(5), 0
    for _ in range(12):
        t, side, rally = 0.0, 0, [(0.0, (rng.uniform(2, 8), rng.uniform(1.5, 7), 1.0))]
        for _ in range(rng.integers(2, 5)):  # la balle rebondit en face, puis on la frappe
            side = 1 - side
            y, back = rng.uniform(12.5, 17), rng.uniform(16.5, 18.8)
            y, back = (y, back) if side else (20 - y, 20 - back)
            t += abs(y - rally[-1][1][1]) / rng.uniform(10, 20)
            rally.append((t, (rng.uniform(1, 9), y, 0.0)))
            t += rng.uniform(0.35, 0.7)
            rally.append((t, (float(np.clip(rally[-1][1][0] + rng.normal(), 0.5, 9.5)), back, rng.uniform(0.5, 1.4))))
        lost = ending(flights(camera, shot(rally[:-1])), camera, t)
        right += lost is not None and lost[0] == side
    assert right >= 10


def test_who_loses_the_point(camera):
    def fly(t0, a, t1, b):
        return Flight(t0, t1, a, b, 0.5, 15)

    there, back = fly(0, (3, 3, 1), 0.8, (7, 15, 0.1)), fly(1.3, (8, 18, 1), 2.2, (3, 5, 0.2))
    assert ending([there, back], camera, 3) == (0, "sol")
    assert ending([there, back], camera, 1.2) == (1, "sol")  # point fini avant : c'était de l'autre côté
    assert ending([fly(0, (3, 3, 1), 0.9, (6, 19.8, 1.8))], camera, 2) == (0, "vitre")  # sans rebond : la faute est à celui qui frappe
    assert ending([fly(0, (3, 3, 2), 1, (6, 14, 1))], camera, 2) == (1, "vol")  # perdue de vue en l'air
    assert ending([fly(0, (3, 3, 1), 0.6, (6, 16, 3))], camera, 2) == (0, "dehors")  # pareil, mais bien trop longue
    assert ending([fly(0, (3, 17, 1), 0.6, (6, 4, 3))], camera, 2) == (1, "dehors")
    assert ending([], camera, 2) is None
    ghost = fly(1, (5, 14, 1), 2, (5, 0.2, 2.2))  # quelque chose qui bouge à peine ressemble à une balle devant la caméra
    assert ending([there, ghost], camera, 3) == (1, "sol")


def test_a_camera_that_shrinks_everything_is_not_chosen(tracks, monkeypatch):
    """Une focale presque nulle réduit tous les écarts à rien : elle ne doit pas cacher la bonne caméra."""
    real, calls = flight.least_squares, []

    def solve(gaps, q, **options):
        found = real(gaps, q, **options)
        calls.append(found.cost)
        if len(calls) == 2:
            found.x, found.cost = np.r_[0.001, found.x[1:9], -57], 0.0
        return found

    monkeypatch.setattr(flight, "least_squares", solve)
    found = Camera.find(tracks, LENS.content)
    assert len(calls) == 3 and found is not None and found.focal > 0.3


def test_flights_without_a_camera_are_tried_again(tmp_path, monkeypatch, tracks):
    monkeypatch.setattr(store, "DATA", tmp_path)
    store.setup()
    with store.db() as c:
        for k in (1, 2):
            c.execute("INSERT INTO videos (id, name, path, info, content, camera) VALUES (?, 'a', 'a', '{}', ?, ?)", [k, json.dumps(LENS.content), None if k == 1 else "[1]"])
            c.execute("INSERT INTO balls (video_id, start, end, path, flights) VALUES (?, 0, 3, ?, '[]')", [k, json.dumps(shot(RALLY))])
        assert flight.retry(c) == [1] and flight.waiting(c, 1) == [0] and not flight.waiting(c, 2)
    flight.work_out(1, tracks)
    with store.db() as c:
        assert store.get_video(c, 1)["camera"] and flight.retry(c) == [] and not flight.waiting(c, 1)


def test_flights_are_kept_and_redone_when_the_court_changes(tmp_path, monkeypatch, tracks):
    monkeypatch.setattr(store, "DATA", tmp_path)
    store.setup()
    with store.db() as c:
        info = [json.dumps({"duration": 60}), json.dumps(LENS.content)]
        c.execute("INSERT INTO videos (id, name, path, info, content) VALUES (1, 'a', 'a', ?, ?)", info)
        c.execute("INSERT INTO balls (video_id, start, end, path) VALUES (1, 0, 3, ?)", [json.dumps(shot(RALLY))])
        assert flight.waiting(c, 1) == [0]
    flight.work_out(1, tracks)
    points = [{"id": 7, "start": 0, "end": 3.5, "near_team": 1}, {"id": 8, "start": 0, "end": 3.5, "near_team": 2}]
    with store.db() as c:
        assert not flight.waiting(c, 1)
        assert flight.endings(c, store.get_video(c, 1), points) == {7: (0, "sol"), 8: (1, "sol")}
        flight.forget(c, 1)
        assert flight.waiting(c, 1) == [0] and flight.endings(c, store.get_video(c, 1), points) == {}
