"""Découpe d'après les services, sur des matchs simulés où l'on sait qui sert, d'où, et quand il rate."""

import numpy as np
import pytest

from padel import serves
from padel.tracks import Activity, activity, exchanges, follow, rallies
from simulate import Realistic
from test_tracks import detections


@pytest.fixture(scope="module")
def match():
    return Realistic(seed=91, duration=1000, lively=0.7, neighbours=0.1, rules=True)


@pytest.fixture(scope="module")
def tracks(match):
    return follow(detections(match, 91))


def wrong(spans, match):
    """Passages où personne ne joue, et points dont on ne voit rien."""
    touching = [[min(b, y) - max(a, x) > 0.3 for x, y in match.rallies] for a, b in spans]
    return sum(not any(row) for row in touching), sum(not any(column) for column in zip(*touching))


@pytest.mark.parametrize("sound", [True, False])
def test_points_begin_with_a_serve(match, tracks, sound):
    a = activity(tracks, match.hits if sound else None)
    points = serves.read(a)
    assert serves.legible(points) and rallies(a) == serves.spans(points)
    late = [min((p.start - (x + 0.4) for p in points), key=abs) for x, _ in match.rallies]
    assert sum(abs(x) < 1.5 for x in late) >= 0.8 * len(late)
    # Des pauses animées, où l'on court et où l'on frappe : sans les services, on les prend pour du jeu.
    (extra, missed), (before, _) = wrong(rallies(a), match), wrong(exchanges(a), match)
    assert before >= 10 and extra <= 0.4 * before and missed <= 2 and len(match.faults) >= 5


def test_the_server_keeps_serving_and_changes_side(match, tracks):
    points = serves.read(activity(tracks, match.hits))
    same = [(x, y) for x, y in zip(points, points[1:]) if x.server == y.server]
    assert len(same) > 0.7 * len(points) and np.mean([abs(x.x - y.x) > 1 for x, y in same]) > 0.85
    side = dict(zip(map(id, points), serves.sides(points)))
    assert np.mean([{side[id(x)], side[id(y)]} == {0, 1} for x, y in same]) > 0.85
    first = [side[id(y)] for x, y in zip(points, points[1:]) if x.server != y.server]
    assert first.count(0) > 0.7 * len(first)  # un jeu commence toujours à droite


@pytest.mark.parametrize("seed", [82, 84])
def test_without_readable_serves_the_other_cut_is_used(seed):
    match = Realistic(seed=seed, duration=700)  # n'importe qui sert, de n'importe où
    a = activity(follow(detections(match, seed)), match.hits)
    assert not serves.legible(serves.read(a)) and rallies(a) == exchanges(a)


def test_nothing_to_read():
    empty = Activity(np.zeros(0), np.zeros((0, 4, 2)), np.zeros(0), np.zeros(0), None)
    still = Activity(np.arange(0, 60, 0.2), np.full((300, 4, 2), np.nan), np.zeros(300), np.zeros(300), None)
    assert serves.read(empty) == [] and serves.read(still) == [] and rallies(empty) == [] and rallies(still) == []
