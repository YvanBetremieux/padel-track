"""Qui commet la faute : les trois indices sur une scène dont on connaît la vérité, et ce que les notes apprennent."""

import json

import numpy as np
import pytest

import padel.store as store
from padel import blame
from padel.tracks import Tracks

SPOTS = np.array([(2.5, 3), (7.5, 3), (2.5, 17), (7.5, 17)])  # deux joueurs proches, deux opposés
BOXES = np.array([(100, 300, 150, 400), (500, 300, 550, 400), (200, 100, 220, 140), (400, 100, 420, 140)], float)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """La balle vient d'en face, où la place 3 la frappe à 1 s, et finit près d'un des deux joueurs proches."""
    monkeypatch.setattr(store, "DATA", tmp_path)
    store.setup()

    def build(end, landing, hits=(1.0,)):
        t = np.arange(0, 5, 1 / 6)
        tracks = Tracks(t, np.tile(BOXES, (len(t), 1, 1)), np.tile(SPOTS, (len(t), 1, 1)), np.zeros((len(t), 4, 3)), np.ones((len(t), 4)))
        steps = np.arange(1, 2.5, 1 / 30)
        path = [[s, *(np.array((410, 120)) + (np.array(end) - (410, 120)) * (s - 1) / 1.5), 1] for s in steps]
        flight = [1.0, 2.4, [7.5, 17, 1], [*landing, 0], 1.0, 42]
        with store.db() as c:
            c.execute("DELETE FROM videos")
            c.execute("INSERT INTO videos (id, name, path, info, content, camera) VALUES (1, 'a', 'a', '{}', '[0, 0, 640, 480]', ?)", [json.dumps([1, 0, 0, 0, 0, 0, 0, 5, -4, 3])])
            c.execute("INSERT INTO balls (video_id, start, end, path, flights) VALUES (1, 0, 5, ?, ?)", [json.dumps(path), json.dumps([flight])])
            return blame.Scene(c, store.get_video(c, 1), tracks, np.array(hits))

    return build


def test_the_ball_points_at_the_player_it_reaches(scene):
    left, right = scene((125, 350), (3, 4)).clues(0.5, 3), scene((525, 350), (7, 4)).clues(0.5, 3)
    assert (left[0, :2] > 0.3).all() and (right[0, :2] < -0.3).all()  # côté proche : la première place, puis la seconde
    assert left[1, 2] == right[1, 2] == -1  # en face, c'est la place 3 qui a frappé, seconde des deux
    assert left[0, 2] == 0  # personne n'a frappé de ce côté


def test_the_last_one_to_hit_counts(scene):
    seen = scene((125, 350), (3, 4), hits=(1.0, 2.4))
    assert [slot for _, slot in seen.contacts(0, 3)] == [3, 0] and seen.clues(0.5, 3)[0, 2] == 1


def test_nothing_seen_says_nothing(scene):
    assert not scene((125, 350), (3, 4)).clues(3.5, 4.5).any()


def test_notes_teach_which_clue_to_trust():
    rng = np.random.default_rng(3)
    first = rng.random(120) < 0.5
    clues = np.c_[np.where(first, 1, -1) + rng.normal(0, 1, 120), rng.normal(0, 1, (120, 2))]  # seul le premier indice dit vrai
    weights = blame.fit(clues, first)
    assert weights[0] > 1 and np.abs(weights[1:]).max() < 0.6
    assert ((blame.tried(clues, first) > 0.5) == first).mean() > 0.75
    # Des notes au hasard n'apprennent rien, et la mesure le dit.
    assert abs(((blame.tried(clues, rng.permutation(first)) > 0.5) == first).mean() - 0.5) < 0.2
