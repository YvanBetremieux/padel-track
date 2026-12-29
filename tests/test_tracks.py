import numpy as np
import pytest

from padel.detect import lab, merge
from padel.tracks import (
    _name,
    Follower, Tracks, activity, compare, follow, identify, movement, players_of, split_rallies, unfinished,
)  # fmt: skip
from simulate import SHIRTS, Match, Realistic, unhurried

MATCH = Match()


def detections(match, seed=0, miss=0.12, fps=6):
    """Détections plausibles : bruit de position, joueurs manqués, ordre mélangé, intrus de temps en temps."""
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(0, len(match.t), round(match.fps / fps)):
        people = []
        for player, path in match.pos.items():
            if rng.random() < miss:
                continue
            x, y = path[i] + rng.normal(0, [0.06, 0.1 + 0.012 * path[i][1]])
            color = lab(np.array([[SHIRTS[player]]])) + rng.normal(0, 4, 3)
            people.append({"box": [x, y, x + 1, y + 2], "conf": rng.uniform(0.5, 0.95), "x": x, "y": y, "lab": color})
        if rng.random() < 0.1:
            people.append({"box": [0, 0, 1, 1], "conf": 0.32, "x": 5, "y": 20.6, "lab": np.array([60, 0, 0])})
        rng.shuffle(people)
        frames.append((float(match.t[i]), people))
    return frames


@pytest.fixture(scope="module")
def tracks():
    return follow(detections(MATCH))


def real_player(match, t, pos):
    i = int(round(t * match.fps))
    return min(match.pos, key=lambda n: np.hypot(*(match.pos[n][i] - pos)))


@pytest.mark.parametrize("sound", [False, True])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_rallies_match_the_truth(seed, sound):
    # Sans le son, un changement de côté au pas de course collé à deux échanges ne peut pas en être séparé.
    match = Match(seed=seed) if sound else unhurried(seed)
    found = activity(follow(detections(match, seed)), match.hits if sound else None)
    result = compare(split_rallies(found, 0, (0, 0)), match.rallies)
    assert result["trouves"] >= 4, result
    assert result["en_trop"] <= 1, result


def whole(spans, truth):
    """Part des points gardés en entier, d'un seul tenant et sans leur voisin."""
    touching = [[s for s in spans if min(b, s[1]) - max(a, s[0]) > 0.3] for a, b in truth]
    alone = [len(t) == 1 and sum(min(b, t[0][1]) - max(a, t[0][0]) > 0.3 for a, b in truth) == 1 for t in touching]
    return np.mean([ok and t[0][0] <= a + 0.2 and t[0][1] >= b - 0.2 for ok, t, (a, b) in zip(alone, touching, truth)])


def test_points_are_kept_whole_from_serve_to_dead_ball():
    """Graines différentes de celles qui ont servi à régler la découpe."""
    with_sound, silent = [], []
    for seed in (21, 22, 23):
        match = Realistic(seed=seed, duration=400, neighbours=0.1)
        tracks = follow(detections(match, seed))
        with_sound.append(whole(split_rallies(activity(tracks, match.hits)), match.rallies))
        silent.append(whole(split_rallies(activity(tracks, None)), match.rallies))
    assert np.mean(with_sound) > 0.7, with_sound
    assert np.mean(silent) > 0.3, silent


def test_the_slider_separates_or_keeps_but_never_glues_everything():
    match = Realistic(seed=25, duration=400)
    found = activity(follow(detections(match)), None)
    counts = [len(split_rallies(found, s)) for s in (-1, 0, 1)]
    assert counts[2] > 0.6 * len(match.rallies), counts


def test_margins_are_respected_and_points_never_overlap():
    match = Realistic(seed=24, duration=300)
    found = activity(follow(detections(match)), match.hits)
    short, long = split_rallies(found, 0, (0, 0)), split_rallies(found, 0, (7, 7))
    assert len(short) == len(long) and all(a[0] >= b[0] and a[1] <= b[1] for a, b in zip(short, long))
    assert all(a[1] <= b[0] for a, b in zip(long, long[1:]))


def test_sensitivity_gives_more_time_in_play(tracks):
    found = activity(tracks, None)
    played = [sum(b - a for a, b in split_rallies(found, s)) for s in (-1, 0, 1)]
    assert played[0] <= played[1] <= played[2] and played[0] < played[2]


def test_each_slot_follows_one_player_during_a_rally(tracks):
    for start, end in MATCH.rallies:
        for slot in range(4):
            rows = (tracks.t >= start) & (tracks.t < end) & np.isfinite(tracks.pos[:, slot, 0])
            who = [real_player(MATCH, t, p) for t, p in zip(tracks.t[rows], tracks.pos[rows, slot])]
            assert np.mean(np.array(who) == max(set(who), key=who.count)) > 0.95


def test_side_change_and_identity(tracks):
    points = [{"start": a, "end": b} for a, b in MATCH.rallies]
    identify(tracks, points)
    assert [p["near_team"] for p in points] == [1, 1, 1, 2, 2]
    # La numérotation (qui est 1, qui est 2) est libre, mais elle doit désigner la même personne tout le match.
    people = {n: set() for n in range(1, 5)}
    for p in points:
        i = np.searchsorted(tracks.t, (p["start"] + p["end"]) / 2)
        for slot, n in enumerate(players_of(p)):
            near = [j for j in range(i - 5, i + 5) if np.isfinite(tracks.pos[j, slot, 0])]
            people[n].add(real_player(MATCH, tracks.t[near[0]], tracks.pos[near[0], slot]))
    assert all(len(who) == 1 for who in people.values()), people


def test_a_side_change_inside_an_extract_belongs_to_the_next_game(tracks):
    """Extrait trop long : le point, puis les équipes qui changent de côté. C'est le début qui compte."""
    points = [{"start": a, "end": b} for a, b in MATCH.rallies]
    del points[3]  # le point suivant se joue déjà dans l'autre sens, comme la fin de cet extrait
    points[2].update(start=points[2]["end"] - 6, end=MATCH.rallies[3][1])
    identify(tracks, points)
    assert [p["near_team"] for p in points] == [1, 1, 1, 2]


def teammates(looks, seed=0):
    """Deux équipes sur plusieurs périodes. `looks` : pour l'équipe 1, qui est à gauche à chaque période, 1 ou 2."""
    rng, shirts = np.random.default_rng(seed), {1: (10, 3, -14), 2: (10, 7, -23), 3: (11, 20, -42), 4: (18, 47, 13)}
    points, features, truth = [], [], []
    for turn, left in enumerate(looks):
        for _ in range(20):
            ours, theirs = [left, 3 - left], [3, 4]
            who = ours + theirs if turn % 2 == 0 else theirs + ours
            features.append([[*(np.array(shirts[n]) + rng.normal(0, 3, 3)), (2.5, 7.5)[k % 2] + rng.normal(0, 0.8)] for k, n in enumerate(who)])
            points.append({"near_team": 1 + turn % 2})
            truth.append(who)
    return points, np.array(features), truth


def test_partners_who_swap_places_are_told_apart_by_color():
    points, features, truth = teammates([1, 2, 2, 1])
    _name(points, features)
    assert [players_of(p) for p in points] == truth
    assert not any(p["doubt"] for p in points)


def test_partners_dressed_alike_keep_their_places_and_nobody_is_asked():
    points, features, truth = teammates([1, 1, 1])
    for i in range(len(points)):  # mêmes couleurs pour les deux
        first = 0 if points[i]["near_team"] == 1 else 2
        features[i, first : first + 2, :3] = np.random.default_rng(i).normal((10, 3, -14), 3, (2, 3))
    _name(points, features)
    assert [players_of(p) for p in points] == truth and not any(p["doubt"] for p in points)


def test_what_someone_said_wins_and_a_doubt_is_asked():
    points, features, truth = teammates([1, 2, 2])
    for i in range(20):  # au début, l'écart se voit à peine : la suite ne permet plus de trancher
        features[i, :2, 2] = -18 + np.array([1.1, -1.1]) * 1.2 + np.random.default_rng(i).normal(0, 1, 2)
        features[i, :2, 1] = 5
    _name(points, features)
    assert [i for i, p in enumerate(points) if p["doubt"]] == [20] and points[20]["doubt"] == 1
    points[25].update(near_swap=points[25]["near_swap"], far_swap=not points[25]["far_swap"], named=1)  # « non, c'est l'inverse »
    said = players_of(points[25])
    _name(points, features)
    assert not points[20]["doubt"] and players_of(points[25]) == said and all(players_of(p) == said for p in points[20:40])


def test_locked_and_forced_sides_are_respected(tracks):
    points = [{"start": a, "end": b, "near_team": 1, "near_swap": False, "far_swap": False} for a, b in MATCH.rallies]
    points[1].update(near_swap=True, far_swap=True, locked=1)
    identify(tracks, points, keep_teams=True)
    assert [p["near_team"] for p in points] == [1] * 5
    assert points[1]["near_swap"] and points[1]["far_swap"]


def test_validated_points_guide_their_neighbours(tracks):
    points = [{"start": a, "end": b} for a, b in MATCH.rallies]
    points[4].update(near_team=1, near_swap=False, far_swap=False, status="valide")
    identify(tracks, points)
    assert points[4]["near_team"] == 1


def test_distance_is_close_to_reality(tracks):
    points = [{"start": a, "end": b} for a, b in MATCH.rallies]
    identify(tracks, points)
    found = sorted(m["distance"] for m in movement(tracks, points).values())
    truth = []
    for path in MATCH.pos.values():
        step = np.r_[0, np.hypot(*np.diff(path, axis=0).T)]
        truth.append(sum(step[(MATCH.t >= a) & (MATCH.t < b)].sum() for a, b in MATCH.rallies))
    # Le lissage rabote les changements de direction très brusques du simulateur.
    assert np.allclose(found, sorted(truth), rtol=0.35)


def test_empty_or_absurd_input_does_not_crash():
    empty = follow([(i / 6, []) for i in range(300)])
    assert split_rallies(activity(empty, None)) == []
    assert unfinished(activity(empty, None), 0, 50) == (False, False)
    points = [{"start": 1, "end": 5}]
    identify(empty, points)
    assert sorted(players_of(points[0])) == [1, 2, 3, 4]
    movement(empty, points)


def test_save_and_load(tracks, tmp_path):
    tracks.save(tmp_path / "t.npz")
    assert np.allclose(Tracks.load(tmp_path / "t.npz").pos, tracks.pos, equal_nan=True)


def test_compare_counts():
    assert compare([(0, 10), (20, 30), (50, 60)], [(1, 10), (21, 31), (35, 45)]) == {
        "vrais": 3, "trouves": 2, "manques": 1, "en_trop": 1, "ecart_moyen_s": 0.75,
    }  # fmt: skip


def test_same_person_in_both_views_is_counted_once():
    boxes = np.array([[0, 0, 10, 20], [1, 0, 10, 21], [30, 0, 40, 20]], float)
    assert sorted(merge(boxes, np.array([0.5, 0.9, 0.7]))) == [1, 2]


def test_following_in_several_parts_changes_nothing():
    frames = detections(MATCH)[:400]
    whole_match, follower = follow(frames), Follower()
    for a, b in [(0, 100), (100, 100), (100, 230), (230, len(frames))]:
        tracks = follower.add(frames[a:b])
    for name, value in whole_match.__dict__.items():
        np.testing.assert_array_equal(value, getattr(tracks, name))
