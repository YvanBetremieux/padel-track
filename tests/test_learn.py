"""La découpe apprise des corrections, sur des matchs simulés différents de celui qui a servi à apprendre."""

import numpy as np

from padel import learn
from padel.tracks import activity, follow, margins, rallies, split_rallies, widen
from simulate import Realistic
from test_tracks import detections, whole


def verified(match, sound, count=99):
    """Un match dont les premiers points ont été corrigés : bornes reprises, points en trop supprimés."""
    a = activity(follow(detections(match, match.seed)), match.hits if sound else None)
    before, after = margins(a.sound)
    points = [{"start": s - before, "end": e + after, "status": "valide"} for s, e in match.rallies]
    for s, e in split_rallies(a):
        if not any(min(e, p["end"]) - max(s, p["start"]) > 0.3 for p in points):
            points.append({"start": s, "end": e, "status": "supprime"})
    points.sort(key=lambda p: p["start"])
    seen = np.cumsum([p["status"] == "valide" for p in points])
    points = [p if n <= count else {**p, "status": "propose"} for p, n in zip(points, seen)]
    return learn.lesson(a, margins(a.sound), 0, points)


def test_corrections_on_one_match_help_the_next():
    for sound, noise in ((False, 0), (True, 0.4)):
        report = learn.learn([verified(Realistic(seed=71, duration=700, neighbours=noise), sound)])
        assert report["after"] < 0.7 * report["before"]
        model = learn.Model.from_dict(report["model"])
        match = Realistic(seed=72, duration=500, neighbours=noise)
        a = activity(follow(detections(match, 72)), match.hits if sound else None)
        usual, learned = split_rallies(a), widen(model.rallies(a), margins(a.sound))
        assert whole(learned, match.rallies) > whole(usual, match.rallies) + 0.15
        kept = [sum(e - s for s, e in model.rallies(a, x)) for x in (-1, 0, 1)]
        assert kept[0] < kept[1] < kept[2]  # le curseur garde son sens


def test_it_learns_to_set_aside_what_the_user_deletes():
    """Pauses animées : on court après une balle, on la renvoie. L'utilisateur garde les bornes et supprime le reste."""
    match = Realistic(seed=82, duration=1000, lively=0.9)
    a, points = activity(follow(detections(match, 82)), None), []
    for start, end in split_rallies(a):
        real = any(min(end, y) - max(start, x) > 0.3 for x, y in match.rallies)
        points.append({"start": start, "end": end, "status": "valide" if real else "supprime"})
    report = learn.learn([learn.lesson(a, margins(False), 0, points)])
    assert report["sieve"] and report["model"] is None and report["after"] < 0.6 * report["before"]
    assert report["extra"] >= 10 and report["removed"] > 0.6 * report["extra"] and report["lost"] <= 1

    match = Realistic(seed=83, duration=700, lively=0.9)
    a = activity(follow(detections(match, 83)), None)
    usual = rallies(a)
    kept = learn.Sieve.from_dict(report["sieve"]).keep(a, usual)

    def count(spans):  # passages en trop, points trouvés
        real = [any(min(e, y) - max(s, x) > 0.3 for x, y in match.rallies) for s, e in spans]
        return real.count(False), sum(any(min(e, y) - max(s, x) > 0.3 for s, e in spans) for x, y in match.rallies)

    assert count(kept)[0] < 0.5 * count(usual)[0] and count(kept)[1] >= count(usual)[1] - 1


def test_the_sieve_copes_with_unknown_players():
    match = Realistic(seed=84, duration=120)
    a = activity(follow(detections(match, 84)), match.hits)
    spans = rallies(a)
    a.pos[:, 2:] = np.nan
    x = learn.traits(a, spans)
    sieve = learn.Sieve.fit(x, np.arange(len(x)) % 2 == 0)
    assert len(spans) > 2 and sieve.keep(a, []) == [] and np.isfinite(sieve.weights).all()
    assert set(sieve.keep(a, spans)) <= set(spans)


def test_nothing_is_learned_from_too_little_or_from_a_perfect_cut():
    assert learn.learn([verified(Realistic(seed=71, duration=700), False, count=10)])["model"] is None
    known = verified(Realistic(seed=73, duration=700), True)
    # Tout a été validé sans retouche : la découpe d'office suffit, il ne faut pas la remplacer.
    spans = split_rallies(known.activity)
    known = learn.lesson(known.activity, known.around, 0, [{"start": a, "end": b, "status": "valide"} for a, b in spans])
    report = learn.learn([known])
    assert report["points"] >= learn.MINIMUM and report["before"] == 0 and report["model"] is None


def test_only_what_was_checked_counts():
    known = verified(Realistic(seed=74, duration=300), True)
    states = ["propose", "valide", "supprime", "valide", "propose", "valide", "propose"]
    points = [{"start": 10 * i, "end": 10 * i + 6, "status": s} for i, s in enumerate(states)]
    found = learn.lesson(known.activity, (0, 0), 0, points)
    assert found.regions == [(10, 36), (50, 56)] and found.truth == [(10, 16), (30, 36), (50, 56)]
    # Un point manqué (3), un en trop entre deux points vérifiés (1) ; un autre là où rien n'a été vérifié (0).
    assert learn.corrections([(10, 16), (21, 27), (42, 47), (50, 56)], found).tolist() == [0, 4, 0]
    # Deux points collés : couper, puis retirer la pause.
    assert learn.corrections([(10, 36), (50, 56)], found).tolist() == [0, 2, 0]


def test_a_rough_split_does_not_teach_a_wrong_border():
    known = verified(Realistic(seed=74, duration=300), True)
    points = [{"start": 50, "end": 70, "status": "valide"}, {"start": 70, "end": 95, "status": "valide"}]
    playing, sure = learn.lesson(known.activity, (1, 1), 0, points).frames()
    t = learn.lesson(known.activity, (1, 1), 0, points).t
    assert not playing[abs(t - 70) < 0.9].any() and sure[abs(t - 70) < 0.9].all()
    assert not sure[(t > 71.2) & (t < 73.8)].any() and playing[(t > 75) & (t < 93)].all()
