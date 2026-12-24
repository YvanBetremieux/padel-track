import json

import numpy as np
import pytest

from padel.court import EXACT, LANDMARKS, Court, fit, suspect
from simulate import Camera

CAM = Camera()
EDGES = {"bord_pg": (0, 2.2), "bord_pd": (10, 1.9)}  # endroits quelconques, dont la profondeur n'est pas donnée


def clicks(names, noise=0.0, seed=0):
    ground = CAM.project([(*{**EXACT, **EDGES}[n], 0) for n in names])
    ground = ground + np.random.default_rng(seed).normal(0, noise, ground.shape)
    return {n: tuple(p) for n, p in zip(names, ground)}


def visible():
    x1, y1, x2, y2 = CAM.content
    spots = CAM.project([(x, y, 0) for x, y in EXACT.values()])
    return [n for n, (x, y) in zip(EXACT, spots) if x1 <= x <= x2 and y1 <= y <= y2]


# Relevé sur une vraie vidéo : les deux coins côté caméra sont hors de l'image.
REAL_BOX = (6, 2, 1778, 996)
REAL = {
    "serv_pg": (125, 646), "serv_pc": (903, 681), "serv_pd": (1696, 641), "bord_pg": (37, 760), "bord_pd": (1775, 743),
    "filet_g": (484, 335), "filet_c": (908, 316), "filet_d": (1338, 331), "serv_og": (641, 238), "serv_oc": (911, 227), "serv_od": (1183, 234),
    "coin_og": (673, 217), "coin_od": (1155, 212),
}  # fmt: skip


def test_real_camera_follows_the_painted_lines():
    court, errors = fit(REAL, REAL_BOX)
    assert max(errors.values()) < 8 and suspect(REAL, REAL_BOX, errors) is None
    # Jamais donnés au calcul : d'autres endroits des bords, et les lignes entre leurs repères.
    for x, spots in [(0, [(273, 500), (186, 580), (77, 700)]), (10, [(1553, 500), (1636, 580), (1742, 700)])]:
        assert np.abs(court.to_court(spots)[:, 0] - x).max() < 0.12
    for y, spots in [
        (3.05, [(300, 662), (500, 672), (700, 678), (1100, 679), (1300, 672), (1500, 661)]),
        (10, [(651, 324), (754, 319), (1116, 318), (1244, 325)]),
        (16.95, [(743, 231.5), (812, 229), (1002, 227.5), (1088, 230)]),
        (20, [(778, 210), (916, 207.5), (1019, 208), (1140, 211)]),
    ]:
        assert np.abs(court.to_court(spots)[:, 1] - y).max() < (0.1 if y < 4 else 0.3)
    # Aller et retour, jusque dans les angles de l'image.
    pixels = np.array([(x, y) for x in (6, 400, 892, 1400, 1778) for y in (330, 600, 996)], float)
    assert np.allclose(court.to_image(court.to_court(pixels)), pixels, atol=0.01)


@pytest.mark.parametrize("moved", ["serv_pd", "bord_pg", "filet_g", "coin_od"])
def test_the_misplaced_landmark_is_named(moved):
    x, y = REAL[moved]
    wrong = {**REAL, moved: (x + 70, y + 45)}
    assert suspect(wrong, REAL_BOX, fit(wrong, REAL_BOX)[1]) == moved


@pytest.mark.parametrize("noise,tolerance", [(0, 0.02), (1.5, 0.6)])
def test_positions_in_meters_despite_distortion(noise, tolerance):
    court, errors = fit(clicks([*visible(), *EDGES], noise), CAM.content)
    truth = np.array([(x, y) for x in (1, 5, 9) for y in (3, 8, 12, 18)], float)
    found = court.to_court(CAM.project(np.c_[truth, np.zeros(len(truth))]))
    assert np.abs(found - truth).max() < tolerance
    assert np.allclose(court.to_court(court.to_image(truth)), truth, atol=1e-6)
    assert max(errors.values()) < 1 + 4 * noise


def test_swapped_points_give_a_visible_error():
    points = clicks(visible())
    points["filet_g"], points["filet_d"] = points["filet_d"], points["filet_g"]
    try:
        _, errors = fit(points, CAM.content)
    except ValueError:
        return
    assert max(errors.values()) > 30


def test_too_few_or_badly_spread_points_are_refused():
    with pytest.raises(ValueError, match="au moins"):
        fit(clicks(visible()[:4]), CAM.content)


def test_edges_alone_do_not_count():
    with pytest.raises(ValueError, match="sans compter les bords"):
        fit(clicks([*visible()[:5], *EDGES]), CAM.content)
    assert set(EDGES) == set(LANDMARKS) - set(EXACT)


def test_views_keep_heads_and_zoom_on_the_far_side():
    court, _ = fit(clicks(visible()), CAM.content)
    whole, far = court.views(CAM.content)
    heads = CAM.project([(x, y, 1.9) for x in (0.5, 9.5) for y in (11, 15, 19.5)])
    for x1, y1, x2, y2 in (whole, far):
        assert (heads[:, 1] >= y1).all() and (heads[:, 0] >= x1).all() and (heads[:, 0] <= x2).all()
    assert (far[2] - far[0]) < 0.65 * (whole[2] - whole[0])


def test_round_trip_through_dict():
    court, _ = fit(clicks(visible()), CAM.content)
    again = Court.from_dict(json.loads(json.dumps(court.to_dict())))
    old = {k: v for k, v in court.to_dict().items() if k != "k2"}  # calibrations enregistrées avant k2
    assert Court.from_dict(old).k2 == 0
    assert np.allclose(again.to_image([(5, 10)]), court.to_image([(5, 10)]))
