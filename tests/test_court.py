import numpy as np
import pytest

from padel.court import LANDMARKS, Court, fit
from simulate import Camera

CAM = Camera()


def clicks(names, noise=0.0, seed=0):
    ground = CAM.project([(*LANDMARKS[n][1:], 0) for n in names])
    ground = ground + np.random.default_rng(seed).normal(0, noise, ground.shape)
    return {n: tuple(p) for n, p in zip(names, ground)}


def visible():
    x1, y1, x2, y2 = CAM.content
    spots = CAM.project([(x, y, 0) for _, x, y in LANDMARKS.values()])
    return [n for n, (x, y) in zip(LANDMARKS, spots) if x1 <= x <= x2 and y1 <= y <= y2]


@pytest.mark.parametrize("noise,tolerance", [(0, 0.02), (1.5, 0.6)])
def test_positions_in_meters_despite_distortion(noise, tolerance):
    assert "coin_pg" not in visible(), "les coins proches sont hors cadre, comme sur la vraie vidéo"
    court, errors = fit(clicks(visible(), noise), CAM.content)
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


def test_views_keep_heads_and_zoom_on_the_far_side():
    court, _ = fit(clicks(visible()), CAM.content)
    whole, far = court.views(CAM.content)
    heads = CAM.project([(x, y, 1.9) for x in (0.5, 9.5) for y in (11, 15, 19.5)])
    for x1, y1, x2, y2 in (whole, far):
        assert (heads[:, 1] >= y1).all() and (heads[:, 0] >= x1).all() and (heads[:, 0] <= x2).all()
    assert (far[2] - far[0]) < 0.65 * (whole[2] - whole[0])


def test_round_trip_through_dict():
    court, _ = fit(clicks(visible()), CAM.content)
    again = Court.from_dict(court.to_dict())
    assert np.allclose(again.to_image([(5, 10)]), court.to_image([(5, 10)]))
