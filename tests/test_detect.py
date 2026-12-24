import json
from types import SimpleNamespace

import numpy as np
import pytest

from padel.detect import pick_players, run
from padel.video import Writer, content_box, inspect, read_frames
from padel.zone import Zone

W, H = 640, 288
CONTENT = (40, 24, 600, 264)  # bandes noires tout autour
ZONE = Zone.from_list([(60, 270), (120, 150), (180, 90), (460, 90), (520, 150), (580, 270)])
# Écarts irréguliers, comme un enregistrement d'écran.
TIMES = np.round(np.cumsum([0.04, 0.03, 0.05, 0.02, 0.1, 0.03, 0.04, 0.25, 0.03, 0.03, 0.05, 0.02] * 4) - 0.04, 4)

NEAR, FAR = [(150, 180, 190, 250), (420, 170, 460, 240)], [(230, 80, 246, 120), (380, 80, 396, 120)]
PASSERBY = (300, 40, 316, 74)  # derrière la vitre du fond


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("v") / "clip.mp4"
    writer = Writer(path, W, H)
    for t in TIMES:
        image = np.zeros((H, W, 3), np.uint8)
        x1, y1, x2, y2 = CONTENT
        image[y1:y2, x1:x2] = (30, 70, 160)
        writer.write(t, image)
    writer.close()
    return path


def test_real_timestamps_survive_writing_and_reading(video):
    read = [t for t, _ in read_frames(video)]
    assert np.allclose(read, TIMES, atol=1e-3)
    info = inspect(video)
    assert (info.width, info.height, info.has_audio) == (W, H, False)
    assert info.max_gap_ms == pytest.approx(250, abs=1)


def test_sampling_follows_time_not_frame_number(video):
    read = [t for t, _ in read_frames(video, fps=5)]
    slots = [int(t * 5 + 1e-6) for t in read]
    assert slots == sorted(set(slots))
    assert set(slots) == {int(t * 5 + 1e-3) for t in TIMES}


def test_start_and_duration(video):
    read = [t for t, _ in read_frames(video, start=0.5, duration=1)]
    assert np.allclose(read, TIMES[(TIMES >= 0.5) & (TIMES < 1.5)], atol=1e-3)


def test_black_bars_are_found(video):
    assert np.allclose(content_box(video, 2.6), CONTENT, atol=2)


def test_zone_inside_outside_and_sides():
    assert ZONE.distance(320, 200) > 0
    assert ZONE.distance(320, 80) == pytest.approx(-10)
    assert ZONE.distance(70, 100) < 0
    assert ZONE.side(320, 200) == "proche"
    assert ZONE.side(320, 120) == "oppose"


def test_zone_needs_six_points():
    with pytest.raises(ValueError):
        Zone.from_list([(0, 0), (1, 1)])


def test_passerby_is_ignored_and_two_players_max_per_side():
    third = (300, 180, 340, 250)
    boxes = np.array([*NEAR, third, *FAR, PASSERBY], float)
    people = pick_players(boxes, np.array([0.9, 0.8, 0.5, 0.7, 0.6, 0.95]), ZONE)
    kept = {tuple(p["box"]): p["side"] for p in people}
    assert [kept[b] for b in NEAR] == ["proche"] * 2
    assert [kept[b] for b in FAR] == ["oppose"] * 2
    assert kept[third] == kept[PASSERBY] == "hors zone"


def test_full_run_with_fake_detector(video, tmp_path):
    crop = ZONE.crop(CONTENT)

    def predict(region, threshold, include_source_image):
        assert region.shape == (crop[3] - crop[1], crop[2] - crop[0], 3)
        boxes = np.array([*NEAR, *FAR, PASSERBY], float) - np.array([crop[0], crop[1]] * 2)
        # Un objet qui n'est pas une personne (classe 43) doit être écarté.
        return SimpleNamespace(xyxy=np.vstack([boxes, boxes[:1]]), confidence=np.full(6, 0.9),
                               class_id=np.array([1, 1, 1, 1, 1, 43]))

    report = run(video, ZONE, SimpleNamespace(predict=predict), tmp_path, start=0, duration=60, fps=None, threshold=0.4)
    assert report["images"] == len(TIMES)
    assert report["pourcentage_images_completes"]["les 4"] == 100
    assert report["pourcentage_images_joueur_coupe_en_haut"] == 0
    # Extrait plus court que la durée demandée : la vitesse porte sur la durée réelle.
    assert report["secondes_de_video"] == pytest.approx(TIMES[-1], abs=0.1)
    lines = [json.loads(line) for line in (tmp_path / "joueurs.jsonl").read_text().splitlines()]
    assert lines[0]["people"][0]["box"] == list(NEAR[0])
    assert np.allclose([line["t"] for line in lines], TIMES, atol=1e-3)
    assert np.allclose([t for t, _ in read_frames(tmp_path / "joueurs.mp4")], TIMES, atol=1e-3)
