"""Le tableau de score incrusté dans la vidéo : dessiné ici, lu, puis utilisé pour compter les jeux."""

import json
from dataclasses import replace

import av
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from padel import points as pts
from padel import store, tally
from padel.score import Clip, Serve, read


def picture(shown=None, k: float = 1.0, more: tuple = (), lamp: bool = False) -> Image.Image:
    """Un mur sombre et irrégulier, avec le tableau dans un coin. `more` : jeux des sets finis, entre les deux cases."""
    noise = np.random.default_rng(0).integers(60, 110, (45, 80, 3), np.uint8)
    im = Image.fromarray(noise).resize((round(1280 * k), round(720 * k)), Image.BICUBIC)
    if shown is None:
        return im
    draw, u = ImageDraw.Draw(im), lambda *v: tuple(round(x * k) for x in v)
    right = 184 + 43 * len(more)
    font, name = ImageFont.load_default(28 * k), ImageFont.load_default(20 * k)
    draw.rectangle(u(27, 14, right, 94), fill=(51, 51, 51))
    draw.rectangle(u(right, 14, right + 42, 94), fill=(254, 254, 254))
    if lamp:  # un projecteur blanc juste derrière
        draw.ellipse(u(right + 38, 22, right + 72, 50), fill=(255, 255, 255))
    draw.rectangle(u(27, 53, right + 42, 54), fill=(138, 138, 138))
    draw.rectangle(u(140, 14, 141, 94), fill=(150, 150, 150))
    for row in (0, 1):
        y = 34 + 40 * row
        draw.text(u(40, y), "TEAM " + "AB"[row], font=name, fill="white", anchor="lm")
        for i, value in enumerate((shown[row], *(m[row] for m in more))):
            draw.text(u(162.5 + 43 * i, y), str(value), font=font, fill="white", anchor="mm")
        draw.text(u(right + 21, y), str(shown[2 + row]), font=font, fill=(35, 35, 35), anchor="mm")
    return im


gray = lambda im: np.asarray(im.convert("L"), float)


@pytest.mark.parametrize("k", [1, 1.5])
def test_every_digit_is_read(k):
    for a in range(8):
        for lamp in (False, True):
            shown = (a % 4, 3 - a % 4, a, 7 - a)
            image = gray(picture(shown, k, lamp=lamp))
            assert tally.look(image, tally.cells(tally.locate(image))) == shown


def test_nothing_is_read_where_there_is_no_board():
    assert tally.locate(gray(picture())) is None
    image = gray(picture((0, 0, 4, 5)))
    boxes = tally.cells(tally.locate(image))
    assert tally.look(gray(picture()), boxes) is None  # le tableau n'est plus à l'image
    image[boxes[0][1][1] : boxes[0][1][3], boxes[0][1][0] : boxes[0][1][2]] = 254  # case vide
    assert tally.look(image, boxes) is None


def film(path, story, length: int, fps: int = 2):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps, options={"crf": "28", "preset": "ultrafast", "g": "4"})
        stream.width, stream.height, stream.pix_fmt = 1280, 720, "yuv420p"
        pictures = {}
        for i in range(length * fps):
            now = [s for t, *s in story if t <= i / fps][-1]
            if (key := json.dumps(now)) not in pictures:
                pictures[key] = picture(*now[:1], more=now[1] if len(now) > 1 else ())
            for packet in stream.encode(av.VideoFrame.from_image(pictures[key])):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


def test_the_board_is_followed_through_the_video(tmp_path):
    story = [
        (0, (0, 0, 4, 2)), (12, (0, 0, 0, 0)),  # le match d'avant
        (70, (0, 0, 1, 0)), (131, (0, 0, 2, 0)), (137, (0, 0, 1, 1)),  # une faute de frappe, vite corrigée
        (200, (0, 0, 6, 1)), (260, (1, 0, 0, 0), ((6, 1),)), (320, (1, 0, 0, 1), ((6, 1),)),  # une case de plus après le set
    ]  # fmt: skip
    film(tmp_path / "a.mp4", story, 380)
    found = tally.follow(tmp_path / "a.mp4", 380)
    assert [tuple(f[2:]) for f in found] == [s[1] for s in story]
    assert all(before <= s[0] <= at + 0.01 and at - s[0] <= 4 for (at, before, *_), s in zip(found[1:], story[1:]))
    assert [shown for _, shown in tally.history(found)] == [s[1] for s in story if s[0] not in (0, 131)]

    film(tmp_path / "b.mp4", [(0, (0, 0, 0, 0))], 60)  # personne ne l'a rempli
    assert tally.history(tally.follow(tmp_path / "b.mp4", 60)) == []
    film(tmp_path / "c.mp4", [(0, None)], 60)
    assert tally.follow(tmp_path / "c.mp4", 60) == []


def test_a_board_reset_for_the_next_match_is_dropped():
    changes = [[0, 0, 0, 0, 0, 0], [300, 299, 0, 0, 1, 0], [600, 599, 0, 0, 1, 1], [900, 899, 0, 0, 0, 0]]
    assert [s for _, s in tally.history(changes)] == [(0, 0, 0, 0), (0, 0, 1, 0), (0, 0, 1, 1)]


ORDER = 1, 3, 2, 4


def match(games: list[str]) -> list[Clip]:
    """« 0010 » : gagnant de chaque point du jeu. Un jeu dure 200 s, un point 25 s."""
    out = []
    for g, winners in enumerate(games):
        for k, w in enumerate(winners):
            t = 200.0 * g + 25 * k
            out.append(Clip(len(out), t, t + 12, None if w == "?" else int(w), serves=[Serve(t + 2, ORDER[g % 4], k % 2)], checked=True))
    return out


def filled(results: list[int], late: float = 160) -> list:
    """Le tableau, rempli à la fin de chaque jeu."""
    games, out = [0, 0], [(0.0, (0, 0, 0, 0))]
    for g, w in enumerate(results):
        games[w] += 1
        out.append((200.0 * g + late, (0, 0, *games)))
    return out


def test_a_game_miscounted_by_the_players_is_given_as_shown():
    """Les points notés sont ceux qui ont été joués. Les joueurs, eux, ont donné le deuxième jeu à 40 partout."""
    clips = match(["0000", "010101", "0000", "1111", "0000"])
    alone, helped = read(clips, golden=False), read(clips, golden=False, shown=filled([0, 1, 0, 1, 0]))
    assert alone["games"][1]["odd"] and [a["kind"] for a in alone["alerts"] if not a["settled"]] == ["jeu"]
    assert [g["winner"] for g in helped["games"]] == [0, 1, 0, 1, 0] and helped["games"][1]["given"]
    assert not any(g["odd"] for g in helped["games"]) and all(g["sure"] for g in helped["games"])
    assert not [a for a in helped["alerts"] if not a["settled"]]
    assert [p["winner"] for p in helped["points"].values()] == [c.winner for c in clips]  # les notes ne bougent pas


def test_without_any_note_the_board_says_who_wins_each_game():
    results = [0, 1, 1, 0, 1, 1, 0, 1]
    clips = [replace(c, checked=False) for c in match(["?????"] * 8)]
    board = read(clips, shown=filled(results))
    assert [g["winner"] for g in board["games"]] == results and all(g["sure"] and g["shown"] for g in board["games"])
    late = read(clips, shown=filled(results)[:2] + filled(results)[4:])  # deux jeux oubliés, puis rattrapés d'un coup
    assert late["games"][3]["games"] == [2, 2] and late["games"][3]["sure"]


def test_a_board_that_says_something_else_is_not_used():
    clips = match(["0000", "1111", "0000", "1111", "0000"])
    other = read(clips, shown=[(0, (0, 0, 0, 0)), (30, (0, 0, 0, 3)), (60, (0, 0, 0, 5)), (90, (0, 1, 0, 0))])
    plain = read(clips)
    assert not other["used"] and other["games"] == plain["games"]


def test_the_video_can_start_in_the_middle_of_a_set():
    board = read(match(["0000", "1111", "0000"]), shown=[(0, (0, 0, 3, 2)), (190, (0, 0, 4, 2)), (390, (0, 0, 4, 3))])
    assert [g["games"] for g in board["games"]] == [[4, 2], [4, 3], [5, 3]]


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    store.setup()
    return tmp_path


def scored(c, clips: list[Clip], shown: list, team=None) -> dict:
    monkey = {"tally": [[t, t, *s] for t, s in shown] if shown else None, "tally_team": team, "id": 1}
    return pts._with_tally(monkey, lambda way: read(clips, shown=way))


def test_which_team_is_on_the_first_line(base):
    clips = match(["0000", "1111", "0000", "0000", "1111", "0000"])
    right = filled([0, 1, 0, 0, 1, 0])
    wrong = [(t, (b, a, d, e)) for t, (a, b, e, d) in right]
    assert scored(None, clips, right)["tally"] == {"team": 0, "auto": True, "used": True, "lost": False}
    turned = scored(None, clips, wrong)
    assert turned["tally"]["team"] == 1 and turned["games"][-1]["games"] == [4, 2]
    assert scored(None, clips, right, team=-1)["tally"] == {"team": -1, "auto": False, "used": False, "lost": False}
    assert scored(None, clips, [])["tally"] is None
    blank = [replace(c, winner=None, checked=False) for c in clips]  # rien n'est noté : impossible de savoir
    assert scored(None, blank, right)["tally"] == {"team": None, "auto": True, "used": False, "lost": True}
    assert scored(None, blank, right, team=0)["games"][-1]["games"] == [4, 2]
