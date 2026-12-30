"""Score : compté point par point, et contrôlé par les services."""

from dataclasses import replace

import pytest

from padel.score import Clip, Serve, read

ORDER = (1, 3, 2, 4)  # qui sert, jeu après jeu


def match(games: list[str], serves: bool = True, golden: bool = False) -> list[Clip]:
    """Un jeu par texte, une lettre par point : l'équipe qui le gagne. Au jeu décisif, le service change tout seul."""
    clips = []
    for g, game in enumerate(games):
        for k, team in enumerate(game):
            server = ORDER[(g + (k + 1) // 2) % 4] if g == 12 else ORDER[g % 4]
            t = 30.0 * len(clips) + 10
            clips.append(Clip(len(clips), t, t + 12, "AB".index(team), serves=[Serve(t + 1, server, k % 2)] if serves else []))
    return clips


def calls(board: dict, ids) -> list[str]:
    return ["-".join(board["points"][i]["call"]) for i in ids]


@pytest.mark.parametrize("serves", [True, False])
def test_points_games_and_advantages(serves):
    board = read(match(["AABBABBAAA", "BBBB", "A"], serves))
    assert calls(board, range(10)) == ["0-0", "15-0", "30-0", "30-15", "30-30", "40-30", "40-40", "40-Av.", "40-40", "Av.-40"]
    assert [(g["winner"], g["points"], g["games"]) for g in board["games"]] == [(0, 10, [1, 0]), (1, 4, [1, 1])]
    assert board["now"]["call"] == ["15", "0"] and board["now"]["games"] == [1, 1] and not board["alerts"]
    assert all(p["sure"] for p in board["points"].values()) and not board["golden"]
    assert [board["points"][i]["server"] for i in (0, 10, 14)] == ([1, 3, 2] if serves else [None] * 3)


def test_golden_point_is_recognised():
    games = ["AAABBBA", "BBBAAAB", "AAABBBB", "ABABABA", "BBBB"]
    board = read(match(games))
    assert board["golden"] and not board["alerts"] and [g["winner"] for g in board["games"]] == [0, 1, 1, 0, 1]
    assert calls(board, [6]) == ["40-40"] and read(match(games), golden=False)["alerts"]


def test_a_set_can_end_with_a_tie_break():
    board = read(match(["AAAA", "BBBB"] * 6 + ["ABABABABABABAA", "BBBB"]))
    tie = [i for i, p in board["points"].items() if p["games"] == [6, 6]]
    assert len(tie) == 14 and calls(board, tie[:3]) == ["0-0", "1-0", "1-1"]
    assert [board["points"][i]["server"] for i in tie[:6]] == [1, 3, 3, 2, 2, 4]
    assert board["sets"] == [[7, 6]] and board["games"][12]["tie"] and board["now"]["games"] == [0, 1] and not board["alerts"]


GAMES = ["AABABA", "BBAAAA", "BABBB", "ABAAA", "BBBB", "AAAA"]


def test_a_forgotten_point_is_found_and_the_score_goes_on():
    clips = match(GAMES)
    truth = read(clips)
    assert not truth["alerts"]
    gone = clips.pop(8)
    board = read(clips, gone.serves)  # son service se lit, mais l'extrait manque
    assert [(a["kind"], a["t"]) for a in board["alerts"]] == [("oublie", gone.serves[0].t)]
    assert [g["games"] for g in board["games"]] == [g["games"] for g in truth["games"]]
    late = [c.id for c in clips if c.id > 12]
    assert calls(board, late) == calls(truth, late) and all(board["points"][i]["sure"] for i in late)


def test_two_points_in_one_extract():
    clips = match(GAMES)
    truth = read(clips)
    first, second = clips[7], clips.pop(8)
    first.end, first.winner, first.serves = second.end, second.winner, first.serves + second.serves
    board = read(clips)
    assert [(a["kind"], a["id"]) for a in board["alerts"]] == [("deux", 7)]
    assert [g["games"] for g in board["games"]] == [g["games"] for g in truth["games"]]


def test_the_same_point_twice():
    clips = match(GAMES)
    clips.insert(9, Clip(99, clips[8].end - 3, clips[8].end + 3, clips[8].winner))
    board = read(clips)
    assert [(a["kind"], a["id"]) for a in board["alerts"]] == [("double", 99)] and not board["points"][99]["counts"]
    clips[9].sure = True  # « Oui, c'est un nouveau point » : on ne le redemande pas
    board = read(clips)
    assert board["points"][99]["counts"] and 99 not in [a["id"] for a in board["alerts"]]


def test_a_replayed_point_counts_for_nobody():
    clips = match(GAMES)
    truth, at = read(clips), clips[8]
    first = Clip(99, at.start - 14, at.start - 4, None, serves=[Serve(at.start - 13, at.serves[0].player, at.serves[0].side)])
    clips.insert(8, first)
    alerts = read(clips)["alerts"]
    assert [(a["kind"], a["id"], a["again"], a["first"]) for a in alerts] == [("double", 99, True, False)]
    first.end = first.start + 5  # arrêté aussitôt après le service : plutôt une première balle ratée
    assert [a["first"] for a in read(clips)["alerts"]] == [True]
    first.end = at.start - 4
    first.let = True
    board = read(clips)
    assert board["alerts"] == [] and not board["points"][99]["counts"] and board["points"][99]["server"] == at.serves[0].player
    assert board["points"][99]["call"] == board["points"][at.id]["call"] == truth["points"][at.id]["call"]
    assert [g["games"] for g in board["games"]] == [g["games"] for g in truth["games"]]


def test_a_wrong_winner_is_doubted_never_changed():
    clips = match(GAMES)
    clips[-1].winner = 1  # la balle de jeu, alors qu'un autre jeu commence ensuite
    clips += [Clip(100 + k, 900 + 30 * k, 912 + 30 * k, 1, serves=[Serve(901 + 30 * k, 2, k % 2)]) for k in range(4)]
    board = read(clips)
    assert ("jeu", clips[-5].id) in [(a["kind"], a["id"]) for a in board["alerts"]] and clips[-5].winner == 1


def test_a_server_out_of_turn_questions_the_game_before():
    """Fin de set : si le dernier point est mal noté, le set continue et l'ordre des serveurs casse. On le montre."""
    clips = match(["AAAA", "BBBB", "AAAA", "BBBB", "AAAA", "AAAA", "AAAA", "AAAA"])  # 6-2
    for server, _ in ((2, 0), (3, 0), (1, 0)):  # au set suivant, l'équipe change l'ordre de ses serveurs
        t = 30.0 * len(clips) + 10
        clips += [Clip(len(clips) + k, t + 30 * k, t + 30 * k + 12, 0, serves=[Serve(t + 30 * k + 1, server, k % 2)]) for k in range(4)]
    board, last = read(clips), clips[31]
    assert board["sets"] == [[6, 2]] and not board["alerts"]
    last.winner = 1
    assert ("jeu", 31, False) in [(a["kind"], a["id"], a["settled"]) for a in read(clips)["alerts"]]
    last.sure = True  # confirmé : on n'en reparle plus, et rien ne le contredit
    board = read(clips)
    assert "issue" not in [a["kind"] for a in board["alerts"]] and board["points"][31]["winner"] == 1


def test_the_same_team_can_serve_again_in_the_next_set():
    clips = match(["AAAA", "BBBB", "AAAA", "BBBB", "AAAA", "AAAA", "AAAA", "AAAA"])  # 6-2, au service du joueur 4
    for server in (3, 2, 4):
        t = 30.0 * len(clips) + 10
        clips += [Clip(len(clips) + k, t + 30 * k, t + 30 * k + 12, 0, serves=[Serve(t + 30 * k + 1, server, k % 2)]) for k in range(4)]
    board = read(clips)
    assert board["sets"] == [[6, 2]] and board["now"]["games"] == [3, 0] and not board["alerts"]


def test_teams_change_sides_between_games():
    """Un changement de côté dit où commence un jeu, quand les gagnants notés laissent le choix."""
    clips = [Clip(i, 10 * i, 10 * i + 8, w) for i, w in enumerate([0, 0, 0, None, None, 1, 1, 1, 1])]
    for k in (4, 5):
        moved = [replace(c, moved=c.id == k) for c in clips]
        board = read(moved, [Serve(0, 1)], golden=True)
        assert board["games"][1]["clips"][0] == k


def test_a_point_is_moved_to_the_game_before_or_after():
    clips = match(GAMES)
    edge = read(clips)["games"][1]["clips"][0]
    assert read(clips)["points"][edge]["game"] == 1
    clips[edge].opens, clips[edge + 1].opens = False, True  # il finit le premier jeu
    moved = read(clips)["points"]
    assert moved[edge]["game"] == 0 and moved[edge + 1]["game"] == 1 and moved[edge + 1]["call"] == ["0", "0"]
    clips[edge].opens = clips[edge + 1].opens = None
    clips[edge - 1].opens, clips[edge].opens = True, False  # le dernier du premier jeu commence le deuxième
    moved = read(clips)["points"]
    assert moved[edge - 1]["game"] == moved[edge]["game"] == moved[edge - 2]["game"] + 1


def test_a_missed_first_ball_is_not_a_double_fault():
    clips = match(GAMES)
    truth, at = read(clips), clips[8]
    early = Clip(99, at.start - 14, at.start - 8, None, serves=[Serve(at.start - 13, 3, at.serves[0].side)], fault=True)
    clips.insert(8, early)
    board = read(clips)
    assert [(a["kind"], a["id"]) for a in board["alerts"]] == [("premiere", 99)]
    assert [g["games"] for g in board["games"]] == [g["games"] for g in truth["games"]]
    early.sure = True
    assert "premiere" not in [a["kind"] for a in read(clips)["alerts"]]


def test_an_unknown_winner_is_worked_out():
    clips = match(GAMES)
    truth = read(clips)
    clips[5].winner = None  # la balle de jeu : l'autre équipe sert juste après
    board = read(clips)
    assert board["points"][5]["winner"] == 0 and board["points"][5]["sure_winner"]
    assert [g["games"] for g in board["games"]] == [g["games"] for g in truth["games"]] and not board["alerts"]


def test_what_was_said_by_hand_wins():
    clips = match(["AAAA", "BB"])
    clips[4].score = {"games": [3, 4], "points": [1, 2]}
    clips[5].server = 4
    board = read(clips)
    assert calls(board, [4, 5]) == ["15-30", "15-40"] and board["points"][5]["games"] == [3, 4]
    assert board["points"][5]["server"] == 4 and board["points"][0]["games"] == [0, 0]
    assert read([]) == {"golden": False, "points": {}, "games": [], "sets": [], "alerts": [], "now": None, "cost": 0.0, "used": False}


def test_someone_can_say_that_nothing_is_missing():
    clips = match(GAMES)
    gone = clips.pop(8)
    lost = lambda board: [a["t"] for a in board["alerts"] if a["kind"] == "oublie"]
    service = gone.serves[0].t
    assert lost(read(clips, gone.serves)) == [service]
    # Service lu ou non, plus rien n'est compté à cet endroit : le compte est à expliquer ailleurs.
    assert lost(read(clips)) == [(clips[7].end + clips[8].start) / 2]
    for serves in (gone.serves, []):
        board = read(clips, serves, nothing=[service])
        assert not [t for t in lost(board) if clips[7].end <= t <= clips[8].start] and board["alerts"]
    assert lost(read(clips, gone.serves, nothing=[clips[2].end + 1])) == [service]  # un autre endroit


def test_the_ball_only_hints_at_the_winner():
    clips = match(GAMES)
    for i, clip in enumerate(clips):
        clip.winner, clip.chance = None, 0.8 if "AB".index("".join(GAMES)[i]) == 0 else 0.2
    board = read(clips)
    assert [g["winner"] for g in board["games"]] == [read(match(GAMES))["games"][k]["winner"] for k in range(6)]
    chances = [board["points"][i]["chance"] for i in range(len(clips))]
    assert all((x > 0.5) == (w == "A") for x, w in zip(chances, "".join(GAMES)))
    # Un jeu fini en quatre points : la même équipe les a tous gagnés, et chaque indice sert aux trois autres.
    assert max(chances[-8:-4]) < 0.05 and chances[0] < 0.95


def test_the_last_point_of_a_game_tells_who_won_it():
    clips, last = match(GAMES), 0
    for clip in clips:
        clip.winner = None
    for game in GAMES:  # une seule réponse par jeu
        last += len(game)
        clips[last - 1].winner = "AB".index(game[-1])
    board = read(clips)
    assert [g["games"] for g in board["games"]] == [g["games"] for g in read(match(GAMES))["games"]]
    assert all(board["points"][i]["chance"] < 0.05 for i in range(last - 8, last - 4))  # quatre points, donc tous
    assert 0.4 < board["points"][0]["chance"] < 0.8  # ici, on ne sait pas lesquels
    assert min(g["likely"] for g in board["games"]) > 0.95
    for clip in clips:
        clip.winner = None
    blind = read(clips)["games"]
    assert min(g["likely"] for g in blind) < 0.8 and not any(g["sure"] for g in blind if g["likely"] < 0.95)  # sans réponse, on doute


def test_extracts_nobody_checked_count_too():
    clips = match(GAMES)
    for clip in clips:
        clip.checked = False
    truth = read(match(GAMES))
    extra = Clip(99, clips[8].end + 3, clips[8].end + 6, serves=[Serve(clips[8].end + 4, 2, 0, 0.1)], checked=False, real=0.4)
    board = read([*clips[:9], extra, *clips[9:]])
    assert [g["games"] for g in board["games"]] == [g["games"] for g in truth["games"]]
    assert not board["points"][99]["counts"] and board["points"][99]["real"] < 0.2 < 0.95 < board["points"][8]["real"]
    (alert,) = board["alerts"]
    assert (alert["kind"], alert["id"], alert["sure"]) == ("faux", 99, True) and alert["game"] == 1
    assert alert["settled"] and board["games"][1]["sure"]  # le score du jeu est sûr sans cette réponse : elle n'est pas utile
    for clip in clips:
        clip.winner = None
    assert not any(a["settled"] for a in read([*clips[:9], extra, *clips[9:]])["alerts"])
    for clip, game in zip(clips, "".join(GAMES)):
        clip.winner = "AB".index(game)
    extra.checked = True  # quelqu'un dit que c'en est un : on ne le met plus en doute
    assert ("faux", 99) not in [(a["kind"], a["id"]) for a in read([*clips[:9], extra, *clips[9:]])["alerts"]]


@pytest.mark.parametrize("golden", [False, True])
def test_noted_points_are_counted_and_the_odd_game_is_asked_once(golden):
    """À 40 partout, un point chacun, puis l'autre équipe sert : ce jeu ne tombe pas juste, mais ce qui est noté compte."""
    clips = match(["ABABABAB", "BBBAB", "AAAA", "BBBB"])
    board = read(clips, golden=golden)
    odd = board["games"][0]["odd"]
    assert odd == ({"at": 6, "winner": 0, "golden": True} if golden else {"at": 7, "call": ["40", "40"]})
    assert [(a["kind"], a["id"], a["settled"]) for a in board["alerts"]] == [("jeu", 7, False)]
    # Seul un point joué après la fin du jeu reste douteux ; le doute ne gagne pas les jeux suivants.
    assert [i for i, p in board["points"].items() if not p["sure"]] == ([7] if golden else [])
    assert calls(board, range(6, 13)) == ["40-40", "40-40" if golden else "Av.-40", "0-0", "0-15", "0-30", "0-40", "15-40"]
    assert not board["points"][8]["sure_games"]
    for team in (0, 1):
        said = read([replace(c, ends=team if c.id == 7 else None) for c in clips], golden=golden)  # « qui a gagné ce jeu ? »
        assert said["games"][0]["winner"] == team and said["points"][8]["games"] == [1 - team, team] and said["points"][8]["sure_games"]
        assert said["games"][0]["said"] and all(p["sure"] for p in said["points"].values()) and all(a["settled"] for a in said["alerts"])


def test_the_winner_of_a_set_can_be_told():
    clips = match(["AAAA", "BBBB"] * 4 + ["AAAA", "ABABAB", "BBBB"])  # à 5-4, un jeu qui ne tombe pas juste
    end = sum(len(g) for g in ["AAAA", "BBBB"] * 4 + ["AAAA", "ABABAB"]) - 1
    clips[end].ends = 0
    board = read(clips)
    assert board["sets"] == [[6, 4]] and board["points"][end + 1]["games"] == [0, 0]
