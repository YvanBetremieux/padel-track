"""Les réponses se voient avant que le logiciel ait répondu : ce qu'on voit doit être ce qu'il fera."""

import json
import random
import shutil
import subprocess

import pytest

from padel import store
from padel import points as pts
from padel.app import STATIC
from tests.test_app import analysed, client, clip  # noqa: F401 : fixtures

LOT = "/api/videos/{}/points/lot"
SHOWN = ("id", "status", "player", "outcome", "forced_by", "first_fault", "winner", "ends")


def quick(rng, ids):
    """Une correction comme les touches en envoient."""
    values = {"player": [1, 2, 3, 4, None], "outcome": [*pts.OUTCOMES, "a_remettre", None], "winner": [0, 1, None], "first_fault": [True, False], "ends": [0, 1, None]}
    key = rng.choice(list(values))
    change = {key: rng.choice(values[key])}
    if key == "outcome" and rng.random() < 0.4:
        change["player"] = rng.randint(1, 4)
    return {"id": rng.choice(ids), "action": rng.choices(["set", "validate", "delete"], [40, 4, 1])[0], **change}


@pytest.mark.skipif(not shutil.which("node"), reason="Node sert seulement à ce test")
def test_the_page_shows_what_will_be_kept(client, clip, tmp_path):  # noqa: F811
    video_id, rng, cases = analysed(client, clip), random.Random(5), []
    show = lambda points: [{k: bool(p[k]) if k == "first_fault" else p[k] for k in SHOWN} for p in points]
    before = client.get(f"/api/videos/{video_id}/points").json()["points"]
    for _ in range(150):
        edit = quick(rng, [p["id"] for p in before])
        if edit["action"] != "set":
            edit = {k: edit[k] for k in ("id", "action")}
        elif rng.random() < 0.3 and (faults := [p for p in before if p["outcome"] == "provoquee" and p["player"]]):
            p = rng.choice(faults)
            edit = {"id": p["id"], "action": "set", "forced_by": rng.choice(pts.opponents(p["player"]))}
        after = client.post(LOT.format(video_id), json={"edits": [edit]}).json()
        assert after["refused"] == [] and after["can_undo"]
        cases.append([before, edit, show(after["points"])])
        before = after["points"]
        if len(before) < 3:
            break
    assert len(cases) > 60 and any(p["forced_by"] for *_, points in cases for p in points)
    shutil.copytree(STATIC, tmp_path / "page")
    (tmp_path / "package.json").write_text('{"type": "module"}')
    (tmp_path / "cases.json").write_text(json.dumps(cases))
    (tmp_path / "run.js").write_text(f"""
        globalThis.addEventListener = () => {{}};
        const {{ edited }} = await import('./page/edits.js'), {{ readFileSync }} = await import('node:fs');
        const show = (points) => points.map((p) => Object.fromEntries({json.dumps(SHOWN)}.map((k) => [k, k === 'first_fault' ? !!p[k] : p[k] ?? null])));
        const wrong = JSON.parse(readFileSync('cases.json')).filter(([before, edit, after]) => JSON.stringify(show(edited(before, edit))) !== JSON.stringify(after));
        console.log(JSON.stringify(wrong.slice(0, 3).map(([, edit]) => edit)), wrong.length);
    """)
    out = subprocess.run(["node", "run.js"], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert out.stdout.strip() == "[] 0", out.stdout + out.stderr


def test_answers_travel_together_and_in_order(client, clip):  # noqa: F811
    """Tapées pendant un envoi, elles partent ensemble au suivant. Une seule refusée n'emporte pas les autres."""
    video_id = analysed(client, clip)
    first, second, third = (p["id"] for p in client.get(f"/api/videos/{video_id}/points").json()["points"][:3])
    edits = [
        {"action": "set", "id": first, "player": 2},
        {"action": "set", "id": first, "outcome": "directe"},
        {"action": "validate", "id": first},
        {"action": "delete", "id": second},
        {"action": "set", "id": second, "player": 1},  # il n'existe plus
        {"action": "set", "id": third, "winner": 1},
    ]
    state = client.post(LOT.format(video_id), json={"edits": edits}).json()
    assert state["refused"] == ["Ce point n'existe plus."]
    noted = {p["id"]: p for p in state["points"]}
    assert (noted[first]["player"], noted[first]["outcome"], noted[first]["status"]) == (2, "directe", "valide")
    assert second not in noted and noted[third]["winner"] == 1
    # Chacune s'annule séparément, la dernière d'abord.
    assert client.post(f"/api/videos/{video_id}/points/undo", json={}).json()["points"][1]["winner"] is None
    assert second in [p["id"] for p in client.post(f"/api/videos/{video_id}/points/undo", json={}).json()["points"]]
    for wrong in ({"edits": []}, {"edits": [{"action": "merge", "id": first}]}, {"edits": [{"action": "set", "id": first, "autre": 1}]}):
        assert client.post(LOT.format(video_id), json=wrong).status_code == 422
    with store.db() as c:
        assert c.execute("SELECT count(*) FROM undo").fetchone()[0] == 3


def test_a_correction_gives_the_same_score_as_starting_over(client, clip):  # noqa: F811
    """Le calcul d'avant est repris jusqu'au point corrigé : le score doit être le même qu'en repartant de zéro."""
    from padel import flight, score

    video_id, rng = analysed(client, clip), random.Random(1)
    with store.db() as c:
        for _ in range(25):
            ids = [p["id"] for p in pts.played(c, video_id, "propose", "valide")]
            edit = quick(rng, ids)
            pts.edit(c, video_id, "set", {k: v for k, v in edit.items() if k != "action"})
            reused = pts.scoreboard(c, video_id)
            score._last.clear(), flight._read.clear()
            assert pts.scoreboard(c, video_id) == reused
