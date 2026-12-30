"""Les mesures des matchs analysés, dans un petit fichier que l'utilisateur peut donner pour améliorer la découpe.

Il ne contient ni image, ni son, ni nom, ni emplacement de fichier, et rien ne l'envoie : il est seulement enregistré.
"""

import io
import json
import zipfile

import numpy as np

from padel import ball
from padel import points as pts
from padel.store import db, folder, get_video

SETTINGS = ("match_start", "sensitivity", "margin_before", "margin_after", "learned", "cut_from", "by_hand", "frames_by", "copy_of", "golden", "tally", "tally_team")


def pack() -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as bundle, db() as c:
        for row in c.execute("SELECT id FROM videos ORDER BY id").fetchall():
            tracks = pts.get_tracks(row["id"])
            if tracks is None:
                continue
            video, home = get_video(c, row["id"]), f"match-{row['id']}"
            # Au centimètre et au pixel près : trois fois plus léger, sans rien changer à la découpe.
            data = io.BytesIO()
            digits = {"t": 3, "box": 0, "pos": 2, "lab": 0, "conf": 2}
            np.savez_compressed(data, **{k: np.round(getattr(tracks, k), d).astype("f4") for k, d in digits.items()})
            bundle.writestr(f"{home}/tracks.npz", data.getvalue(), zipfile.ZIP_STORED)
            if (hits := folder(video["id"]) / "hits.npy").exists():
                bundle.write(hits, f"{home}/hits.npy")
            if path := ball.followed(c, video["id"]):  # instant, x, y, vue ; et tout ce qui pouvait être la balle, avec sa note
                data, held = io.BytesIO(), c.execute("SELECT spots FROM balls WHERE video_id = ? ORDER BY start", [video["id"]])
                np.savez_compressed(data, path=np.array(path, "f4").round(3), spots=np.concatenate([ball.unpack(r["spots"]) for r in held]).T)
                bundle.writestr(f"{home}/ball.npz", data.getvalue(), zipfile.ZIP_STORED)
            proposals = c.execute("SELECT start, end FROM proposals WHERE video_id = ? ORDER BY start", [video["id"]])
            match = {
                **{k: video[k] for k in SETTINGS},
                "duration": video["info"]["duration"],
                "points": pts.load(c, video["id"]),
                "proposals": [list(p) for p in proposals],
                "ball": [list(r) for r in c.execute("SELECT start, end FROM balls WHERE video_id = ? ORDER BY start", [video["id"]])],
                "ball_models": [r[0] for r in c.execute("SELECT DISTINCT model FROM balls WHERE video_id = ? ORDER BY model", [video["id"]])],
                "content": video["content"],
            }
            bundle.writestr(f"{home}/match.json", json.dumps(match))
    return out.getvalue()
