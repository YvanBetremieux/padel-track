"""Exécute une tâche de fond dans son propre processus : `python -m padel.worker <numéro>`.

Un arrêt brutal ne perd rien : la tâche repart de la dernière image enregistrée.
"""

import json
import os
import re
import shutil
import signal
import sys
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np

from padel import points as pts
from padel.audio import hits
from padel.court import Court
from padel.store import db, folder, get_video
from padel.tracks import follow
from padel.video import concat, encode


class Job:
    def __init__(self, job_id: int):
        with db() as c:
            row = c.execute("SELECT * FROM jobs WHERE id = ?", [job_id]).fetchone()
            self.video = get_video(c, row["video_id"])
        self.id, self.kind, self.params = job_id, row["kind"], json.loads(row["params"])
        self.source, self.told = Path(self.video["path"]), 0.0

    def tell(self, progress: float, message: str, force: bool = False) -> None:
        if force or time.monotonic() - self.told > 0.5:
            self.told = time.monotonic()
            with db() as c:
                c.execute(
                    "UPDATE jobs SET progress = ?, message = ? WHERE id = ?",
                    [min(max(progress, 0), 1), message, self.id],
                )

    def run(self) -> None:
        if not self.source.exists():
            raise FileNotFoundError(f"Le fichier vidéo a été déplacé ou supprimé : {self.source}")
        result = {"import": self.prepare, "analyse": self.analyse, "export": self.export}[self.kind]()
        with db() as c:
            c.execute(
                "UPDATE jobs SET status = 'fini', progress = 1, message = '', result = ? WHERE id = ?",
                [json.dumps(result), self.id],
            )

    def prepare(self) -> dict:
        """Version légère pour la lecture, et repérage des frappes dans le son."""
        home, info = folder(self.video["id"]), self.video["info"]
        began = time.monotonic()
        if not (home / "lecture.mp4").exists():
            encode(
                self.source,
                home / "lecture.mp4",
                tuple(self.video["content"]),
                width=1280,
                megabits=round(min(4.0, max(1.2, info["megabits"])), 1),
                on_time=lambda t: self.tell(0.95 * t / info["duration"], "Création de la version légère"),
            )
        if info["has_audio"]:
            self.tell(0.95, "Repérage des frappes dans le son", force=True)
            np.save(home / "hits.npy", hits(self.source))
        return {"secondes": round(time.monotonic() - began, 1)}

    def analyse(self) -> dict:
        """Détecte les joueurs image par image, puis fait le suivi et la découpe en points."""
        from padel.detect import Detector

        video_id, p = self.video["id"], self.params
        start, end = p["start"], p["end"]
        with db() as c:
            if not p.get("commence"):
                c.execute("DELETE FROM frames WHERE video_id = ?", [video_id])
                p["commence"] = True
                c.execute("UPDATE jobs SET params = ? WHERE id = ?", [json.dumps(p), self.id])
            last = c.execute("SELECT max(t) FROM frames WHERE video_id = ?", [video_id]).fetchone()[0]
        begin = start if last is None else last + 1e-3
        self.tell((begin - start) / (end - start), "Chargement du modèle (téléchargé la première fois)", force=True)
        court, content = Court.from_dict(self.video["calibration"]["court"]), tuple(self.video["content"])
        detector = Detector(p["model"], court, content)

        began, count, batch = time.monotonic(), 0, []

        def flush() -> None:
            with db() as c:
                c.executemany("INSERT OR REPLACE INTO frames VALUES (?, ?, ?)", batch)
            batch.clear()

        for t, people in detector.run(self.source, begin, end):
            batch.append((video_id, t, json.dumps(people)))
            count += 1
            if len(batch) >= 60:
                flush()
            left = (time.monotonic() - began) * (end - t) / max(t - begin, 1e-6)
            self.tell((t - start) / (end - start), f"Recherche des joueurs, encore {duration(left)}" if count > 30 else
                      "Recherche des joueurs")  # fmt: skip
        flush()
        elapsed = time.monotonic() - began

        self.tell(1, "Suivi et découpe en points", force=True)
        with db() as c:
            rows = c.execute("SELECT t, people FROM frames WHERE video_id = ? ORDER BY t", [video_id])
            frames = [(r["t"], json.loads(r["people"])) for r in rows]
        if not frames:
            raise ValueError("Aucune image lue sur cet intervalle.")
        tracks = follow(frames)
        tracks.save(folder(video_id) / "tracks.npz")
        with db() as c:
            pts.segment(c, video_id, self.video["sensitivity"])
            c.execute("DELETE FROM undo WHERE video_id = ?", [video_id])  # annuler ne doit pas vider l'analyse
        seen = np.isfinite(tracks.box[:, :, 0])
        speed = (end - begin) / elapsed if count else None
        return {
            "debut": start,
            "fin": end,
            "entier": p.get("entier", False),
            "modele": p["model"],
            "calcul": detector.device,
            "note": detector.note,
            "images": count,
            "vitesse": round(speed, 2) if speed else None,
            "match_entier_s": round((self.video["info"]["duration"] - self.video["match_start"]) / speed) if speed else None,
            "ms_par_image": {k: round(1000 * v / max(count, 1), 1) for k, v in detector.spent.items()},
            "proches": round(100 * float(seen[:, :2].all(1).mean()), 1),
            "opposes": round(100 * float(seen[:, 2:].all(1).mean()), 1),
            "les_4": round(100 * float(seen.all(1).mean()), 1),
        }

    def export(self) -> dict:
        """Match sans les pauses, ou clips par joueur avec un montage chacun."""
        video, p = self.video, self.params
        with db() as c:
            points = pts.played(c, video["id"], "valide", *([] if p["valides"] else ["propose"]))
        home = folder(video["id"]) / "export"
        groups: dict[str, list[tuple[dict, str]]] = {}
        if p["quoi"] == "match":
            groups["match sans les pauses"] = [(q, "") for q in points]
        else:
            for n in p["joueurs"]:
                chosen = [q for q in points if q["player"] == n and q["outcome"] in p["issues"]]
                if chosen:
                    groups[f"{n}-{slug(video['players'][n - 1]) or 'joueur'}"] = [(q, q["outcome"]) for q in chosen]
        total = sum(len(g) for g in groups.values())
        if not total:
            raise ValueError("Aucun point ne correspond à ce choix.")
        done, files = 0, []
        for name, chosen in groups.items():
            target = home / name
            shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True)
            clips = []
            for rank, (q, outcome) in enumerate(chosen, 1):
                self.tell(done / total, f"Clip {done + 1} sur {total}")
                clip = target / "_".join(filter(None, [f"{rank:03d}", outcome, stamp(q["start"])]))
                clip = clip.with_name(clip.name + ".mp4")
                encode(self.source, clip, tuple(video["content"]), start=q["start"], duration=q["end"] - q["start"],
                       megabits=round(min(20.0, max(3.0, 1.4 * video["info"]["megabits"])), 1))  # fmt: skip
                clips.append(clip)
                done += 1
            montage = home / f"{name}.mp4"
            concat(clips, montage)
            files.append(montage.name)
            if p["quoi"] == "match":
                shutil.rmtree(target)
        return {"dossier": str(home), "fichiers": files, "clips": total}


def slug(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "-", plain).strip("-")


def stamp(t: float) -> str:
    return f"{int(t // 3600)}h{int(t % 3600 // 60):02d}m{int(t % 60):02d}s"


def duration(seconds: float) -> str:
    minutes = round(seconds / 60)
    if seconds < 60:
        return "moins d'une minute"
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60:02d}"


def stop_with_parent() -> None:
    """Si le logiciel disparaît (fenêtre fermée d'un coup), la tâche s'arrête avec ffmpeg et reprendra plus tard."""
    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            time.sleep(1)
        os.killpg(os.getpgrp(), signal.SIGTERM)

    if os.getpgrp() == os.getpid():
        threading.Thread(target=watch, daemon=True).start()


if __name__ == "__main__":
    stop_with_parent()
    Job(int(sys.argv[1])).run()
