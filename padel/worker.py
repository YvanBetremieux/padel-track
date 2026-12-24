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
from collections import Counter
from pathlib import Path

import numpy as np

from padel import points as pts
from padel.audio import hits
from padel.court import Court
from padel.store import db, folder, get_video
from padel.tracks import Activity, Tracks, follow, unfinished
from padel.video import concat, encode

FPS = 6  # comme padel.detect, dont l'import est lent
STEP, EXTRA = 10, 60  # secondes : un essai se prolonge par tranches, jusqu'à cette limite de chaque côté


class Job:
    def __init__(self, job_id: int):
        with db() as c:
            row = c.execute("SELECT * FROM jobs WHERE id = ?", [job_id]).fetchone()
            self.video = get_video(c, row["video_id"])
        self.id, self.kind, self.params = job_id, row["kind"], json.loads(row["params"])
        self.progress = row["progress"]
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
        from padel.detect import Detector, downloaded

        video_id, p, length = self.video["id"], self.params, self.video["info"]["duration"]
        start, end = p["start"], p["end"]
        court, content = Court.from_dict(self.video["calibration"]["court"]), tuple(self.video["content"])
        if not p.get("commence"):
            self.sort_out(court, start, end)
            p["commence"] = True
            with db() as c:
                c.execute("UPDATE jobs SET params = ? WHERE id = ?", [json.dumps(p), self.id])
        text = "Chargement du modèle"
        if not downloaded(p["model"]):
            text = "Téléchargement du modèle (près de 400 Mo), une seule fois. Interrompu, il repart de zéro"
        self.tell(self.progress, text, force=True)
        detector = Detector(p["model"], court, content)
        self.count, self.scanned, self.elapsed, self.spent = 0, 0.0, 0.0, Counter()

        for span in self.missing(start, end):
            self.scan(detector, *span)
        tracks = self.follow()
        if not p.get("entier"):
            # Un essai s'arrête rarement entre deux points : on le prolonge pour ne pas en couper un.
            low, high = start, end
            first, last = max(self.video["match_start"], start - EXTRA), min(length, end + EXTRA)
            if p.get("suite"):  # le début a déjà été réglé la première fois
                first = start
            while True:
                with db() as c:
                    activity = pts.get_activity(c, video_id, tracks)
                begun, going = unfinished(activity, start, end, self.video["sensitivity"])
                if going and high < last - 0.5:
                    span = high, min(high + STEP, last)
                    high = span[1]
                elif begun and low > first + 0.5:
                    span = max(low - STEP, first), low
                    low = span[0]
                else:
                    break
                self.scan(detector, *span, "Un point est en cours, l'essai continue jusqu'au bout")
                tracks = self.follow()
            start, end = self.trim(tracks, activity, start, end)
            tracks = self.follow()
        tracks.save(folder(video_id) / "tracks.npz")
        with db() as c:
            sound = pts.get_activity(c, video_id, tracks).sound
            late = pts.due(c, sound, 1)
        if late:  # que la découpe profite de toutes les corrections faites jusqu'ici
            self.tell(1, "Apprentissage à partir de tes corrections", force=True)
            pts.teach(sound)
        with db() as c:
            pts.segment(c, video_id, self.video["sensitivity"])
            c.execute("DELETE FROM undo WHERE video_id = ?", [video_id])  # annuler ne doit pas vider l'analyse
        speed, count = self.scanned / self.elapsed if self.count else None, self.count
        seen = np.isfinite(tracks.box[:, :, 0])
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
            "ms_par_image": {k: round(1000 * v / max(count, 1), 1) for k, v in self.spent.items()},
            "proches": round(100 * float(seen[:, :2].all(1).mean()), 1),
            "opposes": round(100 * float(seen[:, 2:].all(1).mean()), 1),
            "les_4": round(100 * float(seen.all(1).mean()), 1),
        }

    def sort_out(self, court: Court, start: float, end: float) -> None:
        """Garde les images déjà analysées de cet intervalle, si le modèle et le terrain n'ont pas changé."""
        video_id = self.video["id"]
        with db() as c:
            made_by = self.video["frames_by"]
            if made_by is None:  # analyse d'une version qui ne le notait pas
                row = c.execute(
                    "SELECT json_extract(result, '$.modele') FROM jobs WHERE video_id = ? AND kind = 'analyse' "
                    "AND status = 'fini' ORDER BY id DESC LIMIT 1", [video_id],
                ).fetchone()  # fmt: skip
                made_by = row and row[0]
            sample = c.execute("SELECT people FROM frames WHERE video_id = ? ORDER BY t LIMIT 300", [video_id])
            people = [p for row in sample for p in json.loads(row["people"])]
            same = made_by == self.params["model"] and bool(people)
            if same:
                box, known = np.array([p["box"] for p in people]), np.array([[p["x"], p["y"]] for p in people])
                feet = court.to_court(np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]])
                same = float(np.median(np.hypot(*(feet - known).T))) < 0.05
            c.execute(
                "DELETE FROM frames WHERE video_id = ? AND (? OR t < ? OR t >= ?)", [video_id, not same, start, end]
            )
            c.execute("UPDATE videos SET frames_by = ? WHERE id = ?", [self.params["model"], video_id])

    def missing(self, start: float, end: float) -> list[tuple[float, float]]:
        """Parties de l'intervalle sans image analysée : tout, la suite, ou ce qu'un arrêt a laissé."""
        with db() as c:
            rows = c.execute(
                "SELECT t FROM frames WHERE video_id = ? AND t >= ? AND t < ? ORDER BY t", [self.video["id"], start, end]
            )
            known = [r["t"] for r in rows]
        if not known:
            return [(start, end)]
        spans = [(start, known[0])] + [(a + 1e-3, b) for a, b in zip(known, [*known[1:], end])]
        return [(a, b) for a, b in spans if b - a > 1]

    def scan(self, detector, start: float, end: float, note: str = "") -> None:
        """Détecte les joueurs sur un intervalle, à partir de la dernière image déjà enregistrée."""
        video_id, batch, done = self.video["id"], [], 0
        with db() as c:
            row = c.execute("SELECT max(t) FROM frames WHERE video_id = ? AND t >= ? AND t < ?", [video_id, start, end])
            last = row.fetchone()[0]
        begin, began = start if last is None else last + 1e-3, time.monotonic()

        def flush() -> None:
            with db() as c:
                c.executemany("INSERT OR REPLACE INTO frames VALUES (?, ?, ?)", batch)
            batch.clear()

        for t, people in detector.run(self.source, begin, end):
            batch.append((video_id, t, json.dumps(people)))
            done += 1
            if len(batch) >= 60:
                flush()
            left = (time.monotonic() - began) * (end - t) / max(t - begin, 1e-6)
            text = f"Recherche des joueurs, encore {duration(left)}" if done > 30 else "Recherche des joueurs"
            self.tell((t - start) / (end - start), note or text)
        flush()
        if done:
            self.count += done
            self.scanned += end - begin
            self.elapsed += time.monotonic() - began
            self.spent.update(detector.spent)

    def follow(self) -> Tracks:
        self.tell(1, "Suivi et découpe en points", force=True)
        with db() as c:
            rows = c.execute("SELECT t, people FROM frames WHERE video_id = ? ORDER BY t", [self.video["id"]])
            frames = [(r["t"], json.loads(r["people"])) for r in rows]
        if not frames:
            raise ValueError("Aucune image lue sur cet intervalle.")
        return follow(frames)

    def trim(self, tracks: Tracks, activity: Activity, start: float, end: float) -> tuple[float, float]:
        """Garde l'intervalle demandé et les points qui le touchent, pas les bouts de points voisins."""
        with db() as c:
            spans, _ = pts.propose(c, self.video, activity, self.video["sensitivity"])
        spans = [(a, b) for a, b in spans if a < end and b > start]
        low = min([start, *(max(a, float(tracks.t[0])) for a, _ in spans)])
        high = max([end, *(min(b, float(tracks.t[-1]) + 1 / FPS) for _, b in spans)])
        with db() as c:
            c.execute("DELETE FROM frames WHERE video_id = ? AND (t < ? OR t > ?)", [self.video["id"], low, high])
        return round(low, 2), round(high, 2)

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
    if sys.argv[1] == "apprendre":
        pts.teach(sound=sys.argv[2] == "1")
    else:
        Job(int(sys.argv[1])).run()
