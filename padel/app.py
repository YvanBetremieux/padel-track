"""Serveur local : la page web et son API. N'écoute que sur cette machine."""

import csv
import io
import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field, model_validator

from padel import ball, flight
from padel import points as pts
from padel.court import EXACT, LANDMARKS, MIN_POINTS, fit, suspect
from padel.learn import MINIMUM
from padel.measures import pack
from padel.store import add_job, db, folder, get_video, setup
from padel.tracks import RATE, players_of
from padel.video import content_box, frame_at, inspect

STATIC = Path(__file__).parent / "static"


class Runner:
    """Lance les tâches une par une, chacune dans son processus."""

    def __init__(self) -> None:
        self.wake, self.stopping = threading.Event(), False
        self.process: subprocess.Popen | None = None
        self.job_id: int | None = None

    def start(self) -> None:
        with db() as c:
            # Logiciel fermé ou Mac éteint pendant une tâche : elle reprend là où elle en était.
            c.execute("UPDATE jobs SET status = 'attente' WHERE status = 'en cours'")
        self.stopping = False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopping = True
        self.wake.set()
        self._kill()
        self.thread.join(timeout=10)

    def _kill(self) -> None:
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)  # le groupe entier : ffmpeg aussi
            self.process.wait(timeout=10)

    def pause(self, job_id: int) -> None:
        with db() as c:
            c.execute("UPDATE jobs SET status = 'pause' WHERE id = ? AND status IN ('attente', 'en cours')", [job_id])
        if self.job_id == job_id:
            self._kill()

    def _loop(self) -> None:
        while not self.stopping:
            with db() as c:
                # La balle passe après tout le reste : c'est long, et personne ne l'attend.
                row = c.execute("SELECT id FROM jobs WHERE status = 'attente' ORDER BY kind = 'balle', id LIMIT 1").fetchone()
                if row:
                    c.execute("UPDATE jobs SET status = 'en cours' WHERE id = ?", [row["id"]])
            if row is None:
                self.wake.wait(timeout=2)
                self.wake.clear()
                continue
            self._run(row["id"])

    def _run(self, job_id: int) -> None:
        self.job_id = job_id
        self.process = subprocess.Popen(
            [sys.executable, "-m", "padel.worker", str(job_id)],
            cwd=Path(__file__).resolve().parent.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors="replace", start_new_session=True,
        )  # fmt: skip
        if sys.platform == "darwin":  # empêche la mise en veille tant que la tâche tourne
            subprocess.Popen(["caffeinate", "-i", "-w", str(self.process.pid)])
        lines = []
        for line in self.process.stdout:
            print(f"[tâche {job_id}] {line}", end="", flush=True)
            lines = [*lines[-60:], line.strip()]
        code = self.process.wait()
        self.job_id = None
        if not code:
            with db(alone=True) as c:
                job = c.execute("SELECT video_id, kind FROM jobs WHERE id = ?", [job_id]).fetchone()
                keep_ahead(c, job["video_id"])
                if job["kind"] == "analyse":
                    then_the_ball(c, job["video_id"])
        if code and not self.stopping:
            error = next((x for x in reversed(lines) if x), f"arrêt inattendu ({code})")
            with db() as c:
                c.execute(
                    "UPDATE jobs SET status = 'erreur', message = ? WHERE id = ? AND status = 'en cours'",
                    [error[:500], job_id],
                )


RETRY = 5  # points validés entre deux apprentissages


class Teacher:
    """Réapprend la découpe dans un autre processus, pour que la page reste fluide."""

    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.tried = None

    @property
    def busy(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def look(self, c, sound: bool) -> None:
        now = (sound, pts.checked(c))
        if not self.busy and now != self.tried and pts.due(c, sound, RETRY):
            self.tried = now  # en cas d'échec, attendre d'autres points plutôt que d'insister
            self.process = subprocess.Popen(
                [sys.executable, "-m", "padel.worker", "apprendre", str(int(sound))],
                cwd=Path(__file__).resolve().parent.parent,
            )


runner, teacher = Runner(), Teacher()


@asynccontextmanager
async def lifespan(_: FastAPI):
    if setup():  # nouvelle méthode de découpe : les points non vérifiés en profitent tout de suite
        with db() as c:
            for row in c.execute("SELECT id FROM videos").fetchall():
                if pts.get_tracks(row["id"]) is not None:
                    pts.segment(c, row["id"], 0)  # le curseur compensait les défauts de l'ancienne : au milieu
    with db(alone=True) as c:
        for row in c.execute("SELECT id FROM videos").fetchall():
            pts.settle_sides(c, row["id"])
            pts.settle_names(c, row["id"])
    with db(alone=True) as c:  # ce qui avait été commencé, sans finir les copies, et ce qu'un ancien réseau avait suivi
        begun = "SELECT DISTINCT id FROM videos JOIN balls ON video_id = id WHERE copy_of IS NULL OR model < ?"
        for video_id in {*(row["id"] for row in c.execute(begun, [ball.MODEL])), *flight.retry(c)}:
            then_the_ball(c, video_id)
        for row in c.execute("SELECT id, path FROM videos WHERE tally IS NULL AND id NOT IN (SELECT video_id FROM jobs WHERE kind = 'tableau')").fetchall():
            if Path(row["path"]).exists():
                add_job(c, row["id"], "tableau")
    runner.start()
    yield
    runner.stop()


app = FastAPI(title="Padel Track", lifespan=lifespan, docs_url=None, redoc_url=None)


@app.middleware("http")
async def local_only(request: Request, call_next):
    """Refuse les requêtes qu'un autre site ouvert dans le navigateur tenterait d'envoyer ici."""
    host = request.headers.get("host", "")
    origin = request.headers.get("origin")
    if host.rsplit(":", 1)[0] not in ("127.0.0.1", "localhost") or origin not in (None, f"http://{host}"):
        return JSONResponse({"detail": "Accès local uniquement."}, 403)
    response = await call_next(request)
    if not request.url.path.endswith("/lecture.mp4"):
        response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(pts.BadEdit)
async def bad_edit(_: Request, error: pts.BadEdit):
    return JSONResponse({"detail": str(error)}, 400)


def find(c, video_id: int) -> dict:
    video = get_video(c, video_id)
    if video is None:
        raise HTTPException(404, "Vidéo inconnue.")
    return video


def job_dict(row) -> dict:
    job = {**dict(row), "params": json.loads(row["params"])}
    job["result"] = json.loads(row["result"]) if row["result"] else None
    return job


def describe(c, video_id: int) -> dict:
    video = find(c, video_id)
    jobs = c.execute("SELECT * FROM jobs WHERE video_id = ? ORDER BY id DESC LIMIT 20", [video_id])
    statuses = [p["status"] for p in pts.played(c, video_id)]
    return {
        **video,
        "ready": (folder(video_id) / "lecture.mp4").exists(),
        "analysed": (folder(video_id) / "tracks.npz").exists(),
        "has_hits": (folder(video_id) / "hits.npy").exists(),
        "jobs": [job_dict(r) for r in jobs],
        "points": {s: statuses.count(s) for s in ("propose", "valide")},
    }


# --- Vidéos -----------------------------------------------------------------------------------------


class NewVideo(BaseModel):
    path: str


@app.get("/api/videos")
def list_videos():
    with db() as c:
        return [describe(c, r["id"]) for r in c.execute("SELECT id FROM videos ORDER BY id DESC").fetchall()]


@app.post("/api/pick")
def pick():
    """Fenêtre de choix de fichier du Mac : la vidéo est lue sur place, jamais copiée."""
    if sys.platform != "darwin":
        raise HTTPException(501, "Colle le chemin du fichier.")
    script = ["try", "tell me to activate", "end try",
              'POSIX path of (choose file with prompt "Choisis la vidéo du match" of type {"public.movie"})']  # fmt: skip
    done = subprocess.run(["osascript", *(x for line in script for x in ("-e", line))], capture_output=True, text=True)
    if done.returncode and "-128" not in done.stderr:  # -128 : annulé par l'utilisateur
        raise HTTPException(500, "Impossible d'ouvrir la fenêtre de choix. Colle le chemin du fichier.")
    return {"path": done.stdout.strip() or None}


@app.post("/api/videos")
def add_video(body: NewVideo):
    path = Path(body.path.strip().strip("'\"").replace("\\ ", " ")).expanduser()
    try:
        found = path.is_file()
        if found:
            path.open("rb").close()
    except PermissionError:
        raise HTTPException(
            403, "macOS bloque l'accès à ce dossier. Autorise le Terminal dans Réglages Système > Confidentialité "
            "et sécurité > Fichiers et dossiers, ou déplace la vidéo dans le dossier du logiciel.") from None  # fmt: skip
    if not found:
        raise HTTPException(400, f"Fichier introuvable : {path}")
    path = path.resolve()
    with db() as c:
        known = c.execute("SELECT id FROM videos WHERE path = ? ORDER BY copy_of IS NOT NULL, id", [str(path)]).fetchone()
        if known:
            return describe(c, known["id"])
    try:
        info = inspect(path)
        content = content_box(path, info["duration"])
    except (OSError, ValueError) as error:
        raise HTTPException(400, f"Vidéo illisible : {error}") from None
    with db() as c:
        # Les marges choisies pour le match d'avant valent aussi pour celui-ci.
        last = c.execute("SELECT margin_before, margin_after FROM videos ORDER BY id DESC LIMIT 1").fetchone()
        video_id = c.execute(
            "INSERT INTO videos (name, path, info, content, margin_before, margin_after) VALUES (?, ?, ?, ?, ?, ?)",
            [path.stem, str(path), json.dumps(info), json.dumps(content), *(last or (None, None))],
        ).lastrowid
        add_job(c, video_id, "import")
        add_job(c, video_id, "tableau")
        result = describe(c, video_id)
    runner.wake.set()
    return result


@app.post("/api/videos/{video_id}/recommencer")
def start_over(video_id: int):
    """Le même match à part, sans les corrections : la découpe repart de zéro, l'original n'est pas touché."""
    with db(alone=True) as c:
        video, home = find(c, video_id), folder(video_id)
        if not (home / "lecture.mp4").exists() or not (home / "tracks.npz").exists():
            raise HTTPException(400, "Analyse d'abord ce match.")
        names = {r["name"] for r in c.execute("SELECT name FROM videos")}
        plain = re.sub(r" \(essai \d+\)$", "", video["name"])
        name = next(n for k in itertools.count(2) if (n := f"{plain} (essai {k})") not in names)
        kept = "path, info, content, calibration, players, match_start, margin_before, margin_after, frames_by, golden, camera, tally, tally_team"
        copy = c.execute(
            f"INSERT INTO videos (name, copy_of, {kept}) SELECT ?, coalesce(copy_of, id), {kept} FROM videos WHERE id = ?",
            [name, video_id],
        ).lastrowid
        c.execute("INSERT INTO frames SELECT ?, t, people FROM frames WHERE video_id = ?", [copy, video_id])
        c.execute("INSERT INTO balls SELECT ?, start, end, path, flights, model, spots FROM balls WHERE video_id = ?", [copy, video_id])
        for file in ("tracks.npz", "hits.npy"):
            if (home / file).exists():
                shutil.copyfile(home / file, folder(copy) / file)
        try:
            os.link(home / "lecture.mp4", folder(copy) / "lecture.mp4")  # un fichier, deux noms : aucune place en plus
        except OSError:
            shutil.copyfile(home / "lecture.mp4", folder(copy) / "lecture.mp4")
        pts.segment(c, copy, 0)
        return describe(c, copy)


@app.get("/api/videos/{video_id}")
def read_video(video_id: int):
    with db() as c:
        return describe(c, video_id)


@app.delete("/api/videos/{video_id}")
def delete_video(video_id: int):
    """Oublie la vidéo et ses résultats. Le fichier d'origine n'est pas touché."""
    with db() as c:
        find(c, video_id)
        running = [r["id"] for r in c.execute("SELECT id FROM jobs WHERE video_id = ?", [video_id])]
    for job_id in running:
        runner.pause(job_id)
    with db() as c:
        c.execute("DELETE FROM videos WHERE id = ?", [video_id])
    shutil.rmtree(folder(video_id), ignore_errors=True)
    return {}


@app.get("/api/videos/{video_id}/lecture.mp4")
def play(video_id: int):
    path = folder(video_id) / "lecture.mp4"
    if not path.exists():
        raise HTTPException(404, "La version légère n'est pas encore prête.")
    return FileResponse(path, media_type="video/mp4")


def jpeg(image: np.ndarray) -> Response:
    out = io.BytesIO()
    Image.fromarray(image).save(out, "JPEG", quality=90)
    return Response(out.getvalue(), media_type="image/jpeg")


@app.get("/api/videos/{video_id}/image.jpg")
def still(video_id: int, t: float = 0):
    with db() as c:
        video = find(c, video_id)
    try:
        return jpeg(frame_at(Path(video["path"]), min(t, max(0, video["info"]["duration"] - 1))))
    except (OSError, ValueError) as error:
        raise HTTPException(404, f"Image illisible : {error}") from None


# --- Terrain ----------------------------------------------------------------------------------------


class Clicks(BaseModel):
    points: dict[str, tuple[float, float]]
    save: bool = False


@app.get("/api/reperes")
def landmarks():
    points = {k: {"name": n, "hint": hint, "x": x, "y": y} for k, (n, hint, x, y) in LANDMARKS.items()}
    return {"minimum": MIN_POINTS, "points": points}


@app.post("/api/videos/{video_id}/terrain")
def calibrate(video_id: int, body: Clicks):
    with db() as c:
        video = find(c, video_id)
        if unknown := set(body.points) - set(LANDMARKS):
            raise HTTPException(400, f"Repère inconnu : {unknown.pop()}")
        try:
            court, errors = fit(body.points, tuple(video["content"]))
            wrong = suspect(body.points, tuple(video["content"]), errors)
        except (ValueError, np.linalg.LinAlgError) as error:
            raise HTTPException(400, str(error)) from None
        result = {"points": body.points, "court": court.to_dict(), "errors": errors, "suspect": wrong, "lines": court.lines()}
        if body.save:
            c.execute("UPDATE videos SET calibration = ? WHERE id = ?", [json.dumps(result), video_id])
    return result


@app.get("/api/videos/{video_id}/terrain/precedent")
def previous_court(video_id: int):
    """Repères de la dernière vidéo calibrée au même format : la caméra est souvent la même."""
    with db() as c:
        info = find(c, video_id)["info"]
        for row in c.execute("SELECT id FROM videos WHERE calibration IS NOT NULL AND id != ? ORDER BY id DESC", [video_id]):
            other = get_video(c, row["id"])
            if (other["info"]["width"], other["info"]["height"]) == (info["width"], info["height"]):
                points = {k: p for k, p in other["calibration"]["points"].items() if k in LANDMARKS}
                if len(EXACT.keys() & points) >= MIN_POINTS:
                    return {"name": other["name"], "points": points}
    return None


class MatchStart(BaseModel):
    t: float = Field(ge=0)


@app.post("/api/videos/{video_id}/debut")
def set_match_start(video_id: int, body: MatchStart):
    """Début du match : l'échauffement qui précède n'est ni analysé, ni découpé, ni exporté. 0 pour l'effacer."""
    with db(alone=True) as c:
        video = find(c, video_id)
        if body.t > video["info"]["duration"] - 5:
            raise HTTPException(400, "Le match ne peut pas commencer à la toute fin de la vidéo.")
        c.execute("UPDATE videos SET match_start = ? WHERE id = ?", [round(body.t, 2), video_id])
        if pts.get_tracks(video_id) is not None:
            pts.segment(c, video_id, video["sensitivity"])
            then_the_ball(c, video_id)
        return describe(c, video_id)


# --- Analyse et tâches ------------------------------------------------------------------------------


class Analysis(BaseModel):
    model: str = Field("nano", pattern="^(nano|small)$")
    start: float = Field(0, ge=0)
    duration: float | None = Field(None, gt=0)
    points: int | None = Field(None, ge=1, le=1000)  # continuer l'analyse précédente jusqu'à ce nombre de points de plus
    ahead: bool = False  # ensuite, garder toujours ce nombre de points d'avance


def last_analysis(c, video_id: int) -> dict | None:
    return next((j["result"] for j in describe(c, video_id)["jobs"] if j["kind"] == "analyse" and j["status"] == "fini"), None)


SEARCH = "kind = 'analyse' AND json_extract(params, '$.points') IS NOT NULL"  # recherche des points suivants


def forget(c, video_id: int, which: str = "kind = 'analyse'") -> None:
    """Abandonne une analyse arrêtée. Les points qu'elle a déjà donnés restent, et la suivante repart de là."""
    stopped = f"video_id = ? AND {which} AND status IN ('pause', 'erreur')"
    c.execute(f"UPDATE jobs SET status = 'fini', message = '' WHERE {stopped} AND result IS NOT NULL", [video_id])
    c.execute(f"DELETE FROM jobs WHERE {stopped}", [video_id])


def search_next(c, video_id: int, last: dict, points: int) -> None:
    params = {"model": last["modele"], "start": last["debut"], "end": last["fin"], "points": points}
    add_job(c, video_id, "analyse", params)
    runner.wake.set()


def keep_ahead(c, video_id: int) -> None:
    """Cherche la suite dès qu'il reste moins de points à valider que l'avance demandée."""
    video, last = find(c, video_id), last_analysis(c, video_id)
    if not video["ahead"] or video["by_hand"] or last is None or video["info"]["duration"] - last["fin"] < 1:
        return
    todo = len(pts.played(c, video_id, "propose"))
    busy = c.execute("SELECT 1 FROM jobs WHERE video_id = ? AND kind = 'analyse' AND status != 'fini'", [video_id]).fetchone()
    if todo < video["ahead"] and not busy:
        search_next(c, video_id, last, video["ahead"])


class Ahead(BaseModel):
    points: int = Field(ge=0, le=100)  # 0 : rien d'automatique


@app.post("/api/videos/{video_id}/avance")
def set_ahead(video_id: int, body: Ahead):
    with db(alone=True) as c:
        find(c, video_id)
        c.execute("UPDATE videos SET ahead = ? WHERE id = ?", [body.points, video_id])
        keep_ahead(c, video_id)
        return describe(c, video_id)


class ByHand(BaseModel):
    on: bool


@app.post("/api/videos/{video_id}/main")
def cut_by_hand(video_id: int, body: ByHand):
    """Découpe à la main : le logiciel n'ajoute plus de points et retire ceux que personne n'a vérifiés.

    Rien n'est perdu : le retour à la découpe automatique les recalcule.
    """
    with db() as c:
        find(c, video_id)
        searches = [r["id"] for r in c.execute(f"SELECT id FROM jobs WHERE video_id = ? AND {SEARCH}", [video_id])]
    for job_id in searches if body.on else []:
        runner.pause(job_id)
    with db(alone=True) as c:
        c.execute("UPDATE videos SET by_hand = ?, ahead = 0 WHERE id = ?", [body.on, video_id])
        if body.on:
            forget(c, video_id, SEARCH)
            pts.withdraw(c, video_id)
        elif pts.get_tracks(video_id) is not None:
            pts.segment(c, video_id, find(c, video_id)["sensitivity"])
        return describe(c, video_id)


@app.post("/api/videos/{video_id}/analyse")
def analyse(video_id: int, body: Analysis):
    with db() as c:
        video = find(c, video_id)
        if not video["calibration"]:
            raise HTTPException(400, "Place d'abord les repères du terrain.")
        busy = "SELECT 1 FROM jobs WHERE video_id = ? AND kind = 'analyse' AND status IN ('attente', 'en cours')"
        if c.execute(busy, [video_id]).fetchone():
            raise HTTPException(409, "Une analyse est déjà en cours.")
        length = video["info"]["duration"]
        start = min(max(body.start, video["match_start"]), max(0, length - 5))
        end = min(length, start + body.duration) if body.duration else length
        params = {"model": body.model, "start": start, "end": end, "entier": body.duration is None}
        forget(c, video_id)  # une analyse en pause serait mélangée à la nouvelle
        if body.points:
            last = last_analysis(c, video_id)
            if video["by_hand"]:
                raise HTTPException(400, "Ce match est découpé à la main.")
            if last is None:
                raise HTTPException(400, "Lance d'abord un essai.")
            if length - last["fin"] < 1:
                raise HTTPException(400, "L'analyse va déjà jusqu'à la fin de la vidéo.")
            c.execute("UPDATE videos SET ahead = ? WHERE id = ?", [min(body.points, 100) * body.ahead, video_id])
            search_next(c, video_id, last, body.points)
        else:
            add_job(c, video_id, "analyse", params)
        result = describe(c, video_id)
    runner.wake.set()
    return result


@app.post("/api/taches/{job_id}/{action}")
def control(job_id: int, action: str):
    if action == "pause":
        runner.pause(job_id)
    elif action == "reprendre":
        with db() as c:
            c.execute("UPDATE jobs SET status = 'attente', message = '' WHERE id = ? AND status IN ('pause', 'erreur')", [job_id])
        runner.wake.set()
    elif action == "oublier":
        with db(alone=True) as c:
            row = c.execute("SELECT video_id, kind FROM jobs WHERE id = ?", [job_id]).fetchone()
            if row and row["kind"] == "analyse":
                c.execute("UPDATE videos SET ahead = 0 WHERE id = ?", [row["video_id"]])  # sinon elle repartirait
                forget(c, row["video_id"])
            else:
                if row and row["kind"] == "balle":
                    c.execute("UPDATE videos SET ball = 0 WHERE id = ?", [row["video_id"]])  # elle non plus
                elif row and row["kind"] == "tableau":
                    c.execute("UPDATE videos SET tally = '[]' WHERE id = ?", [row["video_id"]])
                c.execute("DELETE FROM jobs WHERE id = ? AND status IN ('pause', 'erreur')", [job_id])
    else:
        raise HTTPException(404)
    return {}


@app.get("/api/videos/{video_id}/joueurs")
def positions(video_id: int, start: float, end: float):
    """Boîtes (pixels) et positions (mètres) des 4 joueurs, avec leur numéro."""
    tracks = pts.get_tracks(video_id)
    if tracks is None:
        return []
    with db() as c:
        points = pts.played(c, video_id, "propose", "valide")
    default = {"near_team": 1, "near_swap": 0, "far_swap": 0}
    a, b = np.searchsorted(tracks.t, [start, min(end, start + 120)])
    out = []
    for i in range(a, b):
        t = float(tracks.t[i])
        # Entre deux points, on garde l'identité du point précédent.
        point = next((p for p in reversed(points) if p["start"] <= t), points[0] if points else default)
        who = players_of(point)
        out.append({"t": round(t, 3), "players": {
            who[s]: {"box": tracks.box[i, s].round(1).tolist(), "pos": tracks.pos[i, s].round(2).tolist()}
            for s in range(4) if np.isfinite(tracks.box[i, s, 0])
        }})  # fmt: skip
    return out


def then_the_ball(c, video_id: int) -> None:
    """Dès qu'une partie du match est analysée, la balle y est suivie toute seule, sauf si quelqu'un l'a abandonnée."""
    video = find(c, video_id)
    if not video["ball"] or c.execute(
        "SELECT 1 FROM jobs WHERE video_id = ? AND kind = 'balle' AND status != 'fini'", [video_id]
    ).fetchone():
        return
    follow = any(ball.todo(c, video, pts.played(c, video_id, "propose", "valide"), pts.seen(c, video_id)))
    if follow or (pts.get_tracks(video_id) is not None and flight.waiting(c, video_id)):
        c.execute("DELETE FROM jobs WHERE video_id = ? AND kind = 'balle'", [video_id])  # seule la dernière sert
        add_job(c, video_id, "balle")
        runner.wake.set()


@app.post("/api/videos/{video_id}/balle")
def follow_ball(video_id: int):
    """Cherche la balle partout où ce n'est pas encore fait."""
    with db(alone=True) as c:
        find(c, video_id)
        c.execute("UPDATE videos SET ball = 1 WHERE id = ?", [video_id])
        then_the_ball(c, video_id)
        return describe(c, video_id)


@app.get("/api/videos/{video_id}/balle")
def ball_path(video_id: int, start: float, end: float):
    with db() as c:
        return ball.followed(c, video_id, start, min(end, start + 120))


@app.get("/api/videos/{video_id}/rythme")
def rhythm(video_id: int):
    """Vitesse moyenne des joueurs et frappes : de quoi voir une pause à l'intérieur d'un point."""
    with db() as c:
        find(c, video_id)
        tracks = pts.get_tracks(video_id)
        a = pts.get_activity(c, video_id, tracks) if tracks is not None else None
        seen = ball.runs(ball.followed(c, video_id))
    if a is None or not len(a.grid):
        return {"start": 0, "step": 1 / RATE, "pace": [], "hits": [], "ball": seen}
    return {
        "ball": seen,
        "start": round(float(a.grid[0]), 3),
        "step": 1 / RATE,
        "pace": a.pace.round(2).tolist(),
        "hits": a.hits.round(2).tolist() if a.sound else [],
    }


# --- Points, joueurs, stats -------------------------------------------------------------------------


def review(c, video_id: int) -> dict:
    video, tracks = find(c, video_id), pts.get_tracks(video_id)
    sound = tracks is not None and pts.get_activity(c, video_id, tracks).sound
    before, after = pts.around(video, sound)
    teacher.look(c, sound)
    known = pts.learned(c, sound)
    points = pts.played(c, video_id, "propose", "valide")
    spans, rest = ball.todo(c, video, points, pts.seen(c, video_id))
    score, (weights, faults) = pts.scoreboard(c, video_id), pts.faults(c)
    for i, players in pts.culprits(c, video_id, points, weights).items():
        score["points"][i]["faults"] = players
    return {
        "points": points,
        "ball": {  # points, et secondes de vidéo, à lire ; et si c'est pour remplacer ce qu'un ancien réseau avait vu
            "left": len(spans), "seconds": round(ball.length(spans, rest), 1),
            "again": c.execute("SELECT 1 FROM balls WHERE video_id = ? AND model < ?", [video_id, ball.MODEL]).fetchone() is not None,
        },
        "aside": pts.aside(c, video_id),
        "can_undo": c.execute("SELECT 1 FROM undo WHERE video_id = ? LIMIT 1", [video_id]).fetchone() is not None,
        "quality": pts.quality(c, video_id),
        "score": score,
        "faults": faults,  # fautes notées : données au bon joueur, à l'autre
        "winners": [sum(n) for n in zip(*pts.reliable(c).values())],  # d'après la balle seule : justes, faux
        "sensitivity": video["sensitivity"],
        "margins": {"before": before, "after": after, "sound": sound},
        "learning": {
            "checked": pts.checked(c),
            "minimum": MINIMUM,
            "busy": teacher.busy,
            "points": known["points"],
            "next": max(1, known["seen"] + RETRY - pts.checked(c)),  # points à valider avant le prochain essai
            "before": known["before"],
            "after": known["after"],
            "ready": bool(known["model"] or known["sieve"]),
            "sorts": known["sieve"] and {k: known[k] for k in ("extra", "removed", "lost")},
            "on": bool(video["learned"]),
            "used": video["cut_from"],
        },
    }


@app.get("/api/videos/{video_id}/points")
def read_points(video_id: int):
    with db() as c:
        return review(c, video_id)


class Score(BaseModel):
    """Score avant un point. `points` : 0 à 3 pour 0, 15, 30, 40, et 4 pour l'avantage ; au jeu décisif, tels quels."""

    games: tuple[int, int]
    points: tuple[int, int]

    @model_validator(mode="after")
    def possible(self):
        (x, y), (a, b) = self.games, self.points
        tie = x == y == 6
        ahead = max(a, b) < 4 or (max(a, b) == 4 and min(a, b) == 3)
        if min(x, y, a, b) < 0 or max(x, y) > 6 or (6 in (x, y) and min(x, y) < 5) or not (ahead or (tie and max(a, b) < 40)):
            raise ValueError("Ce score n'existe pas.")
        return self


class Edit(BaseModel):
    model_config = {"extra": "forbid"}
    id: int | None = None
    at: float | None = None
    start: float | None = None
    end: float | None = None
    player: int | None = None
    outcome: str | None = None
    winner: int | None = None
    forced_by: int | None = None
    first_fault: bool | None = None
    sure: bool | None = None
    opens: bool | None = None
    ends: int | None = None
    server: int | None = None
    score: Score | None = None
    team: int | None = Field(None, ge=1, le=2)
    onward: bool | None = None
    edge: str | None = Field(None, pattern="^(start|end)$")
    by: float | None = Field(None, ge=-30, le=30)


class Quick(Edit):
    action: Literal["set", "validate", "delete"]


class Batch(BaseModel):
    edits: list[Quick] = Field(min_length=1, max_length=500)


@app.post("/api/videos/{video_id}/points/lot")
def edit_many(video_id: int, body: Batch):
    """Corrections déjà visibles à l'écran, dans l'ordre où elles ont été faites. Une seule refusée n'empêche pas les autres."""
    refused = []
    with db(alone=True) as c:
        find(c, video_id)
        for one in body.edits:
            try:
                pts.edit(c, video_id, one.action, one.model_dump(exclude_unset=True, exclude={"action"}))
            except pts.BadEdit as error:  # vérifié avant d'écrire : il n'y a rien à défaire
                refused.append(str(error))
        keep_ahead(c, video_id)
        return {**review(c, video_id), "refused": refused}


@app.post("/api/videos/{video_id}/points/{action}")
def edit_points(video_id: int, action: str, body: Edit):
    with db(alone=True) as c:
        find(c, video_id)
        show = pts.edit(c, video_id, action, body.model_dump(exclude_unset=True))
        keep_ahead(c, video_id)
        return {**review(c, video_id), "show": show}


class Golden(BaseModel):
    on: bool | None  # None : d'après les points


@app.post("/api/videos/{video_id}/point-en-or")
def golden_point(video_id: int, body: Golden):
    with db(alone=True) as c:
        find(c, video_id)
        c.execute("UPDATE videos SET golden = ? WHERE id = ?", [body.on, video_id])
        return review(c, video_id)


class Tally(BaseModel):
    team: int | None = Field(None, ge=-1, le=1)  # équipe de la première ligne ; -1 : ne pas s'en servir ; None : d'après les points


@app.post("/api/videos/{video_id}/tableau")
def tally_team(video_id: int, body: Tally):
    with db(alone=True) as c:
        find(c, video_id)
        c.execute("UPDATE videos SET tally_team = ? WHERE id = ?", [body.team, video_id])
        return review(c, video_id)


class Cut(BaseModel):
    sensitivity: float = Field(ge=-1, le=1)
    before: float | None = Field(None, ge=0, le=15)  # secondes gardées avant l'engagement ; None : ne pas changer
    after: float | None = Field(None, ge=0, le=15)
    learned: bool | None = None  # utiliser ce que les corrections ont appris


@app.post("/api/videos/{video_id}/decoupe")
def cut_again(video_id: int, body: Cut):
    with db(alone=True) as c:
        find(c, video_id)
        pts.remember(c, video_id)
        for name, value in (("margin_before", body.before), ("margin_after", body.after), ("learned", body.learned)):
            if value is not None:
                c.execute(f"UPDATE videos SET {name} = ? WHERE id = ?", [value, video_id])
        pts.segment(c, video_id, body.sensitivity)
        return review(c, video_id)


class Names(BaseModel):
    players: list[str] = Field(min_length=4, max_length=4)


@app.post("/api/videos/{video_id}/noms")
def rename(video_id: int, body: Names):
    names = [n.strip()[:40] or f"Joueur {i}" for i, n in enumerate(body.players, 1)]
    with db() as c:
        find(c, video_id)
        c.execute("UPDATE videos SET players = ? WHERE id = ?", [json.dumps(names), video_id])
    return names


@app.get("/api/videos/{video_id}/portrait/{player}.jpg")
def portrait(video_id: int, player: int):
    """Vignette du joueur, prise là où il est vu le plus nettement."""
    tracks = pts.get_tracks(video_id)
    with db() as c:
        video, points = find(c, video_id), pts.played(c, video_id, "propose", "valide")
    best = (0.0, None, None)
    for point in points if tracks is not None else []:
        who = players_of(point)
        if player not in who:
            break
        slot = who.index(player)
        a, b = np.searchsorted(tracks.t, [point["start"], point["end"]])
        if a == b:
            continue
        height = tracks.box[a:b, slot, 3] - tracks.box[a:b, slot, 1]
        score = np.nan_to_num(tracks.conf[a:b, slot] ** 3 * height)
        if score.max() > best[0]:
            i = a + int(score.argmax())
            best = (float(score.max()), float(tracks.t[i]), tracks.box[i, slot])
    if best[1] is None:
        raise HTTPException(404)
    image = frame_at(Path(video["path"]), best[1])
    x1, y1, x2, y2 = best[2]
    pad = 0.08 * (y2 - y1)
    image = image[max(0, int(y1 - pad)) : int(y2 + pad), max(0, int(x1 - pad)) : int(x2 + pad)]
    return jpeg(np.ascontiguousarray(image))


@app.get("/api/videos/{video_id}/stats")
def read_stats(video_id: int):
    with db() as c:
        find(c, video_id)
        return pts.stats(c, video_id)


@app.get("/api/videos/{video_id}/points.csv")
def points_csv(video_id: int):
    out = io.StringIO()
    # Point-virgule et BOM : s'ouvre directement dans Numbers et Excel en français.
    sheet = csv.writer(out, delimiter=";")
    sheet.writerow(["numero", "debut_s", "fin_s", "duree_s", "joueur", "issue", "provoquee_par", "premiere_balle_ratee", "serveur", "jeux_avant", "score_avant", "gagne_par", "verifie"])
    with db() as c:
        names, score = find(c, video_id)["players"], pts.scoreboard(c, video_id)
        board = score["points"]
        for i, p in enumerate(pts.counted(c, video_id, score), 1):
            times = [f"{v:.2f}".replace(".", ",") for v in (p["start"], p["end"], p["end"] - p["start"])]
            name, forced_by = (names[p[key] - 1] if p[key] else "" for key in ("player", "forced_by"))
            now = board[p["id"]]
            server = names[now["server"] - 1] if now["server"] and now["sure_server"] else ""
            # Une espace : sinon un tableur prend « 3-2 » pour une date.
            games, call = (" - ".join(map(str, x)) for x in (now["games"], now["call"]))
            sheet.writerow([i, *times, name, pts.OUTCOMES.get(p["outcome"], ""), forced_by, "oui" if pts.second_ball(p) else "",
                            server, games if now["sure_games"] else "", call if now["sure"] else "", "" if (won := pts.winner(p)) is None else " et ".join(names[2 * won : 2 * won + 2]),
                            "oui" if p["status"] == "valide" else "non"])  # fmt: skip
    headers = {"Content-Disposition": f'attachment; filename="points-{video_id}.csv"'}
    return Response("\ufeff" + out.getvalue(), media_type="text/csv; charset=utf-8", headers=headers)


@app.get("/api/mesures.zip")
def measures():
    name = f"mesures-padel-{datetime.now():%Y-%m-%d-%Hh%M}.zip"  # daté : d'un envoi à l'autre, on ne les confond pas
    headers = {"Content-Disposition": f'attachment; filename="{name}"'}
    return Response(pack(), media_type="application/zip", headers=headers)


class Export(BaseModel):
    quoi: str = Field(pattern="^(match|joueurs)$")
    valides: bool = False
    joueurs: list[int] = [1, 2, 3, 4]
    issues: list[str] = list(pts.OUTCOMES)


@app.post("/api/videos/{video_id}/export")
def export(video_id: int, body: Export):
    if not set(body.joueurs) <= {1, 2, 3, 4} or not set(body.issues) <= set(pts.OUTCOMES):
        raise HTTPException(400, "Choix inconnu.")
    with db() as c:
        find(c, video_id)
        add_job(c, video_id, "export", {**body.model_dump(), "valides": body.valides or body.quoi == "joueurs"})
        result = describe(c, video_id)
    runner.wake.set()
    return result


@app.post("/api/videos/{video_id}/ouvrir")
def reveal(video_id: int):
    home = folder(video_id) / "export"
    if sys.platform != "darwin" or not home.exists():
        raise HTTPException(501, f"Ouvre ce dossier : {home}")
    subprocess.run(["open", str(home)], check=False)
    return {}


app.mount("/", StaticFiles(directory=STATIC, html=True, check_dir=False))
