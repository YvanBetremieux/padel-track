"""Lecture vidéo, toujours à partir des timestamps réels (la cadence peut être irrégulière)."""

import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np

Box = tuple[int, int, int, int]  # x1, y1, x2, y2


def to_rgb(frame: av.VideoFrame) -> np.ndarray:
    """Image RGB, redressée si le téléphone filmait tourné (comme le fait ffmpeg)."""
    image = frame.to_ndarray(format="rgb24")
    turns = round(frame.rotation / 90) % 4
    return np.ascontiguousarray(np.rot90(image, turns)) if turns else image


def inspect(path: Path, sample_s: float = 60) -> dict:
    """Décrit la vidéo. La cadence est mesurée sur les `sample_s` premières secondes, sans décoder."""
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("Ce fichier ne contient pas de vidéo.")
        stream = container.streams.video[0]
        times: list[float] = []
        for packet in container.demux(stream):
            if packet.pts is None:
                continue
            times.append(float(packet.pts * stream.time_base))
            if times[-1] - times[0] > sample_s:
                break
        # Les paquets arrivent dans l'ordre de décodage, pas d'affichage.
        gaps = np.diff(np.sort(times))
        duration = (container.duration or 0) / av.time_base
        if not duration and stream.duration:
            duration = float(stream.duration * stream.time_base)
        megabits = path.stat().st_size * 8 / 1e6 / duration if duration else 0.0
        codec, has_audio = stream.codec_context.name, bool(container.streams.audio)
    height, width = frame_at(path, 0).shape[:2]
    return {
        "codec": codec,
        "width": width,
        "height": height,
        "duration": duration,
        "megabits": megabits,
        "has_audio": has_audio,
        "mean_fps": float(1 / gaps.mean()) if len(gaps) else 0.0,
        "median_gap_ms": float(np.median(gaps) * 1000) if len(gaps) else 0.0,
        "max_gap_ms": float(gaps.max() * 1000) if len(gaps) else 0.0,
    }


def read_frames(
    path: Path, start: float = 0, end: float | None = None, fps: float | None = None
) -> Iterator[tuple[float, av.VideoFrame]]:
    """Donne (temps en secondes, image). Avec `fps`, garde au plus une image par tranche de 1/fps s."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        # Même origine que ffmpeg, donc que la version légère et les clips.
        origin = (container.start_time or 0) / av.time_base
        if start > 0:
            container.seek(int((start + origin) / stream.time_base), stream=stream)
        last_slot, last_t = -1, -1.0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * stream.time_base) - origin
            if t < start - 1e-6 or t <= last_t:
                continue
            if end is not None and t >= end:
                return
            if fps:
                # Tranches calées sur le début de la vidéo : une reprise retombe sur les mêmes.
                slot = int(t * fps + 1e-6)
                if slot <= last_slot:
                    continue
                last_slot = slot
            last_t = t
            yield t, frame


def frame_at(path: Path, t: float) -> np.ndarray:
    for _, frame in read_frames(path, start=max(t, 0)):
        return to_rgb(frame)
    raise ValueError(f"Pas d'image à {t:.1f} s")


def content_box(path: Path, duration: float, samples: int = 8, black: int = 20) -> Box:
    """Zone utile de l'image, sans les bandes noires. Coordonnées paires, comme l'exige l'encodage."""
    brightest = None
    for i in range(samples):
        try:
            gray = frame_at(path, duration * i / samples).max(axis=2)
        except ValueError:
            continue
        brightest = gray if brightest is None else np.maximum(brightest, gray)
    if brightest is None:
        raise ValueError("Aucune image lisible dans cette vidéo.")
    # 99e centile : quelques pixels de bruit de compression ne suffisent pas à faire une ligne utile.
    rows = np.flatnonzero(np.percentile(brightest, 99, axis=1) > black)
    cols = np.flatnonzero(np.percentile(brightest, 99, axis=0) > black)
    height, width = brightest.shape
    if not len(rows) or not len(cols):
        return 0, 0, width // 2 * 2, height // 2 * 2
    x1, y1 = (int(cols[0]) + 1) // 2 * 2, (int(rows[0]) + 1) // 2 * 2
    return x1, y1, (int(cols[-1]) + 1) // 2 * 2, (int(rows[-1]) + 1) // 2 * 2


def _ffmpeg(args: list[str], on_time: Callable[[float], None] | None) -> str | None:
    """Lance ffmpeg. Rend None si tout va bien, sinon le message d'erreur."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-nostdin", "-v", "error", "-progress", "pipe:1", *args]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    errors: list[str] = []
    for line in process.stdout:
        key, _, value = line.strip().partition("=")
        if key == "out_time_us" and value.lstrip("-").isdigit():
            if on_time:
                on_time(max(0, int(value) / 1e6))
        elif " " in key or not value:
            errors = [*errors[-20:], line.strip()]
    return None if process.wait() == 0 else "\n".join(errors) or f"ffmpeg a échoué ({process.returncode})"


def encode(
    source: Path,
    out: Path,
    crop: Box,
    *,
    width: int | None = None,
    start: float = 0,
    duration: float | None = None,
    megabits: float,
    on_time: Callable[[float], None] | None = None,
) -> None:
    """Encode en H.264 avec les timestamps d'origine. VideoToolbox sur Mac, x264 en secours."""
    x1, y1, x2, y2 = crop
    filters = f"crop={x2 - x1}:{y2 - y1}:{x1}:{y1}" + (f",scale={width}:-2" if width and width < x2 - x1 else "")
    part = out.with_name(f"{out.stem}.partiel.mp4")
    cut = ["-ss", f"{start:.3f}"] if start else []
    length = ["-t", f"{duration:.3f}"] if duration else []
    tail = [
        "-map", "0:v:0", "-map", "0:a:0?", "-vf", filters, "-fps_mode", "passthrough", "-pix_fmt", "yuv420p",
        "-enc_time_base:v", "1:90000",  # sinon ffmpeg arrondit les timestamps à une cadence fixe
        "-g", "30", "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(part),
    ]  # fmt: skip
    software = [*cut, "-i", str(source), *length, "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", *tail]
    attempts = [software]
    if sys.platform == "darwin":
        rate = f"{megabits}M"
        apple = ["-i", str(source), *length, "-c:v", "h264_videotoolbox", "-b:v", rate, *tail]
        attempts = [[*cut, "-hwaccel", "videotoolbox", *apple], [*cut, *apple], software]
    for args in attempts:
        error = _ffmpeg(args, on_time)
        if error is None:
            part.replace(out)
            return
    part.unlink(missing_ok=True)
    raise RuntimeError(error)


def concat(files: list[Path], out: Path) -> None:
    """Met bout à bout des clips sortis de `encode`, sans réencoder."""
    listing = out.with_suffix(".txt")
    listing.write_text("".join("file '{}'\n".format(str(f.resolve()).replace("'", "'\\''")) for f in files))
    error = _ffmpeg(["-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(out)], None)
    listing.unlink()
    if error:
        raise RuntimeError(error)
