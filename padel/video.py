"""Lecture et écriture vidéo, toujours à partir des timestamps réels (cadence irrégulière)."""

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

TICKS = Fraction(1, 90_000)

Box = tuple[int, int, int, int]  # x1, y1, x2, y2


@dataclass
class VideoInfo:
    codec: str
    width: int
    height: int
    duration: float
    has_audio: bool
    mean_fps: float
    median_gap_ms: float
    max_gap_ms: float


def inspect(path: Path, sample_s: float = 60) -> VideoInfo:
    """Décrit la vidéo. La cadence est mesurée sur les `sample_s` premières secondes, sans décoder."""
    with av.open(str(path)) as container:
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
        if stream.duration is not None:
            duration = float(stream.duration * stream.time_base)
        else:
            duration = (container.duration or 0) / av.time_base
        return VideoInfo(
            codec=stream.codec_context.name,
            width=stream.codec_context.width,
            height=stream.codec_context.height,
            duration=duration,
            has_audio=bool(container.streams.audio),
            mean_fps=float(1 / gaps.mean()) if len(gaps) else 0.0,
            median_gap_ms=float(np.median(gaps) * 1000) if len(gaps) else 0.0,
            max_gap_ms=float(gaps.max() * 1000) if len(gaps) else 0.0,
        )


def read_frames(
    path: Path, start: float = 0, duration: float | None = None, fps: float | None = None
) -> Iterator[tuple[float, av.VideoFrame]]:
    """Donne (temps en secondes, image). Avec `fps`, garde au plus une image par tranche de 1/fps s."""
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = "AUTO"
        origin = float((stream.start_time or 0) * stream.time_base)
        if start > 0:
            container.seek(int((start + origin) / stream.time_base), stream=stream)
        last_slot, last_t = -1, -1.0
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * stream.time_base) - origin
            # Un timestamp répété n'apporte rien et ferait échouer l'encodage.
            if t < start - 1e-6 or t <= last_t:
                continue
            if duration is not None and t >= start + duration:
                return
            if fps:
                slot = int((t - start) * fps + 1e-6)
                if slot <= last_slot:
                    continue
                last_slot = slot
            last_t = t
            yield t, frame


def frame_at(path: Path, t: float) -> np.ndarray:
    for _, frame in read_frames(path, start=t):
        return frame.to_ndarray(format="rgb24")
    raise ValueError(f"Pas d'image à {t:.1f} s dans {path}")


def content_box(path: Path, duration: float, samples: int = 8, black: int = 20) -> Box:
    """Zone utile de l'image, sans les bandes noires."""
    brightest = None
    for i in range(samples):
        try:
            gray = frame_at(path, duration * i / samples).max(axis=2)
        except ValueError:
            continue
        brightest = gray if brightest is None else np.maximum(brightest, gray)
    if brightest is None:
        raise ValueError(f"Aucune image lisible dans {path}")
    # 99e centile : quelques pixels de bruit de compression ne suffisent pas à faire une ligne utile.
    rows = np.flatnonzero(np.percentile(brightest, 99, axis=1) > black)
    cols = np.flatnonzero(np.percentile(brightest, 99, axis=0) > black)
    if not len(rows) or not len(cols):
        return 0, 0, brightest.shape[1], brightest.shape[0]
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


class Writer:
    """Encode en H.264 en gardant les timestamps réels. VideoToolbox sur Mac, sinon x264."""

    def __init__(self, path: Path, width: int, height: int):
        self.codec = "h264_videotoolbox" if "h264_videotoolbox" in av.codecs_available else "libx264"
        self.container = av.open(str(path), "w", options={"movflags": "+faststart"})
        self.stream = self.container.add_stream(self.codec, rate=30)
        context = self.stream.codec_context
        context.width, context.height = width, height
        context.pix_fmt = "yuv420p"
        context.bit_rate = 5_000_000
        context.time_base = TICKS

    def write(self, t: float, rgb: np.ndarray) -> None:
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
        frame.pts, frame.time_base = round(t / TICKS), TICKS
        self.container.mux(self.stream.encode(frame))

    def close(self) -> None:
        self.container.mux(self.stream.encode(None))
        self.container.close()
