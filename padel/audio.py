"""Repérage des frappes dans le son : bruits brefs et secs, entre 1,2 et 6 kHz."""

from pathlib import Path

import av
import numpy as np
from scipy.signal import butter, find_peaks, sosfilt, sosfilt_zi

RATE = 16_000
HOP = 160  # 10 ms


def hits(path: Path) -> np.ndarray:
    """Instants des frappes probables, en secondes. Les terrains voisins en produisent aussi."""
    band = butter(4, [1200, 6000], "bandpass", fs=RATE, output="sos")
    state = sosfilt_zi(band) * 0
    levels, rest, first = [], np.empty(0), None
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.empty(0)
        origin = (container.start_time or 0) / av.time_base
        resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
        for frame in container.decode(container.streams.audio[0]):
            if first is None:
                first = (float(frame.pts * frame.time_base) if frame.pts is not None else 0.0) - origin
            for block in resampler.resample(frame):
                filtered, state = sosfilt(band, block.to_ndarray().ravel(), zi=state)
                rest = np.r_[rest, filtered]
                whole = len(rest) // HOP * HOP
                levels.append(np.sqrt((rest[:whole].reshape(-1, HOP) ** 2).mean(1)))
                rest = rest[whole:]
    level = np.log10(np.concatenate(levels) + 1e-5) if levels else np.empty(0)
    if len(level) < 100:
        return np.empty(0)
    rise = np.maximum(level[2:] - level[:-2], 0)
    peaks, _ = find_peaks(rise, height=max(0.35, np.percentile(rise, 98)), distance=20)
    return first + (peaks + 1) * HOP / RATE
