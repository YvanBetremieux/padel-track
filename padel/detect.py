"""Détection des personnes présentes sur le terrain avec RF-DETR."""

import queue
import threading
import time
import warnings
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from padel.court import Court
from padel.video import Box, read_frames, to_rgb

PERSON = 1  # identifiant COCO
FPS = 6  # images analysées par seconde de vidéo
THRESHOLD = 0.3  # bas : la position sur le terrain écarte déjà presque tout le reste


def lab(rgb: np.ndarray) -> np.ndarray:
    """Couleur médiane d'une zone, en Lab (distances proches de la perception)."""
    c = np.median(rgb.reshape(-1, 3), axis=0) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]) @ c
    f = np.cbrt(xyz / [0.9505, 1, 1.089])
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def merge(boxes: np.ndarray, scores: np.ndarray, overlap: float = 0.55) -> list[int]:
    """Garde une seule boîte par personne vue dans les deux vues (la plus sûre)."""
    kept: list[int] = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    for i in np.argsort(-scores):
        for j in kept:
            w = min(boxes[i, 2], boxes[j, 2]) - max(boxes[i, 0], boxes[j, 0])
            h = min(boxes[i, 3], boxes[j, 3]) - max(boxes[i, 1], boxes[j, 1])
            if w > 0 and h > 0 and w * h > overlap * (area[i] + area[j] - w * h):
                break
        else:
            kept.append(int(i))
    return kept


def downloaded(model: str) -> bool:
    """Le modèle est-il déjà sur cette machine ? RF-DETR le garde hors du logiciel, pour toutes ses versions."""
    from rfdetr.assets import get_model_cache_dir

    return Path(get_model_cache_dir(), f"rf-detr-{model}.pth").exists()


class Detector:
    def __init__(self, model: str, court: Court, content: Box, device: str | None = None):
        import torch

        warnings.filterwarnings("ignore")
        from rfdetr import RFDETRNano, RFDETRSmall

        self.court, self.content = court, content
        self.views = court.views(content)
        self.note = ""
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        build = {"nano": RFDETRNano, "small": RFDETRSmall}[model]
        try:
            self._load(build, device)
        except Exception as error:  # noqa: BLE001 : mieux vaut un calcul lent que rien du tout
            if device == "cpu":
                raise
            self.note = f"{device} indisponible, calcul sur processeur ({type(error).__name__} : {str(error)[:200]})"
            self._load(build, "cpu")

    def _load(self, build, device: str) -> None:
        source = build(device=device)
        self.size = source.model_config.resolution
        self.model = source.inference(compile=False)
        self.device = device
        blank = np.zeros((self.size, self.size, 3), np.uint8)
        self.model.predict([blank, blank], include_source_image=False)  # premier passage lent, et test du calcul

    def shrink(self, rgb: np.ndarray) -> list[np.ndarray]:
        """Réduit chaque vue à la taille du modèle, avec lissage : sinon les petits joueurs se dégradent."""
        return [
            np.asarray(Image.fromarray(rgb[y1:y2, x1:x2]).resize((self.size,) * 2, Image.Resampling.BILINEAR))
            for x1, y1, x2, y2 in self.views
        ]

    def people(self, rgb: np.ndarray, inputs: list[np.ndarray]) -> list[dict]:
        """Personnes dont les pieds sont sur le terrain, en pixels de la vidéo et en mètres."""
        boxes, scores = [np.empty((0, 4))], [np.empty(0)]
        for view, found in zip(self.views, self.model.predict(inputs, threshold=THRESHOLD, include_source_image=False)):
            x1, y1, x2, y2 = view
            person = found.class_id == PERSON
            box = found.xyxy[person] * (np.array([x2 - x1, y2 - y1] * 2) / self.size) + [x1, y1, x1, y1]
            # Une personne coupée par le bord d'une vue, mais pas par celui de l'image, est entière dans l'autre vue.
            margin = 3 * (y2 - y1) / self.size
            cut = (box[:, 3] > y2 - margin) & (y2 < self.content[3] - 2)
            cut |= (box[:, 0] < x1 + margin) & (x1 > self.content[0] + 2)
            cut |= (box[:, 2] > x2 - margin) & (x2 < self.content[2] - 2)
            boxes.append(box[~cut])
            scores.append(found.confidence[person][~cut])
        box, score = np.concatenate(boxes), np.concatenate(scores)
        feet = self.court.to_court(np.c_[(box[:, 0] + box[:, 2]) / 2, box[:, 3]])
        people = []
        for i in merge(box, score):
            x, y = feet[i]
            if not (-0.8 <= x <= 10.8 and -2.5 <= y <= 20.8):
                continue
            x1, y1, x2, y2 = box[i]
            w, h = x2 - x1, y2 - y1
            left, right = max(0, int(x1 + 0.32 * w)), int(np.ceil(x2 - 0.32 * w))
            torso = rgb[max(0, int(y1 + 0.24 * h)) : int(np.ceil(y1 + 0.46 * h)), left:right]
            people.append({
                "box": [round(float(v), 1) for v in box[i]],
                "conf": round(float(score[i]), 3),
                "x": round(float(x), 2),
                "y": round(float(y), 2),
                "lab": [round(float(v), 1) for v in lab(torso)] if torso.size else [0.0, 0.0, 0.0],
            })  # fmt: skip
        return people[:8]

    def run(self, path: Path, start: float, end: float) -> Iterator[tuple[float, list[dict]]]:
        """Analyse l'intervalle. La lecture se fait en avance dans un fil séparé pendant que le modèle calcule."""
        self.spent = Counter()
        ready: queue.Queue = queue.Queue(maxsize=6)
        stop = threading.Event()

        def put(item) -> None:
            while not stop.is_set():
                try:
                    return ready.put(item, timeout=0.2)
                except queue.Full:
                    pass

        def read() -> None:
            try:
                mark = time.perf_counter()
                for t, frame in read_frames(path, start, end, FPS):
                    rgb = to_rgb(frame)
                    item = t, rgb, self.shrink(rgb)
                    self.spent["lecture"] += time.perf_counter() - mark
                    put(item)
                    mark = time.perf_counter()
                    if stop.is_set():
                        return
                put(None)
            except Exception as error:  # noqa: BLE001 : relancée dans le fil principal
                put(error)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        try:
            while (item := ready.get()) is not None:
                if isinstance(item, Exception):
                    raise item
                t, rgb, inputs = item
                mark = time.perf_counter()
                people = self.people(rgb, inputs)
                self.spent["détection"] += time.perf_counter() - mark
                yield t, people
        finally:
            stop.set()
            reader.join()
