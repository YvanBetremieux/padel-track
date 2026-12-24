"""Détection des 4 joueurs : vidéo annotée, détections en JSONL et vitesse mesurée.

    python -m padel.detect videos/match.mp4 --duration 60
"""

import argparse
import json
import time
import warnings
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from padel.video import Box, Writer, content_box, inspect, read_frames
from padel.zone import Zone, zone_path

PERSON = 1  # identifiant COCO
COLORS = {"proche": (255, 210, 0), "oppose": (255, 60, 200), "hors zone": (150, 150, 150)}
MATCH_S = 90 * 60


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name: str, device: str, half: bool, compiled: bool):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # dizaines d'avertissements de compilation sans conséquence
        from rfdetr import RFDETRNano, RFDETRSmall

        model = {"nano": RFDETRNano, "small": RFDETRSmall}[name](device=device)
        return model.inference(compile=compiled, dtype=torch.float16 if half else torch.float32)


def find_people(predictor, rgb: np.ndarray, crop: Box, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Boîtes (en pixels de la vidéo) et confiances des personnes vues dans `crop`."""
    x1, y1, x2, y2 = crop
    region = np.ascontiguousarray(rgb[y1:y2, x1:x2])
    found = predictor.predict(region, threshold=threshold, include_source_image=False)
    people = found.class_id == PERSON
    return found.xyxy[people] + np.array([x1, y1, x1, y1]), found.confidence[people]


def pick_players(boxes: np.ndarray, scores: np.ndarray, zone: Zone) -> list[dict]:
    """Classe chaque personne : joueur (2 au plus par côté, les plus sûrs) ou hors zone."""
    people = []
    kept = Counter()
    for i in np.argsort(-scores):
        x1, y1, x2, y2 = boxes[i]
        foot_x, foot_y = (x1 + x2) / 2, y2
        # Tolérance proportionnelle à la taille à l'image, donc plus stricte au fond du terrain.
        on_court = zone.distance(foot_x, foot_y) >= -0.05 * (y2 - y1)
        side = zone.side(foot_x, foot_y) if on_court else "hors zone"
        if on_court:
            if kept[side] == 2:
                side = "hors zone"
            else:
                kept[side] += 1
        people.append({"side": side, "box": [round(float(v), 1) for v in boxes[i]], "conf": round(float(scores[i]), 3)})
    return people


def annotate(image: np.ndarray, t: float, people: list[dict], zone: Zone, content: Box, font) -> np.ndarray:
    scale = image.shape[1] / (content[2] - content[0])

    def place(points) -> list[tuple[float, float]]:
        return [((x - content[0]) * scale, (y - content[1]) * scale) for x, y in points]

    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    outline = place(zone.points)
    draw.line([*outline, outline[0]], fill=(255, 255, 255), width=1)
    draw.line([outline[1], outline[4]], fill=(255, 255, 255), width=1)
    counts = Counter(p["side"] for p in people)
    for person in people:
        side, color = person["side"], COLORS[person["side"]]
        x1, y1, x2, y2 = person["box"]
        corners = place([(x1, y1), (x2, y2)])
        draw.rectangle([*corners[0], *corners[1]], outline=color, width=1 if side == "hors zone" else 3)
        if side != "hors zone":
            draw.text(corners[0], f"{side} {person['conf']:.2f}", fill=color, font=font, anchor="lb",
                      stroke_width=2, stroke_fill=(0, 0, 0))
    status = f"{int(t // 60):02d}:{t % 60:05.2f}   proches {counts['proche']}/2   opposes {counts['oppose']}/2"  # sans accent : absent de la police
    draw.text((image.shape[1] - 12, 12), status, fill=(255, 255, 255), font=font, anchor="rt",
              stroke_width=2, stroke_fill=(0, 0, 0))
    return np.asarray(canvas)


def run(video: Path, zone: Zone, predictor, out: Path, *, start: float, duration: float, fps: float | None,
        threshold: float, width: int = 1280) -> dict:
    """Analyse l'extrait, écrit la vidéo annotée et les détections, et rend le rapport de mesure."""
    info = inspect(video)
    content = content_box(video, info.duration)
    crop = zone.crop(content)
    if crop[2] - crop[0] < 32 or crop[3] - crop[1] < 32:
        raise ValueError("La zone du terrain ne recouvre pas l'image : refais les clics avec padel.zone")
    height = round(width * (content[3] - content[1]) / (content[2] - content[0]) / 2) * 2
    font = ImageFont.load_default(size=18)

    spent = Counter()
    seen = Counter()
    times: list[float] = []
    writer = Writer(out / "joueurs.mp4", width, height)
    began = mark = time.perf_counter()

    def lap(step: str) -> None:
        nonlocal mark
        now = time.perf_counter()
        spent[step] += now - mark
        mark = now

    with (out / "joueurs.jsonl").open("w") as log:
        for t, frame in read_frames(video, start, duration, fps):
            rgb = frame.to_ndarray(format="rgb24")
            lap("lecture")
            boxes, scores = find_people(predictor, rgb, crop, threshold)
            lap("détection")
            people = pick_players(boxes, scores, zone)
            log.write(json.dumps({"t": round(t, 4), "people": people}) + "\n")
            x1, y1, x2, y2 = content
            small = Image.fromarray(rgb[y1:y2, x1:x2]).resize((width, height), Image.Resampling.BILINEAR, reducing_gap=2)
            writer.write(t - start, annotate(np.asarray(small), t, people, zone, content, font))
            lap("vidéo annotée")
            counts = Counter(p["side"] for p in people)
            seen["proches"] += counts["proche"] == 2
            seen["opposés"] += counts["oppose"] == 2
            seen["coupés"] += crop[1] > content[1] and any(
                p["side"] != "hors zone" and p["box"][1] <= crop[1] + 2 for p in people)
            seen["les 4"] += counts["proche"] == 2 and counts["oppose"] == 2
            times.append(t)
            if len(times) % 50 == 0:
                print(f"\r{len(times)} images, {t - start:.0f} s de vidéo", end="", flush=True)
    writer.close()
    lap("vidéo annotée")
    if not times:
        raise ValueError(f"Aucune image entre {start:g} et {start + duration:g} s")

    total = time.perf_counter() - began
    # Durée réellement couverte : la vidéo peut être plus courte que `duration`.
    covered = min(duration, info.duration - start)
    without_video = total - spent["vidéo annotée"]
    return {
        "video": asdict(info),
        "zone_utile": content,
        "zone_analysee": crop,
        "images": len(times),
        "secondes_de_video": round(covered, 2),
        "secondes_de_calcul": round(total, 2),
        "ms_par_image": {step: round(1000 * s / len(times), 1) for step, s in spent.items()},
        "vitesse_x_temps_reel": round(covered / total, 2),
        "match_90min_en_minutes": {
            "avec_video_annotee": round(MATCH_S * total / covered / 60, 1),
            "sans_video_annotee": round(MATCH_S * without_video / covered / 60, 1),
        },
        "pourcentage_images_completes": {k: round(100 * seen[k] / len(times), 1) for k in ("proches", "opposés", "les 4")},
        "pourcentage_images_joueur_coupe_en_haut": round(100 * seen["coupés"] / len(times), 1),
    }


def show(report: dict) -> None:
    v = report["video"]
    print(f"\nVidéo     {v['width']}x{v['height']} {v['codec']}, {v['duration']:.1f} s, "
          f"{'avec' if v['has_audio'] else 'sans'} son, {v['mean_fps']:.1f} images/s en moyenne "
          f"(écart médian {v['median_gap_ms']:.0f} ms, max {v['max_gap_ms']:.0f} ms)")
    print(f"Utile     {report['zone_utile']}   analysé {report['zone_analysee']}")
    steps = ", ".join(f"{k} {ms} ms" for k, ms in report["ms_par_image"].items())
    print(f"Vitesse   {report['images']} images en {report['secondes_de_calcul']} s, "
          f"soit {report['vitesse_x_temps_reel']}x le temps réel ({steps})")
    match = report["match_90min_en_minutes"]
    print(f"Match     1h30 estimée à {match['avec_video_annotee']} min, "
          f"{match['sans_video_annotee']} min sans la vidéo annotée")
    full = report["pourcentage_images_completes"]
    print(f"Joueurs   2 proches sur {full['proches']} % des images, 2 opposés sur {full['opposés']} %, "
          f"les 4 sur {full['les 4']} %")
    if cut := report["pourcentage_images_joueur_coupe_en_haut"]:
        print(f"Attention un joueur est coupé par le haut de la partie analysée sur {cut} % des images "
              "(marge dans Zone.crop)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Détecte les joueurs et mesure la vitesse.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", choices=["nano", "small"], default="nano")
    parser.add_argument("--start", type=float, default=0, help="début, en secondes")
    parser.add_argument("--duration", type=float, default=60, help="durée, en secondes")
    parser.add_argument("--fps", type=float, default=10, help="images analysées par seconde, 0 pour toutes")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--device", default=pick_device())
    parser.add_argument("--half", action="store_true", help="calcul en float16, plus rapide sur GPU")
    parser.add_argument("--no-compile", action="store_true", help="à essayer si la compilation échoue sur MPS")
    args = parser.parse_args()

    if not args.video.exists():
        parser.error(f"vidéo introuvable : {args.video}")
    zone_file = zone_path(args.video)
    if not zone_file.exists():
        parser.error(f"clique d'abord la zone du terrain : python -m padel.zone {args.video}")

    out = zone_file.parent / f"{args.model}{'-half' if args.half else ''}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"RF-DETR {args.model} sur {args.device}")
    began = time.perf_counter()
    predictor = load_model(args.model, args.device, args.half, not args.no_compile)
    # Premier passage plus lent : hors mesure.
    predictor.predict(np.zeros((640, 640, 3), np.uint8), include_source_image=False)
    print(f"Modèle prêt en {time.perf_counter() - began:.1f} s")

    report = run(args.video, Zone.load(zone_file), predictor, out, start=args.start, duration=args.duration,
                 fps=args.fps or None, threshold=args.threshold)
    report = {"modele": args.model, "calcul": args.device, "float16": args.half, "images_par_seconde": args.fps, **report}
    (out / "rapport.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    show(report)
    print(f"Résultats {out}/joueurs.mp4, joueurs.jsonl, rapport.json")


if __name__ == "__main__":
    main()
