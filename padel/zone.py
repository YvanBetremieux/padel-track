"""Zone du terrain : 6 clics sur une image, puis filtrage des personnes par la position des pieds.

    python -m padel.zone videos/match.mp4

Provisoire : la calibration complète (homographie et distorsion) remplacera ces 6 points.
"""

import argparse
import io
import json
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
from PIL import Image

from padel.video import Box, frame_at

# Dans l'ordre des clics : on fait le tour du terrain en passant par les deux pieds du filet.
POINTS = [
    "coin proche gauche",
    "pied du filet à gauche",
    "coin opposé gauche",
    "coin opposé droit",
    "pied du filet à droite",
    "coin proche droit",
]


@dataclass
class Zone:
    points: np.ndarray  # (6, 2), en pixels de la vidéo ; peut déborder de l'image

    @classmethod
    def load(cls, path: Path) -> "Zone":
        return cls.from_list(json.loads(path.read_text())["points"])

    @classmethod
    def from_list(cls, points: list) -> "Zone":
        array = np.asarray(points, dtype=float)
        if array.shape != (len(POINTS), 2) or not np.isfinite(array).all():
            raise ValueError(f"Il faut {len(POINTS)} points (x, y)")
        return cls(array)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"points": self.points.round(1).tolist()}, indent=1) + "\n")

    def distance(self, x: float, y: float) -> float:
        """Distance au bord du terrain en pixels : positive dedans, négative dehors."""
        a = self.points
        b = np.roll(a, -1, axis=0)
        p = np.array([x, y])
        edge = b - a
        along = np.clip(((p - a) * edge).sum(1) / np.maximum((edge**2).sum(1), 1e-9), 0, 1)
        nearest = np.hypot(*(a + along[:, None] * edge - p).T).min()
        crosses = (a[:, 1] > y) != (b[:, 1] > y)
        dy = np.where(crosses, b[:, 1] - a[:, 1], 1)
        at_x = a[:, 0] + (y - a[:, 1]) * edge[:, 0] / dy
        inside = np.count_nonzero(crosses & (x < at_x)) % 2 == 1
        return float(nearest if inside else -nearest)

    def side(self, x: float, y: float) -> str:
        """« proche » ou « oppose », selon la position par rapport au pied du filet."""
        (x1, y1), (x2, y2) = self.points[1], self.points[4]
        net_y = y1 + (y2 - y1) * (x - x1) / (x2 - x1) if x1 != x2 else (y1 + y2) / 2
        return "proche" if y > net_y else "oppose"

    def crop(self, content: Box) -> Box:
        """Partie de l'image à analyser : le terrain, plus la hauteur des joueurs du fond."""
        x1, y1 = self.points.min(axis=0)
        x2, y2 = self.points.max(axis=0)
        w, h = x2 - x1, y2 - y1
        return (
            max(content[0], int(x1 - 0.08 * w)),
            max(content[1], int(y1 - 0.35 * h)),
            min(content[2], int(x2 + 0.08 * w)),
            min(content[3], int(y2 + 0.08 * h)),
        )


PAGE = """<!doctype html><html lang="fr"><meta charset="utf-8"><title>Zone du terrain</title>
<style>
body{margin:0;background:#15181c;color:#eee;font:16px system-ui}
header{padding:12px 16px;display:flex;gap:16px;align-items:center}
#next{flex:1} button{font:inherit;padding:6px 14px}
svg{display:block;width:100%;height:calc(100vh - 60px);cursor:crosshair}
</style>
<header><span id="next" role="status"></span>
<button id="undo">Annuler le dernier (⌫)</button><button id="save" disabled>Enregistrer (Entrée)</button></header>
<svg id="view"><image href="/frame.jpg"/><polygon fill="#ffd20033" stroke="#ffd200"/><line stroke="#fff"/><g></g></svg>
<script>
const NAMES=__NAMES__, W=__W__, H=__H__, PAD=.15, R=W/250, pts=[]; let done=false;
const $=s=>document.querySelector(s), svg=$('#view');
svg.setAttribute('viewBox',[-W*PAD,-H*PAD,W*(1+2*PAD),H*(1+2*PAD)].join(' '));
$('image').setAttribute('width',W); $('image').setAttribute('height',H);
for(const s of ['polygon','line']) $(s).setAttribute('stroke-width',R/2);
function draw(){
  const full=pts.length===NAMES.length;
  $('polygon').setAttribute('points',pts.map(p=>p.join()).join(' '));
  const net=pts.length>4?[...pts[1],...pts[4]]:[0,0,0,0];
  ['x1','y1','x2','y2'].forEach((k,i)=>$('line').setAttribute(k,net[i]));
  $('g').innerHTML=pts.map(p=>`<circle cx="${p[0]}" cy="${p[1]}" r="${R}" fill="#ffd200"/>`).join('');
  $('#next').textContent=full?'Vérifie le contour, puis enregistre.'
    :`${pts.length+1}/${NAMES.length} : clique le ${NAMES[pts.length]}, au sol. S'il est hors image, clique dans la marge, là où il devrait être.`;
  $('#save').disabled=!full;
}
svg.onclick=e=>{ if(done||pts.length===NAMES.length) return;
  const p=new DOMPoint(e.clientX,e.clientY).matrixTransform(svg.getScreenCTM().inverse()); pts.push([p.x,p.y]); draw(); };
const undo=()=>{ if(!done){ pts.pop(); draw(); } };
async function save(){ if(done||pts.length!==NAMES.length) return;
  const r=await fetch('/zone',{method:'POST',body:JSON.stringify(pts)});
  done=r.ok; $('#next').textContent=r.ok?'Enregistré. Tu peux fermer cet onglet.':'Échec : '+await r.text(); }
$('#undo').onclick=undo; $('#save').onclick=save;
onkeydown=e=>{ if(e.key==='Backspace') undo(); if(e.key==='Enter'){ e.preventDefault(); save(); } };
draw();
</script></html>"""


def serve(image: np.ndarray, out: Path, port: int, open_browser: bool = True) -> None:
    """Ouvre la page de clics et rend la main une fois la zone enregistrée."""
    height, width = image.shape[:2]
    jpeg = io.BytesIO()
    Image.fromarray(image).save(jpeg, "JPEG", quality=90)
    page = (
        PAGE.replace("__NAMES__", json.dumps(POINTS)).replace("__W__", str(width)).replace("__H__", str(height))
    ).encode()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                self.reply(200, "text/html; charset=utf-8", page)
            elif self.path == "/frame.jpg":
                self.reply(200, "image/jpeg", jpeg.getvalue())
            else:
                self.reply(404, "text/plain", b"")

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                Zone.from_list(json.loads(body)).save(out)
            except (ValueError, TypeError) as error:
                self.reply(400, "text/plain; charset=utf-8", str(error).encode())
                return
            self.reply(200, "text/plain", b"ok")
            self.server.saved = True

        def log_message(self, *args) -> None:
            pass

    server = HTTPServer(("127.0.0.1", port), Handler)
    server.saved = False
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Clique les {len(POINTS)} points du terrain sur {url}", flush=True)
    if open_browser:
        webbrowser.open(url)
    while not server.saved:
        server.handle_request()
    server.server_close()
    print(f"Zone enregistrée : {out}")


def zone_path(video: Path) -> Path:
    return Path("data") / video.stem / "zone.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Clique le contour du terrain sur une image de la vidéo.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--at", type=float, default=0, help="instant de l'image à afficher, en secondes")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="n'ouvre pas le navigateur")
    args = parser.parse_args()
    if not args.video.exists():
        parser.error(f"vidéo introuvable : {args.video}")
    serve(frame_at(args.video, args.at), zone_path(args.video), args.port, not args.no_browser)


if __name__ == "__main__":
    main()
