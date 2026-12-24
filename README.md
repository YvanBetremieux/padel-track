# padel-track

Analyse locale de vidéos de padel. Rien ne sort de la machine : seuls les poids du modèle sont téléchargés, au premier lancement.

## Détection des joueurs

Il faut [uv](https://docs.astral.sh/uv/) (`brew install uv`). Les commandes se lancent depuis la racine du dépôt.

1. Cliquer une fois le contour du terrain (6 points, dans le navigateur) :

   ```bash
   uv run python -m padel.zone videos/video.mp4
   ```

2. Analyser 1 min :

   ```bash
   uv run python -m padel.detect videos/video.mp4 --duration 60
   ```

Résultats dans `data/<nom de la vidéo>/<modèle>/` :

- `joueurs.mp4` : vidéo annotée
- `joueurs.jsonl` : une ligne par image analysée, avec le temps réel en secondes et les boîtes en pixels de la vidéo d'origine
- `rapport.json` : vitesse par étape et part des images où les 4 joueurs sont trouvés

Options utiles : `--model small`, `--half` (float16), `--fps 0` (toutes les images, 10 par seconde par défaut), `--start 120`.

## Tests

```bash
uv run pytest
```
