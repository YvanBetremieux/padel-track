#!/bin/zsh
# Double-clic pour lancer Padel Track sur Mac.
cd "${0:A:h}" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

if ! command -v uv >/dev/null; then
  echo "Padel Track a besoin de uv, un outil gratuit qui installe Python et le reste (https://docs.astral.sh/uv/)."
  read "answer?L'installer maintenant ? (o/n) "
  [[ "$answer" == [oOyY]* ]] || exit 1
  curl -LsSf https://astral.sh/uv/install.sh | sh || { read "?Échec de l'installation. Entrée pour fermer."; exit 1; }
fi

# Récupère la dernière version, si possible. Sans internet, on lance celle qui est là.
if [[ -d .git ]]; then
  git pull --ff-only --quiet 2>/dev/null
else
  echo "Copie téléchargée en ZIP : elle ne se met pas à jour toute seule. Pour ne plus avoir à la retélécharger :"
  echo "  git clone https://github.com/YvanBetremieux/padel-track.git ~/padel-track"
fi

[[ -d .venv ]] || echo "Première installation : quelques minutes, plusieurs centaines de Mo."
uv run --no-dev python -m padel "$@" || read "?Padel Track s'est arrêté sur une erreur. Entrée pour fermer."
