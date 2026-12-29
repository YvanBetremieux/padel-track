"""Les tests tournent déjà en parallèle, un groupe par cœur : chacun ne prend qu'un fil de calcul."""

import os

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
