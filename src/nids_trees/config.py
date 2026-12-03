"""Chemins et constantes globales (une seule source de vérité)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TAB_DIR = RESULTS_DIR / "tables"

SEED = 42

# Datasets réellement exécutés par défaut. Bot-IoT est supporté mais doit être
# téléchargé manuellement (voir data/README.md).
DEFAULT_DATASETS = ["nsl_kdd", "unsw_nb15"]

for _d in (DATA_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)
