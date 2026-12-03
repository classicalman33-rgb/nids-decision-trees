"""Bootstrap commun : rend le paquet ``nids_trees`` importable sans installation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import argparse  # noqa: E402

from nids_trees.config import DEFAULT_DATASETS  # noqa: E402


def parse_datasets() -> list[str]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS,
                    help="nsl_kdd unsw_nb15 bot_iot")
    return ap.parse_args().datasets
