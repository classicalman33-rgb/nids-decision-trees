#!/usr/bin/env python3
"""Télécharge NSL-KDD et UNSW-NB15 dans ``data/``.

Bot-IoT (plusieurs Go) n'est pas téléchargé automatiquement : voir data/README.md.

Usage :  python scripts/download_data.py
"""

import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

FILES = {
    "nsl_kdd/KDDTrain+.txt":
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain+.txt",
    "nsl_kdd/KDDTest+.txt":
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest+.txt",
    "unsw_nb15/UNSW_NB15_training-set.csv":
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/"
        "UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv",
    "unsw_nb15/UNSW_NB15_testing-set.csv":
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/"
        "UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv",
}


def main() -> int:
    for rel, url in FILES.items():
        dest = DATA / rel
        if dest.exists() and dest.stat().st_size > 0:
            print(f"[skip] {rel} déjà présent")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[get ] {rel}")
        try:
            urllib.request.urlretrieve(url, dest)
        except Exception as exc:  # noqa: BLE001
            print(f"  échec : {exc}\n  -> télécharge manuellement : {url}")
            return 1
        print(f"  {dest.stat().st_size / 1e6:.1f} Mo")
    print("Terminé.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
