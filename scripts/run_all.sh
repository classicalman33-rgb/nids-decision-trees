#!/usr/bin/env bash
# Rejoue toutes les expériences (≈ 6-8 min sur 2 coeurs).
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/download_data.py
for s in experiments/0[1-7]*.py; do
  echo "=== $s ==="
  python "$s" "$@" 2>&1 | tail -n 5
done
echo "=== experiments/08_novel_attacks_nsl_kdd.py (NSL-KDD uniquement) ==="
python experiments/08_novel_attacks_nsl_kdd.py 2>&1 | tail -n 5
