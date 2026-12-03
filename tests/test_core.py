import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nids_trees import metrics as M  # noqa: E402
from nids_trees.data import NSL_ATTACK_FAMILY, _encode, to_binary  # noqa: E402


def test_to_binary():
    assert to_binary(["Normal", "DoS", "Probe"], "Normal").tolist() == [0, 1, 1]


def test_encode_unknown_category_is_minus_one():
    tr = pd.DataFrame({"a": ["x", "y"], "n": [1, 2]})
    te = pd.DataFrame({"a": ["x", "z"], "n": [3, 4]})
    _, te2 = _encode(tr, te, ["a"])
    assert te2["a"].tolist() == [0.0, -1.0]


def test_binary_rates():
    r = M.binary_rates([1, 1, 0, 0], [1, 0, 0, 1])
    assert r["detection_rate"] == 0.5 and r["false_alarm_rate"] == 0.5


def test_macro_f1_penalises_ignored_minority():
    y = ["a"] * 98 + ["b"] * 2
    s = M.summary(y, ["a"] * 100)
    assert s["accuracy"] == 0.98 and s["macro_f1"] < 0.5


def test_norm_confusion_rows_sum_to_one():
    cm = M.norm_confusion(["a", "a", "b"], ["a", "b", "b"], ["a", "b"])
    assert np.allclose(cm.sum(axis=1), 1)


def test_attack_family_map_covers_four_families():
    assert set(NSL_ATTACK_FAMILY.values()) == {"Normal", "DoS", "Probe", "R2L", "U2R"}
