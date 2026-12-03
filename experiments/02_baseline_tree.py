"""02 - Arbre de décision de base sur la partition OFFICIELLE train/test."""
from _common import parse_datasets

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

from nids_trees.config import SEED, TAB_DIR
from nids_trees.data import load_dataset, to_binary
from nids_trees import metrics as M
from nids_trees.plotting import heatmap, save

glob_rows = []
for name in parse_datasets():
    d = load_dataset(name)

    # ---------------- multiclasse
    clf = DecisionTreeClassifier(random_state=SEED).fit(d.X_train, d.y_train)
    p_tr, p_te = clf.predict(d.X_train), clf.predict(d.X_test)
    s_tr, s_te = M.summary(d.y_train, p_tr), M.summary(d.y_test, p_te)
    glob_rows.append({"dataset": name, "task": "multiclass", "depth": clf.get_depth(),
                      "n_leaves": clf.get_n_leaves(),
                      **{f"train_{k}": v for k, v in s_tr.items()},
                      **{f"test_{k}": v for k, v in s_te.items()}})
    pc = M.per_class(d.y_test, p_te, d.class_names)
    pc.to_csv(TAB_DIR / f"02_per_class_{name}.csv")
    cm = M.norm_confusion(d.y_test, p_te, d.class_names)
    cm.to_csv(TAB_DIR / f"02_confusion_{name}.csv")

    fig, ax = plt.subplots(figsize=(0.75 * len(d.class_names) + 3, 0.65 * len(d.class_names) + 2.5))
    heatmap(ax, cm, f"{name} - arbre non élagué (rappel par classe sur la diagonale)")
    save(fig, f"02_confusion_{name}")

    # ---------------- binaire (normal vs attaque)
    yb_tr, yb_te = to_binary(d.y_train, d.normal_label), to_binary(d.y_test, d.normal_label)
    clf_b = DecisionTreeClassifier(random_state=SEED).fit(d.X_train, yb_tr)
    pb_tr, pb_te = clf_b.predict(d.X_train), clf_b.predict(d.X_test)
    glob_rows.append({"dataset": name, "task": "binary", "depth": clf_b.get_depth(),
                      "n_leaves": clf_b.get_n_leaves(),
                      **{f"train_{k}": v for k, v in M.summary(yb_tr, pb_tr).items()},
                      **{f"test_{k}": v for k, v in M.summary(yb_te, pb_te).items()},
                      **{f"test_{k}": v for k, v in M.binary_rates(yb_te, pb_te).items()}})
    print(f"\n=== {name} ===")
    print(pc.round(3))

out = pd.DataFrame(glob_rows)
out.to_csv(TAB_DIR / "02_baseline_summary.csv", index=False)
print(out.round(4).T.to_string())
