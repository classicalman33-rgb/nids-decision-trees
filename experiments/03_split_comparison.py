"""03 - Même arbre, trois protocoles d'évaluation.

A. split aléatoire stratifié sur train+test regroupés (protocole "optimiste")
B. validation croisée 5 plis sur le train officiel seul
C. partition officielle (train -> test)  (protocole "réaliste")
Si A et B sont très supérieurs à C, le problème n'est pas l'arbre mais le
décalage de distribution entre train et test.
"""
from _common import parse_datasets

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier

from nids_trees.config import SEED, TAB_DIR
from nids_trees.data import load_dataset
from nids_trees import metrics as M
from nids_trees.plotting import save

rows = []
for name in parse_datasets():
    d = load_dataset(name)
    mk = lambda: DecisionTreeClassifier(random_state=SEED)

    # A. split aléatoire sur l'ensemble regroupé
    X, y = d.pooled()
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=SEED)
    pa = mk().fit(Xa, ya).predict(Xb)
    rows.append({"dataset": name, "protocol": "A. split aléatoire (pooled)", **M.summary(yb, pa)})

    # B. CV sur le train officiel
    pcv = cross_val_predict(mk(), d.X_train, d.y_train,
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    rows.append({"dataset": name, "protocol": "B. CV 5 plis (train officiel)",
                 **M.summary(d.y_train, pcv)})

    # C. partition officielle
    pc = mk().fit(d.X_train, d.y_train).predict(d.X_test)
    rows.append({"dataset": name, "protocol": "C. partition officielle", **M.summary(d.y_test, pc)})

    # rappel par classe : A vs C
    ra = M.per_class(yb, pa, d.class_names)["recall"]
    rc = M.per_class(d.y_test, pc, d.class_names)["recall"]
    cmp_ = pd.DataFrame({"recall_random_split": ra, "recall_official_split": rc})
    cmp_.to_csv(TAB_DIR / f"03_recall_by_protocol_{name}.csv")
    fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(cmp_)); w = 0.4
    ax.bar(x - w / 2, cmp_.iloc[:, 0], w, label="split aléatoire")
    ax.bar(x + w / 2, cmp_.iloc[:, 1], w, label="partition officielle")
    ax.set_xticks(x, cmp_.index, rotation=30, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("rappel"); ax.set_title(f"{name} - même arbre, deux protocoles"); ax.legend()
    save(fig, f"03_recall_by_protocol_{name}")

out = pd.DataFrame(rows)
out.to_csv(TAB_DIR / "03_protocol_comparison.csv", index=False)
print(out.round(4).to_string(index=False))
