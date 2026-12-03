"""06 - Arbre seul vs ensembles d'arbres.

Question : un modèle plus puissant règle-t-il le problème ?
"""
from _common import parse_datasets

import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

from nids_trees.config import SEED, TAB_DIR
from nids_trees.data import load_dataset
from nids_trees import metrics as M
from nids_trees.plotting import save

MODELS = {
    "Arbre (DT)": lambda: DecisionTreeClassifier(random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
    "RF équilibrée": lambda: RandomForestClassifier(n_estimators=100, class_weight="balanced_subsample",
                                                    n_jobs=-1, random_state=SEED),
    "Extra-Trees": lambda: ExtraTreesClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
    "Gradient Boosting": lambda: HistGradientBoostingClassifier(max_iter=100, random_state=SEED),
}

rows, recalls = [], {}
for name in parse_datasets():
    d = load_dataset(name)
    for mname, mk in MODELS.items():
        t0 = time.time()
        clf = mk().fit(d.X_train, d.y_train)
        pred = clf.predict(d.X_test)
        rows.append({"dataset": name, "model": mname, "fit_seconds": round(time.time() - t0, 1),
                     **M.summary(d.y_test, pred)})
        recalls[(name, mname)] = M.per_class(d.y_test, pred, d.class_names)["recall"]
        print(f"{name:10s} {mname:18s} acc={rows[-1]['accuracy']:.4f} macroF1={rows[-1]['macro_f1']:.4f}")

res = pd.DataFrame(rows)
res.to_csv(TAB_DIR / "06_ensembles.csv", index=False)

for name in parse_datasets():
    rec = pd.DataFrame({m: recalls[(name, m)] for (n, m) in recalls if n == name})
    rec.to_csv(TAB_DIR / f"06_recall_by_model_{name}.csv")
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(rec)); w = 0.8 / rec.shape[1]
    for i, c in enumerate(rec.columns):
        ax.bar(x + i * w - 0.4 + w / 2, rec[c], w, label=c)
    ax.set_xticks(x, rec.index, rotation=30, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("rappel (test officiel)"); ax.legend(ncol=3, fontsize=8)
    ax.set_title(f"{name} - rappel par classe, arbre vs ensembles")
    save(fig, f"06_recall_by_model_{name}")
