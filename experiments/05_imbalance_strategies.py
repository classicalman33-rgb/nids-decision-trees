"""05 - Remèdes classiques au déséquilibre appliqués à un arbre.

none      : arbre standard
balanced  : class_weight='balanced' (apprentissage sensible au coût, cf. article)
smote     : SMOTENC (sur-échantillonnage synthétique, appliqué au train seulement)
undersamp : sous-échantillonnage aléatoire de la classe majoritaire
"""
from _common import parse_datasets

import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTENC
from imblearn.under_sampling import RandomUnderSampler
from sklearn.tree import DecisionTreeClassifier

from nids_trees.config import SEED, TAB_DIR
from nids_trees.data import load_dataset
from nids_trees import metrics as M
from nids_trees.plotting import save

rows, recalls = [], {}
for name in parse_datasets():
    d = load_dataset(name)
    cat_idx = [d.feature_names.index(c) for c in d.categorical]
    strategies = {}

    strategies["none"] = (d.X_train, d.y_train, None)
    strategies["balanced"] = (d.X_train, d.y_train, "balanced")
    t0 = time.time()
    Xs, ys = SMOTENC(categorical_features=cat_idx, random_state=SEED).fit_resample(d.X_train, d.y_train)
    print(f"[{name}] SMOTENC : {len(d.y_train)} -> {len(ys)} lignes ({time.time()-t0:.0f}s)")
    strategies["smote"] = (Xs, ys, None)
    Xu, yu = RandomUnderSampler(random_state=SEED).fit_resample(d.X_train, d.y_train)
    strategies["undersampling"] = (Xu, yu, None)

    for sname, (X, y, cw) in strategies.items():
        clf = DecisionTreeClassifier(class_weight=cw, random_state=SEED).fit(X, y)
        pred = clf.predict(d.X_test)
        s = M.summary(d.y_test, pred)
        rows.append({"dataset": name, "strategy": sname, "n_train_used": len(y), **s})
        recalls[(name, sname)] = M.per_class(d.y_test, pred, d.class_names)["recall"]

res = pd.DataFrame(rows)
res.to_csv(TAB_DIR / "05_imbalance_strategies.csv", index=False)
print(res.round(4).to_string(index=False))

for name in parse_datasets():
    rec = pd.DataFrame({s: recalls[(name, s)] for (n, s) in recalls if n == name})
    rec.to_csv(TAB_DIR / f"05_recall_by_strategy_{name}.csv")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(rec)); w = 0.8 / rec.shape[1]
    for i, c in enumerate(rec.columns):
        ax.bar(x + i * w - 0.4 + w / 2, rec[c], w, label=c)
    ax.set_xticks(x, rec.index, rotation=30, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("rappel (test officiel)"); ax.legend(ncol=4)
    ax.set_title(f"{name} - rappel par classe selon la stratégie")
    save(fig, f"05_recall_by_strategy_{name}")
    print(f"\n{name}\n{rec.round(3)}")
