"""07 - Lisibilité et instabilité des arbres.

* arbre de profondeur 3 (règles lisibles) + importances des variables
* instabilité : 20 arbres entraînés sur des rééchantillonnages bootstrap du train
"""
from _common import parse_datasets

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

from nids_trees.config import SEED, TAB_DIR, RESULTS_DIR
from nids_trees.data import load_dataset
from nids_trees import metrics as M
from nids_trees.plotting import save

N_BOOT, TOP = 20, 5
stab_rows = []
for name in parse_datasets():
    d = load_dataset(name)

    # ---------- arbre lisible
    small = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(d.X_train, d.y_train)
    (RESULTS_DIR / f"07_rules_depth3_{name}.txt").write_text(
        export_text(small, feature_names=d.feature_names), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(small, feature_names=d.feature_names, class_names=small.classes_, filled=True,
              rounded=True, fontsize=7, ax=ax, impurity=False, proportion=True)
    save(fig, f"07_tree_depth3_{name}")
    s_small = M.summary(d.y_test, small.predict(d.X_test))

    # ---------- importances (arbre complet)
    full = DecisionTreeClassifier(random_state=SEED).fit(d.X_train, d.y_train)
    imp = pd.Series(full.feature_importances_, index=d.feature_names).sort_values(ascending=False)
    imp.rename("importance").to_csv(TAB_DIR / f"07_feature_importance_{name}.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    imp.head(15)[::-1].plot.barh(ax=ax, color="#2E5EAA")
    ax.set_title(f"{name} - 15 variables les plus importantes (arbre complet)")
    ax.set_xlabel("importance (réduction d'impureté)")
    save(fig, f"07_feature_importance_{name}")

    # ---------- instabilité bootstrap
    rng = np.random.default_rng(SEED)
    f1s, accs, tops, recs = [], [], [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(d.X_train), len(d.X_train))
        clf = DecisionTreeClassifier(random_state=int(rng.integers(1e9))).fit(
            d.X_train.iloc[idx], d.y_train.iloc[idx])
        pred = clf.predict(d.X_test)
        s = M.summary(d.y_test, pred)
        f1s.append(s["macro_f1"]); accs.append(s["accuracy"])
        recs.append(M.per_class(d.y_test, pred, d.class_names)["recall"])
        tops.append(set(pd.Series(clf.feature_importances_, index=d.feature_names)
                        .sort_values(ascending=False).index[:TOP]))
    jac = [len(a & b) / len(a | b) for i, a in enumerate(tops) for b in tops[i + 1:]]
    recdf = pd.DataFrame(recs)
    pd.DataFrame({"recall_mean": recdf.mean(), "recall_std": recdf.std(),
                  "recall_min": recdf.min(), "recall_max": recdf.max()}).to_csv(
        TAB_DIR / f"07_bootstrap_recall_{name}.csv")
    stab_rows.append({"dataset": name, "n_bootstrap": N_BOOT,
                      "acc_mean": np.mean(accs), "acc_std": np.std(accs, ddof=1),
                      "macroF1_mean": np.mean(f1s), "macroF1_std": np.std(f1s, ddof=1),
                      f"jaccard_top{TOP}_features": np.mean(jac),
                      "depth3_test_accuracy": s_small["accuracy"],
                      "depth3_test_macroF1": s_small["macro_f1"]})

    fig, ax = plt.subplots(figsize=(8, 4.2))
    mean, std = recdf.mean(), recdf.std()
    ax.bar(range(len(mean)), mean, yerr=std, capsize=3, color="#2E5EAA", alpha=0.85)
    ax.set_xticks(range(len(mean)), mean.index, rotation=30, ha="right"); ax.set_ylim(0, 1.05)
    ax.set_ylabel("rappel (moyenne ± écart-type)")
    ax.set_title(f"{name} - variabilité du rappel sur {N_BOOT} bootstraps")
    save(fig, f"07_bootstrap_recall_{name}")

res = pd.DataFrame(stab_rows)
res.to_csv(TAB_DIR / "07_stability_summary.csv", index=False)
print(res.round(4).to_string(index=False))
