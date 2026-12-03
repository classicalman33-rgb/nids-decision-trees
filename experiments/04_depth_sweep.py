"""04 - Effet de la profondeur : sous-apprentissage / sur-apprentissage.

Trois courbes de macro-F1 :
  * train               : erreur d'entraînement
  * validation interne  : 20 % du train tenu à part (même distribution)
  * test officiel       : distribution différente (réalité du déploiement)
"""
from _common import parse_datasets

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from nids_trees.config import SEED, TAB_DIR
from nids_trees.data import load_dataset
from nids_trees.plotting import save

DEPTHS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, None]
f1 = lambda y, p: f1_score(y, p, average="macro", zero_division=0)

for name in parse_datasets():
    d = load_dataset(name)
    Xa, Xv, ya, yv = train_test_split(d.X_train, d.y_train, test_size=0.2,
                                      stratify=d.y_train, random_state=SEED)
    rows = []
    for k in DEPTHS:
        clf = DecisionTreeClassifier(max_depth=k, random_state=SEED).fit(Xa, ya)
        rows.append({"max_depth": 99 if k is None else k,
                     "n_leaves": clf.get_n_leaves(),
                     "train": f1(ya, clf.predict(Xa)),
                     "validation_interne": f1(yv, clf.predict(Xv)),
                     "test_officiel": f1(d.y_test, clf.predict(d.X_test))})
    df = pd.DataFrame(rows)
    df.to_csv(TAB_DIR / f"04_depth_sweep_{name}.csv", index=False)
    print(f"\n=== {name} ===\n{df.round(3).to_string(index=False)}")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = range(len(df))
    for col, lab in [("train", "train"), ("validation_interne", "validation interne"),
                     ("test_officiel", "test officiel")]:
        ax.plot(xs, df[col], marker="o", label=lab)
    ax.set_xticks(xs, [("∞" if v == 99 else v) for v in df.max_depth])
    ax.set_xlabel("profondeur maximale"); ax.set_ylabel("macro-F1")
    ax.set_title(f"{name} - macro-F1 selon la profondeur"); ax.legend()
    save(fig, f"04_depth_sweep_{name}")
