"""08 - NSL-KDD : performance sur attaques VUES vs NON VUES à l'entraînement.

Le test officiel contient 17 % d'échantillons dont le type précis d'attaque
n'existe pas dans le train. On mesure l'effet directement.
"""
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

import _common  # noqa: F401
from nids_trees.config import SEED, TAB_DIR
from nids_trees.data import load_dataset, to_binary
from nids_trees import metrics as M

d = load_dataset("nsl_kdd")
clf = DecisionTreeClassifier(random_state=SEED).fit(d.X_train, d.y_train)
pred = clf.predict(d.X_test)

seen = d.fine_test.isin(set(d.fine_train.unique())).to_numpy()
y = d.y_test.to_numpy()
rows = []
for lab, mask in [("Normal + attaques déjà vues", seen), ("Attaques jamais vues (seules)", ~seen & (y != "Normal"))]:
    attack = mask & (y != "Normal")
    rows.append({"sous-ensemble": lab, "n": int(mask.sum()),
                 "accuracy": float((pred[mask] == y[mask]).mean()),
                 "détecté_comme_attaque": float((pred[attack] != "Normal").mean()) if attack.any() else float("nan")})
# rappel binaire (attaque vs normal) par famille, vues vs non vues
bin_rows = []
for fam in ["DoS", "Probe", "R2L", "U2R"]:
    for lab, m in [("vues", seen), ("non vues", ~seen)]:
        mk = (y == fam) & m
        if mk.sum():
            bin_rows.append({"famille": fam, "attaques": lab, "n": int(mk.sum()),
                             "rappel_exact (bonne famille)": float((pred[mk] == fam).mean()),
                             "détectée (≠ Normal)": float((pred[mk] != "Normal").mean())})
a, b = pd.DataFrame(rows), pd.DataFrame(bin_rows)
a.to_csv(TAB_DIR / "08_seen_vs_unseen_overall.csv", index=False)
b.to_csv(TAB_DIR / "08_seen_vs_unseen_by_family.csv", index=False)
print(a.round(4).to_string(index=False)); print(); print(b.round(4).to_string(index=False))

# métriques globales sur le sous-ensemble "vu uniquement"
print("\nTest restreint aux échantillons vus :", {k: round(v, 4) for k, v in M.summary(d.y_test[seen], pred[seen]).items()})
print("Test complet                         :", {k: round(v, 4) for k, v in M.summary(d.y_test, pred).items()})
pd.DataFrame([{"jeu": "test restreint (attaques vues)", **M.summary(d.y_test[seen], pred[seen])},
              {"jeu": "test complet", **M.summary(d.y_test, pred)}]).to_csv(
    TAB_DIR / "08_restricted_test_summary.csv", index=False)
