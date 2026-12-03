"""01 - Exploration : déséquilibre des classes et décalage train/test."""
from _common import parse_datasets

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from nids_trees.config import TAB_DIR
from nids_trees.data import load_dataset
from nids_trees.plotting import save

rows, shift_rows = [], []
for name in parse_datasets():
    d = load_dataset(name)
    ctr = d.y_train.value_counts().reindex(d.class_names).fillna(0).astype(int)
    cte = d.y_test.value_counts().reindex(d.class_names).fillna(0).astype(int)
    tab = pd.DataFrame({"train": ctr, "test": cte})
    tab["train_%"] = 100 * tab["train"] / tab["train"].sum()
    tab["test_%"] = 100 * tab["test"] / tab["test"].sum()
    tab.to_csv(TAB_DIR / f"01_class_distribution_{name}.csv")
    ir = ctr.max() / ctr[ctr > 0].min()
    rows.append({"dataset": name, "n_train": len(d.y_train), "n_test": len(d.y_test),
                 "n_features": d.X_train.shape[1], "n_classes": len(d.class_names),
                 "imbalance_ratio_train": round(ir, 1)})

    # --- figure : distribution (échelle log) train vs test
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(tab)); w = 0.4
    ax.bar(x - w / 2, tab["train_%"], w, label="train")
    ax.bar(x + w / 2, tab["test_%"], w, label="test")
    ax.set_yscale("log"); ax.set_xticks(x, tab.index, rotation=30, ha="right")
    ax.set_ylabel("% des échantillons (échelle log)")
    ax.set_title(f"{name} - distribution des classes, train vs test")
    ax.legend()
    save(fig, f"01_class_distribution_{name}")

    # --- NSL-KDD : attaques du test jamais vues à l'entraînement
    if d.fine_train is not None:
        seen = set(d.fine_train.unique())
        unseen_mask = ~d.fine_test.isin(seen)
        info = (d.fine_test[unseen_mask].value_counts().rename("n_test_samples")
                .to_frame().assign(family=lambda x: [
                    d.y_test[d.fine_test == a].iloc[0] for a in x.index]))
        info.to_csv(TAB_DIR / "01_nsl_kdd_unseen_attacks.csv")
        by_family = (pd.DataFrame({"unseen": d.y_test[unseen_mask].value_counts(),
                                   "total": d.y_test.value_counts()})
                     .fillna(0).astype(int))
        by_family["unseen_%"] = 100 * by_family["unseen"] / by_family["total"]
        by_family.to_csv(TAB_DIR / "01_nsl_kdd_unseen_by_family.csv")
        print(f"\nNSL-KDD : {unseen_mask.mean():.1%} du test = attaques absentes du train")
        print(by_family.round(1))

    # --- décalage de distribution par variable (KS) train vs test
    from scipy.stats import ks_2samp
    ks = {f: ks_2samp(d.X_train[f], d.X_test[f]).statistic for f in d.feature_names}
    ks = pd.Series(ks).sort_values(ascending=False)
    ks.rename("ks_statistic").to_csv(TAB_DIR / f"01_feature_shift_ks_{name}.csv")
    shift_rows.append({"dataset": name, "mean_KS": ks.mean(), "max_KS": ks.max(),
                       "top_shifted_feature": ks.index[0]})

pd.DataFrame(rows).to_csv(TAB_DIR / "01_dataset_overview.csv", index=False)
pd.DataFrame(shift_rows).to_csv(TAB_DIR / "01_shift_summary.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
print(pd.DataFrame(shift_rows).round(3).to_string(index=False))
