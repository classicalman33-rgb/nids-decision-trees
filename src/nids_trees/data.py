"""Chargement et pré-traitement des jeux de données NIDS.

Trois jeux sont supportés (ceux de l'article Mulyanto et al., Symmetry 2021) :

* ``nsl_kdd``   : partition officielle KDDTrain+ / KDDTest+ (5 classes)
* ``unsw_nb15`` : partition officielle training-set / testing-set (10 classes)
* ``bot_iot``   : à télécharger manuellement (très volumineux), 5 classes

Principe de pré-traitement (volontairement minimal, c'est l'objet de l'étude) :
les variables catégorielles sont encodées en entiers (``OrdinalEncoder`` ajusté
sur le train uniquement), aucune normalisation (inutile pour des arbres).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import OrdinalEncoder

from .config import DATA_DIR

# --------------------------------------------------------------------------- #
# NSL-KDD
# --------------------------------------------------------------------------- #
NSL_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

NSL_ATTACK_FAMILY = {
    "normal": "Normal",
    # DoS
    **{a: "DoS" for a in ["back", "land", "neptune", "pod", "smurf", "teardrop",
                          "apache2", "udpstorm", "processtable", "worm", "mailbomb"]},
    # Probe
    **{a: "Probe" for a in ["satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"]},
    # R2L
    **{a: "R2L" for a in ["guess_passwd", "ftp_write", "imap", "phf", "multihop",
                          "warezmaster", "warezclient", "spy", "xlock", "xsnoop",
                          "snmpguess", "snmpgetattack", "httptunnel", "sendmail",
                          "named"]},
    # U2R
    **{a: "U2R" for a in ["buffer_overflow", "loadmodule", "rootkit", "perl",
                          "sqlattack", "xterm", "ps"]},
}


@dataclass
class Dataset:
    """Conteneur d'un jeu de données prêt pour scikit-learn."""

    name: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    normal_label: str
    class_names: list[str]
    categorical: list[str] = field(default_factory=list)
    # Étiquettes fines (ex. nom exact de l'attaque NSL-KDD), si disponibles
    fine_train: pd.Series | None = None
    fine_test: pd.Series | None = None

    @property
    def feature_names(self) -> list[str]:
        return list(self.X_train.columns)

    def pooled(self) -> tuple[pd.DataFrame, pd.Series]:
        """Train + test concaténés (pour les découpages aléatoires)."""
        X = pd.concat([self.X_train, self.X_test], ignore_index=True)
        y = pd.concat([self.y_train, self.y_test], ignore_index=True)
        return X, y


def to_binary(y: pd.Series | np.ndarray, normal_label: str) -> np.ndarray:
    """1 = attaque, 0 = trafic normal."""
    return (np.asarray(y) != normal_label).astype(int)


def _encode(X_train: pd.DataFrame, X_test: pd.DataFrame, cat_cols: list[str]):
    """Encodage ordinal ajusté sur le train ; modalités inconnues -> -1."""
    X_train, X_test = X_train.copy(), X_test.copy()
    if cat_cols:
        enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        X_train[cat_cols] = enc.fit_transform(X_train[cat_cols].astype(str))
        X_test[cat_cols] = enc.transform(X_test[cat_cols].astype(str))
    return X_train.astype(float), X_test.astype(float)


def _ordered_classes(y_train: pd.Series, normal_label: str) -> list[str]:
    others = sorted(c for c in y_train.unique() if c != normal_label)
    return [normal_label] + others


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def load_nsl_kdd(data_dir: Path = DATA_DIR) -> Dataset:
    tr = pd.read_csv(data_dir / "nsl_kdd" / "KDDTrain+.txt", header=None, names=NSL_COLUMNS)
    te = pd.read_csv(data_dir / "nsl_kdd" / "KDDTest+.txt", header=None, names=NSL_COLUMNS)
    fine_tr, fine_te = tr.pop("label"), te.pop("label")
    tr, te = tr.drop(columns="difficulty"), te.drop(columns="difficulty")
    y_tr = fine_tr.map(NSL_ATTACK_FAMILY)
    y_te = fine_te.map(NSL_ATTACK_FAMILY)
    if y_tr.isna().any() or y_te.isna().any():
        missing = set(fine_tr[y_tr.isna()]) | set(fine_te[y_te.isna()])
        raise ValueError(f"Attaques NSL-KDD sans famille connue : {missing}")
    cats = ["protocol_type", "service", "flag"]
    Xtr, Xte = _encode(tr, te, cats)
    return Dataset("nsl_kdd", Xtr, y_tr, Xte, y_te, "Normal",
                   _ordered_classes(y_tr, "Normal"), cats, fine_tr, fine_te)


def load_unsw_nb15(data_dir: Path = DATA_DIR) -> Dataset:
    tr = pd.read_csv(data_dir / "unsw_nb15" / "UNSW_NB15_training-set.csv", encoding="utf-8-sig")
    te = pd.read_csv(data_dir / "unsw_nb15" / "UNSW_NB15_testing-set.csv", encoding="utf-8-sig")
    y_tr, y_te = tr["attack_cat"].str.strip(), te["attack_cat"].str.strip()
    drop = [c for c in ("id", "attack_cat", "label") if c in tr.columns]
    tr, te = tr.drop(columns=drop), te.drop(columns=drop)
    cats = ["proto", "service", "state"]
    Xtr, Xte = _encode(tr, te, cats)
    return Dataset("unsw_nb15", Xtr, y_tr, Xte, y_te, "Normal",
                   _ordered_classes(y_tr, "Normal"), cats)


# Colonnes d'identifiants / fuites à retirer de Bot-IoT
_BOT_DROP = {"pkSeqID", "stime", "ltime", "seq", "saddr", "daddr", "sport",
             "dport", "attack", "subcategory", "category", "Unnamed: 0"}


def load_bot_iot(data_dir: Path = DATA_DIR, test_size: float = 0.3, seed: int = 42) -> Dataset:
    """Bot-IoT : lit tous les CSV de ``data/bot_iot/``.

    Le jeu n'a pas de partition officielle : on réalise un découpage stratifié
    70/30. ``category`` (Normal, DDoS, DoS, Reconnaissance, Theft) sert de cible.
    """
    from sklearn.model_selection import train_test_split

    files = sorted((data_dir / "bot_iot").glob("*.csv"))
    if not files:
        raise FileNotFoundError(
            "Aucun CSV dans data/bot_iot/. Voir data/README.md pour le téléchargement."
        )
    df = pd.concat((pd.read_csv(f, low_memory=False) for f in files), ignore_index=True)
    y = df["category"].astype(str).str.strip()
    X = df.drop(columns=[c for c in df.columns if c in _BOT_DROP])
    cats = [c for c in X.columns if X[c].dtype == object]
    for c in X.columns.difference(cats):
        X[c] = pd.to_numeric(X[c], errors="coerce")
    X = X.fillna(0)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, stratify=y,
                                          random_state=seed)
    Xtr, Xte = _encode(Xtr, Xte, cats)
    return Dataset("bot_iot", Xtr, ytr.reset_index(drop=True), Xte,
                   yte.reset_index(drop=True), "Normal",
                   _ordered_classes(ytr, "Normal"), cats)


LOADERS = {"nsl_kdd": load_nsl_kdd, "unsw_nb15": load_unsw_nb15, "bot_iot": load_bot_iot}


def load_dataset(name: str) -> Dataset:
    if name not in LOADERS:
        raise KeyError(f"Dataset inconnu : {name} (choix : {list(LOADERS)})")
    return LOADERS[name]()
