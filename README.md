# Pourquoi les arbres de décision échouent sur la détection d'intrusions réseau

Étude expérimentale reproductible sur **NSL-KDD** et **UNSW-NB15** : on entraîne des arbres de décision (et quelques ensembles d'arbres) sur des jeux de données NIDS classiques pour comprendre *où* et *pourquoi* ils échouent.

Ce dépôt accompagne la lecture de l'article *Mulyanto et al., « Effectiveness of Focal Loss for Minority Classification in Network Intrusion Detection Systems », Symmetry 2021, 13(1), 4*, qui travaille sur NSL-KDD, UNSW-NB15 et Bot-IoT et montre que les modèles NIDS souffrent du déséquilibre des classes.

> **Réponse courte.** Un arbre de décision obtient 99,99 % d'accuracy à l'entraînement, mais seulement 76 % (NSL-KDD) et 73 % (UNSW-NB15) sur le jeu de test officiel, avec un macro-F1 d'environ 0,5. Le problème n'est pas l'arbre lui-même : c'est la combinaison **(1) classes très déséquilibrées, (2) décalage de distribution entre train et test (dont des attaques jamais vues), (3) forte variance de l'arbre**. Aucune astuce simple (élagage, SMOTE, pondération, forêts) ne le résout.

---

## Sommaire

1. [Organisation du dépôt](#1-organisation-du-dépôt)
2. [Installation et reproduction](#2-installation-et-reproduction)
3. [Les données](#3-les-données)
4. [Résultats et interprétations](#4-résultats-et-interprétations)
   - [4.1 Arbre de base](#41-arbre-de-base--un-écart-énorme-train--test)
   - [4.2 Le protocole d'évaluation change tout](#42-le-protocole-dévaluation-change-tout)
   - [4.3 Profondeur de l'arbre](#43-profondeur-de-larbre)
   - [4.4 Attaques jamais vues (NSL-KDD)](#44-attaques-jamais-vues-nsl-kdd)
   - [4.5 Remèdes au déséquilibre](#45-remèdes-au-déséquilibre--smote-pondération-sous-échantillonnage)
   - [4.6 Ensembles d'arbres](#46-ensembles-darbres)
   - [4.7 Lisibilité et instabilité](#47-lisibilité-et-instabilité)
5. [Synthèse : pourquoi les arbres échouent](#5-synthèse--pourquoi-les-arbres-échouent)
6. [Limites de l'étude](#6-limites-de-létude)
7. [Pistes et lien avec le projet PINN](#7-pistes-et-lien-avec-le-projet-pinn)

---

## 1. Organisation du dépôt

```
nids-decision-trees/
├── README.md                   <- ce fichier (résultats + interprétations)
├── requirements.txt
├── Makefile                    <- make install | data | test | all
├── data/
│   └── README.md               <- où placer / télécharger les données (fichiers bruts ignorés par git)
├── src/nids_trees/             <- code réutilisable
│   ├── config.py               <- chemins, graine (SEED = 42)
│   ├── data.py                 <- chargement + pré-traitement des 3 datasets
│   ├── metrics.py              <- macro-F1, rappel par classe, taux de fausses alarmes...
│   └── plotting.py             <- style graphique commun
├── scripts/
│   ├── download_data.py        <- télécharge NSL-KDD et UNSW-NB15
│   └── run_all.sh              <- rejoue toutes les expériences
├── experiments/                <- une expérience = un script numéroté
│   ├── 01_eda.py                       déséquilibre, décalage train/test
│   ├── 02_baseline_tree.py             arbre de base, binaire et multiclasse
│   ├── 03_split_comparison.py          split aléatoire vs CV vs partition officielle
│   ├── 04_depth_sweep.py               profondeur : sous/sur-apprentissage
│   ├── 05_imbalance_strategies.py      pondération, SMOTE, sous-échantillonnage
│   ├── 06_ensembles.py                 RF, Extra-Trees, Gradient Boosting
│   ├── 07_interpretability_stability.py règles lisibles, importances, bootstrap
│   └── 08_novel_attacks_nsl_kdd.py     attaques vues vs jamais vues
├── results/
│   ├── tables/                 <- tous les CSV (cités dans ce README)
│   ├── figures/                <- toutes les figures PNG
│   └── 07_rules_depth3_*.txt   <- règles textuelles des arbres de profondeur 3
└── tests/test_core.py          <- tests unitaires (pytest)
```

Chaque script est autonome, écrit ses tables dans `results/tables/` et ses figures dans `results/figures/`.

## 2. Installation et reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py       # ~70 Mo
pytest -q                             # 6 tests
bash scripts/run_all.sh               # ~6-8 min sur 2 coeurs (SMOTE est la partie lente)
# ou une expérience seule :
python experiments/02_baseline_tree.py
```

Les résultats ci-dessous ont été produits avec Python 3.13.18, scikit-learn 1.9.1, pandas 3.0.5, imbalanced-learn 0.14.2, `random_state=42` partout. Les arbres sont déterministes à graine fixée ; les chiffres exacts peuvent légèrement varier avec une autre version de scikit-learn.

## 3. Les données

| | NSL-KDD | UNSW-NB15 |
|---|---|---|
| Train / Test (partition **officielle**) | 125 973 / 22 544 | 175 341 / 82 332 |
| Total | 148 517 | 257 673 |
| Variables | 41 | 42 |
| Classes | 5 : Normal, DoS, Probe, R2L, U2R | 10 : Normal + 9 familles d'attaques |
| Ratio de déséquilibre (train, plus grande / plus petite classe) | 1 295 : 1 (Normal 67 343 vs U2R 52) | 431 : 1 (Normal 56 000 vs Worms 130) |

Les totaux (148 517 et 257 673) coïncident avec ceux du tableau 1 de l'article. Les ratios diffèrent de ceux de l'article (647 et 534) parce que l'article les calcule sur l'ensemble train+test regroupé, alors qu'on les calcule ici sur le train seul.

**Pré-traitement volontairement minimal** : encodage ordinal des 3 variables catégorielles (ajusté sur le train, modalités inconnues → -1), pas de normalisation (inutile pour des arbres), aucune sélection de variables. Les identifiants (`id`) et étiquettes (`label`, `attack_cat`) sont retirés des variables explicatives.

![Distribution NSL-KDD](results/figures/01_class_distribution_nsl_kdd.png)
![Distribution UNSW-NB15](results/figures/01_class_distribution_unsw_nb15.png)

*Échelle logarithmique : R2L (995 exemples) et U2R (52) dans NSL-KDD, Worms (130) et Shellcode (1 133) dans UNSW-NB15 sont quasi invisibles face aux classes majoritaires. On note aussi que la **distribution change entre train et test** (ex. R2L passe de 0,8 % à 12,8 % des échantillons).*

Décalage de distribution des variables (statistique de Kolmogorov-Smirnov train vs test, `results/tables/01_shift_summary.csv`) : KS moyen de 0,071 pour NSL-KDD (max 0,226 sur `dst_host_rerror_rate`) et 0,052 pour UNSW-NB15 (max 0,113 sur `sinpkt`).

---

## 4. Résultats et interprétations

### 4.1 Arbre de base : un écart énorme train → test

`DecisionTreeClassifier(random_state=42)`, sans aucune contrainte (`02_baseline_tree.py`).

| Dataset | Tâche | Profondeur | Feuilles | Accuracy train | **Accuracy test** | **Macro-F1 test** | Balanced acc. test |
|---|---|---|---|---|---|---|---|
| NSL-KDD | multiclasse (5) | 31 | 357 | 0,9999 | **0,7615** | **0,541** | 0,527 |
| NSL-KDD | binaire | 23 | 284 | 0,9999 | 0,7887 | 0,788 | 0,811 |
| UNSW-NB15 | multiclasse (10) | 48 | 10 990 | 0,9075 | **0,7335** | **0,490** | 0,523 |
| UNSW-NB15 | binaire | 42 | 5 665 | 0,9982 | 0,8648 | 0,860 | 0,854 |

Binaire (attaque vs normal) sur le test :

| Dataset | Taux de détection | Taux de fausses alarmes | Attaques manquées |
|---|---|---|---|
| NSL-KDD | 65,1 % | 3,0 % | **34,9 %** |
| UNSW-NB15 | 95,7 % | **24,8 %** | 4,3 % |

**Interprétation.**
- L'arbre mémorise le train (≈ 100 %) mais ne généralise pas : −24 points d'accuracy sur NSL-KDD.
- Deux symptômes opposés : sur NSL-KDD, l'arbre **laisse passer 35 % des attaques** (il les classe « normal ») ; sur UNSW-NB15, il détecte presque tout mais **déclenche une fausse alarme sur un quart du trafic normal**, ce qui est inutilisable en production.
- L'accuracy (0,76) cache le vrai problème. Le macro-F1 (0,54 / 0,49) et la balanced accuracy (0,53 / 0,52) révèlent que **le modèle ignore la moitié des classes**.

Rappel par classe sur le test (`results/tables/02_per_class_*.csv`) :

| NSL-KDD | Précision | **Rappel** | F1 | Support | | UNSW-NB15 | **Rappel** | Support |
|---|---|---|---|---|---|---|---|---|
| Normal | 0,684 | 0,966 | 0,801 | 9 711 | | Generic | 0,976 | 18 871 |
| DoS | 0,952 | 0,828 | 0,886 | 7 460 | | Reconnaissance | 0,792 | 3 496 |
| Probe | 0,673 | 0,596 | 0,632 | 2 421 | | Normal | 0,749 | 37 000 |
| **R2L** | 0,893 | **0,052** | 0,098 | 2 885 | | Exploits | 0,683 | 11 132 |
| **U2R** | 0,542 | **0,194** | 0,286 | 67 | | Shellcode | 0,683 | 378 |
| | | | | | | Worms | 0,545 | 44 |
| | | | | | | Fuzzers | 0,457 | 6 062 |
| | | | | | | **Analysis** | **0,087** | 677 |
| | | | | | | **Backdoor** | **0,081** | 583 |
| | | | | | | **DoS** | **0,177** | 4 089 |

R2L est prédit avec une bonne précision (0,89) mais presque jamais (rappel 5 %) : **quand l'arbre dit R2L il a raison, mais il en rate 95 %**. Sur UNSW-NB15, Analysis, Backdoor et DoS sont absorbés par *Exploits* :

![Confusion UNSW-NB15](results/figures/02_confusion_unsw_nb15.png)

*Lecture : les lignes Analysis, Backdoor et DoS ont l'essentiel de leur masse dans la colonne « Exploits ». Ces classes se ressemblent dans l'espace des variables et l'arbre, qui coupe par seuils, ne parvient pas à les séparer. Les Fuzzers sont confondus avec Normal (22 %), d'où les fausses alarmes inversées.*

![Confusion NSL-KDD](results/figures/02_confusion_nsl_kdd.png)

### 4.2 Le protocole d'évaluation change tout

Même arbre, trois protocoles (`03_split_comparison.py`) : **A** split aléatoire 70/30 sur train+test regroupés ; **B** validation croisée 5 plis sur le train officiel ; **C** partition officielle.

| Dataset | Protocole | Accuracy | Macro-F1 |
|---|---|---|---|
| NSL-KDD | A. split aléatoire | 0,9943 | 0,909 |
| NSL-KDD | B. CV 5 plis (train) | 0,9975 | 0,907 |
| NSL-KDD | **C. partition officielle** | **0,7615** | **0,541** |
| UNSW-NB15 | A. split aléatoire | 0,8055 | 0,571 |
| UNSW-NB15 | B. CV 5 plis (train) | 0,8090 | 0,603 |
| UNSW-NB15 | **C. partition officielle** | **0,7335** | **0,490** |

Rappel R2L (NSL-KDD) : **93,7 %** en split aléatoire contre **5,2 %** sur la partition officielle.

![Rappel selon le protocole](results/figures/03_recall_by_protocol_nsl_kdd.png)

**Interprétation.**
- Sur NSL-KDD, **le même arbre passe de 99,4 % à 76 %** uniquement en changeant la façon de découper les données. Les articles qui rapportent > 99 % sur NSL-KDD utilisent presque toujours un split aléatoire : ce chiffre mesure la capacité à interpoler à l'intérieur d'une même distribution, pas celle à détecter de nouvelles attaques.
- Dans un split aléatoire, des connexions quasi identiques (mêmes attaques répétées) se retrouvent des deux côtés : c'est une forme de fuite de données.
- Sur UNSW-NB15, l'écart est plus faible (0,81 → 0,73) mais **même en split aléatoire le macro-F1 plafonne à ~0,57-0,60** : une partie de la difficulté est donc *intrinsèque* (classes qui se chevauchent : Analysis/Backdoor/DoS/Exploits) et pas seulement due au décalage.

### 4.3 Profondeur de l'arbre

Macro-F1 selon `max_depth` (`04_depth_sweep.py` ; validation interne = 20 % du train tenu à part).

| max_depth | NSL-KDD train | NSL-KDD valid. interne | **NSL-KDD test** | UNSW train | UNSW valid. interne | **UNSW test** |
|---|---|---|---|---|---|---|
| 3 | 0,562 | 0,563 | 0,456 | 0,237 | 0,238 | 0,173 |
| 6 | 0,869 | 0,891 | 0,498 | 0,397 | 0,396 | 0,320 |
| 10 | 0,938 | 0,931 | 0,507 | 0,545 | 0,547 | 0,435 |
| 15 | 0,979 | 0,943 | 0,538 | 0,655 | 0,627 | **0,493** |
| 20 | 0,994 | 0,923 | **0,567** | 0,724 | 0,606 | 0,476 |
| ∞ | 1,000 | 0,929 | 0,542 | 0,803 | 0,600 | 0,465 |

![Profondeur NSL-KDD](results/figures/04_depth_sweep_nsl_kdd.png)
![Profondeur UNSW-NB15](results/figures/04_depth_sweep_unsw_nb15.png)

**Interprétation.**
- Sur NSL-KDD la validation interne monte à ~0,93 dès la profondeur 10 : **un ingénieur qui valide en interne conclurait que l'arbre est excellent**. Le test officiel reste à 0,50-0,57 : l'écart de ~0,4 point de macro-F1 ne se comble avec aucune profondeur.
- Sur UNSW-NB15 le sur-apprentissage classique apparaît (validation interne maximale vers la profondeur 15 puis baisse), mais le test reste sous la validation à toute profondeur.
- Élaguer aide peu : le meilleur test (0,567 / 0,493) reste très loin de ce que suggère la validation. **Le réglage d'hyperparamètres par validation croisée est donc trompeur** quand train et test ne suivent pas la même distribution.
- Un arbre de profondeur 3 (lisible) tombe à 0,456 / 0,173 : trop simple pour 5 ou 10 classes.

### 4.4 Attaques jamais vues (NSL-KDD)

Le test NSL-KDD contient **3 750 échantillons (16,6 %) dont le type exact d'attaque n'existe pas dans le train** (ex. `mscan` : 996 ; `apache2` : 737 ; `processtable` : 685 ; `snmpguess` : 331 ; `saint` : 319 ; `mailbomb` : 293). Part non vue par famille : Probe 54 %, U2R 45 %, R2L 24 %, DoS 23 % (`08_novel_attacks_nsl_kdd.py`).

| Famille | Attaques vues : rappel exact | Attaques vues : détectées (≠ Normal) | **Non vues : rappel exact** | **Non vues : détectées** |
|---|---|---|---|---|
| DoS | 97,6 % | 98,8 % | 33,4 % | 38,5 % |
| Probe | 99,4 % | 99,7 % | 26,2 % | 44,2 % |
| R2L | 6,8 % | 20,8 % | **0,0 %** | **0,7 %** |
| U2R | 13,5 % | 27,0 % | 26,7 % | 33,3 % |

Test restreint aux échantillons dont l'attaque a été vue : accuracy 0,864, macro-F1 0,600 (contre 0,762 / 0,541 sur le test complet).

**Interprétation.**
- Sur les attaques déjà vues, DoS et Probe sont quasi parfaitement reconnus (> 97 %). Sur celles jamais vues, le rappel s'effondre à ~26-33 %.
- Un arbre n'a **aucune notion de « je ne connais pas ceci »** : un exemple nouveau tombe dans une feuille existante, et comme la majorité des feuilles de la région « faible activité » sont étiquetées Normal, il est classé *Normal*. C'est la cause directe des attaques manquées de la section 4.1.
- Même en retirant ces attaques inconnues, R2L reste très mal détecté (rappel 6,8 %) : l'inconnu n'explique pas tout, le manque d'exemples d'entraînement et le chevauchement avec le trafic normal comptent aussi.

### 4.5 Remèdes au déséquilibre : SMOTE, pondération, sous-échantillonnage

Appliqués au train seulement, évalués sur le test officiel (`05_imbalance_strategies.py`).

| Dataset | Stratégie | Lignes d'entraînement | Accuracy | Balanced acc. | **Macro-F1** |
|---|---|---|---|---|---|
| NSL-KDD | aucune | 125 973 | 0,7615 | 0,527 | 0,541 |
| NSL-KDD | `class_weight='balanced'` | 125 973 | 0,7551 | 0,517 | 0,517 |
| NSL-KDD | SMOTE-NC | 336 715 | 0,7738 | 0,592 | **0,545** |
| NSL-KDD | sous-échantillonnage | 260 | 0,6678 | 0,538 | 0,454 |
| UNSW-NB15 | aucune | 175 341 | 0,7335 | 0,523 | **0,490** |
| UNSW-NB15 | `class_weight='balanced'` | 175 341 | 0,7283 | 0,554 | 0,489 |
| UNSW-NB15 | SMOTE-NC | 560 000 | 0,7171 | 0,535 | 0,468 |
| UNSW-NB15 | sous-échantillonnage | 1 300 | 0,6397 | 0,560 | 0,379 |

Rappels par classe sur NSL-KDD (`05_recall_by_strategy_nsl_kdd.csv`) :

| | aucune | pondération | SMOTE | sous-éch. |
|---|---|---|---|---|
| R2L | 0,052 | 0,012 | 0,077 | 0,048 |
| U2R | 0,194 | 0,134 | **0,418** | **0,478** |
| Probe | 0,596 | 0,670 | 0,670 | 0,649 |

![Stratégies](results/figures/05_recall_by_strategy_nsl_kdd.png)

**Interprétation.**
- **Aucune stratégie n'améliore sensiblement le macro-F1** (0,541 → 0,545 au mieux sur NSL-KDD ; elles le dégradent sur UNSW-NB15). Les gains ponctuels (U2R 0,19 → 0,42 avec SMOTE ; Backdoor 0,08 → 0,58 avec la pondération sur UNSW) se paient ailleurs (plus de fausses alarmes, accuracy en baisse).
- R2L reste à 1-8 % quelle que soit la méthode : **rééquilibrer les effectifs ne crée pas d'information**. SMOTE interpole entre les 995 exemples R2L du train ; or les R2L du test sont d'un autre type (`snmpguess`, `httptunnel`…) donc loin de ces interpolations.
- Le sous-échantillonnage jette 99,8 % des données (260 lignes) : la précision s'effondre.
- Ces résultats rejoignent le constat de l'article (SMOTE seul laisse un F1 insuffisant) et motivent son approche par **coût sensible** (focal loss) côté réseaux de neurones. Nous n'avons *pas* testé la focal loss ici : le dépôt ne couvre que les arbres.

### 4.6 Ensembles d'arbres

Un modèle plus puissant règle-t-il le problème ? (`06_ensembles.py`, 100 arbres, une graine.)

| Modèle | NSL-KDD acc. | NSL-KDD **macro-F1** | UNSW acc. | UNSW **macro-F1** |
|---|---|---|---|---|
| Arbre seul | 0,7615 | 0,541 | 0,7335 | 0,490 |
| Random Forest | 0,7500 | 0,504 | 0,7543 | 0,470 |
| RF `balanced_subsample` | 0,7433 | 0,486 | 0,7509 | **0,510** |
| Extra-Trees | 0,7569 | 0,535 | 0,7522 | 0,476 |
| Gradient Boosting (HistGB) | 0,7657 | **0,606** | 0,7597 | 0,452 |

![Rappel par modèle](results/figures/06_recall_by_model_nsl_kdd.png)

**Interprétation.**
- Les forêts gagnent 1-2 points d'accuracy sur UNSW-NB15 mais **pas de macro-F1** : elles améliorent les classes déjà bien traitées (Exploits 0,68 → 0,78-0,84, Fuzzers 0,46 → 0,54-0,60) et aggravent parfois les petites (Worms 0,55 → 0,16 pour RF et Extra-Trees ; U2R 0,19 → 0,03 pour RF).
- Le seul gain net est le gradient boosting sur NSL-KDD (macro-F1 0,606 ; R2L 0,16 ; U2R 0,37), mais il perd sur UNSW-NB15 : **aucun modèle n'est meilleur partout**.
- Moyenner des arbres réduit la *variance* mais pas le *biais dû au décalage* : tous les arbres apprennent la même distribution d'entraînement. Rappel : une seule graine ici, les écarts de ±0,03 sont dans le bruit (cf. 4.7).

### 4.7 Lisibilité et instabilité

**Arbre de profondeur 3** (règles complètes dans `results/07_rules_depth3_*.txt`) :

![Arbre profondeur 3](results/figures/07_tree_depth3_nsl_kdd.png)

Sur NSL-KDD l'arbre n'utilise que `src_bytes`, `count`, `protocol_type`, `dst_host_*`, `num_compromised` et **ne prédit jamais R2L ni U2R** : les feuilles ne sont gagnées que par Normal, DoS et Probe. C'est la conséquence directe de l'algorithme : la découpe est gloutonne, elle maximise la réduction d'impureté globale, donc ce sont les classes volumineuses qui décident des premières coupes. Une classe de 52 exemples sur 125 973 (0,04 %) ne pèse presque rien dans ce critère.

**Variables importantes** (arbre complet, `07_feature_importance_*.csv`) : NSL-KDD : `src_bytes` (55,6 %), `count` (16,0 %), `dst_host_diff_srv_rate` (7,8 %). UNSW-NB15 : `ct_dst_sport_ltm` (28,8 %), `sttl` (23,3 %), `sbytes` (10,6 %).

**Instabilité** : 20 arbres entraînés sur des rééchantillonnages bootstrap du train, évalués sur le même test (`07_stability_summary.csv`, `07_bootstrap_recall_*.csv`).

| | Accuracy (moy. ± σ) | Macro-F1 (moy. ± σ) | Chevauchement top-5 variables (Jaccard) |
|---|---|---|---|
| NSL-KDD | 0,761 ± 0,013 | 0,539 ± 0,033 | 1,00 |
| UNSW-NB15 | 0,732 ± 0,002 | 0,473 ± 0,009 | 0,84 |

Rappel des classes rares sur NSL-KDD selon le bootstrap :

| Classe | Rappel moyen | σ | min | max |
|---|---|---|---|---|
| R2L | 0,078 | 0,062 | **0,001** | **0,232** |
| U2R | 0,205 | 0,087 | 0,104 | 0,418 |
| Probe | 0,656 | 0,043 | 0,585 | 0,738 |
| Normal | 0,965 | 0,011 | 0,920 | 0,970 |

![Bootstrap](results/figures/07_bootstrap_recall_nsl_kdd.png)

**Interprétation.**
- Les variables les plus importantes sont **stables** (Jaccard 1,0 sur NSL-KDD), mais le **comportement sur les classes rares ne l'est pas** : le rappel R2L d'un arbre à l'autre varie de 0,1 % à 23 %, celui de U2R de 10 % à 42 %. Changer quelques lignes du train change radicalement ce que l'arbre sait détecter pour ces classes.
- Conséquence pratique : un seul arbre, évalué une seule fois, donne un chiffre sur les classes rares qui **ne veut pas dire grand-chose**. Il faut rapporter une moyenne et un écart-type (ou un intervalle de confiance).
- Attention à ne pas sur-interpréter l'importance de `src_bytes` (55 %) : c'est l'importance *par réduction d'impureté sur le train*, biaisée vers les variables continues à nombreuses valeurs possibles.

---

## 5. Synthèse : pourquoi les arbres échouent

| # | Mécanisme | Preuve dans ce dépôt |
|---|---|---|
| 1 | **Critère glouton dominé par les classes majoritaires** : les classes rares pèsent peu dans l'impureté, l'arbre ne leur « consacre » pas de coupe. | Arbre de profondeur 3 : R2L/U2R jamais prédits (4.7) ; rappel R2L 5 % (4.1) |
| 2 | **Mémorisation** : sans contrainte, l'arbre épouse le train (100 % de train accuracy, jusqu'à 10 990 feuilles). | Écart train/test de 24 points (4.1) ; courbes de profondeur (4.3) |
| 3 | **Décalage de distribution train → test** : le test officiel ne suit pas la loi du train. | KS (3) ; 99,4 % → 76 % selon le protocole (4.2) |
| 4 | **Pas de notion de nouveauté** : une attaque inconnue tombe dans une feuille existante, souvent « Normal ». | Rappel 26-33 % sur attaques non vues, R2L non vu 0,0 % (4.4) |
| 5 | **Chevauchement intrinsèque des classes** : certaines familles se ressemblent dans l'espace des variables. | Analysis/Backdoor/DoS → Exploits (4.1) ; macro-F1 plafonné à ~0,57 même en split aléatoire (4.2) |
| 6 | **Variance élevée** sur les classes rares. | Rappel R2L de 0,1 % à 23 % selon le bootstrap (4.7) |
| 7 | **Rééchantillonner ≠ ajouter de l'information** : SMOTE/pondération ne créent pas les exemples manquants. | Macro-F1 quasi inchangé (4.5) |
| 8 | **Moyenner ne corrige pas un biais** : tous les arbres d'une forêt voient la même distribution. | Forêts : pas de gain net de macro-F1 (4.6) |

**Ce que montre l'étude de façon solide** : les points 1-4 et 6-8 sont directement observés. **Ce qui reste une interprétation** : la part respective du décalage (3-4) et du chevauchement intrinsèque (5) n'est pas isolée proprement ; le split aléatoire d'UNSW-NB15 suggère que le chevauchement pèse beaucoup sur ce jeu, alors que sur NSL-KDD c'est surtout le décalage.

## 6. Limites de l'étude

- **Bot-IoT n'a pas été exécuté.** Le jeu est volumineux (1,78 M de lignes) et n'est pas téléchargeable depuis l'environnement où ce dépôt a été produit. Le code de chargement existe (`load_bot_iot`) mais n'a pas été testé sur les vrais fichiers : à vérifier à la première utilisation. Le README ne contient donc aucun résultat Bot-IoT.
- **UNSW-NB15** : on utilise la partition officielle « training-set / testing-set » (175 341 / 82 332) récupérée depuis un miroir GitHub (`Nir-J/ML-Projects`) ; les effectifs correspondent à la version officielle.
- **NSL-KDD** : étiquettes regroupées en 5 familles via une table de correspondance écrite dans `data.py` (aucune attaque sans famille, vérifié au chargement).
- **Une seule graine** pour la plupart des expériences ; seule la section 4.7 quantifie la variabilité (20 bootstraps). Les écarts inférieurs à ~0,03 de macro-F1 ne sont pas significatifs.
- Les hyperparamètres des ensembles sont ceux par défaut (100 arbres) ; aucun réglage fin n'a été tenté. Un gradient boosting réglé pourrait mieux faire.
- Le balayage de profondeur (4.3) montre les performances sur le test à titre diagnostique ; **aucune sélection de modèle n'est faite dessus**.
- Aucune étude de sélection de variables ni d'ingénierie de variables : l'objectif est de comprendre l'échec, pas de le battre.
- Les chiffres NSL-KDD souffrent de défauts connus du jeu (distribution du test volontairement différente, doublons réduits mais pas absents, attaques anciennes) : ils servent à illustrer un phénomène, pas à comparer des modèles de production.

## 7. Pistes et lien avec le projet PINN

**Pistes d'extension dans ce dépôt** : exécuter Bot-IoT ; comparer à un réseau de neurones avec entropie croisée puis focal loss (reproduction de l'article) ; détection de nouveauté (Isolation Forest, auto-encodeur) pour traiter le point 4 ; ajustement de seuil par classe ; évaluation en validation « par type d'attaque » (leave-one-attack-out) plutôt qu'aléatoire.

**Lien possible avec *Self-Adaptive PINN for Crowd Simulation*** (analogie à valider avec votre encadrant, non démontrée ici) : le thème commun est l'**apprentissage sous déséquilibre et décalage de distribution**. Dans un PINN, les termes de perte (équations, conditions initiales/aux limites, données) peuvent avoir des poids très différents ; les poids auto-adaptatifs jouent un rôle comparable à la pondération par classe / focal loss : ne pas laisser le terme « facile » ou majoritaire dominer le gradient. La leçon méthodologique de ce dépôt s'y transpose : **évaluer sur des régimes non vus à l'entraînement** (densités de foule, géométries) et non sur un tirage aléatoire des mêmes trajectoires.

---

*Références.* M. Mulyanto, M. Faisal, S. W. Prakosa, J.-S. Leu, « Effectiveness of Focal Loss for Minority Classification in Network Intrusion Detection Systems », *Symmetry* 13(1):4, 2021. NSL-KDD : Tavallaee et al., 2009. UNSW-NB15 : Moustafa & Slay, 2015. Bot-IoT : Koroniotis et al., 2019.
