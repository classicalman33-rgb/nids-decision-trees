# Données

Les fichiers bruts ne sont **pas** versionnés (voir `.gitignore`).

```bash
python scripts/download_data.py      # NSL-KDD + UNSW-NB15 (~70 Mo)
```

| Dataset | Fichiers attendus | Partition |
|---|---|---|
| NSL-KDD | `data/nsl_kdd/KDDTrain+.txt`, `KDDTest+.txt` | officielle |
| UNSW-NB15 | `data/unsw_nb15/UNSW_NB15_training-set.csv`, `UNSW_NB15_testing-set.csv` | officielle |
| Bot-IoT *(optionnel)* | `data/bot_iot/*.csv` | split stratifié 70/30 (pas de partition officielle) |

**Bot-IoT** pèse plusieurs Go : télécharge-le depuis la page officielle
(<https://research.unsw.edu.au/projects/bot-iot-dataset>, version « 5 % » ou « 10-best features »),
dépose les CSV dans `data/bot_iot/`, puis lance `python experiments/<script>.py --datasets bot_iot`.
Il n'a **pas** été exécuté pour les résultats du README (voir la section « Limites »).
