# MLflow

Ce dossier contient le script de suivi des expériences. Il n'a pas de `__init__.py`
afin de ne pas masquer la bibliothèque Python `mlflow`.

## Utilisation

Depuis la racine du projet :

```powershell
python mlflow/log_runs.py --dataset allemagne
python mlflow/log_runs.py --dataset maroc
```

Le suivi utilise `mlflow.db` à la racine du projet avec une expérience distincte
par dataset. Le script lit les historiques de validation, journalise les paramètres,
les métriques par époque, les métriques de test, la durée et le modèle. Il choisit
le meilleur modèle selon la perte de validation, puis copie son checkpoint dans
`artifacts/models/<dataset>/best.pt`.
