"""Script d'entraînement au format SageMaker ("script mode") : le MÊME script tourne en local et sur AWS.

SageMaker lui donne, par variables d'environnement :
  SM_CHANNEL_TRAIN : dossier où se trouve le jeu de données   (défaut local : data/)
  SM_MODEL_DIR     : dossier où écrire le modèle, que SageMaker enverra ensuite sur S3 (défaut local : models/)
Il lit le jeu de données (dataset.csv ou dataset.csv.gz), entraîne la régression logistique
(météo + feux récents, comme ml/make_predictions.py) et écrit risk_model.joblib.

Test en local :  python ml/sm_train.py
Sur AWS       :  voir docs/AWS_RUNBOOK.md
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import FEATURES, FIRE_FEATURES  # noqa: E402

LEVELS = ["faible", "modéré", "élevé", "très élevé"]
HYPERPARAMETERS_FILE = "/opt/ml/input/config/hyperparameters.json"


def read_hyperparameters(path=HYPERPARAMETERS_FILE):
    """Hyperparamètres donnés par SageMaker (un job de réglage en envoie un jeu différent à chaque essai).

    SageMaker les écrit dans ce fichier sous forme de texte, parfois encodé en JSON ("0.5", "\"balanced\"").
    Hors SageMaker (test en local), le fichier n'existe pas : on renvoie {} et les valeurs par défaut servent.
    """
    file = Path(path)
    out = {}
    if file.exists():
        for key, value in json.loads(file.read_text(encoding="utf-8")).items():
            try:
                out[key] = json.loads(value)
            except (TypeError, ValueError):
                out[key] = value
    return out


# Réglages possibles (valeurs par défaut = le modèle actuel : régression logistique).
DEFAULTS = {"model": "logistic", "C": 1.0, "class_weight": "none",
            "learning_rate": 0.1, "max_depth": 3, "max_leaf_nodes": 15, "l2_regularization": 1.0,
            "min_samples_leaf": 20}


def make_model(p):
    """Construit le modèle demandé : "logistic" (régression logistique, le modèle déployé) ou "hgb"
    (gradient boosting d'arbres de scikit-learn, essayé par le réglage des hyperparamètres)."""
    weight = None if str(p["class_weight"]) == "none" else "balanced"
    if p["model"] == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=float(p["learning_rate"]), max_depth=int(p["max_depth"]),
            max_leaf_nodes=int(p["max_leaf_nodes"]), l2_regularization=float(p["l2_regularization"]),
            min_samples_leaf=int(p["min_samples_leaf"]), max_iter=200, early_stopping=False, class_weight=weight, random_state=0)
    return make_pipeline(StandardScaler(), LogisticRegression(C=float(p["C"]), class_weight=weight, max_iter=2000))


def resolve_params(cli, hp):
    """Priorité : hyperparamètres SageMaker (hp) > ligne de commande (cli) > valeurs par défaut."""
    return {**{key: cli[key] for key in DEFAULTS}, **{key: value for key, value in hp.items() if key in DEFAULTS}}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "models"))
    for key, default in DEFAULTS.items():
        ap.add_argument("--" + key.replace("_", "-"), dest=key, default=default)
    args, _ = ap.parse_known_args()                   # ignore les arguments en plus que SageMaker pourrait ajouter
    # priorité : fichier d'hyperparamètres SageMaker > ligne de commande > valeurs par défaut
    params = resolve_params(vars(args), read_hyperparameters())

    path = next((Path(args.train) / n for n in ("dataset.csv", "dataset.csv.gz") if (Path(args.train) / n).exists()), None)
    if path is None:
        raise SystemExit(f"dataset.csv(.gz) introuvable dans {args.train}")
    df = pd.read_csv(path, parse_dates=["date"])
    feats = FEATURES + FIRE_FEATURES
    train, valid, test = (df[df["split"] == name] for name in ("train", "valid", "test"))

    model = make_model(params).fit(train[feats], train["label_d1"])
    p_valid = model.predict_proba(valid[feats])[:, 1]
    thresholds = np.percentile(p_valid, [80, 95, 99])     # seuils des niveaux de risque

    # Ces lignes "nom: valeur" peuvent être lues par CloudWatch (SageMaker les capte avec une regex)
    print(f"valid_auc_pr: {average_precision_score(valid['label_d1'], p_valid):.4f}")
    print(f"valid_roc_auc: {roc_auc_score(valid['label_d1'], p_valid):.4f}")
    print(f"train_rows: {len(train)}")
    print(f"params: {params}")
    if len(test):
        # Affiché pour le rapport, JAMAIS utilisé pour choisir un réglage (le choix se fait sur la validation).
        print(f"test_auc_pr: {average_precision_score(test['label_d1'], model.predict_proba(test[feats])[:, 1]):.4f}")

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "kind": params["model"], "features": feats,
                 "thresholds": thresholds, "levels": LEVELS}, Path(args.model_dir) / "risk_model.joblib")
    print(f"modèle écrit : {Path(args.model_dir) / 'risk_model.joblib'}")
