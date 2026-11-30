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
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset import FEATURES, FIRE_FEATURES  # noqa: E402

LEVELS = ["faible", "modéré", "élevé", "très élevé"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data"))
    ap.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "models"))
    args = ap.parse_args()

    path = next((Path(args.train) / n for n in ("dataset.csv", "dataset.csv.gz") if (Path(args.train) / n).exists()), None)
    if path is None:
        raise SystemExit(f"dataset.csv(.gz) introuvable dans {args.train}")
    df = pd.read_csv(path, parse_dates=["date"])
    feats = FEATURES + FIRE_FEATURES
    train, valid = df[df["split"] == "train"], df[df["split"] == "valid"]

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(train[feats], train["label_d1"])
    p_valid = model.predict_proba(valid[feats])[:, 1]
    thresholds = np.percentile(p_valid, [80, 95, 99])     # seuils des niveaux de risque

    # Ces lignes "nom: valeur" peuvent être lues par CloudWatch (SageMaker les capte avec une regex)
    print(f"valid_auc_pr: {average_precision_score(valid['label_d1'], p_valid):.4f}")
    print(f"valid_roc_auc: {roc_auc_score(valid['label_d1'], p_valid):.4f}")
    print(f"train_rows: {len(train)}")

    Path(args.model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "kind": "logistic", "features": feats,
                 "thresholds": thresholds, "levels": LEVELS}, Path(args.model_dir) / "risk_model.joblib")
    print(f"modèle écrit : {Path(args.model_dir) / 'risk_model.joblib'}")
