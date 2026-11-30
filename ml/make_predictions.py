"""Entraîne le modèle retenu, le SAUVEGARDE, et calcule le risque pour chaque (zone, jour).

Sorties :
  models/risk_model.joblib : le modèle + la liste de ses variables + les seuils de niveaux de risque
  data/predictions.csv     : risque prédit pour les jeux valid + test (sert au tableau de bord et à l'agent)

Modèle par défaut : régression logistique, météo + feux récents. Pourquoi : elle est aussi bonne que
XGBoost sur nos données (AUC-PR ~0,12), plus simple à expliquer, et ses probabilités sont calibrées.
`--model xgboost` pour essayer l'autre.

Niveaux de risque : on ne promet pas de "vraies" probabilités de feu (les feux sont rares), on classe
les jours : faible / modéré / élevé / très élevé = sous le 80e, 95e, 99e centile des risques de VALIDATION.

Prérequis : data/dataset.csv (python ml/build_dataset.py) et data/grid.csv
Usage     : python ml/make_predictions.py
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from build_dataset import FEATURES, FIRE_FEATURES  # noqa: E402

LEVELS = ["faible", "modéré", "élevé", "très élevé"]


def level_of(risk, thresholds):
    """Transforme un risque en niveau (0..3) selon les 3 seuils."""
    return np.searchsorted(thresholds, risk, side="right")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/dataset.csv")
    ap.add_argument("--model", default="logistic", choices=["logistic", "xgboost"])
    ap.add_argument("--model-out", default="models/risk_model.joblib")
    ap.add_argument("--pred-out", default="data/predictions.csv")
    args = ap.parse_args()

    feats = FEATURES + FIRE_FEATURES
    df = pd.read_csv(args.data, parse_dates=["date"])
    train, valid = df[df["split"] == "train"], df[df["split"] == "valid"]
    X_tr, y_tr = train[feats], train["label_d1"]

    if args.model == "logistic":
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(X_tr, y_tr)
        to_risk = lambda d: model.predict_proba(d[feats])[:, 1]
    else:
        import xgboost as xgb
        w = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)
        model = xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=5, subsample=0.8,
                                  colsample_bytree=0.8, min_child_weight=5, scale_pos_weight=w,
                                  eval_metric="aucpr", early_stopping_rounds=40, n_jobs=-1, random_state=42)
        model.fit(X_tr, y_tr, eval_set=[(valid[feats], valid["label_d1"])], verbose=False)
        # même correction de probabilité que dans train.py
        to_risk = lambda d: (lambda p: p / (p + w * (1 - p)))(model.predict_proba(d[feats])[:, 1])

    # Seuils des niveaux : centiles 80 / 95 / 99 des risques sur la validation
    thresholds = np.percentile(to_risk(valid), [80, 95, 99])

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "kind": args.model, "features": feats,
                 "thresholds": thresholds, "levels": LEVELS}, args.model_out)

    # Risque pour valid + test, avec les coordonnées de la zone
    grid = pd.read_csv("data/grid.csv")[["zone_id", "lat", "lon"]].rename(columns={"lat": "zlat", "lon": "zlon"})
    out = df[df["split"].isin(["valid", "test"])].copy()
    out["risk"] = to_risk(out)
    out["level"] = [LEVELS[i] for i in level_of(out["risk"].to_numpy(), thresholds)]
    out = out.merge(grid, on="zone_id", how="left")
    cols = ["date", "zone_id", "zlat", "zlon", "split", "risk", "level", "label_d1"] + FIRE_FEATURES
    Path(args.pred_out).parent.mkdir(parents=True, exist_ok=True)
    out[cols].rename(columns={"zlat": "lat", "zlon": "lon"}).to_csv(args.pred_out, index=False)

    print(f"Modèle {args.model} sauvegardé : {args.model_out}")
    print(f"Seuils (80/95/99e centile validation) : {np.round(thresholds, 4)}")
    print(f"{len(out)} prédictions écrites dans {args.pred_out}")
    print(out["level"].value_counts().reindex(LEVELS).fillna(0).astype(int).to_string())
