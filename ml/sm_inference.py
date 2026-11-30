"""Servir le modèle : les 4 fonctions que SageMaker appelle pour un endpoint (conteneur scikit-learn).

  model_fn   : charge le modèle depuis le dossier du modèle
  input_fn   : lit la requête JSON  {"records": [ {variable: valeur, ...}, ... ]}
  predict_fn : calcule le risque (probabilité) et le niveau pour chaque enregistrement
  output_fn  : renvoie du JSON    {"predictions": [{"risk": 0.031, "level": "modéré"}, ...]}

L'agent n'a pas à connaître le modèle : il envoie les variables d'une zone et reçoit un niveau.
Les fonctions marchent aussi en local (voir tests dans docs/AWS_RUNBOOK.md).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd


def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "risk_model.joblib"))


def input_fn(request_body, content_type="application/json"):
    if content_type != "application/json":
        raise ValueError(f"Format non géré : {content_type} (envoyer du JSON)")
    payload = json.loads(request_body)
    records = payload["records"] if isinstance(payload, dict) else payload
    return pd.DataFrame(records)


def predict_fn(df, bundle):
    missing = [f for f in bundle["features"] if f not in df.columns]
    if missing:
        raise ValueError(f"Variables manquantes : {missing}")
    risk = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    idx = np.searchsorted(bundle["thresholds"], risk, side="right")
    return [{"risk": round(float(r), 5), "level": bundle["levels"][i]} for r, i in zip(risk, idx)]


def output_fn(predictions, accept="application/json"):
    return json.dumps({"predictions": predictions}, ensure_ascii=False), "application/json"
