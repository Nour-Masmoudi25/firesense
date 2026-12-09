"""Prépare les fichiers de l'API SANS SERVEUR (aucun endpoint SageMaker allumé).

Pourquoi : un endpoint SageMaker coûte ~3 $ par jour allumé. Notre modèle est une régression logistique :
risque = sigmoïde(intercept + somme(coefficient x variable standardisée)). On exporte donc juste ses
nombres dans un petit fichier JSON, et une fonction Lambda fait ce calcul elle-même (coût ~0 au repos).

Sorties (dossier --out, par défaut serving/) :
  model.json        coefficients, moyennes/écarts du StandardScaler, seuils des niveaux
  levels.json       taux de feux observés par niveau sur le jeu de TEST (réponse "fiabilité")
  index.json        jours disponibles
  days/AAAA-MM-JJ.csv.gz   les variables (SANS étiquettes) des 258 zones pour chaque jour valid + test

Prérequis : models/risk_model.joblib et data/dataset.csv (ou share/dataset.csv.gz)
Usage     : python ml/export_serving.py
"""
import argparse
import gzip
import io
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def export_model(bundle, out):
    """Extrait les nombres du modèle (StandardScaler + LogisticRegression) vers un dictionnaire JSON."""
    if bundle["kind"] != "logistic":
        raise SystemExit("L'API sans serveur ne gère que la régression logistique.")
    scaler = bundle["model"].named_steps["standardscaler"]
    lr = bundle["model"].named_steps["logisticregression"]
    model = {"features": list(bundle["features"]), "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
             "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0]),
             "thresholds": [float(t) for t in bundle["thresholds"]], "levels": list(bundle["levels"])}
    (out / "model.json").write_text(json.dumps(model), encoding="utf-8")
    return model


def level_rates(df, bundle):
    """Taux de feux observés (jour suivant) par niveau de risque, sur le jeu de test uniquement."""
    test = df[df["split"] == "test"]
    risk = bundle["model"].predict_proba(test[bundle["features"]])[:, 1]
    idx = np.searchsorted(bundle["thresholds"], risk, side="right")
    rows = []
    for i, name in enumerate(bundle["levels"]):
        mask = idx == i
        rows.append({"niveau": name, "zones_jours": int(mask.sum()),
                     "taux_feu_observe_pct": round(100 * float(test["label_d1"].to_numpy()[mask].mean()), 2)})
    return {"periode": "test 2024-2025", "niveaux": rows}


def export_days(df, features, out):
    """Un petit fichier par jour : les variables des zones (JAMAIS les étiquettes)."""
    days_dir = out / "days"
    days_dir.mkdir(parents=True, exist_ok=True)
    sub = df[df["split"].isin(["valid", "test"])]
    dates = []
    for day, g in sub.groupby("date"):
        text = g[["zone_id"] + features].to_csv(index=False)
        with gzip.GzipFile(days_dir / f"{day:%Y-%m-%d}.csv.gz", "wb", mtime=0) as f:
            f.write(text.encode("utf-8"))
        dates.append(f"{day:%Y-%m-%d}")
    return dates


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/risk_model.joblib")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--out", default="serving")
    a = ap.parse_args()
    dataset = a.dataset or next(p for p in ("data/dataset.csv", "share/dataset.csv.gz") if Path(p).exists())
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(a.model)
    df = pd.read_csv(dataset, parse_dates=["date"])
    export_model(bundle, out)
    (out / "levels.json").write_text(json.dumps(level_rates(df, bundle), ensure_ascii=False), encoding="utf-8")
    dates = export_days(df, list(bundle["features"]), out)
    (out / "index.json").write_text(json.dumps({"first": min(dates), "last": max(dates), "dates": dates}), encoding="utf-8")
    print(f"{len(dates)} jours exportés ({min(dates)} -> {max(dates)}) dans {out}/")
    print(json.dumps(json.loads((out / "levels.json").read_text(encoding="utf-8")), ensure_ascii=False, indent=1))
