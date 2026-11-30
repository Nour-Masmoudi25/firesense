"""Exporte les détections de feu RÉELLES (position exacte) pour les afficher sur la carte.

Mêmes filtres que build_dataset.py : type 0 (végétation), confiance différente de 'l',
dans la grille d'étude, hors zones à source de chaleur fixe (data/excluded_zones.txt).
On garde la date, la position exacte et la zone. Sert uniquement à l'AFFICHAGE
(les étiquettes du modèle restent calculées par build_dataset.py).

Usage : python ml/export_fire_points.py        ->  data/fire_points.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--firms-dir", default="data/raw/firms/VIIRS_SNPP_SP")
ap.add_argument("--grid", default="data/grid.csv")
ap.add_argument("--excluded", default="data/excluded_zones.txt")
ap.add_argument("--out", default="data/fire_points.csv")
args = ap.parse_args()

grid = pd.read_csv(args.grid)
west, south = grid["west"].min(), grid["south"].min()
step = round(float((grid["east"] - grid["west"]).iloc[0]), 6)
zones = set(grid["zone_id"])
excluded = set(Path(args.excluded).read_text(encoding="utf-8").split()) if Path(args.excluded).exists() else set()

files = sorted(Path(args.firms_dir).glob("*.csv"))
if not files:
    raise SystemExit(f"Aucun fichier FIRMS dans {args.firms_dir}")
df = pd.concat([pd.read_csv(f, usecols=["latitude", "longitude", "acq_date", "confidence", "type"],
                            dtype={"confidence": str}, keep_default_na=False) for f in files], ignore_index=True)
n_all = len(df)
df = df[(df["type"] == 0) & (df["confidence"] != "l")].copy()
i = np.floor((df["latitude"] - south) / step).astype(int)
j = np.floor((df["longitude"] - west) / step).astype(int)
df["zone_id"] = "Z" + i.astype(str).str.zfill(3) + "_" + j.astype(str).str.zfill(3)
df = df[df["zone_id"].isin(zones) & ~df["zone_id"].isin(excluded)]
df = df.rename(columns={"acq_date": "date"})[["date", "latitude", "longitude", "zone_id"]].drop_duplicates()
Path(args.out).parent.mkdir(exist_ok=True)
df.to_csv(args.out, index=False)
print(f"{n_all} détections lues -> {len(df)} points écrits dans {args.out}")
