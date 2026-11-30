"""Cherche les jours SANS aucune détection FIRMS pendant la saison des feux (juin-octobre).
Un jour à zéro peut être une vraie accalmie... ou un trou de données (satellite, téléchargement).
Dans le second cas, les étiquettes "pas de feu" de ce jour seraient fausses.

Usage : python scripts/check_fire_days.py
"""
from pathlib import Path

import pandas as pd

files = sorted(Path("data/raw/firms/VIIRS_SNPP_SP").glob("*.csv"))
df = pd.concat([pd.read_csv(f, usecols=["acq_date"], dtype=str) for f in files], ignore_index=True)
per_day = df["acq_date"].value_counts()
days = pd.date_range(per_day.index.min(), per_day.index.max())
counts = per_day.reindex(days.strftime("%Y-%m-%d"), fill_value=0)
counts.index = pd.to_datetime(counts.index)
season = counts[counts.index.month.isin([6, 7, 8, 9, 10])]
zero = season[season == 0]
print(f"Jours juin-octobre : {len(season)} | jours à ZÉRO détection : {len(zero)}")
print("Par année :", zero.groupby(zero.index.year).size().to_dict())
# Regroupe les jours consécutifs en "séries" : une série longue = un trou de données, pas une accalmie
runs, start, prev = [], None, None
for d in zero.index:
    if start is None:
        start = prev = d
    elif (d - prev).days == 1:
        prev = d
    else:
        runs.append((start, prev)); start = prev = d
if start is not None:
    runs.append((start, prev))
print("Séries de jours à zéro (début -> fin, durée) :")
for a, b in runs:
    print(f"  {a:%Y-%m-%d} -> {b:%Y-%m-%d} ({(b - a).days + 1} j)")
print(f"Détections par jour en saison : médiane {season.median():.0f}, 5e centile {season.quantile(0.05):.0f}")
