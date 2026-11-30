"""Vérifie que les niveaux de risque veulent dire quelque chose : par niveau, quelle part des
zone-jours a RÉELLEMENT eu un feu le lendemain ? (jeu de test seulement, jamais vu à l'entraînement)

Usage : python ml/level_check.py
"""
import pandas as pd

LEVELS = ["faible", "modéré", "élevé", "très élevé"]
df = pd.read_csv("data/predictions.csv")
for split in ("valid", "test"):
    d = df[df["split"] == split]
    if d.empty:
        continue
    t = d.groupby("level")["label_d1"].agg(zone_jours="size", feux="sum", taux_reel="mean").reindex(LEVELS)
    t["taux_reel"] = (100 * t["taux_reel"]).round(2).astype(str) + " %"
    t["part_des_feux"] = (100 * t["feux"] / d["label_d1"].sum()).round(1).astype(str) + " %"
    print(f"\n=== {split} : taux de feu observé par niveau (taux moyen global {100 * d['label_d1'].mean():.2f} %) ===")
    print(t.to_string())
