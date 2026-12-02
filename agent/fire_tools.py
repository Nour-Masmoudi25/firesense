"""Les 4 outils de l'agent FireSense (version locale, sans AWS).

Règle d'or : l'agent ne PRÉDIT rien. Le risque vient du modèle (data/predictions.csv, produit par
ml/make_predictions.py avec models/risk_model.joblib) ; l'agent ne fait que le lire et l'expliquer.
Chaque outil renvoie un petit dictionnaire avec les chiffres DÉJÀ formatés ("3.6 %") : le modèle de
langage n'a qu'à les recopier.

Outils :
  risque_zone(zone_id, date)  : niveau et risque de la zone pour le lendemain
  top_zones(date, n)          : les zones les plus à risque ce jour-là
  niveaux_fiabilite()         : que valent les niveaux ? (taux de feu réellement observé, années de test)
  conseils_prevention(question): conseils tirés du guide (agent/rag/guide.json), avec leur source
"""
import json
import re
import unicodedata
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

LEVELS = ["faible", "modéré", "élevé", "très élevé"]


def pct(x, nd=1):
    """0.0359 -> '3.6 %'"""
    return f"{100 * float(x):.{nd}f} %"


def strip_accents(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold()) if unicodedata.category(c) != "Mn")


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", strip_accents(text)) if len(w) > 2}


class Backend:
    def __init__(self, predictions="data/predictions.csv", guide="agent/rag/guide.json"):
        self.pred = pd.read_csv(predictions, parse_dates=["date"])
        self.pred["day"] = self.pred["date"].dt.strftime("%Y-%m-%d")
        self.guide = json.loads(Path(guide).read_text(encoding="utf-8"))
        self.days = set(self.pred["day"])
        self.zones = set(self.pred["zone_id"])

    # ---------------------------------------------------------------- outils
    def risque_zone(self, zone_id, date_iso):
        row = self._row(zone_id, date_iso)
        if isinstance(row, dict):
            return row
        target = (date.fromisoformat(date_iso) + timedelta(days=1)).isoformat()
        return {"zone": zone_id, "prevision_faite_le": date_iso, "jour_cible": target,
                "niveau": row["level"], "risque": pct(row["risk"]),
                "feu_detecte_ce_jour_la": bool(row["fire_1d"] > 0),
                "note": "Niveau relatif de risque qu'un feu de végétation soit détecté le lendemain."}

    def top_zones(self, date_iso, n=5):
        try:
            n = max(1, min(int(n), 8))
        except (TypeError, ValueError):
            n = 5
        d = self.pred[self.pred["day"] == date_iso]
        if d.empty:
            return {"error": f"Jour {date_iso} indisponible dans le rejeu."}
        counts = d["level"].value_counts().reindex(LEVELS).fillna(0).astype(int)
        top = d.sort_values("risk", ascending=False).head(n)
        return {"prevision_faite_le": date_iso,
                "jour_cible": (date.fromisoformat(date_iso) + timedelta(days=1)).isoformat(),
                "nb_zones_evaluees": int(len(d)),
                "zones_par_niveau": {k: int(v) for k, v in counts.items()},
                "plus_a_risque": [{"zone": r.zone_id, "niveau": r.level, "risque": pct(r.risk)}
                                  for r in top.itertuples()]}

    def niveaux_fiabilite(self):
        """Taux de feu réellement observé le lendemain, par niveau, sur les années de TEST (2024-2025)."""
        d = self.pred[self.pred["split"] == "test"]
        if d.empty:
            return {"error": "Pas de données de test."}
        g = d.groupby("level")["label_d1"].agg(["size", "sum", "mean"]).reindex(LEVELS)
        return {"periode": "années de test, jamais vues à l'entraînement",
                "taux_moyen_global": pct(d["label_d1"].mean()),
                "taux_de_feu_observe_par_niveau": {lvl: pct(g.loc[lvl, "mean"]) for lvl in LEVELS},
                "note": "Plus le niveau est haut, plus les feux sont fréquents, mais un niveau élevé n'est pas une certitude "
                        "et une partie des feux survient aussi sur des zones de niveau faible."}

    def conseils_prevention(self, question, n=2):
        q = words(question)
        scored = []
        for g in self.guide:
            score = len(q & words(g["mots_cles"])) * 2 + len(q & words(g["titre"] + " " + g["texte"]))
            scored.append((score, g))
        scored = [s for s in sorted(scored, key=lambda t: -t[0]) if s[0] > 0][:n]
        if not scored:   # question générale : les réflexes de base
            scored = [(0, g) for g in self.guide if g["id"] in ("feu_foret", "megots", "signaler")][:n + 1]
        return {"conseils": [{"conseil": g["texte"], "source": g["source"], "origine": g["origine"]} for _, g in scored]}

    # ---------------------------------------------------------------- aide
    def _row(self, zone_id, date_iso):
        if date_iso not in self.days:
            return {"error": f"Jour {date_iso} indisponible dans le rejeu."}
        if zone_id not in self.zones:
            return {"error": f"Zone {zone_id} inconnue."}
        d = self.pred[(self.pred["day"] == date_iso) & (self.pred["zone_id"] == zone_id)]
        if d.empty:
            return {"error": f"Pas de prévision pour {zone_id} le {date_iso}."}
        return d.iloc[0]

    def call(self, name, args, ctx):
        """Exécute un outil demandé par le LLM. ctx = date et zone choisies dans l'interface (valeurs par défaut)."""
        args = args if isinstance(args, dict) else {}
        # La DATE vient toujours de l'interface (curseur du tableau de bord), jamais du LLM : un essai réel
        # avait montré le LLM choisissant lui-même "demain" et répondant pour le mauvais jour.
        day = ctx.get("date")
        if name == "risque_zone":
            return self.risque_zone(args.get("zone_id") or ctx.get("zone"), day)
        if name == "top_zones":
            return self.top_zones(day, args.get("n", 5))
        if name == "niveaux_fiabilite":
            return self.niveaux_fiabilite()
        if name == "conseils_prevention":
            return self.conseils_prevention(str(args.get("question", "")))
        return {"error": f"Outil inconnu : {name}"}


# Description des outils pour le LLM (format "function calling" compatible OpenAI / Groq)
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "risque_zone", "description": "Niveau et risque (pour le lendemain) d'une zone, donnés par le modèle.",
        "parameters": {"type": "object", "properties": {"zone_id": {"type": ["string", "null"], "description": "ex. Z009_012 ; null ou omis = zone sélectionnée"}}}}},
    {"type": "function", "function": {
        "name": "top_zones", "description": "Les zones les plus à risque pour le lendemain, avec le nombre de zones par niveau.",
        "parameters": {"type": "object", "properties": {"n": {"type": ["integer", "null"], "description": "nombre de zones (max 8)"}}}}},
    {"type": "function", "function": {
        "name": "niveaux_fiabilite", "description": "Que valent les niveaux de risque : taux de feu réellement observé par niveau.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "conseils_prevention", "description": "Conseils de prévention du guide, avec leur source.",
        "parameters": {"type": "object", "properties": {"question": {"type": ["string", "null"]}}}}},
]
