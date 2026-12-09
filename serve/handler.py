"""API FireSense sans serveur : une fonction Lambda derrière API Gateway (HTTP API).

Routes (méthode GET) :
  /health                      état + jours disponibles
  /risk?date=AAAA-MM-JJ&zone=Z000_000   risque d'une zone pour le LENDEMAIN du jour demandé
  /top?date=AAAA-MM-JJ&n=5     les n zones les plus à risque (n entre 1 et 8)
  /levels                      taux de feux observés par niveau (test 2024-2025)

Sécurité : chaque requête doit envoyer l'en-tête  x-firesense-token  égal au jeton (variable API_TOKEN).
Sans jeton configuré, la fonction REFUSE tout (jamais d'API ouverte par erreur).

Calcul : on n'utilise PAS scikit-learn. Le modèle est une régression logistique exportée en JSON :
  z = (x - moyenne) / écart-type ;  risque = 1 / (1 + exp(-(intercept + somme(coef x z))))
"""
import csv
import gzip
import hmac
import io
import json
import math
import os
import re
from datetime import date, timedelta

DATA_BUCKET = os.environ.get("DATA_BUCKET", "")
DATA_PREFIX = os.environ.get("DATA_PREFIX", "serving")
_cache = {}
_s3 = None


def read_object(name):
    """Lit un fichier du dossier serving/ dans S3 (les tests remplacent cette fonction)."""
    global _s3
    if _s3 is None:
        import boto3
        _s3 = boto3.client("s3")
    return _s3.get_object(Bucket=DATA_BUCKET, Key=f"{DATA_PREFIX}/{name}")["Body"].read()


def load_json(name):
    if name not in _cache:
        _cache[name] = json.loads(read_object(name).decode("utf-8"))
    return _cache[name]


def load_day(day):
    """Variables des zones pour un jour (None si le jour n'existe pas)."""
    try:
        raw = gzip.decompress(read_object(f"days/{day}.csv.gz")).decode("utf-8")
    except Exception as error:                                   # fichier absent
        if "NoSuchKey" in repr(error) or isinstance(error, FileNotFoundError):
            return None
        raise
    return list(csv.DictReader(io.StringIO(raw)))


def score(model, row):
    """Risque (0..1) d'une ligne de variables, avec les nombres du modèle."""
    z = model["intercept"]
    for name, mean, scale, coef in zip(model["features"], model["mean"], model["scale"], model["coef"]):
        z += coef * (float(row[name]) - mean) / scale
    return 1.0 / (1.0 + math.exp(-z))


def level_of(model, risk):
    """Niveau = nombre de seuils atteints (0 faible ... 3 très élevé)."""
    return model["levels"][sum(1 for t in model["thresholds"] if risk >= t)]


def reply(status, body):
    return {"statusCode": status, "headers": {"content-type": "application/json; charset=utf-8"},
            "body": json.dumps(body, ensure_ascii=False)}


def parse_day(params):
    text = params.get("date", "")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return None, reply(400, {"erreur": "paramètre date manquant ou invalide (AAAA-MM-JJ)"})
    try:
        date.fromisoformat(text)
    except ValueError:
        return None, reply(400, {"erreur": "date invalide"})
    return text, None


def scored_day(day):
    """Toutes les zones du jour avec risque et niveau, ou une réponse d'erreur."""
    model = load_json("model.json")
    rows = load_day(day)
    if rows is None:
        index = load_json("index.json")
        return None, reply(404, {"erreur": f"jour non disponible ({index['first']} à {index['last']})"})
    out = []
    for row in rows:
        risk = score(model, row)
        out.append({"zone_id": row["zone_id"], "lat": float(row["lat"]), "lon": float(row["lon"]),
                    "risque": risk, "niveau": level_of(model, risk)})
    return out, None


def lambda_handler(event, context):
    token = os.environ.get("API_TOKEN", "")
    if not token:
        return reply(500, {"erreur": "API non configurée"})
    sent = (event.get("headers") or {}).get("x-firesense-token", "")
    if not hmac.compare_digest(sent.encode("utf-8"), token.encode("utf-8")):
        return reply(401, {"erreur": "jeton manquant ou invalide"})
    if event.get("requestContext", {}).get("http", {}).get("method", "GET") != "GET":
        return reply(405, {"erreur": "méthode non autorisée"})
    path = event.get("rawPath", "/")
    params = event.get("queryStringParameters") or {}

    if path == "/health":
        index = load_json("index.json")
        return reply(200, {"ok": True, "premier_jour": index["first"], "dernier_jour": index["last"],
                           "nombre_de_jours": len(index["dates"])})
    if path == "/levels":
        return reply(200, load_json("levels.json"))
    if path in ("/risk", "/top"):
        day, error = parse_day(params)
        if error:
            return error
        zones, error = scored_day(day)
        if error:
            return error
        target = (date.fromisoformat(day) + timedelta(days=1)).isoformat()
        base = {"prevision_faite_le": day, "jour_cible": target}
        if path == "/risk":
            zone = params.get("zone", "")
            if not re.fullmatch(r"Z\d{3}_\d{3}", zone):
                return reply(400, {"erreur": "paramètre zone manquant ou invalide (ex. Z000_000)"})
            found = next((z for z in zones if z["zone_id"] == zone), None)
            if found is None:
                return reply(404, {"erreur": "zone inconnue ce jour-là"})
            return reply(200, {**base, "zone": zone, "niveau": found["niveau"],
                               "risque": round(found["risque"], 6), "risque_pct": round(100 * found["risque"], 1)})
        try:
            n = max(1, min(8, int(params.get("n", 5))))
        except ValueError:
            n = 5
        best = sorted(zones, key=lambda z: z["risque"], reverse=True)[:n]
        return reply(200, {**base, "zones": [{"zone_id": z["zone_id"], "lat": z["lat"], "lon": z["lon"],
                                              "niveau": z["niveau"], "risque_pct": round(100 * z["risque"], 1)}
                                             for z in best]})
    return reply(404, {"erreur": "route inconnue"})
