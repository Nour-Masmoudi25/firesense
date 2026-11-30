"""Outils de rejeu FireSense pour Lambda ou Bedrock AgentCore."""

import csv
import gzip
import io
import json
import logging
import math
import os
import re
from contextlib import closing
from datetime import date, timedelta
from urllib.parse import urlsplit

from ml.feature_names import FEATURES, FIRE_FEATURES


TOOL_DESCRIPTIONS = {
    "risque_zone": "Risque de détection d'un feu le lendemain dans la zone sélectionnée.",
    "feux_actifs": "Zones avec une détection FIRMS observée le jour sélectionné dans le rejeu.",
    "chercher_prevention": "Conseils de prévention tirés du guide.",
    "bulletin_journalier": "Zones avec les plus hauts scores de détection pour le lendemain.",
}
LEVELS = ("faible", "modéré", "élevé", "très élevé")
GUIDE_SOURCE = "https://www.ecologie.gouv.fr/feux-foret-et-vegetation"
GUIDE = (
    ("barbecue cuisson brochettes", "Utiliser les barbecues à distance des herbes et des broussailles."),
    ("cigarette tabac fumer mégot mégots", "Éteindre et jeter les mégots dans un cendrier."),
    ("travaux étincelle étincelles bricolage", "Éloigner les travaux produisant des étincelles de la végétation."),
    ("stockage bois gaz combustible", "Ranger les combustibles à l'écart de l'habitation."),
)


class Unavailable(ValueError):
    """Données ou service requis indisponibles."""


def replay_rows(s3, dataset_uri, day):
    """Lit les variables du jour D et ignore entièrement les étiquettes D+1."""
    uri = urlsplit(dataset_uri)
    if uri.scheme != "s3" or not uri.netloc or not uri.path.strip("/"):
        raise Unavailable("Adresse S3 du jeu de rejeu indisponible.")
    response = s3.get_object(Bucket=uri.netloc, Key=uri.path.lstrip("/"))
    with closing(response["Body"]) as body, gzip.GzipFile(fileobj=body) as data:
        rows = read_day(io.TextIOWrapper(data, encoding="utf-8", newline=""), day)
    return rows


def read_day(csv_file, day):
    reader = csv.DictReader(csv_file)
    required = {"date", "zone_id", *FEATURES, *FIRE_FEATURES}
    if not required.issubset(reader.fieldnames or ()):
        raise Unavailable("Colonnes du jeu de rejeu manquantes.")
    rows = []
    for row in reader:
        if row["date"] == day:
            try:
                record = {name: float(row[name]) for name in FEATURES + FIRE_FEATURES}
            except (TypeError, ValueError) as error:
                raise Unavailable("Variables de prévision manquantes ou invalides.") from error
            if not all(map(math.isfinite, record.values())):
                raise Unavailable("Variables de prévision non finies.")
            rows.append((row["zone_id"], record))
    if not rows:
        raise Unavailable("Jour indisponible dans le rejeu.")
    if len({zone for zone, _ in rows}) != len(rows):
        raise Unavailable("Une zone apparaît plusieurs fois dans le jeu de rejeu.")
    return rows


def score_rows(runtime, endpoint, rows):
    """Appelle SageMaker une seule fois. Les scores sont recopiés de sa réponse."""
    if not endpoint:
        raise Unavailable("Prévision indisponible. Configurez l'endpoint SageMaker.")
    response = runtime.invoke_endpoint(
        EndpointName=endpoint, ContentType="application/json", Accept="application/json",
        Body=json.dumps({"records": [features for _, features in rows]}, allow_nan=False),
    )
    with closing(response["Body"]) as body:
        payload = json.load(body)
    predictions = payload.get("predictions") if isinstance(payload, dict) else None
    if not isinstance(predictions, list) or len(predictions) != len(rows):
        raise Unavailable("Prévision indisponible. Réponse SageMaker invalide.")
    results = []
    for (zone, _), prediction in zip(rows, predictions):
        if not isinstance(prediction, dict):
            raise Unavailable("Prévision indisponible. Réponse SageMaker invalide.")
        risk, level = prediction.get("risk"), prediction.get("level")
        if type(risk) not in (int, float) or not 0 <= risk <= 1 or level not in LEVELS:
            raise Unavailable("Prévision indisponible. Score ou niveau invalide.")
        results.append({"zone_id": zone, "risk": risk, "level": level})
    return results


def select_action(bedrock, model_id, question):
    """Bedrock choisit un outil. Son texte libre et ses arguments sont ignorés."""
    if not model_id:
        raise Unavailable("Choisissez une action dans Streamlit. Bedrock est indisponible.")
    tools = [
        {"toolSpec": {"name": name, "description": description,
                      "inputSchema": {"json": {"type": "object", "properties": {}}}}}
        for name, description in TOOL_DESCRIPTIONS.items()
    ]
    reply = bedrock.converse(
        modelId=model_id,
        system=[{"text": "Choisis un seul outil FireSense. La zone et la date sont déjà sélectionnées. "
                         "L'application obtient et présente les résultats."}],
        messages=[{"role": "user", "content": [{"text": question}]}],
        toolConfig={"tools": tools},
        inferenceConfig={"maxTokens": 160, "temperature": 0},
    )
    calls = [block["toolUse"]["name"] for block in reply["output"]["message"]["content"]
             if "toolUse" in block]
    if reply["stopReason"] != "tool_use" or len(calls) != 1 or calls[0] not in TOOL_DESCRIPTIONS:
        raise Unavailable("Choisissez une action dans Streamlit.")
    return calls[0]


def prevention(question):
    words = set(re.findall(r"\w+", question.casefold()))
    results = [{"conseil": advice, "source": GUIDE_SOURCE}
               for keywords, advice in GUIDE if words.intersection(keywords.split())]
    return {"action": "chercher_prevention", "conseils": results}


def dispatch(event, aws_client, config):
    if not isinstance(event, dict):
        raise Unavailable("Requête invalide.")
    action, question = event.get("action"), event.get("question", "")
    if not isinstance(question, str) or len(question) > 500:
        raise Unavailable("Saisissez une question de 500 caractères maximum.")
    if not action:
        if not question.strip():
            raise Unavailable("Choisissez une action ou saisissez une question.")
        action = select_action(aws_client("bedrock-runtime"), config.get("FIRESENSE_BEDROCK_MODEL_ID"), question)
    if not isinstance(action, str) or action not in TOOL_DESCRIPTIONS:
        raise Unavailable("Action inconnue.")
    if action == "chercher_prevention":
        return prevention(question)

    day = event.get("date")
    try:
        day_value = date.fromisoformat(day)
    except (TypeError, ValueError) as error:
        raise Unavailable("Indiquez une date au format AAAA-MM-JJ.") from error
    if day_value.isoformat() != day:
        raise Unavailable("Indiquez une date au format AAAA-MM-JJ.")
    rows = replay_rows(aws_client("s3"), config.get("FIRESENSE_DATASET_URI", ""), day)
    result = {"action": action, "date": day, "mode": "rejeu historique"}
    if action == "feux_actifs":
        return {**result, "zones_detectees": sorted(zone for zone, row in rows if row["fire_1d"] > 0)}

    if action == "risque_zone":
        rows = [(zone, features) for zone, features in rows if zone == event.get("zone_id")]
        if not rows:
            raise Unavailable("Zone indisponible pour cette date de rejeu.")
    scores = score_rows(aws_client("sagemaker-runtime"), config.get("FIRESENSE_ENDPOINT"), rows)
    selected = next((score for score in scores if score["zone_id"] == event.get("zone_id")), None)
    return {
        **result, "date_cible": (day_value + timedelta(days=1)).isoformat(), "source": "SageMaker",
        "nb_zones": len(scores), "zone_demandee": selected,
        "predictions": sorted(scores, key=lambda score: (-score["risk"], score["zone_id"]))[:8],
    }


def lambda_handler(event, context):
    import boto3
    from botocore.config import Config
    from botocore.exceptions import BotoCoreError, ClientError

    def client(service):
        if service == "sagemaker-runtime":
            return boto3.client(service, config=Config(retries={"total_max_attempts": 1}))
        return boto3.client(service)

    try:
        return dispatch(event, client, os.environ)
    except Unavailable as error:
        return {"error": str(error)}
    except (BotoCoreError, ClientError, OSError, EOFError, ValueError) as error:
        logging.getLogger(__name__).warning("Outil AWS indisponible (%s)", type(error).__name__)
        return {"error": "Outil indisponible. Vérifiez les permissions, les données et l'endpoint AWS."}
