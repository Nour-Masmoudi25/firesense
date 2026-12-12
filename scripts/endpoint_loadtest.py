"""Test de charge de l'endpoint SageMaker FireSense : latence, débit, erreurs, et métriques CloudWatch.

Le script crée un endpoint temporaire (comme scripts/sagemaker_aws.py test-endpoint), lui envoie des
centaines de requêtes réelles (jours de août 2024), mesure les temps de réponse, relit les métriques
CloudWatch de l'endpoint, puis SUPPRIME l'endpoint (même en cas d'erreur).

Deux scénarios :
  - "jour complet" : 1 requête = les 258 zones d'un jour (c'est ce que fait le dashboard)
  - "une zone"     : 1 requête = 1 seule zone
Option --api-url : mesure aussi l'API sans serveur (jeton dans la variable FIRESENSE_TOKEN), qui limite
volontairement à 5 requêtes par seconde : on doit voir des réponses 429 (« trop de requêtes »).

Usage (CloudShell, dossier du dépôt) :
  python scripts/endpoint_loadtest.py --bucket $BUCKET --role-arn $ROLE --training-job firesense-train-...
Coût estimé : endpoint ml.m5.large ≈ 0,12 $/h pendant 20 à 30 minutes ≈ 0,05 $.
"""

import argparse
import csv
import gzip
import io
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.feature_names import FEATURES, FIRE_FEATURES  # noqa: E402

FIRST_DAY = "2024-08-01"
MAX_REQUESTS = 2000                       # garde-fou : un essai, pas une attaque
CLOUDWATCH_METRICS = ("Invocations", "Invocation4XXErrors", "Invocation5XXErrors")


# ------------------------------------------------------------- données de test
def day_range(first, count):
    start = datetime.strptime(first, "%Y-%m-%d").date()
    return [(start + timedelta(days=i)).isoformat() for i in range(count)]


def load_days(csv_file, days):
    """Lit le jeu de données UNE fois et garde les lignes des jours demandés : {jour: [variables, ...]}."""
    wanted, out = set(days), {day: [] for day in days}
    for row in csv.DictReader(csv_file):
        if row["date"] in wanted:
            record = {name: float(row[name]) for name in FEATURES + FIRE_FEATURES}
            if all(map(math.isfinite, record.values())):
                out[row["date"]].append(record)
    return out


def read_days_from_s3(s3, dataset_uri, days):
    uri = urlsplit(dataset_uri)
    body = s3.get_object(Bucket=uri.netloc, Key=uri.path.lstrip("/"))["Body"]
    with gzip.GzipFile(fileobj=body) as data:
        return load_days(io.TextIOWrapper(data, encoding="utf-8", newline=""), days)


def full_day_bodies(by_day):
    return [json.dumps({"records": rows}).encode() for rows in by_day.values() if rows]


def single_zone_bodies(by_day):
    return [json.dumps({"records": [rows[0]]}).encode() for rows in by_day.values() if rows]


# ------------------------------------------------------------- mesures
def percentile(sorted_values, p):
    """Percentile « au plus proche » (suffisant pour un rapport)."""
    if not sorted_values:
        return None
    index = max(0, min(len(sorted_values) - 1, math.ceil(p / 100 * len(sorted_values)) - 1))
    return sorted_values[index]


def measure(call, bodies, requests, workers):
    """Envoie `requests` requêtes (en tournant sur `bodies`) avec `workers` fils en parallèle.
    `call(body)` renvoie un résultat (ex. code HTTP) ou lève une exception (= erreur)."""
    requests = min(requests, MAX_REQUESTS)

    def one(i):
        started = time.perf_counter()
        try:
            result, error = call(bodies[i % len(bodies)]), None
        except Exception as exc:  # noqa: BLE001
            result, error = None, type(exc).__name__
        return (time.perf_counter() - started) * 1000, result, error

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(one, range(requests)))
    return {"requests": requests, "workers": workers, "seconds": time.perf_counter() - started, "results": results}


def summarize(measurement, records_per_request=1):
    ok = sorted(ms for ms, _, error in measurement["results"] if error is None)
    errors = sum(1 for _, _, error in measurement["results"] if error is not None)
    statuses = {}
    for _, result, error in measurement["results"]:
        key = error or result
        statuses[str(key)] = statuses.get(str(key), 0) + 1
    seconds = measurement["seconds"]
    return {"requests": measurement["requests"], "workers": measurement["workers"], "errors": errors,
            "statuses": statuses, "seconds": round(seconds, 1),
            "requests_per_second": round(measurement["requests"] / seconds, 1) if seconds else None,
            "records_per_second": round(len(ok) * records_per_request / seconds, 1) if seconds else None,
            "latency_ms": {"p50": percentile(ok, 50), "p95": percentile(ok, 95), "p99": percentile(ok, 99),
                           "max": ok[-1] if ok else None}}


def endpoint_call(runtime, name):
    def call(body):
        response = runtime.invoke_endpoint(EndpointName=name, ContentType="application/json",
                                           Accept="application/json", Body=body)
        return len(json.load(response["Body"])["predictions"])
    return call


def api_call(url, token):
    """Renvoie le code HTTP (429 compris, c'est ce qu'on veut compter), sans lever d'exception."""
    def call(_body):
        request = urllib.request.Request(url, headers={"x-firesense-token": token})
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                return response.status
        except urllib.error.HTTPError as error:
            return error.code
    return call


# ------------------------------------------------------------- CloudWatch
def cloudwatch_summary(cw, endpoint, start, end):
    """Métriques mesurées par AWS pour l'endpoint (en microsecondes pour les latences)."""
    dims = [{"Name": "EndpointName", "Value": endpoint}, {"Name": "VariantName", "Value": "AllTraffic"}]
    base = dict(Namespace="AWS/SageMaker", Dimensions=dims, StartTime=start, EndTime=end, Period=60)
    out = {}
    for metric in CLOUDWATCH_METRICS:
        points = cw.get_metric_statistics(MetricName=metric, Statistics=["Sum"], **base)["Datapoints"]
        out[metric] = sum(p["Sum"] for p in points)
    for metric in ("ModelLatency", "OverheadLatency"):
        points = cw.get_metric_statistics(MetricName=metric, Statistics=["Average", "Maximum"], **base)["Datapoints"]
        if points:
            out[metric + "_ms"] = {"average": round(sum(p["Average"] for p in points) / len(points) / 1000, 1),
                                   "max": round(max(p["Maximum"] for p in points) / 1000, 1)}
        ext = cw.get_metric_statistics(MetricName=metric, ExtendedStatistics=["p50", "p95"], **base)["Datapoints"]
        if ext:
            out[metric + "_percentiles_ms"] = {
                p: round(sum(d["ExtendedStatistics"][p] for d in ext) / len(ext) / 1000, 1) for p in ("p50", "p95")}
    return out


# ------------------------------------------------------------- exécution
def show(title, summary):
    print(f"\n{title}")
    print(f"  {summary['requests']} requêtes, {summary['workers']} en parallèle, {summary['seconds']} s, "
          f"{summary['requests_per_second']} req/s, erreurs : {summary['errors']}, codes : {summary['statuses']}")
    latency = summary["latency_ms"]
    if latency["p50"] is None:
        print("  aucune réponse réussie")
        return
    print(f"  latence (ms) : p50 {latency['p50']:.0f}  p95 {latency['p95']:.0f}  "
          f"p99 {latency['p99']:.0f}  max {latency['max']:.0f}")


def run(args, aws):
    from botocore.config import Config
    from scripts.sagemaker_aws import temporary_endpoint

    args.dataset_uri = f"s3://{args.bucket}/train/dataset.csv.gz"
    print("Lecture des jours de test dans S3 (environ une minute)…", flush=True)
    by_day = read_days_from_s3(aws.client("s3"), args.dataset_uri, day_range(FIRST_DAY, args.days))
    full, single = full_day_bodies(by_day), single_zone_bodies(by_day)
    if not full:
        raise SystemExit("Aucun jour trouvé dans le jeu de données.")
    zones = len(next(iter(v for v in by_day.values() if v)))
    results = {"date": datetime.now(timezone.utc).isoformat(), "days": len(full), "zones_per_day": zones}

    started = datetime.now(timezone.utc) - timedelta(minutes=1)
    with temporary_endpoint(args, aws, f"firesense-loadtest-{uuid4().hex[:8]}") as name:
        runtime = aws.client("sagemaker-runtime", config=Config(read_timeout=60, retries={"total_max_attempts": 1}))
        call = endpoint_call(runtime, name)
        call(full[0])                                           # échauffement (hors mesure)
        results["endpoint_full_day"] = summarize(measure(call, full, args.requests_full, args.workers), zones)
        show(f"Endpoint, jour complet ({zones} zones par requête)", results["endpoint_full_day"])
        results["endpoint_one_zone"] = summarize(measure(call, single, args.requests_single, args.workers), 1)
        show("Endpoint, une zone par requête", results["endpoint_one_zone"])
        if args.api_url:
            token = os.environ.get("FIRESENSE_TOKEN", "")
            if not token:
                print("\nAPI ignorée : variable FIRESENSE_TOKEN absente.")
            else:
                url = args.api_url.rstrip("/") + "/risk?date=2025-08-23&zone=Z000_000"
                results["api"] = summarize(measure(api_call(url, token), [b""], args.requests_api, args.api_workers))
                show("API sans serveur (limite : 5 requêtes par seconde)", results["api"])
        print(f"\nAttente de {args.metrics_wait} s : CloudWatch publie ses métriques avec un léger retard…", flush=True)
        time.sleep(args.metrics_wait)
        results["cloudwatch"] = cloudwatch_summary(aws.client("cloudwatch"), name, started,
                                                   datetime.now(timezone.utc) + timedelta(minutes=1))
        print("\nCloudWatch (mesuré par AWS) :", json.dumps(results["cloudwatch"], ensure_ascii=False))
    Path("loadtest_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRésultats enregistrés : loadtest_results.json (l'endpoint a été supprimé)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--training-job", required=True, help="job d'entraînement FireSense terminé (Completed)")
    parser.add_argument("--days", type=int, default=20, help="nombre de jours distincts utilisés (depuis 2024-08-01)")
    parser.add_argument("--requests-full", type=int, default=150)
    parser.add_argument("--requests-single", type=int, default=300)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--api-url", help="URL de l'API sans serveur (facultatif ; jeton dans FIRESENSE_TOKEN)")
    parser.add_argument("--requests-api", type=int, default=60)
    parser.add_argument("--api-workers", type=int, default=8)
    parser.add_argument("--metrics-wait", type=int, default=180, help="attente avant de lire CloudWatch (secondes)")
    args = parser.parse_args()
    if not 1 <= args.days <= 60 or max(args.requests_full, args.requests_single, args.requests_api) > MAX_REQUESTS:
        parser.error(f"--days entre 1 et 60 ; requêtes au plus {MAX_REQUESTS}")

    import boto3

    run(args, boto3.Session(profile_name=args.profile, region_name=args.region))


if __name__ == "__main__":
    main()
