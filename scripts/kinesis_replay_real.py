"""Rejeu de VRAIES données historiques (détections FIRMS + météo) dans Kinesis -> Lambda -> S3.

Différence avec scripts/kinesis_demo.py : la démo n'envoie que 2 jours inventés ; ici on envoie
chaque jour d'une vraie période (ex. août 2024), puis on vérifie que ce que la Lambda a écrit
dans S3 est identique à ce que le même nettoyage donne en local.

Deux étapes, comme pour la démo :
  1) Sur ton PC (aucune requête AWS) : on découpe les données de la période dans un petit zip.
       python scripts/kinesis_replay_real.py --pack real_slice.zip --start 2024-08-01 --end 2024-08-31
  2) Dans CloudShell (dossier du dépôt, zip décompressé dedans) : on rejoue vers AWS.
       python scripts/kinesis_replay_real.py --bucket $BUCKET --start 2024-08-01 --end 2024-08-31

À la fin, le flux Kinesis, la Lambda et son déclencheur sont supprimés (ils coûtent tant qu'ils existent).
Ce test vérifie la chaîne d'ingestion (Kinesis -> Lambda -> S3), pas l'entraînement du modèle.
"""

import argparse
import csv
import io
import json
import signal
import uuid
import zipfile
from contextlib import ExitStack
from datetime import date, timedelta
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from etl.kinesis_to_s3 import transform_day  # noqa: E402  (le même nettoyage que la Lambda)
from scripts.kinesis_demo import (  # noqa: E402  (on réutilise les outils de la démo)
    WAIT, build_grid, delete_and_check, delete_mapping, lambda_code, wait_until,
)

REAL_DIR = ROOT / "real"                       # créé en décompressant le zip fait à l'étape 1
MAX_DAYS = 60                                  # garde-fou : on reste sur un petit essai
MAX_RECORD_BYTES = 900_000                     # Kinesis refuse un enregistrement > 1 Mo


def days_between(start, end):
    day, stop = date.fromisoformat(start), date.fromisoformat(end)
    while day <= stop:
        yield day.isoformat()
        day += timedelta(days=1)


# ------------------------------------------------------------- lecture des données réelles
def read_fires(firms_dir, start, end):
    """Détections FIRMS de la période. Le nom d'un fichier = premier jour qu'il couvre (5 jours)."""
    first = (date.fromisoformat(start) - timedelta(days=6)).isoformat()
    columns, rows = [], []
    for path in sorted(Path(firms_dir).glob("*.csv")):
        if not first <= path.stem <= end:
            continue
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if "acq_date" not in (reader.fieldnames or []):
                print(f"Fichier FIRMS ignoré (vide ou invalide) : {path.name}")
                continue
            columns = columns or list(reader.fieldnames)
            rows += [row for row in reader if start <= row["acq_date"] <= end]
    return columns, rows


def read_weather(path, start, end):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames), [row for row in reader if start <= row["date"] <= end]


def write_csv(target, columns, rows):
    writer = csv.DictWriter(target, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def pack_slice(output, args):
    """Étape 1 : un petit zip avec seulement la période choisie (aucun appel AWS)."""
    fire_cols, fires = read_fires(args.firms_dir, args.start, args.end)
    weather_cols, weather = read_weather(args.weather, args.start, args.end)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, cols, rows in (("fires.csv", fire_cols, fires), ("weather.csv", weather_cols, weather)):
            buffer = io.StringIO()
            write_csv(buffer, cols, rows)
            archive.writestr(f"real/{name}", buffer.getvalue())
    print(f"{output} : {len(fires)} détections, {len(weather)} lignes météo, "
          f"du {args.start} au {args.end}")


def read_slice(real_dir):
    """Étape 2 : relit le zip décompressé."""
    out = {}
    for kind, name in (("fires", "fires.csv"), ("weather", "weather.csv")):
        with open(Path(real_dir) / name, newline="", encoding="utf-8") as handle:
            out[kind] = list(csv.DictReader(handle))
    return out


def read_slice_zip(path):
    """Lit directement le zip de la période (utilisé par le dashboard, sans décompresser)."""
    out = {}
    with zipfile.ZipFile(path) as archive:
        for kind, name in (("fires", "real/fires.csv"), ("weather", "real/weather.csv")):
            with archive.open(name) as raw:
                out[kind] = list(csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8", newline="")))
    return out


# ------------------------------------------------------------- lots envoyés à Kinesis
def build_payloads(data, start, end):
    """Un lot par (jour, type), comme dans la démo : {"kind", "date", "rows"}."""
    date_field = {"fires": "acq_date", "weather": "date"}
    payloads = []
    for day in days_between(start, end):
        for kind in ("fires", "weather"):
            rows = [row for row in data[kind] if row[date_field[kind]] == day]
            payload = {"kind": kind, "date": day, "rows": rows}
            size = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            if size > MAX_RECORD_BYTES:
                raise SystemExit(f"Lot {kind} du {day} trop gros pour Kinesis ({size} octets)")
            payloads.append(payload)
    return payloads


def expected_counts(payloads, grid):
    """Ce que le nettoyage doit donner, calculé en local avec le même code que la Lambda."""
    out = {}
    for payload in payloads:
        day, kind, _columns, cleaned = transform_day(payload, grid)
        out[kind, day] = (len(payload["rows"]), len(cleaned))
    return out


def daily_fire_stats(expected):
    """Détections brutes et conservées, jour par jour (pour le graphique du dashboard)."""
    return [{"date": day, "brutes": raw, "conservees": kept}
            for (kind, day), (raw, kept) in sorted(expected.items(), key=lambda x: x[0][1]) if kind == "fires"]


def list_keys(s3, bucket, prefix):
    keys, token = [], None
    while True:
        args = {"Bucket": bucket, "Prefix": prefix, **({"ContinuationToken": token} if token else {})}
        result = s3.list_objects_v2(**args)
        keys += [item["Key"] for item in result.get("Contents", [])]
        token = result.get("NextContinuationToken")
        if not token:
            return keys


def verify_outputs(s3, bucket, prefix, expected, seconds=300):
    """Attend les objets S3 puis compare chaque jour/type avec le résultat local."""
    wait_until(lambda: len(list_keys(s3, bucket, f"{prefix}/")) >= len(expected) * 2,
               "les objets S3 de la Lambda", seconds=seconds)
    problems, total_raw, total_clean = [], 0, 0
    for (kind, day), (raw_expected, clean_expected) in sorted(expected.items(), key=lambda x: (x[0][1], x[0][0])):
        path = f"{kind}/date={day}"
        raw = s3.get_object(Bucket=bucket, Key=f"{prefix}/raw/{path}/part.jsonl")["Body"].read().decode()
        clean = s3.get_object(Bucket=bucket, Key=f"{prefix}/clean/{path}/{kind}.csv")["Body"].read().decode()
        actual = (len(raw.splitlines()), len(list(csv.DictReader(io.StringIO(clean)))))
        total_raw += actual[0]
        total_clean += actual[1]
        if actual != (raw_expected, clean_expected):
            problems.append(f"{day} {kind} : S3 {actual}, attendu {(raw_expected, clean_expected)}")
    if problems:
        raise ValueError("Écarts entre S3 et le calcul local :\n  " + "\n  ".join(problems))
    print(f"S3 : {len(expected) * 2} objets vérifiés ({len(expected)} lots jour/type), "
          f"{total_raw} lignes brutes -> {total_clean} conservées", flush=True)


# ------------------------------------------------------------- exécution sur AWS
def run_replay(args):
    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    config = Config(connect_timeout=5, read_timeout=12, retries={"total_max_attempts": 3, "mode": "standard"})
    kinesis, lam, s3 = (session.client(name, config=config) for name in ("kinesis", "lambda", "s3"))
    role = session.client("iam", config=config).get_role(RoleName=args.role_name)["Role"]["Arn"]
    s3.head_bucket(Bucket=args.bucket)

    payloads = build_payloads(read_slice(args.real_dir), args.start, args.end)
    expected = expected_counts(payloads, build_grid())
    code = lambda_code()
    name = f"firesense-real-{uuid.uuid4().hex[:10]}"
    prefix = f"demo/kinesis-real/{name}"
    print(f"FireSense | {args.region} | {name} | {len(payloads)} lots", flush=True)

    with ExitStack() as cleanup:   # tout ce qui est créé ici est supprimé à la sortie, même en cas d'erreur
        cleanup.callback(delete_and_check, "flux Kinesis", kinesis.delete_stream,
                         kinesis.describe_stream_summary, StreamName=name)
        kinesis.create_stream(StreamName=name, ShardCount=1, StreamModeDetails={"StreamMode": "PROVISIONED"})
        kinesis.get_waiter("stream_exists").wait(StreamName=name, WaiterConfig=WAIT)
        summary = kinesis.describe_stream_summary(StreamName=name)["StreamDescriptionSummary"]
        print(f"Kinesis : {summary['StreamStatus']}, {summary['OpenShardCount']} shard", flush=True)

        cleanup.callback(delete_and_check, "fonction Lambda", lam.delete_function, lam.get_function,
                         FunctionName=name)
        lam.create_function(FunctionName=name, Runtime="python3.12", Role=role,
                            Handler="kinesis_to_s3.lambda_handler", Code={"ZipFile": code},
                            Timeout=60, MemorySize=128,
                            Environment={"Variables": {"FIRESENSE_BUCKET": args.bucket, "FIRESENSE_PREFIX": prefix}})
        lam.get_waiter("function_active_v2").wait(FunctionName=name, WaiterConfig=WAIT)
        mapping = lam.create_event_source_mapping(EventSourceArn=summary["StreamARN"], FunctionName=name,
                                                  StartingPosition="TRIM_HORIZON", BatchSize=10,
                                                  MaximumRetryAttempts=2, MaximumRecordAgeInSeconds=600)
        cleanup.callback(delete_mapping, lam, mapping["UUID"])
        wait_until(lambda: lam.get_event_source_mapping(UUID=mapping["UUID"])["State"] == "Enabled",
                   "activation du déclencheur Lambda")
        print("Lambda : déclencheur Kinesis activé", flush=True)

        for payload in payloads:
            kinesis.put_record(StreamName=name, PartitionKey=f'{payload["kind"]}-{payload["date"]}',
                               Data=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        print(f"Kinesis : {len(payloads)} lots envoyés ({args.start} -> {args.end})", flush=True)
        verify_outputs(s3, args.bucket, prefix, expected)
        print(f"Préfixe de preuve S3 : {prefix}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", required=True, help="premier jour (AAAA-MM-JJ)")
    parser.add_argument("--end", required=True, help="dernier jour (AAAA-MM-JJ)")
    parser.add_argument("--pack", type=Path, help="étape 1 : écrire le zip de la période (sans AWS)")
    parser.add_argument("--firms-dir", type=Path, default=ROOT / "data/raw/firms/VIIRS_SNPP_SP")
    parser.add_argument("--weather", type=Path, default=ROOT / "data/weather_daily.csv")
    parser.add_argument("--real-dir", type=Path, default=REAL_DIR)
    parser.add_argument("--bucket", help="bucket S3 existant (étape 2)")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile")
    parser.add_argument("--role-name", default="LabRole")
    args = parser.parse_args()
    days = list(days_between(args.start, args.end))
    if not 1 <= len(days) <= MAX_DAYS:
        parser.error(f"la période doit faire entre 1 et {MAX_DAYS} jours")
    if args.pack:
        pack_slice(args.pack, args)
        return
    if not args.bucket:
        parser.error("--bucket est obligatoire pour rejouer vers AWS")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    run_replay(args)


if __name__ == "__main__":
    main()
