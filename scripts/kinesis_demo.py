"""Essai de deux jours sur un shard Kinesis, une Lambda temporaire et un bucket S3 existant.

Utiliser --pack pour préparer un paquet CloudShell sans aucune requête AWS.
L'exécution laisse les huit objets de preuve sous un préfixe dédié dans le bucket.
"""

import argparse
import csv
import gzip
import io
import json
import signal
import time
import uuid
import zipfile
from contextlib import ExitStack
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
DAYS = ("2030-06-01", "2030-06-02")
EXPECTED = {("fires", DAYS[0]): (3, 1), ("fires", DAYS[1]): (0, 0),
            ("weather", DAYS[0]): (2, 2), ("weather", DAYS[1]): (1, 1)}
NOT_FOUND = {"ResourceNotFoundException", "NoSuchKey", "404"}
WAIT = {"Delay": 3, "MaxAttempts": 45}


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def build_grid():
    rows = read_csv(ROOT / "share/grid.csv.gz")
    with gzip.open(ROOT / "share/dataset.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        active_zones = sorted({row["zone_id"] for row in csv.DictReader(handle)})
    return {"west": min(float(row["west"]) for row in rows),
            "south": min(float(row["south"]) for row in rows),
            "step": round(float(rows[0]["east"]) - float(rows[0]["west"]), 6),
            "zones": active_zones}


def pack_cloudshell(output):
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in (Path(__file__), ROOT / "scripts/aws_cleanup.py", ROOT / "etl/kinesis_to_s3.py",
                       FIXTURES / "firms_demo.csv", FIXTURES / "weather_demo.csv"):
            archive.write(source, source.relative_to(ROOT))
        archive.writestr("etl/replay_grid.json", json.dumps(build_grid()))


def lambda_code():
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROOT / "etl/kinesis_to_s3.py", "kinesis_to_s3.py")
        grid_file = ROOT / "etl/replay_grid.json"
        archive.writestr("replay_grid.json", grid_file.read_text(encoding="utf-8") if grid_file.exists()
                         else json.dumps(build_grid()))
    return bundle.getvalue()


def records():
    for kind, filename, date_field in (("fires", "firms_demo.csv", "acq_date"),
                                       ("weather", "weather_demo.csv", "date")):
        rows = read_csv(FIXTURES / filename)
        for day in DAYS:
            yield {"kind": kind, "date": day, "rows": [row for row in rows if row[date_field] == day]}


def wait_until(check, description, seconds=120):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return
        time.sleep(3)
    raise TimeoutError(f"Délai dépassé : {description}")


def is_missing(operation, **kwargs):
    try:
        operation(**kwargs)
    except ClientError as error:
        if error.response["Error"]["Code"] in NOT_FOUND:
            return True
        raise
    return False


def delete_and_check(label, delete, get, **kwargs):
    if not is_missing(delete, **kwargs):
        wait_until(lambda: is_missing(get, **kwargs), f"suppression de {label}")
    print(f"Nettoyage confirmé : {label}", flush=True)


def delete_mapping(lam, mapping_id):
    args = {"UUID": mapping_id}
    try:
        delete_and_check("déclencheur Lambda", lam.delete_event_source_mapping, lam.get_event_source_mapping, **args)
    except lam.exceptions.ResourceConflictException:
        wait_until(lambda: lam.get_event_source_mapping(**args)["State"] not in {"Creating", "Updating", "Enabling"},
                   "fin de transition du déclencheur")
        delete_and_check("déclencheur Lambda", lam.delete_event_source_mapping, lam.get_event_source_mapping, **args)


def verify_outputs(s3, bucket, prefix):
    def finished():
        result = s3.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/")
        return result["KeyCount"] == len(EXPECTED) * 2

    wait_until(finished, "les huit objets S3", seconds=180)
    for (kind, day), expected in EXPECTED.items():
        path = f"{kind}/date={day}"
        raw = s3.get_object(Bucket=bucket, Key=f"{prefix}/raw/{path}/part.jsonl")["Body"].read().decode()
        clean = s3.get_object(Bucket=bucket, Key=f"{prefix}/clean/{path}/{kind}.csv")["Body"].read().decode()
        rows = list(csv.DictReader(io.StringIO(clean)))
        actual = len(raw.splitlines()), len(rows)
        if actual != expected or (kind == "fires" and rows and rows[0]["zone_id"] != "Z004_012"):
            raise ValueError(f"Données S3 inattendues pour {path} : {actual}")
        print(f"{day} {kind:7s} : {actual[0]} brut, {actual[1]} nettoyé", flush=True)
    print("S3 : 8 objets vérifiés", flush=True)


def run_demo(args):
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    config = Config(connect_timeout=5, read_timeout=12, retries={"total_max_attempts": 3, "mode": "standard"})
    kinesis = session.client("kinesis", config=config)
    lam = session.client("lambda", config=config)
    s3 = session.client("s3", config=config)
    role = session.client("iam", config=config).get_role(RoleName=args.role_name)["Role"]["Arn"]
    s3.head_bucket(Bucket=args.bucket)
    code = lambda_code()
    payloads = list(records())
    name = f"firesense-kinesis-{uuid.uuid4().hex[:10]}"
    prefix = f"demo/kinesis/{name}"
    print(f"FireSense | {args.region} | {name}", flush=True)

    with ExitStack() as cleanup:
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
                            Timeout=15, MemorySize=128,
                            Environment={"Variables": {"FIRESENSE_BUCKET": args.bucket, "FIRESENSE_PREFIX": prefix}})
        lam.get_waiter("function_active_v2").wait(FunctionName=name, WaiterConfig=WAIT)
        mapping = lam.create_event_source_mapping(EventSourceArn=summary["StreamARN"], FunctionName=name,
                                                  StartingPosition="TRIM_HORIZON", BatchSize=4,
                                                  MaximumRetryAttempts=2, MaximumRecordAgeInSeconds=300)
        cleanup.callback(delete_mapping, lam, mapping["UUID"])
        wait_until(lambda: lam.get_event_source_mapping(UUID=mapping["UUID"])["State"] == "Enabled",
                   "activation du déclencheur Lambda")
        print("Lambda : déclencheur Kinesis activé", flush=True)

        for payload in payloads:
            kinesis.put_record(StreamName=name, PartitionKey=payload["kind"],
                               Data=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        print(f"Kinesis : {len(payloads)} lots envoyés", flush=True)
        verify_outputs(s3, args.bucket, prefix)
        print(f"Préfixe de preuve S3 : {prefix}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, help="préparer un zip CloudShell sans déployer")
    parser.add_argument("--bucket", help="bucket privé existant")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile")
    parser.add_argument("--role-name", default="LabRole")
    args = parser.parse_args()
    if args.pack:
        pack_cloudshell(args.pack)
        return
    if not args.bucket:
        parser.error("--bucket est obligatoire pour exécuter l’essai")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    run_demo(args)


if __name__ == "__main__":
    main()
