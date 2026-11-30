"""Lit les topics Kafka, nettoie, et écrit dans le stockage S3 (local = S3Proxy, AWS = vrai S3).

Pour chaque jour terminé (message "day_end") on écrit DEUX versions :
  bucket RAW   : les messages tels que reçus, en JSON lignes  (traçabilité, on peut tout rejouer)
  bucket CLEAN : version propre en CSV
       fires   : on ne garde que type 0 (végétation) et confiance != 'l', on ajoute zone_id,
                 on retire les zones à source de chaleur fixe (data/excluded_zones.txt)
       weather : colonnes numériques propres

Même logique que ml/build_dataset.py, mais appliquée jour par jour au fil de l'eau.

Chemins : <bucket>/fires/date=AAAA-MM-JJ/...   et   <bucket>/weather/date=AAAA-MM-JJ/...

Prérequis : docker compose up -d ; pip install confluent-kafka boto3
Usage     : python etl/consume_to_s3.py            (Ctrl+C pour arrêter, ou s'arrête seul après 30 s sans message)
"""
import argparse
import csv
import io
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.exceptions import ClientError
from confluent_kafka import Consumer

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:19092")
TOPIC_FIRES = os.getenv("TOPIC_FIRES", "fires_raw")
TOPIC_WEATHER = os.getenv("TOPIC_WEATHER", "weather_raw")
ENDPOINT = os.getenv("S3_ENDPOINT", "http://localhost:9000") or None   # None = vrai S3
BUCKET_RAW = os.getenv("S3_BUCKET_RAW", "firesense-raw")
BUCKET_CLEAN = os.getenv("S3_BUCKET_CLEAN", "firesense-clean")


def make_s3():
    s3 = boto3.client("s3", endpoint_url=ENDPOINT,
                      aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"),
                      aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"),
                      region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
    for b in (BUCKET_RAW, BUCKET_CLEAN):
        try:
            s3.create_bucket(Bucket=b)
        except ClientError as e:
            if e.response["Error"]["Code"] not in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
                raise
    return s3


def load_grid(path="data/grid.csv", excluded="data/excluded_zones.txt"):
    g = pd.read_csv(path)
    west, south = g["west"].min(), g["south"].min()
    step = round(float((g["east"] - g["west"]).iloc[0]), 6)
    exc = Path(excluded)
    return west, south, step, set(g["zone_id"]), (set(exc.read_text(encoding="utf-8").split()) if exc.exists() else set())


def clean_fires(rows, grid):
    """Mêmes filtres que build_dataset.py. Renvoie un DataFrame propre (peut être vide)."""
    west, south, step, zones, excluded = grid
    cols = ["latitude", "longitude", "acq_date", "acq_time", "confidence", "type", "zone_id"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    df = df[(df["type"] == "0") & (df["confidence"] != "l")].copy()
    i = np.floor((df["latitude"].astype(float) - south) / step).astype(int)
    j = np.floor((df["longitude"].astype(float) - west) / step).astype(int)
    df["zone_id"] = "Z" + i.astype(str).str.zfill(3) + "_" + j.astype(str).str.zfill(3)
    df = df[df["zone_id"].isin(zones) & ~df["zone_id"].isin(excluded)]
    return df.reindex(columns=cols)


def clean_weather(rows):
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for c in df.columns.difference(["zone_id", "date"]):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def put_text(s3, bucket, key, text):
    s3.put_object(Bucket=bucket, Key=key, Body=text.encode("utf-8"))


def write_day(s3, kind, day, rows, grid):
    """Écrit les versions raw et clean d'un jour. Renvoie (nb reçu, nb gardé)."""
    base = f"{kind}/date={day}"
    put_text(s3, BUCKET_RAW, f"{base}/part.jsonl", "\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    df = clean_fires(rows, grid) if kind == "fires" else clean_weather(rows)
    buf = io.StringIO()
    df.to_csv(buf, index=False, quoting=csv.QUOTE_MINIMAL)
    put_text(s3, BUCKET_CLEAN, f"{base}/{kind}.csv", buf.getvalue())
    return len(rows), len(df)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--idle-timeout", type=int, default=30, help="s'arrêter après N s sans message")
    ap.add_argument("--group", default="firesense-etl")
    args = ap.parse_args()

    s3, grid = make_s3(), load_grid()
    consumer = Consumer({"bootstrap.servers": BOOTSTRAP, "group.id": args.group,
                         "auto.offset.reset": "earliest", "enable.auto.commit": True})
    consumer.subscribe([TOPIC_FIRES, TOPIC_WEATHER])
    kind_of = {TOPIC_FIRES: "fires", TOPIC_WEATHER: "weather"}
    buffers = defaultdict(list)          # (type de donnée, jour) -> messages en attente
    last_msg = time.time()
    print(f"En écoute sur {BOOTSTRAP} ({TOPIC_FIRES}, {TOPIC_WEATHER}) -> S3 {ENDPOINT or 'AWS'}")
    try:
        while time.time() - last_msg < args.idle_timeout:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                print("erreur Kafka :", msg.error())
                continue
            last_msg = time.time()
            kind, payload = kind_of[msg.topic()], json.loads(msg.value().decode("utf-8"))
            if payload.get("type") == "day_end":                     # jour complet -> on écrit
                day = payload["date"]
                n_in, n_out = write_day(s3, kind, day, buffers.pop((kind, day), []), grid)
                print(f"{day} {kind:8s} : {n_in} reçus -> {n_out} gardés (raw + clean écrits)")
            else:
                day = msg.key().decode("utf-8")
                buffers[(kind, day)].append(payload)
    except KeyboardInterrupt:
        pass
    finally:
        consumer.close()
    print("Arrêt du consommateur.")
