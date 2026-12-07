"""Transforme des lots complets jour/type du flux Kinesis en objets S3."""

import base64
import csv
import io
import json
import math
import os
from datetime import date
from functools import lru_cache
from pathlib import Path

import boto3

FIRE_COLUMNS = ("latitude", "longitude", "acq_date", "acq_time", "confidence", "type", "zone_id")


@lru_cache(maxsize=1)
def load_grid():
    return json.loads(Path(__file__).with_name("replay_grid.json").read_text(encoding="utf-8"))


def clean_fires(rows, grid):
    for row in rows:
        if row["type"] != "0" or row["confidence"] == "l":
            continue
        i = math.floor((float(row["latitude"]) - grid["south"]) / grid["step"])
        j = math.floor((float(row["longitude"]) - grid["west"]) / grid["step"])
        zone = f"Z{i:03d}_{j:03d}"
        if zone in grid["zones"]:
            yield {**row, "zone_id": zone}


def clean_weather(rows, columns):
    for row in rows:
        clean = dict(row)
        for column in columns:
            if column in {"zone_id", "date"}:
                continue
            try:
                value = float(row[column])
                clean[column] = value if math.isfinite(value) else ""
            except (TypeError, ValueError):
                clean[column] = ""
        yield clean


def transform_day(payload, grid):
    """Nettoie un lot pour Lambda ou pour le rejeu dans Streamlit."""
    day = date.fromisoformat(payload["date"]).isoformat()
    kind = payload["kind"]
    rows = payload["rows"]
    if kind == "fires":
        columns = FIRE_COLUMNS
        cleaned = list(clean_fires(rows, grid))
        date_field = "acq_date"
    elif kind == "weather":
        columns = list(rows[0]) if rows else ["zone_id", "date"]
        cleaned = list(clean_weather(rows, columns))
        date_field = "date"
    else:
        raise ValueError(f"Type de lot inconnu : {kind}")
    if any(row[date_field] != day for row in rows):
        raise ValueError(f"Le lot {kind} contient une ligne hors du jour {day}")
    return day, kind, columns, cleaned


def write_day(s3, bucket, prefix, payload, grid):
    day, kind, columns, cleaned = transform_day(payload, grid)
    rows = payload["rows"]
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    writer.writerows(cleaned)
    path = f"{kind}/date={day}"
    raw = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    s3.put_object(Bucket=bucket, Key=f"{prefix}/raw/{path}/part.jsonl",
                  Body=raw.encode("utf-8"), ContentType="application/x-ndjson")
    s3.put_object(Bucket=bucket, Key=f"{prefix}/clean/{path}/{kind}.csv",
                  Body=csv_buffer.getvalue().encode("utf-8"), ContentType="text/csv")
    return day, kind, len(rows), len(cleaned)


def lambda_handler(event, _context):
    s3 = boto3.client("s3")
    grid = load_grid()
    for record in event["Records"]:
        payload = json.loads(base64.b64decode(record["kinesis"]["data"], validate=True))
        day, kind, raw_count, clean_count = write_day(
            s3, os.environ["FIRESENSE_BUCKET"], os.environ["FIRESENSE_PREFIX"], payload, grid,
        )
        print(f"FireSense {day} {kind}: {raw_count} reçus, {clean_count} conservés")
