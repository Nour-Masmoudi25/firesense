"""Rejoue des données réelles dans Kafka (Redpanda), jour après jour, comme un flux en direct.

Pourquoi "rejouer" ? On ne peut pas attendre de vrais feux pendant la démo. On prend des jours
passés (déjà téléchargés) et on les envoie un par un. Pour le reste du système, c'est
indiscernable d'un flux temps réel : sur AWS on branchera la vraie source, rien d'autre ne change.

Deux topics :
  fires_raw   : une détection FIRMS = un message (JSON, telle que reçue, AVANT tout filtrage)
  weather_raw : une ligne (zone, jour) de météo = un message
À la fin de chaque jour, un message spécial {"type": "day_end", "date": ...} est envoyé sur
chaque topic : il dit au consommateur "ce jour est complet, tu peux l'écrire".

Prérequis : docker compose up -d ; topics créés ; pip install confluent-kafka
Usage     : python ingestion/replay_producer.py --start 2025-07-01 --end 2025-07-10 --seconds-per-day 1
"""
import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from confluent_kafka import Producer

BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP", "localhost:19092")
TOPIC_FIRES = os.getenv("TOPIC_FIRES", "fires_raw")
TOPIC_WEATHER = os.getenv("TOPIC_WEATHER", "weather_raw")


def send(producer, topic, day, payload):
    producer.produce(topic, key=day, value=json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    producer.poll(0)   # laisse la bibliothèque traiter les accusés de réception


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="premier jour rejoué (AAAA-MM-JJ)")
    ap.add_argument("--end", required=True, help="dernier jour rejoué")
    ap.add_argument("--seconds-per-day", type=float, default=1.0, help="pause entre deux jours")
    ap.add_argument("--firms-dir", default="data/raw/firms/VIIRS_SNPP_SP")
    ap.add_argument("--weather", default="data/weather_daily.csv")
    args = ap.parse_args()

    # --- Chargement des données à rejouer (en mémoire ; quelques jours seulement)
    files = sorted(Path(args.firms_dir).glob("*.csv"))
    if not files:
        raise SystemExit(f"Aucun fichier FIRMS dans {args.firms_dir}")
    fires = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in files], ignore_index=True)
    fires = fires[(fires["acq_date"] >= args.start) & (fires["acq_date"] <= args.end)]
    weather = pd.read_csv(args.weather, dtype=str, keep_default_na=False)
    weather = weather[(weather["date"] >= args.start) & (weather["date"] <= args.end)]
    fires_by_day = {d: g for d, g in fires.groupby("acq_date")}
    weather_by_day = {d: g for d, g in weather.groupby("date")}

    producer = Producer({"bootstrap.servers": BOOTSTRAP})
    print(f"Rejeu de {args.start} à {args.end} vers {BOOTSTRAP} "
          f"({len(fires)} détections, {len(weather)} lignes météo)")

    for ts in pd.date_range(args.start, args.end):
        day = ts.strftime("%Y-%m-%d")
        n_f = n_w = 0
        for row in fires_by_day.get(day, pd.DataFrame()).to_dict("records"):
            send(producer, TOPIC_FIRES, day, row)
            n_f += 1
        for row in weather_by_day.get(day, pd.DataFrame()).to_dict("records"):
            send(producer, TOPIC_WEATHER, day, row)
            n_w += 1
        # Marqueurs de fin de journée (un par topic)
        send(producer, TOPIC_FIRES, day, {"type": "day_end", "date": day})
        send(producer, TOPIC_WEATHER, day, {"type": "day_end", "date": day})
        producer.flush()
        print(f"{day} : {n_f} détections, {n_w} lignes météo envoyées")
        time.sleep(args.seconds_per_day)
    print("Terminé.")
