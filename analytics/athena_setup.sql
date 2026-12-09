-- Création de la base et des deux tables Athena. Athena LIT directement les fichiers dans S3 (rien n'est copié).
-- {BUCKET} est remplacé par le nom de ton bucket par scripts/athena_run.py.

-- name: base
CREATE DATABASE IF NOT EXISTS firesense;

-- name: table_dataset
-- Le jeu d'entraînement complet : une ligne = (zone, jour), variables + étiquettes.
CREATE EXTERNAL TABLE IF NOT EXISTS firesense.dataset (
  zone_id string, `date` string, split string,
  tmax double, rh_min double, wind_max double, precip double, soil double, et0 double,
  dry_days bigint, rain_7d double, rain_30d double, tmax_mean3 double, rh_min_mean3 double,
  tmax_lag1 double, rh_min_lag1 double, month bigint, doy bigint, lat double, lon double,
  tmax_anom double, rh_min_anom double, soil_anom double, zone_rate double,
  fire_1d bigint, fire_3d bigint, fire_7d bigint, nbr_fire_1d bigint, nbr_fire_7d bigint,
  label_d1 bigint, label_d2 bigint, label_d3 bigint
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 's3://{BUCKET}/lake/dataset/'
TBLPROPERTIES ('skip.header.line.count'='1');

-- name: table_predictions
-- Les prédictions du modèle (validation 2023 + test 2024-2025) : risque, niveau et feu observé le lendemain.
CREATE EXTERNAL TABLE IF NOT EXISTS firesense.predictions (
  `date` string, zone_id string, lat double, lon double, split string,
  risk double, level string, label_d1 bigint,
  fire_1d bigint, fire_3d bigint, fire_7d bigint, nbr_fire_1d bigint, nbr_fire_7d bigint
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
STORED AS TEXTFILE
LOCATION 's3://{BUCKET}/lake/predictions/'
TBLPROPERTIES ('skip.header.line.count'='1');
