# Démonstration FireSense en local

## Rejouer deux jours dans Kafka

Les petits fichiers synthétiques sous `tests/fixtures` permettent de vérifier le trajet producteur → Redpanda → ETL → S3Proxy depuis un clone du dépôt. Ils sont réservés à cette démo. Les scores du dashboard proviennent du modèle entraîné sur le jeu historique.

Depuis la racine du dépôt, dans PowerShell avec Docker Desktop démarré et l’environnement Python activé :

```powershell
python -m pip install -r requirements.txt
python scripts/unpack_share.py
docker compose -p firesense-demo up -d

$run = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
$env:KAFKA_BOOTSTRAP = 'localhost:19092'
$env:TOPIC_FIRES = "fires-demo-$run"
$env:TOPIC_WEATHER = "weather-demo-$run"
$env:S3_ENDPOINT = 'http://localhost:9000'
$env:AWS_ACCESS_KEY_ID = 'minioadmin'
$env:AWS_SECRET_ACCESS_KEY = 'minioadmin'
$env:AWS_DEFAULT_REGION = 'us-east-1'
$env:S3_BUCKET_RAW = 'firesense-demo-raw'
$env:S3_BUCKET_CLEAN = 'firesense-demo-clean'

docker compose -p firesense-demo exec -T redpanda rpk topic create $env:TOPIC_FIRES $env:TOPIC_WEATHER
python ingestion/replay_producer.py --start 2030-06-01 --end 2030-06-02 --seconds-per-day 0 --firms-file tests/fixtures/firms_demo.csv --weather tests/fixtures/weather_demo.csv
python etl/consume_to_s3.py --group "firesense-demo-$run" --idle-timeout 15
```

Le 1er juin, le consumer doit conserver une détection sur trois. Les deux lignes écartées représentent un signal de faible confiance et une source de chaleur non végétale. Le 2 juin, le marqueur de fin permet d’écrire un CSV de feux vide avec ses en-têtes. Les lignes météo sont conservées pour les deux jours.

Pour lire le CSV nettoyé du premier jour dans S3Proxy :

```powershell
python -c "from etl.consume_to_s3 import BUCKET_CLEAN, make_s3; s3 = make_s3(); print(s3.get_object(Bucket=BUCKET_CLEAN, Key='fires/date=2030-06-01/fires.csv')['Body'].read().decode())"
docker compose -p firesense-demo down
```

## Démontrer l’assistant Streamlit

```powershell
python -m unittest discover -s tests -v
python -m streamlit run app/dashboard.py
```

Sélectionner le 4 juin 2024 dans le jeu de test, puis la zone `Z000_000`. Dans l’assistant, cliquer sur **Risque de la zone choisie ?** et dérouler **Outils appelés**. Le résultat local attendu est un niveau faible et un score arrondi de 0,6 % pour le 5 juin 2024. L’exemple **Que faire avec un barbecue ?** montre une réponse de prévention avec sa source.

Pour essayer le mode Groq, copier `.env.example` en `.env` si besoin et renseigner `GROQ_API_KEY` dans le fichier local. Redémarrer Streamlit après le changement. La commande ci-dessous vérifie l’accès au modèle et la capacité d’appeler un outil. Le dashboard fonctionne aussi en mode gabarit.

```powershell
python agent/core.py --check-llm
```
