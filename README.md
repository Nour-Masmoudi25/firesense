# FireSense Tunisie

FireSense estime, par zone de 0,25°, le risque qu’un feu de végétation soit détecté le lendemain dans le nord de la Tunisie. Le dashboard Streamlit permet de rejouer des jours historiques et l’assistant explique les scores calculés par le modèle.

## Lancer le dashboard

Depuis la racine du dépôt, dans PowerShell avec Python installé.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe scripts/unpack_share.py
.venv/Scripts/python.exe -m unittest discover -s tests -q
.venv/Scripts/python.exe -m streamlit run app/dashboard.py
```

Pour la démo, choisir le **4 juin 2024** et la zone **`Z000_000`**, puis demander le risque de la zone choisie. La régression logistique donne un score arrondi de **0,6 %**, niveau **faible**, pour le 5 juin. L’option Groq utilise une clé personnelle dans un fichier `.env` créé à partir de `.env.example`. Le gabarit local fonctionne dès la première exécution.

Le [guide de démonstration](docs/DEMO_LOCALE.md) couvre aussi les deux jours de rejeu synthétique dans Redpanda, le nettoyage ETL et la lecture dans S3Proxy. Ce petit jeu sert à vérifier le flux. Le dashboard utilise les scores calculés sur des journées historiques.

Dans Streamlit, ouvrir **Démo Kinesis** pour exécuter le même nettoyage que la Lambda de l’essai AWS et comparer les données brutes et nettoyées. Cette vue fonctionne en local sur les échantillons du dépôt, sans identifiants AWS.

## Résultats du modèle

Le jeu de test 2024–2025 donne une AUC-PR de **0,131** pour la régression logistique, **0,124** pour XGBoost et **0,066** pour la climatologie. Les niveaux élevé et très élevé couvrent environ 5 % des zones-jours et concentrent environ 39 % des positifs. Le modèle sert à classer les zones par risque relatif.

## Exécution sur AWS Learner Lab

| Composant | État vérifié |
| --- | --- |
| Amazon S3 | Dataset déposé dans un bucket privé, artefact du modèle conservé. |
| SageMaker | Job d’entraînement terminé sur `ml.m5.large`. Inférence testée sur 258 zones en un appel. Les deux endpoints de démo ont été supprimés. |
| AWS Lambda | Trois invocations de démo pour la prévention, les détections historiques et le bulletin. Ressources de démo nettoyées. |
| Kinesis Data Streams | Remplacement de MSK testé sur AWS. Une Lambda a consommé quatre lots et produit huit objets S3. Le flux et la fonction temporaire ont été supprimés. |
| Amazon Bedrock et Amazon MSK | Accès refusé dans `us-east-1` lors de l’audit du 7 décembre 2026. Ces composants restent dans l’architecture cible. |
| SageMaker Pipelines | Aucun pipeline FireSense déployé dans le lab. Les étapes validées utilisent des scripts. |

Voir le [test Kinesis](docs/AWS_KINESIS.md), le [compte rendu SageMaker et Lambda](docs/AWS_AGENT.md), le [runbook](docs/AWS_RUNBOOK.md) et le [schéma d’architecture initial](docs/architecture.png).
