# FireSense sur AWS

Le Learner Lab a répondu à STS, SageMaker et Service Quotas en `us-east-1`.
Les quotas `ml.m5.large` renvoyés étaient 20 pour l'entraînement et 30 pour les endpoints.
Le 30 novembre 2026, le dataset a été déposé dans un bucket privé avec contrôle SHA-256.
L'entraînement sur un `ml.m5.large` a utilisé 304 440 lignes et a produit
`risk_model.joblib` dans l'archive S3. Sur la validation 2023, le job a mesuré
0,1562 d'AUC-PR et 0,8503 de ROC-AUC. SageMaker a indiqué 68 secondes facturables.
Un endpoint réel a renvoyé les scores des 258 zones du 4 juin 2024 en un appel.
La suppression de l'endpoint, de sa configuration et du modèle SageMaker a été vérifiée.

Le catalogue Bedrock, l'accès au modèle Nova Lite et la liste des runtimes AgentCore ont
renvoyé `AccessDeniedException` en `us-east-1` et `us-west-2`.
La simulation IAM du rôle d'exécution `LabRole` a aussi refusé `bedrock:InvokeModel`
dans ces régions. Le mode conversationnel Bedrock reste à déployer et à tester.

## Démonstration AWS exécutée

Le 30 novembre 2026, trois invocations réelles d'une fonction Lambda privée ont
renvoyé un conseil sourcé, une zone avec une détection FIRMS historique et le bulletin
SageMaker pour le 5 juin 2024. L'unique appel au modèle a évalué 258 zones et fourni
le score de la zone sélectionnée `Z000_000` (0,00595, faible). Le premier score du
bulletin était 0,07864 (élevé) pour `Z009_006`.

La fonction Lambda, l'endpoint, sa configuration, le modèle SageMaker enregistré
et l'objet S3 d'inférence temporaire ont tous été supprimés. L'audit final a réussi.
Le lab refuse l'inspection MSK. Le dataset et l'archive du modèle entraîné restent dans S3.

Le 7 décembre 2026, l'audit en lecture seule en `us-east-1` a confirmé zéro endpoint actif.
La recherche par préfixe n'a retourné aucun workflow SageMaker Pipelines FireSense.
Le catalogue Bedrock, la liste des agents Bedrock, la disponibilité de Nova Lite et
l'inventaire MSK ont renvoyé `AccessDeniedException`.

## Entraînement et test SageMaker

Suivre les étapes S3 et IAM du [runbook](AWS_RUNBOOK.md) dans l'ordre. Stocker le fichier
`share/dataset.csv.gz` sous `train/dataset.csv.gz` dans le bucket privé de la région.
Dans le Learner Lab, vérifier les permissions du rôle prédéfini avant de créer un nouveau rôle.
Sur un autre compte, utiliser un rôle autorisé à lire et écrire les objets nécessaires dans le bucket.

Depuis la racine du dépôt, dans CloudShell ou un shell avec un profil AWS configuré,
installer le SDK v3 à jour. Renseigner les paramètres avec les valeurs de la session.

```bash
python -m pip install 'sagemaker>=3,<4'
REGION=us-east-1
BUCKET='<bucket>'
SM_ROLE_ARN='<ARN du rôle SageMaker>'
python scripts/sagemaker_aws.py --region "$REGION" --bucket "$BUCKET" --role-arn "$SM_ROLE_ARN" train
```

Le job utilise un seul `ml.m5.large`, avec une limite d'exécution de 900 secondes.
Le SDK résout l'image scikit-learn pour la région et la version choisie.
Relever le nom du job affiché et choisir un jour réellement présent dans le jeu de rejeu.
`--profile firesense` est disponible avant la sous-commande si le shell utilise un profil nommé.

```bash
JOB='<nom affiché par train>'
DAY='<AAAA-MM-JJ>'
python scripts/sagemaker_aws.py --region "$REGION" --bucket "$BUCKET" --role-arn "$SM_ROLE_ARN" \
  test-endpoint --training-job "$JOB" --date "$DAY"
```

Le script assemble le modèle et `sm_inference.py`, envoie les zones du jour en un appel
et supprime l'endpoint, sa configuration et le modèle SageMaker. L'archive d'inférence
reste dans S3. Si le shell est interrompu, retrouver le nom affiché par le script et
vérifier que l'endpoint a bien disparu. Exécuter aussi le nettoyage en lecture seule
à la fin de chaque session.

```bash
python scripts/aws_cleanup.py --region "$REGION"
```

Références AWS [SDK v3 en mode script](https://aws.amazon.com/blogs/machine-learning/bring-your-own-model-with-amazon-sagemaker-ai-script-mode-in-sdk-v3/)
et [registre scikit-learn](https://docs.aws.amazon.com/sagemaker/latest/dg/pre-built-docker-containers-scikit-learn-spark.html).

## Les quatre outils

| Outil | Données renvoyées |
| --- | --- |
| `risque_zone` | Score et niveau renvoyés par SageMaker pour J+1 dans la zone demandée. |
| `feux_actifs` | Zones avec une détection FIRMS observée au jour J d'après `fire_1d`. Données historiques de rejeu. |
| `chercher_prevention` | Conseils généraux sélectionnés par mot-clé dans une courte liste sourcée. |
| `bulletin_journalier` | Jusqu'à huit zones classées par score J+1. SageMaker évalue les zones en un seul appel. |

Le jeu de rejeu fournit les variables du jour J. Python sélectionne les variables du modèle
et ignore les étiquettes de détection J+1. Bedrock peut choisir un outil pour une question
en langage naturel. Python rend le résultat de cet outil et Streamlit affiche les scores
exacts arrondis pour l'affichage. Une erreur de données ou d'endpoint laisse la
prévision indisponible.

## Déploiement AWS Lambda avec les quatre actions dans Streamlit

Ce mode permet une démo AWS dans un compte où le catalogue Bedrock est refusé,
si les permissions Lambda, SageMaker et S3 sont disponibles.
Le rôle de Lambda doit permettre la lecture du fichier S3, l'appel à l'endpoint
SageMaker et l'écriture des logs. Le compte qui déploie doit pouvoir passer ce rôle à Lambda.

Pour une démonstration temporaire, `demo-agent` crée une Lambda privée, vérifie les
conseils et les détections FIRMS, puis crée un endpoint. Une seule inférence SageMaker
donne à la fois le bulletin et le score de la zone choisie. Le script supprime la
fonction, l'endpoint, sa configuration, le modèle SageMaker enregistré et le fichier
S3 temporaire d'inférence. Le jeu d'entraînement et le modèle entraîné restent dans S3.

```bash
LAMBDA_ROLE_ARN='<ARN du rôle Lambda>'
python scripts/sagemaker_aws.py --region "$REGION" --bucket "$BUCKET" --role-arn "$SM_ROLE_ARN" \
  demo-agent --training-job "$JOB" --date "$DAY" --zone-id Z000_000 --lambda-role-arn "$LAMBDA_ROLE_ARN"
```

Pour conserver une fonction connectée à Streamlit pendant une démonstration autorisée,
utiliser le lanceur Lambda autonome et un endpoint déjà actif.

```bash
LAMBDA_ROLE_ARN='<ARN du rôle Lambda>'
ENDPOINT='<nom de l’endpoint actif pendant la démo approuvée>'
python scripts/deploy_firesense_lambda.py --region "$REGION" --role-arn "$LAMBDA_ROLE_ARN" \
  --dataset-uri "s3://$BUCKET/train/dataset.csv.gz" --endpoint "$ENDPOINT"
```

Le test d'endpoint précédent le supprime. Un test d'agent avec de vrais scores
nécessite un endpoint actif pendant la démonstration, avec approbation du coût
et suppression après le test. Avec un compte qui autorise Bedrock,
ajouter `--bedrock-model-id amazon.nova-lite-v1:0` au déploiement Lambda et donner
au rôle `bedrock:InvokeModel` sur le modèle. Le modèle détermine quel outil appeler.

Depuis la machine qui héberge Streamlit, utiliser une session AWS dont le rôle dispose
de `lambda:InvokeFunction` sur cette fonction.

```bash
python scripts/unpack_share.py
export AWS_DEFAULT_REGION=us-east-1
export FIRESENSE_LAMBDA_NAME=firesense-agent
# Renseigner uniquement si la fonction a configuré un modèle Bedrock.
# export FIRESENSE_BEDROCK_MODEL_ID=amazon.nova-lite-v1:0
streamlit run app/dashboard.py
```

## Déploiement dans Bedrock AgentCore

Avec un compte autorisé, partir du modèle Python minimal dans le
[guide de déploiement direct](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/runtime-get-started-code-deploy-python.html).
Dans la racine du code à empaqueter, utiliser `app/agentcore_entrypoint.py` comme
`main.py`, et inclure `app/firesense_agent.py` et `ml/feature_names.py` en gardant
leurs chemins. Le projet Python doit inclure `bedrock-agentcore` et `boto3`.
Configurer `FIRESENSE_DATASET_URI`, `FIRESENSE_ENDPOINT` et `FIRESENSE_BEDROCK_MODEL_ID`
dans les variables d'environnement du Runtime. Le rôle d'exécution doit pouvoir
lire le fichier S3, appeler l'endpoint SageMaker et invoquer le modèle Bedrock.
Dans Streamlit, renseigner `FIRESENSE_AGENTCORE_ARN` et utiliser une identité
autorisée à invoquer ce Runtime.

Pour le rapport, une démo Lambda dans le Learner Lab valide les outils AWS qui
ont effectivement tourné. Le mode conversationnel Bedrock exige son propre test AWS.
