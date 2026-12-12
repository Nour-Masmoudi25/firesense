# Orchestration du réentraînement (AWS Step Functions)

Pile CloudFormation : `infra/firesense-pipeline.yaml` (machine à états `firesense-pipeline`, Lambda
`firesense-pipeline-evaluate`, règle EventBridge `firesense-pipeline-weekly` désactivée par défaut).

```
CheckDataset → NameJob → TrainModel → (WaitForTraining → CheckTraining → TrainingDone)* → Evaluate → QualityGate
                                                                                                   ├─ oui → PublishModel → NotifyPublished
                                                                                                   └─ non → NotifyRejected
toute erreur → NotifyFailed → PipelineFailed
```

| Étape | Service | Ce qu'elle fait |
|---|---|---|
| CheckDataset | S3 (`headObject`) | vérifie que `train/dataset.csv.gz` existe |
| TrainModel | SageMaker (`createTrainingJob`) | lance `ml/sm_train.py` (régression logistique), ml.m5.large, 15 min maximum |
| WaitForTraining / CheckTraining / TrainingDone | Wait, SageMaker, Choice | boucle : attendre 30 s, lire l'état, recommencer tant que le job tourne |
| Evaluate | Lambda | lit `valid_auc_pr` et `test_auc_pr` dans les métriques du job |
| QualityGate | Choice | publie seulement si l'AUC-PR de **validation** ≥ seuil (0,15 ; la régression logistique actuelle fait 0,1562) |
| PublishModel | S3 (`copyObject`) | copie le modèle dans `models/pipeline/<job>/model.tar.gz` (un dossier par exécution) |
| Notify… | SNS | e-mail « publié », « refusé » ou « échec » |

## Choix et limites
- Le **test (2024-2025) n'est jamais utilisé pour décider** : il est seulement rapporté dans l'e-mail.
- « Publier » = copier le modèle dans S3, de façon versionnée. **L'endpoint n'est pas redéployé automatiquement**
  (l'endpoint SageMaker est temporaire dans ce projet : il coûte tant qu'il existe).
- Le seuil est un garde-fou contre un modèle dégradé (données corrompues, erreur de code), pas une preuve de progrès :
  réentraîné sur les mêmes données, le modèle retrouve 0,1562 et passe.
- Pas de Model Registry ni de SageMaker Pipelines : Step Functions suffit pour une chaîne de 6 étapes.

## Déploiement et lancement (CloudShell)
```bash
python scripts/upload_training_code.py --bucket $BUCKET          # envoie ml/*.py dans S3
IMAGE=$(aws sagemaker describe-training-job --training-job-name $REF --query AlgorithmSpecification.TrainingImage --output text)
aws cloudformation create-stack --stack-name firesense-pipeline --template-body file://infra/firesense-pipeline.yaml \
  --parameters ParameterKey=RoleArn,ParameterValue=$ROLE ParameterKey=AlertTopicArn,ParameterValue=$TOPIC \
               ParameterKey=BucketName,ParameterValue=$BUCKET ParameterKey=TrainingImage,ParameterValue=$IMAGE
aws cloudformation wait stack-create-complete --stack-name firesense-pipeline
python scripts/pipeline_run.py                                    # une exécution (≈ 0,03 $ au maximum)
```

Tests hors ligne : `python -m unittest tests.test_pipeline -v` (la machine à états est parcourue par un simulateur
pour les cinq cas : publié, refusé, entraînement échoué, données absentes, métrique manquante).
