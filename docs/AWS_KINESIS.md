# Rejeu FireSense sur AWS avec Kinesis

Le flux Kinesis remplace Amazon MSK pour cette démonstration. Les fichiers synthétiques de `tests/fixtures` sont regroupés en un lot par jour et par type (`fires` ou `weather`). Chaque lot Kinesis déclenche une Lambda qui écrit un objet brut et un CSV nettoyé dans le bucket privé déjà utilisé par FireSense. Le nom fixe de chaque objet permet à une nouvelle livraison du même lot de réécrire la même clé.

## Résultat vérifié dans le Learner Lab

Le 7 décembre 2026, en `us-east-1`, le flux `firesense-kinesis-072fc2ec09` a traité quatre lots sur un shard provisionné. CloudWatch a journalisé le traitement et le script a relu chacun des huit objets écrits dans S3.

| Jour synthétique | Type | Lignes brutes | Lignes conservées |
| --- | --- | ---: | ---: |
| 2030-06-01 | Feux | 3 | 1 |
| 2030-06-01 | Météo | 2 | 2 |
| 2030-06-02 | Feux | 0 | 0 |
| 2030-06-02 | Météo | 1 | 1 |

Le déclencheur, la fonction Lambda et le flux ont été supprimés. L’inventaire du lab a confirmé zéro flux et zéro fonction temporaire FireSense pour ce test. Les huit petits objets de preuve restent sous `demo/kinesis/firesense-kinesis-072fc2ec09/`. L’essai d’ingestion réutilise le bucket existant et ne relance aucun job ni endpoint SageMaker.

## Refaire l’essai

La création du shard nécessite l’accord du binôme sur le coût. En `us-east-1`, AWS illustre un tarif de 0,015 $ par heure pour un shard provisionné, auquel s’ajoutent les requêtes et les autres services utilisés. [Tarifs Kinesis](https://aws.amazon.com/kinesis/data-streams/pricing/)

Créer le zip depuis la racine du dépôt. Cette opération travaille uniquement sur les fichiers locaux.

```bash
python scripts/kinesis_demo.py --pack firesense-kinesis-lab.zip
```

Téléverser le zip dans CloudShell. Le test utilise un bucket privé existant et le rôle Lambda `LabRole` par défaut. Il attend le déclencheur, vérifie les objets et tente le nettoyage même si un contrôle échoue.

```bash
mkdir -p firesense-kinesis-lab
python3 -m zipfile -e firesense-kinesis-lab.zip firesense-kinesis-lab
python3 firesense-kinesis-lab/scripts/kinesis_demo.py --region us-east-1 --bucket '<bucket-privé>'
python3 firesense-kinesis-lab/scripts/aws_cleanup.py --region us-east-1
```

Si le terminal a été interrompu, vérifier aussi l’inventaire Kinesis et Lambda pour le nom de démonstration affiché au démarrage. Le runbook de nettoyage SageMaker ne parcourt pas les flux Kinesis.
