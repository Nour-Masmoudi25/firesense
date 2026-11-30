"""Cherche les ressources AWS qui COÛTENT tant qu'elles tournent, et propose de les arrêter.

Par défaut : LECTURE SEULE (ne supprime rien). Avec --delete : demande confirmation puis arrête.
À lancer à la fin de CHAQUE session de travail sur AWS.

Surveille :
  - endpoints SageMaker (facturés à l'heure, même sans requête)          -> supprimés avec --delete
  - jobs d'entraînement / traitement en cours                            -> arrêtés avec --delete
  - notebooks SageMaker et applications Studio en marche                 -> arrêtés avec --delete
  - instances EC2, passerelles NAT, clusters MSK (Kafka géré)            -> SEULEMENT signalés (à supprimer à la main)

Prérequis : pip install boto3 ; identifiants AWS configurés (aws configure). Région : --region ou AWS_DEFAULT_REGION.
Usage     : python scripts/aws_cleanup.py --region eu-north-1
            python scripts/aws_cleanup.py --region eu-north-1 --delete
"""
import argparse
import os

import boto3
from botocore.exceptions import ClientError


def safe(label, fn):
    """Un service peut être indisponible (compte gratuit, droits) : on le signale sans planter."""
    try:
        return fn()
    except ClientError as e:
        print(f"  [{label}] non vérifiable : {e.response['Error']['Code']}")
    except Exception as e:  # noqa: BLE001
        print(f"  [{label}] non vérifiable : {type(e).__name__}: {e}")
    return []


def paginate(client, op, key, **kw):
    out = []
    for page in client.get_paginator(op).paginate(**kw):
        out += page[key]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", default=os.getenv("AWS_DEFAULT_REGION"))
    ap.add_argument("--delete", action="store_true", help="arrêter / supprimer (après confirmation)")
    args = ap.parse_args()
    if not args.region:
        raise SystemExit("Précisez la région : --region eu-north-1")

    sm = boto3.client("sagemaker", region_name=args.region)
    ec2 = boto3.client("ec2", region_name=args.region)
    msk = boto3.client("kafka", region_name=args.region)
    todo = []   # (description, fonction d'arrêt)

    print(f"Région : {args.region}\n")
    for e in safe("endpoints", lambda: paginate(sm, "list_endpoints", "Endpoints")):
        print(f"  ENDPOINT SageMaker : {e['EndpointName']} ({e['EndpointStatus']})  <- facturé à l'heure")
        todo.append((f"supprimer l'endpoint {e['EndpointName']}", lambda n=e["EndpointName"]: (
            sm.delete_endpoint(EndpointName=n), sm.delete_endpoint_config(EndpointConfigName=n))))
    for j in safe("jobs entraînement", lambda: paginate(sm, "list_training_jobs", "TrainingJobSummaries", StatusEquals="InProgress")):
        print(f"  JOB d'entraînement en cours : {j['TrainingJobName']}")
        todo.append((f"arrêter le job {j['TrainingJobName']}", lambda n=j["TrainingJobName"]: sm.stop_training_job(TrainingJobName=n)))
    for j in safe("jobs traitement", lambda: paginate(sm, "list_processing_jobs", "ProcessingJobSummaries", StatusEquals="InProgress")):
        print(f"  JOB de traitement en cours : {j['ProcessingJobName']}")
        todo.append((f"arrêter le job {j['ProcessingJobName']}", lambda n=j["ProcessingJobName"]: sm.stop_processing_job(ProcessingJobName=n)))
    for n in safe("notebooks", lambda: paginate(sm, "list_notebook_instances", "NotebookInstances", StatusEquals="InService")):
        print(f"  NOTEBOOK en marche : {n['NotebookInstanceName']}")
        todo.append((f"arrêter le notebook {n['NotebookInstanceName']}", lambda x=n["NotebookInstanceName"]: sm.stop_notebook_instance(NotebookInstanceName=x)))
    for a in safe("apps Studio", lambda: paginate(sm, "list_apps", "Apps")):
        if a.get("Status") == "InService":
            print(f"  APP Studio en marche : {a['AppName']} ({a['AppType']})")
            todo.append((f"supprimer l'app {a['AppName']}", lambda a=a: sm.delete_app(
                DomainId=a["DomainId"], UserProfileName=a.get("UserProfileName", ""), AppType=a["AppType"], AppName=a["AppName"])))

    # Signalés seulement : à supprimer à la main
    for r in safe("EC2", lambda: ec2.describe_instances(Filters=[{"Name": "instance-state-name", "Values": ["running"]}])["Reservations"]):
        for i in r["Instances"]:
            print(f"  EC2 en marche : {i['InstanceId']} ({i['InstanceType']})  <- à arrêter à la main")
    for n in safe("NAT", lambda: ec2.describe_nat_gateways(Filter=[{"Name": "state", "Values": ["available"]}])["NatGateways"]):
        print(f"  PASSERELLE NAT : {n['NatGatewayId']}  <- coûteuse (~0,05 $/h), à supprimer à la main")
    for c in safe("MSK", lambda: msk.list_clusters_v2()["ClusterInfoList"]):
        print(f"  CLUSTER MSK : {c['ClusterName']}  <- très coûteux, à supprimer à la main")

    if not todo:
        print("\nRien à arrêter automatiquement (voir les lignes 'à la main' ci-dessus, s'il y en a).")
    elif not args.delete:
        print(f"\n{len(todo)} action(s) possible(s). Relancez avec --delete pour les exécuter.")
    else:
        print("\nVa faire :", *[f"\n  - {d}" for d, _ in todo])
        if input("\nTaper OUI pour confirmer : ").strip() == "OUI":
            for d, fn in todo:
                fn()
                print("fait :", d)
        else:
            print("Annulé.")
