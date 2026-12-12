"""Réglage des hyperparamètres du modèle sur SageMaker (« hyperparameter tuning »).

SageMaker lance plusieurs entraînements (ici 20, 2 à la fois) avec des réglages différents, lit la
métrique `valid_auc_pr` dans les journaux de chaque essai, et cherche de meilleurs réglages.
On règle ici un gradient boosting d'arbres (scikit-learn) et on le compare à la régression logistique
actuelle. Le choix se fait sur la VALIDATION ; le TEST (2024-2025) n'est affiché que pour juger ensuite.

Trois étapes, dans CloudShell (dossier du dépôt) :
  1) essai d'UN seul job (quelques centimes) pour vérifier le montage :
       python scripts/sagemaker_tuning.py --bucket $BUCKET --role-arn $ROLE smoke --reference-job firesense-train-...
  2) le réglage complet (coût maximal affiché avant le lancement) :
       python scripts/sagemaker_tuning.py --bucket $BUCKET --role-arn $ROLE start --reference-job firesense-train-...
  3) le bilan, quand le réglage est terminé :
       python scripts/sagemaker_tuning.py report --tuning-job fs-tune-...

Le job de réglage s'appelle fs-tune-... (et non firesense-...) pour ne pas envoyer 20 e-mails d'alerte.
Le modèle réglé n'est PAS déployé : c'est une expérience, dont on rapporte le résultat.
"""

import argparse
import csv
import io
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INSTANCE = "ml.m5.large"
MAX_RUNTIME_SECONDS = 900            # un essai ne peut pas dépasser 15 minutes
PRICE_PER_HOUR = 0.115               # estimation indicative de ml.m5.large (non confirmée)
MAX_JOBS_ALLOWED = 40                # garde-fou
SOURCE_KEY = "code/firesense-tuning-source.tar.gz"

# Résultats de la régression logistique actuellement déployée (calculés sur ces mêmes données).
BASELINE = {"valid": 0.1562, "test": 0.1309}

# Lignes "nom: valeur" imprimées par ml/sm_train.py, lues dans les journaux par SageMaker.
METRICS = [{"Name": "valid_auc_pr", "Regex": r"valid_auc_pr: ([0-9\.]+)"},
           {"Name": "valid_roc_auc", "Regex": r"valid_roc_auc: ([0-9\.]+)"},
           {"Name": "test_auc_pr", "Regex": r"test_auc_pr: ([0-9\.]+)"}]

# Un essai de référence, identique à un essai du réglage : sert à l'étape « smoke » (vérifié en local : 0.1757 / 0.1268)
SMOKE_PARAMS = {"learning_rate": "0.05", "max_depth": "3", "max_leaf_nodes": "15",
                "l2_regularization": "1.0", "min_samples_leaf": "20"}
SMOKE_EXPECTED_VALID = 0.1757


# ------------------------------------------------------------- construction du job
def source_archive():
    """tar.gz du dossier ml/ : SageMaker le décompresse et lance sm_train.py (« script mode »)."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for path in sorted((ROOT / "ml").glob("*.py")):
            archive.add(path, arcname=path.name)
    return buffer.getvalue()


def upload_source(s3, bucket):
    s3.put_object(Bucket=bucket, Key=SOURCE_KEY, Body=source_archive(), ServerSideEncryption="AES256")
    return f"s3://{bucket}/{SOURCE_KEY}"


def static_hyperparameters(source_uri, region):
    """Réglages fixes. Les textes sont encodés en JSON, comme le fait le SDK SageMaker."""
    fixed = {"sagemaker_program": "sm_train.py", "sagemaker_submit_directory": source_uri,
             "sagemaker_region": region, "model": "hgb", "class_weight": "none"}
    return {key: json.dumps(value) for key, value in fixed.items()}


def parameter_ranges():
    return {
        "ContinuousParameterRanges": [
            {"Name": "learning_rate", "MinValue": "0.01", "MaxValue": "0.3", "ScalingType": "Logarithmic"},
            {"Name": "l2_regularization", "MinValue": "0.1", "MaxValue": "30", "ScalingType": "Logarithmic"}],
        "IntegerParameterRanges": [
            {"Name": "max_depth", "MinValue": "2", "MaxValue": "8", "ScalingType": "Linear"},
            {"Name": "max_leaf_nodes", "MinValue": "8", "MaxValue": "64", "ScalingType": "Linear"},
            {"Name": "min_samples_leaf", "MinValue": "20", "MaxValue": "200", "ScalingType": "Linear"}]}


def base_definition(image, args):
    """Ce qui est commun à l'essai « smoke » et aux essais du réglage."""
    return {
        "AlgorithmSpecification": {"TrainingImage": image, "TrainingInputMode": "File", "MetricDefinitions": METRICS},
        "RoleArn": args.role_arn,
        "InputDataConfig": [{"ChannelName": "train", "DataSource": {"S3DataSource": {
            "S3DataType": "S3Prefix", "S3Uri": f"s3://{args.bucket}/train/dataset.csv.gz",
            "S3DataDistributionType": "FullyReplicated"}}}],
        "OutputDataConfig": {"S3OutputPath": f"s3://{args.bucket}/tuning"},
        "ResourceConfig": {"InstanceType": INSTANCE, "InstanceCount": 1, "VolumeSizeInGB": 10},
        "StoppingCondition": {"MaxRuntimeInSeconds": MAX_RUNTIME_SECONDS},
    }


def reference_image(sm, job_name):
    job = sm.describe_training_job(TrainingJobName=job_name)
    if job["TrainingJobStatus"] != "Completed":
        raise SystemExit(f"Le job de référence n'est pas terminé : {job['TrainingJobStatus']}")
    return job["AlgorithmSpecification"]["TrainingImage"]


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")


def smoke_request(image, args, source_uri):
    """UN seul job d'entraînement, avec le montage exact du réglage."""
    definition = base_definition(image, args)
    return {"TrainingJobName": f"firesense-smoke-{stamp()}", **definition,
            "HyperParameters": {**static_hyperparameters(source_uri, args.region), **SMOKE_PARAMS}}


def tuning_request(image, args, source_uri):
    definition = base_definition(image, args)
    definition["StaticHyperParameters"] = static_hyperparameters(source_uri, args.region)
    return {
        "HyperParameterTuningJobName": f"fs-tune-{stamp()}",
        "HyperParameterTuningJobConfig": {
            "Strategy": "Bayesian",
            "HyperParameterTuningJobObjective": {"Type": "Maximize", "MetricName": "valid_auc_pr"},
            "ResourceLimits": {"MaxNumberOfTrainingJobs": args.max_jobs, "MaxParallelTrainingJobs": args.max_parallel},
            "ParameterRanges": parameter_ranges()},
        "TrainingJobDefinition": definition,
    }


def worst_case_cost(max_jobs):
    return max_jobs * MAX_RUNTIME_SECONDS / 3600 * PRICE_PER_HOUR


# ------------------------------------------------------------- commandes
def smoke(args, aws):
    sm, s3 = aws.client("sagemaker"), aws.client("s3")
    request = smoke_request(reference_image(sm, args.reference_job), args, upload_source(s3, args.bucket))
    name = request["TrainingJobName"]
    print(f"Essai d'un job : {name} (coût maximal ≈ {worst_case_cost(1):.2f} $)", flush=True)
    sm.create_training_job(**request)
    sm.get_waiter("training_job_completed_or_stopped").wait(
        TrainingJobName=name, WaiterConfig={"Delay": 20, "MaxAttempts": 60})
    job = sm.describe_training_job(TrainingJobName=name)
    if job["TrainingJobStatus"] != "Completed":
        raise SystemExit(f"Job {job['TrainingJobStatus']} : {job.get('FailureReason', '')}")
    metrics = {m["MetricName"]: m["Value"] for m in job.get("FinalMetricDataList", [])}
    print(f"Métriques lues par SageMaker : {metrics}")
    valid = metrics.get("valid_auc_pr")
    if valid is None:
        raise SystemExit("La métrique valid_auc_pr n'a pas été lue dans les journaux : ne lance PAS le réglage.")
    ok = abs(valid - SMOKE_EXPECTED_VALID) < 0.002
    print(f"valid_auc_pr sur AWS : {valid:.4f} ; attendu (calcul local) : {SMOKE_EXPECTED_VALID:.4f} -> "
          f"{'montage OK, tu peux lancer le réglage' if ok else 'ÉCART : ne lance pas le réglage, envoie-moi cette sortie'}")


def start(args, aws):
    if not 1 <= args.max_jobs <= MAX_JOBS_ALLOWED:
        raise SystemExit(f"--max-jobs doit être entre 1 et {MAX_JOBS_ALLOWED}")
    sm, s3 = aws.client("sagemaker"), aws.client("s3")
    request = tuning_request(reference_image(sm, args.reference_job), args, upload_source(s3, args.bucket))
    print(f"Réglage : {args.max_jobs} essais, {args.max_parallel} à la fois, "
          f"coût maximal ≈ {worst_case_cost(args.max_jobs):.2f} $ (limite de durée par essai : "
          f"{MAX_RUNTIME_SECONDS // 60} min)", flush=True)
    sm.create_hyper_parameter_tuning_job(**request)
    name = request["HyperParameterTuningJobName"]
    print(f"Réglage lancé : {name}")
    print(f"Suivre : python scripts/sagemaker_tuning.py report --tuning-job {name}")


# ------------------------------------------------------------- bilan
def ranks(values):
    """Rangs avec moyenne en cas d'égalité."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    out, i = [0.0] * len(values), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x, y):
    """Corrélation de rang : 1 = le classement en validation se retrouve en test, 0 = aucun lien."""
    if len(x) < 3:
        return None
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else None


def summarize(rows, baseline=BASELINE):
    """Classe les essais par score de VALIDATION et juge le meilleur sur le TEST."""
    rows = sorted((r for r in rows if r["valid"] is not None and r["test"] is not None),
                  key=lambda r: r["valid"], reverse=True)
    if not rows:
        return rows, None, "Aucun essai terminé avec ses métriques."
    best = rows[0]
    rho = spearman([r["valid"] for r in rows], [r["test"] for r in rows])
    gain_valid, gain_test = best["valid"] - baseline["valid"], best["test"] - baseline["test"]
    verdict = (f"Meilleur essai en validation : {best['valid']:.4f} (régression logistique : {baseline['valid']:.4f}, "
               f"{gain_valid:+.4f}). Le même essai en test : {best['test']:.4f} contre {baseline['test']:.4f} "
               f"({gain_test:+.4f}). ")
    if gain_test < 0:
        verdict += ("Le gain en validation ne se retrouve pas en test : on garde la régression logistique, "
                    "plus stable.")
    else:
        verdict += "Le gain se retrouve en test : à confirmer avant tout changement de modèle (un seul découpage)."
    return rows, rho, verdict


def report(args, aws):
    sm = aws.client("sagemaker")
    tuning = sm.describe_hyper_parameter_tuning_job(HyperParameterTuningJobName=args.tuning_job)
    print(f"Statut : {tuning['HyperParameterTuningJobStatus']} ; essais : {tuning['TrainingJobStatusCounters']}")
    rows = []
    pages = sm.get_paginator("list_training_jobs_for_hyper_parameter_tuning_job").paginate(
        HyperParameterTuningJobName=args.tuning_job, StatusEquals="Completed")
    for page in pages:
        for item in page["TrainingJobSummaries"]:
            job = sm.describe_training_job(TrainingJobName=item["TrainingJobName"])
            metrics = {m["MetricName"]: m["Value"] for m in job.get("FinalMetricDataList", [])}
            rows.append({"job": item["TrainingJobName"], "valid": metrics.get("valid_auc_pr"),
                         "test": metrics.get("test_auc_pr"), **item["TunedHyperParameters"]})
    rows, rho, verdict = summarize(rows)
    if rows:
        keys = [k for k in rows[0] if k not in ("job", "valid", "test")]
        print("\n5 meilleurs essais (classés par validation) :")
        print("  valid   test    " + "  ".join(keys))
        for r in rows[:5]:
            print(f"  {r['valid']:.4f}  {r['test']:.4f}  " + "  ".join(str(r[k]) for k in keys))
        if rho is not None:
            print(f"\nCorrélation de rang validation/test sur {len(rows)} essais : {rho:+.2f} "
                  "(1 = le classement se retrouve en test)")
        with open("tuning_results.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("Tous les essais : tuning_results.csv")
    print("\n" + verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile")
    parser.add_argument("--bucket")
    parser.add_argument("--role-arn")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, handler in (("smoke", smoke), ("start", start)):
        sub = commands.add_parser(name)
        sub.add_argument("--reference-job", required=True, help="job d'entraînement FireSense terminé (Completed)")
        if name == "start":
            sub.add_argument("--max-jobs", type=int, default=20)
            sub.add_argument("--max-parallel", type=int, default=2)
        sub.set_defaults(handler=handler)
    sub = commands.add_parser("report")
    sub.add_argument("--tuning-job", required=True)
    sub.set_defaults(handler=report)
    args = parser.parse_args()
    if args.command != "report" and not (args.bucket and args.role_arn):
        parser.error("--bucket et --role-arn sont obligatoires (avant le nom de la commande)")

    import boto3

    args.handler(args, boto3.Session(profile_name=args.profile, region_name=args.region))


if __name__ == "__main__":
    main()
