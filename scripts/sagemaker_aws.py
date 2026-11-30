"""Entraîne FireSense sur SageMaker ou teste son endpoint une fois, puis le supprime."""

import argparse
import io
import json
import sys
import tarfile
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
INSTANCE = "ml.m5.large"
SKLEARN_VERSION = "1.9-0"


def image(region, scope):
    from sagemaker.core import image_uris

    return image_uris.retrieve(framework="sklearn", region=region, version=SKLEARN_VERSION,
                               py_version="py3", instance_type=INSTANCE, image_scope=scope)


def train(args, aws):
    from sagemaker.core.helper.session_helper import Session
    from sagemaker.train import ModelTrainer
    from sagemaker.train.configs import Compute, InputData, OutputDataConfig, SourceCode, StoppingCondition

    # Les autres scripts du dossier ml ne sont jamais exécutés par le job.
    trainer = ModelTrainer(
        training_image=image(args.region, "training"),
        source_code=SourceCode(source_dir=str(ROOT / "ml"), command="python sm_train.py"),
        compute=Compute(instance_type=INSTANCE, instance_count=1, volume_size_in_gb=10),
        stopping_condition=StoppingCondition(max_runtime_in_seconds=900),
        input_data_config=[InputData(channel_name="train", data_source=args.dataset_uri)],
        output_data_config=OutputDataConfig(s3_output_path=f"s3://{args.bucket}/training"),
        role=args.role_arn,
        base_job_name="firesense-train",
        sagemaker_session=Session(boto_session=aws, default_bucket=args.bucket),
    )
    job = trainer.train(wait=True)
    print(f"Job SageMaker terminé : {job.training_job_name}")


def pack_inference(source_archive):
    with tarfile.open(fileobj=io.BytesIO(source_archive), mode="r:gz") as source:
        name = next((entry.name for entry in source.getmembers()
                     if entry.isfile() and entry.name in ("risk_model.joblib", "./risk_model.joblib")), None)
        if not name:
            raise ValueError("risk_model.joblib est absent de l'archive SageMaker.")
        with source.extractfile(name) as model:
            model_bytes = model.read()

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as artifact:
        entry = tarfile.TarInfo("risk_model.joblib")
        entry.size = len(model_bytes)
        entry.mode = 0o644
        artifact.addfile(entry, io.BytesIO(model_bytes))
        artifact.add(ROOT / "ml" / "sm_inference.py", arcname="code/sm_inference.py")
    return buffer.getvalue()


@contextmanager
def temporary_endpoint(args, aws, name):
    from botocore.exceptions import ClientError

    sm, s3 = aws.client("sagemaker"), aws.client("s3")
    job = sm.describe_training_job(TrainingJobName=args.training_job)
    if job["TrainingJobStatus"] != "Completed":
        raise ValueError("Terminez l'entraînement avant de tester l'endpoint.")
    trained_image = job["AlgorithmSpecification"]["TrainingImage"]
    if trained_image != image(args.region, "training"):
        raise ValueError("Le job doit avoir utilisé la version scikit-learn de ce script.")
    artifact_uri = urlsplit(job["ModelArtifacts"]["S3ModelArtifacts"])
    with closing(s3.get_object(Bucket=artifact_uri.netloc, Key=artifact_uri.path.lstrip("/"))["Body"]) as body:
        model = pack_inference(body.read())
    key = f"inference/{name}/model.tar.gz"
    inference_image = image(args.region, "inference")
    s3.put_object(Bucket=args.bucket, Key=key, Body=model, ServerSideEncryption="AES256")

    have_model = have_config = have_endpoint = False
    print(f"Ressources SageMaker du test : {name}", flush=True)
    try:
        sm.create_model(
            ModelName=name, ExecutionRoleArn=args.role_arn,
            PrimaryContainer={
                "Image": inference_image,
                "ModelDataUrl": f"s3://{args.bucket}/{key}",
                "Environment": {
                    "SAGEMAKER_PROGRAM": "sm_inference.py",
                    "SAGEMAKER_SUBMIT_DIRECTORY": "/opt/ml/model/code",
                },
            },
        )
        have_model = True
        sm.create_endpoint_config(
            EndpointConfigName=name,
            ProductionVariants=[{"VariantName": "AllTraffic", "ModelName": name,
                                 "InitialInstanceCount": 1, "InstanceType": INSTANCE}],
        )
        have_config = True
        have_endpoint = True
        sm.create_endpoint(EndpointName=name, EndpointConfigName=name)
        sm.get_waiter("endpoint_in_service").wait(
            EndpointName=name, WaiterConfig={"Delay": 15, "MaxAttempts": 60},
        )
        yield name
    finally:
        if have_endpoint:
            try:
                sm.delete_endpoint(EndpointName=name)
            except ClientError as error:
                detail = error.response["Error"]
                if detail["Code"] != "ValidationException" or "could not find" not in detail["Message"].lower():
                    raise
            else:
                sm.get_waiter("endpoint_deleted").wait(
                    EndpointName=name, WaiterConfig={"Delay": 15, "MaxAttempts": 60},
                )
                print(f"Endpoint supprimé : {name}")
        if have_config:
            sm.delete_endpoint_config(EndpointConfigName=name)
        if have_model:
            sm.delete_model(ModelName=name)
        s3.delete_object(Bucket=args.bucket, Key=key)


def test_endpoint(args, aws):
    from botocore.config import Config
    from app.firesense_agent import replay_rows, score_rows

    rows = replay_rows(aws.client("s3"), args.dataset_uri, args.date)
    with temporary_endpoint(args, aws, f"firesense-test-{uuid4().hex[:10]}") as name:
        runtime = aws.client("sagemaker-runtime", config=Config(retries={"total_max_attempts": 1}))
        predictions = score_rows(runtime, name, rows)
        print(json.dumps({"date": args.date, "zones": len(predictions),
                          "exemple": predictions[0]}, ensure_ascii=False))


def invoke_demo(client, name, event):
    response = client.invoke(FunctionName=name, Payload=json.dumps(event).encode())
    with closing(response["Payload"]) as body:
        result = json.load(body)
    if response.get("FunctionError") or not isinstance(result, dict):
        raise RuntimeError(f"Échec de l'exécution Lambda pour {event['action']}.")
    if "error" in result:
        raise RuntimeError(f"{event['action']} : {result['error']}")
    return result


def demo_agent(args, aws):
    from botocore.config import Config
    from scripts.deploy_firesense_lambda import create_function

    name = f"firesense-demo-{uuid4().hex[:10]}"
    client = aws.client("lambda", config=Config(read_timeout=60, retries={"total_max_attempts": 1}))
    print(f"Fonction Lambda temporaire : {name}", flush=True)
    try:
        create_function(client, name, args.lambda_role_arn, {
            "FIRESENSE_DATASET_URI": args.dataset_uri, "FIRESENSE_ENDPOINT": name,
        })
        prevention = invoke_demo(client, name, {"action": "chercher_prevention", "question": "mégot"})
        fires = invoke_demo(client, name, {"action": "feux_actifs", "date": args.date})
        if not prevention.get("conseils") or not isinstance(fires.get("zones_detectees"), list):
            raise RuntimeError("Les réponses prévention et FIRMS n'ont pas le format attendu.")
        print(json.dumps({"conseils": len(prevention["conseils"]),
                          "zones_FIRMS": len(fires["zones_detectees"])}, ensure_ascii=False))
        # Le bulletin et le détail de la zone proviennent d'une même inférence SageMaker.
        with temporary_endpoint(args, aws, name):
            bulletin = invoke_demo(client, name, {
                "action": "bulletin_journalier", "date": args.date, "zone_id": args.zone_id,
            })
            if bulletin.get("source") != "SageMaker" or not bulletin.get("zone_demandee"):
                raise RuntimeError("Le bulletin ne contient pas le score SageMaker de la zone.")
            print(json.dumps(bulletin, ensure_ascii=False))
    finally:
        try:
            client.delete_function(FunctionName=name)
        except client.exceptions.ResourceNotFoundException:
            pass
        else:
            print(f"Fonction Lambda supprimée : {name}")


def main():
    sys.path.insert(0, str(ROOT))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--role-arn", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train").set_defaults(handler=train)
    smoke = commands.add_parser("test-endpoint")
    smoke.add_argument("--training-job", required=True)
    smoke.add_argument("--date", required=True, help="Jour de rejeu (AAAA-MM-JJ).")
    smoke.set_defaults(handler=test_endpoint)
    demo = commands.add_parser("demo-agent")
    demo.add_argument("--training-job", required=True)
    demo.add_argument("--date", required=True, help="Jour de rejeu (AAAA-MM-JJ).")
    demo.add_argument("--zone-id", required=True)
    demo.add_argument("--lambda-role-arn", required=True)
    demo.set_defaults(handler=demo_agent)
    args = parser.parse_args()
    args.dataset_uri = f"s3://{args.bucket}/train/dataset.csv.gz"

    import boto3

    aws = boto3.Session(profile_name=args.profile, region_name=args.region)
    args.handler(args, aws)


if __name__ == "__main__":
    main()
