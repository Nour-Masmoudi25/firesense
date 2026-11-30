"""Déploie l'agent derrière une fonction Lambda privée, à invoquer via IAM."""

import argparse
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]


def package():
    buffer = io.BytesIO()
    with ZipFile(buffer, "w", compression=ZIP_DEFLATED) as archive:
        for relative in ("app/firesense_agent.py", "ml/feature_names.py"):
            archive.write(ROOT / relative, relative)
    return buffer.getvalue()


def create_function(client, name, role, variables):
    client.create_function(
        FunctionName=name, Runtime="python3.12", Role=role,
        Handler="app.firesense_agent.lambda_handler", Code={"ZipFile": package()},
        Timeout=45, MemorySize=512, Environment={"Variables": variables},
    )
    client.get_waiter("function_active_v2").wait(
        FunctionName=name, WaiterConfig={"Delay": 3, "MaxAttempts": 40},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", required=True)
    parser.add_argument("--profile")
    parser.add_argument("--name", default="firesense-agent")
    parser.add_argument("--role-arn", required=True)
    parser.add_argument("--dataset-uri", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--bedrock-model-id")
    args = parser.parse_args()

    import boto3

    variables = {"FIRESENSE_DATASET_URI": args.dataset_uri, "FIRESENSE_ENDPOINT": args.endpoint}
    if args.bedrock_model_id:
        variables["FIRESENSE_BEDROCK_MODEL_ID"] = args.bedrock_model_id
    client = boto3.Session(profile_name=args.profile, region_name=args.region).client("lambda")
    create_function(client, args.name, args.role_arn, variables)
    print(f"Fonction Lambda prête : {args.name}")


if __name__ == "__main__":
    main()
