"""Envoie dans S3 le code d'entraînement (dossier ml/) utilisé par le pipeline Step Functions.

Le pipeline lance ml/sm_train.py depuis s3://<bucket>/code/firesense-tuning-source.tar.gz.
À refaire chaque fois qu'un fichier du dossier ml/ change :
    python scripts/upload_training_code.py --bucket $BUCKET
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.sagemaker_tuning import SOURCE_KEY, upload_source  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile")
    args = parser.parse_args()

    import boto3

    s3 = boto3.Session(profile_name=args.profile, region_name=args.region).client("s3")
    print(f"Code envoyé : {upload_source(s3, args.bucket)}  (clé {SOURCE_KEY})")


if __name__ == "__main__":
    main()
