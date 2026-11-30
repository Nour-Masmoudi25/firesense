"""Test du faux S3 local : crée les 2 buckets, écrit un fichier, le relit.

Le MEME code marche sur le vrai S3 : il suffit de ne pas définir S3_ENDPOINT.

Prérequis : pip install boto3   (et docker compose up -d)
Usage     : python scripts/check_s3.py
"""
import os

import boto3
from botocore.exceptions import ClientError

# Réglages : variables d'environnement, sinon valeurs locales par défaut.
ENDPOINT = os.getenv("S3_ENDPOINT", "http://localhost:9000") or None   # None = vrai S3
KEY = os.getenv("AWS_ACCESS_KEY_ID", "minioadmin")
SECRET = os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin")
REGION = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
BUCKETS = [os.getenv("S3_BUCKET_RAW", "firesense-raw"), os.getenv("S3_BUCKET_CLEAN", "firesense-clean")]

s3 = boto3.client("s3", endpoint_url=ENDPOINT, aws_access_key_id=KEY,
                  aws_secret_access_key=SECRET, region_name=REGION)

for b in BUCKETS:
    try:
        s3.create_bucket(Bucket=b)
        print(f"bucket créé : {b}")
    except ClientError as e:
        code = e.response["Error"]["Code"]
        if code in ("BucketAlreadyOwnedByYou", "BucketAlreadyExists"):
            print(f"bucket déjà là : {b}")
        else:
            raise

s3.put_object(Bucket=BUCKETS[0], Key="test/hello.txt", Body="bonjour FireSense".encode("utf-8"))
txt = s3.get_object(Bucket=BUCKETS[0], Key="test/hello.txt")["Body"].read().decode("utf-8")
print("fichier relu :", txt)
print("buckets visibles :", [b["Name"] for b in s3.list_buckets()["Buckets"]])
print("OK : le stockage local fonctionne.")
