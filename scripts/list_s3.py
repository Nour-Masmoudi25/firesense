"""Liste le contenu des deux buckets (pour vérifier ce que le consommateur a écrit).
Usage : python scripts/list_s3.py [préfixe]      ex. python scripts/list_s3.py fires/date=2025-07-01
"""
import os
import sys

import boto3

s3 = boto3.client("s3", endpoint_url=os.getenv("S3_ENDPOINT", "http://localhost:9000") or None,
                  aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID", "minioadmin"),
                  aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY", "minioadmin"),
                  region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"))
prefix = sys.argv[1] if len(sys.argv) > 1 else ""
for b in (os.getenv("S3_BUCKET_RAW", "firesense-raw"), os.getenv("S3_BUCKET_CLEAN", "firesense-clean")):
    objs = s3.list_objects_v2(Bucket=b, Prefix=prefix).get("Contents", [])
    print(f"\n{b} : {len(objs)} fichiers")
    for o in objs[:30]:
        print(f"  {o['Key']:50s} {o['Size']:>8d} octets")
