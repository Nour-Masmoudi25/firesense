"""Exécute un fichier SQL sur Amazon Athena et affiche les résultats.

Le fichier contient des blocs  `-- name: nom`  suivis d'UNE requête terminée par « ; ».
{BUCKET} dans le SQL est remplacé par le bucket donné. Les résultats SELECT sont aussi écrits en CSV
dans athena_results/<nom>.csv (utile pour le rapport).

Usage :  python scripts/athena_run.py --bucket firesense-clean-<compte> --file analytics/athena_setup.sql
         python scripts/athena_run.py --bucket firesense-clean-<compte> --file analytics/athena_queries.sql
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path


def parse_blocks(text):
    """Découpe le fichier en [(nom, requête)]. Les lignes de commentaire ne font pas partie de la requête."""
    blocks, name, lines = [], None, []
    for line in text.splitlines():
        m = re.match(r"--\s*name:\s*(\S+)", line)
        if m:
            name, lines = m.group(1), []
        elif line.strip().startswith("--"):
            continue
        elif name is not None:
            lines.append(line)
            if line.rstrip().endswith(";"):
                blocks.append((name, "\n".join(lines).rstrip().rstrip(";")))
                name, lines = None, []
    if name is not None and any(l.strip() for l in lines):
        raise ValueError(f"Requête « {name} » sans point-virgule final")
    return blocks


def run_query(athena, sql, output, workgroup, timeout=180):
    """Lance une requête, attend la fin, renvoie (lignes, octets_lus). Lève une erreur claire si elle échoue."""
    qid = athena.start_query_execution(QueryString=sql, WorkGroup=workgroup,
                                       ResultConfiguration={"OutputLocation": output})["QueryExecutionId"]
    deadline = time.monotonic() + timeout
    while True:
        info = athena.get_query_execution(QueryExecutionId=qid)["QueryExecution"]
        state = info["Status"]["State"]
        if state == "SUCCEEDED":
            break
        if state in ("FAILED", "CANCELLED"):
            raise RuntimeError(info["Status"].get("StateChangeReason", state))
        if time.monotonic() > deadline:
            raise TimeoutError("Délai dépassé")
        time.sleep(1)
    scanned = info.get("Statistics", {}).get("DataScannedInBytes", 0)
    if info.get("StatementType") != "DML":          # CREATE DATABASE / CREATE TABLE : pas de résultats à lire
        return [], scanned
    rows, token = [], None
    while True:
        kwargs = {"QueryExecutionId": qid, **({"NextToken": token} if token else {})}
        page = athena.get_query_results(**kwargs)
        rows += [[c.get("VarCharValue", "") for c in r["Data"]] for r in page["ResultSet"]["Rows"]]
        token = page.get("NextToken")
        if not token:
            break
    return rows, scanned


def show(rows):
    widths = [max(len(str(r[i])) for r in rows) for i in range(len(rows[0]))]
    for k, r in enumerate(rows):
        print("  " + "  ".join(str(v).ljust(w) for v, w in zip(r, widths)))
        if k == 0:
            print("  " + "  ".join("-" * w for w in widths))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--file", required=True)
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--workgroup", default="primary")
    ap.add_argument("--out-dir", default="athena_results")
    a = ap.parse_args()
    import boto3
    athena = boto3.client("athena", region_name=a.region)
    output = f"s3://{a.bucket}/athena-results/"
    text = Path(a.file).read_text(encoding="utf-8").replace("{BUCKET}", a.bucket)
    for name, sql in parse_blocks(text):
        print(f"\n== {name}")
        try:
            rows, scanned = run_query(athena, sql, output, a.workgroup)
        except Exception as error:
            print(f"  ÉCHEC : {error}")
            sys.exit(1)
        if rows:
            show(rows)
            Path(a.out_dir).mkdir(exist_ok=True)
            with open(Path(a.out_dir) / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerows(rows)
        print(f"  ({scanned / 1e6:.1f} Mo lus)")


if __name__ == "__main__":
    main()
