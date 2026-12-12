"""Lance le pipeline FireSense (Step Functions), attend la fin et affiche les étapes parcourues.

Dans CloudShell (dossier du dépôt), après avoir déployé la pile firesense-pipeline :
    python scripts/pipeline_run.py

Une exécution entraîne UN job SageMaker (ml.m5.large, quelques minutes, au plus 15 minutes soit ≈ 0,03 $),
puis évalue le modèle et envoie un e-mail. Step Functions coûte ≈ 0,001 $ pour ce pipeline.
"""

import argparse
import json
import time


def find_state_machine(sfn, name):
    for page in sfn.get_paginator("list_state_machines").paginate():
        for machine in page["stateMachines"]:
            if machine["name"] == name:
                return machine["stateMachineArn"]
    raise SystemExit(f"Machine à états introuvable : {name} (la pile firesense-pipeline est-elle déployée ?)")


def entered_states(sfn, execution_arn):
    """Noms des états traversés, dans l'ordre, avec l'heure d'entrée."""
    steps = []
    for page in sfn.get_paginator("get_execution_history").paginate(executionArn=execution_arn):
        for event in page["events"]:
            details = event.get("stateEnteredEventDetails")
            if details:
                steps.append((event["timestamp"], details["name"]))
    return steps


def wait_for(sfn, execution_arn, timeout, pause=15):
    """Attend la fin de l'exécution. Renvoie la description finale, ou None si le délai est dépassé."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        execution = sfn.describe_execution(executionArn=execution_arn)
        if execution["status"] != "RUNNING":
            return execution
        time.sleep(pause)
    return None


def run(args, aws, pause=15):
    sfn = aws.client("stepfunctions")
    machine = find_state_machine(sfn, args.name)
    started = sfn.start_execution(stateMachineArn=machine, input="{}")
    arn = started["executionArn"]
    print(f"Exécution lancée : {arn}")
    print("Attente de la fin (3 à 6 minutes en général)…", flush=True)
    execution = wait_for(sfn, arn, args.timeout, pause)

    print("\nÉtapes traversées :")
    seen = set()
    for when, name in entered_states(sfn, arn):
        count = "" if name not in seen else "  (encore)"
        seen.add(name)
        print(f"  {when:%H:%M:%S}  {name}{count}")

    if execution is None:
        print(f"\nPas fini après {args.timeout} s : l'exécution continue. Suis-la dans la console Step Functions.")
        return None
    print(f"\nStatut final : {execution['status']}")
    if execution.get("output"):
        evaluation = json.loads(execution["output"]).get("evaluation", {})
        if evaluation:
            print(f"AUC-PR validation : {evaluation.get('valid_auc_pr')} ; test : {evaluation.get('test_auc_pr')} ; "
                  f"publié : {evaluation.get('passed')}")
    return execution["status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile")
    parser.add_argument("--name", default="firesense-pipeline", help="nom de la machine à états")
    parser.add_argument("--timeout", type=int, default=1200, help="secondes d'attente maximum")
    args = parser.parse_args()

    import boto3

    run(args, boto3.Session(profile_name=args.profile, region_name=args.region))


if __name__ == "__main__":
    main()
