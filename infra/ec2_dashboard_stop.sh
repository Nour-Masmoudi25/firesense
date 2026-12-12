#!/usr/bin/env bash
# SUPPRESSION : termine la machine EC2 du dashboard FireSense et son groupe de sécurité.
# À lancer seulement quand tu as fini avec le dashboard sur AWS.
#   bash infra/ec2_dashboard_stop.sh
set -uo pipefail
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
NAME="firesense-dashboard"

IDS=$(aws ec2 describe-instances \
  --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query "Reservations[].Instances[].InstanceId" --output text)
if [ -n "$IDS" ]; then
  echo "Suppression des machines : $IDS"
  aws ec2 terminate-instances --instance-ids $IDS >/dev/null
  aws ec2 wait instance-terminated --instance-ids $IDS
  echo "Machines supprimées."
else
  echo "Aucune machine $NAME à supprimer."
fi

SG=$(aws ec2 describe-security-groups --filters "Name=group-name,Values=$NAME" \
  --query "SecurityGroups[0].GroupId" --output text 2>/dev/null)
if [ -n "$SG" ] && [ "$SG" != "None" ]; then
  for _ in 1 2 3 4 5 6; do
    aws ec2 delete-security-group --group-id "$SG" 2>/dev/null && { echo "Groupe de sécurité supprimé."; break; }
    sleep 10
  done
fi

echo "Machines encore allumées (doit être vide) :"
aws ec2 describe-instances --filters Name=instance-state-name,Values=pending,running \
  --query "Reservations[].Instances[].InstanceId" --output text
