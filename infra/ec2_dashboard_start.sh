#!/usr/bin/env bash
# Lance le dashboard FireSense sur UNE machine EC2, sans toucher au code de l'appli.
#
# Garde-fous de coût :
#   - la machine s'ÉTEINT TOUTE SEULE après HEURES heures (3 par défaut) : "shutdown" dans la machine
#     + comportement "terminate" => elle est SUPPRIMÉE, même si tu oublies tout.
#   - le port 8501 n'est ouvert qu'à TON adresse IP (/32), jamais à tout Internet.
#
# Usage (dans CloudShell, dossier du dépôt) :
#   bash infra/ec2_dashboard_start.sh <ton_adresse_ip_publique> [heures]
# Ton IP : ouvre https://checkip.amazonaws.com dans le navigateur de TON PC (pas dans CloudShell).
#
# Clé Groq (optionnelle) : pour que l'assistant utilise le LLM, passe-la par la variable GROQ_API_KEY
# (jamais dans un fichier du dépôt). Elle est écrite dans .env sur la machine (droits 600) et n'est
# jamais affichée. Utilise une clé créée pour la démo, et supprime-la dans la console Groq ensuite.
#   read -rs -p "Clé Groq : " GROQ_API_KEY; echo; export GROQ_API_KEY
#   bash infra/ec2_dashboard_start.sh <ton_ip>; unset GROQ_API_KEY
#
# Coût estimé : t3.small ~ 0,02 $/h + IP publique ~ 0,005 $/h  =>  ~ 0,08 $ pour 3 heures.
# Pour tout supprimer avant l'heure : bash infra/ec2_dashboard_stop.sh
set -euo pipefail
trap 'echo "Échec. Pour nettoyer ce qui a pu être créé : bash infra/ec2_dashboard_stop.sh"' ERR

MY_IP="${1:?Usage : bash infra/ec2_dashboard_start.sh <ton_ip_publique> [heures]}"
HOURS="${2:-3}"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-1}"
NAME="firesense-dashboard"

[[ "$MY_IP" =~ ^[0-9]{1,3}(\.[0-9]{1,3}){3}$ ]] || { echo "IP invalide : $MY_IP"; exit 1; }
[[ "$HOURS" =~ ^[1-9][0-9]?$ ]] || { echo "Heures invalides : $HOURS (1 à 99)"; exit 1; }

# Clé Groq : seulement des lettres, chiffres, "_" et "-" (évite d'injecter autre chose dans le script de la machine).
GROQ_KEY="${GROQ_API_KEY:-}"
if [ -n "$GROQ_KEY" ] && ! [[ "$GROQ_KEY" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "Clé Groq invalide (caractères inattendus)."; exit 1
fi
ENV_LINES=""
if [ -n "$GROQ_KEY" ]; then
  ENV_LINES="printf 'GROQ_API_KEY=${GROQ_KEY}\nGROQ_MODEL=openai/gpt-oss-120b\n' > .env
chmod 600 .env"
fi

# Si une machine du même nom existe déjà, on s'arrête (pas de doublon qui coûte).
EXISTING=$(aws ec2 describe-instances \
  --filters "Name=tag:Name,Values=$NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query "Reservations[].Instances[].InstanceId" --output text)
if [ -n "$EXISTING" ]; then
  echo "Une machine $NAME existe déjà ($EXISTING). Lance d'abord : bash infra/ec2_dashboard_stop.sh"
  exit 1
fi

AMI=$(aws ssm get-parameters --names /aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64 \
  --query "Parameters[0].Value" --output text)
VPC=$(aws ec2 describe-vpcs --filters Name=isDefault,Values=true --query "Vpcs[0].VpcId" --output text)
# Certaines zones (ex. us-east-1e) n'ont pas ce type de machine : on prend un sous-réseau d'une zone qui l'a.
TYPE="t3.small"
ZONES=$(aws ec2 describe-instance-type-offerings --location-type availability-zone \
  --filters "Name=instance-type,Values=$TYPE" --query "InstanceTypeOfferings[].Location" --output text)
SUBNET="None"
for ZONE in $ZONES; do
  SUBNET=$(aws ec2 describe-subnets \
    --filters "Name=vpc-id,Values=$VPC" Name=default-for-az,Values=true "Name=availability-zone,Values=$ZONE" \
    --query "Subnets[0].SubnetId" --output text)
  [ "$SUBNET" != "None" ] && break
done
[ "$SUBNET" != "None" ] || { echo "Aucun sous-réseau par défaut dans une zone qui propose $TYPE."; exit 1; }
echo "Zone choisie : $ZONE ($SUBNET)"

# Pare-feu : seulement le port 8501, seulement depuis ton IP.
SG=$(aws ec2 create-security-group --group-name "$NAME" --vpc-id "$VPC" \
  --description "FireSense dashboard : port 8501, une seule IP" --query GroupId --output text)
aws ec2 authorize-security-group-ingress --group-id "$SG" --protocol tcp --port 8501 \
  --cidr "$MY_IP/32" >/dev/null

# Script exécuté par la machine au démarrage (en root).
USERDATA="#!/bin/bash
shutdown -P +$((HOURS * 60))
dnf install -y git python3-pip
cd /home/ec2-user
git clone --depth 1 https://github.com/Nour-Masmoudi25/firesense.git
cd firesense
pip3 install --ignore-installed streamlit pandas numpy boto3 requests
mkdir -p data
gunzip -c share/predictions.csv.gz > data/predictions.csv
[ -f share/fire_points.csv.gz ] && gunzip -c share/fire_points.csv.gz > data/fire_points.csv
${ENV_LINES}
nohup streamlit run app/dashboard.py --server.port 8501 --server.address 0.0.0.0 --server.headless true > /var/log/streamlit.log 2>&1 &
"

ID=$(aws ec2 run-instances --image-id "$AMI" --instance-type "$TYPE" --subnet-id "$SUBNET" \
  --security-group-ids "$SG" --associate-public-ip-address \
  --instance-initiated-shutdown-behavior terminate --metadata-options HttpTokens=required \
  --user-data "$USERDATA" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$NAME}]" \
  --query "Instances[0].InstanceId" --output text)
aws ec2 wait instance-running --instance-ids "$ID"
IP=$(aws ec2 describe-instances --instance-ids "$ID" --query "Reservations[0].Instances[0].PublicIpAddress" --output text)

echo
echo "Machine $ID lancée (groupe de sécurité $SG)."
echo "Dashboard (dans 3 à 5 minutes, le temps d'installer) : http://$IP:8501"
[ -n "$GROQ_KEY" ] && echo "Assistant : clé Groq transmise (mode LLM actif au démarrage)."
echo "Suppression automatique vers : $(date -d "+$HOURS hours" '+%H:%M') (heure de CloudShell, UTC)"
echo "Tout supprimer avant : bash infra/ec2_dashboard_stop.sh"
