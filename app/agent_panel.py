"""Panneau de l'agent AWS dans le tableau de bord de rejeu."""

import json
import os
from contextlib import closing

import boto3
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError


def invoke_aws(event, function_name, agentcore_arn):
    payload = json.dumps(event, ensure_ascii=False).encode()
    if agentcore_arn:
        response = boto3.client("bedrock-agentcore").invoke_agent_runtime(
            agentRuntimeArn=agentcore_arn, payload=payload,
            contentType="application/json", accept="application/json",
        )
        with closing(response["response"]) as body:
            if response.get("statusCode") != 200:
                return {"error": "AgentCore indisponible."}
            return json.load(body)
    response = boto3.client("lambda").invoke(FunctionName=function_name, Payload=payload)
    with closing(response["Payload"]) as body:
        if response.get("FunctionError"):
            return {"error": "Fonction Lambda indisponible."}
        return json.load(body)


def show_agent(day, zones):
    function_name = os.getenv("FIRESENSE_LAMBDA_NAME")
    agentcore_arn = os.getenv("FIRESENSE_AGENTCORE_ARN")
    if not (function_name or agentcore_arn):
        return

    st.subheader("Agent FireSense sur AWS")
    st.caption(f"Rejeu historique, jour de référence {day}")
    actions = {
        "Risque d'une zone": "risque_zone",
        "Détections FIRMS du jour": "feux_actifs",
        "Conseils de prévention": "chercher_prevention",
        "Bulletin pour le lendemain": "bulletin_journalier",
    }
    if agentcore_arn or os.getenv("FIRESENSE_BEDROCK_MODEL_ID"):
        actions["Question à Bedrock"] = None
    with st.form("firesense_agent"):
        choice = st.selectbox("Action", list(actions))
        zone = st.selectbox("Zone", sorted(zones))
        question = st.text_input("Question ou mot-clé", max_chars=500)
        submitted = st.form_submit_button("Consulter")
    if not submitted:
        return

    event = {"action": actions[choice], "zone_id": zone, "date": day.isoformat(), "question": question}
    try:
        result = invoke_aws(event, function_name, agentcore_arn)
    except (BotoCoreError, ClientError, ValueError):
        st.error("Agent AWS indisponible. Vérifiez la connexion et les permissions.")
        return
    if "error" in result:
        st.warning(result["error"])
    elif "predictions" in result:
        st.write(f"Scores de détection pour le {result['date_cible']}, fournis par SageMaker.")
        st.caption(f"{result['nb_zones']} zone(s) évaluée(s). Un score élevé indique un risque relatif plus élevé.")
        selected = result.get("zone_demandee")
        if result["action"] == "bulletin_journalier" and selected:
            st.write(f"Zone sélectionnée {selected['zone_id']} · {selected['risk']:.2%} · {selected['level']}")
        scores = [{"Zone": row["zone_id"], "Score": f"{row['risk']:.2%}", "Niveau": row["level"]}
                  for row in result["predictions"]]
        st.dataframe(scores, hide_index=True)
    elif "zones_detectees" in result:
        zones_detected = result["zones_detectees"]
        st.write(f"{len(zones_detected)} zone(s) avec une détection FIRMS dans le rejeu de ce jour.")
        if zones_detected:
            st.write(", ".join(zones_detected))
    else:
        if not result["conseils"]:
            st.info("Aucun conseil trouvé. Essayez « barbecue », « mégot », « travaux » ou « stockage ».")
        for entry in result["conseils"]:
            st.write(entry["conseil"])
            st.link_button("Source du conseil", entry["source"])
