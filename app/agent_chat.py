"""Panneau « Assistant FireSense » du tableau de bord (agent local : LLM Groq + outils, avec secours sans LLM).

Pour l'activer, ajoutez dans app/dashboard.py :
    from agent_chat import show_local_agent                     (avec les autres import)
    show_local_agent(day, df.loc[df["day"] == day, "zone_id"].unique())     (tout à la fin du fichier)
"""
import os
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "agent"))
import core  # noqa: E402
import llm_groq  # noqa: E402
from fire_tools import Backend  # noqa: E402

EXAMPLES = ["Zones les plus à risque ?", "Risque de la zone choisie ?",
            "Peut-on faire confiance aux niveaux ?", "Que faire avec un barbecue ?"]
FULL_QUESTION = {"Zones les plus à risque ?": "Quelles sont les zones les plus à risque ?",
                 "Risque de la zone choisie ?": "Quel est le risque pour la zone sélectionnée ?",
                 "Peut-on faire confiance aux niveaux ?": "Peut-on faire confiance à ces niveaux de risque ?",
                 "Que faire avec un barbecue ?": "Que dois-je faire avec un barbecue ?"}


@st.cache_resource
def get_backend(path="data/predictions.csv"):
    return Backend(path)


def show_local_agent(day, zones):
    st.divider()
    st.subheader("🤖 Assistant FireSense")
    st.caption("Il appelle le modèle et explique son résultat : il ne prédit rien lui-même. "
               "La date de prévision est celle du curseur ; les chiffres cités sont contrôlés.")
    try:
        backend = get_backend()
    except FileNotFoundError:
        st.warning("data/predictions.csv introuvable : lancez python ml/make_predictions.py")
        return
    llm_groq.load_env()
    has_key = bool(os.getenv("GROQ_API_KEY"))

    # Réglages (ligne du haut)
    c1, c2 = st.columns([2, 3])
    zone = c1.selectbox("Zone choisie", sorted(zones))
    use_llm = c2.checkbox("Utiliser le LLM (Groq)", value=has_key, disabled=not has_key,
                          help="Décochez pour le mode sans LLM : réponses par gabarit, sans appel externe.")
    if not has_key:
        st.info("Pas de GROQ_API_KEY dans .env : l'assistant répond en mode sans LLM.")

    # Un seul champ de question ; les boutons ne font que le remplir et le lancer
    st.session_state.setdefault("assistant_q", "")
    clicked = None
    cols = st.columns(len(EXAMPLES))
    for col, label in zip(cols, EXAMPLES):
        if col.button(label, key=f"ex_{label}"):
            clicked = FULL_QUESTION[label]
            st.session_state["assistant_q"] = clicked      # (avant la création du champ, donc autorisé)
    question = st.text_input("Votre question", key="assistant_q", max_chars=300)
    asked = st.button("Demander", type="primary")

    if clicked or asked:
        q = (clicked or question).strip()
        if not q:
            st.warning("Écrivez une question ou cliquez sur un exemple.")
        else:
            with st.spinner("Je consulte le modèle…"):
                out = core.ask(q, {"date": day.isoformat(), "zone": zone}, backend, use_llm=use_llm and has_key)
            st.session_state["assistant_out"] = {**out, "question": q, "date": day.isoformat(), "zone": zone}

    out = st.session_state.get("assistant_out")      # la réponse reste affichée quand on change un réglage
    if out:
        st.markdown(f"**Question :** {out['question']}  \n*(prévision du {out['date']}, zone {out['zone']})*")
        st.markdown(out["answer"])
        st.caption(f"Mode : {out['mode']}")
        if out.get("note"):
            st.info(out["note"])      # information (pas une erreur) : le filet de sécurité a fait son travail
        with st.expander("Outils appelés (pour vérifier)"):
            for name, args, result in out["tools"]:
                st.markdown(f"**{name}**")
                st.json({"arguments": args, "résultat": result})
