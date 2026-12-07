"""Rejeu interactif du test Kinesis dans le dashboard FireSense."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from etl.kinesis_to_s3 import transform_day  # noqa: E402
from scripts.kinesis_demo import build_grid, records  # noqa: E402


@st.cache_data(show_spinner="Chargement du jeu de démonstration…")
def load_replay():
    return build_grid(), {(lot["date"], lot["kind"]): lot for lot in records()}


def show_kinesis_demo():
    st.subheader("Rejeu Kinesis")
    st.caption("Rejeu local des deux jours synthétiques de l’essai AWS du 7 décembre 2026. "
               "Streamlit exécute le même traitement ETL que la Lambda.")
    st.markdown("**Kinesis Data Streams → Lambda ETL → Amazon S3**")

    try:
        grid, lots = load_replay()
    except FileNotFoundError:
        st.error("Les données de démonstration sont introuvables. Vérifiez les dossiers share et tests/fixtures.")
        return

    date_col, kind_col = st.columns(2)
    day = date_col.selectbox("Jour du rejeu", sorted({date for date, _ in lots}), key="kinesis_day")
    kinds = {"fires": "Feux", "weather": "Météo"}
    kind = kind_col.radio("Type de données", ["fires", "weather"], horizontal=True,
                          format_func=kinds.get, key="kinesis_kind")

    lot = lots[day, kind]
    raw = lot["rows"]
    _, _, columns, cleaned = transform_day(lot, grid)
    before, after = st.columns(2)
    before.metric("Lignes brutes", len(raw))
    after.metric("Lignes conservées", len(cleaned))

    # Le tableau brut conserve les colonnes d'origine, même pour le jour sans feu.
    raw_columns = columns[:-1] if kind == "fires" else columns
    with before:
        st.markdown("**Entrée Kinesis**")
        st.dataframe(pd.DataFrame(raw, columns=raw_columns), hide_index=True)
    with after:
        st.markdown("**Sortie de la Lambda vers S3**")
        st.dataframe(pd.DataFrame(cleaned, columns=columns), hide_index=True)
    if kind == "fires":
        st.caption("L’ETL conserve les détections de végétation de confiance nominale ou haute "
                   "et leur attribue une zone. Le lot sans feu produit un CSV vide avec ses en-têtes.")
    else:
        st.caption("L’ETL convertit les variables météo en nombres.")

    with st.expander("Résultats vérifiés sur AWS"):
        st.write("Quatre lots ont été traités en `us-east-1`. Les huit objets S3 ont été relus. "
                 "Le flux et la Lambda de test ont ensuite été supprimés.")
        st.markdown("[Compte rendu AWS](https://github.com/Nour-Masmoudi25/firesense/blob/main/docs/AWS_KINESIS.md)")
