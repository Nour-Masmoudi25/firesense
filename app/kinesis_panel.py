"""Rejeu Kinesis dans le dashboard FireSense : 31 jours RÉELS (août 2024).

Ces 31 jours ont été rejoués sur AWS le 12 décembre 2026 (Kinesis -> Lambda -> S3). Ici, on refait
localement le même nettoyage (le code de la Lambda) pour afficher chaque jour, et on vérifie que
les totaux sont identiques à ceux relus dans S3.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from etl.kinesis_to_s3 import transform_day  # noqa: E402
from scripts.kinesis_demo import build_grid  # noqa: E402
from scripts.kinesis_replay_real import (  # noqa: E402
    build_payloads, daily_fire_stats, expected_counts, read_slice_zip,
)

SLICE = Path(ROOT) / "share" / "kinesis_real_2024-08.zip"
START, END = "2024-08-01", "2024-08-31"
# Résultat relu dans S3 après le rejeu du 12 décembre 2026 (flux firesense-real-1493655366).
AWS = {"lots": 62, "objets": 124, "brutes": 9094, "conservees": 8454}


@st.cache_data(show_spinner="Chargement des 31 jours réels…")
def load_replay():
    grid = build_grid()
    payloads = build_payloads(read_slice_zip(SLICE), START, END)
    expected = expected_counts(payloads, grid)
    lots = {(p["date"], p["kind"]): p for p in payloads}
    stats = pd.DataFrame(daily_fire_stats(expected)).set_index("date")
    stats.columns = ["Détections brutes", "Conservées après nettoyage"]
    totals = (sum(raw for raw, _ in expected.values()), sum(kept for _, kept in expected.values()))
    return grid, lots, stats, totals


def show_flow(totals):
    """Le trajet de la donnée, avec les chiffres vérifiés sur AWS."""
    steps = [("① Kinesis Data Streams", f"{AWS['lots']} lots", "1 shard · 1 lot par jour et par type (feux, météo)"),
             ("② Lambda (ETL)", "nettoyage", "garde les feux de confiance suffisante, attribue la zone"),
             ("③ Amazon S3", f"{AWS['objets']} objets", "un fichier brut + un CSV nettoyé par lot")]
    cols = st.columns([4, 1, 4, 1, 4])
    for col, (title, big, small) in zip(cols[::2], steps):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.markdown(f"### {big}")
            st.caption(small)
    for col in cols[1::2]:
        col.markdown("<h2 style='text-align:center'>→</h2>", unsafe_allow_html=True)
    brutes, conservees = (f"{n:,}".replace(",", " ") for n in (AWS["brutes"], AWS["conservees"]))
    st.markdown(f"**{brutes} lignes brutes → {conservees} conservées** (relu dans S3, rejeu AWS du 12 décembre 2026)")
    if totals == (AWS["brutes"], AWS["conservees"]):
        st.success("Le calcul local donne exactement les mêmes totaux que ceux relus dans S3.")
    else:
        st.warning(f"Le calcul local donne {totals[0]} → {totals[1]}, S3 avait {AWS['brutes']} → "
                   f"{AWS['conservees']} : vérifier le fichier share/kinesis_real_2024-08.zip.")


def show_kinesis_demo():
    st.subheader("Rejeu Kinesis : août 2024, données réelles")
    st.caption("Vraies détections satellite (NASA FIRMS) et vraie météo, jour par jour. "
               "Le même rejeu a tourné sur AWS ; ici on le rejoue localement avec le même nettoyage.")
    try:
        grid, lots, stats, totals = load_replay()
    except FileNotFoundError:
        st.error("Fichier introuvable : share/kinesis_real_2024-08.zip (ou les fichiers share/ de la grille).")
        return

    show_flow(totals)

    st.markdown("**Détections par jour**")
    st.bar_chart(stats)
    st.caption("L'écart entre les deux barres : détections écartées (faible confiance, hors végétation "
               "ou hors des zones suivies).")

    st.markdown("**Un jour en détail**")
    day_col, kind_col = st.columns(2)
    day = day_col.selectbox("Jour du rejeu", sorted({d for d, _ in lots}), key="kinesis_day")
    kinds = {"fires": "Feux", "weather": "Météo"}
    kind = kind_col.radio("Type de données", list(kinds), horizontal=True, format_func=kinds.get,
                          key="kinesis_kind")
    lot = lots[day, kind]
    _, _, columns, cleaned = transform_day(lot, grid)
    before, after = st.columns(2)
    before.metric("Lignes brutes", len(lot["rows"]))
    after.metric("Lignes conservées", len(cleaned))
    with before:
        st.markdown("**Entrée Kinesis**")
        st.dataframe(pd.DataFrame(lot["rows"]), hide_index=True)
    with after:
        st.markdown("**Sortie de la Lambda vers S3**")
        st.dataframe(pd.DataFrame(cleaned, columns=columns), hide_index=True)
    if not lot["rows"]:
        st.caption("Aucune donnée ce jour-là : la Lambda écrit quand même un CSV avec seulement les en-têtes.")

    with st.expander("Limites de ce test"):
        st.write("Un seul shard, un lot par jour et par type, aucun test de charge. La période est celle du "
                 "jeu de test (2024). Ce rejeu vérifie la chaîne d'ingestion, pas l'entraînement du modèle. "
                 "Quelques fichiers FIRMS d'origine sont presque vides (2022-07-28, 2022-08-02, 2024-07-12) : "
                 "les détections satellite sont partielles sur ces jours.")
        st.markdown("[Compte rendu AWS](https://github.com/Nour-Masmoudi25/firesense/blob/main/docs/AWS_KINESIS.md)")
