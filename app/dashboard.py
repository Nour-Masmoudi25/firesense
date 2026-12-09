"""Tableau de bord FireSense Tunisie : carte du risque J+1, assistant et rejeu Kinesis.

Lancer :  streamlit run app/dashboard.py
"""
import time
from datetime import timedelta

import pandas as pd
import pydeck as pdk
import streamlit as st

from agent_panel import show_agent
from agent_chat import show_local_agent
from kinesis_panel import show_kinesis_demo

LEVELS = ["faible", "modéré", "élevé", "très élevé"]
# Couleur de remplissage RGBA par niveau. "faible" est presque transparent pour que
# seules les zones à surveiller ressortent sur la carte.
COLORS = {"faible": [200, 200, 200, 25], "modéré": [255, 214, 0, 120],
          "élevé": [255, 140, 0, 170], "très élevé": [200, 0, 0, 200]}
ICONS = {"faible": "⚪", "modéré": "🟡", "élevé": "🟠", "très élevé": "🔴"}
HALF = 0.125  # demi-côté d'une zone (la grille fait 0,25°)


# ------------------------------------------------------------- données
@st.cache_data
def load_predictions(path="data/predictions.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    df["day"] = df["date"].dt.date
    return df


@st.cache_data
def load_fire_points(path="data/fire_points.csv"):
    """Détections réelles (position exacte), produites par ml/export_fire_points.py. None si absent."""
    try:
        fp = pd.read_csv(path, parse_dates=["date"])
    except FileNotFoundError:
        return None
    fp["day"] = fp["date"].dt.date
    return fp


def zone_polygons(day_df):
    """Ajoute le carré (4 coins [lon, lat]) et la couleur de chaque zone."""
    d = day_df.copy()
    d["polygon"] = [[[lo - HALF, la - HALF], [lo + HALF, la - HALF],
                     [lo + HALF, la + HALF], [lo - HALF, la + HALF]]
                    for la, lo in zip(d["lat"], d["lon"])]
    d["color"] = d["level"].map(COLORS)
    d["risk_txt"] = (100 * d["risk"]).round(1).astype(str) + " %"
    return d


def observed_rates(df):
    """Taux de feu RÉELLEMENT observé le lendemain, par niveau (sur tout le jeu choisi)."""
    t = df.groupby("level")["label_d1"].agg(zone_jours="size", feux="sum", taux="mean").reindex(LEVELS)
    t["taux"] = (100 * t["taux"]).round(2).astype(str) + " %"
    return t


# ------------------------------------------------------------- affichage d'un jour
def show_day(df, day, show_fires, title_box, zone_box, details_box, fire_points=None):
    """Dessine la carte + les chiffres d'UN jour. `df` = toutes les prédictions du jeu choisi."""
    title_box.subheader(f"Prévision faite le {day}  →  feux du {day + timedelta(days=1)}")
    today = zone_polygons(df[df["day"] == day])
    layers = [pdk.Layer("PolygonLayer", data=today, get_polygon="polygon", get_fill_color="color",
                        get_line_color=[90, 90, 90, 90], line_width_min_pixels=1, pickable=True)]
    if show_fires:
        # Feux survenus le LENDEMAIN (vérité terrain). Points exacts si le fichier existe,
        # sinon le centre des zones où un feu a eu lieu.
        if fire_points is not None:
            fires = fire_points[fire_points["day"] == day + timedelta(days=1)]
            pos = ["longitude", "latitude"]
        else:
            fires = today[today["label_d1"] == 1]
            pos = ["lon", "lat"]
        layers.append(pdk.Layer("ScatterplotLayer", data=fires, get_position=pos, get_radius=1500,
                                radius_min_pixels=4, get_fill_color=[0, 220, 255, 255],
                                get_line_color=[255, 255, 255, 255], stroked=True, line_width_min_pixels=1))
    deck = pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=36.0, longitude=8.8, zoom=6.2),
                    tooltip={"text": "{zone_id}\nNiveau : {level}\nRisque : {risk_txt}"})
    zone_box.pydeck_chart(deck)

    with details_box.container():
        counts = today["level"].value_counts().reindex(LEVELS).fillna(0).astype(int)
        cols = st.columns(4)
        for c, lvl in zip(cols, LEVELS):
            c.metric(f"{ICONS[lvl]} {lvl}", int(counts[lvl]))
        st.caption("Zones les plus à risque ce jour-là")
        top = today.sort_values("risk", ascending=False).head(8)
        st.dataframe(top[["zone_id", "level", "risk_txt", "fire_1d", "fire_7d"]]
                     .rename(columns={"level": "niveau", "risk_txt": "risque",
                                      "fire_1d": "feux hier", "fire_7d": "feux 7 j"}),
                     hide_index=True)


# ------------------------------------------------------------- page
st.set_page_config(page_title="FireSense Tunisie", layout="wide")
st.title("🔥 FireSense Tunisie")
views = {"carte": "Carte et assistant", "kinesis": "Démo Kinesis"}
view = st.radio("Vue FireSense", list(views), format_func=views.get, horizontal=True,
                index=int(st.query_params.get("vue") == "kinesis"), label_visibility="collapsed")
if view == "kinesis":
    show_kinesis_demo()
    st.stop()

st.caption("Pour chaque zone de 0,25° du nord de la Tunisie : niveau de risque qu'un feu de végétation "
           "soit détecté LE LENDEMAIN. Ce sont des niveaux relatifs, pas des certitudes.")

try:
    data = load_predictions()
except FileNotFoundError:
    st.error("data/predictions.csv introuvable. Lancez d'abord : python ml/make_predictions.py")
    st.stop()

with st.sidebar:
    st.header("Réglages")
    split = st.radio("Période", ["test", "valid"], format_func=lambda s: {
        "test": "Test (2024-2025, jamais vue à l'entraînement)", "valid": "Validation (2023)"}[s])
    df = data[data["split"] == split]
    days = sorted(df["day"].unique())
    day = st.select_slider("Jour de la prévision", options=days, value=days[len(days) // 2])
    show_fires = st.checkbox("Montrer les feux réellement survenus le lendemain (points bleus)", value=False)
    nb = st.number_input("Durée de la lecture (jours)", 3, 60, 14)
    play = st.button("▶ Lecture (rejouer les jours suivants)")
    st.markdown("**Légende** : " + " ".join(f"{ICONS[l]} {l}" for l in LEVELS))

title_box = st.empty()
fire_points = load_fire_points()
if show_fires and fire_points is None:
    st.sidebar.info("Points exacts indisponibles : lancez python ml/export_fire_points.py "
                    "(en attendant, on affiche le centre des zones concernées).")
map_box = st.empty()
details_box = st.empty()

if play:
    # Mode "temps réel simulé" : on rejoue les jours un par un, comme si les données arrivaient.
    start = days.index(day)
    for d in days[start:start + int(nb)]:
        show_day(df, d, show_fires, title_box, map_box, details_box, fire_points)
        time.sleep(0.8)
else:
    show_day(df, day, show_fires, title_box, map_box, details_box, fire_points)

st.divider()
left, right = st.columns(2)
with left:
    st.subheader("Que valent ces niveaux ?")
    st.caption(f"Taux de feu réellement observé le lendemain, par niveau ({split}). "
               "Plus le niveau est haut, plus les feux sont fréquents : c'est ce qui justifie les couleurs.")
    st.dataframe(observed_rates(df))
with right:
    st.subheader("Historique d'une zone")
    zone = st.selectbox("Zone", sorted(df["zone_id"].unique()))
    z = df[df["zone_id"] == zone].sort_values("date").set_index("date")["risk"]
    st.line_chart(z.rename("risque prédit"))

show_agent(day, df.loc[df["day"] == day, "zone_id"].unique())

show_local_agent(day, df.loc[df["day"] == day, "zone_id"].unique())
