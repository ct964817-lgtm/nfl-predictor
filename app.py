import streamlit as st
import pandas as pd
import numpy as np
import nflreadpy as nfl
import joblib

st.set_page_config(page_title="NFL Predictor", layout="wide")
st.title("🏈 Predictor NFL")

# --- Carga de modelos (cacheada como recurso) ---
@st.cache_resource
def load_models():
    qb = joblib.load('modelos/modelo_qb.pkl')
    rec = joblib.load('modelos/modelo_recepcion.pkl')
    td = joblib.load('modelos/modelo_tds.pkl')
    pregame = joblib.load('modelos/modelo_pregame.pkl')
    return qb, rec, td, pregame

qb_bundle, rec_bundle, td_bundle, pregame_bundle = load_models()

# --- Carga de datos (cacheada con TTL para que no se quede obsoleta) ---
@st.cache_data(ttl=3600)
def load_data(seasons):
    player_stats = nfl.load_player_stats(seasons).to_pandas()
    schedules = nfl.load_schedules(seasons).to_pandas()
    pbp = nfl.load_pbp(seasons).to_pandas()
    return player_stats, schedules, pbp

# --- Barra lateral ---
st.sidebar.header("Configuración")
season = st.sidebar.selectbox("Temporada", [2024, 2023, 2022], index=0)
week = st.sidebar.selectbox("Semana", range(1, 19), index=4)

# --- Cargar datos para la temporada elegida ---
with st.spinner("Cargando datos de la NFL..."):
    player_stats, schedules, pbp = load_data([season - 1, season])

st.subheader(f"Semana {week} de la temporada {season}")

# ============================================================
# AQUÍ DEBES INTEGRAR TU LÓGICA DE CÁLCULO DE FEATURES Y PREDICCIÓN
# Por brevedad, se muestra la estructura de pestañas y un ejemplo.
# Debes reemplazar los DataFrames de ejemplo con tus predicciones reales.
# ============================================================

# Ejemplo de estructura de pestañas
tab1, tab2, tab3 = st.tabs(["📊 Partidos", "🏈 QBs", "🎯 Receptores"])

with tab1:
    st.write("Predicciones de partidos (Mercado vs Tu Modelo)")
    # Ejemplo de tabla. Reemplaza con tus datos reales.
    df_partidos_ejemplo = pd.DataFrame({
        'Partido': ['TB @ ATL', 'NYJ @ MIN'],
        'Favorito Mercado': ['ATL (-2.5)', 'MIN (-2.5)'],
        'Prob. Tu Modelo (Local)': [0.619, 0.510],
        'Margen Tu Modelo': [1.2, 0.8]
    })
    st.dataframe(df_partidos_ejemplo, use_container_width=True)

with tab2:
    st.write("Predicciones de yardas de pase por QB")
    # st.dataframe(tus_predicciones_qb)

with tab3:
    st.write("Predicciones de yardas y TD por receptor")
    # st.dataframe(tus_predicciones_receptores)