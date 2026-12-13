import streamlit as st
import pandas as pd
import numpy as np
import nflreadpy as nfl
import joblib
import datetime

st.set_page_config(page_title="NFL Predictor", layout="wide")
st.title("🏈 Predictor NFL 2026")
st.caption("Predicciones de partidos, QBs y receptores basadas en modelos XGBoost entrenados con datos históricos.")

# --- Carga de modelos ---
@st.cache_resource
def load_models():
    qb = joblib.load('modelos/modelo_qb.pkl')
    rec = joblib.load('modelos/modelo_recepcion.pkl')
    td = joblib.load('modelos/modelo_tds.pkl')
    pregame = joblib.load('modelos/modelo_pregame.pkl')
    return qb, rec, td, pregame

qb_bundle, rec_bundle, td_bundle, pregame_bundle = load_models()

# --- Carga de datos ---
@st.cache_data(ttl=3600, show_spinner="Cargando datos de la NFL...")
def load_data(seasons_tuple):
    seasons = list(seasons_tuple)
    player_stats = nfl.load_player_stats(seasons).to_pandas()
    schedules = nfl.load_schedules(seasons).to_pandas()
    pbp = nfl.load_pbp(seasons).to_pandas()
    return player_stats, schedules, pbp

# --- Lógica de predicción ---
@st.cache_data(ttl=3600, show_spinner="Generando predicciones...")
def generar_predicciones(season, week):
    player_stats, schedules, pbp = load_data((season - 1, season))
    
    rename_map = {}
    if 'recent_team' not in player_stats.columns and 'team' in player_stats.columns:
        rename_map['team'] = 'recent_team'
    if 'player_display_name' not in player_stats.columns and 'player_name' in player_stats.columns:
        rename_map['player_name'] = 'player_display_name'
    if rename_map:
        player_stats = player_stats.rename(columns=rename_map)
    
    stats_id_col = 'player_id' if 'player_id' in player_stats.columns else 'gsis_id'
    pbp_id_col = 'receiver_player_id' if 'receiver_player_id' in pbp.columns else 'receiver_player_gsis_id'
    
    week_games = schedules[(schedules['season'] == season) & (schedules['week'] == week) & (schedules['game_type'] == 'REG')].copy()
    week_games['spread_line'] = pd.to_numeric(week_games['spread_line'], errors='coerce')
    week_games['total_line'] = pd.to_numeric(week_games['total_line'], errors='coerce')
    
    if len(week_games) == 0:
        return None, None, None, None
    
    hist_stats = player_stats[((player_stats['season'] == season - 1) & (player_stats['season_type'] == 'REG')) | ((player_stats['season'] == season) & (player_stats['season_type'] == 'REG') & (player_stats['week'] < week))].copy().sort_values(['season', 'week']).reset_index(drop=True)
    hist_pbp = pbp[((pbp['season'] == season - 1) & (pbp['season_type'] == 'REG')) | ((pbp['season'] == season) & (pbp['season_type'] == 'REG') & (pbp['week'] < week))].copy()
    
    team_pass_att = hist_stats.groupby('recent_team')['attempts'].sum()
    team_pass_share = (team_pass_att / (team_pass_att * 1.6)).to_dict()
    
    pass_plays_hist = hist_pbp[(hist_pbp['play_type'].isin(['pass', 'sack'])) & (hist_pbp['epa'].notna())]
    def_epa_by_team = pass_plays_hist.groupby('defteam')['epa'].mean().to_dict()
    
    rz_plays_hist = hist_pbp[(hist_pbp['yardline_100'] <= 20) & (hist_pbp['play_type'] == 'pass') & (hist_pbp[pbp_id_col].notna())]
    rz_targets_by_player = rz_plays_hist.groupby(pbp_id_col).size().to_dict()
    rz_targets_by_team = rz_plays_hist.groupby('posteam').size().to_dict()
    
    rz_def_hist = rz_plays_hist.copy()
    rz_def_hist['is_td'] = (rz_def_hist['touchdown'] == 1).astype(int)
    def_rz_td_by_team = rz_def_hist.groupby('defteam')['is_td'].mean().to_dict()
    
    hist_schedules = schedules[((schedules['season'] == season - 1) & (schedules['game_type'] == 'REG')) | ((schedules['season'] == season) & (schedules['game_type'] == 'REG') & (schedules['week'] < week))].copy()
    hist_schedules = hist_schedules[hist_schedules['home_score'].notna()].sort_values(['season', 'week']).reset_index(drop=True)
    
    team_wins, team_games, team_pd = {}, {}, {}
    for idx, row in hist_schedules.iterrows():
        home, away = row['home_team'], row['away_team']
        home_win = 1 if row['home_score'] > row['away_score'] else 0
        team_wins[home] = team_wins.get(home, 0) + home_win
        team_wins[away] = team_wins.get(away, 0) + (1 - home_win)
        team_games[home] = team_games.get(home, 0) + 1
        team_games[away] = team_games.get(away, 0) + 1
        home_diff = row['home_score'] - row['away_score']
        team_pd[home] = team_pd.get(home, 0) + home_diff
        team_pd[away] = team_pd.get(away, 0) - home_diff
    
    def get_team_strength(team):
        return team_wins.get(team, 0) / max(team_games.get(team, 1), 1), team_pd.get(team, 0) / max(team_games.get(team, 1), 1)
    
    partidos, qbs, receptores = [], [], []
    
    for _, g in week_games.iterrows():
        if pd.isna(g['spread_line']) or pd.isna(g['total_line']):
            continue
        spread_std = -g['spread_line']
        home_exp = (g['total_line'] - spread_std) / 2
        away_exp = (g['total_line'] + spread_std) / 2
        fav = g['home_team'] if spread_std < 0 else g['away_team']
        
        hw, hp = get_team_strength(g['home_team'])
        aw, ap = get_team_strength(g['away_team'])
        
        X = pd.DataFrame([{'win_pct_diff': hw - aw, 'pd_diff': hp - ap, 'spread_line': g['spread_line'], 'total_line': g['total_line']}])[pregame_bundle['features']]
        prob_home = pregame_bundle['clf'].predict_proba(X)[0, 1]
        margen = pregame_bundle['reg'].predict(X)[0]
        prob_fav = prob_home if g['home_team'] == fav else (1 - prob_home)
        
        partidos.append({
            'Partido': f"{g['away_team']} @ {g['home_team']}",
            'Favorito (Mercado)': f"{fav} ({spread_std:+.1f})",
            'Marcador Esperado (Mercado)': f"{g['home_team']} {home_exp:.1f} - {g['away_team']} {away_exp:.1f}",
            'Prob. Local (Modelo)': f"{prob_home:.1%}",
            'Margen Predicho (Modelo)': f"{margen:+.1f}",
            'Confianza en Favorito': f"{prob_fav:.1%}",
        })
        
        # QB y receptores (lógica idéntica a predecir_semana_pregame.py)
        for team, opp, is_home in [(g['home_team'], g['away_team'], 1), (g['away_team'], g['home_team'], 0)]:
            team_current = hist_stats[(hist_stats['season'] == season) & (hist_stats['recent_team'] == team)]
            if len(team_current) == 0:
                continue
            
            # QB
            recent_qbs = team_current.groupby('player_display_name')['attempts'].sum().sort_values(ascending=False)
            if len(recent_qbs) > 0 and recent_qbs.iloc[0] > 0:
                qb_name = recent_qbs.index[0]
                qb_hist = hist_stats[hist_stats['player_display_name'] == qb_name].sort_values(['season', 'week'])
                if len(qb_hist) > 0:
                    last8 = qb_hist.tail(8)
                    qb_attempts_avg = last8['attempts'].mean()
                    qb_ypa = last8['passing_yards'].sum() / max(last8['attempts'].sum(), 1)
                    prev = qb_hist[qb_hist['season'] == season - 1]
                    qb_ypa_prev = prev['passing_yards'].sum() / max(prev['attempts'].sum(), 1) if len(prev) > 0 else qb_ypa
                    
                    feats = {
                        'team_pass_share_pre': team_pass_share.get(team, 0.58), 'def_epa_pass_pre': def_epa_by_team.get(opp, 0.0),
                        'team_spread': spread_std if is_home == 1 else -spread_std, 'total_line': g['total_line'],
                        'team_implied_total': (g['total_line'] / 2) - ((spread_std if is_home == 1 else -spread_std) / 2), 'week': week,
                        'qb_yards_avg_last8': last8['passing_yards'].mean(), 'qb_attempts_avg_last8': qb_attempts_avg,
                        'qb_ypa_last8': qb_ypa, 'qb_yards_prev_season': prev['passing_yards'].mean() if len(prev) > 0 else last8['passing_yards'].mean(),
                        'qb_ypa_prev_season': qb_ypa_prev,
                    }
                    X_qb = pd.DataFrame([feats])[qb_bundle['features']]
                    pred_yards = qb_bundle['model'].predict(X_qb)[0] * qb_attempts_avg
                    qbs.append({'Equipo': team, 'QB': qb_name, 'Rival': opp, 'Yardas Predichas': round(pred_yards, 1), 'Intentos Esperados': round(qb_attempts_avg, 1)})
            
            # Receptores
            team_rec = team_current[(team_current['position'].isin(['WR', 'TE'])) & (team_current['targets'] > 0)]
            if len(team_rec) > 0:
                top_rec = team_rec.groupby('player_display_name')['targets'].sum().sort_values(ascending=False).head(4)
                for rec_name in top_rec.index:
                    rec_hist = hist_stats[hist_stats['player_display_name'] == rec_name].sort_values(['season', 'week'])
                    if len(rec_hist) < 2:
                        continue
                    last8 = rec_hist.tail(8)
                    targets_avg = last8['targets'].mean()
                    ypt = last8['receiving_yards'].sum() / max(last8['targets'].sum(), 1)
                    target_share = rec_hist['targets'].sum() / max(hist_stats[hist_stats['recent_team'] == team]['targets'].sum(), 1)
                    prev = rec_hist[rec_hist['season'] == season - 1]
                    ypt_prev = prev['receiving_yards'].sum() / max(prev['targets'].sum(), 1) if len(prev) > 0 else ypt
                    
                    player_id = rec_hist[stats_id_col].iloc[0]
                    rz_share = rz_targets_by_player.get(player_id, 0) / max(rz_targets_by_team.get(team, 1), 1)
                    
                    X_rec = pd.DataFrame([{
                        'team_spread': spread_std if is_home == 1 else -spread_std, 'total_line': g['total_line'],
                        'team_implied_total': (g['total_line'] / 2) - ((spread_std if is_home == 1 else -spread_std) / 2), 'week': week,
                        'def_epa_pass_pre': def_epa_by_team.get(opp, 0.0), 'target_share_pre': target_share, 'wopr_pre': 1.5 * target_share,
                        'ypt_last8': ypt, 'target_share_last8': target_share, 'targets_avg_last8': targets_avg, 'ypt_prev_season': ypt_prev, 'target_share_prev_season': target_share,
                    }])[rec_bundle['features']]
                    
                    X_td = pd.DataFrame([{
                        'team_spread': spread_std if is_home == 1 else -spread_std, 'total_line': g['total_line'],
                        'team_implied_total': (g['total_line'] / 2) - ((spread_std if is_home == 1 else -spread_std) / 2), 'week': week,
                        'def_rz_td_rate_pre': def_rz_td_by_team.get(opp, 0.20), 'target_share_pre': target_share, 'wopr_pre': 1.5 * target_share,
                        'rz_target_share_pre': rz_share, 'td_per_target_last8': last8['receiving_tds'].sum() / max(last8['targets'].sum(), 1),
                    }])[td_bundle['features']]
                    
                    pred_yards = rec_bundle['model'].predict(X_rec)[0] * targets_avg
                    pred_td = td_bundle['model'].predict_proba(X_td)[0, 1]
                    receptores.append({'Equipo': team, 'Jugador': rec_name, 'Yardas Predichas': round(pred_yards, 1), 'Objetivos Esperados': round(targets_avg, 1), 'Prob. TD': round(pred_td, 3)})
    
    return pd.DataFrame(partidos), pd.DataFrame(qbs), pd.DataFrame(receptores), week_games

# --- Interfaz ---
st.sidebar.header("Configuración")
current_year = datetime.datetime.now().year
latest_season = current_year - 1 if datetime.datetime.now().month <= 2 else current_year
temporadas = list(range(latest_season, latest_season - 5, -1))
season = st.sidebar.selectbox("Temporada", temporadas, index=0)
week = st.sidebar.selectbox("Semana", list(range(1, 19)), index=13) # Index 13 = Semana 14

partidos_df, qbs_df, receptores_df, week_games = generar_predicciones(season, week)

if partidos_df is None or len(partidos_df) == 0:
    st.error(f"No hay partidos o datos suficientes para la semana {week} de {season}.")
else:
    st.subheader(f"Semana {week} de {season} — {len(partidos_df)} partidos")
    
    tab1, tab2, tab3 = st.tabs(["📊 Partidos", "🏈 QBs", "🎯 Receptores"])
    
    with tab1:
        st.dataframe(partidos_df, use_container_width=True, hide_index=True)
    with tab2:
        st.dataframe(qbs_df.sort_values('Yardas Predichas', ascending=False), use_container_width=True, hide_index=True)
    with tab3:
        st.dataframe(receptores_df.sort_values(['Equipo', 'Yardas Predichas'], ascending=[True, False]), use_container_width=True, hide_index=True)
        # Asegúrate de que esto esté alineado con los otros "with tab"
    with tab4:
        st.header("🧮 Calculadora de Valor vs. Casa de Apuestas")
        st.write("Ingresa las líneas de la casa de apuestas para ver la probabilidad estimada por nuestro modelo y si hay valor.")
        
        # Selector de mercado
        tipo_apuesta = st.radio("¿Qué vas a apostar?", ["Yardas de Recepción", "Yardas de Pase (QB)", "Probabilidad de TD"], horizontal=True)
        
        if tipo_apuesta == "Yardas de Recepción":
            col1, col2 = st.columns(2)
            with col1:
                jugador = st.selectbox("Selecciona el Receptor", receptores_df['Jugador'].unique())
            with col2:
                linea_casa = st.number_input("Línea de la casa (Yardas)", min_value=0.0, value=50.0, step=0.5)
                
            # Obtener predicción
            pred = receptores_df[receptores_df['Jugador'] == jugador].iloc[0]['Yardas Predichas']
            
            # MAE aproximado del modelo de recepción (puedes ajustarlo según tu backtesting, ~22 yardas)
            mae = 22.0 
            
            # Calcular probabilidad usando distribución normal (asumiendo errores normales)
            from scipy.stats import norm
            prob_over = 1 - norm.cdf(linea_casa, loc=pred, scale=mae)
            
            st.markdown("---")
            st.subheader(f"Predicción para {jugador}")
            st.write(f"**Nuestra predicción:** {pred:.1f} yardas")
            st.write(f"**Línea de la casa:** {linea_casa} yardas")
            
            if prob_over > 0.55:
                st.success(f"📈 **Valor en el OVER:** Probabilidad estimada = {prob_over:.1%}")
            elif prob_over < 0.45:
                st.error(f"📉 **Valor en el UNDER:** Probabilidad estimada = {(1-prob_over):.1%}")
            else:
                st.warning(f"⚖️ **Sin valor claro:** Probabilidad estimada OVER = {prob_over:.1%}")

        elif tipo_apuesta == "Yardas de Pase (QB)":
            col1, col2 = st.columns(2)
            with col1:
                jugador = st.selectbox("Selecciona el QB", qbs_df['QB'].unique())
            with col2:
                linea_casa = st.number_input("Línea de la casa (Yardas)", min_value=0.0, value=250.0, step=0.5)
                
            pred = qbs_df[qbs_df['QB'] == jugador].iloc[0]['Yardas Predichas']
            
            # MAE aproximado del modelo de QB (~45 yardas)
            mae = 45.0 
            
            from scipy.stats import norm
            prob_over = 1 - norm.cdf(linea_casa, loc=pred, scale=mae)
            
            st.markdown("---")
            st.subheader(f"Predicción para {jugador}")
            st.write(f"**Nuestra predicción:** {pred:.1f} yardas")
            st.write(f"**Línea de la casa:** {linea_casa} yardas")
            
            if prob_over > 0.55:
                st.success(f"📈 **Valor en el OVER:** Probabilidad estimada = {prob_over:.1%}")
            elif prob_over < 0.45:
                st.error(f"📉 **Valor en el UNDER:** Probabilidad estimada = {(1-prob_over):.1%}")
            else:
                st.warning(f"⚖️ **Sin valor claro:** Probabilidad estimada OVER = {prob_over:.1%}")

        elif tipo_apuesta == "Probabilidad de TD":
            col1, col2 = st.columns(2)
            with col1:
                jugador = st.selectbox("Selecciona el Jugador", receptores_df['Jugador'].unique())
            with col2:
                # Para TD, en lugar de yardas, la casa te da una cuota (ej. +150)
                cuota_casa = st.number_input("Cuota de la casa (ej. +150 para Anytime TD)", min_value=100, value=150, step=10)
            
            # Convertir cuota americana a probabilidad implícita
            if cuota_casa > 0:
                prob_implicita = 100 / (cuota_casa + 100)
            else:
                prob_implicita = abs(cuota_casa) / (abs(cuota_casa) + 100)
                
            pred_prob = receptores_df[receptores_df['Jugador'] == jugador].iloc[0]['Prob. TD']
            
            st.markdown("---")
            st.subheader(f"Predicción de TD para {jugador}")
            st.write(f"**Nuestra probabilidad:** {pred_prob:.1%}")
            st.write(f"**Probabilidad implícita de la casa:** {prob_implicita:.1%} (Cuota {cuota_casa:+})")
            
            if pred_prob > prob_implicita + 0.05: # Exigimos al menos 5% de ventaja
                st.success(f"💰 **¡Apuesta con valor!** Nuestro modelo es mucho más optimista que la casa.")
            else:
                st.warning(f"⚖️ **Sin valor claro:** La casa está pagando menos de lo que nuestro modelo estima como justo.")    
