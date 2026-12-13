import streamlit as st
import pandas as pd
import numpy as np
import nflreadpy as nfl
import joblib

st.set_page_config(page_title="NFL Predictor", layout="wide")
st.title("🏈 Predictor NFL")
st.caption("Predicciones de partidos, QBs y receptores basadas en modelos XGBoost entrenados con datos históricos.")

# ============================================================
# CARGA DE MODELOS (cacheada como recurso)
# ============================================================
@st.cache_resource
def load_models():
    qb = joblib.load('modelos/modelo_qb.pkl')
    rec = joblib.load('modelos/modelo_recepcion.pkl')
    td = joblib.load('modelos/modelo_tds.pkl')
    pregame = joblib.load('modelos/modelo_pregame.pkl')
    return qb, rec, td, pregame

qb_bundle, rec_bundle, td_bundle, pregame_bundle = load_models()

# ============================================================
# CARGA DE DATOS (cacheada con TTL)
# ============================================================
@st.cache_data(ttl=3600, show_spinner="Cargando datos de la NFL...")
def load_data(seasons_tuple):
    seasons = list(seasons_tuple)
    player_stats = nfl.load_player_stats(seasons).to_pandas()
    schedules = nfl.load_schedules(seasons).to_pandas()
    pbp = nfl.load_pbp(seasons).to_pandas()
    return player_stats, schedules, pbp

# ============================================================
# FUNCIÓN PRINCIPAL DE PREDICCIÓN (cacheada por temporada/semana)
# ============================================================
@st.cache_data(ttl=3600, show_spinner="Generando predicciones...")
def generar_predicciones(season, week):
    # --- Cargar datos ---
    player_stats, schedules, pbp = load_data((season - 1, season))
    
    # --- Normalizar nombres ---
    rename_map = {}
    if 'recent_team' not in player_stats.columns and 'team' in player_stats.columns:
        rename_map['team'] = 'recent_team'
    if 'player_display_name' not in player_stats.columns and 'player_name' in player_stats.columns:
        rename_map['player_name'] = 'player_display_name'
    if rename_map:
        player_stats = player_stats.rename(columns=rename_map)
    
    stats_id_col = 'player_id' if 'player_id' in player_stats.columns else 'gsis_id'
    pbp_id_col = 'receiver_player_id' if 'receiver_player_id' in pbp.columns else 'receiver_player_gsis_id'
    
    # --- Partidos de la semana ---
    week_games = schedules[
        (schedules['season'] == season) &
        (schedules['week'] == week) &
        (schedules['game_type'] == 'REG')
    ].copy()
    week_games['spread_line'] = pd.to_numeric(week_games['spread_line'], errors='coerce')
    week_games['total_line'] = pd.to_numeric(week_games['total_line'], errors='coerce')
    
    if len(week_games) == 0:
        return None, None, None, None
    
    # --- Historial hasta semana anterior ---
    hist_stats = player_stats[
        ((player_stats['season'] == season - 1) & (player_stats['season_type'] == 'REG')) |
        ((player_stats['season'] == season) & (player_stats['season_type'] == 'REG') & (player_stats['week'] < week))
    ].copy().sort_values(['season', 'week']).reset_index(drop=True)
    
    hist_pbp = pbp[
        ((pbp['season'] == season - 1) & (pbp['season_type'] == 'REG')) |
        ((pbp['season'] == season) & (pbp['season_type'] == 'REG') & (pbp['week'] < week))
    ].copy()
    
    # --- Features acumulativas por equipo ---
    team_pass_att = hist_stats.groupby('recent_team')['attempts'].sum()
    team_total_plays = team_pass_att * 1.6
    team_pass_share = (team_pass_att / team_total_plays).to_dict()
    
    pass_plays_hist = hist_pbp[(hist_pbp['play_type'].isin(['pass', 'sack'])) & (hist_pbp['epa'].notna())]
    def_epa_by_team = pass_plays_hist.groupby('defteam')['epa'].mean().to_dict()
    
    rz_plays_hist = hist_pbp[
        (hist_pbp['yardline_100'] <= 20) & (hist_pbp['play_type'] == 'pass') & (hist_pbp[pbp_id_col].notna())
    ]
    rz_targets_by_player = rz_plays_hist.groupby(pbp_id_col).size().to_dict()
    rz_targets_by_team = rz_plays_hist.groupby('posteam').size().to_dict()
    
    rz_def_hist = rz_plays_hist.copy()
    rz_def_hist['is_td'] = (rz_def_hist['touchdown'] == 1).astype(int)
    def_rz_td_by_team = rz_def_hist.groupby('defteam')['is_td'].mean().to_dict()
    
    # --- Features pre-partido (win_pct y pd) ---
    hist_schedules = schedules[
        ((schedules['season'] == season - 1) & (schedules['game_type'] == 'REG')) |
        ((schedules['season'] == season) & (schedules['game_type'] == 'REG') & (schedules['week'] < week))
    ].copy()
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
        wins = team_wins.get(team, 0)
        games = team_games.get(team, 0)
        return wins / max(games, 1), team_pd.get(team, 0) / max(games, 1)
    
    # --- Predicción de partidos ---
    partidos = []
    for _, g in week_games.iterrows():
        if pd.isna(g['spread_line']) or pd.isna(g['total_line']):
            continue
        spread_std = -g['spread_line']
        home_exp = (g['total_line'] - spread_std) / 2
        away_exp = (g['total_line'] + spread_std) / 2
        fav = g['home_team'] if spread_std < 0 else g['away_team']
        
        hw, hp = get_team_strength(g['home_team'])
        aw, ap = get_team_strength(g['away_team'])
        
        X = pd.DataFrame([{
            'win_pct_diff': hw - aw, 'pd_diff': hp - ap,
            'spread_line': g['spread_line'], 'total_line': g['total_line'],
        }])[pregame_bundle['features']]
        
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
    
    # --- Predicción QBs ---
    qbs = []
    for _, g in week_games.iterrows():
        for team, opp, is_home in [(g['home_team'], g['away_team'], 1), (g['away_team'], g['home_team'], 0)]:
            if pd.isna(g['spread_line']) or pd.isna(g['total_line']):
                continue
            team_current = hist_stats[(hist_stats['season'] == season) & (hist_stats['recent_team'] == team)]
            if len(team_current) == 0:
                continue
            recent_qbs = team_current.groupby('player_display_name')['attempts'].sum().sort_values(ascending=False)
            if len(recent_qbs) == 0 or recent_qbs.iloc[0] == 0:
                continue
            qb_name = recent_qbs.index[0]
            qb_hist = hist_stats[hist_stats['player_display_name'] == qb_name].sort_values(['season', 'week'])
            if len(qb_hist) == 0:
                continue
            last8 = qb_hist.tail(8)
            qb_yards_avg = last8['passing_yards'].mean()
            qb_attempts_avg = last8['attempts'].mean()
            qb_ypa = last8['passing_yards'].sum() / max(last8['attempts'].sum(), 1)
            prev = qb_hist[qb_hist['season'] == season - 1]
            qb_yards_prev = prev['passing_yards'].mean() if len(prev) > 0 else qb_yards_avg
            qb_ypa_prev = prev['passing_yards'].sum() / max(prev['attempts'].sum(), 1) if len(prev) > 0 else qb_ypa
            
            spread_std = -g['spread_line']
            team_spread = spread_std if is_home == 1 else -spread_std
            team_implied = (g['total_line'] / 2) - (team_spread / 2)
            
            feats = {
                'team_pass_share_pre': team_pass_share.get(team, 0.58),
                'def_epa_pass_pre': def_epa_by_team.get(opp, 0.0),
                'team_spread': team_spread, 'total_line': g['total_line'],
                'team_implied_total': team_implied, 'week': week,
                'qb_yards_avg_last8': qb_yards_avg, 'qb_attempts_avg_last8': qb_attempts_avg,
                'qb_ypa_last8': qb_ypa, 'qb_yards_prev_season': qb_yards_prev,
                'qb_ypa_prev_season': qb_ypa_prev,
            }
            X = pd.DataFrame([feats])[qb_bundle['features']]
            pred_yards = qb_bundle['model'].predict(X)[0] * qb_attempts_avg
            qbs.append({
                'Equipo': team, 'QB': qb_name, 'Rival': opp,
                'Yardas Predichas': round(pred_yards, 1),
                'Intentos Esperados': round(qb_attempts_avg, 1),
            })
    
    # --- Predicción Receptores ---
    receptores = []
    for _, g in week_games.iterrows():
        for team, opp, is_home in [(g['home_team'], g['away_team'], 1), (g['away_team'], g['home_team'], 0)]:
            if pd.isna(g['spread_line']) or pd.isna(g['total_line']):
                continue
            team_current = hist_stats[
                (hist_stats['season'] == season) & (hist_stats['recent_team'] == team) &
                (hist_stats['position'].isin(['WR', 'TE'])) & (hist_stats['targets'] > 0)
            ]
            if len(team_current) == 0:
                continue
            top_rec = team_current.groupby('player_display_name')['targets'].sum().sort_values(ascending=False).head(4)
            for rec_name in top_rec.index:
                rec_hist = hist_stats[hist_stats['player_display_name'] == rec_name].sort_values(['season', 'week'])
                if len(rec_hist) < 2:
                    continue
                last8 = rec_hist.tail(8)
                targets_avg = last8['targets'].mean()
                ypt = last8['receiving_yards'].sum() / max(last8['targets'].sum(), 1)
                team_targets_total = hist_stats[hist_stats['recent_team'] == team]['targets'].sum()
                target_share = rec_hist['targets'].sum() / max(team_targets_total, 1)
                prev = rec_hist[rec_hist['season'] == season - 1]
                ypt_prev = prev['receiving_yards'].sum() / max(prev['targets'].sum(), 1) if len(prev) > 0 else ypt
                
                player_id = rec_hist[stats_id_col].iloc[0]
                player_rz = rz_targets_by_player.get(player_id, 0)
                team_rz = rz_targets_by_team.get(team, 1)
                rz_share = player_rz / max(team_rz, 1)
                
                spread_std = -g['spread_line']
                team_spread = spread_std if is_home == 1 else -spread_std
                team_implied = (g['total_line'] / 2) - (team_spread / 2)
                
                X_rec = pd.DataFrame([{
                    'team_spread': team_spread, 'total_line': g['total_line'],
                    'team_implied_total': team_implied, 'week': week,
                    'def_epa_pass_pre': def_epa_by_team.get(opp, 0.0),
                    'target_share_pre': target_share, 'wopr_pre': 1.5 * target_share,
                    'ypt_last8': ypt, 'target_share_last8': target_share,
                    'targets_avg_last8': targets_avg, 'ypt_prev_season': ypt_prev,
                    'target_share_prev_season': target_share,
                }])[rec_bundle['features']]
                
                X_td = pd.DataFrame([{
                    'team_spread': team_spread, 'total_line': g['total_line'],
                    'team_implied_total': team_implied, 'week': week,
                    'def_rz_td_rate_pre': def_rz_td_by_team.get(opp, 0.20),
                    'target_share_pre': target_share, 'wopr_pre': 1.5 * target_share,
                    'rz_target_share_pre': rz_share,
                    'td_per_target_last8': last8['receiving_tds'].sum() / max(last8['targets'].sum(), 1),
                }])[td_bundle['features']]
                
                pred_yards = rec_bundle['model'].predict(X_rec)[0] * targets_avg
                pred_td = td_bundle['model'].predict_proba(X_td)[0, 1]
                receptores.append({
                    'Equipo': team, 'Jugador': rec_name,
                    'Yardas Predichas': round(pred_yards, 1),
                    'Objetivos Esperados': round(targets_avg, 1),
                    'Prob. TD': round(pred_td, 3),
                })
    
    return pd.DataFrame(partidos), pd.DataFrame(qbs), pd.DataFrame(receptores), week_games

# ============================================================
# INTERFAZ
# ============================================================
st.sidebar.header("Configuración")
season = st.sidebar.selectbox("Temporada", [2024, 2023, 2022], index=0)
week = st.sidebar.selectbox("Semana", list(range(1, 19)), index=4)

partidos_df, qbs_df, receptores_df, week_games = generar_predicciones(season, week)

if partidos_df is None:
    st.error(f"No hay partidos para la semana {week} de {season}.")
else:
    st.subheader(f"Semana {week} de {season} — {len(partidos_df)} partidos")
    
    tab1, tab2, tab3 = st.tabs(["📊 Partidos", "🏈 QBs", "🎯 Receptores"])
    
    with tab1:
        st.dataframe(partidos_df, use_container_width=True, hide_index=True)
    
    with tab2:
        st.dataframe(qbs_df.sort_values('Yardas Predichas', ascending=False),
                     use_container_width=True, hide_index=True)
    
    with tab3:
        st.dataframe(receptores_df.sort_values(['Equipo', 'Yardas Predichas'], ascending=[True, False]),
                     use_container_width=True, hide_index=True)
