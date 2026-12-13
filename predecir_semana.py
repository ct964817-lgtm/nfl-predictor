import pandas as pd
import numpy as np
import nflreadpy as nfl
import joblib
import sys

# ============================================
# CONFIGURACIÓN: qué semana predecir
# ============================================
SEASON = 2024
WEEK = 5  # cambia esto a la semana que quieras predecir

# ============================================
# CARGAR MODELOS
# ============================================
print(f"Cargando modelos para predecir {SEASON} semana {WEEK}...")
qb_bundle = joblib.load('modelos/modelo_qb.pkl')
rec_bundle = joblib.load('modelos/modelo_recepcion.pkl')
td_bundle = joblib.load('modelos/modelo_tds.pkl')

# ============================================
# CARGAR DATOS (temporada actual + históricos para features)
# ============================================
# Cargamos la temporada actual y la anterior para tener historial
seasons_to_load = [SEASON - 1, SEASON]
player_stats = nfl.load_player_stats(seasons_to_load).to_pandas()
schedules = nfl.load_schedules(seasons_to_load).to_pandas()
pbp = nfl.load_pbp(seasons_to_load).to_pandas()

# Normalizar nombres
rename_map = {}
if 'recent_team' not in player_stats.columns and 'team' in player_stats.columns:
    rename_map['team'] = 'recent_team'
if 'player_display_name' not in player_stats.columns and 'player_name' in player_stats.columns:
    rename_map['player_name'] = 'player_display_name'
if rename_map:
    player_stats = player_stats.rename(columns=rename_map)

stats_id_col = 'player_id' if 'player_id' in player_stats.columns else 'gsis_id'
pbp_id_col = 'receiver_player_id' if 'receiver_player_id' in pbp.columns else 'receiver_player_gsis_id'

# ============================================
# PARTIDOS DE LA SEMANA
# ============================================
week_games = schedules[
    (schedules['season'] == SEASON) &
    (schedules['week'] == WEEK) &
    (schedules['game_type'] == 'REG')
].copy()

if len(week_games) == 0:
    print(f"No hay partidos para {SEASON} semana {WEEK}. Verifica la temporada/semana.")
    sys.exit()

week_games['spread_line'] = pd.to_numeric(week_games['spread_line'], errors='coerce')
week_games['total_line'] = pd.to_numeric(week_games['total_line'], errors='coerce')

print(f"\nPartidos de la semana {WEEK}:")
for _, g in week_games.iterrows():
    print(f"  {g['away_team']} @ {g['home_team']} | spread: {g['spread_line']} | total: {g['total_line']}")

# ============================================
# PREDICCIÓN DE PARTIDO (ganador y margen)
# ============================================
# Modelo simple basado en spread + total (puedes reemplazar con tu modelo pre-game)
print("\n" + "="*60)
print("PREDICCIÓN DE PARTIDOS")
print("="*60)

for _, g in week_games.iterrows():
    spread = g['spread_line']
    total = g['total_line']
    if pd.isna(spread) or pd.isna(total):
        print(f"\n{g['away_team']} @ {g['home_team']}: sin datos de apuestas")
        continue
    # El spread es la línea del local (negativo = local favorito)
    home_expected = total / 2 + spread / 2
    away_expected = total / 2 - spread / 2
    favorite = g['home_team'] if spread < 0 else g['away_team']
    print(f"\n{g['away_team']} @ {g['home_team']}")
    print(f"  Favorito: {favorite} (spread {spread:+.1f})")
    print(f"  Marcador esperado: {g['home_team']} {home_expected:.1f} - {g['away_team']} {away_expected:.1f}")
    print(f"  Total esperado: {total:.1f}")

# ============================================
# FEATURES PARA JUGADORES (últimos 8 partidos)
# ============================================
# Usamos datos de la temporada anterior + semanas previas de la actual
# para calcular los promedios de cada jugador.
# Necesitamos historial: filtramos hasta la semana anterior a WEEK.

hist_stats = player_stats[
    ((player_stats['season'] == SEASON - 1) & (player_stats['season_type'] == 'REG')) |
    ((player_stats['season'] == SEASON) & (player_stats['season_type'] == 'REG') & (player_stats['week'] < WEEK))
].copy()

hist_stats = hist_stats.sort_values(['season', 'week'])

# ============================================
# PREDICCIÓN QBs
# ============================================
print("\n" + "="*60)
print("PREDICCIÓN QBs (yardas de pase)")
print("="*60)

qb_features = qb_bundle['features']
qb_model = qb_bundle['model']

# Para cada equipo de la semana, encontrar el QB titular más probable
# (el que más intentos tuvo en los últimos 3 partidos)
qb_preds = []
for _, g in week_games.iterrows():
    for team in [g['home_team'], g['away_team']]:
        opponent = g['away_team'] if team == g['home_team'] else g['home_team']
        team_hist = hist_stats[hist_stats['recent_team'] == team]
        if len(team_hist) == 0:
            continue
        recent_qbs = team_hist.groupby('player_display_name')['attempts'].sum().sort_values(ascending=False)
        if len(recent_qbs) == 0:
            continue
        qb_name = recent_qbs.index[0]
        qb_rows = team_hist[team_hist['player_display_name'] == qb_name]
        
        # Calcular features
        last8 = qb_rows.tail(8)
        qb_yards_avg_last8 = last8['passing_yards'].mean()
        qb_attempts_avg_last8 = last8['attempts'].mean()
        qb_ypa_last8 = last8['passing_yards'].sum() / max(last8['attempts'].sum(), 1)
        
        prev_season = qb_rows[qb_rows['season'] == SEASON - 1]
        qb_yards_prev_season = prev_season['passing_yards'].mean() if len(prev_season) > 0 else qb_yards_avg_last8
        qb_ypa_prev_season = prev_season['passing_yards'].sum() / max(prev_season['attempts'].sum(), 1) if len(prev_season) > 0 else qb_ypa_last8
        
        is_home = 1 if team == g['home_team'] else 0
        team_spread = -g['spread_line'] if is_home == 1 else g['spread_line']
        team_implied_total = (g['total_line'] / 2) - (team_spread / 2)
        
        X = pd.DataFrame([{
            'team_pass_share_pre': 0.58,  # aproximación
            'def_epa_pass_pre': 0.0,  # aproximación
            'team_spread': team_spread,
            'total_line': g['total_line'],
            'team_implied_total': team_implied_total,
            'week': WEEK,
            'qb_yards_avg_last8': qb_yards_avg_last8,
            'qb_attempts_avg_last8': qb_attempts_avg_last8,
            'qb_ypa_last8': qb_ypa_last8,
            'qb_yards_prev_season': qb_yards_prev_season,
            'qb_ypa_prev_season': qb_ypa_prev_season,
        }])[qb_features]
        
        pred_ypa = qb_model.predict(X)[0]
        pred_yards = pred_ypa * qb_attempts_avg_last8
        
        qb_preds.append({
            'equipo': team, 'rival': opponent, 'qb': qb_name,
            'yardas_predichas': pred_yards, 'intentos_esp': qb_attempts_avg_last8
        })

qb_df = pd.DataFrame(qb_preds)
if len(qb_df) > 0:
    print(qb_df.to_string(index=False))

# ============================================
# PREDICCIÓN RECEPTORES
# ============================================
print("\n" + "="*60)
print("PREDICCIÓN RECEPTORES (yardas y prob. TD)")
print("="*60)

rec_features = rec_bundle['features']
rec_model = rec_bundle['model']
td_features = td_bundle['features']
td_model = td_bundle['model']

rec_preds = []
for _, g in week_games.iterrows():
    for team in [g['home_team'], g['away_team']]:
        opponent = g['away_team'] if team == g['home_team'] else g['home_team']
        team_hist = hist_stats[
            (hist_stats['recent_team'] == team) &
            (hist_stats['position'].isin(['WR', 'TE'])) &
            (hist_stats['targets'] > 0)
        ]
        if len(team_hist) == 0:
            continue
        
        # Top receptores del equipo en los últimos 3 partidos
        recent = team_hist[team_hist['season'] == SEASON].tail(50)
        if len(recent) == 0:
            recent = team_hist
        top_rec = recent.groupby('player_display_name')['targets'].sum().sort_values(ascending=False).head(4)
        
        for rec_name in top_rec.index:
            rec_rows = team_hist[team_hist['player_display_name'] == rec_name].sort_values(['season', 'week'])
            if len(rec_rows) < 2:
                continue
            last8 = rec_rows.tail(8)
            
            targets_avg_last8 = last8['targets'].mean()
            ypt_last8 = last8['receiving_yards'].sum() / max(last8['targets'].sum(), 1)
            target_share_last8 = 0.20  # aproximación (no tenemos el total del equipo)
            
            prev_season = rec_rows[rec_rows['season'] == SEASON - 1]
            ypt_prev = prev_season['receiving_yards'].sum() / max(prev_season['targets'].sum(), 1) if len(prev_season) > 0 else ypt_last8
            ts_prev = 0.20  # aproximación
            
            is_home = 1 if team == g['home_team'] else 0
            team_spread = -g['spread_line'] if is_home == 1 else g['spread_line']
            team_implied_total = (g['total_line'] / 2) - (team_spread / 2)
            
            X_rec = pd.DataFrame([{
                'team_spread': team_spread, 'total_line': g['total_line'],
                'team_implied_total': team_implied_total, 'week': WEEK,
                'def_epa_pass_pre': 0.0,
                'target_share_pre': target_share_last8,
                'wopr_pre': 1.5 * target_share_last8,
                'ypt_last8': ypt_last8,
                'target_share_last8': target_share_last8,
                'targets_avg_last8': targets_avg_last8,
                'ypt_prev_season': ypt_prev,
                'target_share_prev_season': ts_prev,
            }])[rec_features]
            
            pred_ypt = rec_model.predict(X_rec)[0]
            pred_yards = pred_ypt * targets_avg_last8
            
            X_td = pd.DataFrame([{
                'team_spread': team_spread, 'total_line': g['total_line'],
                'team_implied_total': team_implied_total, 'week': WEEK,
                'def_rz_td_rate_pre': 0.20,
                'target_share_pre': target_share_last8,
                'wopr_pre': 1.5 * target_share_last8,
                'rz_target_share_pre': target_share_last8,
                'td_per_target_last8': last8['receiving_tds'].sum() / max(last8['targets'].sum(), 1),
            }])[td_features]
            
            pred_td_prob = td_model.predict_proba(X_td)[0, 1]
            
            rec_preds.append({
                'equipo': team, 'jugador': rec_name,
                'yardas_pred': pred_yards, 'objetivos_esp': targets_avg_last8,
                'prob_td': pred_td_prob,
            })

rec_df = pd.DataFrame(rec_preds)
if len(rec_df) > 0:
    rec_df = rec_df.sort_values(['equipo', 'yardas_pred'], ascending=[True, False])
    print(rec_df.to_string(index=False))

print("\n✅ Predicciones completadas")