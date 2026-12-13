import pandas as pd
import numpy as np
import nflreadpy as nfl
import joblib
import sys

# ============================================
# CONFIGURACIÓN
# ============================================
SEASON = 2024
WEEK = 5

# ============================================
# CARGAR MODELOS
# ============================================
print(f"Cargando modelos para predecir {SEASON} semana {WEEK}...")
qb_bundle = joblib.load('modelos/modelo_qb.pkl')
rec_bundle = joblib.load('modelos/modelo_recepcion.pkl')
td_bundle = joblib.load('modelos/modelo_tds.pkl')
pregame_bundle = joblib.load('modelos/modelo_pregame.pkl')

# ============================================
# CARGAR DATOS
# ============================================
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
# PARTIDOS DE LA SEMANA OBJETIVO
# ============================================
week_games = schedules[
    (schedules['season'] == SEASON) &
    (schedules['week'] == WEEK) &
    (schedules['game_type'] == 'REG')
].copy()
week_games['spread_line'] = pd.to_numeric(week_games['spread_line'], errors='coerce')
week_games['total_line'] = pd.to_numeric(week_games['total_line'], errors='coerce')

if len(week_games) == 0:
    print(f"No hay partidos para {SEASON} semana {WEEK}.")
    sys.exit()

print(f"\nPartidos de la semana {WEEK}: {len(week_games)}")

# ============================================
# HISTORIAL HASTA LA SEMANA ANTERIOR (sin leakage)
# ============================================
hist_stats = player_stats[
    ((player_stats['season'] == SEASON - 1) & (player_stats['season_type'] == 'REG')) |
    ((player_stats['season'] == SEASON) & (player_stats['season_type'] == 'REG') & (player_stats['week'] < WEEK))
].copy()
hist_stats = hist_stats.sort_values(['season', 'week']).reset_index(drop=True)

hist_pbp = pbp[
    ((pbp['season'] == SEASON - 1) & (pbp['season_type'] == 'REG')) |
    ((pbp['season'] == SEASON) & (pbp['season_type'] == 'REG') & (pbp['week'] < WEEK))
].copy()

# ============================================
# FEATURES ACUMULATIVAS POR EQUIPO
# ============================================
team_pass_att = hist_stats.groupby('recent_team')['attempts'].sum()
team_total_plays = team_pass_att * 1.6
team_pass_share = (team_pass_att / team_total_plays).to_dict()

pass_plays_hist = hist_pbp[
    (hist_pbp['play_type'].isin(['pass', 'sack'])) &
    (hist_pbp['epa'].notna())
]
def_epa_by_team = pass_plays_hist.groupby('defteam')['epa'].mean().to_dict()

rz_plays_hist = hist_pbp[
    (hist_pbp['yardline_100'] <= 20) &
    (hist_pbp['play_type'] == 'pass') &
    (hist_pbp[pbp_id_col].notna())
]
rz_targets_by_player = rz_plays_hist.groupby(pbp_id_col).size().to_dict()
rz_targets_by_team = rz_plays_hist.groupby('posteam').size().to_dict()

rz_def_hist = rz_plays_hist.copy()
rz_def_hist['is_td'] = (rz_def_hist['touchdown'] == 1).astype(int)
def_rz_td_by_team = rz_def_hist.groupby('defteam')['is_td'].mean().to_dict()

print("Features acumulativas calculadas.")

# ============================================
# FEATURES PRE-PARTIDO EXACTAS (win_pct y point differential)
# ============================================
# Replicamos el bucle del entrenamiento, pero solo con partidos hasta la semana anterior
# Usamos schedules históricos completados
hist_schedules = schedules[
    ((schedules['season'] == SEASON - 1) & (schedules['game_type'] == 'REG')) |
    ((schedules['season'] == SEASON) & (schedules['game_type'] == 'REG') & (schedules['week'] < WEEK))
].copy()
hist_schedules = hist_schedules[hist_schedules['home_score'].notna()].sort_values(['season', 'week']).reset_index(drop=True)

team_wins = {}
team_games = {}
team_pd = {}

for idx, row in hist_schedules.iterrows():
    home, away = row['home_team'], row['away_team']
    home_win = 1 if row['home_score'] > row['away_score'] else 0
    away_win = 1 - home_win
    
    team_wins[home] = team_wins.get(home, 0) + home_win
    team_wins[away] = team_wins.get(away, 0) + away_win
    team_games[home] = team_games.get(home, 0) + 1
    team_games[away] = team_games.get(away, 0) + 1
    
    home_diff = row['home_score'] - row['away_score']
    team_pd[home] = team_pd.get(home, 0) + home_diff
    team_pd[away] = team_pd.get(away, 0) - home_diff

# Función para obtener win_pct y pd_diff de un equipo
def get_team_strength(team):
    wins = team_wins.get(team, 0)
    games = team_games.get(team, 0)
    win_pct = wins / max(games, 1)
    pd_avg = team_pd.get(team, 0) / max(games, 1)
    return win_pct, pd_avg

print("Features pre-partido calculadas.")

# ============================================
# FUNCIONES AUXILIARES (QB y receptores)
# ============================================
def get_qb_features(qb_name, team, opponent, is_home, spread_line, total, week):
    qb_hist = hist_stats[hist_stats['player_display_name'] == qb_name].sort_values(['season', 'week'])
    if len(qb_hist) == 0:
        return None
    last8 = qb_hist.tail(8)
    qb_yards_avg_last8 = last8['passing_yards'].mean()
    qb_attempts_avg_last8 = last8['attempts'].mean()
    qb_ypa_last8 = last8['passing_yards'].sum() / max(last8['attempts'].sum(), 1)
    
    prev_season = qb_hist[qb_hist['season'] == SEASON - 1]
    qb_yards_prev = prev_season['passing_yards'].mean() if len(prev_season) > 0 else qb_yards_avg_last8
    qb_ypa_prev = prev_season['passing_yards'].sum() / max(prev_season['attempts'].sum(), 1) if len(prev_season) > 0 else qb_ypa_last8
    
    spread_std = -spread_line
    team_spread = spread_std if is_home == 1 else -spread_std
    team_implied_total = (total / 2) - (team_spread / 2)
    
    return {
        'team_pass_share_pre': team_pass_share.get(team, 0.58),
        'def_epa_pass_pre': def_epa_by_team.get(opponent, 0.0),
        'team_spread': team_spread,
        'total_line': total,
        'team_implied_total': team_implied_total,
        'week': week,
        'qb_yards_avg_last8': qb_yards_avg_last8,
        'qb_attempts_avg_last8': qb_attempts_avg_last8,
        'qb_ypa_last8': qb_ypa_last8,
        'qb_yards_prev_season': qb_yards_prev,
        'qb_ypa_prev_season': qb_ypa_prev,
    }

def get_rec_features(rec_name, team, opponent, is_home, spread_line, total, week):
    rec_hist = hist_stats[hist_stats['player_display_name'] == rec_name].sort_values(['season', 'week'])
    if len(rec_hist) < 2:
        return None, None
    last8 = rec_hist.tail(8)
    targets_avg_last8 = last8['targets'].mean()
    ypt_last8 = last8['receiving_yards'].sum() / max(last8['targets'].sum(), 1)
    
    team_targets_total = hist_stats[hist_stats['recent_team'] == team]['targets'].sum()
    player_targets_total = rec_hist['targets'].sum()
    target_share_pre = player_targets_total / max(team_targets_total, 1)
    
    prev_season = rec_hist[rec_hist['season'] == SEASON - 1]
    ypt_prev = prev_season['receiving_yards'].sum() / max(prev_season['targets'].sum(), 1) if len(prev_season) > 0 else ypt_last8
    ts_prev = target_share_pre
    
    spread_std = -spread_line
    team_spread = spread_std if is_home == 1 else -spread_std
    team_implied_total = (total / 2) - (team_spread / 2)
    
    player_id = rec_hist[stats_id_col].iloc[0]
    player_rz = rz_targets_by_player.get(player_id, 0)
    team_rz = rz_targets_by_team.get(team, 1)
    rz_share = player_rz / max(team_rz, 1)
    
    X_rec = {
        'team_spread': team_spread, 'total_line': total,
        'team_implied_total': team_implied_total, 'week': week,
        'def_epa_pass_pre': def_epa_by_team.get(opponent, 0.0),
        'target_share_pre': target_share_pre,
        'wopr_pre': 1.5 * target_share_pre,
        'ypt_last8': ypt_last8,
        'target_share_last8': target_share_pre,
        'targets_avg_last8': targets_avg_last8,
        'ypt_prev_season': ypt_prev,
        'target_share_prev_season': ts_prev,
    }
    X_td = {
        'team_spread': team_spread, 'total_line': total,
        'team_implied_total': team_implied_total, 'week': week,
        'def_rz_td_rate_pre': def_rz_td_by_team.get(opponent, 0.20),
        'target_share_pre': target_share_pre,
        'wopr_pre': 1.5 * target_share_pre,
        'rz_target_share_pre': rz_share,
        'td_per_target_last8': last8['receiving_tds'].sum() / max(last8['targets'].sum(), 1),
    }
    return X_rec, X_td

# ============================================
# PREDICCIÓN DE PARTIDOS (con modelo pre-partido)
# ============================================
print("\n" + "="*70)
print("PREDICCIÓN DE PARTIDOS")
print("="*70)

pregame_features = pregame_bundle['features']
pregame_clf = pregame_bundle['clf']
pregame_reg = pregame_bundle['reg']

for _, g in week_games.iterrows():
    if pd.isna(g['spread_line']) or pd.isna(g['total_line']):
        print(f"\n{g['away_team']} @ {g['home_team']}: sin línea de apuestas")
        continue
    
    # Mercado
    spread_std = -g['spread_line']
    home_exp = (g['total_line'] - spread_std) / 2
    away_exp = (g['total_line'] + spread_std) / 2
    fav = g['home_team'] if spread_std < 0 else g['away_team']
    
    # Modelo pre-partido (features exactas)
    home_win_pct, home_pd = get_team_strength(g['home_team'])
    away_win_pct, away_pd = get_team_strength(g['away_team'])
    
    X_pregame = pd.DataFrame([{
        'win_pct_diff': home_win_pct - away_win_pct,
        'pd_diff': home_pd - away_pd,
        'spread_line': g['spread_line'],
        'total_line': g['total_line'],
    }])[pregame_features]
    
    prob_home = pregame_clf.predict_proba(X_pregame)[0, 1]
    margen = pregame_reg.predict(X_pregame)[0]
    prob_fav = prob_home if g['home_team'] == fav else (1 - prob_home)
    
    print(f"\n{g['away_team']} @ {g['home_team']}")
    print(f"  Mercado: {fav} favorito (spread {spread_std:+.1f})")
    print(f"  Marcador esperado (mercado): {g['home_team']} {home_exp:.1f} - {g['away_team']} {away_exp:.1f}")
    print(f"  🎯 Tu modelo: {g['home_team']} {prob_home:.1%} prob. victoria, margen esperado {margen:+.1f}")
    print(f"     Confianza en {fav}: {prob_fav:.1%}")

# ============================================
# PREDICCIÓN QBs
# ============================================
print("\n" + "="*70)
print("PREDICCIÓN QBs")
print("="*70)
qb_features = qb_bundle['features']
qb_model = qb_bundle['model']
qb_preds = []
for _, g in week_games.iterrows():
    for team, opp, is_home in [(g['home_team'], g['away_team'], 1), (g['away_team'], g['home_team'], 0)]:
        if pd.isna(g['spread_line']) or pd.isna(g['total_line']):
            continue
        team_current = hist_stats[
            (hist_stats['season'] == SEASON) &
            (hist_stats['recent_team'] == team)
        ]
        if len(team_current) == 0:
            continue
        recent_qbs = team_current.groupby('player_display_name')['attempts'].sum().sort_values(ascending=False)
        if len(recent_qbs) == 0 or recent_qbs.iloc[0] == 0:
            continue
        qb_name = recent_qbs.index[0]
        feats = get_qb_features(qb_name, team, opp, is_home, g['spread_line'], g['total_line'], WEEK)
        if feats is None:
            continue
        X = pd.DataFrame([feats])[qb_features]
        pred_ypa = qb_model.predict(X)[0]
        pred_yards = pred_ypa * feats['qb_attempts_avg_last8']
        qb_preds.append({'equipo': team, 'qb': qb_name, 'rival': opp,
                         'yardas_pred': round(pred_yards, 1),
                         'intentos_esp': round(feats['qb_attempts_avg_last8'], 1)})
if qb_preds:
    print(pd.DataFrame(qb_preds).to_string(index=False))

# ============================================
# PREDICCIÓN RECEPTORES
# ============================================
print("\n" + "="*70)
print("PREDICCIÓN RECEPTORES (top 4 por equipo)")
print("="*70)
rec_features = rec_bundle['features']
rec_model = rec_bundle['model']
td_features = td_bundle['features']
td_model = td_bundle['model']
rec_preds = []
for _, g in week_games.iterrows():
    for team, opp, is_home in [(g['home_team'], g['away_team'], 1), (g['away_team'], g['home_team'], 0)]:
        if pd.isna(g['spread_line']) or pd.isna(g['total_line']):
            continue
        team_current = hist_stats[
            (hist_stats['season'] == SEASON) &
            (hist_stats['recent_team'] == team) &
            (hist_stats['position'].isin(['WR', 'TE'])) &
            (hist_stats['targets'] > 0)
        ]
        if len(team_current) == 0:
            continue
        top_rec = team_current.groupby('player_display_name')['targets'].sum().sort_values(ascending=False).head(4)
        for rec_name in top_rec.index:
            X_rec, X_td = get_rec_features(rec_name, team, opp, is_home, g['spread_line'], g['total_line'], WEEK)
            if X_rec is None:
                continue
            pred_ypt = rec_model.predict(pd.DataFrame([X_rec])[rec_features])[0]
            pred_yards = pred_ypt * X_rec['targets_avg_last8']
            pred_td = td_model.predict_proba(pd.DataFrame([X_td])[td_features])[0, 1]
            rec_preds.append({'equipo': team, 'jugador': rec_name,
                              'yardas_pred': round(pred_yards, 1),
                              'objetivos_esp': round(X_rec['targets_avg_last8'], 1),
                              'prob_td': round(pred_td, 3)})
if rec_preds:
    rec_df = pd.DataFrame(rec_preds).sort_values(['equipo', 'yardas_pred'], ascending=[True, False])
    print(rec_df.to_string(index=False))

print("\n✅ Predicciones completadas (con modelo pre-partido)")