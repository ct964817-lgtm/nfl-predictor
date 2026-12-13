import pandas as pd
import numpy as np
import nflreadpy as nfl
import joblib
from sklearn.metrics import mean_absolute_error, roc_auc_score
from xgboost import XGBRegressor, XGBClassifier

# ============================================
# CONFIGURACIÓN
# ============================================
SEASONS = [2021, 2022, 2023, 2024]
OUTPUT_DIR = "modelos"

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================
# CARGAR DATOS COMUNES
# ============================================
print("Cargando datos...")
player_stats = nfl.load_player_stats(SEASONS).to_pandas()
schedules = nfl.load_schedules(SEASONS).to_pandas()
pbp = nfl.load_pbp(SEASONS).to_pandas()

rename_map = {}
if 'recent_team' not in player_stats.columns and 'team' in player_stats.columns:
    rename_map['team'] = 'recent_team'
if 'player_display_name' not in player_stats.columns and 'player_name' in player_stats.columns:
    rename_map['player_name'] = 'player_display_name'
if rename_map:
    player_stats = player_stats.rename(columns=rename_map)

stats_id_col = 'player_id' if 'player_id' in player_stats.columns else 'gsis_id'
pbp_id_col = 'receiver_player_id' if 'receiver_player_id' in pbp.columns else 'receiver_player_gsis_id'

games = schedules[['game_id', 'spread_line', 'total_line', 'home_team', 'away_team']].copy()
games['spread_line'] = pd.to_numeric(games['spread_line'], errors='coerce')
games['total_line'] = pd.to_numeric(games['total_line'], errors='coerce')

# ============================================
# MODELO 1: QB (yardas de pase)
# ============================================
print("\n=== Entrenando modelo QB ===")
qbs = player_stats[
    (player_stats['attempts'] > 0) &
    (player_stats['season_type'] == 'REG')
].copy()
qbs = qbs.merge(games, on='game_id', how='left')
qbs = qbs.sort_values(['season', 'week']).reset_index(drop=True)

team_pass_att = {}
team_total_plays = {}
qbs['team_pass_share_pre'] = np.nan
for idx, row in qbs.iterrows():
    team = row['recent_team']
    att = team_pass_att.get(team, 0)
    plays = team_total_plays.get(team, 1)
    qbs.at[idx, 'team_pass_share_pre'] = att / max(plays, 1)
    team_pass_att[team] = team_pass_att.get(team, 0) + row['attempts']
    team_total_plays[team] = team_total_plays.get(team, 0) + row['attempts'] * 1.6

pass_plays = pbp[
    (pbp['play_type'].isin(['pass', 'sack'])) &
    (pbp['season_type'] == 'REG') &
    (pbp['epa'].notna())
].copy()
def_epa = pass_plays.groupby(['season', 'defteam'])['epa'].agg(['mean']).reset_index()
def_epa.columns = ['season', 'defteam', 'def_epa_pass']
qbs = qbs.merge(def_epa, left_on=['season', 'opponent_team'], right_on=['season', 'defteam'], how='left')
qbs['def_epa_pass_pre'] = qbs['def_epa_pass']

qbs['is_home'] = (qbs['recent_team'] == qbs['home_team']).astype(int)
qbs['team_spread'] = np.where(qbs['is_home'] == 1, -qbs['spread_line'], qbs['spread_line'])
qbs['team_implied_total'] = (qbs['total_line'] / 2) - (qbs['team_spread'] / 2)

qbs['qb_yards_avg_last8'] = (
    qbs.groupby('player_display_name')['passing_yards']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
)
qbs['qb_attempts_avg_last8'] = (
    qbs.groupby('player_display_name')['attempts']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
)
qbs['qb_ypa_last8'] = (
    qbs.groupby('player_display_name')['passing_yards']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum()) /
    qbs.groupby('player_display_name')['attempts']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum())
)

season_avg = qbs.groupby(['player_display_name', 'season'])['passing_yards'].mean().reset_index()
season_avg = season_avg.rename(columns={'passing_yards': 'qb_yards_prev_season'})
season_avg['season'] = season_avg['season'] + 1
qbs = qbs.merge(season_avg, on=['player_display_name', 'season'], how='left')

season_ypa = qbs.groupby(['player_display_name', 'season']).apply(
    lambda g: g['passing_yards'].sum() / max(g['attempts'].sum(), 1)
).reset_index()
season_ypa = season_ypa.rename(columns={0: 'qb_ypa_prev_season'})
season_ypa['season'] = season_ypa['season'] + 1
qbs = qbs.merge(season_ypa, on=['player_display_name', 'season'], how='left')

qbs['ypa'] = qbs['passing_yards'] / qbs['attempts']
qb_features = ['team_pass_share_pre', 'def_epa_pass_pre', 'team_spread', 'total_line',
               'team_implied_total', 'week', 'qb_yards_avg_last8', 'qb_attempts_avg_last8',
               'qb_ypa_last8', 'qb_yards_prev_season', 'qb_ypa_prev_season']
qb_data = qbs.dropna(subset=qb_features + ['ypa']).copy()
qb_data = qb_data[qb_data['attempts'] >= 10]
qb_train = qb_data[qb_data['season'] < 2024]

qb_model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                        subsample=0.8, colsample_bytree=0.8, random_state=42)
qb_model.fit(qb_train[qb_features], qb_train['ypa'])
joblib.dump({'model': qb_model, 'features': qb_features}, f'{OUTPUT_DIR}/modelo_qb.pkl')
print(f"Modelo QB guardado. Train: {len(qb_train)}")

# ============================================
# MODELO 2: Recepción (yardas)
# ============================================
print("\n=== Entrenando modelo recepción ===")
receivers = player_stats[
    (player_stats['targets'] > 0) &
    (player_stats['season_type'] == 'REG') &
    (player_stats['position'].isin(['WR', 'TE']))
].copy()
receivers = receivers.merge(games, on='game_id', how='left')
receivers = receivers.sort_values(['season', 'week']).reset_index(drop=True)

team_targets = {}
receivers['target_share_pre'] = np.nan
for idx, row in receivers.iterrows():
    team = row['recent_team']
    team_total = team_targets.get(team, 0)
    receivers.at[idx, 'target_share_pre'] = row['targets'] / max(team_total, 1)
    team_targets[team] = team_total + row['targets']

receivers['wopr_pre'] = 1.5 * receivers['target_share_pre']

# rz_targets
rz_plays = pbp[
    (pbp['yardline_100'] <= 20) & (pbp['play_type'] == 'pass') &
    (pbp['season_type'] == 'REG') & (pbp[pbp_id_col].notna())
].copy()
rz_tgt = rz_plays.groupby(['season', pbp_id_col]).size().reset_index(name='rz_targets')
rz_tgt = rz_tgt.rename(columns={pbp_id_col: stats_id_col})
receivers = receivers.merge(rz_tgt, on=['season', stats_id_col], how='left')
receivers['rz_targets'] = receivers['rz_targets'].fillna(0)

def_epa_r = pass_plays.groupby(['season', 'defteam'])['epa'].agg(['mean']).reset_index()
def_epa_r.columns = ['season', 'defteam', 'def_epa_pass']
receivers = receivers.merge(def_epa_r, left_on=['season', 'opponent_team'],
                            right_on=['season', 'defteam'], how='left')
receivers['def_epa_pass_pre'] = receivers['def_epa_pass']

receivers['is_home'] = (receivers['recent_team'] == receivers['home_team']).astype(int)
receivers['team_spread'] = np.where(receivers['is_home'] == 1, -receivers['spread_line'], receivers['spread_line'])
receivers['team_implied_total'] = (receivers['total_line'] / 2) - (receivers['team_spread'] / 2)

receivers['ypt_last8'] = (
    receivers.groupby(stats_id_col)['receiving_yards']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum()) /
    receivers.groupby(stats_id_col)['targets']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum())
)
receivers['target_share_last8'] = (
    receivers.groupby(stats_id_col)['target_share_pre']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
)
receivers['targets_avg_last8'] = (
    receivers.groupby(stats_id_col)['targets']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
)

season_ypt = receivers.groupby([stats_id_col, 'season']).apply(
    lambda g: g['receiving_yards'].sum() / max(g['targets'].sum(), 1)
).reset_index()
season_ypt = season_ypt.rename(columns={0: 'ypt_prev_season'})
season_ypt['season'] = season_ypt['season'] + 1
receivers = receivers.merge(season_ypt, on=[stats_id_col, 'season'], how='left')

season_ts = receivers.groupby([stats_id_col, 'season'])['target_share_pre'].mean().reset_index()
season_ts = season_ts.rename(columns={'target_share_pre': 'target_share_prev_season'})
season_ts['season'] = season_ts['season'] + 1
receivers = receivers.merge(season_ts, on=[stats_id_col, 'season'], how='left')

receivers['ypt'] = receivers['receiving_yards'] / receivers['targets']
rec_features = ['team_spread', 'total_line', 'team_implied_total', 'week', 'def_epa_pass_pre',
                'target_share_pre', 'wopr_pre', 'ypt_last8', 'target_share_last8',
                'targets_avg_last8', 'ypt_prev_season', 'target_share_prev_season']
rec_data = receivers.dropna(subset=rec_features + ['ypt']).copy()
rec_data = rec_data[rec_data['targets'] >= 2]
rec_train = rec_data[rec_data['season'] < 2024]

rec_model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, random_state=42)
rec_model.fit(rec_train[rec_features], rec_train['ypt'])
joblib.dump({'model': rec_model, 'features': rec_features}, f'{OUTPUT_DIR}/modelo_recepcion.pkl')
print(f"Modelo recepción guardado. Train: {len(rec_train)}")

# ============================================
# MODELO 3: TDs (clasificación)
# ============================================
print("\n=== Entrenando modelo TDs ===")
receivers['td_per_target_last8'] = (
    receivers.groupby(stats_id_col)['receiving_tds']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum()) /
    receivers.groupby(stats_id_col)['targets']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum())
)

rz_def = rz_plays.copy()
rz_def['is_td'] = (rz_def['touchdown'] == 1).astype(int)
def_rz_td = rz_def.groupby(['season', 'defteam'])['is_td'].mean().reset_index()
def_rz_td.columns = ['season', 'defteam', 'def_rz_td_rate']
receivers = receivers.merge(def_rz_td, left_on=['season', 'opponent_team'],
                            right_on=['season', 'defteam'], how='left')
receivers['def_rz_td_rate_pre'] = receivers['def_rz_td_rate']

receivers['team_rz_cumsum'] = (
    receivers.groupby(['recent_team'])['rz_targets']
    .transform(lambda x: x.shift(1).expanding().sum())
)
receivers['player_rz_cumsum'] = (
    receivers.groupby(stats_id_col)['rz_targets']
    .transform(lambda x: x.shift(1).expanding().sum())
)
receivers['rz_target_share_pre'] = (
    receivers['player_rz_cumsum'] / receivers['team_rz_cumsum'].replace(0, np.nan)
).fillna(0)

receivers['anoto_td'] = (receivers['receiving_tds'] >= 1).astype(int)
td_features = ['team_spread', 'total_line', 'team_implied_total', 'week',
               'def_rz_td_rate_pre', 'target_share_pre', 'wopr_pre',
               'rz_target_share_pre', 'td_per_target_last8']
td_data = receivers.dropna(subset=td_features + ['anoto_td']).copy()
td_data = td_data[td_data['targets'] >= 2]
td_train = td_data[td_data['season'] < 2024]

scale_pos = (td_train['anoto_td'] == 0).sum() / max((td_train['anoto_td'] == 1).sum(), 1)
td_model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                         subsample=0.8, colsample_bytree=0.8, scale_pos_weight=scale_pos,
                         eval_metric='logloss', random_state=42)
td_model.fit(td_train[td_features], td_train['anoto_td'])
joblib.dump({'model': td_model, 'features': td_features}, f'{OUTPUT_DIR}/modelo_tds.pkl')
print(f"Modelo TDs guardado. Train: {len(td_train)}")

print("\n✅ Todos los modelos guardados en 'modelos/'")