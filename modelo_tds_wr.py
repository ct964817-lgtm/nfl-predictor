import pandas as pd
import numpy as np
import nflreadpy as nfl
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier

# ============================================
# 1. CARGAR DATOS
# ============================================
player_stats = nfl.load_player_stats([2021, 2022, 2023, 2024]).to_pandas()
schedules = nfl.load_schedules([2021, 2022, 2023, 2024]).to_pandas()
pbp = nfl.load_pbp([2021, 2022, 2023, 2024]).to_pandas()

# Normalizar nombres de columnas
rename_map = {}
if 'recent_team' not in player_stats.columns and 'team' in player_stats.columns:
    rename_map['team'] = 'recent_team'
if 'player_display_name' not in player_stats.columns and 'player_name' in player_stats.columns:
    rename_map['player_name'] = 'player_display_name'
if rename_map:
    player_stats = player_stats.rename(columns=rename_map)

# Detectar el ID del jugador en player_stats y en pbp
stats_id_col = 'player_id' if 'player_id' in player_stats.columns else 'gsis_id'
pbp_id_col = 'receiver_player_id' if 'receiver_player_id' in pbp.columns else 'receiver_player_gsis_id'
print(f"ID en player_stats: {stats_id_col} | ID en pbp: {pbp_id_col}")

# Filtrar receptores con al menos 1 objetivo
receivers = player_stats[
    (player_stats['targets'] > 0) &
    (player_stats['season_type'] == 'REG') &
    (player_stats['position'].isin(['WR', 'TE']))
].copy()

print(f"Filas de receptores: {len(receivers)}")

# Unir con schedules para spread y total
games = schedules[['game_id', 'spread_line', 'total_line', 'home_team', 'away_team']].copy()
games['spread_line'] = pd.to_numeric(games['spread_line'], errors='coerce')
games['total_line'] = pd.to_numeric(games['total_line'], errors='coerce')
receivers = receivers.merge(games, on='game_id', how='left')

# ============================================
# 2. CALCULAR FEATURES PRE-PARTIDO (sin leakage)
# ============================================
receivers = receivers.sort_values(['season', 'week']).reset_index(drop=True)

# --- Target share general del equipo (acumulado, sin leakage) ---
team_targets = {}
receivers['target_share_pre'] = np.nan

for idx, row in receivers.iterrows():
    team = row['recent_team']
    team_total = team_targets.get(team, 0)
    receivers.at[idx, 'target_share_pre'] = row['targets'] / max(team_total, 1)
    team_targets[team] = team_total + row['targets']

receivers['wopr_pre'] = 1.5 * receivers['target_share_pre']

# --- Red zone targets por receptor y temporada (usando el ID correcto) ---
rz_plays = pbp[
    (pbp['yardline_100'] <= 20) &
    (pbp['play_type'] == 'pass') &
    (pbp['season_type'] == 'REG') &
    (pbp[pbp_id_col].notna())
].copy()

rz_targets = rz_plays.groupby(['season', pbp_id_col]).size().reset_index(name='rz_targets')
rz_targets = rz_targets.rename(columns={pbp_id_col: stats_id_col})

receivers = receivers.merge(
    rz_targets,
    on=['season', stats_id_col],
    how='left'
)
receivers['rz_targets'] = receivers['rz_targets'].fillna(0)

print(f"Filas con rz_targets > 0: {(receivers['rz_targets'] > 0).sum()} de {len(receivers)}")

# --- Tasa de TD en zona roja por defensa rival ---
rz_def = rz_plays.copy()
rz_def['is_td'] = (rz_def['touchdown'] == 1).astype(int)
def_rz_td = rz_def.groupby(['season', 'defteam'])['is_td'].mean().reset_index()
def_rz_td.columns = ['season', 'defteam', 'def_rz_td_rate']

receivers = receivers.merge(
    def_rz_td,
    left_on=['season', 'opponent_team'],
    right_on=['season', 'defteam'],
    how='left'
)
receivers['def_rz_td_rate_pre'] = receivers['def_rz_td_rate']

# --- Historial del receptor: TD por objetivo en últimos 8 partidos ---
receivers['td_per_target_last8'] = (
    receivers.groupby(stats_id_col)['receiving_tds']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum()) /
    receivers.groupby(stats_id_col)['targets']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum())
)

# --- Red zone target share del jugador (sin leakage) ---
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

print(f"Filas con rz_target_share_pre > 0: {(receivers['rz_target_share_pre'] > 0).sum()}")
print(receivers['rz_target_share_pre'].describe())

# --- Game script ---
receivers['is_home'] = (receivers['recent_team'] == receivers['home_team']).astype(int)
receivers['team_spread'] = np.where(
    receivers['is_home'] == 1,
    -receivers['spread_line'],
    receivers['spread_line']
)
receivers['team_implied_total'] = (receivers['total_line'] / 2) - (receivers['team_spread'] / 2)

# ============================================
# 3. TARGET: ¿Anotó al menos un TD?
# ============================================
receivers['anoto_td'] = (receivers['receiving_tds'] >= 1).astype(int)

feature_cols = [
    'team_spread',
    'total_line',
    'team_implied_total',
    'week',
    'def_rz_td_rate_pre',
    'target_share_pre',
    'wopr_pre',
    'rz_target_share_pre',
    'td_per_target_last8',
]

target = 'anoto_td'

model_data = receivers.dropna(subset=feature_cols + [target]).copy()
model_data = model_data[model_data['targets'] >= 2]

print(f"Filas para modelar: {len(model_data)}")
print(f"Tasa de TD (positivos): {model_data[target].mean():.3f}")

# ============================================
# 4. SPLIT CRONOLÓGICO
# ============================================
train = model_data[model_data['season'] < 2024]
test = model_data[model_data['season'] == 2024]

X_train = train[feature_cols]
y_train = train[target]
X_test = test[feature_cols]
y_test = test[target]

print(f"Train: {len(train)} | Test: {len(test)}")

# ============================================
# 5. ENTRENAR CLASIFICADOR
# ============================================
scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
print(f"scale_pos_weight: {scale_pos:.2f}")

model = XGBClassifier(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

# ============================================
# 6. EVALUAR
# ============================================
pred_proba = model.predict_proba(X_test)[:, 1]

auc = roc_auc_score(y_test, pred_proba)
logloss = log_loss(y_test, pred_proba)

print(f"\n=== RESULTADOS EN TEST (2024) ===")
print(f"AUC-ROC: {auc:.4f}")
print(f"Log-Loss: {logloss:.4f}")

base_rate = y_train.mean()
baseline_logloss = log_loss(y_test, [base_rate] * len(y_test))
print(f"Baseline Log-Loss (tasa base): {baseline_logloss:.4f}")

ejemplo = test[['player_display_name', 'recent_team', 'targets', 'receiving_tds', 'anoto_td']].copy()
ejemplo['prob_td'] = pred_proba
ejemplo = ejemplo.sort_values('prob_td', ascending=False).head(10)
print("\nTop 10 probabilidades de TD predichas:")
print(ejemplo.to_string(index=False))

print("\n=== IMPORTANCIA DE FEATURES ===")
for name, imp in zip(feature_cols, model.feature_importances_):
    print(f"{name}: {imp:.4f}")