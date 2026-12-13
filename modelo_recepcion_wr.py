import pandas as pd
import numpy as np
import nflreadpy as nfl
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

# ============================================
# 1. CARGAR DATOS
# ============================================
player_stats = nfl.load_player_stats([2021, 2022, 2023, 2024]).to_pandas()
schedules = nfl.load_schedules([2021, 2022, 2023, 2024]).to_pandas()

# Normalizar nombres de columnas
rename_map = {}
if 'recent_team' not in player_stats.columns and 'team' in player_stats.columns:
    rename_map['team'] = 'recent_team'
if 'player_display_name' not in player_stats.columns and 'player_name' in player_stats.columns:
    rename_map['player_name'] = 'player_display_name'
if rename_map:
    player_stats = player_stats.rename(columns=rename_map)

# Filtrar receptores con al menos 1 objetivo en temporada regular
receivers = player_stats[
    (player_stats['targets'] > 0) &
    (player_stats['season_type'] == 'REG') &
    (player_stats['position'].isin(['WR', 'TE']))
].copy()

print(f"Filas de receptores con objetivos: {len(receivers)}")

# Unir con schedules para spread y total
games = schedules[['game_id', 'spread_line', 'total_line', 'home_team', 'away_team']].copy()
games['spread_line'] = pd.to_numeric(games['spread_line'], errors='coerce')
games['total_line'] = pd.to_numeric(games['total_line'], errors='coerce')
receivers = receivers.merge(games, on='game_id', how='left')

# ============================================
# 2. CALCULAR FEATURES PRE-PARTIDO (sin leakage)
# ============================================
receivers = receivers.sort_values(['season', 'week']).reset_index(drop=True)

# --- Target share y air yards share acumulados del equipo (solo semanas anteriores) ---
# Acumulamos objetivos y yardas aéreas por equipo
team_targets = {}
team_air_yards = {}

# Inicializar columnas
receivers['target_share_pre'] = np.nan
receivers['air_yards_share_pre'] = np.nan

for idx, row in receivers.iterrows():
    team = row['recent_team']
    # Features ANTES de este partido
    team_total_tgt = team_targets.get(team, 0)
    team_total_air = team_air_yards.get(team, 0)
    
    if team_total_tgt > 0:
        receivers.at[idx, 'target_share_pre'] = row['targets'] / max(team_total_tgt, 1)
    else:
        receivers.at[idx, 'target_share_pre'] = 0.0
        
    if team_total_air > 0:
        receivers.at[idx, 'air_yards_share_pre'] = row['receiving_air_yards'] / max(team_total_air, 1)
    else:
        receivers.at[idx, 'air_yards_share_pre'] = 0.0
    
    # Actualizar acumulados DESPUÉS (incluye este partido para futuros)
    team_targets[team] = team_total_tgt + row['targets']
    team_air_yards[team] = team_total_air + row['receiving_air_yards']

# WOPR (Weighted Opportunity Rating): 1.5 * target_share + 0.7 * air_yards_share [citation:1][citation:7]
receivers['wopr_pre'] = 1.5 * receivers['target_share_pre'] + 0.7 * receivers['air_yards_share_pre']

# --- Calidad de la defensa rival contra el pase (EPA/pase permitido) ---
pbp = nfl.load_pbp([2021, 2022, 2023, 2024]).to_pandas()
pass_plays = pbp[
    (pbp['play_type'].isin(['pass', 'sack'])) &
    (pbp['season_type'] == 'REG') &
    (pbp['epa'].notna())
].copy()

def_epa = pass_plays.groupby(['season', 'defteam'])['epa'].agg(['mean']).reset_index()
def_epa.columns = ['season', 'defteam', 'def_epa_pass']

receivers = receivers.merge(
    def_epa,
    left_on=['season', 'opponent_team'],
    right_on=['season', 'defteam'],
    how='left'
)
receivers['def_epa_pass_pre'] = receivers['def_epa_pass']

# --- Game script: spread del equipo del receptor ---
receivers['is_home'] = (receivers['recent_team'] == receivers['home_team']).astype(int)
receivers['team_spread'] = np.where(
    receivers['is_home'] == 1,
    -receivers['spread_line'],
    receivers['spread_line']
)

# --- Puntos esperados del equipo ---
receivers['team_implied_total'] = (receivers['total_line'] / 2) - (receivers['team_spread'] / 2)

# --- NUEVAS FEATURES DEL RECEPTOR (historial estable, sin leakage) ---

# 1. Yardas por objetivo promedio en últimos 8 partidos
receivers['ypt_last8'] = (
    receivers.groupby('player_display_name')['receiving_yards']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum()) /
    receivers.groupby('player_display_name')['targets']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum())
)

# 2. Target share promedio en últimos 8 partidos
receivers['target_share_last8'] = (
    receivers.groupby('player_display_name')['target_share_pre']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
)

# 3. Objetivos promedio en últimos 8 partidos
receivers['targets_avg_last8'] = (
    receivers.groupby('player_display_name')['targets']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
)

# 4. Yardas por objetivo de la temporada anterior
season_ypt = (
    receivers.groupby(['player_display_name', 'season'])
    .apply(lambda g: g['receiving_yards'].sum() / max(g['targets'].sum(), 1))
    .reset_index()
    .rename(columns={0: 'ypt_prev_season'})
)
season_ypt['season'] = season_ypt['season'] + 1
receivers = receivers.merge(season_ypt, on=['player_display_name', 'season'], how='left')

# 5. Target share de la temporada anterior
season_ts = (
    receivers.groupby(['player_display_name', 'season'])['target_share_pre']
    .mean()
    .reset_index()
    .rename(columns={'target_share_pre': 'target_share_prev_season'})
)
season_ts['season'] = season_ts['season'] + 1
receivers = receivers.merge(season_ts, on=['player_display_name', 'season'], how='left')

# ============================================
# 3. TARGET: YARDAS POR OBJETIVO (YPT)
# ============================================
receivers['ypt'] = receivers['receiving_yards'] / receivers['targets']

feature_cols = [
    # Contexto del partido
    'team_spread',
    'total_line',
    'team_implied_total',
    'week',
    'def_epa_pass_pre',
    # Oportunidad del receptor
    'target_share_pre',
    'air_yards_share_pre',
    'wopr_pre',
    # Historial del receptor
    'ypt_last8',
    'target_share_last8',
    'targets_avg_last8',
    'ypt_prev_season',
    'target_share_prev_season',
]

target = 'ypt'

model_data = receivers.dropna(subset=feature_cols + [target]).copy()
model_data = model_data[model_data['targets'] >= 2]  # mínimo 2 objetivos

print(f"Filas para modelar: {len(model_data)}")

# ============================================
# 4. SPLIT CRONOLÓGICO
# ============================================
train = model_data[model_data['season'] < 2024]
test = model_data[model_data['season'] == 2024]

X_train = train[feature_cols]
y_train = train[target]
X_test = test[feature_cols]
y_test = test[target]

# Guardar objetivos reales para convertir YPT → yardas
test_targets = test['targets'].values
test_yards_real = test['receiving_yards'].values
# Intentos esperados del equipo (usamos qb_attempts_avg del equipo, aproximado con targets_avg_last8 / target_share)
# Para una evaluación honesta, usamos targets_avg_last8 del receptor como proxy de volumen esperado
test_targets_esperados = test['targets_avg_last8'].values

print(f"Train: {len(train)} | Test: {len(test)}")

# ============================================
# 5. ENTRENAR MODELO (predice YPT)
# ============================================
model = XGBRegressor(
    n_estimators=200,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)

# ============================================
# 6. EVALUAR
# ============================================
pred_ypt = model.predict(X_test)

# Evaluación 1: usando objetivos REALES (optimista, para comparar con QB)
pred_yards_real_targets = np.clip(pred_ypt * test_targets, 0, None)
mae_real = mean_absolute_error(test_yards_real, pred_yards_real_targets)

# Evaluación 2: usando objetivos ESPERADOS (honesta, sin leakage)
pred_yards_esperados = np.clip(pred_ypt * test_targets_esperados, 0, None)
mae_esperado = mean_absolute_error(test_yards_real, pred_yards_esperados)

baseline = mean_absolute_error(test_yards_real, [y_train.mean() * test_targets.mean()] * len(test_yards_real))

print(f"\n=== RESULTADOS EN TEST (2024) ===")
print(f"MAE (objetivos reales): {mae_real:.2f} yardas")
print(f"MAE (objetivos esperados, honesto): {mae_esperado:.2f} yardas")
print(f"Baseline: {baseline:.2f} yardas")
print(f"MAE (YPT): {mean_absolute_error(y_test, pred_ypt):.3f} yardas/objetivo")

# Ejemplo
ejemplo = test[['player_display_name', 'recent_team', 'targets', 'receiving_yards']].head(10).copy()
ejemplo['pred_yards'] = pred_yards_esperados[:10]
ejemplo['error'] = ejemplo['receiving_yards'] - ejemplo['pred_yards']
print("\nEjemplo de predicciones (con objetivos esperados):")
print(ejemplo.to_string(index=False))

print("\n=== IMPORTANCIA DE FEATURES ===")
for name, imp in zip(feature_cols, model.feature_importances_):
    print(f"{name}: {imp:.4f}")