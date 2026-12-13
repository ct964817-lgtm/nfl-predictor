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

# --- Normalizar nombres de columnas entre versiones de nflreadpy ---
rename_map = {}
if 'recent_team' not in player_stats.columns and 'team' in player_stats.columns:
    rename_map['team'] = 'recent_team'
if 'player_display_name' not in player_stats.columns and 'player_name' in player_stats.columns:
    rename_map['player_name'] = 'player_display_name'
if rename_map:
    player_stats = player_stats.rename(columns=rename_map)
    print(f"Columnas renombradas: {rename_map}")

# Filtrar QBs con intentos de pase reales en temporada regular
qbs = player_stats[
    (player_stats['attempts'] > 0) &
    (player_stats['season_type'] == 'REG')
].copy()

print(f"Filas de QB con intentos de pase: {len(qbs)}")

# Unir con schedules para obtener spread y total del partido
games = schedules[['game_id', 'spread_line', 'total_line', 'home_team', 'away_team']].copy()
games['spread_line'] = pd.to_numeric(games['spread_line'], errors='coerce')
games['total_line'] = pd.to_numeric(games['total_line'], errors='coerce')

qbs = qbs.merge(games, on='game_id', how='left')

# ============================================
# 2. CALCULAR FEATURES PRE-PARTIDO (sin leakage)
# ============================================
qbs = qbs.sort_values(['season', 'week']).reset_index(drop=True)

# --- Pass share del equipo (usando solo semanas anteriores) ---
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

# --- Calidad de la defensa rival contra el pase (EPA/pase permitido) ---
pbp = nfl.load_pbp([2021, 2022, 2023, 2024]).to_pandas()

pass_plays = pbp[
    (pbp['play_type'].isin(['pass', 'sack'])) &
    (pbp['season_type'] == 'REG') &
    (pbp['epa'].notna())
].copy()

def_epa = pass_plays.groupby(['season', 'defteam'])['epa'].agg(['mean', 'count']).reset_index()
def_epa.columns = ['season', 'defteam', 'def_epa_pass', 'def_pass_plays']

qbs = qbs.merge(
    def_epa,
    left_on=['season', 'opponent_team'],
    right_on=['season', 'defteam'],
    how='left'
)

qbs['def_epa_pass_pre'] = qbs['def_epa_pass']

# --- Game script: usar el spread como proxy del margen esperado ---
qbs['is_home'] = (qbs['recent_team'] == qbs['home_team']).astype(int)
qbs['team_spread'] = np.where(
    qbs['is_home'] == 1,
    -qbs['spread_line'],
    qbs['spread_line']
)

# --- Puntos esperados del equipo del QB ---
qbs['team_implied_total'] = (qbs['total_line'] / 2) - (qbs['team_spread'] / 2)

# --- NUEVAS FEATURES DEL QB (historial estable, sin leakage) ---

# 1. Yardas promedio del QB en últimos 8 partidos (más estable que 4)
qbs['qb_yards_avg_last8'] = (
    qbs.groupby('player_display_name')['passing_yards']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
)

# 2. Intentos promedio del QB en últimos 8 partidos
qbs['qb_attempts_avg_last8'] = (
    qbs.groupby('player_display_name')['attempts']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).mean())
)

# 3. YPA del QB en últimos 8 partidos
qbs['qb_ypa_last8'] = (
    qbs.groupby('player_display_name')['passing_yards']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum()) /
    qbs.groupby('player_display_name')['attempts']
    .transform(lambda x: x.shift(1).rolling(8, min_periods=3).sum())
)

# 4. Promedio de yardas de la temporada ANTERIOR completa (muy estable)
# Calculamos la media por jugador y temporada, y luego la desplazamos una temporada
season_avg = (
    qbs.groupby(['player_display_name', 'season'])['passing_yards']
    .mean()
    .reset_index()
    .rename(columns={'passing_yards': 'qb_yards_prev_season'})
)
season_avg['season'] = season_avg['season'] + 1  # esta media aplica a la temporada siguiente
qbs = qbs.merge(season_avg, on=['player_display_name', 'season'], how='left')

# 5. YPA de la temporada anterior completa
season_ypa = (
    qbs.groupby(['player_display_name', 'season'])
    .apply(lambda g: g['passing_yards'].sum() / max(g['attempts'].sum(), 1))
    .reset_index()
    .rename(columns={0: 'qb_ypa_prev_season'})
)
season_ypa['season'] = season_ypa['season'] + 1
qbs = qbs.merge(season_ypa, on=['player_display_name', 'season'], how='left')

# ============================================
# 3. TARGET: YPA (yardas por intento), no yardas totales
# ============================================
# Predecir YPA es más estable porque elimina la variabilidad del volumen de pases.
qbs['ypa'] = qbs['passing_yards'] / qbs['attempts']

feature_cols = [
    'team_pass_share_pre',
    'def_epa_pass_pre',
    'team_spread',
    'total_line',
    'team_implied_total',
    'week',
    'qb_yards_avg_last8',
    'qb_attempts_avg_last8',
    'qb_ypa_last8',
    'qb_yards_prev_season',
    'qb_ypa_prev_season',
]

target = 'ypa'

model_data = qbs.dropna(subset=feature_cols + [target]).copy()
model_data = model_data[model_data['attempts'] >= 10]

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

# Guardamos los intentos reales del test para convertir YPA → yardas
test_attempts = test['attempts'].values
test_yards_real = test['passing_yards'].values

print(f"Train: {len(train)} | Test: {len(test)}")

# ============================================
# 5. ENTRENAR MODELO (predice YPA)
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
# Predicción de YPA → convertir a yardas multiplicando por intentos reales
pred_ypa = model.predict(X_test)
pred_yards = pred_ypa * test_attempts  # yardas predichas

# Clip para evitar valores negativos absurdos
pred_yards = np.clip(pred_yards, 0, None)

mae_yards = mean_absolute_error(test_yards_real, pred_yards)
baseline_yards = mean_absolute_error(test_yards_real, [y_train.mean() * test_attempts.mean()] * len(test_yards_real))

print(f"\n=== RESULTADOS EN TEST (2024) ===")
print(f"MAE (yardas de pase): {mae_yards:.2f} yardas")
print(f"Baseline (media de train × intentos promedio): {baseline_yards:.2f} yardas")

# MAE del YPA directamente (más informativo del modelo)
mae_ypa = mean_absolute_error(y_test, pred_ypa)
print(f"MAE (YPA): {mae_ypa:.3f} yardas/intento")

ejemplo = test[['player_display_name', 'recent_team', 'opponent_team', 'passing_yards', 'attempts']].head(10).copy()
ejemplo['pred_yards'] = pred_yards[:10]
ejemplo['error'] = ejemplo['passing_yards'] - ejemplo['pred_yards']
print("\nEjemplo de predicciones:")
print(ejemplo.to_string(index=False))

print("\n=== IMPORTANCIA DE FEATURES ===")
for name, imp in zip(feature_cols, model.feature_importances_):
    print(f"{name}: {imp:.4f}")