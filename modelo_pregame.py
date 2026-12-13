import pandas as pd
import numpy as np
import nflreadpy as nfl
from sklearn.metrics import accuracy_score, mean_absolute_error
from xgboost import XGBClassifier, XGBRegressor

# ============================================
# 1. CARGAR SCHEDULES (incluye spread y total)
# ============================================
schedules = nfl.load_schedules([2021, 2022, 2023, 2024]).to_pandas()

# Filtrar solo partidos de temporada regular jugados
games = schedules[
    (schedules['game_type'] == 'REG') & 
    (schedules['home_score'].notna())
].copy()

print(f"Partidos cargados: {len(games)}")

# ============================================
# 2. CREAR FEATURES PRE-PARTIDO (sin leakage)
# ============================================
# Ordenar cronológicamente
games = games.sort_values('gameday').reset_index(drop=True)

# Inicializar columnas de fuerza acumulada
for col in ['home_win_pct_pre', 'away_win_pct_pre', 
            'home_pd_pre', 'away_pd_pre']:
    games[col] = np.nan

# Diccionarios para acumular stats por equipo
team_wins = {}
team_games = {}
team_pd = {}  # point differential acumulado

for idx, row in games.iterrows():
    home, away = row['home_team'], row['away_team']
    
    # --- Features: solo usan datos de partidos ANTERIORES ---
    games.at[idx, 'home_win_pct_pre'] = team_wins.get(home, 0) / max(team_games.get(home, 1), 1)
    games.at[idx, 'away_win_pct_pre'] = team_wins.get(away, 0) / max(team_games.get(away, 1), 1)
    games.at[idx, 'home_pd_pre'] = team_pd.get(home, 0) / max(team_games.get(home, 1), 1)
    games.at[idx, 'away_pd_pre'] = team_pd.get(away, 0) / max(team_games.get(away, 1), 1)
    
    # --- ACTUALIZAR acumulados DESPUÉS de registrar las features ---
    # (para que este partido no se "vea" a sí mismo)
    home_win = 1 if row['home_score'] > row['away_score'] else 0
    away_win = 1 - home_win
    
    team_wins[home] = team_wins.get(home, 0) + home_win
    team_wins[away] = team_wins.get(away, 0) + away_win
    team_games[home] = team_games.get(home, 0) + 1
    team_games[away] = team_games.get(away, 0) + 1
    
    home_diff = row['home_score'] - row['away_score']
    team_pd[home] = team_pd.get(home, 0) + home_diff
    team_pd[away] = team_pd.get(away, 0) - home_diff

# Features finales: diferencia de fuerza + spread (si existe)
games['win_pct_diff'] = games['home_win_pct_pre'] - games['away_win_pct_pre']
games['pd_diff'] = games['home_pd_pre'] - games['away_pd_pre']
games['spread_line'] = pd.to_numeric(games['spread_line'], errors='coerce')
games['total_line'] = pd.to_numeric(games['total_line'], errors='coerce')

# Target: victoria del local
games['home_win'] = (games['home_score'] > games['away_score']).astype(int)

# Eliminar filas sin features (primeros partidos de cada equipo)
games = games.dropna(subset=['win_pct_diff', 'pd_diff', 'spread_line'])

print(f"Partidos con features completas: {len(games)}")

# ============================================
# 3. SPLIT CRONOLÓGICO (entrenar pasado, probar futuro)
# ============================================
train = games[games['season'] < 2024]
test = games[games['season'] == 2024]

feature_cols = ['win_pct_diff', 'pd_diff', 'spread_line', 'total_line']

X_train, y_train = train[feature_cols], train['home_win']
X_test, y_test = test[feature_cols], test['home_win']

# Target de regresión: margen del local (home_score - away_score)
y_train_margin = train['home_score'] - train['away_score']
y_test_margin = test['home_score'] - test['away_score']

print(f"Train: {len(train)} partidos | Test: {len(test)} partidos")

# ============================================
# 4. ENTRENAR MODELOS
# ============================================
# Clasificador: probabilidad de victoria del local
clf = XGBClassifier(
    n_estimators=100, max_depth=3, learning_rate=0.05,
    eval_metric='logloss', random_state=42
)
clf.fit(X_train, y_train)

# Regresor: margen esperado
reg = XGBRegressor(
    n_estimators=100, max_depth=3, learning_rate=0.05,
    random_state=42
)
reg.fit(X_train, y_train_margin)

# ============================================
# 5. EVALUAR
# ============================================
pred_proba = clf.predict_proba(X_test)[:, 1]
pred_win = (pred_proba > 0.5).astype(int)

print("\n=== RESULTADOS EN TEST (2024) ===")
print(f"Accuracy (ganador): {accuracy_score(y_test, pred_win):.4f}")
print(f"MAE (margen de puntos): {mean_absolute_error(y_test_margin, reg.predict(X_test)):.2f}")

# Ejemplo: primeros 5 partidos de test
ejemplo = test[['home_team', 'away_team', 'home_score', 'away_score']].head(5).copy()
ejemplo['prob_local'] = clf.predict_proba(X_test.head(5))[:, 1]
ejemplo['margen_predicho'] = reg.predict(X_test.head(5))
print("\nEjemplo de predicciones:")
print(ejemplo.to_string(index=False))