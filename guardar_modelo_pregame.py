import pandas as pd
import numpy as np
import nflreadpy as nfl
import joblib
import os
from xgboost import XGBClassifier, XGBRegressor

# ============================================
# CONFIGURACIÓN (Actualizado a 2026)
# ============================================
SEASONS = [2022, 2023, 2024, 2025, 2026]
OUTPUT_DIR = "modelos"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Cargando datos...")
schedules = nfl.load_schedules(SEASONS).to_pandas()

games = schedules[(schedules['game_type'] == 'REG') & (schedules['home_score'].notna())].copy()
games = games.sort_values('gameday').reset_index(drop=True)

for col in ['home_win_pct_pre', 'away_win_pct_pre', 'home_pd_pre', 'away_pd_pre']:
    games[col] = np.nan

team_wins, team_games, team_pd = {}, {}, {}

for idx, row in games.iterrows():
    home, away = row['home_team'], row['away_team']
    games.at[idx, 'home_win_pct_pre'] = team_wins.get(home, 0) / max(team_games.get(home, 1), 1)
    games.at[idx, 'away_win_pct_pre'] = team_wins.get(away, 0) / max(team_games.get(away, 1), 1)
    games.at[idx, 'home_pd_pre'] = team_pd.get(home, 0) / max(team_games.get(home, 1), 1)
    games.at[idx, 'away_pd_pre'] = team_pd.get(away, 0) / max(team_games.get(away, 1), 1)
    
    home_win = 1 if row['home_score'] > row['away_score'] else 0
    team_wins[home] = team_wins.get(home, 0) + home_win
    team_wins[away] = team_wins.get(away, 0) + (1 - home_win)
    team_games[home] = team_games.get(home, 0) + 1
    team_games[away] = team_games.get(away, 0) + 1
    home_diff = row['home_score'] - row['away_score']
    team_pd[home] = team_pd.get(home, 0) + home_diff
    team_pd[away] = team_pd.get(away, 0) - home_diff

games['win_pct_diff'] = games['home_win_pct_pre'] - games['away_win_pct_pre']
games['pd_diff'] = games['home_pd_pre'] - games['away_pd_pre']
games['spread_line'] = pd.to_numeric(games['spread_line'], errors='coerce')
games['total_line'] = pd.to_numeric(games['total_line'], errors='coerce')
games['home_win'] = (games['home_score'] > games['away_score']).astype(int)

feature_cols = ['win_pct_diff', 'pd_diff', 'spread_line', 'total_line']
games = games.dropna(subset=feature_cols)

train = games[games['season'] < 2026]
print(f"Train: {len(train)} partidos")

clf = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, eval_metric='logloss', random_state=42)
clf.fit(train[feature_cols], train['home_win'])

reg = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
reg.fit(train[feature_cols], train['home_score'] - train['away_score'])

joblib.dump({'clf': clf, 'reg': reg, 'features': feature_cols}, f'{OUTPUT_DIR}/modelo_pregame.pkl')
print(f"Modelo pre-partido guardado en {OUTPUT_DIR}/modelo_pregame.pkl")