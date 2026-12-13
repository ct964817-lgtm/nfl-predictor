import numpy as np
import nflreadpy as nfl
from nfeloml import WinProbabilityModel

# 1. Cargar el modelo pre-entrenado de Win Probability
model = WinProbabilityModel()

# 2. Cargar datos de jugadas (play-by-play) con nflreadpy
#    Ajusta la temporada según lo que necesites (ej. [2023] o [2022, 2023])
pbp_polars = nfl.load_pbp([2023])

# 3. Convertir a pandas DataFrame (nfeloml requiere entrada de pandas)
plays = pbp_polars.to_pandas()

# 4. Calcular las columnas derivadas que el modelo necesita
#    (estas no vienen directamente en el play-by-play de nflverse)

# 4a. 'home': 1 si el equipo en posesión es el local, 0 si es visitante
plays['home'] = (plays['posteam'] == plays['home_team']).astype(int)

# 4b. 'Diff_Time_Ratio': diferencia de puntos ajustada por tiempo
#     elapsed_share = (3600 - segundos_restantes) / 3600
plays['elapsed_share'] = (3600 - plays['game_seconds_remaining']) / 3600
plays['Diff_Time_Ratio'] = plays['score_differential'] / np.exp(-4 * plays['elapsed_share'])

# 4c. 'receive_2h_ko': indica si el equipo en posesión recibirá la patada inicial del 2do tiempo
plays['receive_2h_ko'] = 0
if 'home_opening_kickoff' in plays.columns:
    # Primera mitad, el local abrió recibiendo, el visitante tiene la posesión
    mask1 = (plays['qtr'] <= 2) & (plays['home_opening_kickoff'] == 1) & (plays['posteam'] == plays['away_team'])
    # Primera mitad, el visitante abrió recibiendo, el local tiene la posesión
    mask2 = (plays['qtr'] <= 2) & (plays['home_opening_kickoff'] == 0) & (plays['posteam'] == plays['home_team'])
    plays.loc[mask1 | mask2, 'receive_2h_ko'] = 1
else:
    print("ADVERTENCIA: no existe 'home_opening_kickoff'; 'receive_2h_ko' quedará en 0 y la predicción será menos precisa.")

# 5. Generar predicciones
enriched = model.predict_df(plays)

# 6. Ver resultados con el equipo al que corresponde la probabilidad
print(enriched[['desc', 'posteam', 'win_probability']].head(10))