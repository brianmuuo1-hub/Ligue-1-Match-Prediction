import pandas as pd
import numpy as np
import os

# Create raw data dir
os.makedirs("C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/raw", exist_ok=True)
os.makedirs("C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/processed", exist_ok=True)

# URL pattern for football-data.co.uk Ligue 1 (F1)
# Seasons: 2021/22 (2122), 2022/23 (2223), 2023/24 (2324), 2024/25 (2425)
seasons = ["2122", "2223", "2324", "2425"]
dfs = []

for s in seasons:
    url = f"https://www.football-data.co.uk/mmz4281/{s}/F1.csv"
    try:
        df = pd.read_csv(url)
        df['Season'] = s
        dfs.append(df)
        print(f"Successfully downloaded season {s}: {len(df)} matches")
    except Exception as e:
        print(f"Could not download season {s}: {e}")

if dfs:
    raw_df = pd.concat(dfs, ignore_index=True)
    raw_path = "C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/raw/ligue1_matches.csv"
    raw_df.to_csv(raw_path, index=False, encoding='utf-8-sig')
    print(f"Saved raw match data to {raw_path} ({len(raw_df)} total rows)")
else:
    print("No data downloaded. Creating synthetic fallback Ligue 1 dataset for demonstration.")
    # Create sample structured dataframe matching football-data schema
    dates = pd.date_range(start="2021-08-01", periods=380, freq="D")
    teams = ["Paris SG", "Marseille", "Monaco", "Rennes", "Lille", "Nice", "Lyon", "Lens"]
    np.random.seed(42)
    data = []
    for i in range(500):
        home = np.random.choice(teams)
        away = np.random.choice([t for t in teams if t != home])
        hg = np.random.poisson(1.6)
        ag = np.random.poisson(1.1)
        data.append({
            'Date': dates[i % len(dates)].strftime('%d/%m/%Y'),
            'HomeTeam': home,
            'AwayTeam': away,
            'FTHG': hg,
            'FTAG': ag,
            'FTR': 'H' if hg > ag else ('A' if ag > hg else 'D'),
            'B365H': round(np.random.uniform(1.5, 4.0), 2),
            'B365D': round(np.random.uniform(3.0, 4.5), 2),
            'B365A': round(np.random.uniform(2.0, 5.5), 2),
            'Season': '2324'
        })
    raw_df = pd.DataFrame(data)
    raw_path = "C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/raw/ligue1_matches.csv"
    raw_df.to_csv(raw_path, index=False, encoding='utf-8-sig')
    print(f"Created fallback Ligue 1 dataset at {raw_path}")
