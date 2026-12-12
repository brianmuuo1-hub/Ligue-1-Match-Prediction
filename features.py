import pandas as pd
import numpy as np
import os

# Load raw data
raw_path = "C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/raw/ligue1_matches.csv"
df = pd.read_csv(raw_path, encoding='utf-8-sig')

# Standardize date
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True, errors='coerce')
df = df.sort_values('Date').reset_index(drop=True)

# Standardize team names - football-data.co.uk uses consistent names, but clean up
team_map = {
    'Paris SG': 'PSG',
    'Paris Saint Germain': 'PSG',
    'St Etienne': 'Saint-Etienne',
    'St Etienne': 'Saint-Etienne',
    'Nimes': 'Nîmes',
    'Troyes': 'Troyes',
    'Angers': 'Angers',
    'Bordeaux': 'Bordeaux',
    'Clermont': 'Clermont',
    'Lorient': 'Lorient',
    'Reims': 'Reims',
    'Strasbourg': 'Strasbourg',
    'Toulouse': 'Toulouse',
    'Ajaccio': 'Ajaccio',
    'Auxerre': 'Auxerre',
    'Brest': 'Brest',
    'Le Havre': 'Le Havre',
    'Metz': 'Metz',
    'Montpellier': 'Montpellier',
    'Nantes': 'Nantes',
    'Nice': 'Nice',
    'Lens': 'Lens',
    'Lille': 'Lille',
    'Lyon': 'Lyon',
    'Marseille': 'Marseille',
    'Monaco': 'Monaco',
    'Rennes': 'Rennes',
    'Reims': 'Reims',
}

# Apply mapping
df['HomeTeam'] = df['HomeTeam'].map(team_map).fillna(df['HomeTeam'])
df['AwayTeam'] = df['AwayTeam'].map(team_map).fillna(df['AwayTeam'])

# Get all unique teams
all_teams = pd.unique(df[['HomeTeam', 'AwayTeam']].values.ravel('K'))

# ============================================
# ELO RATINGS (with home advantage)
# ============================================
def update_elo(elo_home, elo_away, home_goals, away_goals, k=20, hfa=100):
    """Update Elo ratings after a match."""
    # Expected scores with home field advantage
    elo_diff = (elo_home + hfa) - elo_away
    exp_home = 1 / (1 + 10 ** (-elo_diff / 400))
    exp_away = 1 - exp_home

    # Actual results
    if home_goals > away_goals:
        actual_home, actual_away = 1.0, 0.0
    elif home_goals < away_goals:
        actual_home, actual_away = 0.0, 1.0
    else:
        actual_home, actual_away = 0.5, 0.5

    # Update
    new_elo_home = elo_home + k * (actual_home - exp_home)
    new_elo_away = elo_away + k * (actual_away - exp_away)

    return new_elo_home, new_elo_away, exp_home, exp_away, actual_home, actual_away

# Initialize Elo ratings
elo_ratings = {team: 1500.0 for team in all_teams}
hfa = 100  # Home field advantage
k = 20

elo_history = []

for _, row in df.iterrows():
    home = row['HomeTeam']
    away = row['AwayTeam']
    hg = row['FTHG']
    ag = row['FTAG']

    elo_home = elo_ratings[home]
    elo_away = elo_ratings[away]

    new_elo_home, new_elo_away, exp_home, exp_away, actual_home, actual_away = update_elo(
        elo_home, elo_away, hg, ag, k=k, hfa=hfa
    )

    elo_history.append({
        'Date': row['Date'],
        'HomeTeam': home,
        'AwayTeam': away,
        'HomeElo_pre': elo_home,
        'AwayElo_pre': elo_away,
        'HomeElo_post': new_elo_home,
        'AwayElo_post': new_elo_away,
        'ExpHomeWin': exp_home,
        'FTHG': hg,
        'FTAG': ag,
        'FTR': row['FTR']
    })

    elo_ratings[home] = new_elo_home
    elo_ratings[away] = new_elo_away

elo_df = pd.DataFrame(elo_history)

# ============================================
# ROLLING FORM FEATURES (last 5 matches)
# ============================================
# For each team, compute rolling average of goals for/against
form_window = 5

team_form = {}

for team in all_teams:
    # Get all matches for this team
    team_matches = df[(df['HomeTeam'] == team) | (df['AwayTeam'] == team)].copy()
    team_matches = team_matches.sort_values('Date')

    # Compute goals for/against per match
    gf = []
    ga = []
    points = []

    for _, m in team_matches.iterrows():
        if m['HomeTeam'] == team:
            gf.append(m['FTHG'])
            ga.append(m['FTAG'])
            if m['FTR'] == 'H':
                points.append(3)
            elif m['FTR'] == 'D':
                points.append(1)
            else:
                points.append(0)
        else:
            gf.append(m['FTAG'])
            ga.append(m['FTHG'])
            if m['FTR'] == 'A':
                points.append(3)
            elif m['FTR'] == 'D':
                points.append(1)
            else:
                points.append(0)

    team_form[team] = {
        'dates': team_matches['Date'].values,
        'gf': np.array(gf),
        'ga': np.array(ga),
        'points': np.array(points)
    }

# Compute rolling averages for each match in main df
def get_rolling_avg(team, match_date, window=5):
    tf = team_form.get(team)
    if tf is None:
        return np.nan, np.nan, np.nan
    mask = tf['dates'] < match_date
    if not mask.any():
        return np.nan, np.nan, np.nan
    recent_gf = tf['gf'][mask][-window:]
    recent_ga = tf['ga'][mask][-window:]
    recent_pts = tf['points'][mask][-window:]
    return recent_gf.mean(), recent_ga.mean(), recent_pts.mean()

rolling_features = []
for _, row in df.iterrows():
    h_gf, h_ga, h_pts = get_rolling_avg(row['HomeTeam'], row['Date'], form_window)
    a_gf, a_ga, a_pts = get_rolling_avg(row['AwayTeam'], row['Date'], form_window)
    rolling_features.append({
        'Home_Roll_GF': h_gf,
        'Home_Roll_GA': h_ga,
        'Home_Roll_Pts': h_pts,
        'Away_Roll_GF': a_gf,
        'Away_Roll_GA': a_ga,
        'Away_Roll_Pts': a_pts,
    })

rolling_df = pd.DataFrame(rolling_features)

# ============================================
# REST DAYS
# ============================================
# Compute days since last match for each team
def get_rest_days(team, match_date):
    tf = team_form.get(team)
    if tf is None:
        return np.nan
    mask = tf['dates'] < match_date
    if not mask.any():
        return np.nan
    last_match = tf['dates'][mask][-1]
    return (match_date - pd.Timestamp(last_match)).days

rest_features = []
for _, row in df.iterrows():
    h_rest = get_rest_days(row['HomeTeam'], row['Date'])
    a_rest = get_rest_days(row['AwayTeam'], row['Date'])
    rest_features.append({
        'Home_RestDays': h_rest,
        'Away_RestDays': a_rest,
    })

rest_df = pd.DataFrame(rest_features)

# ============================================
# ODDS FEATURES (closing odds from Bet365)
# ============================================
odds_cols = ['B365H', 'B365D', 'B365A']
# Clean odds - replace 0 with NaN
for col in odds_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Implied probabilities
if all(c in df.columns for c in odds_cols):
    df['Imp_Home'] = 1 / df['B365H']
    df['Imp_Draw'] = 1 / df['B365D']
    df['Imp_Away'] = 1 / df['B365A']
    df['Overround'] = df['Imp_Home'] + df['Imp_Draw'] + df['Imp_Away']
    # Normalize to get bookmaker probabilities
    df['Book_Home'] = df['Imp_Home'] / df['Overround']
    df['Book_Draw'] = df['Imp_Draw'] / df['Overround']
    df['Book_Away'] = df['Imp_Away'] / df['Overround']

# ============================================
# COMBINE ALL FEATURES
# ============================================
feature_df = pd.concat([
    df[['Date', 'Season', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'FTR']],
    elo_df[['HomeElo_pre', 'AwayElo_pre', 'ExpHomeWin']],
    rolling_df,
    rest_df,
    df[['B365H', 'B365D', 'B365A', 'Book_Home', 'Book_Draw', 'Book_Away']]
], axis=1)

# Create target variables
feature_df['HomeGoals'] = feature_df['FTHG']
feature_df['AwayGoals'] = feature_df['FTAG']
feature_df['Result'] = feature_df['FTR'].map({'H': 0, 'D': 1, 'A': 2})  # 0=Home, 1=Draw, 2=Away

# Elo difference feature
feature_df['Elo_Diff'] = feature_df['HomeElo_pre'] - feature_df['AwayElo_pre']

# Rolling form differences
feature_df['Roll_GF_Diff'] = feature_df['Home_Roll_GF'] - feature_df['Away_Roll_GF']
feature_df['Roll_GA_Diff'] = feature_df['Home_Roll_GA'] - feature_df['Away_Roll_GA']
feature_df['Roll_Pts_Diff'] = feature_df['Home_Roll_Pts'] - feature_df['Away_Roll_Pts']

# Rest days difference
feature_df['RestDays_Diff'] = feature_df['Home_RestDays'] - feature_df['Away_RestDays']

# Drop rows with NaN in key features (first few matches of each team/season)
key_features = ['HomeElo_pre', 'AwayElo_pre', 'Home_Roll_GF', 'Away_Roll_GF',
                'Home_Roll_GA', 'Away_Roll_GA', 'Home_Roll_Pts', 'Away_Roll_Pts']
feature_df = feature_df.dropna(subset=key_features).reset_index(drop=True)

# Save processed data
output_path = "C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/processed/features.csv"
feature_df.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"Saved processed features to {output_path} ({len(feature_df)} matches)")
print(f"Features: {list(feature_df.columns)}")
print(f"\nDate range: {feature_df['Date'].min()} to {feature_df['Date'].max()}")
print(f"Seasons: {feature_df['Season'].unique()}")
