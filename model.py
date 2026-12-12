import pandas as pd
import numpy as np
import os
import math
from scipy.optimize import minimize
from scipy.stats import poisson

# Load processed features
features_path = "C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/processed/features.csv"
df = pd.read_csv(features_path, encoding='utf-8-sig')

# ============================================
# TIME-BASED SPLIT: Train on 2021-2024, Test on 2024/25
# ============================================
train_seasons = [2122, 2223, 2324]
test_season = 2425

train = df[df['Season'].isin(train_seasons)].copy().reset_index(drop=True)
test = df[df['Season'] == test_season].copy().reset_index(drop=True)

print(f"Train: {len(train)} matches ({train['Season'].unique()})")
print(f"Test: {len(test)} matches ({test['Season'].unique()})")

# ============================================
# POISSON MODEL: Predict expected goals using Elo + form
# ============================================
# Simple approach: regress HomeGoals and AwayGoals on Elo_Diff and form diffs
from sklearn.linear_model import LinearRegression, PoissonRegressor

# Features for goal prediction
feature_cols = ['Elo_Diff', 'Roll_GF_Diff', 'Roll_GA_Diff', 'Roll_Pts_Diff', 'RestDays_Diff']

X_train = train[feature_cols].values
y_home_train = train['HomeGoals'].values
y_away_train = train['AwayGoals'].values

X_test = test[feature_cols].values
y_home_test = test['HomeGoals'].values
y_away_test = test['AwayGoals'].values

# Poisson regression for goals
home_model = PoissonRegressor(alpha=0.1, max_iter=1000)
away_model = PoissonRegressor(alpha=0.1, max_iter=1000)

home_model.fit(X_train, y_home_train)
away_model.fit(X_train, y_away_train)

# Predict expected goals
train['xG_Home'] = home_model.predict(X_train)
train['xG_Away'] = away_model.predict(X_train)
test['xG_Home'] = home_model.predict(X_test)
test['xG_Away'] = away_model.predict(X_test)

print(f"\nTrain avg xG: Home={train['xG_Home'].mean():.3f}, Away={train['xG_Away'].mean():.3f}")
print(f"Test avg xG: Home={test['xG_Home'].mean():.3f}, Away={test['xG_Away'].mean():.3f}")
print(f"Train actual: Home={train['HomeGoals'].mean():.3f}, Away={train['AwayGoals'].mean():.3f}")
print(f"Test actual: Home={test['HomeGoals'].mean():.3f}, Away={test['AwayGoals'].mean():.3f}")

# ============================================
# DIXON-COLES ADJUSTMENT
# ============================================
def dixon_coles_loglike(params, home_goals, away_goals, home_xg, away_xg):
    """Dixon-Coles log-likelihood with rho parameter for low-scoring correction."""
    rho = params[0]
    # tau function for Dixon-Coles
    def tau(h, a, xg_h, xg_a, rho):
        if h == 0 and a == 0:
            return 1 - rho * xg_h * xg_a
        elif h == 1 and a == 0:
            return 1 + rho * xg_a
        elif h == 0 and a == 1:
            return 1 + rho * xg_h
        elif h == 1 and a == 1:
            return 1 - rho
        else:
            return 1

    ll = 0
    for hg, ag, xgh, xga in zip(home_goals, away_goals, home_xg, away_xg):
        t = tau(hg, ag, xgh, xga, rho)
        if t <= 0:
            return 1e10
        poisson_ll = hg * np.log(xgh) - xgh + ag * np.log(xga) - xga - \
                     np.log(math.factorial(hg)) - np.log(math.factorial(ag))
        ll += np.log(t) + poisson_ll
    return -ll

# Fit rho on training data
result = minimize(dixon_coles_loglike, [0.0], args=(
    train['HomeGoals'].values, train['AwayGoals'].values,
    train['xG_Home'].values, train['xG_Away'].values
), bounds=[(-0.5, 0.5)], method='L-BFGS-B')

rho = result.x[0]
print(f"\nDixon-Coles rho parameter: {rho:.4f}")

# ============================================
# PREDICT MATCH PROBABILITIES (Home/Draw/Away)
# ============================================
def predict_probs(xg_h, xg_a, rho=0, max_goals=10):
    """Compute H/D/A probabilities from Poisson/Dixon-Coles."""
    # Probability matrix
    p_matrix = np.zeros((max_goals+1, max_goals+1))
    for i in range(max_goals+1):
        for j in range(max_goals+1):
            p_matrix[i, j] = poisson.pmf(i, xg_h) * poisson.pmf(j, xg_a)

    # Apply Dixon-Coles adjustment for low scores
    if rho != 0:
        if max_goals >= 1:
            p_matrix[0, 0] *= (1 - rho * xg_h * xg_a)
            p_matrix[1, 0] *= (1 + rho * xg_a)
            p_matrix[0, 1] *= (1 + rho * xg_h)
            p_matrix[1, 1] *= (1 - rho)
        # Renormalize
        p_matrix = p_matrix / p_matrix.sum()

    p_home = np.sum(np.tril(p_matrix, -1))
    p_draw = np.sum(np.diag(p_matrix))
    p_away = np.sum(np.triu(p_matrix, 1))

    return p_home, p_draw, p_away

# Predict on test set
probs = []
for _, row in test.iterrows():
    p_h, p_d, p_a = predict_probs(row['xG_Home'], row['xG_Away'], rho)
    probs.append([p_h, p_d, p_a])

test[['Pred_Home', 'Pred_Draw', 'Pred_Away']] = probs

# ============================================
# EVALUATION: Log Loss and Brier Score vs Bookmaker
# ============================================
from sklearn.metrics import log_loss, brier_score_loss

# True labels (0=Home, 1=Draw, 2=Away)
y_true = test['Result'].values

# Model predictions
y_pred_model = test[['Pred_Home', 'Pred_Draw', 'Pred_Away']].values

# Bookmaker predictions
y_pred_book = test[['Book_Home', 'Book_Draw', 'Book_Away']].values

# Log Loss
ll_model = log_loss(y_true, y_pred_model, labels=[0, 1, 2])
ll_book = log_loss(y_true, y_pred_book, labels=[0, 1, 2])

print(f"\n=== MODEL EVALUATION (Test Season 24/25) ===")
print(f"Model Log Loss: {ll_model:.4f}")
print(f"Bookmaker Log Loss: {ll_book:.4f}")
print(f"Difference (Model - Book): {ll_model - ll_book:.4f} {'(Model BETTER)' if ll_model < ll_book else '(Book BETTER)'}")

# Brier Score (per outcome)
brier_model = np.mean((y_pred_model - np.eye(3)[y_true]) ** 2)
brier_book = np.mean((y_pred_book - np.eye(3)[y_true]) ** 2)
print(f"\nModel Brier Score: {brier_model:.4f}")
print(f"Bookmaker Brier Score: {brier_book:.4f}")

# Per-class Brier
for i, label in enumerate(['Home', 'Draw', 'Away']):
    bm = brier_score_loss(y_true == i, y_pred_model[:, i])
    bb = brier_score_loss(y_true == i, y_pred_book[:, i])
    print(f"  {label}: Model={bm:.4f}, Book={bb:.4f}")

# ============================================
# CALIBRATION CHECK
# ============================================
print(f"\n=== CALIBRATION CHECK ===")
for label_idx, label_name in enumerate(['Home', 'Draw', 'Away']):
    preds = test[f'Pred_{label_name}'].values
    actuals = (y_true == label_idx).astype(int)

    # Bin predictions
    bins = np.linspace(0, 1, 11)
    bin_centers = (bins[:-1] + bins[1:]) / 2

    print(f"\n{label_name} calibration:")
    for i in range(len(bins)-1):
        mask = (preds >= bins[i]) & (preds < bins[i+1])
        if mask.sum() > 0:
            avg_pred = preds[mask].mean()
            avg_actual = actuals[mask].mean()
            count = mask.sum()
            print(f"  [{bins[i]:.1f}-{bins[i+1]:.1f}]: Pred={avg_pred:.3f}, Actual={avg_actual:.3f}, N={count}")

# ============================================
# VALUE BETTING: Find where model > bookmaker
# ============================================
test['Value_Home'] = test['Pred_Home'] - test['Book_Home']
test['Value_Draw'] = test['Pred_Draw'] - test['Book_Draw']
test['Value_Away'] = test['Pred_Away'] - test['Book_Away']

# Kelly criterion (simplified: bet if edge > 2%)
threshold = 0.02
value_bets = []

for _, row in test.iterrows():
    for outcome, pred_col, book_col, val_col in [
        ('Home', 'Pred_Home', 'Book_Home', 'Value_Home'),
        ('Draw', 'Pred_Draw', 'Book_Draw', 'Value_Draw'),
        ('Away', 'Pred_Away', 'Book_Away', 'Value_Away')
    ]:
        if row[val_col] > threshold:
            value_bets.append({
                'Date': row['Date'],
                'HomeTeam': row['HomeTeam'],
                'AwayTeam': row['AwayTeam'],
                'Outcome': outcome,
                'Model_Prob': row[pred_col],
                'Book_Prob': row[book_col],
                'Edge': row[val_col],
                'Odds': row[f'B365{outcome[0]}'] if f'B365{outcome[0]}' in row else np.nan
            })

value_df = pd.DataFrame(value_bets)
print(f"\n=== VALUE BETS (edge > {threshold*100}%) ===")
print(f"Found {len(value_df)} value bets")

if len(value_df) > 0:
    # Simulate P&L
    value_df['Win'] = 0
    for i, row in value_df.iterrows():
        actual_result = test[(test['Date']==row['Date']) & (test['HomeTeam']==row['HomeTeam'])]['Result'].values
        if len(actual_result) > 0:
            outcome_map = {'Home': 0, 'Draw': 1, 'Away': 2}
            if actual_result[0] == outcome_map[row['Outcome']]:
                value_df.at[i, 'Win'] = 1

    value_df['PnL'] = value_df.apply(lambda r: r['Odds'] - 1 if r['Win'] == 1 else -1, axis=1)
    total_pnl = value_df['PnL'].sum()
    roi = total_pnl / len(value_df) * 100
    print(f"Total bets: {len(value_df)}")
    print(f"Wins: {value_df['Win'].sum()}")
    print(f"Total P&L: {total_pnl:.2f} units")
    print(f"ROI: {roi:.1f}%")

# Save predictions for Streamlit app
output_path = "C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/processed/predictions.csv"
test.to_csv(output_path, index=False, encoding='utf-8-sig')
print(f"\nSaved predictions to {output_path}")

# Save model params
import json
model_params = {
    'rho': float(rho),
    'home_model_coef': home_model.coef_.tolist(),
    'home_model_intercept': float(home_model.intercept_),
    'away_model_coef': away_model.coef_.tolist(),
    'away_model_intercept': float(away_model.intercept_),
    'feature_cols': feature_cols,
    'train_log_loss': float(ll_model),
    'book_log_loss': float(ll_book),
    'train_brier': float(brier_model),
    'book_brier': float(brier_book),
}
with open("C:/Users/User/Downloads/Ligue-1-Match-Prediction/data/processed/model_params.json", 'w') as f:
    json.dump(model_params, f, indent=2)

print("Model training complete!")
