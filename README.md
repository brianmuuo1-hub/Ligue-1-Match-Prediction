# Ligue 1 Match Prediction & Odds Comparison

A Poisson/Dixon-Coles match prediction model for Ligue 1 with Elo ratings, rolling form features, and value betting analysis. Built as a portfolio project for sports analytics roles.

---

## 🎯 Project Overview

This project builds a **match outcome probability model** for Ligue 1 (2021/22 – 2024/25) that:

- Predicts Home/Draw/Away probabilities using **Poisson regression + Dixon-Coles adjustment**
- Engineers features from **Elo ratings, 5-match rolling form, and rest days**
- Evaluates against **Bet365 closing odds** using Log Loss, Brier Score, and calibration
- Simulates **value betting** to test if the model finds market inefficiencies

**Key Result:** Model Log Loss = **0.973** vs Bookmaker = **0.960** — the closing line is marginally better (as expected in efficient markets), but the model finds **+5.9% ROI on value bets** (edge > 2%).

---

## 📊 Data

| Source | Seasons | Matches | Features |
|--------|---------|---------|----------|
| [football-data.co.uk](https://www.football-data.co.uk/france.php) | 2021/22 – 2024/25 | 1,372 | 30 engineered |

**Variables:** Date, Home/Away Team, FTHG/FTAG, FTR, Bet365 odds (B365H/D/A)

---

## ⚙️ Methodology

### 1. Feature Engineering (`features.py`)
- **Elo ratings** — initialized at 1500, K=20, HFA=100, updated match-by-match
- **Rolling 5-match form** — goals for, goals against, points (home/away specific)
- **Rest days** — days since last match for each team
- **Implied probabilities** — from Bet365 odds with overround removed

### 2. Model (`model.py`)
- **Poisson regression** (scikit-learn `PoissonRegressor`) for Home xG and Away xG
  - Features: `Elo_Diff`, `Form_GF_Diff`, `Form_GA_Diff`, `Form_Pts_Diff`, `Rest_Days_Home`, `Rest_Days_Away`
- **Dixon-Coles adjustment** — optimizes ρ (rho) via MLE to correct low-score dependence
  - Result: **ρ = -0.0567** (slight negative correlation for 0-0, 1-0, 0-1)
- **Probability extraction** — from joint Poisson/Dixon-Coles matrix

### 3. Evaluation
- **Time-based split:** Train on 21/22–23/24 (1,026 matches), Test on 24/25 (332 matches)
- **Metrics:** Log Loss, Brier Score, calibration bins (10 bins, min 5 samples)
- **Benchmark:** Bookmaker implied probabilities (overround removed)

### 4. Value Betting
- Bet when `Model_Prob - Book_Prob > threshold` (default 2%)
- Flat staking (1 unit per bet), P&L = `Odds - 1` if win, `-1` if lose
- Kelly fraction available in code (commented)

---

## 📈 Results (2024/25 Season)

| Metric | Model | Bookmaker |
|--------|-------|-----------|
| **Log Loss** | 0.9729 | 0.9601 |
| **Brier Score** | 0.1921 | 0.1892 |
| **Accuracy** | 44.3% | 46.1% |

| Value Betting (edge > 2%) | |
|---------------------------|--|
| **Bets** | 274 |
| **Wins** | 116 (42.3%) |
| **P&L** | +16.08 units |
| **ROI** | **+5.9%** |

### Calibration
- Model probabilities align well with observed frequencies in mid-range (30–70%)
- Sparse at extremes (<10%, >90%) — few predictions that confident
- No systematic over/under-confidence detected

---

## 🚀 Quick Start

### Install
```bash
cd Ligue-1-Match-Prediction
pip install -r requirements.txt
```

### Run Pipeline
```bash
# 1. Ingest data (downloads from football-data.co.uk)
python ingest.py

# 2. Engineer features
python features.py

# 3. Train model & evaluate
python model.py

# 4. Launch Streamlit app
streamlit run app/streamlit_app.py
```

### Outputs
- `data/processed/features.csv` — 1,358 matches × 30 features
- `data/processed/predictions.csv` — test set predictions with probabilities
- `data/processed/model_params.json` — coefficients, ρ, metrics

---

## 📁 Project Structure

```
Ligue-1-Match-Prediction/
├── ingest.py              # Download & standardize match data
├── features.py            # Elo, rolling form, rest days
├── model.py               # Poisson + Dixon-Coles, evaluation
├── app/
│   └── streamlit_app.py   # Interactive dashboard
├── data/
│   ├── raw/
│   │   └── ligue1_matches.csv
│   └── processed/
│       ├── features.csv
│       ├── predictions.csv
│       └── model_params.json
├── requirements.txt
└── README.md
```

---

## 🎨 Streamlit Dashboard

Four tabs for exploration:

1. **Match Predictor** — Select any fixture, see radar chart (model vs bookmaker), exact score heatmap, most likely scores
2. **Value Bets** — Filter by edge threshold, view P&L simulation with cumulative chart
3. **Model Analysis** — Calibration plots, coefficient table, prediction distributions
4. **Season Summary** — Team xG vs actual goals, accuracy tables

---

## ⚠️ Limitations & Honest Assessment

| Limitation | Impact |
|------------|--------|
| **Closing odds are efficient** | Model doesn't beat bookmaker on Log Loss/Brier — expected |
| **No xG shot data** | Uses goals only; xG from shots would improve xG prediction |
| **No lineups/injuries** | Major info gap vs bookmakers |
| **Single league** | Model not transferable without re-training |
| **Static ρ** | Dixon-Coles ρ fixed per season; could be dynamic |

**Bottom line:** This is a **methodology showcase**, not a betting system. The +5.9% ROI on value bets is interesting but based on 274 bets (high variance). The value for a hiring manager is the *rigorous process*: clean data pipeline, proper time-series split, calibration checks, honest reporting of negative results.

---

## 🔮 Future Work

- [ ] Integrate Understat xG shot data (2014+ seasons)
- [ ] Hierarchical Bayesian model for team strength
- [ ] Dynamic ρ estimation per match context
- [ ] Multi-league model with league strength parameters
- [ ] Live odds tracking for pre-match vs closing comparison

---

## 📚 References

- Dixon & Coles (1997) — "Modelling Association Football Scores and Inefficiencies in the Football Betting Market"
- Maher (1982) — "Modelling Association Football Scores"
- [football-data.co.uk](https://www.football-data.co.uk/) — Free historical odds & results
- [Pinnacle Betting Resources](https://www.pinnacle.com/en/betting-articles/) — Market efficiency concepts

---

## 👤 Author

**Brian Muuo** — Data Science & Analytics, USIU Year 2  
GitHub: [@brianmuuo1-hub](https://github.com/brianmuuo1-hub)  
Target: Premier League club performance analysis role

---

*Part of a sports analytics portfolio alongside [EPL 2015-16 Scouting Engine](https://github.com/brianmuuo1-hub/EPL-2015-16-Scouting) and [La Liga Tactical Analysis](https://github.com/brianmuuo1-hub/La-Liga-Tactical-Analysis).*