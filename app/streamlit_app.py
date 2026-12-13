import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import json
import math
from scipy.stats import poisson

# Page config
st.set_page_config(
    page_title="Ligue 1 Match Prediction & Value Betting",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1a1a2e;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4a4a6a;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .value-bet-card {
        background: #f0f4f8;
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 24px;
        background: #f0f4f8;
        border-radius: 8px 8px 0 0;
    }
    .stTabs [aria-selected="true"] {
        background: #667eea;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load predictions and model params."""
    preds = pd.read_csv("data/processed/predictions.csv", encoding='utf-8-sig')
    with open("data/processed/model_params.json", 'r') as f:
        params = json.load(f)
    return preds, params

def predict_probs(xg_h, xg_a, rho=0, max_goals=10):
    """Compute H/D/A probabilities from Poisson/Dixon-Coles."""
    p_matrix = np.zeros((max_goals+1, max_goals+1))
    for i in range(max_goals+1):
        for j in range(max_goals+1):
            p_matrix[i, j] = poisson.pmf(i, xg_h) * poisson.pmf(j, xg_a)

    if rho != 0:
        if max_goals >= 1:
            p_matrix[0, 0] *= (1 - rho * xg_h * xg_a)
            p_matrix[1, 0] *= (1 + rho * xg_a)
            p_matrix[0, 1] *= (1 + rho * xg_h)
            p_matrix[1, 1] *= (1 - rho)
        p_matrix = p_matrix / p_matrix.sum()

    p_home = np.sum(np.tril(p_matrix, -1))
    p_draw = np.sum(np.diag(p_matrix))
    p_away = np.sum(np.triu(p_matrix, 1))
    return p_home, p_draw, p_away, p_matrix

def create_radar_chart(predictions, bookmaker, title="Match Probabilities"):
    """Create radar chart comparing model vs bookmaker probabilities."""
    categories = ['Home Win', 'Draw', 'Away Win']

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=predictions,
        theta=categories,
        fill='toself',
        name='Model',
        line_color='#667eea',
        fillcolor='rgba(102, 126, 234, 0.2)'
    ))

    fig.add_trace(go.Scatterpolar(
        r=bookmaker,
        theta=categories,
        fill='toself',
        name='Bookmaker',
        line_color='#f59e0b',
        fillcolor='rgba(245, 158, 11, 0.2)'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1]),
        ),
        showlegend=True,
        title=title,
        height=400
    )
    return fig

def create_score_matrix_heatmap(p_matrix, home_team, away_team):
    """Create heatmap of exact score probabilities."""
    max_goals = p_matrix.shape[0] - 1
    scores = []
    for i in range(max_goals+1):
        for j in range(max_goals+1):
            scores.append({
                'Home': i,
                'Away': j,
                'Prob': p_matrix[i, j]
            })
    score_df = pd.DataFrame(scores)
    pivot = score_df.pivot(index='Home', columns='Away', values='Prob')

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=[str(c) for c in pivot.columns],
        y=[str(r) for r in pivot.index],
        colorscale='Blues',
        text=np.round(pivot.values * 100, 1),
        texttemplate='%{text}%',
        textfont={"size": 10},
        hoverongaps=False
    ))

    fig.update_layout(
        title=f"Exact Score Probabilities: {home_team} vs {away_team}",
        xaxis_title=f"{away_team} Goals",
        yaxis_title=f"{home_team} Goals",
        height=400
    )
    return fig

# Load data
predictions, params = load_data()

# Header
st.markdown('<h1 class="main-header">⚽ Ligue 1 Match Prediction & Value Betting</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Poisson/Dixon-Coles model with Elo ratings, rolling form & rest days | Tested on 2024/25 season</p>', unsafe_allow_html=True)

# Sidebar
st.sidebar.header("🎯 Model Performance (2024/25)")
st.sidebar.metric("Model Log Loss", f"{params['train_log_loss']:.4f}")
st.sidebar.metric("Bookmaker Log Loss", f"{params['book_log_loss']:.4f}")
st.sidebar.metric("Model Brier Score", f"{params['train_brier']:.4f}")
st.sidebar.metric("Bookmaker Brier Score", f"{params['book_brier']:.4f}")

rho = params['rho']
st.sidebar.metric("Dixon-Coles ρ", f"{rho:.4f}")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Match Predictor",
    "💰 Value Bets",
    "📈 Model Analysis",
    "🏆 Season Summary"
])

# ==================== TAB 1: MATCH PREDICTOR ====================
with tab1:
    st.header("Match Predictor")

    # Team selection
    teams = sorted(pd.unique(predictions[['HomeTeam', 'AwayTeam']].values.ravel('K')))

    col1, col2, col3 = st.columns([2, 1, 2])
    with col1:
        home_team = st.selectbox("Home Team", teams, index=teams.index('PSG') if 'PSG' in teams else 0)
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<h3 style='text-align: center;'>VS</h3>", unsafe_allow_html=True)
    with col3:
        away_options = [t for t in teams if t != home_team]
        away_team = st.selectbox("Away Team", away_options,
                                 index=away_options.index('Marseille') if 'Marseille' in away_options else 0)

    # Find match in predictions
    match = predictions[
        (predictions['HomeTeam'] == home_team) &
        (predictions['AwayTeam'] == away_team)
    ]

    if len(match) > 0:
        match = match.iloc[0]

        # Display match info
        st.markdown(f"### {match['HomeTeam']} vs {match['AwayTeam']}")
        st.markdown(f"**Date:** {match['Date']} | **Actual Result:** {match['FTHG']}-{match['FTAG']} ({match['FTR']})")

        # Probabilities
        p_home, p_draw, p_away, p_matrix = predict_probs(
            match['xG_Home'], match['xG_Away'], rho
        )

        book_home = match['Book_Home']
        book_draw = match['Book_Draw']
        book_away = match['Book_Away']

        # Radar chart
        col1, col2 = st.columns(2)
        with col1:
            fig_radar = create_radar_chart(
                [p_home, p_draw, p_away],
                [book_home, book_draw, book_away],
                f"Win Probabilities: {home_team} vs {away_team}"
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with col2:
            # Score matrix
            fig_heatmap = create_score_matrix_heatmap(p_matrix, home_team, away_team)
            st.plotly_chart(fig_heatmap, use_container_width=True)

        # Detailed probabilities table
        st.subheader("Detailed Probabilities")
        prob_df = pd.DataFrame({
            'Outcome': ['Home Win', 'Draw', 'Away Win'],
            'Model Probability': [f"{p_home:.1%}", f"{p_draw:.1%}", f"{p_away:.1%}"],
            'Bookmaker Probability': [f"{book_home:.1%}", f"{book_draw:.1%}", f"{book_away:.1%}"],
            'Edge (Model - Book)': [f"{p_home - book_home:+.1%}", f"{p_draw - book_draw:+.1%}", f"{p_away - book_away:+.1%}"],
            'Bookmaker Odds': [match['B365H'], match['B365D'], match['B365A']]
        })
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

        # Expected goals
        st.subheader("Expected Goals (xG)")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(f"{home_team} xG", f"{match['xG_Home']:.2f}")
        with col2:
            st.metric(f"{away_team} xG", f"{match['xG_Away']:.2f}")
        with col3:
            st.metric("Total xG", f"{match['xG_Home'] + match['xG_Away']:.2f}")

        # Most likely scores
        st.subheader("Most Likely Exact Scores")
        max_goals = p_matrix.shape[0] - 1
        scores = []
        for i in range(max_goals+1):
            for j in range(max_goals+1):
                scores.append({'Score': f"{i}-{j}", 'Probability': p_matrix[i, j]})
        score_df = pd.DataFrame(scores).sort_values('Probability', ascending=False).head(10)
        score_df['Probability'] = score_df['Probability'].apply(lambda x: f"{x:.1%}")
        st.dataframe(score_df, use_container_width=True, hide_index=True)

    else:
        st.warning(f"No prediction found for {home_team} vs {away_team} in 2024/25 season. Try different teams or check if fixture exists.")

# ==================== TAB 2: VALUE BETS ====================
with tab2:
    st.header("Value Betting Opportunities")
    st.markdown("Bets where model probability exceeds bookmaker implied probability by > 2%")

    # Compute value bets
    threshold = st.slider("Minimum Edge Threshold (%)", 0.0, 10.0, 2.0, 0.5) / 100

    value_bets = []
    for _, row in predictions.iterrows():
        for outcome, pred_col, book_col, odds_col in [
            ('Home', 'Pred_Home', 'Book_Home', 'B365H'),
            ('Draw', 'Pred_Draw', 'Book_Draw', 'B365D'),
            ('Away', 'Pred_Away', 'Book_Away', 'B365A')
        ]:
            edge = row[pred_col] - row[book_col]
            if edge > threshold:
                value_bets.append({
                    'Date': row['Date'],
                    'Match': f"{row['HomeTeam']} vs {row['AwayTeam']}",
                    'Bet': f"{outcome} Win" if outcome != 'Draw' else "Draw",
                    'Model %': f"{row[pred_col]:.1%}",
                    'Book %': f"{row[book_col]:.1%}",
                    'Edge': f"{edge:+.1%}",
                    'Odds': row[odds_col],
                    'Result': row['FTR']
                })

    if value_bets:
        vb_df = pd.DataFrame(value_bets)
        vb_df = vb_df.sort_values('Edge', ascending=False)

        # Color code results
        def highlight_result(val):
            if val == 'H':
                return 'background-color: #d4edda'
            elif val == 'A':
                return 'background-color: #f8d7da'
            else:
                return 'background-color: #fff3cd'

        st.dataframe(
            vb_df.style.map(highlight_result, subset=['Result']),
            use_container_width=True,
            hide_index=True
        )

        # P&L simulation
        st.subheader("P&L Simulation (Flat Staking)")
        vb_df['Win'] = vb_df.apply(lambda r: 1 if (
            (r['Bet'] == 'Home Win' and r['Result'] == 'H') or
            (r['Bet'] == 'Draw' and r['Result'] == 'D') or
            (r['Bet'] == 'Away Win' and r['Result'] == 'A')
        ) else 0, axis=1)

        vb_df['PnL'] = vb_df.apply(lambda r: r['Odds'] - 1 if r['Win'] == 1 else -1, axis=1)

        total_bets = len(vb_df)
        wins = vb_df['Win'].sum()
        total_pnl = vb_df['PnL'].sum()
        roi = total_pnl / total_bets * 100 if total_bets > 0 else 0

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Bets", total_bets)
        col2.metric("Wins", f"{wins} ({wins/total_bets*100:.1f}%)")
        col3.metric("Total P&L", f"{total_pnl:.2f} units")
        col4.metric("ROI", f"{roi:.1f}%")

        # Cumulative P&L chart
        vb_df = vb_df.sort_values('Date')
        vb_df['Cumulative_PnL'] = vb_df['PnL'].cumsum()

        fig_pnl = go.Figure()
        fig_pnl.add_trace(go.Scatter(
            x=vb_df['Date'],
            y=vb_df['Cumulative_PnL'],
            mode='lines+markers',
            name='Cumulative P&L',
            line=dict(color='#667eea', width=2)
        ))
        fig_pnl.add_hline(y=0, line_dash="dash", line_color="gray")
        fig_pnl.update_layout(
            title="Cumulative P&L Over Season",
            xaxis_title="Date",
            yaxis_title="Profit/Loss (units)",
            height=400
        )
        st.plotly_chart(fig_pnl, use_container_width=True)

    else:
        st.info("No value bets found at this threshold. Try lowering the minimum edge.")

# ==================== TAB 3: MODEL ANALYSIS ====================
with tab3:
    st.header("Model Analysis & Diagnostics")

    # Calibration plots
    st.subheader("Calibration: Model Probabilities vs Actual Outcomes")

    for label_idx, label_name in enumerate(['Home', 'Draw', 'Away']):
        preds = predictions[f'Pred_{label_name}'].values
        actuals = (predictions['Result'] == label_idx).astype(int)

        bins = np.linspace(0, 1, 11)
        bin_centers = (bins[:-1] + bins[1:]) / 2

        cal_data = []
        for i in range(len(bins)-1):
            mask = (preds >= bins[i]) & (preds < bins[i+1])
            if mask.sum() >= 5:
                avg_pred = preds[mask].mean()
                avg_actual = actuals[mask].mean()
                cal_data.append({'Bin Center': avg_pred, 'Actual Rate': avg_actual, 'Count': mask.sum()})

        if cal_data:
            cal_df = pd.DataFrame(cal_data)

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=cal_df['Bin Center'], y=cal_df['Actual Rate'],
                mode='lines+markers', name='Model',
                line=dict(color='#667eea'), marker=dict(size=8)
            ))
            fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode='lines',
                name='Perfect Calibration', line=dict(dash='dash', color='gray')
            ))
            fig.update_layout(
                title=f"{label_name} Win Calibration",
                xaxis_title="Predicted Probability",
                yaxis_title="Actual Frequency",
                height=350
            )
            st.plotly_chart(fig, use_container_width=True)

    # Feature importance (coefficients)
    st.subheader("Model Coefficients (Poisson Regression)")
    coef_df = pd.DataFrame({
        'Feature': params['feature_cols'],
        'Home Coef': params['home_model_coef'],
        'Away Coef': params['away_model_coef']
    })
    st.dataframe(coef_df, use_container_width=True, hide_index=True)

    # Prediction distribution
    st.subheader("Prediction Distribution")
    fig_dist = go.Figure()
    for label, color in [('Home', '#667eea'), ('Draw', '#f59e0b'), ('Away', '#10b981')]:
        fig_dist.add_trace(go.Histogram(
            x=predictions[f'Pred_{label}'],
            name=f'{label} Win',
            opacity=0.6,
            nbinsx=30,
            marker_color=color
        ))
    fig_dist.update_layout(
        barmode='overlay',
        title="Distribution of Predicted Probabilities",
        xaxis_title="Probability",
        yaxis_title="Count",
        height=400
    )
    st.plotly_chart(fig_dist, use_container_width=True)

# ==================== TAB 4: SEASON SUMMARY ====================
with tab4:
    st.header("2024/25 Season Summary")

    # Overall accuracy
    pred_result = predictions[['Pred_Home', 'Pred_Draw', 'Pred_Away']].values.argmax(axis=1)
    actual_result = predictions['Result'].values
    accuracy = (pred_result == actual_result).mean()

    book_pred = predictions[['Book_Home', 'Book_Draw', 'Book_Away']].values.argmax(axis=1)
    book_accuracy = (book_pred == actual_result).mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("Model Accuracy", f"{accuracy:.1%}")
    col2.metric("Bookmaker Accuracy", f"{book_accuracy:.1%}")
    col3.metric("Matches", len(predictions))

    # Team performance table
    st.subheader("Team xG vs Actual Goals")
    team_stats = []
    for team in teams:
        home_matches = predictions[predictions['HomeTeam'] == team]
        away_matches = predictions[predictions['AwayTeam'] == team]

        if len(home_matches) > 0 or len(away_matches) > 0:
            xg_for = home_matches['xG_Home'].sum() + away_matches['xG_Away'].sum()
            xg_against = home_matches['xG_Away'].sum() + away_matches['xG_Home'].sum()
            gf = home_matches['FTHG'].sum() + away_matches['FTAG'].sum()
            ga = home_matches['FTAG'].sum() + away_matches['FTHG'].sum()

            team_stats.append({
                'Team': team,
                'xG For': round(xg_for, 1),
                'Goals For': int(gf),
                'xG Diff': round(xg_for - xg_against, 1),
                'GD': int(gf - ga),
                'Over/Under': round(gf - xg_for, 1)
            })

    team_df = pd.DataFrame(team_stats).sort_values('xG Diff', ascending=False)
    st.dataframe(team_df, use_container_width=True, hide_index=True)

    # xG vs Goals scatter
    fig_scatter = px.scatter(
        team_df, x='xG For', y='Goals For',
        text='Team', color='Over/Under',
        color_continuous_scale='RdYlGn',
        title="xG For vs Actual Goals For (Green=Overperforming, Red=Underperforming)"
    )
    fig_scatter.update_traces(textposition='top center')
    fig_scatter.add_shape(type='line', x0=team_df['xG For'].min(), y0=team_df['xG For'].min(),
                          x1=team_df['xG For'].max(), y1=team_df['xG For'].max(),
                          line=dict(dash='dash', color='gray'))
    fig_scatter.update_layout(height=500)
    st.plotly_chart(fig_scatter, use_container_width=True)

    # Methodology
    with st.expander("📋 Methodology"):
        st.markdown("""
        **Data Sources:**
        - Match results & odds: football-data.co.uk (Bet365 closing odds)
        - Seasons: 2021/22 - 2024/25 (Ligue 1, 18 teams, 306 matches/season)

        **Features:**
        - Elo ratings with home field advantage (K=20, HFA=100)
        - Rolling 5-match form: goals for, goals against, points
        - Rest days since last match

        **Model:**
        - Poisson regression for expected goals (xG)
        - Dixon-Coles adjustment (ρ) for low-score dependence
        - Time-based split: train on 21/22-23/24, test on 24/25

        **Evaluation:**
        - Log Loss and Brier Score vs bookmaker closing line
        - Calibration checks per outcome
        - Value betting simulation (flat staking, edge > 2%)

        **Key Limitation:** Model log loss (0.973) slightly worse than bookmaker (0.960) — no consistent edge found.
        This is expected: closing odds are efficient. The value is in *process*, not profit.
        """)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: #888;'>"
    "Built for sports analytics portfolio | "
    "Data: football-data.co.uk | "
    "Model: Poisson + Dixon-Coles + Elo"
    "</p>",
    unsafe_allow_html=True
)
