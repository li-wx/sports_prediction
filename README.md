# NBA Game Winner Prediction

A machine learning-based system for predicting the winning teams of National Basketball Association (NBA) games.

## Prediction Strategy

### 1. Data Collection

We will gather historical NBA data from reliable sources:

- **Game Data**: Historical game results, scores, home/away status, dates
- **Team Statistics**: Points per game, rebounds, assists, field goal %, 3-point %, turnovers, defensive rating, offensive rating
- **Player Data**: Key player stats, injuries, and availability
- **Advanced Metrics**: Net rating, pace, effective field goal %, true shooting %

**Data Sources**:
- [Basketball Reference](https://www.basketball-reference.com/) - Comprehensive historical stats
- [NBA API](https://github.com/swar/nba_api) - Official NBA statistics API

### 2. Feature Engineering

> ⚠️ **IMPORTANT: Pre-Game Features Only**
> 
> All features must be available **before tip-off** to enable real-time predictions for upcoming games. We never use in-game or post-game statistics as predictors.

#### Feature Design Principles

1. **Temporal Validity**: All stats are computed from games played *before* the prediction date
2. **Rolling Windows**: Use rolling averages (last 5, 10, 15 games) rather than season totals to capture recent form
3. **Point-in-Time**: Features are reconstructed as they would have been known at prediction time during training

#### Pre-Game Features (Available Before Tip-Off)

| Feature Category | Features | Data Source |
|------------------|----------|-------------|
| **Team Season Stats (to date)** | Win %, games played, current streak | Historical game logs |
| **Recent Form (Rolling)** | Last 5/10 game win %, avg point differential | Game logs before prediction date |
| **Home/Away Splits** | Home win %, away win %, home PPG, away PPG | Historical home/away records |
| **Offensive Metrics (Season Avg)** | Points per game, offensive rating, pace, eFG%, 3P% | Team stats through previous day |
| **Defensive Metrics (Season Avg)** | Points allowed, defensive rating, opp eFG%, steals, blocks | Team stats through previous day |
| **Rest & Schedule** | Days since last game, back-to-back flag, 3-in-4 nights | Schedule data |
| **Travel** | Distance traveled, time zone changes, road trip length | Schedule + location data |
| **Head-to-Head (Historical)** | All-time matchup record, season series record | Historical game results |
| **Injuries/Roster** | Key players out, total games missed by starters | Injury reports (pre-game) |
| **Home Court Advantage** | Binary home indicator, team's home court strength | Schedule |
| **Elo/Power Rankings** | Pre-game Elo rating, Elo difference | Computed from past results |
| **Conference/Division** | Same division flag, conference matchup type | Static team data |

#### Features NOT Used (Post-Game / In-Game Data)

❌ Final score of the game being predicted  
❌ In-game statistics (halftime score, etc.)  
❌ Player performance in the current game  
❌ Any data generated after tip-off

#### Rolling Feature Calculation Example

```python
# For a game on Jan 15, 2026:
# - Use only games completed BEFORE Jan 15, 2026
# - "Last 10 games" = the 10 most recent games before Jan 15

team_last_10_win_pct = games_before_date.tail(10)['win'].mean()
team_last_10_ppg = games_before_date.tail(10)['points'].mean()
```

### 3. Model Selection

We will experiment with multiple models:

1. **Logistic Regression** - Baseline model for binary classification
2. **Random Forest** - Ensemble method to capture non-linear relationships
3. **XGBoost/LightGBM** - Gradient boosting for high accuracy
4. **Neural Network** - Deep learning for complex pattern recognition

### 4. Training Pipeline

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌────────────┐
│ Data Fetch  │───▶│ Preprocessing │───▶│  Training   │───▶│ Evaluation │
└─────────────┘    └──────────────┘    └─────────────┘    └────────────┘
                          │                    │
                          ▼                    ▼
                   ┌──────────────┐    ┌─────────────┐
                   │   Feature    │    │    Model    │
                   │  Engineering │    │   Storage   │
                   └──────────────┘    └─────────────┘
```

### 5. Real-Time Prediction Pipeline

For predicting upcoming games, the system follows this workflow:

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Fetch Today's  │───▶│  Build Pre-Game  │───▶│  Load Trained   │
│    Schedule     │    │    Features      │    │     Model       │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                       │
┌─────────────────┐    ┌──────────────────┐            │
│ Output Winner   │◀───│  Run Inference   │◀───────────┘
│  Predictions    │    │  (Probability)   │
└─────────────────┘    └──────────────────┘
```

**Key Steps:**
1. **Fetch Schedule**: Get today's games and matchups from NBA API
2. **Gather Pre-Game Data**: For each team, collect all stats *as of yesterday*
3. **Compute Features**: Build rolling averages, Elo ratings, rest days, etc.
4. **Predict**: Run the trained model to get win probabilities
5. **Output**: Display predictions with confidence levels

### 6. Evaluation Metrics

- **Accuracy**: Overall prediction correctness
- **Precision/Recall**: Per-class performance
- **ROC-AUC**: Model discrimination ability
- **Log Loss**: Probabilistic prediction quality
- **Backtest**: Historical simulation using point-in-time features (no data leakage)

### 6. Project Structure

```
sports_prediction/
├── main.py              # Entry point
├── pyproject.toml       # Project dependencies
├── README.md            # Documentation
├── data/                # Data storage
│   ├── raw/             # Raw downloaded data
│   └── processed/       # Cleaned features
├── src/
│   ├── data/            # Data fetching & processing
│   │   ├── fetch.py     # API calls and scraping
│   │   └── preprocess.py
│   ├── features/        # Feature engineering
│   │   └── build_features.py
│   ├── models/          # Model training & prediction
│   │   ├── train.py
│   │   └── predict.py
│   └── utils/           # Utility functions
└── notebooks/           # Exploratory analysis
```

## Getting Started

### Prerequisites

- Python 3.14+
- Dependencies: pandas, numpy, scikit-learn, xgboost, nba_api

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd sports_prediction

# Install dependencies
pip install -e .
```

### Usage

```bash
# Fetch latest data
python main.py fetch

# Train model
python main.py train

# Predict today's games
python main.py predict
```

## Roadmap

- [ ] Set up data fetching from NBA API
- [ ] Implement feature engineering pipeline
- [ ] Train baseline logistic regression model
- [ ] Add advanced models (XGBoost, Neural Network)
- [ ] Build prediction CLI interface
- [ ] Add model evaluation and backtesting
- [ ] Create web dashboard for predictions

## License

MIT License
