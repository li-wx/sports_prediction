"""
Game Prediction Module

Makes real-time predictions for upcoming NBA games.
Uses pre-game features that are available before tip-off.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional
import joblib

from src.data.fetch import NBADataFetcher
from src.features.build_features import FeatureBuilder
from src.utils.helpers import get_models_dir, get_raw_data_dir


class GamePredictor:
    """Makes predictions for upcoming NBA games."""

    def __init__(self, model_path: Optional[Path] = None):
        """
        Initialize the predictor.

        Args:
            model_path: Path to trained model file
        """
        self.model = None
        self.scaler = None
        self.feature_columns = []
        self.model_type = None
        
        self.fetcher = NBADataFetcher()
        self.feature_builder = FeatureBuilder()
        
        # Load model
        if model_path is None:
            model_path = get_models_dir() / "latest_model.joblib"
        
        if model_path.exists():
            self.load_model(model_path)
        else:
            print(f"Warning: No model found at {model_path}. Train a model first.")

    def load_model(self, filepath: Path) -> None:
        """
        Load a trained model from disk.

        Args:
            filepath: Path to model file
        """
        model_data = joblib.load(filepath)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.feature_columns = model_data["feature_columns"]
        self.model_type = model_data["model_type"]
        
        print(f"Loaded {self.model_type} model from {filepath}")

    def load_game_logs(self) -> pd.DataFrame:
        """
        Load historical game logs for feature computation.

        Returns:
            DataFrame with game logs
        """
        game_logs_path = get_raw_data_dir() / "game_logs.csv"
        
        if not game_logs_path.exists():
            print("No game logs found. Fetching data...")
            self.fetcher.fetch_and_save_season_data()
        
        df = pd.read_csv(game_logs_path)
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        return df

    def predict_game(
        self,
        home_team_id: int,
        away_team_id: int,
        game_date: Optional[datetime] = None,
        game_logs: Optional[pd.DataFrame] = None,
    ) -> dict:
        """
        Predict the outcome of a single game.

        Args:
            home_team_id: Home team ID
            away_team_id: Away team ID
            game_date: Date of the game (defaults to today)
            game_logs: Historical game logs (loads if not provided)

        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            raise ValueError("No model loaded. Train a model first.")

        if game_date is None:
            game_date = datetime.now()

        if game_logs is None:
            game_logs = self.load_game_logs()

        # Compute Elo ratings as of game date
        elo_ratings = self.feature_builder.compute_elo_rating(game_logs, game_date)

        # Build features for this game
        features = self.feature_builder.build_game_features(
            game_logs,
            home_team_id,
            away_team_id,
            game_date,
            elo_ratings,
        )

        # Create feature vector
        feature_vector = []
        for col in self.feature_columns:
            value = features.get(col, 0)  # Default to 0 if missing
            if pd.isna(value):
                value = 0
            feature_vector.append(value)

        X = np.array([feature_vector])
        X_scaled = self.scaler.transform(X)

        # Make prediction
        prob = self.model.predict_proba(X_scaled)[0]
        prediction = self.model.predict(X_scaled)[0]

        # Get team names
        home_team = self.fetcher.TEAM_NAMES.get(home_team_id, f"Team {home_team_id}")
        away_team = self.fetcher.TEAM_NAMES.get(away_team_id, f"Team {away_team_id}")

        result = {
            "home_team": home_team,
            "away_team": away_team,
            "home_team_id": home_team_id,
            "away_team_id": away_team_id,
            "home_win_probability": prob[1],
            "away_win_probability": prob[0],
            "predicted_winner": home_team if prediction == 1 else away_team,
            "prediction_confidence": max(prob),
            "features": features,
        }

        return result

    def predict_todays_games(self, game_date: Optional[str] = None) -> list[dict]:
        """
        Predict all games scheduled for today (or specified date).

        Args:
            game_date: Date string "YYYY-MM-DD" (defaults to today)

        Returns:
            List of prediction dictionaries
        """
        if self.model is None:
            raise ValueError("No model loaded. Train a model first.")

        # Get today's schedule
        games = self.fetcher.get_todays_games(game_date)

        if games.empty:
            print("No games scheduled.")
            return []

        # Load game logs once
        game_logs = self.load_game_logs()

        # Parse game date
        if game_date is None:
            prediction_date = datetime.now()
        else:
            prediction_date = datetime.strptime(game_date, "%Y-%m-%d")

        predictions = []

        for _, game in games.iterrows():
            try:
                pred = self.predict_game(
                    home_team_id=game["HOME_TEAM_ID"],
                    away_team_id=game["VISITOR_TEAM_ID"],
                    game_date=prediction_date,
                    game_logs=game_logs,
                )
                pred["game_id"] = game["GAME_ID"]
                pred["game_status"] = game["GAME_STATUS_TEXT"]
                predictions.append(pred)
            except Exception as e:
                print(f"Error predicting game {game['GAME_ID']}: {e}")

        return predictions

    def display_predictions(self, predictions: list[dict]) -> None:
        """
        Display predictions in a formatted table.

        Args:
            predictions: List of prediction dictionaries
        """
        if not predictions:
            print("No predictions to display.")
            return

        print("\n" + "=" * 70)
        print("NBA GAME PREDICTIONS")
        print("=" * 70)
        print(f"{'Away Team':<20} {'Home Team':<20} {'Predicted Winner':<20} {'Conf.':<8}")
        print("-" * 70)

        for pred in predictions:
            away = pred["away_team"][:18]
            home = pred["home_team"][:18]
            winner = pred["predicted_winner"][:18]
            conf = f"{pred['prediction_confidence']*100:.1f}%"

            print(f"{away:<20} @ {home:<20} {winner:<20} {conf:<8}")

        print("=" * 70)

        # Detailed view
        print("\nDetailed Predictions:")
        print("-" * 70)

        for pred in predictions:
            print(f"\n{pred['away_team']} @ {pred['home_team']}")
            print(f"  Home Win Probability: {pred['home_win_probability']*100:.1f}%")
            print(f"  Away Win Probability: {pred['away_win_probability']*100:.1f}%")
            print(f"  Predicted Winner: {pred['predicted_winner']}")

            # Show key features if available
            features = pred.get("features", {})
            if features:
                home_elo = features.get("HOME_ELO", "N/A")
                away_elo = features.get("AWAY_ELO", "N/A")
                if home_elo != "N/A":
                    print(f"  Home Elo: {home_elo:.0f} | Away Elo: {away_elo:.0f}")

    def predict_matchup(
        self,
        home_team: str,
        away_team: str,
        game_date: Optional[str] = None,
    ) -> dict:
        """
        Predict a game by team abbreviation.

        Args:
            home_team: Home team abbreviation (e.g., "LAL")
            away_team: Away team abbreviation (e.g., "BOS")
            game_date: Date string "YYYY-MM-DD"

        Returns:
            Prediction dictionary
        """
        home_team_id = self.fetcher.TEAMS.get(home_team.upper())
        away_team_id = self.fetcher.TEAMS.get(away_team.upper())

        if home_team_id is None:
            raise ValueError(f"Unknown team: {home_team}")
        if away_team_id is None:
            raise ValueError(f"Unknown team: {away_team}")

        if game_date is None:
            prediction_date = datetime.now()
        else:
            prediction_date = datetime.strptime(game_date, "%Y-%m-%d")

        return self.predict_game(
            home_team_id=home_team_id,
            away_team_id=away_team_id,
            game_date=prediction_date,
        )


if __name__ == "__main__":
    predictor = GamePredictor()

    # Predict today's games
    predictions = predictor.predict_todays_games()
    predictor.display_predictions(predictions)

    # Example: Predict a specific matchup
    print("\n" + "=" * 70)
    print("Example Matchup Prediction: Lakers vs Celtics")
    print("=" * 70)

    try:
        result = predictor.predict_matchup("LAL", "BOS")
        print(f"\n{result['away_team']} @ {result['home_team']}")
        print(f"Home Win Probability: {result['home_win_probability']*100:.1f}%")
        print(f"Away Win Probability: {result['away_win_probability']*100:.1f}%")
        print(f"Predicted Winner: {result['predicted_winner']}")
    except Exception as e:
        print(f"Error: {e}")
