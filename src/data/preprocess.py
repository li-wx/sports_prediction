"""
Data Preprocessing Module

Prepares raw game data for feature engineering.
Ensures proper handling of dates and creates game-level records.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional

from src.utils.helpers import get_raw_data_dir, get_processed_data_dir


class DataPreprocessor:
    """Preprocesses NBA game data for modeling."""

    def __init__(self):
        """Initialize the preprocessor."""
        pass

    def load_game_logs(self, filepath: Optional[Path] = None) -> pd.DataFrame:
        """
        Load game logs from CSV file.

        Args:
            filepath: Path to game logs CSV, defaults to raw data directory

        Returns:
            DataFrame with game logs
        """
        if filepath is None:
            filepath = get_raw_data_dir() / "game_logs.csv"

        df = pd.read_csv(filepath)
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        return df

    def create_game_matchups(self, game_logs: pd.DataFrame) -> pd.DataFrame:
        """
        Convert team-level game logs to game-level matchups.

        Each game appears once with home team and away team info.

        Args:
            game_logs: DataFrame with team game logs

        Returns:
            DataFrame with one row per game (matchup level)
        """
        # Separate home and away games
        home_games = game_logs[game_logs["IS_HOME"] == 1].copy()
        away_games = game_logs[game_logs["IS_HOME"] == 0].copy()

        # Rename columns for home team
        home_cols = {
            "TEAM_ID": "HOME_TEAM_ID",
            "TEAM_ABBREVIATION": "HOME_TEAM",
            "TEAM_NAME": "HOME_TEAM_NAME",
            "PTS": "HOME_PTS",
            "WIN": "HOME_WIN",
            "FGM": "HOME_FGM",
            "FGA": "HOME_FGA",
            "FG_PCT": "HOME_FG_PCT",
            "FG3M": "HOME_FG3M",
            "FG3A": "HOME_FG3A",
            "FG3_PCT": "HOME_FG3_PCT",
            "FTM": "HOME_FTM",
            "FTA": "HOME_FTA",
            "FT_PCT": "HOME_FT_PCT",
            "OREB": "HOME_OREB",
            "DREB": "HOME_DREB",
            "REB": "HOME_REB",
            "AST": "HOME_AST",
            "STL": "HOME_STL",
            "BLK": "HOME_BLK",
            "TOV": "HOME_TOV",
            "PF": "HOME_PF",
            "PLUS_MINUS": "HOME_PLUS_MINUS",
        }

        # Rename columns for away team
        away_cols = {
            "TEAM_ID": "AWAY_TEAM_ID",
            "TEAM_ABBREVIATION": "AWAY_TEAM",
            "TEAM_NAME": "AWAY_TEAM_NAME",
            "PTS": "AWAY_PTS",
            "WIN": "AWAY_WIN",
            "FGM": "AWAY_FGM",
            "FGA": "AWAY_FGA",
            "FG_PCT": "AWAY_FG_PCT",
            "FG3M": "AWAY_FG3M",
            "FG3A": "AWAY_FG3A",
            "FG3_PCT": "AWAY_FG3_PCT",
            "FTM": "AWAY_FTM",
            "FTA": "AWAY_FTA",
            "FT_PCT": "AWAY_FT_PCT",
            "OREB": "AWAY_OREB",
            "DREB": "AWAY_DREB",
            "REB": "AWAY_REB",
            "AST": "AWAY_AST",
            "STL": "AWAY_STL",
            "BLK": "AWAY_BLK",
            "TOV": "AWAY_TOV",
            "PF": "AWAY_PF",
            "PLUS_MINUS": "AWAY_PLUS_MINUS",
        }

        home_renamed = home_games.rename(columns=home_cols)
        away_renamed = away_games.rename(columns=away_cols)

        # Merge home and away data on GAME_ID
        merge_cols = ["GAME_ID", "GAME_DATE", "SEASON"]
        home_subset = home_renamed[
            merge_cols + [c for c in home_renamed.columns if c.startswith("HOME_")]
        ]
        away_subset = away_renamed[
            ["GAME_ID"] + [c for c in away_renamed.columns if c.startswith("AWAY_")]
        ]

        matchups = home_subset.merge(away_subset, on="GAME_ID", how="inner")

        # Target variable: 1 if home team wins
        matchups["HOME_TEAM_WINS"] = matchups["HOME_WIN"]

        # Sort by date
        matchups = matchups.sort_values("GAME_DATE").reset_index(drop=True)

        return matchups

    def save_processed_data(
        self,
        df: pd.DataFrame,
        filename: str = "matchups.csv",
    ) -> Path:
        """
        Save processed data to the processed data directory.

        Args:
            df: DataFrame to save
            filename: Output filename

        Returns:
            Path to saved file
        """
        output_path = get_processed_data_dir() / filename
        df.to_csv(output_path, index=False)
        print(f"Saved processed data to {output_path}")
        return output_path

    def process_pipeline(self, game_logs: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Run the full preprocessing pipeline.

        Args:
            game_logs: Optional DataFrame with game logs, loads from file if not provided

        Returns:
            Processed matchups DataFrame
        """
        if game_logs is None:
            game_logs = self.load_game_logs()

        print(f"Processing {len(game_logs)} game records...")

        matchups = self.create_game_matchups(game_logs)

        print(f"Created {len(matchups)} matchups")

        self.save_processed_data(matchups)

        return matchups


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    matchups = preprocessor.process_pipeline()
    print("\nSample matchups:")
    print(matchups[["GAME_DATE", "HOME_TEAM", "AWAY_TEAM", "HOME_TEAM_WINS"]].head(10))
