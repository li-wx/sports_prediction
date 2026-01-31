"""
Feature Engineering Module

Builds pre-game features for NBA game prediction.
All features are computed using only data available BEFORE the game tip-off.
This ensures the model can make real-time predictions for upcoming games.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional

from src.utils.helpers import get_processed_data_dir, get_raw_data_dir


class FeatureBuilder:
    """
    Builds pre-game features for NBA game prediction.
    
    All features are point-in-time correct, meaning they only use
    information that would have been available before the game.
    """

    # Rolling window sizes for computing statistics
    ROLLING_WINDOWS = [5, 10, 15]

    # Core stats to compute rolling averages for
    STAT_COLUMNS = [
        "PTS", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT",
        "FTM", "FTA", "FT_PCT", "OREB", "DREB", "REB", "AST",
        "STL", "BLK", "TOV", "PF", "PLUS_MINUS"
    ]

    def __init__(self):
        """Initialize the feature builder."""
        pass

    def compute_team_rolling_stats(
        self,
        game_logs: pd.DataFrame,
        team_id: int,
        as_of_date: datetime,
        window: int = 10,
    ) -> dict:
        """
        Compute rolling statistics for a team as of a specific date.
        Only uses games BEFORE as_of_date (not including).

        Args:
            game_logs: DataFrame with all game logs
            team_id: Team ID to compute stats for
            as_of_date: Compute stats using only games before this date
            window: Number of recent games to average

        Returns:
            Dictionary of rolling statistics
        """
        # Filter to team's games before the cutoff date
        team_games = game_logs[
            (game_logs["TEAM_ID"] == team_id) &
            (game_logs["GAME_DATE"] < as_of_date)
        ].sort_values("GAME_DATE")

        if len(team_games) == 0:
            return {}

        # Get the most recent N games
        recent_games = team_games.tail(window)

        stats = {}

        # Win percentage
        stats[f"WIN_PCT_L{window}"] = recent_games["WIN"].mean()

        # Games played (for weighting/context)
        stats["GAMES_PLAYED"] = len(team_games)

        # Core stat rolling averages
        for col in self.STAT_COLUMNS:
            if col in recent_games.columns:
                stats[f"{col}_L{window}"] = recent_games[col].mean()

        # Current streak
        if len(team_games) > 0:
            streak = 0
            streak_type = team_games.iloc[-1]["WIN"]
            for _, game in team_games.iloc[::-1].iterrows():
                if game["WIN"] == streak_type:
                    streak += 1
                else:
                    break
            stats["CURRENT_STREAK"] = streak if streak_type == 1 else -streak

        return stats

    def compute_team_home_away_splits(
        self,
        game_logs: pd.DataFrame,
        team_id: int,
        as_of_date: datetime,
    ) -> dict:
        """
        Compute home/away performance splits for a team.

        Args:
            game_logs: DataFrame with all game logs
            team_id: Team ID
            as_of_date: Cutoff date

        Returns:
            Dictionary with home/away splits
        """
        team_games = game_logs[
            (game_logs["TEAM_ID"] == team_id) &
            (game_logs["GAME_DATE"] < as_of_date)
        ]

        splits = {}

        # Home games
        home_games = team_games[team_games["IS_HOME"] == 1]
        if len(home_games) > 0:
            splits["HOME_WIN_PCT"] = home_games["WIN"].mean()
            splits["HOME_PPG"] = home_games["PTS"].mean()
            splits["HOME_GAMES"] = len(home_games)
        else:
            splits["HOME_WIN_PCT"] = 0.5
            splits["HOME_PPG"] = 100.0
            splits["HOME_GAMES"] = 0

        # Away games
        away_games = team_games[team_games["IS_HOME"] == 0]
        if len(away_games) > 0:
            splits["AWAY_WIN_PCT"] = away_games["WIN"].mean()
            splits["AWAY_PPG"] = away_games["PTS"].mean()
            splits["AWAY_GAMES"] = len(away_games)
        else:
            splits["AWAY_WIN_PCT"] = 0.5
            splits["AWAY_PPG"] = 100.0
            splits["AWAY_GAMES"] = 0

        return splits

    def compute_rest_days(
        self,
        game_logs: pd.DataFrame,
        team_id: int,
        game_date: datetime,
    ) -> dict:
        """
        Compute rest-related features (days since last game, back-to-back, etc.)

        Args:
            game_logs: DataFrame with all game logs
            team_id: Team ID
            game_date: Date of the upcoming game

        Returns:
            Dictionary with rest features
        """
        team_games = game_logs[
            (game_logs["TEAM_ID"] == team_id) &
            (game_logs["GAME_DATE"] < game_date)
        ].sort_values("GAME_DATE")

        rest = {}

        if len(team_games) == 0:
            rest["DAYS_REST"] = 3  # Default
            rest["IS_BACK_TO_BACK"] = 0
            rest["IS_3_IN_4"] = 0
            rest["IS_4_IN_5"] = 0
            rest["REST_0_DAYS"] = 0
            rest["REST_1_DAY"] = 0
            rest["REST_2_DAYS"] = 0
            rest["REST_3_PLUS_DAYS"] = 1
            return rest

        last_game_date = team_games.iloc[-1]["GAME_DATE"]
        days_rest = (game_date - last_game_date).days

        rest["DAYS_REST"] = days_rest
        rest["IS_BACK_TO_BACK"] = 1 if days_rest == 1 else 0

        # Categorical rest features (one-hot style)
        rest["REST_0_DAYS"] = 1 if days_rest == 0 else 0  # Same day (rare)
        rest["REST_1_DAY"] = 1 if days_rest == 1 else 0   # Back-to-back
        rest["REST_2_DAYS"] = 1 if days_rest == 2 else 0  # Normal rest
        rest["REST_3_PLUS_DAYS"] = 1 if days_rest >= 3 else 0  # Well rested

        # Check for 3 games in 4 nights
        four_days_ago = game_date - timedelta(days=4)
        recent_games = team_games[team_games["GAME_DATE"] >= four_days_ago]
        rest["IS_3_IN_4"] = 1 if len(recent_games) >= 2 else 0

        # Check for 4 games in 5 nights (very fatigued)
        five_days_ago = game_date - timedelta(days=5)
        recent_5_games = team_games[team_games["GAME_DATE"] >= five_days_ago]
        rest["IS_4_IN_5"] = 1 if len(recent_5_games) >= 3 else 0

        return rest

    def compute_head_to_head(
        self,
        game_logs: pd.DataFrame,
        team1_id: int,
        team2_id: int,
        as_of_date: datetime,
        n_games: int = 10,
    ) -> dict:
        """
        Compute head-to-head record between two teams.

        Args:
            game_logs: DataFrame with all game logs
            team1_id: First team ID (perspective team)
            team2_id: Second team ID (opponent)
            as_of_date: Cutoff date
            n_games: Number of recent matchups to consider

        Returns:
            Dictionary with H2H features
        """
        # Find games where team1 played team2
        team1_games = game_logs[
            (game_logs["TEAM_ID"] == team1_id) &
            (game_logs["GAME_DATE"] < as_of_date)
        ].copy()

        # Match on GAME_ID to find head-to-head games
        team2_game_ids = set(game_logs[game_logs["TEAM_ID"] == team2_id]["GAME_ID"])
        h2h_games = team1_games[team1_games["GAME_ID"].isin(team2_game_ids)]

        h2h = {}

        if len(h2h_games) == 0:
            h2h["H2H_WIN_PCT"] = 0.5
            h2h["H2H_GAMES"] = 0
            return h2h

        recent_h2h = h2h_games.sort_values("GAME_DATE").tail(n_games)
        h2h["H2H_WIN_PCT"] = recent_h2h["WIN"].mean()
        h2h["H2H_GAMES"] = len(recent_h2h)

        return h2h

    def compute_elo_rating(
        self,
        game_logs: pd.DataFrame,
        as_of_date: datetime,
        k_factor: float = 20.0,
        home_advantage: float = 100.0,
    ) -> dict[int, float]:
        """
        Compute Elo ratings for all teams as of a specific date.

        Args:
            game_logs: DataFrame with all game logs
            as_of_date: Compute Elo up to this date
            k_factor: Elo K-factor for rating changes
            home_advantage: Home court advantage in Elo points

        Returns:
            Dictionary mapping team_id to Elo rating
        """
        # Initialize all teams with base Elo
        team_ids = game_logs["TEAM_ID"].unique()
        elo_ratings = {team_id: 1500.0 for team_id in team_ids}

        # Get all games before cutoff date, sorted by date
        games = game_logs[game_logs["GAME_DATE"] < as_of_date].copy()
        games = games.sort_values("GAME_DATE")

        # Get unique games (avoid processing same game twice)
        processed_games = set()

        for _, row in games.iterrows():
            game_id = row["GAME_ID"]
            if game_id in processed_games:
                continue

            # Find both teams in this game
            game_teams = games[games["GAME_ID"] == game_id]
            if len(game_teams) != 2:
                continue

            home_team = game_teams[game_teams["IS_HOME"] == 1]
            away_team = game_teams[game_teams["IS_HOME"] == 0]

            if len(home_team) == 0 or len(away_team) == 0:
                continue

            home_id = home_team.iloc[0]["TEAM_ID"]
            away_id = away_team.iloc[0]["TEAM_ID"]
            home_won = home_team.iloc[0]["WIN"]

            # Expected scores
            home_elo = elo_ratings[home_id] + home_advantage
            away_elo = elo_ratings[away_id]

            exp_home = 1 / (1 + 10 ** ((away_elo - home_elo) / 400))
            exp_away = 1 - exp_home

            # Update ratings
            elo_ratings[home_id] += k_factor * (home_won - exp_home)
            elo_ratings[away_id] += k_factor * ((1 - home_won) - exp_away)

            processed_games.add(game_id)

        return elo_ratings

    def build_game_features(
        self,
        game_logs: pd.DataFrame,
        home_team_id: int,
        away_team_id: int,
        game_date: datetime,
        elo_ratings: Optional[dict] = None,
    ) -> dict:
        """
        Build all pre-game features for a single game.

        Args:
            game_logs: DataFrame with all game logs
            home_team_id: Home team ID
            away_team_id: Away team ID
            game_date: Date of the game
            elo_ratings: Pre-computed Elo ratings (optional)

        Returns:
            Dictionary with all features for this game
        """
        features = {}

        # Rolling stats for both teams (using window=10 as default)
        home_rolling = self.compute_team_rolling_stats(
            game_logs, home_team_id, game_date, window=10
        )
        away_rolling = self.compute_team_rolling_stats(
            game_logs, away_team_id, game_date, window=10
        )

        # Add prefix and store
        for key, value in home_rolling.items():
            features[f"HOME_{key}"] = value
        for key, value in away_rolling.items():
            features[f"AWAY_{key}"] = value

        # Home/away splits
        home_splits = self.compute_team_home_away_splits(
            game_logs, home_team_id, game_date
        )
        away_splits = self.compute_team_home_away_splits(
            game_logs, away_team_id, game_date
        )

        features["HOME_TEAM_HOME_WIN_PCT"] = home_splits.get("HOME_WIN_PCT", 0.5)
        features["AWAY_TEAM_AWAY_WIN_PCT"] = away_splits.get("AWAY_WIN_PCT", 0.5)

        # Rest days
        home_rest = self.compute_rest_days(game_logs, home_team_id, game_date)
        away_rest = self.compute_rest_days(game_logs, away_team_id, game_date)

        for key, value in home_rest.items():
            features[f"HOME_{key}"] = value
        for key, value in away_rest.items():
            features[f"AWAY_{key}"] = value

        # Head-to-head
        h2h = self.compute_head_to_head(
            game_logs, home_team_id, away_team_id, game_date
        )
        features["H2H_HOME_WIN_PCT"] = h2h.get("H2H_WIN_PCT", 0.5)
        features["H2H_GAMES"] = h2h.get("H2H_GAMES", 0)

        # Elo ratings
        if elo_ratings is not None:
            home_elo = elo_ratings.get(home_team_id, 1500)
            away_elo = elo_ratings.get(away_team_id, 1500)
            features["HOME_ELO"] = home_elo
            features["AWAY_ELO"] = away_elo
            features["ELO_DIFF"] = home_elo - away_elo

        # Differential features (home - away)
        if "HOME_WIN_PCT_L10" in features and "AWAY_WIN_PCT_L10" in features:
            features["WIN_PCT_DIFF"] = (
                features["HOME_WIN_PCT_L10"] - features["AWAY_WIN_PCT_L10"]
            )
        if "HOME_PTS_L10" in features and "AWAY_PTS_L10" in features:
            features["PPG_DIFF"] = features["HOME_PTS_L10"] - features["AWAY_PTS_L10"]

        # Rest advantage
        features["REST_ADVANTAGE"] = (
            features.get("HOME_DAYS_REST", 0) - features.get("AWAY_DAYS_REST", 0)
        )

        return features

    def build_training_dataset(
        self,
        game_logs: pd.DataFrame,
        min_games_required: int = 10,
    ) -> pd.DataFrame:
        """
        Build feature matrix for all games (for training).

        Args:
            game_logs: DataFrame with all game logs
            min_games_required: Minimum games a team must have played

        Returns:
            DataFrame with features and target for each game
        """
        print("Building training dataset...")

        # Get unique games
        games = game_logs.drop_duplicates("GAME_ID")[
            ["GAME_ID", "GAME_DATE", "SEASON"]
        ].sort_values("GAME_DATE")

        all_features = []

        # Pre-compute Elo ratings for efficiency (we'll update incrementally)
        print("Computing Elo ratings...")

        for idx, (_, game_row) in enumerate(games.iterrows()):
            if idx % 100 == 0:
                print(f"Processing game {idx + 1}/{len(games)}...")

            game_id = game_row["GAME_ID"]
            game_date = game_row["GAME_DATE"]

            # Get teams in this game
            game_teams = game_logs[game_logs["GAME_ID"] == game_id]

            home_team = game_teams[game_teams["IS_HOME"] == 1]
            away_team = game_teams[game_teams["IS_HOME"] == 0]

            if len(home_team) == 0 or len(away_team) == 0:
                continue

            home_team_id = home_team.iloc[0]["TEAM_ID"]
            away_team_id = away_team.iloc[0]["TEAM_ID"]

            # Check if teams have enough games
            home_games_played = len(
                game_logs[
                    (game_logs["TEAM_ID"] == home_team_id) &
                    (game_logs["GAME_DATE"] < game_date)
                ]
            )
            away_games_played = len(
                game_logs[
                    (game_logs["TEAM_ID"] == away_team_id) &
                    (game_logs["GAME_DATE"] < game_date)
                ]
            )

            if home_games_played < min_games_required or away_games_played < min_games_required:
                continue

            # Compute Elo as of game date
            elo_ratings = self.compute_elo_rating(game_logs, game_date)

            # Build features
            features = self.build_game_features(
                game_logs,
                home_team_id,
                away_team_id,
                game_date,
                elo_ratings,
            )

            # Add identifiers and target
            features["GAME_ID"] = game_id
            features["GAME_DATE"] = game_date
            features["HOME_TEAM_ID"] = home_team_id
            features["AWAY_TEAM_ID"] = away_team_id
            features["HOME_TEAM_WINS"] = home_team.iloc[0]["WIN"]

            all_features.append(features)

        if not all_features:
            return pd.DataFrame()

        df = pd.DataFrame(all_features)

        # Save to processed directory
        output_path = get_processed_data_dir() / "features.csv"
        df.to_csv(output_path, index=False)
        print(f"Saved {len(df)} game features to {output_path}")

        return df


if __name__ == "__main__":
    from src.data.fetch import NBADataFetcher

    # Load game logs
    game_logs = pd.read_csv(get_raw_data_dir() / "game_logs.csv")
    game_logs["GAME_DATE"] = pd.to_datetime(game_logs["GAME_DATE"])

    # Build features
    builder = FeatureBuilder()
    features_df = builder.build_training_dataset(game_logs)

    print("\nFeature columns:")
    print(features_df.columns.tolist())

    print("\nSample features:")
    print(features_df.head())
