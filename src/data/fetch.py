"""
NBA Data Fetcher Module

Fetches game data, team statistics, and schedules from the NBA API.
All data is fetched with proper date filtering to ensure we only use
pre-game information for predictions.
"""

import time
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from nba_api.stats.endpoints import (
    LeagueGameLog,
    ScoreboardV2,
    TeamGameLog,
)
from nba_api.stats.static import teams

from src.utils.helpers import get_raw_data_dir


class NBADataFetcher:
    """Fetches NBA data from the official NBA API."""

    # NBA team ID mapping
    TEAMS = {team["abbreviation"]: team["id"] for team in teams.get_teams()}
    TEAM_NAMES = {team["id"]: team["full_name"] for team in teams.get_teams()}
    TEAM_ABBREV = {team["id"]: team["abbreviation"] for team in teams.get_teams()}

    def __init__(self, delay: float = 0.6):
        """
        Initialize the data fetcher.

        Args:
            delay: Delay between API calls to avoid rate limiting
        """
        self.delay = delay

    def _api_call_with_delay(self, endpoint_func, **kwargs):
        """Make an API call with delay to avoid rate limiting."""
        time.sleep(self.delay)
        return endpoint_func(**kwargs)

    def get_all_teams(self) -> pd.DataFrame:
        """Get all NBA teams."""
        teams_list = teams.get_teams()
        return pd.DataFrame(teams_list)

    def get_season_game_log(
        self,
        season: str = "2025-26",
        season_type: str = "Regular Season",
    ) -> pd.DataFrame:
        """
        Fetch all games for a season.

        Args:
            season: NBA season (e.g., "2025-26")
            season_type: "Regular Season" or "Playoffs"

        Returns:
            DataFrame with all games in the season
        """
        print(f"Fetching game log for {season} {season_type}...")

        game_log = self._api_call_with_delay(
            LeagueGameLog,
            season=season,
            season_type_all_star=season_type,
        )

        df = game_log.get_data_frames()[0]

        if df.empty:
            print(f"No games found for {season}")
            return df

        # Parse game date
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

        # Add derived columns
        df["IS_HOME"] = df["MATCHUP"].str.contains("vs.").astype(int)
        df["WIN"] = (df["WL"] == "W").astype(int)

        # Extract opponent from matchup
        df["OPPONENT"] = df["MATCHUP"].str.extract(r"(?:vs\.|@)\s*(\w+)")

        print(f"Fetched {len(df)} game records")
        return df

    def get_team_game_log(
        self,
        team_id: int,
        season: str = "2025-26",
        season_type: str = "Regular Season",
    ) -> pd.DataFrame:
        """
        Fetch game log for a specific team.

        Args:
            team_id: NBA team ID
            season: NBA season
            season_type: "Regular Season" or "Playoffs"

        Returns:
            DataFrame with team's game log
        """
        game_log = self._api_call_with_delay(
            TeamGameLog,
            team_id=team_id,
            season=season,
            season_type_all_star=season_type,
        )

        df = game_log.get_data_frames()[0]

        if not df.empty:
            df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
            df["IS_HOME"] = df["MATCHUP"].str.contains("vs.").astype(int)
            df["WIN"] = (df["WL"] == "W").astype(int)

        return df

    def get_todays_games(self, game_date: Optional[str] = None) -> pd.DataFrame:
        """
        Get games scheduled for today (or specified date).

        Args:
            game_date: Date string in "YYYY-MM-DD" format, defaults to today

        Returns:
            DataFrame with scheduled games
        """
        if game_date is None:
            game_date = datetime.now().strftime("%Y-%m-%d")

        # Convert to MM/DD/YYYY format for API
        date_obj = datetime.strptime(game_date, "%Y-%m-%d")
        api_date = date_obj.strftime("%m/%d/%Y")

        print(f"Fetching games for {game_date}...")

        scoreboard = self._api_call_with_delay(
            ScoreboardV2,
            game_date=api_date,
        )

        games_df = scoreboard.get_data_frames()[0]  # GameHeader

        if games_df.empty:
            print(f"No games scheduled for {game_date}")
            return pd.DataFrame()

        # Select relevant columns
        games = games_df[
            [
                "GAME_ID",
                "GAME_DATE_EST",
                "HOME_TEAM_ID",
                "VISITOR_TEAM_ID",
                "GAME_STATUS_TEXT",
            ]
        ].copy()

        # Add team names
        games["HOME_TEAM"] = games["HOME_TEAM_ID"].map(self.TEAM_NAMES)
        games["AWAY_TEAM"] = games["VISITOR_TEAM_ID"].map(self.TEAM_NAMES)
        games["HOME_ABBREV"] = games["HOME_TEAM_ID"].map(self.TEAM_ABBREV)
        games["AWAY_ABBREV"] = games["VISITOR_TEAM_ID"].map(self.TEAM_ABBREV)

        print(f"Found {len(games)} games")
        return games

    def fetch_and_save_season_data(
        self,
        seasons: list[str] = None,
        season_type: str = "Regular Season",
    ) -> pd.DataFrame:
        """
        Fetch and save game data for multiple seasons.

        Args:
            seasons: List of seasons to fetch (e.g., ["2023-24", "2024-25"])
            season_type: "Regular Season" or "Playoffs"

        Returns:
            Combined DataFrame of all games
        """
        if seasons is None:
            seasons = ["2023-24", "2024-25", "2025-26"]

        all_games = []

        for season in seasons:
            df = self.get_season_game_log(season, season_type)
            if not df.empty:
                df["SEASON"] = season
                all_games.append(df)

        if not all_games:
            return pd.DataFrame()

        combined_df = pd.concat(all_games, ignore_index=True)

        # Save to raw data directory
        output_path = get_raw_data_dir() / "game_logs.csv"
        combined_df.to_csv(output_path, index=False)
        print(f"Saved {len(combined_df)} games to {output_path}")

        return combined_df

    def get_games_before_date(
        self,
        df: pd.DataFrame,
        cutoff_date: str | datetime,
    ) -> pd.DataFrame:
        """
        Filter games to only include those before a cutoff date.
        This is critical for avoiding data leakage in predictions.

        Args:
            df: DataFrame with game data
            cutoff_date: Only include games before this date

        Returns:
            Filtered DataFrame
        """
        if isinstance(cutoff_date, str):
            cutoff_date = pd.to_datetime(cutoff_date)

        return df[df["GAME_DATE"] < cutoff_date].copy()


if __name__ == "__main__":
    # Test the fetcher
    fetcher = NBADataFetcher()

    # Get all teams
    teams_df = fetcher.get_all_teams()
    print("\nNBA Teams:")
    print(teams_df[["full_name", "abbreviation"]].to_string())

    # Fetch season data
    print("\n" + "=" * 50)
    games_df = fetcher.fetch_and_save_season_data(seasons=["2025-26"])

    # Get today's games
    print("\n" + "=" * 50)
    todays_games = fetcher.get_todays_games()
    if not todays_games.empty:
        print("\nToday's Games:")
        print(todays_games[["HOME_TEAM", "AWAY_TEAM", "GAME_STATUS_TEXT"]].to_string())
