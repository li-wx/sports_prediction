"""
NBA Game Prediction - Main CLI

Usage:
    python main.py fetch              # Fetch game data from NBA API
    python main.py process            # Process raw data into features
    python main.py train              # Train the prediction model
    python main.py predict            # Predict today's games
    python main.py predict --date YYYY-MM-DD  # Predict games for a specific date
    python main.py matchup HOME AWAY  # Predict a specific matchup (e.g., LAL BOS)
"""

import argparse
import sys
from datetime import datetime


def fetch_data(args):
    """Fetch NBA game data from the API."""
    from src.data.fetch import NBADataFetcher

    fetcher = NBADataFetcher()

    seasons = args.seasons.split(",") if args.seasons else ["2024-25", "2025-26"]
    print(f"Fetching data for seasons: {seasons}")

    fetcher.fetch_and_save_season_data(seasons=seasons)
    print("\nData fetching complete!")


def process_data(args):
    """Process raw data into matchups."""
    from src.data.preprocess import DataPreprocessor

    preprocessor = DataPreprocessor()
    matchups = preprocessor.process_pipeline()
    print(f"\nProcessed {len(matchups)} game matchups")


def build_features(args):
    """Build features for model training."""
    from src.features.build_features import FeatureBuilder
    from src.utils.helpers import get_raw_data_dir
    import pandas as pd

    game_logs_path = get_raw_data_dir() / "game_logs.csv"
    if not game_logs_path.exists():
        print("No game logs found. Run 'python main.py fetch' first.")
        return

    game_logs = pd.read_csv(game_logs_path)
    game_logs["GAME_DATE"] = pd.to_datetime(game_logs["GAME_DATE"])

    builder = FeatureBuilder()
    features = builder.build_training_dataset(game_logs)
    print(f"\nBuilt features for {len(features)} games")


def train_model(args):
    """Train the prediction model."""
    from src.models.train import ModelTrainer
    from src.utils.helpers import get_processed_data_dir

    features_path = get_processed_data_dir() / "features.csv"
    if not features_path.exists():
        print("No features found. Building features first...")
        build_features(args)

    model_type = args.model if args.model else "xgboost"
    print(f"\nTraining {model_type} model...")

    trainer = ModelTrainer(model_type=model_type)
    metrics = trainer.train_pipeline()

    print("\nTraining complete!")
    return metrics


def predict_games(args):
    """Predict upcoming games."""
    from src.models.predict import GamePredictor
    from src.utils.helpers import get_models_dir

    model_path = get_models_dir() / "latest_model.joblib"
    if not model_path.exists():
        print("No trained model found. Train a model first with 'python main.py train'")
        return

    predictor = GamePredictor()

    game_date = args.date if args.date else None

    predictions = predictor.predict_todays_games(game_date)
    predictor.display_predictions(predictions)


def predict_matchup(args):
    """Predict a specific matchup."""
    from src.models.predict import GamePredictor
    from src.utils.helpers import get_models_dir

    model_path = get_models_dir() / "latest_model.joblib"
    if not model_path.exists():
        print("No trained model found. Train a model first with 'python main.py train'")
        return

    predictor = GamePredictor()

    try:
        result = predictor.predict_matchup(
            home_team=args.home,
            away_team=args.away,
            game_date=args.date,
        )

        print("\n" + "=" * 50)
        print("MATCHUP PREDICTION")
        print("=" * 50)
        print(f"\n{result['away_team']} @ {result['home_team']}")
        print(f"\nHome Win Probability: {result['home_win_probability']*100:.1f}%")
        print(f"Away Win Probability: {result['away_win_probability']*100:.1f}%")
        print(f"\n>>> Predicted Winner: {result['predicted_winner']} <<<")
        print(f"    Confidence: {result['prediction_confidence']*100:.1f}%")

        # Show key stats
        features = result.get("features", {})
        if features:
            print("\nKey Stats:")
            home_elo = features.get("HOME_ELO")
            away_elo = features.get("AWAY_ELO")
            if home_elo:
                print(f"  Elo: {result['home_team'][:15]} ({home_elo:.0f}) vs {result['away_team'][:15]} ({away_elo:.0f})")

            home_win_pct = features.get("HOME_WIN_PCT_L10")
            away_win_pct = features.get("AWAY_WIN_PCT_L10")
            if home_win_pct is not None:
                print(f"  Last 10 Win%: {result['home_team'][:15]} ({home_win_pct*100:.1f}%) vs {result['away_team'][:15]} ({away_win_pct*100:.1f}%)")

    except ValueError as e:
        print(f"Error: {e}")
        print("\nUse team abbreviations like: LAL, BOS, GSW, MIA, etc.")


def list_teams(args):
    """List all NBA teams and their abbreviations."""
    from src.data.fetch import NBADataFetcher

    fetcher = NBADataFetcher()
    teams = fetcher.get_all_teams()

    print("\n" + "=" * 50)
    print("NBA TEAMS")
    print("=" * 50)
    print(f"{'Abbreviation':<15} {'Team Name':<35}")
    print("-" * 50)

    for _, team in teams.iterrows():
        print(f"{team['abbreviation']:<15} {team['full_name']:<35}")


def main():
    parser = argparse.ArgumentParser(
        description="NBA Game Prediction System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Fetch command
    fetch_parser = subparsers.add_parser("fetch", help="Fetch game data from NBA API")
    fetch_parser.add_argument(
        "--seasons",
        type=str,
        help="Comma-separated seasons (e.g., '2023-24,2024-25')",
    )

    # Process command
    subparsers.add_parser("process", help="Process raw data into matchups")

    # Features command
    subparsers.add_parser("features", help="Build features for training")

    # Train command
    train_parser = subparsers.add_parser("train", help="Train the prediction model")
    train_parser.add_argument(
        "--model",
        type=str,
        choices=["logistic", "random_forest", "xgboost"],
        default="xgboost",
        help="Model type to train",
    )

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict upcoming games")
    predict_parser.add_argument(
        "--date",
        type=str,
        help="Date to predict (YYYY-MM-DD)",
    )

    # Matchup command
    matchup_parser = subparsers.add_parser("matchup", help="Predict a specific matchup")
    matchup_parser.add_argument("home", type=str, help="Home team abbreviation (e.g., LAL)")
    matchup_parser.add_argument("away", type=str, help="Away team abbreviation (e.g., BOS)")
    matchup_parser.add_argument(
        "--date",
        type=str,
        help="Game date (YYYY-MM-DD)",
    )

    # Teams command
    subparsers.add_parser("teams", help="List all NBA teams")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    commands = {
        "fetch": fetch_data,
        "process": process_data,
        "features": build_features,
        "train": train_model,
        "predict": predict_games,
        "matchup": predict_matchup,
        "teams": list_teams,
    }

    if args.command in commands:
        commands[args.command](args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
