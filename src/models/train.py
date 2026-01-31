"""
Model Training Module

Trains machine learning models for NBA game prediction.
Supports multiple model types: Logistic Regression, Random Forest, and XGBoost.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional, Literal
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    classification_report,
    confusion_matrix,
)

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from src.utils.helpers import get_processed_data_dir, get_models_dir


# Feature columns to use for training (excluding identifiers and target)
FEATURE_COLUMNS = [
    # Rolling stats (home team)
    "HOME_WIN_PCT_L10",
    "HOME_PTS_L10",
    "HOME_FG_PCT_L10",
    "HOME_FG3_PCT_L10",
    "HOME_REB_L10",
    "HOME_AST_L10",
    "HOME_STL_L10",
    "HOME_BLK_L10",
    "HOME_TOV_L10",
    "HOME_PLUS_MINUS_L10",
    "HOME_GAMES_PLAYED",
    "HOME_CURRENT_STREAK",
    # Rolling stats (away team)
    "AWAY_WIN_PCT_L10",
    "AWAY_PTS_L10",
    "AWAY_FG_PCT_L10",
    "AWAY_FG3_PCT_L10",
    "AWAY_REB_L10",
    "AWAY_AST_L10",
    "AWAY_STL_L10",
    "AWAY_BLK_L10",
    "AWAY_TOV_L10",
    "AWAY_PLUS_MINUS_L10",
    "AWAY_GAMES_PLAYED",
    "AWAY_CURRENT_STREAK",
    # Home/away splits
    "HOME_TEAM_HOME_WIN_PCT",
    "AWAY_TEAM_AWAY_WIN_PCT",
    # Rest factors
    "HOME_DAYS_REST",
    "HOME_IS_BACK_TO_BACK",
    "AWAY_DAYS_REST",
    "AWAY_IS_BACK_TO_BACK",
    # Head-to-head
    "H2H_HOME_WIN_PCT",
    "H2H_GAMES",
    # Elo ratings
    "HOME_ELO",
    "AWAY_ELO",
    "ELO_DIFF",
    # Differential features
    "WIN_PCT_DIFF",
    "PPG_DIFF",
    "REST_ADVANTAGE",
]


class ModelTrainer:
    """Trains and evaluates NBA game prediction models."""

    def __init__(self, model_type: Literal["logistic", "random_forest", "xgboost"] = "xgboost"):
        """
        Initialize the trainer.

        Args:
            model_type: Type of model to train
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = []

    def _create_model(self):
        """Create the model based on model_type."""
        if self.model_type == "logistic":
            return LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight="balanced",
            )
        elif self.model_type == "random_forest":
            return RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            )
        elif self.model_type == "xgboost":
            if not HAS_XGBOOST:
                print("XGBoost not installed, falling back to Random Forest")
                self.model_type = "random_forest"
                return self._create_model()
            return xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                use_label_encoder=False,
                eval_metric="logloss",
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def load_features(self, filepath: Optional[Path] = None) -> pd.DataFrame:
        """
        Load feature data from CSV.

        Args:
            filepath: Path to features CSV

        Returns:
            Features DataFrame
        """
        if filepath is None:
            filepath = get_processed_data_dir() / "features.csv"

        df = pd.read_csv(filepath)
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
        return df

    def prepare_data(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
    ) -> tuple:
        """
        Prepare data for training.

        Args:
            df: Features DataFrame
            test_size: Fraction of data to use for testing

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        # Determine available feature columns
        available_features = [col for col in FEATURE_COLUMNS if col in df.columns]
        self.feature_columns = available_features

        print(f"Using {len(available_features)} features")

        # Drop rows with missing values in features
        df_clean = df.dropna(subset=available_features + ["HOME_TEAM_WINS"])

        print(f"Training on {len(df_clean)} games (after removing incomplete rows)")

        X = df_clean[available_features].values
        y = df_clean["HOME_TEAM_WINS"].values

        # Time-based split (more realistic than random)
        # Use earlier games for training, later games for testing
        df_clean = df_clean.sort_values("GAME_DATE")
        split_idx = int(len(df_clean) * (1 - test_size))

        X_train = df_clean[available_features].iloc[:split_idx].values
        X_test = df_clean[available_features].iloc[split_idx:].values
        y_train = df_clean["HOME_TEAM_WINS"].iloc[:split_idx].values
        y_test = df_clean["HOME_TEAM_WINS"].iloc[split_idx:].values

        # Scale features
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        return X_train, X_test, y_train, y_test

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> None:
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training labels
        """
        print(f"Training {self.model_type} model...")

        self.model = self._create_model()
        self.model.fit(X_train, y_train)

        print("Training complete!")

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict:
        """
        Evaluate the model.

        Args:
            X_test: Test features
            y_test: Test labels

        Returns:
            Dictionary of evaluation metrics
        """
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob),
            "log_loss": log_loss(y_test, y_prob),
        }

        print("\n" + "=" * 50)
        print("Model Evaluation Results")
        print("=" * 50)
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1 Score:  {metrics['f1']:.4f}")
        print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
        print(f"Log Loss:  {metrics['log_loss']:.4f}")

        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=["Away Wins", "Home Wins"]))

        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(f"  Predicted:  Away  Home")
        print(f"  Actual Away: {cm[0][0]:4d}  {cm[0][1]:4d}")
        print(f"  Actual Home: {cm[1][0]:4d}  {cm[1][1]:4d}")

        return metrics

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance from the trained model.

        Returns:
            DataFrame with feature importances
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        if hasattr(self.model, "feature_importances_"):
            importances = self.model.feature_importances_
        elif hasattr(self.model, "coef_"):
            importances = np.abs(self.model.coef_[0])
        else:
            return pd.DataFrame()

        importance_df = pd.DataFrame({
            "feature": self.feature_columns,
            "importance": importances,
        }).sort_values("importance", ascending=False)

        return importance_df

    def save_model(self, filename: Optional[str] = None) -> Path:
        """
        Save the trained model to disk.

        Args:
            filename: Output filename

        Returns:
            Path to saved model
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"nba_model_{self.model_type}_{timestamp}.joblib"

        model_path = get_models_dir() / filename

        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "feature_columns": self.feature_columns,
            "model_type": self.model_type,
        }

        joblib.dump(model_data, model_path)
        print(f"Model saved to {model_path}")

        # Also save as "latest" for easy access
        latest_path = get_models_dir() / "latest_model.joblib"
        joblib.dump(model_data, latest_path)

        return model_path

    def load_model(self, filepath: Optional[Path] = None) -> None:
        """
        Load a trained model from disk.

        Args:
            filepath: Path to model file
        """
        if filepath is None:
            filepath = get_models_dir() / "latest_model.joblib"

        model_data = joblib.load(filepath)

        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.feature_columns = model_data["feature_columns"]
        self.model_type = model_data["model_type"]

        print(f"Loaded {self.model_type} model from {filepath}")

    def train_pipeline(
        self,
        features_df: Optional[pd.DataFrame] = None,
        test_size: float = 0.2,
    ) -> dict:
        """
        Run the full training pipeline.

        Args:
            features_df: Features DataFrame (loads from file if not provided)
            test_size: Fraction for testing

        Returns:
            Evaluation metrics
        """
        if features_df is None:
            features_df = self.load_features()

        X_train, X_test, y_train, y_test = self.prepare_data(features_df, test_size)

        self.train(X_train, y_train)

        metrics = self.evaluate(X_test, y_test)

        # Show feature importance
        importance_df = self.get_feature_importance()
        if not importance_df.empty:
            print("\nTop 10 Most Important Features:")
            print(importance_df.head(10).to_string(index=False))

        self.save_model()

        return metrics


if __name__ == "__main__":
    # Train all model types and compare
    for model_type in ["logistic", "random_forest", "xgboost"]:
        print(f"\n{'=' * 60}")
        print(f"Training {model_type.upper()} model")
        print("=" * 60)

        trainer = ModelTrainer(model_type=model_type)
        metrics = trainer.train_pipeline()
