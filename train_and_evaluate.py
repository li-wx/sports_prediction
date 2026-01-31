"""
Model Training, Evaluation, and Comparison Script

This script trains multiple models, performs hyperparameter tuning,
evaluates performance, and generates a comprehensive report.
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score, GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, log_loss, classification_report, confusion_matrix,
    brier_score_loss
)
from sklearn.calibration import calibration_curve
import joblib

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False


class EnsembleClassifier:
    """
    Ensemble model that combines predictions from multiple classifiers.
    Uses soft voting (averaging probabilities) for better calibrated predictions.
    """
    
    def __init__(self, models, weights=None, scalers=None):
        """
        Initialize ensemble with trained models.
        
        Args:
            models: List of (name, model) tuples
            weights: Optional weights for each model (defaults to equal)
            scalers: Dict mapping model name to scaler (or None)
        """
        self.models = models
        self.weights = weights if weights else [1.0] * len(models)
        self.scalers = scalers if scalers else {}
        
        # Normalize weights
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]
    
    def predict_proba(self, X):
        """Average probability predictions from all models."""
        proba_sum = None
        
        for (name, model), weight in zip(self.models, self.weights):
            # Apply scaler if needed
            X_scaled = X
            if name in self.scalers and self.scalers[name] is not None:
                X_scaled = self.scalers[name].transform(X)
            
            proba = model.predict_proba(X_scaled)
            
            if proba_sum is None:
                proba_sum = proba * weight
            else:
                proba_sum += proba * weight
        
        return proba_sum
    
    def predict(self, X):
        """Predict class labels based on averaged probabilities."""
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

# Paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)

# Feature columns - REDUCED SET (24 features - 50% reduction from 48)
# Kept features with importance > 0.01 plus key contextual features
FEATURE_COLUMNS_REDUCED = [
    # Core performance metrics (highest importance)
    "HOME_PLUS_MINUS_L10",
    "AWAY_PLUS_MINUS_L10",
    # Shooting efficiency
    "HOME_FG_PCT_L10", "HOME_FG3_PCT_L10",
    "AWAY_FG_PCT_L10", "AWAY_FG3_PCT_L10",
    # Key box score stats  
    "HOME_TOV_L10", "HOME_STL_L10", "HOME_PTS_L10",
    "AWAY_TOV_L10", "AWAY_REB_L10", "AWAY_PTS_L10",
    # Home/away context
    "HOME_TEAM_HOME_WIN_PCT",
    "AWAY_TEAM_AWAY_WIN_PCT",
    # Rest features (key fatigue indicators)
    "HOME_IS_BACK_TO_BACK",
    "AWAY_IS_BACK_TO_BACK",
    "AWAY_IS_3_IN_4",
    "HOME_REST_3_PLUS_DAYS",
    "REST_ADVANTAGE",
    # Head-to-head
    "H2H_HOME_WIN_PCT",
    # Elo ratings (ELO_DIFF is most important)
    "ELO_DIFF",
    # Differential features
    "PPG_DIFF",
    "WIN_PCT_DIFF",
]

# Feature columns - OPTIMIZED SET (30 features - removes only truly redundant features)
# Removes: duplicate rest features, games_played (correlated), individual ELO (keep diff)
FEATURE_COLUMNS_OPTIMIZED = [
    # Rolling stats (home team) - keep core stats
    "HOME_WIN_PCT_L10", "HOME_PTS_L10", "HOME_FG_PCT_L10", "HOME_FG3_PCT_L10",
    "HOME_REB_L10", "HOME_AST_L10", "HOME_STL_L10", "HOME_BLK_L10",
    "HOME_TOV_L10", "HOME_PLUS_MINUS_L10", "HOME_CURRENT_STREAK",
    # Rolling stats (away team)
    "AWAY_WIN_PCT_L10", "AWAY_PTS_L10", "AWAY_FG_PCT_L10", "AWAY_FG3_PCT_L10",
    "AWAY_REB_L10", "AWAY_AST_L10", "AWAY_STL_L10", "AWAY_BLK_L10",
    "AWAY_TOV_L10", "AWAY_PLUS_MINUS_L10", "AWAY_CURRENT_STREAK",
    # Home/away splits
    "HOME_TEAM_HOME_WIN_PCT", "AWAY_TEAM_AWAY_WIN_PCT",
    # Rest (simplified - removed duplicates like REST_1_DAY = IS_BACK_TO_BACK)
    "HOME_IS_BACK_TO_BACK", "HOME_IS_3_IN_4",
    "AWAY_IS_BACK_TO_BACK", "AWAY_IS_3_IN_4",
    # Head-to-head
    "H2H_HOME_WIN_PCT",
    # Elo (just the diff - individual values redundant)
    "ELO_DIFF",
    # Differentials (WIN_PCT_DIFF important per model)
    "WIN_PCT_DIFF", "PPG_DIFF", "REST_ADVANTAGE",
]

# Feature columns - FULL SET (48 features)
FEATURE_COLUMNS_FULL = [
    # Rolling stats (home team)
    "HOME_WIN_PCT_L10", "HOME_PTS_L10", "HOME_FG_PCT_L10", "HOME_FG3_PCT_L10",
    "HOME_REB_L10", "HOME_AST_L10", "HOME_STL_L10", "HOME_BLK_L10",
    "HOME_TOV_L10", "HOME_PLUS_MINUS_L10", "HOME_GAMES_PLAYED", "HOME_CURRENT_STREAK",
    # Rolling stats (away team)
    "AWAY_WIN_PCT_L10", "AWAY_PTS_L10", "AWAY_FG_PCT_L10", "AWAY_FG3_PCT_L10",
    "AWAY_REB_L10", "AWAY_AST_L10", "AWAY_STL_L10", "AWAY_BLK_L10",
    "AWAY_TOV_L10", "AWAY_PLUS_MINUS_L10", "AWAY_GAMES_PLAYED", "AWAY_CURRENT_STREAK",
    # Home/away splits
    "HOME_TEAM_HOME_WIN_PCT", "AWAY_TEAM_AWAY_WIN_PCT",
    # Rest factors (enhanced)
    "HOME_DAYS_REST", "HOME_IS_BACK_TO_BACK", "HOME_IS_3_IN_4", "HOME_IS_4_IN_5",
    "HOME_REST_1_DAY", "HOME_REST_2_DAYS", "HOME_REST_3_PLUS_DAYS",
    "AWAY_DAYS_REST", "AWAY_IS_BACK_TO_BACK", "AWAY_IS_3_IN_4", "AWAY_IS_4_IN_5",
    "AWAY_REST_1_DAY", "AWAY_REST_2_DAYS", "AWAY_REST_3_PLUS_DAYS",
    # Head-to-head
    "H2H_HOME_WIN_PCT", "H2H_GAMES",
    # Elo ratings
    "HOME_ELO", "AWAY_ELO", "ELO_DIFF",
    # Differential features
    "WIN_PCT_DIFF", "PPG_DIFF", "REST_ADVANTAGE",
]

# Use reduced features by default (can switch to FEATURE_COLUMNS_FULL for comparison)
FEATURE_COLUMNS = FEATURE_COLUMNS_OPTIMIZED  # 30 features - balanced


def load_data():
    """Load and prepare the feature data."""
    df = pd.read_csv(DATA_DIR / "features.csv")
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    
    # Filter to available features
    available_features = [col for col in FEATURE_COLUMNS if col in df.columns]
    print(f"Using {len(available_features)} features")
    
    # Drop rows with missing values
    df_clean = df.dropna(subset=available_features + ["HOME_TEAM_WINS"])
    print(f"Total games: {len(df_clean)}")
    
    return df_clean, available_features


def prepare_train_test_split(df, features, test_size=0.2):
    """Time-based train/test split."""
    df_sorted = df.sort_values("GAME_DATE")
    split_idx = int(len(df_sorted) * (1 - test_size))
    
    train_df = df_sorted.iloc[:split_idx]
    test_df = df_sorted.iloc[split_idx:]
    
    X_train = train_df[features].values
    X_test = test_df[features].values
    y_train = train_df["HOME_TEAM_WINS"].values
    y_test = test_df["HOME_TEAM_WINS"].values
    
    print(f"Training set: {len(X_train)} games")
    print(f"Test set: {len(X_test)} games")
    print(f"Training period: {train_df['GAME_DATE'].min().date()} to {train_df['GAME_DATE'].max().date()}")
    print(f"Test period: {test_df['GAME_DATE'].min().date()} to {test_df['GAME_DATE'].max().date()}")
    
    return X_train, X_test, y_train, y_test, train_df, test_df


def evaluate_model(model, X_test, y_test, model_name, scaler=None):
    """Evaluate model and return metrics."""
    if scaler:
        X_test_scaled = scaler.transform(X_test)
    else:
        X_test_scaled = X_test
    
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "log_loss": log_loss(y_test, y_prob),
        "brier_score": brier_score_loss(y_test, y_prob),
    }
    
    return metrics, y_pred, y_prob


def train_logistic_regression(X_train, y_train, scaler):
    """Train logistic regression with hyperparameter tuning."""
    print("\n" + "="*60)
    print("TRAINING: Logistic Regression")
    print("="*60)
    
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Hyperparameter grid
    param_grid = {
        'C': [0.01, 0.1, 1, 10],
        'penalty': ['l1', 'l2'],
        'solver': ['saga'],
        'max_iter': [2000],
    }
    
    model = LogisticRegression(random_state=42, class_weight='balanced')
    
    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)
    grid_search = GridSearchCV(model, param_grid, cv=tscv, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train_scaled, y_train)
    
    print(f"Best params: {grid_search.best_params_}")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_, scaler


def train_random_forest(X_train, y_train):
    """Train random forest with hyperparameter tuning."""
    print("\n" + "="*60)
    print("TRAINING: Random Forest")
    print("="*60)
    
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [5, 10, 15],
        'min_samples_split': [5, 10],
        'min_samples_leaf': [2, 5],
    }
    
    model = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
    
    tscv = TimeSeriesSplit(n_splits=5)
    grid_search = GridSearchCV(model, param_grid, cv=tscv, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best params: {grid_search.best_params_}")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def train_gradient_boosting(X_train, y_train):
    """Train gradient boosting with hyperparameter tuning."""
    print("\n" + "="*60)
    print("TRAINING: Gradient Boosting")
    print("="*60)
    
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1, 0.2],
        'min_samples_split': [5, 10],
    }
    
    model = GradientBoostingClassifier(random_state=42)
    
    tscv = TimeSeriesSplit(n_splits=5)
    grid_search = GridSearchCV(model, param_grid, cv=tscv, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best params: {grid_search.best_params_}")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def train_xgboost(X_train, y_train):
    """Train XGBoost with hyperparameter tuning."""
    print("\n" + "="*60)
    print("TRAINING: XGBoost")
    print("="*60)
    
    if not HAS_XGBOOST:
        print("XGBoost not available, skipping...")
        return None
    
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.05, 0.1, 0.2],
        'subsample': [0.8, 1.0],
        'colsample_bytree': [0.8, 1.0],
    }
    
    model = xgb.XGBClassifier(
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss',
    )
    
    tscv = TimeSeriesSplit(n_splits=5)
    grid_search = GridSearchCV(model, param_grid, cv=tscv, scoring='roc_auc', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best params: {grid_search.best_params_}")
    print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def get_feature_importance(model, features, model_name):
    """Extract feature importance from model."""
    # Handle ensemble model
    if isinstance(model, EnsembleClassifier):
        # Average feature importance from base models that have it
        importances = np.zeros(len(features))
        count = 0
        for name, base_model in model.models:
            if hasattr(base_model, 'feature_importances_'):
                importances += base_model.feature_importances_
                count += 1
            elif hasattr(base_model, 'coef_'):
                importances += np.abs(base_model.coef_[0])
                count += 1
        if count > 0:
            importances /= count
        else:
            return None
    elif hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return None
    
    importance_df = pd.DataFrame({
        'feature': features,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return importance_df


def generate_report(results, feature_importance_dict, test_df, predictions_dict):
    """Generate comprehensive evaluation report."""
    
    report = []
    report.append("=" * 80)
    report.append("NBA GAME PREDICTION - MODEL EVALUATION REPORT")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("=" * 80)
    
    # Dataset summary
    report.append("\n" + "=" * 80)
    report.append("1. DATASET SUMMARY")
    report.append("=" * 80)
    report.append(f"Total games in test set: {len(test_df)}")
    report.append(f"Test period: {test_df['GAME_DATE'].min().date()} to {test_df['GAME_DATE'].max().date()}")
    report.append(f"Home team win rate in test set: {test_df['HOME_TEAM_WINS'].mean()*100:.1f}%")
    report.append(f"Baseline accuracy (always predict home): {test_df['HOME_TEAM_WINS'].mean()*100:.1f}%")
    
    # Model comparison
    report.append("\n" + "=" * 80)
    report.append("2. MODEL PERFORMANCE COMPARISON")
    report.append("=" * 80)
    
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('roc_auc', ascending=False)
    
    report.append("\n┌" + "─" * 78 + "┐")
    report.append(f"│ {'Model':<25} {'Accuracy':>10} {'ROC-AUC':>10} {'F1':>10} {'Log Loss':>10} {'Brier':>10} │")
    report.append("├" + "─" * 78 + "┤")
    
    for _, row in results_df.iterrows():
        report.append(f"│ {row['model']:<25} {row['accuracy']:>10.4f} {row['roc_auc']:>10.4f} {row['f1']:>10.4f} {row['log_loss']:>10.4f} {row['brier_score']:>10.4f} │")
    
    report.append("└" + "─" * 78 + "┘")
    
    # Best model
    best_model = results_df.iloc[0]['model']
    report.append(f"\n★ Best Model: {best_model} (ROC-AUC: {results_df.iloc[0]['roc_auc']:.4f})")
    
    # Detailed metrics for each model
    report.append("\n" + "=" * 80)
    report.append("3. DETAILED MODEL METRICS")
    report.append("=" * 80)
    
    for _, row in results_df.iterrows():
        report.append(f"\n--- {row['model']} ---")
        report.append(f"  Accuracy:     {row['accuracy']:.4f} ({row['accuracy']*100:.1f}%)")
        report.append(f"  Precision:    {row['precision']:.4f}")
        report.append(f"  Recall:       {row['recall']:.4f}")
        report.append(f"  F1 Score:     {row['f1']:.4f}")
        report.append(f"  ROC-AUC:      {row['roc_auc']:.4f}")
        report.append(f"  Log Loss:     {row['log_loss']:.4f}")
        report.append(f"  Brier Score:  {row['brier_score']:.4f}")
    
    # Feature importance
    report.append("\n" + "=" * 80)
    report.append("4. FEATURE IMPORTANCE (Top 15 Features)")
    report.append("=" * 80)
    
    for model_name, importance_df in feature_importance_dict.items():
        if importance_df is not None:
            report.append(f"\n--- {model_name} ---")
            for i, row in importance_df.head(15).iterrows():
                bar_len = int(row['importance'] / importance_df['importance'].max() * 30)
                bar = "█" * bar_len
                report.append(f"  {row['feature']:<30} {row['importance']:.4f} {bar}")
    
    # Prediction confidence analysis
    report.append("\n" + "=" * 80)
    report.append("5. PREDICTION CONFIDENCE ANALYSIS")
    report.append("=" * 80)
    
    for model_name, (y_pred, y_prob) in predictions_dict.items():
        y_test = test_df['HOME_TEAM_WINS'].values
        
        # Accuracy by confidence level
        report.append(f"\n--- {model_name} ---")
        report.append("  Accuracy by Prediction Confidence:")
        
        confidence = np.maximum(y_prob, 1 - y_prob)
        
        bins = [(0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.0)]
        for low, high in bins:
            mask = (confidence >= low) & (confidence < high)
            if mask.sum() > 0:
                acc = accuracy_score(y_test[mask], y_pred[mask])
                report.append(f"    {low:.0%}-{high:.0%} confidence: {acc:.1%} accuracy ({mask.sum()} games)")
    
    # Model recommendations
    report.append("\n" + "=" * 80)
    report.append("6. RECOMMENDATIONS")
    report.append("=" * 80)
    
    best_row = results_df.iloc[0]
    baseline_acc = test_df['HOME_TEAM_WINS'].mean()
    improvement = (best_row['accuracy'] - baseline_acc) * 100
    
    report.append(f"\n• The {best_model} model achieves the best overall performance.")
    report.append(f"• Accuracy improvement over baseline (always predict home): +{improvement:.1f}%")
    report.append(f"• ROC-AUC of {best_row['roc_auc']:.4f} indicates good discrimination ability.")
    
    if best_row['roc_auc'] >= 0.65:
        report.append("• Model shows meaningful predictive power above random chance.")
    
    report.append("\n• Key predictive features:")
    if best_model in feature_importance_dict and feature_importance_dict[best_model] is not None:
        top_features = feature_importance_dict[best_model].head(5)['feature'].tolist()
        for feat in top_features:
            report.append(f"  - {feat}")
    
    report.append("\n• Potential improvements:")
    report.append("  - Add player-level features (injuries, matchups)")
    report.append("  - Include betting line data as features")
    report.append("  - Try ensemble of multiple models")
    report.append("  - Add more historical seasons for training")
    
    report.append("\n" + "=" * 80)
    report.append("END OF REPORT")
    report.append("=" * 80)
    
    return "\n".join(report)


def main():
    """Main training and evaluation pipeline."""
    print("NBA Game Prediction - Model Training & Evaluation")
    print("=" * 60)
    
    # Load data
    df, features = load_data()
    
    # Split data
    X_train, X_test, y_train, y_test, train_df, test_df = prepare_train_test_split(df, features)
    
    # Initialize scaler
    scaler = StandardScaler()
    
    # Train models
    models = {}
    scalers = {}
    
    # 1. Logistic Regression
    lr_model, lr_scaler = train_logistic_regression(X_train, y_train, StandardScaler())
    models['Logistic Regression'] = lr_model
    scalers['Logistic Regression'] = lr_scaler
    
    # 2. Random Forest
    rf_model = train_random_forest(X_train, y_train)
    models['Random Forest'] = rf_model
    scalers['Random Forest'] = None
    
    # 3. Gradient Boosting
    gb_model = train_gradient_boosting(X_train, y_train)
    models['Gradient Boosting'] = gb_model
    scalers['Gradient Boosting'] = None
    
    # 4. XGBoost
    xgb_model = None
    if HAS_XGBOOST:
        xgb_model = train_xgboost(X_train, y_train)
        if xgb_model:
            models['XGBoost'] = xgb_model
            scalers['XGBoost'] = None
    
    # 5. Ensemble Model (combine top models)
    print("\n" + "=" * 60)
    print("BUILDING: Ensemble Model")
    print("=" * 60)
    
    ensemble_models = [
        ('Logistic Regression', lr_model),
        ('Random Forest', rf_model),
    ]
    ensemble_scalers = {
        'Logistic Regression': lr_scaler,
        'Random Forest': None,
    }
    
    # Add XGBoost to ensemble if available
    if xgb_model is not None:
        ensemble_models.append(('XGBoost', xgb_model))
        ensemble_scalers['XGBoost'] = None
    
    # Weight models by their CV performance (approximate with equal weights initially)
    # You could also use cross-validation scores as weights
    ensemble = EnsembleClassifier(
        models=ensemble_models,
        weights=None,  # Equal weights
        scalers=ensemble_scalers
    )
    models['Ensemble'] = ensemble
    scalers['Ensemble'] = None  # Ensemble handles scaling internally
    
    print(f"Ensemble combines: {[name for name, _ in ensemble_models]}")
    
    # Evaluate all models
    print("\n" + "=" * 60)
    print("EVALUATING MODELS ON TEST SET")
    print("=" * 60)
    
    results = []
    predictions_dict = {}
    feature_importance_dict = {}
    
    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        metrics, y_pred, y_prob = evaluate_model(model, X_test, y_test, name, scalers.get(name))
        results.append(metrics)
        predictions_dict[name] = (y_pred, y_prob)
        feature_importance_dict[name] = get_feature_importance(model, features, name)
    
    # Generate and print report
    report = generate_report(results, feature_importance_dict, test_df, predictions_dict)
    print("\n" + report)
    
    # Save report
    report_path = PROJECT_ROOT / "model_evaluation_report.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"\nReport saved to: {report_path}")
    
    # Save best model
    results_df = pd.DataFrame(results).sort_values('roc_auc', ascending=False)
    best_model_name = results_df.iloc[0]['model']
    best_model = models[best_model_name]
    best_scaler = scalers.get(best_model_name)
    
    # For ensemble, store component models info
    if isinstance(best_model, EnsembleClassifier):
        model_data = {
            'model': best_model,
            'scaler': None,
            'feature_columns': features,
            'model_type': 'ensemble',
            'metrics': results_df.iloc[0].to_dict(),
            'component_models': [name for name, _ in best_model.models],
        }
    else:
        model_data = {
            'model': best_model,
            'scaler': best_scaler,
            'feature_columns': features,
            'model_type': best_model_name.lower().replace(' ', '_'),
            'metrics': results_df.iloc[0].to_dict(),
        }
    
    model_path = MODELS_DIR / "latest_model.joblib"
    joblib.dump(model_data, model_path)
    print(f"Best model ({best_model_name}) saved to: {model_path}")
    
    return results_df


if __name__ == "__main__":
    results = main()
