"""
Artificial Neural Network (ANN) Model Engine for Indian Market Direction Prediction
Feed-Forward Multi-Layer Perceptron (MLP) with Purged Walk-Forward Time-Series Cross Validation.
"""

import os
import joblib
import logging
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.neural_network import MLPClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

logger = logging.getLogger(__name__)


class MarketDirectionPredictorModel:
    """
    Trains and validates a Simple Artificial Neural Network (ANN / MLP)
    to predict market direction (Bullish vs Bearish / Neutral) over forward horizons.
    """

    def __init__(self, model_dir: str = "models"):
        project_root = Path(__file__).resolve().parent.parent
        requested_dir = Path(model_dir)
        if not requested_dir.is_absolute():
            requested_dir = project_root / requested_dir
        requested_dir.mkdir(parents=True, exist_ok=True)

        # Some checkouts ship `models/` as read-only. Prefer it when writable,
        # then fall back to a per-user cache for newly trained models.
        self.model_dir = str(requested_dir)
        try:
            with tempfile.NamedTemporaryFile(prefix=".write-check-", dir=requested_dir):
                pass
        except OSError:
            cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
            cache_dir = cache_root / "bharatquant" / "models"
            cache_dir.mkdir(parents=True, exist_ok=True)
            try:
                with tempfile.NamedTemporaryFile(prefix=".write-check-", dir=cache_dir):
                    pass
            except OSError as exc:
                raise PermissionError(
                    f"Cannot write model files to {requested_dir} or cache directory {cache_dir}. "
                    "Choose a writable model directory."
                ) from exc

            self.model_dir = str(cache_dir)
            logger.warning(
                "Model directory %s is not writable; saving models to %s",
                requested_dir,
                cache_dir,
            )

        # Preserve access to models already shipped in a read-only project folder.
        self.model_read_dirs = list(dict.fromkeys([self.model_dir, str(requested_dir)]))
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median")
        self.ann_model: MLPClassifier = None
        self.feature_names: List[str] = []
        self.metrics: Dict[str, float] = {}
        self.feature_importances: Dict[str, float] = {}

    @staticmethod
    def build_ann_model(random_state: int = 42) -> MLPClassifier:
        """
        Constructs a Simple Feed-Forward Artificial Neural Network (ANN):
        - Input Layer: Multi-factor features
        - Hidden Layer 1: 64 Neurons (ReLU)
        - Hidden Layer 2: 32 Neurons (ReLU)
        - Regularization: L2 Weight Decay (alpha=0.01) + Early Stopping
        - Optimizer: Adam
        """
        return MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.01,
            batch_size=32,
            learning_rate="adaptive",
            learning_rate_init=0.001,
            max_iter=350,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=random_state
        )

    @staticmethod
    def _sanitize_name(name: str) -> str:
        """Convert a ticker or model tag into a filesystem-safe identifier."""
        return name.replace("^", "").replace("=", "_").replace(".", "_")

    def prepare_data(
        self,
        features_df: pd.DataFrame,
        feature_cols: List[str],
        label_col: str = "binary_label"
    ) -> Tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
        """
        Cleans, imputes, and scales features for neural network ingestion.
        Preserves strict chronological ordering.
        """
        valid_df = features_df.dropna(subset=[label_col]).copy()

        X_df = valid_df[feature_cols]
        y_series = valid_df[label_col].astype(int)

        X_imputed = self.imputer.fit_transform(X_df)
        X_scaled = self.scaler.fit_transform(X_imputed)

        self.feature_names = feature_cols
        return X_scaled, y_series.values, valid_df.index

    def train_and_validate(
        self,
        features_df: pd.DataFrame,
        feature_cols: List[str],
        label_col: str = "binary_label",
        n_splits: int = 5
    ) -> Dict[str, Any]:
        """
        Performs leakage-free purged walk-forward cross validation on the ANN
        (fitting imputer and scaler strictly inside each training fold) and
        then fits the final model on full history for live inference.
        """
        valid_df = features_df.dropna(subset=[label_col]).copy()
        X_raw = valid_df[feature_cols].to_numpy(dtype=float)
        y = valid_df[label_col].astype(int).to_numpy()
        self.feature_names = list(feature_cols)

        if len(X_raw) < 100:
            raise ValueError(f"Insufficient training samples ({len(X_raw)}). Need at least 100 rows.")

        # Purged walk-forward split (gap=1 prevents adjacent return overlap)
        tscv = TimeSeriesSplit(n_splits=n_splits, gap=1)
        fold_metrics = []

        logger.info(f"Initiating {n_splits}-fold walk-forward cross-validation using Simple ANN...")

        for fold, (train_idx, test_idx) in enumerate(tscv.split(X_raw)):
            y_train, y_test = y[train_idx], y[test_idx]
            if len(np.unique(y_train)) < 2:
                logger.warning("Skipping fold %d: training split contains only one class.", fold + 1)
                continue

            # Fit preprocessing strictly on the training fold to prevent lookahead leakage
            fold_imputer = SimpleImputer(strategy="median")
            fold_scaler = StandardScaler()
            X_train = fold_scaler.fit_transform(fold_imputer.fit_transform(X_raw[train_idx]))
            X_test = fold_scaler.transform(fold_imputer.transform(X_raw[test_idx]))

            ann_fold = self.build_ann_model(random_state=42 + fold)
            ann_fold.fit(X_train, y_train)

            preds = ann_fold.predict(X_test)
            probs = ann_fold.predict_proba(X_test)[:, 1]

            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, zero_division=0)
            rec = recall_score(y_test, preds, zero_division=0)
            f1 = f1_score(y_test, preds, zero_division=0)
            try:
                auc = roc_auc_score(y_test, probs)
            except ValueError:
                auc = 0.5

            fold_metrics.append({
                "fold": fold + 1,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "roc_auc": auc
            })

        if not fold_metrics:
            raise ValueError("Unable to evaluate any valid walk-forward fold (insufficient class diversity).")

        mean_acc = np.mean([m["accuracy"] for m in fold_metrics])
        mean_prec = np.mean([m["precision"] for m in fold_metrics])
        mean_rec = np.mean([m["recall"] for m in fold_metrics])
        mean_f1 = np.mean([m["f1"] for m in fold_metrics])
        mean_auc = np.mean([m["roc_auc"] for m in fold_metrics])

        self.metrics = {
            "cv_accuracy": round(float(mean_acc), 4),
            "cv_precision": round(float(mean_prec), 4),
            "cv_recall": round(float(mean_rec), 4),
            "cv_f1": round(float(mean_f1), 4),
            "cv_roc_auc": round(float(mean_auc), 4),
            "sample_count": len(X_raw),
            "model_type": "Simple ANN (Multi-Layer Perceptron: 64-32-1)"
        }

        logger.info(f"ANN Walk-Forward Results -> Accuracy: {mean_acc:.2%}, F1: {mean_f1:.2%}, AUC: {mean_auc:.2%}")

        # Fit final preprocessing and ANN on full history for live inference
        X, y, _ = self.prepare_data(features_df, feature_cols, label_col)
        self.ann_model = self.build_ann_model(random_state=42)
        self.ann_model.fit(X, y)

        # Compute ANN Feature Importance via Permutation Importance
        try:
            perm_res = permutation_importance(
                self.ann_model, X, y, n_repeats=5, random_state=42, n_jobs=-1
            )
            raw_importances = np.maximum(perm_res.importances_mean, 0.0)
            # If all zeros, fallback to input-hidden weight magnitude
            if raw_importances.sum() == 0:
                raw_importances = np.abs(self.ann_model.coefs_[0]).sum(axis=1)
            norm_importances = raw_importances / (raw_importances.sum() + 1e-9)
        except Exception:
            # Fallback: sum of absolute weights from input layer to first hidden layer
            raw_importances = np.abs(self.ann_model.coefs_[0]).sum(axis=1)
            norm_importances = raw_importances / (raw_importances.sum() + 1e-9)

        feat_imp_pairs = sorted(zip(self.feature_names, norm_importances), key=lambda x: x[1], reverse=True)
        self.feature_importances = {k: round(float(v), 5) for k, v in feat_imp_pairs}

        return {
            "metrics": self.metrics,
            "fold_metrics": fold_metrics,
            "top_features": list(self.feature_importances.items())[:15]
        }

    def save_model(self, ticker: str):
        """Save the trained ANN pipeline to disk."""
        clean_name = self._sanitize_name(ticker)
        filepath = os.path.join(self.model_dir, f"model_{clean_name}.joblib")
        payload = {
            "ann_model": self.ann_model,
            "scaler": self.scaler,
            "imputer": self.imputer,
            "feature_names": self.feature_names,
            "metrics": self.metrics,
            "feature_importances": self.feature_importances
        }
        joblib.dump(payload, filepath)
        logger.info(f"ANN model saved to {filepath}")

    def load_model(self, ticker: str) -> bool:
        """Load an existing trained ANN model pipeline from disk."""
        clean_name = self._sanitize_name(ticker)
        filename = f"model_{clean_name}.joblib"
        for directory in self.model_read_dirs:
            filepath = os.path.join(directory, filename)
            if not os.path.exists(filepath):
                continue

            try:
                payload = joblib.load(filepath)
                # Support both new 'ann_model' key and legacy 'ensemble' key
                self.ann_model = payload.get("ann_model", payload.get("ensemble"))
                self.scaler = payload["scaler"]
                self.imputer = payload["imputer"]
                self.feature_names = payload["feature_names"]
                self.metrics = payload["metrics"]
                self.feature_importances = payload["feature_importances"]
                logger.info("Loaded existing ANN model from %s", filepath)
                return True
            except Exception as e:
                logger.error("Error loading ANN model from %s: %s", filepath, e)
                return False
        return False

    def predict_latest(
        self,
        latest_features_row: pd.Series,
        confidence_threshold: float = 0.55
    ) -> Dict[str, Any]:
        """
        Run real-time probabilistic prediction through the trained ANN.
        """
        if self.ann_model is None:
            raise ValueError("ANN model has not been trained or loaded!")

        # Reindex features to ensure exact alignment
        feat_df = pd.DataFrame([latest_features_row.reindex(self.feature_names)], columns=self.feature_names)

        X_imp = self.imputer.transform(feat_df)
        X_scaled = self.scaler.transform(X_imp)

        # ANN probabilities: [Prob(Bearish), Prob(Bullish)]
        probs = self.ann_model.predict_proba(X_scaled)[0]
        prob_bearish = float(probs[0])
        prob_bullish = float(probs[1])

        # Directional assignment
        if prob_bullish >= confidence_threshold:
            signal = "BULLISH"
            confidence = prob_bullish
        elif prob_bearish >= confidence_threshold:
            signal = "BEARISH"
            confidence = prob_bearish
        else:
            signal = "NEUTRAL"
            confidence = max(prob_bullish, prob_bearish)

        return {
            "signal": signal,
            "confidence_pct": round(confidence * 100.0, 1),
            "prob_bullish": round(prob_bullish * 100.0, 1),
            "prob_bearish": round(prob_bearish * 100.0, 1)
        }


if __name__ == "__main__":
    from data_ingestion import IndianMarketDataLoader
    from factor_engine import IndianMarketFactorEngine

    loader = IndianMarketDataLoader()
    target_df, macro_df = loader.fetch_comprehensive_dataset("^NSEI", period="2y")

    engine = IndianMarketFactorEngine()
    features = engine.calculate_factors(target_df, macro_df)
    feat_cols = engine.get_feature_column_names(features)

    model_engine = MarketDirectionPredictorModel()
    results = model_engine.train_and_validate(features, feat_cols)
    print("ANN Validation Results:", results["metrics"])
    print("Top 5 Predictor Factors (ANN):", results["top_features"][:5])

    latest_row = features.iloc[-1]
    prediction = model_engine.predict_latest(latest_row)
    print("Latest Direction Prediction (ANN):", prediction)
