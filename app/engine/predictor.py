"""
ML Prediction Engine: loads a trained model and exposes predict / train APIs.
V1 baseline uses XGBoost MultiOutputRegressor.
"""
import pickle
import json
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict
from sklearn.multioutput import MultiOutputRegressor
from sklearn.model_selection import train_test_split
import xgboost as xgb

from app.config.settings import DEFAULT_MODEL_PATH
from app.engine.feature_engineering import FeatureEngineer

META_PATH = DEFAULT_MODEL_PATH.parent / "model_meta.json"


class Predictor:
    """Surrogate model: formulation features → property predictions."""

    def __init__(self, featurizer: FeatureEngineer, model_path: Optional[Path] = None):
        self.fe = featurizer
        self.model_path = model_path or DEFAULT_MODEL_PATH
        self.model: Optional[MultiOutputRegressor] = None
        self.target_names: List[str] = []

        self.load()

    # ── persistence ─────────────────────────────────────────────────
    def load(self) -> None:
        if self.model_path.exists():
            with open(self.model_path, "rb") as f:
                self.model = pickle.load(f)
        if META_PATH.exists():
            meta = json.loads(META_PATH.read_text())
            self.target_names = meta.get("target_names", [])

    def save(self, target_names: Optional[List[str]] = None) -> None:
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump(self.model, f)
        if target_names:
            self.target_names = target_names
        META_PATH.write_text(json.dumps({"target_names": self.target_names}))

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    # ── inference ───────────────────────────────────────────────────
    def predict(self, X: np.ndarray) -> np.ndarray:
        """X: (n, d) features → Y: (n, t) predictions."""
        if not self.is_loaded:
            raise RuntimeError("Model not loaded — train or load first")
        return self.model.predict(X)

    def predict_one(self, concentrations: Dict[str, float],
                    process: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Convenience: single recipe → predictions (1-d array)."""
        X = self.fe.transform(concentrations, process).reshape(1, -1)
        return self.predict(X)[0]

    # ── training ────────────────────────────────────────────────────
    def train(self, X: np.ndarray, Y: np.ndarray,
              target_names: Optional[List[str]] = None,
              **kwargs) -> Dict:
        """Train XGBoost MultiOutputRegressor.
        Returns metrics dict with per-target R² / MAE.
        """
        X_tr, X_te, Y_tr, Y_te = train_test_split(X, Y, test_size=0.2, random_state=42) if len(X) >= 10 else (X, X, Y, Y)

        base = xgb.XGBRegressor(
            n_estimators=kwargs.get("n_estimators", 200),
            max_depth=kwargs.get("max_depth", 6),
            learning_rate=kwargs.get("learning_rate", 0.05),
            subsample=kwargs.get("subsample", 0.8),
            colsample_bytree=kwargs.get("colsample_bytree", 0.8),
            objective="reg:squarederror",
            verbosity=0,
            random_state=42,
        )
        self.model = MultiOutputRegressor(base)
        self.model.fit(X_tr, Y_tr)

        # evaluate
        Y_pred = self.model.predict(X_te)
        metrics = {"n_train": len(X_tr), "n_test": len(X_te)}

        target_names = target_names or [f"target_{i}" for i in range(Y.shape[1])]
        for i, name in enumerate(target_names):
            y_true, y_pred = Y_te[:, i], Y_pred[:, i]
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
            mae = np.mean(np.abs(y_true - y_pred))
            metrics[name] = {"r2": round(r2, 4), "mae": round(mae, 4)}

        self.save(target_names)
        return metrics
