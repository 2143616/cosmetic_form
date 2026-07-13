"""
Feature engineering pipeline: converts raw recipe + process params
into ML-ready feature vectors using three encoding levels.
"""
import numpy as np
from typing import List, Dict, Optional


class FeatureEngineer:
    """Encode cosmetic formulations into fixed-dimension feature vectors."""

    def __init__(self, ingredient_db: Dict[str, dict]):
        """
        Args:
            ingredient_db: {name: {category, bounds, properties: {mw, logP, hlb, ...}}}
        """
        self.db = ingredient_db
        self.ingredient_names = sorted(ingredient_db.keys())

        # Pre-compute property keys (union of all available properties)
        prop_keys = set()
        for info in ingredient_db.values():
            for k in (info.get("properties") or {}):
                prop_keys.add(k)
        self.prop_keys = sorted(prop_keys)

    @property
    def n_concentration_features(self) -> int:
        """Number of Level-1 features (one per ingredient)."""
        return len(self.ingredient_names)

    @property
    def n_property_features(self) -> int:
        """Number of Level-2 features (weighted properties + category sums)."""
        return len(self.prop_keys) + 6  # extra aggregates

    @property
    def n_process_features(self) -> int:
        """Number of Level-3 features (fixed set of process params)."""
        return 7  # temp_water, temp_oil, homo_speed, homo_time, cool_rate, ph_target, aging_hours

    @property
    def n_features_total(self) -> int:
        return self.n_concentration_features + self.n_property_features + self.n_process_features

    # ── level 1: concentration ──────────────────────────────────────
    def encode_concentrations(self, concentrations: Dict[str, float]) -> np.ndarray:
        """Return a vector of length n_ingredients; missing = 0.0."""
        vec = np.zeros(self.n_concentration_features, dtype=np.float32)
        for name, conc in concentrations.items():
            if name in self.db:
                idx = self.ingredient_names.index(name)
                vec[idx] = conc / 100.0  # normalise to [0,1]
        return vec

    # ── level 2: weighted properties + category aggregates ──────────
    def encode_properties(self, concentrations: Dict[str, float]) -> np.ndarray:
        """Compute concentration-weighted averages of ingredient properties."""
        total = sum(concentrations.values())
        if total == 0:
            return np.zeros(self.n_property_features, dtype=np.float32)

        features = []
        # weighted properties
        for pk in self.prop_keys:
            numerator = 0.0
            for name, conc in concentrations.items():
                info = self.db.get(name, {})
                prop = (info.get("properties") or {}).get(pk)
                if prop is not None:
                    numerator += prop * conc
            features.append(numerator / total if total > 0 else 0.0)

        # category sums
        cats = {"oil_phase": 0, "emulsifier": 0, "thickener": 0,
                "humectant": 0, "active": 0, "other": 0}
        for name, conc in concentrations.items():
            info = self.db.get(name, {})
            cat = info.get("category", "other").lower()
            if cat in cats:
                cats[cat] += conc
            else:
                cats["other"] += conc
        for c in ["oil_phase", "emulsifier", "thickener", "humectant", "active", "other"]:
            features.append(cats[c] / total)

        return np.array(features, dtype=np.float32)

    # ── level 3: process params ─────────────────────────────────────
    @staticmethod
    def encode_process(process: Dict[str, float]) -> np.ndarray:
        """Encode process parameters into a fixed-length vector."""
        keys = ["temp_water", "temp_oil", "homo_speed", "homo_time",
                "cool_rate", "ph_target", "aging_hours"]
        vec = np.zeros(len(keys), dtype=np.float32)
        for i, k in enumerate(keys):
            vec[i] = process.get(k, 0.0)
        return vec

    # ── full pipeline ───────────────────────────────────────────────
    def transform(self, concentrations: Dict[str, float],
                  process: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Full feature vector for one formulation."""
        process = process or {}
        l1 = self.encode_concentrations(concentrations)
        l2 = self.encode_properties(concentrations)
        l3 = self.encode_process(process)
        return np.concatenate([l1, l2, l3])

    def transform_batch(self, recipes: List[Dict]) -> np.ndarray:
        """Batch transform: list of {concentrations, process} -> (n, d)."""
        rows = []
        for r in recipes:
            rows.append(self.transform(
                r.get("concentrations", {}),
                r.get("process", {})
            ))
        return np.array(rows)

    def get_feature_names(self) -> List[str]:
        """Return human-readable feature names (for SHAP / diagnostics)."""
        names = []
        for ing in self.ingredient_names:
            names.append(f"conc_{ing}")
        for pk in self.prop_keys:
            names.append(f"weighted_{pk}")
        for c in ["oil_phase", "emulsifier", "thickener", "humectant", "active", "other"]:
            names.append(f"cat_sum_{c}")
        for k in ["temp_water", "temp_oil", "homo_speed", "homo_time",
                   "cool_rate", "ph_target", "aging_hours"]:
            names.append(f"proc_{k}")
        return names

    # ── helpers for GA ──────────────────────────────────────────────
    def decode_concentrations(self, conc_vec: np.ndarray) -> Dict[str, float]:
        """Inverse of encode_concentrations: [0..1] -> {name: %}."""
        result = {}
        for i, name in enumerate(self.ingredient_names):
            val = round(conc_vec[i] * 100, 4)
            if val > 0.001:
                result[name] = val
        return result

    def ingredient_bounds(self) -> List[tuple]:
        """Return [(low, high)] for each ingredient, normalised."""
        bounds = []
        for name in self.ingredient_names:
            info = self.db.get(name, {})
            b = info.get("bounds", [0, 100])
            bounds.append((b[0] / 100.0, b[1] / 100.0))
        return bounds

    def process_bounds(self) -> List[tuple]:
        """Return default process-parameter bounds."""
        return [
            (50.0, 95.0),    # temp_water
            (50.0, 95.0),    # temp_oil
            (500.0, 12000.0), # homo_speed
            (1.0, 30.0),     # homo_time
            (0.1, 5.0),      # cool_rate
            (3.0, 8.0),      # ph_target
            (0.0, 72.0),     # aging_hours
        ]
