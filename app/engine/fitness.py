"""
Fitness functions: score predictions against user-defined optimization targets.
"""
import numpy as np
from typing import List, Dict


def compute_single_score(predicted: float, target_spec: Dict) -> float:
    """Score a single predicted value against its target specification."""
    ttype = target_spec.get("type", "target_value")
    low, high = target_spec.get("bounds", [0, 100])
    rng = high - low if high > low else 1.0

    if ttype == "target_value":
        target = target_spec.get("target", (low + high) / 2)
        err = abs(predicted - target)
        return max(0.0, 1.0 - err / (rng * 0.5 + 1e-8))
    elif ttype == "maximize":
        return max(0.0, min(1.0, (predicted - low) / (rng + 1e-8)))
    elif ttype == "minimize":
        return max(0.0, min(1.0, 1.0 - (predicted - low) / (rng + 1e-8)))
    else:
        return 0.0


def evaluate_fitness_vector(predictions: np.ndarray,
                             target_specs: List[Dict],
                             weights: List[float]) -> np.ndarray:
    """Vectorized fitness evaluation for a batch of predictions.

    Args:
        predictions: (n_samples, n_targets) from ML model.
        target_specs: list of target specifications.
        weights: list of importance weights, sum ≈ 1.0.

    Returns:
        fitness: (n_samples,) array of aggregate fitness scores [0, 1].
    """
    n_samples = predictions.shape[0]
    n_specs = len(target_specs)
    scores = np.zeros((n_samples, n_specs), dtype=np.float64)

    for j, spec in enumerate(target_specs):
        scores[:, j] = np.array([
            compute_single_score(float(predictions[i, j]), spec)
            for i in range(n_samples)
        ])

    w = np.array(weights, dtype=np.float64)
    w = w / w.sum()  # normalise
    return (scores @ w)
