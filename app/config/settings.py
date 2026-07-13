"""System configuration and paths."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODEL_DIR = BASE_DIR / "models_saved"
CONFIG_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"

INGREDIENT_DB_PATH = DATA_DIR / "ingredient_db.json"
TRAINING_DATA_PATH = DATA_DIR / "training_data.csv"
DEFAULT_MODEL_PATH = MODEL_DIR / "xgb_model.pkl"

# GA defaults
GA_DEFAULTS = {
    "pop_size": 200,
    "n_generations": 100,
    "crossover_rate": 0.8,
    "mutation_rate": 0.1,
    "elite_size": 5,
    "early_stop_generations": 20,
    "early_stop_threshold": 0.01,
}
