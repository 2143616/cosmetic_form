"""FastAPI application factory."""
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from app.config.settings import MODEL_DIR, DATA_DIR

BASE = Path(__file__).resolve().parent

app = FastAPI(title="化妆品配方 AI 设计系统", version="1.0.0")

# static files
app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")

# ensure dirs
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

# ── state (shared across routers via app.state) ─────────────────────
from app.engine.feature_engineering import FeatureEngineer
from app.engine.predictor import Predictor
from app.engine.ga_optimizer import GAOptimizer

@app.on_event("startup")
async def startup():
    import json
    db_path = DATA_DIR / "ingredient_db.json"
    if db_path.exists():
        ingredient_db = json.loads(db_path.read_text())
    else:
        ingredient_db = {}

    fe = FeatureEngineer(ingredient_db)
    predictor = Predictor(fe)
    optimizer = GAOptimizer(fe, predictor)

    app.state.featurizer = fe
    app.state.predictor = predictor
    app.state.optimizer = optimizer
    app.state.ingredient_db = ingredient_db
    app.state.optimize_tasks: dict = {}

# ── routers ─────────────────────────────────────────────────────────
from app.routers import pages, api_predict, api_optimize, api_config
app.include_router(pages.router)
app.include_router(api_predict.router)
app.include_router(api_optimize.router)
app.include_router(api_config.router)
