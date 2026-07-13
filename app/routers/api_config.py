"""Configuration API: manage ingredient DB, training, and parameter schemas."""
import json
import numpy as np
import pandas as pd
from fastapi import APIRouter, Request, HTTPException
from app.config.settings import INGREDIENT_DB_PATH, TRAINING_DATA_PATH, MODEL_DIR
from app.models.schemas import TrainRequest, TrainResponse
from app.engine.feature_engineering import FeatureEngineer
from app.engine.predictor import Predictor

router = APIRouter(prefix="/api", tags=["configuration"])


# ── ingredient DB ───────────────────────────────────────────────────
@router.get("/ingredients")
async def list_ingredients(request: Request):
    return request.app.state.ingredient_db


@router.put("/ingredients")
async def update_ingredients(request: Request):
    """Reload ingredient DB from file."""
    body = await request.json()
    INGREDIENT_DB_PATH.write_text(json.dumps(body, ensure_ascii=False, indent=2))

    fe = FeatureEngineer(body)
    predictor = Predictor(fe)

    from app.engine.ga_optimizer import GAOptimizer
    optimizer = GAOptimizer(fe, predictor)

    request.app.state.featurizer = fe
    request.app.state.predictor = predictor
    request.app.state.optimizer = optimizer
    request.app.state.ingredient_db = body

    return {"status": "ok", "n_ingredients": len(body)}


# ── training ────────────────────────────────────────────────────────
@router.post("/model/train", response_model=TrainResponse)
async def train_model(request: Request, body: TrainRequest):
    fe: FeatureEngineer = request.app.state.featurizer
    pred: Predictor = request.app.state.predictor

    if not TRAINING_DATA_PATH.exists():
        raise HTTPException(400, f"训练数据不存在: {TRAINING_DATA_PATH}")

    df = pd.read_csv(TRAINING_DATA_PATH)

    # separate concentration cols, process cols, and target cols
    ing_names = fe.ingredient_names
    conc_cols = [c for c in df.columns if c in ing_names]

    proc_keys = ["temp_water", "temp_oil", "homo_speed", "homo_time",
                 "cool_rate", "ph_target", "aging_hours"]
    proc_cols = [c for c in proc_keys if c in df.columns]

    target_names = body.target_names
    target_cols = [c for c in target_names if c in df.columns]

    if not target_cols:
        raise HTTPException(400, f"目标列 {body.target_names} 在数据中不存在，可用列: {list(df.columns)}")

    # build X
    X_list = []
    for _, row in df.iterrows():
        conc = {c: row[c] for c in conc_cols if pd.notna(row[c])}
        proc = {c: row[c] for c in proc_cols if pd.notna(row[c])}
        X_list.append(fe.transform(conc, proc))
    X = np.array(X_list)

    # build Y
    Y = df[target_cols].values.astype(np.float64)

    metrics = pred.train(X, Y, target_names=target_cols,
                         **(body.model_params or {}))

    # store target names for prediction API
    request.app.state._target_names = target_cols

    return TrainResponse(metrics=metrics, status="trained")


@router.post("/model/reload")
async def reload_model(request: Request):
    pred = request.app.state.predictor
    if pred.model_path.exists():
        pred.load()
        return {"status": "reloaded", "path": str(pred.model_path)}
    raise HTTPException(400, "模型文件不存在，请先训练")


# ── config schema ───────────────────────────────────────────────────
@router.get("/config/schema")
async def get_config_schema(request: Request):
    return {
        "ingredient_db": request.app.state.ingredient_db,
        "target_names": getattr(request.app.state, "_target_names", []),
        "model_loaded": request.app.state.predictor.is_loaded,
    }
