"""Prediction API: forward inference."""
from fastapi import APIRouter, Request
from app.models.schemas import PredictRequest, PredictResponse

router = APIRouter(prefix="/api", tags=["prediction"])


@router.post("/predict", response_model=PredictResponse)
async def predict(request: Request, body: PredictRequest):
    pred = request.app.state.predictor

    if not pred.is_loaded:
        return PredictResponse(
            predictions={"error": "模型未加载，请先训练模型"},
            feature_count=0, model_version="none"
        )

    y = pred.predict_one(body.concentrations, body.process)
    fe = request.app.state.featurizer

    target_names = pred.target_names or [f"output_{i}" for i in range(len(y))]

    result = {}
    for i, name in enumerate(target_names):
        if i < len(y):
            result[name] = round(float(y[i]), 4)

    return PredictResponse(
        predictions=result,
        feature_count=fe.n_features_total,
        model_version="xgb_v1"
    )


@router.get("/model/info")
async def model_info(request: Request):
    pred = request.app.state.predictor
    fe = request.app.state.featurizer
    return {
        "loaded": pred.is_loaded,
        "model_path": str(pred.model_path),
        "n_features": fe.n_features_total,
        "n_ingredients": fe.n_concentration_features,
        "ingredient_names": fe.ingredient_names,
        "target_names": pred.target_names,
    }
