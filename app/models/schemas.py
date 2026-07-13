"""Pydantic schemas for API requests/responses."""
from pydantic import BaseModel, Field
from typing import Dict, List, Optional


# ── ingredient ──────────────────────────────────────────────────────
class IngredientInfo(BaseModel):
    name: str
    category: str
    bounds: List[float]  # [min%, max%]
    properties: Dict[str, Optional[float]] = {}
    description: str = ""


# ── parameter config ────────────────────────────────────────────────
class ParamDef(BaseModel):
    name: str
    category: str = ""
    type: str = "continuous"  # continuous | discrete | categorical
    unit: str = ""
    bounds: List[float] = [0, 100]
    default: float = 0.0
    required: bool = False
    properties: Dict[str, Optional[float]] = {}


class TargetSpec(BaseModel):
    name: str
    type: str = "target_value"  # target_value | maximize | minimize
    unit: str = ""
    bounds: List[float] = [0, 100]
    target: Optional[float] = None
    weight: float = 0.2


class FormulaConfig(BaseModel):
    recipe_name: str = "自定义配方"
    input_params: List[ParamDef] = []
    process_params: List[ParamDef] = []
    output_params: List[TargetSpec] = []


# ── prediction ──────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    concentrations: Dict[str, float] = Field(..., description="{原料名: 百分比}")
    process: Dict[str, float] = Field(default_factory=dict)


class PredictResponse(BaseModel):
    predictions: Dict[str, float]
    feature_count: int
    model_version: str = ""


# ── optimization ────────────────────────────────────────────────────
class OptimizeRequest(BaseModel):
    target_specs: List[TargetSpec]
    ga_config: Optional[Dict] = None


class OptimizeResponse(BaseModel):
    task_id: str
    status: str = "started"


class OptimizeResult(BaseModel):
    task_id: str
    status: str
    best_concentrations: Dict[str, float]
    best_process: Dict[str, float]
    best_fitness: float
    best_predictions: List[float]
    target_names: List[str]
    history: List[Dict]


# ── training ────────────────────────────────────────────────────────
class TrainRequest(BaseModel):
    target_names: List[str]
    model_params: Optional[Dict] = None


class TrainResponse(BaseModel):
    metrics: Dict
    status: str
