"""Optimization API: GA-based reverse formulation."""
import uuid
import threading
from fastapi import APIRouter, Request, HTTPException
from app.models.schemas import OptimizeRequest, OptimizeResponse, OptimizeResult, TargetSpec
from app.engine.ga_optimizer import GAResult, GAConfig

router = APIRouter(prefix="/api", tags=["optimization"])


def _run_ga_task(task_id: str, request: Request, body: OptimizeRequest):
    """Background GA execution."""
    try:
        opt = request.app.state.optimizer
        fe = request.app.state.featurizer

        target_specs = [s.model_dump() for s in body.target_specs]
        weights = [s.weight for s in body.target_specs]

        # normalise weights
        w_sum = sum(weights)
        weights = [w / w_sum for w in weights] if w_sum > 0 else [1.0 / len(weights)] * len(weights)

        ga_cfg = GAConfig(**(body.ga_config or {}))

        result: GAResult = opt.run(target_specs, weights, config=ga_cfg)

        request.app.state.optimize_tasks[task_id] = {
            "status": "completed",
            "result": result,
            "target_names": [s.name for s in body.target_specs],
        }
    except Exception as e:
        request.app.state.optimize_tasks[task_id] = {"status": "failed", "error": str(e)}


@router.post("/optimize", response_model=OptimizeResponse)
async def start_optimize(request: Request, body: OptimizeRequest):
    pred = request.app.state.predictor
    if not pred.is_loaded:
        raise HTTPException(400, "模型未加载，请先训练模型")

    task_id = str(uuid.uuid4())[:8]
    request.app.state.optimize_tasks[task_id] = {"status": "running"}

    t = threading.Thread(target=_run_ga_task, args=(task_id, request, body), daemon=True)
    t.start()

    return OptimizeResponse(task_id=task_id, status="started")


@router.get("/optimize/{task_id}")
async def get_optimize_status(request: Request, task_id: str):
    task = request.app.state.optimize_tasks.get(task_id)
    if not task:
        raise HTTPException(404, "任务不存在")
    if task["status"] == "running":
        return {"task_id": task_id, "status": "running"}
    if task["status"] == "failed":
        return {"task_id": task_id, "status": "failed", "error": task["error"]}
    return {"task_id": task_id, "status": "completed"}


@router.get("/optimize/{task_id}/result", response_model=OptimizeResult)
async def get_optimize_result(request: Request, task_id: str):
    task = request.app.state.optimize_tasks.get(task_id)
    if not task or task["status"] != "completed":
        raise HTTPException(404, "结果尚未就绪")
    r = task["result"]
    return OptimizeResult(
        task_id=task_id, status="completed",
        best_concentrations=r.best_concentrations,
        best_process=r.best_process,
        best_fitness=r.best_fitness,
        best_predictions=r.best_predictions,
        target_names=task["target_names"],
        history=r.history,
    )
