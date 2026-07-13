"""Page routes — Jinja2-rendered HTML."""
from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path

router = APIRouter(tags=["pages"])
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parent.parent / "templates"))


@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {"active": "home"})


# 默认配方（一份典型的水包油保湿乳，数据来自训练集第80号配方，各项均在校准范围内）
DEFAULT_CONCENTRATIONS = {
    "去离子水": 69.80, "甘油": 2.00, "丁二醇": 1.35, "透明质酸钠": 1.00,
    "卡波姆940": 0.0, "黄原胶": 1.00, "矿物油": 9.12, "角鲨烷": 2.58,
    "聚二甲基硅氧烷": 0.0, "辛酸/癸酸甘油三酯": 1.49, "甘油硬脂酸酯": 0.0,
    "鲸蜡硬脂醇聚醚-20": 2.18, "鲸蜡硬脂醇": 4.54, "烟酰胺": 0.0,
    "维生素E": 2.00, "苯氧乙醇": 0.45, "乙基己基甘油": 0.47,
    "EDTA-2Na": 0.06, "二氧化钛": 1.96, "甲氧基肉桂酸乙基己酯": 0.0,
}

@router.get("/predict", response_class=HTMLResponse)
async def predict_page(request: Request):
    db = request.app.state.ingredient_db
    return templates.TemplateResponse(request, "predict.html", {
        "active": "predict",
        "ingredients": db,
        "defaults": DEFAULT_CONCENTRATIONS,
    })


@router.get("/optimize", response_class=HTMLResponse)
async def optimize_page(request: Request):
    db = request.app.state.ingredient_db
    return templates.TemplateResponse(request, "optimize.html", {"active": "optimize", "ingredients": db})


@router.get("/config", response_class=HTMLResponse)
async def config_page(request: Request):
    db = request.app.state.ingredient_db
    return templates.TemplateResponse(request, "config.html", {"active": "config", "ingredients": db})


@router.get("/history", response_class=HTMLResponse)
async def history_page(request: Request):
    return templates.TemplateResponse(request, "history.html", {"active": "history"})
