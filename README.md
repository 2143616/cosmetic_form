# 🧪 化妆品配方 AI 设计系统

基于 **大模型预测 + 遗传算法优化** 的智能配方设计平台。给定原料配比和工艺参数，AI 预测成品性能；给定目标性能，遗传算法自动搜索最优配方。

![main.png](main.png)
![predict.png](predict.png)
![optimize.png](optimize.png)

## 一句话讲清

把配方设计从"老师傅凭经验试错"变成"AI先算好，人再验证"。ML 模型替代反复实验，遗传算法替代手动调参。

## 核心思路

```
训练数据（500条合成配方）
      │
      ▼
┌─ 特征工程 ──────────────────────────────────────────┐
│  原料浓度(20维) + 加权理化性质(9维) + 工艺参数(7维)   │
│  → 36维数值特征向量                                  │
└──────────────────┬──────────────────────────────────┘
                   │
                   ▼
┌─ XGBoost 多输出回归 ────────────────────────────────┐
│  输入 36 维特征 → 输出 8 项性能指标                   │
│  粘度 | 稳定性 | 铺展性 | 油腻感 | 保湿率 | SPF | 刺激 | pH │
│  测试集 R²: 0.51–0.95                                │
└──────────────────┬──────────────────────────────────┘
                   │
                   ▼  用户设定优化目标 + 权重
┌─ 遗传算法 (GA) ─────────────────────────────────────┐
│  ┌─ 种群初始化: 随机生成 200 个配方                    │
│  ├─ 适应度评估: 调 ML 模型预测 → 按目标打分            │
│  ├─ 轮盘赌选择: 分高者更可能被选中（保持多样性）         │
│  ├─ SBX 交叉: 两个配方"生"出新配方                     │
│  ├─ 高斯变异: 随机微调某原料用量                       │
│  ├─ 精英保留: 每代最好的 5 个直接活到下一代             │
│  └─ 迭代 100 代 → 输出最优配方                         │
└─────────────────────────────────────────────────────┘
```

## 项目结构

```
cosmetic_form/
├── run.sh                         # 一键启动脚本
├── requirements.txt
├── cosmetic_form.html             # 详细设计文档（浏览器打开）
├── README.md                      # 本文件
├── data/
│   ├── ingredient_db.json         # 20种原料属性库（可自定义）
│   ├── training_data.csv          # 训练数据
│   └── generate_training_data.py  # 数据生成脚本
├── models_saved/                  # 训练好的模型文件
└── app/
    ├── main.py                    # FastAPI 应用入口
    ├── engine/
    │   ├── feature_engineering.py # 三级特征编码
    │   ├── predictor.py           # XGBoost 预测引擎
    │   ├── ga_optimizer.py        # 遗传算法 + 轮盘赌
    │   └── fitness.py             # 适应度函数
    ├── routers/
    │   ├── pages.py               # 页面路由
    │   ├── api_predict.py         # 正向预测 API
    │   ├── api_optimize.py        # 反向优化 API
    │   └── api_config.py          # 训练/配置 API
    ├── templates/                 # Jinja2 前端页面
    └── static/css/style.css       # 样式
```

## 快速开始

```bash
# 1. 启动
cd /home/hyl/project/cosmetic_form
bash run.sh

# 2. 打开浏览器
# http://localhost:8800

# 3. 首次使用：进入"参数配置"页 → 点击"训练模型"
# 4. 之后可用"正向预测"和"反向优化"
```

**环境要求**: conda env `cosmetic` (Python 3.11)，已在 `/home/hyl/miniconda3/envs/cosmetic`。

`run.sh` 自动完成 conda 激活、PYTHONPATH 隔离和服务启动。

## API 速览

| 端点 | 方法 | 用途 |
|------|------|------|
| `/api/predict` | POST | 提交配方 → 返回预测性能 |
| `/api/optimize` | POST | 提交优化目标 → 后台启动 GA |
| `/api/optimize/{id}/result` | GET | 轮询 GA 结果 |
| `/api/model/train` | POST | 用 CSV 数据训练/重训模型 |
| `/api/model/info` | GET | 模型状态 |
| `/api/ingredients` | GET | 原料库 |

## 正向预测示例

```bash
curl -X POST http://localhost:8800/api/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "concentrations": {"去离子水":70,"甘油":5,"角鲨烷":8,"甘油硬脂酸酯":2},
    "process": {"temp_water":75,"homo_speed":5000,"homo_time":10}
  }'
```

## 反向优化示例

```bash
curl -X POST http://localhost:8800/api/optimize \
  -H 'Content-Type: application/json' \
  -d '{
    "target_specs": [
      {"name":"viscosity_cP","type":"target_value","target":12000,"bounds":[500,50000],"weight":0.2},
      {"name":"stability_pct","type":"maximize","bounds":[0,100],"weight":0.3},
      {"name":"moisturization_pct","type":"maximize","bounds":[0,100],"weight":0.3},
      {"name":"greasiness","type":"minimize","bounds":[1,10],"weight":0.2}
    ],
    "ga_config": {"pop_size":100,"n_generations":50}
  }'
```

## 自定义你自己的配方体系

三个步骤适配任意产品类型：

1. **改原料库** — 编辑 `data/ingredient_db.json`，按模板添加你的原料和性质
2. **换训练数据** — 准备 CSV，列名是原料名 + 工艺参数 + 目标指标，替换 `data/training_data.csv`
3. **重新训练** — 在"参数配置"页填入目标列名，点"训练模型"

系统自动适配新的特征维度和输出目标，GA 优化器也会跟着变。

## 遗传算法参数调优

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `pop_size` | 200 | 种群大小，配方空间大时可增大 |
| `n_generations` | 100 | 迭代代数，收敛后可早停 |
| `crossover_rate` | 0.8 | 交叉概率 |
| `mutation_rate` | 0.1 | 每个基因变异概率 |
| `elite_size` | 5 | 每代保留的精英个体数 |

## 设计文档

详细设计思路（参数体系、特征工程、算法推导）见 `cosmetic_form.html`，浏览器直接打开。

## 技术栈

FastAPI + Jinja2 | XGBoost | NumPy | scikit-learn | 自实现遗传算法
