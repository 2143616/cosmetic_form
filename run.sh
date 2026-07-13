#!/usr/bin/env bash
# Cosmetic Formulation AI Design System
# Usage: bash run.sh
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source /home/hyl/miniconda3/etc/profile.d/conda.sh
conda activate cosmetic

export PYTHONPATH=""
cd "$SCRIPT_DIR"

python -c "import fastapi; import xgboost; print('✅ conda env cosmetic ready')"

uvicorn app.main:app --host 0.0.0.0 --port 8800
