"""
Cosmetic Formulation AI Design System
Run with: python run.py
"""
import os

# Prevent hermes-agent venv from leaking into project venv
if "PYTHONPATH" in os.environ:
    del os.environ["PYTHONPATH"]

import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=8800, reload=False)
