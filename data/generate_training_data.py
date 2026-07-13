"""Generate synthetic training data for cosmetic formulation ML model.

Uses domain heuristics to produce realistic input-output pairs:
- Oil phase ratio → viscosity, greasiness
- Humectant content → moisturization
- Emulsifier HLB balance → stability
- Process parameters → texture, stability
- Active ingredients → efficacy metrics
"""
import numpy as np
import pandas as pd
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
DB_PATH = DATA_DIR / "ingredient_db.json"
OUT_PATH = DATA_DIR / "training_data.csv"

np.random.seed(42)
db = json.loads(DB_PATH.read_text())
ing_names = sorted(db.keys())

# ingredient categories
OIL_PHASE = {"矿物油", "角鲨烷", "聚二甲基硅氧烷", "辛酸/癸酸甘油三酯"}
EMULSIFIER = {"甘油硬脂酸酯", "鲸蜡硬脂醇聚醚-20", "鲸蜡硬脂醇"}
THICKENER = {"卡波姆940", "黄原胶"}
HUMECTANT = {"甘油", "丁二醇", "透明质酸钠"}
ACTIVE = {"烟酰胺", "维生素E", "二氧化钛", "甲氧基肉桂酸乙基己酯"}

N = 500  # number of synthetic recipes


def generate_recipe():
    """Generate one realistic cream formulation."""
    conc = {}

    # water = remainder to 100
    # oil phase 5-25%
    oil_ing = np.random.choice(list(OIL_PHASE), size=np.random.randint(1, 4), replace=False)
    oil_total = np.random.uniform(5, 25)
    oil_weights = np.random.dirichlet(np.ones(len(oil_ing))) * oil_total
    for ing, w in zip(oil_ing, oil_weights):
        if w > 0.5:
            conc[ing] = round(w, 2)

    # emulsifier 2-8%
    emul_ing = np.random.choice(list(EMULSIFIER), size=np.random.randint(2, 3), replace=False)
    emul_total = np.random.uniform(2, 8)
    emul_weights = np.random.dirichlet(np.ones(len(emul_ing))) * emul_total
    for ing, w in zip(emul_ing, emul_weights):
        if w > 0.2:
            conc[ing] = round(w, 2)

    # thickener 0.1-1.5%
    thick_ing = np.random.choice(list(THICKENER))
    conc[thick_ing] = round(np.random.uniform(0.1, 1.5), 2)

    # humectant 3-15%
    hum_ing = np.random.choice(list(HUMECTANT), size=np.random.randint(1, 4), replace=False)
    hum_total = np.random.uniform(3, 15)
    hum_weights = np.random.dirichlet(np.ones(len(hum_ing))) * hum_total
    for ing, w in zip(hum_ing, hum_weights):
        if w > 0.1:
            conc[ing] = round(w, 2)

    # active 1-10%
    act_ing = np.random.choice(list(ACTIVE), size=np.random.randint(0, 3), replace=False)
    if len(act_ing) > 0:
        act_total = np.random.uniform(1, 10)
        act_weights = np.random.dirichlet(np.ones(len(act_ing))) * act_total
        for ing, w in zip(act_ing, act_weights):
            if w > 0.05:
                conc[ing] = round(w, 2)

    # preservative + chelator
    conc["苯氧乙醇"] = round(np.random.uniform(0.3, 0.8), 2)
    conc["乙基己基甘油"] = round(np.random.uniform(0.1, 0.5), 2)
    if np.random.random() > 0.3:
        conc["EDTA-2Na"] = round(np.random.uniform(0.02, 0.15), 2)

    # water fills remainder
    used = sum(conc.values())
    if used < 100:
        conc["去离子水"] = round(100 - used, 2)

    return conc


def simulate_outputs(conc, proc):
    """Domain-heuristic simulation: input → output properties."""
    oil_total = sum(conc.get(i, 0) for i in OIL_PHASE)
    hum_total = sum(conc.get(i, 0) for i in HUMECTANT)
    thick_total = sum(conc.get(i, 0) for i in THICKENER)
    emul_total = sum(conc.get(i, 0) for i in EMULSIFIER)
    act_total = sum(conc.get(i, 0) for i in ACTIVE)

    hlb_num = 0
    hlb_denom = 0
    for ing in EMULSIFIER:
        p = db[ing].get("properties", {}) or {}
        hlb = p.get("hlb")
        if hlb is not None and ing in conc:
            hlb_num += hlb * conc[ing]
            hlb_denom += conc[ing]
    hlb_weighted = hlb_num / max(hlb_denom, 0.01)

    homo = proc.get("homo_speed", 5000)
    temp = proc.get("temp_water", 75)

    # viscosity (cP): thicker + oil + emulsifier → higher; high homo → lower
    viscosity = (2000 + thick_total * 15000 + oil_total * 300 + emul_total * 800
                 - (homo - 5000) / 5000 * 2000
                 + np.random.normal(0, 800))
    viscosity = np.clip(viscosity, 500, 50000)

    # stability (% no separation): HLB 6-12 is sweet spot
    hlb_penalty = abs(hlb_weighted - 9) * 3
    stability = (95 - hlb_penalty + thick_total * 5 + emul_total * 2
                 - (homo < 2000) * 10 + np.random.normal(0, 3))
    stability = np.clip(stability, 0, 100)

    # spreadability (1-10): oil + low viscosity → better spread
    spread = (5 + oil_total * 0.15 - viscosity / 10000
              + np.random.normal(0, 0.8))
    spread = np.clip(spread, 1, 10)

    # greasiness (1-10): oil phase, especially mineral oil
    mineral = conc.get("矿物油", 0)
    squalane = conc.get("角鲨烷", 0)
    grease = (2 + oil_total * 0.2 + mineral * 0.15 - squalane * 0.1
              + np.random.normal(0, 0.7))
    grease = np.clip(grease, 1, 10)

    # moisturization (%): humectants drive this
    moist = (30 + hum_total * 5 + conc.get("透明质酸钠", 0) * 50
             + np.random.normal(0, 5))
    moist = np.clip(moist, 0, 100)

    # SPF: TiO2 + OMC contribution
    tio2 = conc.get("二氧化钛", 0)
    omc = conc.get("甲氧基肉桂酸乙基己酯", 0)
    spf = (tio2 * 2 + omc * 1.5 + np.random.normal(0, 2))
    spf = np.clip(spf, 0, 60)

    # irritation index (0-21, lower better): actives increase
    irrit = (1 + act_total * 0.8 + conc.get("烟酰胺", 0) * 0.5
             + np.random.normal(0, 1.5))
    irrit = np.clip(irrit, 0, 21)

    # pH: set by process but affected by ingredients
    ph = proc.get("ph_target", 5.5) + conc.get("卡波姆940", 0) * 0.3 + np.random.normal(0, 0.2)

    return {
        "viscosity_cP": round(viscosity, 1),
        "stability_pct": round(stability, 1),
        "spreadability": round(spread, 1),
        "greasiness": round(grease, 1),
        "moisturization_pct": round(moist, 1),
        "spf": round(spf, 1),
        "irritation_index": round(irrit, 1),
        "ph": round(ph, 2),
    }


# ── generate ────────────────────────────────────────────────────────
rows = []
for _ in range(N):
    conc = generate_recipe()
    proc = {
        "temp_water": round(np.random.uniform(65, 85), 1),
        "temp_oil": round(np.random.uniform(65, 85), 1),
        "homo_speed": round(np.random.choice([2000, 3000, 4000, 5000, 6000, 8000])),
        "homo_time": round(np.random.uniform(3, 20), 1),
        "cool_rate": round(np.random.uniform(0.5, 3), 1),
        "ph_target": round(np.random.uniform(4.5, 7.0), 2),
        "aging_hours": round(np.random.choice([0, 24, 48, 72])),
    }
    outputs = simulate_outputs(conc, proc)

    row = {**conc, **proc, **outputs}
    rows.append(row)

df = pd.DataFrame(rows).fillna(0)
# ensure all ingredient columns exist
for ing in ing_names:
    if ing not in df.columns:
        df[ing] = 0.0

# reorder: ingredients → process → outputs
ing_cols = [c for c in ing_names if c in df.columns]
proc_cols = ["temp_water", "temp_oil", "homo_speed", "homo_time", "cool_rate", "ph_target", "aging_hours"]
out_cols = ["viscosity_cP", "stability_pct", "spreadability", "greasiness", "moisturization_pct", "spf", "irritation_index", "ph"]
other_cols = [c for c in df.columns if c not in ing_cols + proc_cols + out_cols]
df = df[ing_cols + proc_cols + out_cols + other_cols]

df.to_csv(OUT_PATH, index=False)
print(f"Generated {N} recipes → {OUT_PATH}")
print(f"Columns: {list(df.columns)}")
print(f"Output ranges:")
for c in out_cols:
    print(f"  {c}: [{df[c].min():.1f}, {df[c].max():.1f}] mean={df[c].mean():.1f}")
