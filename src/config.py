"""Central configuration for the P02-C2 artifact (audit-cost-aware dynamic forecasting).

Everything that influences results is declared here. Decision thresholds of the pilot gate are
declared here *and* frozen (read-only record results/frozen_record/GATE_RECORD.json, written once by select.py) before any test-split evaluation.
"""
import os

HERE = os.path.dirname(os.path.realpath(__file__))
ART = os.path.dirname(HERE)
PROJ = os.path.dirname(ART)
DATA = os.environ.get("P02_DATA_DIR", os.path.join(ART, "data"))
RESULTS = os.path.join(ART, "results")
CACHE = os.path.join(ART, "cache")          # trained models + prepared arrays (regenerable)
FROZEN = os.environ.get("P02_FROZEN", os.path.join(RESULTS, "frozen"))  # validation-stage selections
# Immutable pre-test gate record (revision R5): written once, read-only, never rewritten by `select`.
GATE_RECORD = os.environ.get("P02_GATE_RECORD", os.path.join(RESULTS, "frozen_record", "GATE_RECORD.json"))
SELECT_UNIT_COSTS = os.environ.get("P02_SELECT_UC", os.path.join(RESULTS, "unit_costs.csv"))
GEN = os.path.join(ART, "output")
# Cost-table sensitivity runs: P02_TAG=<tag> re-prices the test stage with results/sens_<tag>/unit_costs.csv
# (selections and gate stay frozen) and writes every output under results/sens_<tag>/.
TAG = os.environ.get("P02_TAG", "")
OUT = os.path.join(RESULTS, f"sens_{TAG}") if TAG else RESULTS
UNIT_COSTS = os.path.join(OUT, "unit_costs.csv")
PERORIGIN = os.path.join(CACHE, f"perorigin{('_' + TAG) if TAG else ''}")

SEEDS = [0, 1, 2]                 # training seeds; audit/mask randomness derived from them
HORIZONS = [int(h) for h in os.environ.get("P02_HORIZONS", "24,96").split(",")]  # R5: Chronos extension uses H=24 only (CPU budget)
DELAY_MODES = ["0", "H"]          # extra pipeline delay delta in raw steps: 0 or H
AUDIT_P = [0.0, 0.05, 0.2, 1.0]   # prespecified audit probabilities (plan)
REGIMES = ["clean", "abrupt", "gradual"]
ALPHA = 0.1                        # nominal miscoverage (90% intervals)
CONTEXT = 336
N_BLOCKS = 8
D_MODEL = 256
EXPANSION = 2
ROUTE_DEPTHS = [2, 4]              # masked routes in the dynamic route set (plus small + full)
TOL = 0.02                         # validation tolerance: loss within 2% of full depth
TRAIN_STEPS = 2500
BATCH = 256
LR = 1e-3
LAYERDROP_KEEP = 0.7

# Dataset definitions. 'stride' = forecast-origin spacing in raw steps on val/test streams.
# 'season' = seasonal period used for the MASE scale (seasonal-naive in-sample MAE on train).
DATASETS = {
    "synthetic": dict(kind="synthetic", season=24, stride=2, split=(0.6, 0.2, 0.2)),
    "ETTh1": dict(kind="ett", file="ETTh1/ETTh1.csv", season=24, stride=1,
                  borders=(12 * 30 * 24, 4 * 30 * 24, 4 * 30 * 24), target="OT"),
    "ETTm1": dict(kind="ett", file="ETTm1/ETTm1.csv", season=96, stride=4,
                  borders=(12 * 30 * 96, 4 * 30 * 96, 4 * 30 * 96), target="OT"),
    "Electricity": dict(kind="electricity", season=24, stride=2, split=(0.7, 0.1, 0.2),
                        n_train_clients=20, n_eval_streams=3),
    "Weather": dict(kind="weather", season=144, stride=4, split=(0.7, 0.1, 0.2),
                    target="T (degC)"),
}
DATASETS["Mobile5G"] = dict(kind="mobile5g", season=1, stride=1, split=(0.7, 0.1, 0.2), n_traces=6)
DATASET_ORDER = ["synthetic", "ETTh1", "ETTm1", "Electricity", "Weather"]
REAL_DATASETS = ["ETTh1", "ETTm1", "Electricity", "Weather"]
# Post-freeze extensions (revision R5) run as separate tagged studies with their own frozen selections:
#   P02_DATASETS=Mobile5G (5G throughput traces) and/or P02_BACKBONE=chronos-bolt-small (pretrained TSFM).
if os.environ.get("P02_DATASETS"):
    DATASET_ORDER = os.environ["P02_DATASETS"].split(",")
    REAL_DATASETS = [d for d in DATASET_ORDER if d != "synthetic"]
BACKBONE = os.environ.get("P02_BACKBONE", "resmlp")
if BACKBONE.startswith("chronos"):
    N_BLOCKS = 6  # encoder blocks of Chronos-Bolt-small; routes are encoder prefixes (early exits)

# Test-stream shift injection (standardized units, applied to evaluation streams only).
SHIFT = dict(amp=1.5, level=1.0, noise_sd=0.3, abrupt_at=0.5, ramp=(0.25, 0.75), seed=777)
# Revision sensitivity (P02_SHIFT_NOISE=0): level/amplitude shift without added noise, so the local
# scale sigma-hat is not inflated and calibration is actually stressed (used with P02_TAG=nonoise).
if os.environ.get("P02_SHIFT_NOISE") is not None:
    SHIFT["noise_sd"] = float(os.environ["P02_SHIFT_NOISE"])

# Online calibration hyper-parameter grids (tuned on validation only).
QT_GAMMA_GRID = [0.01, 0.03, 0.1]   # quantile-tracker step (multiplied by val score quantile)
ACI_GAMMA_GRID = [0.002, 0.005, 0.02]
ACI_WINDOW = 500
SCALE_WIN = 48                     # trailing window for the local scale sigma_hat

# Pilot gate (frozen before test; copied verbatim to results/frozen_record/GATE_RECORD.json).
GATE = dict(
    description=("AuditRoute (p=0.05, delta=0, clean test stream) vs strongest validation-tuned "
                 "static/cascade comparator (lowest all-in CPU cost among static_best and cascade)."),
    cost_saving_min=0.15, mase_rel_max=0.02, is_rel_max=0.05, coverage_deficit_max=0.02,
    cells="REAL_DATASETS x HORIZONS (8 cells)", pass_rule="all four conditions in >=5 of 8 cells "
    "AND pooled mean cost saving >= 15%", audit_p=0.05, delay="0", regime="clean",
)
N_CELLS = len(REAL_DATASETS) * len(HORIZONS)
if TAG in ("mobile5g", "chronos"):
    # Post-freeze extensions (revision R5): the frozen 5-of-8 rule scaled to the study's cell count,
    # ceil(5/8 * n). Defined before the Chronos test stage; for Mobile5G (2 cells -> both cells) it was
    # defined AFTER its test stage (its record copies the 8-cell wording) and is reported as such.
    import math as _m
    GATE = dict(GATE, cells=f"REAL_DATASETS x HORIZONS ({N_CELLS} cells)",
                cells_min=int(_m.ceil(5 * N_CELLS / 8)),
                pass_rule=f"all four conditions in >={int(_m.ceil(5 * N_CELLS / 8))} of {N_CELLS} cells "
                          "AND pooled mean cost saving >= 15%")
GATE_CELLS_MIN = GATE.get("cells_min", 5)
N_BOOT = 1000
