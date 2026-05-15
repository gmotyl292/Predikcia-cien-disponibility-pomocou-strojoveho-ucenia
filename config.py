"""
config.py
"""

from pathlib import Path
import numpy as np

# priecinnky
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"

# data
AFRR_PKL = DATA_DIR / "afrr_df.pkl"
EXCEL_FILE = DATA_DIR / "Cierny_Vah_Data.xlsx"

TARGET_COL = "Marg_Price"
TARGET_LOGIT_COL = "Marg_Price_logit"
TIMESTAMP_COL = "Datetime"

# regulacne stropy
PRICE_CAP_PLUS = 44.00
PRICE_CAP_MINUS = 12.20

# kvantily
QUANTILES = list(np.round(np.arange(0.05, 0.5 + 0.05, 0.05), 2))
QUANTILES_TUNING = [0.10, 0.20, 0.30, 0.40, 0.50]

# walk forward foldy
FOLD_DEFINITIONS = [
    ("2025-01-01", "2025-04-01", "2025-05-01", "2025-06-01"),
    ("2025-01-01", "2025-06-01", "2025-07-01", "2025-08-01"),
    ("2025-01-01", "2025-08-01", "2025-09-01", "2025-10-01"),
    ("2025-01-01", "2025-10-01", "2025-11-01", "2025-12-01"),
]
CAUSALITY_GAP_DAYS = 7


RANDOM_SEED = 42
N_OPTUNA_TRIALS = 60
USE_LOGIT_TRANSFORM = True

# vizualizacia
FIGURE_DPI = 150
FIGURE_FORMAT = "png"

MODEL_COLORS = {
    "naive_dayback": "#FF8800",
    "lqr": "#0a78c1",
    "qrf": "#09d15c",
    "lgbm": "#cb1905",
    "mlp": "#861ab1",
}

# smerovo zavisle premenne

DIRECTION = "down"
F_MIN = 0.0
F_MAX = PRICE_CAP_MINUS

DIRECTION_LABEL = "aFRR$^{-}$"
DIRECTION_LABEL_PLAIN = "aFRR−"

RESULTS_DIR = ROOT_DIR / "results" / DIRECTION
FIGURES_DIR = ROOT_DIR / "figures" / DIRECTION
FIGURES_COMPARE_DIR = ROOT_DIR / "figures" / "compare"


def set_direction(direction: str):
    global DIRECTION, F_MAX, F_MIN
    global DIRECTION_LABEL, DIRECTION_LABEL_PLAIN
    global RESULTS_DIR, FIGURES_DIR

    if direction not in ("up", "down"):
        raise ValueError(f"Neznámy smer: '{direction}'. Použite 'up' alebo 'down'.")

    DIRECTION = direction
    F_MIN = 0.0

    if direction == "down":
        F_MAX = PRICE_CAP_MINUS
        DIRECTION_LABEL = "aFRR$^{-}$"
        DIRECTION_LABEL_PLAIN = "aFRR−"
    else:
        F_MAX = PRICE_CAP_PLUS
        DIRECTION_LABEL = "aFRR$^{+}$"
        DIRECTION_LABEL_PLAIN = "aFRR+"

    RESULTS_DIR = ROOT_DIR / "results" / direction
    FIGURES_DIR = ROOT_DIR / "figures" / direction

    for d in [RESULTS_DIR, FIGURES_DIR, FIGURES_COMPARE_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def get_f_max(direction: str) -> float:
    return PRICE_CAP_MINUS if direction == "down" else PRICE_CAP_PLUS


def get_price_cap(direction: str) -> float:
    return get_f_max(direction)


for _d in [RESULTS_DIR, FIGURES_DIR, FIGURES_COMPARE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
