"""
data_loader.py
"""

import pickle
import warnings
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

import config

warnings.filterwarnings("ignore")

SVK_HOLIDAYS = holidays.SK()


# ══════════════════════════════════════════════════════════════════════════
# TRANSFORMÁCIA TARGETU
# ══════════════════════════════════════════════════════════════════════════


def logit_transform(
    data: pd.Series, lo: float = None, hi: float = None, eps: float = 0.001
) -> pd.Series:
    if lo is None:
        lo = config.F_MIN
    if hi is None:
        hi = config.F_MAX
    z = (data - lo) / (hi - lo)
    z = z.clip(eps, 1 - eps)
    return np.log(z / (1 - z))


def logit_inverse(logit_data, lo: float = None, hi: float = None):
    if lo is None:
        lo = config.F_MIN
    if hi is None:
        hi = config.F_MAX
    z = 1.0 / (1.0 + np.exp(-np.asarray(logit_data)))
    return z * (hi - lo) + lo


# ══════════════════════════════════════════════════════════════════════════
# NAČÍTANIE DÁT
# ══════════════════════════════════════════════════════════════════════════


def load_raw_afrr(pkl_path: Path, direction: str = None) -> pd.DataFrame:
    """Načíta surový aFRR pickle a filtruje smer."""
    if direction is None:
        direction = config.DIRECTION

    with open(pkl_path, "rb") as f:
        df = pickle.load(f)

    df["Datetime"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str)
    )
    df = df[df["FlowDirection"] == direction].set_index("Datetime").sort_index().copy()

    daily_counts = df.groupby(df.index.date)["Marg_Price"].count()
    valid_days = daily_counts[daily_counts == 96].index
    df = df[df.index.normalize().isin(pd.DatetimeIndex(valid_days))]

    print(
        f"  aFRR ({direction}): {len(df):,} obs  "
        f"| {df.index[0].date()} → {df.index[-1].date()}"
    )
    return df


def load_external(excel_path: Path, df_afrr: pd.DataFrame) -> pd.DataFrame:
    df_ext = pd.read_excel(excel_path, index_col="Datetime", parse_dates=True)
    df_merged = df_afrr.merge(df_ext, left_index=True, right_index=True, how="left")
    df_merged = df_merged.ffill().bfill()
    print(f"  Externé dáta: {len(df_ext.columns)} stĺpcov pridaných")
    return df_merged


# ══════════════════════════════════════════════════════════════════════════
# FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════


def add_autoregressive_features(df):
    df["lag_24h"] = df["Marg_Price"].shift(96)
    df["lag_48h"] = df["Marg_Price"].shift(96 * 2)
    df["lag_72h"] = df["Marg_Price"].shift(96 * 3)
    df["lag_168h"] = df["Marg_Price"].shift(96 * 7)
    return df


def add_ema_features(df):
    lagged = df["Marg_Price"].shift(96)
    df["ema_24h"] = lagged.ewm(span=96, adjust=False).mean()
    df["ema_168h"] = lagged.ewm(span=96 * 7, adjust=False).mean()
    return df


def add_volatility_features(df):
    lag = df["lag_24h"]
    df["rolling_std_24h"] = lag.rolling(window=96, min_periods=1).std().fillna(0)
    df["rolling_std_7d"] = lag.rolling(window=96 * 7, min_periods=1).std().fillna(0)
    df["daily_max_24h"] = lag.rolling(window=96, min_periods=1).max()
    df["daily_min_24h"] = lag.rolling(window=96, min_periods=1).min()
    df["daily_range_24h"] = df["daily_max_24h"] - df["daily_min_24h"]
    return df


def add_momentum_features(df):
    df["diff1_24h"] = df["lag_24h"] - df["lag_48h"]
    df["diff2_24h"] = df["diff1_24h"] - (df["lag_48h"] - df["lag_72h"])
    return df


def add_calendar_features(df):
    df["hour_sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["day_sin"] = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df["day_cos"] = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df["slot"] = df.index.hour * 4 + df.index.minute // 15
    df["is_weekend"] = df.index.dayofweek.isin([5, 6]).astype(int)
    df["is_holiday"] = df.index.normalize().isin(SVK_HOLIDAYS).astype(int)
    df["Day_off"] = df[["is_weekend", "is_holiday"]].max(axis=1)
    df = df.drop(columns=["is_weekend", "is_holiday"])
    return df


def add_external_features(df):
    if "Demand" in df.columns:
        df["Demand_Lag"] = df["Demand"].shift(96)
    if "Uncontracted_power" in df.columns:
        df["Uncontracted_power_Lag"] = df["Uncontracted_power"].shift(96)
    if "DayAhead_Price_EUR" in df.columns:
        da_lag = df["DayAhead_Price_EUR"].shift(96)
        df["DA_price_lag_24h"] = da_lag
        df["DA_rolling_std_24h"] = da_lag.rolling(window=96).std()
        df["DA_price_rel_change"] = da_lag / da_lag.rolling(window=96 * 7).mean()
    for col in ["forecast_temp", "forecast_rad", "forecast_wind", "forecast_precip"]:
        if col not in df.columns:
            df[col] = 0.0
    return df


def build_features(df):
    df = add_autoregressive_features(df)
    df = add_ema_features(df)
    df = add_volatility_features(df)
    df = add_momentum_features(df)
    df = add_calendar_features(df)
    df = add_external_features(df)
    return df


# ══════════════════════════════════════════════════════════════════════════
# FINÁLNY DATASET
# ══════════════════════════════════════════════════════════════════════════

FEATURE_COLS = [
    "lag_24h",
    "lag_48h",
    "lag_72h",
    "lag_168h",
    "ema_24h",
    "ema_168h",
    "rolling_std_24h",
    "rolling_std_7d",
    "daily_max_24h",
    "daily_min_24h",
    "daily_range_24h",
    "diff1_24h",
    "diff2_24h",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "slot",
    "Day_off",
    "Demand_Lag",
    "Uncontracted_power_Lag",
    "DA_price_lag_24h",
    "DA_rolling_std_24h",
    "DA_price_rel_change",
    "forecast_temp",
    "forecast_rad",
    "forecast_wind",
    "forecast_precip",
]

TARGET_COL = "Marg_Price"
TARGET_LOGIT = "Marg_Price_logit"


def load_dataset(
    pkl_path: Path,
    excel_path: Path = None,
    direction: str = None,
    add_logit: bool = True,
    skip_first_days: int = 14,
) -> pd.DataFrame:
    if direction is None:
        direction = config.DIRECTION

    f_max = config.get_f_max(direction)
    f_min = 0.0

    dir_label = "aFRR−" if direction == "down" else "aFRR+"
    print(f"Načítavam dáta ({dir_label}, F_MAX={f_max})...")

    df = load_raw_afrr(pkl_path, direction=direction)

    if excel_path is not None and Path(excel_path).exists():
        df = load_external(excel_path, df)
    else:
        print("   Externý Excel nenájdený — meteorologické a trhové premenné = 0")

    print("Feature engineering...")
    df = build_features(df)

    if add_logit:
        df[TARGET_LOGIT] = logit_transform(df[TARGET_COL], lo=f_min, hi=f_max)

    available_features = [c for c in FEATURE_COLS if c in df.columns]
    missing_features = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_features:
        print(f"   Chýbajúce features: {missing_features}")

    keep_cols = available_features + [TARGET_COL]
    if add_logit:
        keep_cols += [TARGET_LOGIT]
    df = df[keep_cols].copy()

    before = len(df)
    df = df.dropna()
    after = len(df)
    print(f"  dropna: {before:,} → {after:,} (odstranil {before - after:,} riadkov)")

    if skip_first_days > 0:
        cutoff = df.index[0] + pd.Timedelta(days=skip_first_days)
        df = df[df.index >= cutoff]
        print(f"  Preskočených prvých {skip_first_days} dní → {len(df):,} obs zostalo")

    print(
        f"\n Dataset pripravený ({dir_label}): {len(df):,} obs | "
        f"{df.index[0].date()} → {df.index[-1].date()}"
    )
    print(f"   Features: {len(available_features)} stĺpcov")
    print(
        f"   Target:   mean={df[TARGET_COL].mean():.3f}  "
        f"std={df[TARGET_COL].std():.3f}  "
        f"[{df[TARGET_COL].min():.2f}, {df[TARGET_COL].max():.2f}]"
    )
    return df


if __name__ == "__main__":
    for d in ("down", "up"):
        config.set_direction(d)
        df = load_dataset(config.AFRR_PKL, config.EXCEL_FILE)
        print(
            f"\n{d}: {len(df):,} obs, target range "
            f"[{df[TARGET_COL].min():.2f}, {df[TARGET_COL].max():.2f}]"
        )
        logit_vals = logit_transform(df[TARGET_COL])
        recovered = logit_inverse(logit_vals)
        max_err = np.abs(recovered - df[TARGET_COL]).max()
        print(f"Logit round-trip max chyba: {max_err:.2e}\n")
