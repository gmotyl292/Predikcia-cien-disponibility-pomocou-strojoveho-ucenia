"""
walk_forward.py
---------------
Walk-forward validácia s expanding window.
Generuje foldy vo formáte (train_idx, val_idx, test_idx).
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Iterator
from pathlib import Path

from config import FOLD_DEFINITIONS, CAUSALITY_GAP_DAYS, TIMESTAMP_COL


@dataclass
class Fold:

    fold_id: int
    train_start: str
    val_start: str
    test_start: str
    test_end: str

    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray

    @property
    def n_train(self):
        return len(self.train_idx)

    @property
    def n_val(self):
        return len(self.val_idx)

    @property
    def n_test(self):
        return len(self.test_idx)

    def summary(self) -> str:
        return (
            f"Fold {self.fold_id:02d} | "
            f"train: {self.train_start} → {self.val_start} ({self.n_train} obs) | "
            f"val:   {self.val_start} → {self.test_start} ({self.n_val} obs) | "
            f"test:  {self.test_start} → {self.test_end} ({self.n_test} obs)"
        )


import json, numpy as np


class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


class WalkForwardSplitter:

    def __init__(
        self,
        df: pd.DataFrame,
        timestamp_col: str = TIMESTAMP_COL,
        gap_days: int = CAUSALITY_GAP_DAYS,
    ):
        self.df = df.copy()
        self.gap = pd.Timedelta(days=gap_days)
        self.ts = timestamp_col

        if self.ts in df.columns:
            self.df[self.ts] = pd.to_datetime(self.df[self.ts])
            self.df = self.df.set_index(self.ts)
        elif not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError(
                f"DataFrame musí mať DatetimeIndex alebo stĺpec '{self.ts}'"
            )

    def _to_idx(self, start: str, end: str) -> np.ndarray:
        mask = (self.df.index >= start) & (self.df.index < end)
        return np.where(mask)[0]

    def get_folds(self, fold_defs: List[Tuple] = None) -> List[Fold]:

        if fold_defs is None:
            fold_defs = FOLD_DEFINITIONS

        folds = []
        for i, (tr_s, v_s, te_s, te_e) in enumerate(fold_defs):
            tr_e = pd.Timestamp(v_s) - self.gap

            train_idx = self._to_idx(tr_s, str(tr_e.date()))
            val_idx = self._to_idx(v_s, te_s)
            test_idx = self._to_idx(te_s, te_e)

            if len(train_idx) == 0 or len(val_idx) == 0 or len(test_idx) == 0:
                print(
                    f"  Fold {i+1}: prázdna časť — preskakujem. "
                    f"Skontroluj FOLD_DEFINITIONS a rozsah datasetu."
                )
                continue

            folds.append(
                Fold(
                    fold_id=i + 1,
                    train_start=tr_s,
                    val_start=v_s,
                    test_start=te_s,
                    test_end=te_e,
                    train_idx=train_idx,
                    val_idx=val_idx,
                    test_idx=test_idx,
                )
            )

        return folds

    def print_summary(self, fold_defs=None):
        folds = self.get_folds(fold_defs)
        total_train = sum(f.n_train for f in folds)
        print(f"Walk-forward splitter | {len(folds)} foldov")
        print(
            f"Dataset: {self.df.index[0].date()} → {self.df.index[-1].date()}"
            f" ({len(self.df):,} pozorovaní)"
        )
        print("─" * 80)
        for f in folds:
            print(f.summary())
        print("─" * 80)
        print(f"Celkové testovacie pozorovania: " f"{sum(f.n_test for f in folds):,}")
        return folds


def split_fold(
    df: pd.DataFrame, fold: Fold, target_col: str, feature_cols: List[str] = None
) -> Tuple:

    if feature_cols is None:
        feature_cols = [c for c in df.columns if c != target_col]

    data = df if isinstance(df.index, pd.DatetimeIndex) else df

    X_train = data.iloc[fold.train_idx][feature_cols]
    y_train = data.iloc[fold.train_idx][target_col]

    X_val = data.iloc[fold.val_idx][feature_cols]
    y_val = data.iloc[fold.val_idx][target_col]

    X_test = data.iloc[fold.test_idx][feature_cols]
    y_test = data.iloc[fold.test_idx][target_col]

    return X_train, y_train, X_val, y_val, X_test, y_test


def save_fold_predictions(
    fold: Fold,
    model_name: str,
    timestamps: pd.DatetimeIndex,
    y_true: np.ndarray,
    q_preds: dict,
    results_dir: Path,
    extra_meta: dict = None,
) -> Path:

    import json

    fold_dir = results_dir / f"fold_{fold.fold_id:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    df_out = pd.DataFrame({"y_true": y_true}, index=timestamps)
    for tau, pred in sorted(q_preds.items()):
        df_out[f"q_{tau:.2f}"] = pred

    out_path = fold_dir / f"predictions_{model_name}.parquet"
    df_out.to_parquet(out_path)

    meta = {
        "fold_id": fold.fold_id,
        "model": model_name,
        "train_start": fold.train_start,
        "val_start": fold.val_start,
        "test_start": fold.test_start,
        "test_end": fold.test_end,
        "n_train": fold.n_train,
        "n_val": fold.n_val,
        "n_test": fold.n_test,
        "quantiles": sorted(q_preds.keys()),
    }
    if extra_meta:
        meta.update(extra_meta)

    meta_path = fold_dir / f"metadata_{model_name}.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, cls=_NumpyEncoder)

    print(f"  💾 Uložené: {out_path.name} ({len(df_out):,} riadkov)")
    return out_path


def load_all_predictions(results_dir: Path, model_name: str) -> pd.DataFrame:

    dfs = []
    for fold_dir in sorted(results_dir.glob("fold_*")):
        path = fold_dir / f"predictions_{model_name}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            df["fold"] = int(fold_dir.name.split("_")[1])
            dfs.append(df)
    if not dfs:
        raise FileNotFoundError(
            f"Nenašli sa žiadne predikcie pre model '{model_name}' v {results_dir}"
        )
    return pd.concat(dfs).sort_index()
