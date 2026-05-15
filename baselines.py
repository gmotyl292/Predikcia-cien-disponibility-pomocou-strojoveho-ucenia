"""
baselines.py

Naívny model pre porovnanie s ML prístupmi.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional


class NaiveDaybackBaseline:

    LAG_COL = "lag_24h"

    def __init__(self, lag_col: str = "lag_24h"):
        self.lag_col = lag_col
        self._residuals: np.ndarray = np.array([])
        self.fitted = False

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "NaiveDaybackBaseline":

        if self.lag_col not in X_train.columns:
            raise ValueError(
                f"Stĺpec '{self.lag_col}' nenájdený. "
                f"Dostupné: {list(X_train.columns[:5])}..."
            )
        self._residuals = y_train.values - X_train[self.lag_col].values
        self.fitted = True
        print(
            f"    NaiveDayback: residual mean={self._residuals.mean():.3f}, "
            f"std={self._residuals.std():.3f}"
        )
        return self

    def predict_quantiles(
        self, X: pd.DataFrame, quantiles: List[float]
    ) -> Dict[float, np.ndarray]:
        """bid_τ = lag_24h + quantile(residuals, τ)"""
        if not self.fitted:
            raise RuntimeError("Model nie je natrénovaný.")
        lag_vals = X[self.lag_col].values
        return {tau: lag_vals + np.quantile(self._residuals, tau) for tau in quantiles}

    def __repr__(self):
        return f"NaiveDaybackBaseline(lag_col='{self.lag_col}')"


# pomocne funkcie


def run_baselines_on_fold(
    fold,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    quantiles: list,
) -> Dict[str, Dict]:
    baselines = {
        "naive_dayback": NaiveDaybackBaseline(),
    }

    predictions = {}

    for name, model in baselines.items():
        try:
            model.fit(X_train, y_train)
            predictions[name] = {
                "val": model.predict_quantiles(X_val, quantiles),
                "test": model.predict_quantiles(X_test, quantiles),
                "y_val": y_val.values,
                "y_test": y_test.values,
            }
            print(f"natrénovaný")
        except Exception as e:
            print(f"CHYBA: {e}")

    return predictions
