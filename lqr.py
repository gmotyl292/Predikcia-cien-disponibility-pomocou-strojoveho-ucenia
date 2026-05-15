"""
lqr.py

Implementácia modelu s LQR využíva triedu QuantileRegressor z~knižnice scikit-learn.
Najprv sa vstupné príznaky štandardizujú pomocou nástroja StandardScaler, čo je nevyhnutný
krok na zabezpečenie rovnomerného vplyvu L1-penalizácie na všetky koeficienty bez ohľadu na ich
pôvodnú mierku. Cieľová premenná sa pred trénovaním transformuje do logit priestoru,
čím predikčný rozsah modelu zodpovedá intervalu (-\infty, +\infty).
Pre každý kvantil sa trénuje samostatný regresný model, ktorý minimalizuje
penalizovanú stratovú funkciu.

Regularizačný parameter lambda sa ladí metódou prehľadávania mriežky (grid search)
spoločne pre všetky kvantily v~rámci daného foldu. Tento prístup vychádza z~predpokladu,
že relevantnosť jednotlivých prediktorov zostáva invariantná voči zvolenej kvantilovej hladine.
Ako selekčné kritérium pri ladení slúži priemerná pinball loss na validačnej sade.
Táto strata sa vyhodnocuje na reprezentatívnej podmnožine z~dolnej polovice kvantilov,
čo je zámerný krok, keďže práve nižšie ponuky sú z~hľadiska pravdepodobnosti
úspechu v~aukcii s mechanizmom pay-as-bid najdôležitejšie.

S~cieľom znížiť výpočtovú náročnosť algoritmu bolo zavedené stratifikované subsamplovanie.
Pre účely ladenia hyperparametrov sa z~trénovacej sady vyberie redukovaná podmnožina (najviac $5000$ pozorovaní).
Vzorky tejto mnoziny sú rovnomerne rozdelené podľa hodiny dňa,
aby sa zachoval sezónny profil cien. Po nájdení optimálnej hodnoty regularizačného parametra
prebieha finálny tréning modelov na celom dostupnom datasete. Kvôli prevencii voči prípadnému
výskytu kríženia kvantilov je aplikovaná post-hoc korekcia na výstupy modelu.
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from metrics import fix_crossing

# ──────────────────────────────────────────────────────────────────────────
# POMOCNÉ FUNKCIE
# ──────────────────────────────────────────────────────────────────────────


def _logit_transform(y, lo, hi, eps=1e-3):
    z = (np.asarray(y) - lo) / (hi - lo)
    z = np.clip(z, eps, 1 - eps)
    return np.log(z / (1 - z))


def _logit_inverse(z, lo, hi):
    p = 1.0 / (1.0 + np.exp(-np.asarray(z)))
    return p * (hi - lo) + lo


def _pinball_loss(y_true, y_pred, tau):
    u = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.where(u >= 0, tau * u, (tau - 1.0) * u)))


# ──────────────────────────────────────────────────────────────────────────
# LQR MODEL
# ──────────────────────────────────────────────────────────────────────────


class LQRModel:
    def __init__(
        self,
        alpha_grid: Optional[np.ndarray] = None,
        f_min: float = 0.0,
        f_max: float = 12.20,
        tuning_quantiles: Optional[List[float]] = None,
        solver: str = "highs-ipm",
        max_train_samples: Optional[int] = 5000,
    ):
        if alpha_grid is None:
            alpha_grid = np.logspace(-4, 0, 10)  # 10 hodnôt od 1e-4 po 1.0

        if tuning_quantiles is None:
            tuning_quantiles = [round(q, 2) for q in np.arange(0.05, 0.55, 0.05)]

        self.alpha_grid = np.asarray(alpha_grid)
        self.f_min = f_min
        self.f_max = f_max
        self.tuning_quantiles = tuning_quantiles
        self.solver = solver
        self.max_train_samples = max_train_samples

        self.best_alpha: Optional[float] = None
        self.tuning_history: Optional[pd.DataFrame] = None
        self.models: Dict[float, make_pipeline] = {}
        self.fitted = False

    # subsamplovanie
    def _subsample(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        rng_seed: int = 42,
    ):

        if self.max_train_samples is None or len(X) <= self.max_train_samples:
            return X, y

        rng = np.random.default_rng(rng_seed)

        # stratifikacia na zachovanie denneho profilu
        if hasattr(X.index, "hour"):
            strata = X.index.hour
        else:
            strata = np.arange(len(X)) % 24

        idx_selected = []
        unique_strata = np.unique(strata)
        samples_per_stratum = max(1, self.max_train_samples // len(unique_strata))

        for s in unique_strata:
            s_idx = np.where(strata == s)[0]
            n_take = min(len(s_idx), samples_per_stratum)
            chosen = rng.choice(s_idx, size=n_take, replace=False)
            idx_selected.extend(chosen)

        idx_selected = np.sort(idx_selected)[: self.max_train_samples]
        return X.iloc[idx_selected], y[idx_selected]

    def _fit_single_quantile(self, X, y_logit, tau, alpha):
        pipe = make_pipeline(
            StandardScaler(),
            QuantileRegressor(quantile=tau, alpha=alpha, solver=self.solver),
        )
        pipe.fit(X, y_logit)
        return pipe

    # ladenie alpha cez grid search na validačnej sade
    def tune(
        self,
        X_train: pd.DataFrame,
        y_train_logit: np.ndarray,
        X_val: pd.DataFrame,
        y_val_original: np.ndarray,
        verbose: bool = True,
    ) -> float:

        if verbose:
            print(
                f"  LQR ladenie α: {len(self.alpha_grid)} hodnôt × "
                f"{len(self.tuning_quantiles)} kvantilov"
            )

        X_tr_s, y_tr_s = self._subsample(X_train, y_train_logit)
        n_full, n_sub = len(X_train), len(X_tr_s)
        if verbose and n_sub < n_full:
            print(f"   Subsamplovanie: {n_full:,} → {n_sub:,} obs pre ladenie α")

        records = []
        for alpha in self.alpha_grid:
            val_losses = []
            for tau in self.tuning_quantiles:
                pipe = self._fit_single_quantile(X_tr_s, y_tr_s, tau, alpha)
                y_pred_logit = pipe.predict(X_val)
                y_pred = _logit_inverse(y_pred_logit, self.f_min, self.f_max)
                val_losses.append(_pinball_loss(y_val_original, y_pred, tau))

            records.append(
                {
                    "alpha": alpha,
                    "mean_pinball": float(np.mean(val_losses)),
                    "n_quantiles": len(self.tuning_quantiles),
                }
            )

        self.tuning_history = (
            pd.DataFrame(records).sort_values("alpha").reset_index(drop=True)
        )
        self.best_alpha = float(
            self.tuning_history.loc[
                self.tuning_history["mean_pinball"].idxmin(), "alpha"
            ]
        )

        if verbose:
            print(
                f" Najlepšie α = {self.best_alpha:.5f}  "
                f"(val pinball = "
                f"{self.tuning_history['mean_pinball'].min():.4f})"
            )

        return self.best_alpha

    # finalny fit na celom datasete s optimalnym alpha
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train_logit: np.ndarray,
        quantiles: List[float],
        X_val: Optional[pd.DataFrame] = None,
        y_val_original: Optional[np.ndarray] = None,
        verbose: bool = True,
    ) -> "LQRModel":
        if X_val is not None and y_val_original is not None:
            self.tune(X_train, y_train_logit, X_val, y_val_original, verbose=verbose)
        elif self.best_alpha is None:
            # Fallback: stred gridu
            self.best_alpha = float(self.alpha_grid[len(self.alpha_grid) // 2])
            if verbose:
                print(
                    f"   Nebola poskytnutá validácia, použijem α = {self.best_alpha:.5f}"
                )

        if verbose:
            print(
                f"    LQR finálny fit: {len(quantiles)} kvantilov @ α={self.best_alpha:.5f}"
            )
            print(
                f"    ℹ  Finálny fit používa PLNÝ tréningový set ({len(X_train):,} obs)"
            )

        self.models = {}
        for tau in quantiles:
            self.models[tau] = self._fit_single_quantile(
                X_train, y_train_logit, tau, self.best_alpha
            )

        self.fitted = True
        return self

    # predikcia kvantilov a aplikacia fix_crossing
    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Optional[List[float]] = None,
        apply_fix_crossing: bool = True,
    ) -> Dict[float, np.ndarray]:

        if not self.fitted:
            raise RuntimeError("Model nie je natrénovaný. Zavolaj .fit() najprv.")

        if quantiles is None:
            quantiles = sorted(self.models.keys())

        missing = [q for q in quantiles if q not in self.models]
        if missing:
            raise ValueError(
                f"Kvantily {missing} neboli natrenrovane. "
                f"Dostupné: {sorted(self.models.keys())}"
            )

        result = {}
        for tau in quantiles:
            y_pred_logit = self.models[tau].predict(X)
            result[tau] = _logit_inverse(y_pred_logit, self.f_min, self.f_max)

        if apply_fix_crossing and len(result) > 1:
            result = fix_crossing(result)

        return result

    # diagnostika kríženia kvantilov
    def get_coefficients(self, tau: float) -> pd.Series:
        if tau not in self.models:
            raise ValueError(f"Kvantil {tau} nebol trénovaný.")
        pipe = self.models[tau]
        qr = pipe.named_steps["quantileregressor"]
        feature_names = (
            pipe.feature_names_in_
            if hasattr(pipe, "feature_names_in_")
            else [f"x{i}" for i in range(len(qr.coef_))]
        )
        return pd.Series(qr.coef_, index=feature_names, name=f"coef_q{tau:.2f}")

    def get_feature_importance(self) -> pd.Series:
        if not self.fitted:
            raise RuntimeError("Model nie je natrénovaný.")
        series_list = []
        for tau, pipe in self.models.items():
            qr = pipe.named_steps["quantileregressor"]
            fnames = (
                list(pipe.feature_names_in_)
                if hasattr(pipe, "feature_names_in_")
                else [f"x{i}" for i in range(len(qr.coef_))]
            )
            series_list.append(
                pd.Series(np.abs(qr.coef_), index=fnames, name=f"tau_{tau:.2f}")
            )
        if not series_list:
            return pd.Series(dtype=float, name="importance")
        combined = pd.concat(series_list, axis=1).mean(axis=1)
        combined.name = "importance"
        return combined.sort_values(ascending=False)

    def crossing_rate(self, X: pd.DataFrame, fix_before: bool = False) -> float:
        preds = self.predict_quantiles(X, apply_fix_crossing=fix_before)
        taus = sorted(preds.keys())
        if len(taus) < 2:
            return 0.0
        pred_mat = np.column_stack([preds[tau] for tau in taus])
        crossings = np.any(np.diff(pred_mat, axis=1) < 0, axis=1)
        return float(crossings.mean())

    def __repr__(self):
        status = f"fitted  α={self.best_alpha:.5f}" if self.fitted else "not fitted"
        return f"LQRModel({status})"


# ──────────────────────────────────────────────────────────────────────────
# INTEGRÁCIA DO WALK-FORWARD PIPELINE
# ──────────────────────────────────────────────────────────────────────────


def run_lqr_on_fold(
    fold,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    quantiles: List[float],
    target_logit_col: str = "Marg_Price_logit",
    f_min: float = 0.0,
    f_max: float = 12.20,
    df_full: Optional[pd.DataFrame] = None,
    max_train_samples: Optional[int] = 5000,
    verbose: bool = True,
) -> Dict[str, Dict]:

    if df_full is not None and target_logit_col in df_full.columns:
        y_train_logit = df_full.iloc[fold.train_idx][target_logit_col].values
    else:
        y_train_logit = _logit_transform(y_train.values, f_min, f_max)

    model = LQRModel(f_min=f_min, f_max=f_max, max_train_samples=max_train_samples)
    model.fit(
        X_train=X_train,
        y_train_logit=y_train_logit,
        quantiles=quantiles,
        X_val=X_val,
        y_val_original=y_val.values,
        verbose=verbose,
    )

    preds_val = model.predict_quantiles(X_val, quantiles, apply_fix_crossing=True)
    preds_test = model.predict_quantiles(X_test, quantiles, apply_fix_crossing=True)

    return {
        "lqr": {
            "val": preds_val,
            "test": preds_test,
            "y_val": y_val.values,
            "y_test": y_test.values,
            "meta": {
                "best_alpha": model.best_alpha,
                "tuning_history": model.tuning_history,
                "tuning_quantiles": model.tuning_quantiles,
                "feature_importance": model.get_feature_importance(),
            },
        }
    }
