"""
lgbm.py

Podobne ako pri modeloch LQR a~QRF, aj v~prípade LightGBM sa cieľová premenná pred trénovaním
transformuje do neohraničeného logit priestoru.
LightGBM pristupuje k~problematike kvantilovej regresie konštrukciou samostatného stromového
ansámblu pre každú požadovanú kvantilovú hladinu. Každý z~týchto modelov priamo minimalizuje
asymetrickú pinball stratu.Implementácia využíva stratégiu zdieľaných
hyperparametrov  s cieľom znížiť výpočtovu záťaž algoritmu.
Proces ladenia prostredníctvom knižnice Optuna \cite{optuna} prebieha výlučne na
jedinom reprezentatívnom kvantile $\tau = 0{,}10$. Výber tejto nízkej hladiny je opäť motivovaný
asymetriou rizika v~aukciách s~mechanizmom pay-as-bid. Nájdené optimálne hodnoty hyperparametrov
sa následne bez zmien aplikujú pri trénovaní modelov pre všetky ostatné kvantily.

Namiesto budovania ansámblu s~pevne stanoveným počtom stromov sa v~trénovacej slučke využíva
mechanizmus včasného zastavenia.
Proces učenia sa preruší, ak nedôjde k~zlepšeniu pinball straty počas definovaného počtu po sebe
nasledujúcich iterácií. Vďaka tomuto prístupu sa skutočný počet stromov vo finálnom modeli líši
v~závislosti od konkrétnej kvantilovej hladiny a~dátového foldu.

Vedľajším dôsledkom trénovania nezávislých modelov pre jednotlivé hladiny je strata
matematickej garancie monotónnosti predikcií. V~praxi dochádza k~javu kríženia kvantilových
kriviek vo veľkej časti 15-minútových intervalov. Na zabezpečenie monotónnosti odhadnutej distribúcie
sa preto na výstupy modelov aplikuje post-hoc korekcia.
"""

import warnings
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore", category=UserWarning)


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


def _fix_quantile_crossing(
    preds: Dict[float, np.ndarray],
) -> Dict[float, np.ndarray]:
    if len(preds) <= 1:
        return preds

    taus = sorted(preds.keys())
    pred_matrix = np.column_stack([preds[tau] for tau in taus])  # (n, n_q)
    fixed_matrix = np.sort(pred_matrix, axis=1)

    return {tau: fixed_matrix[:, j] for j, tau in enumerate(taus)}


# lgbm


class LGBMQuantileModel:
    """
    Kvantilový regresor založený na LightGBM.

    Parametre
    ---------
    representative_quantile : τ, na ktorom sa ladia HP.
    n_trials       : počet Optuna trialov.
    f_min, f_max   : hranice pre logit transformáciu.
    n_estimators_max : horná hranica počtu stromov (early stopping to prerobí).
    early_stopping_rounds : počet iterácií bez zlepšenia, po ktorých sa zastaví.
    random_state   : seed pre reprodukovateľnosť.
    """

    FIXED_PARAMS = {
        "objective": "quantile",
        "metric": "quantile",
        "boosting_type": "gbdt",
        "bagging_freq": 5,
        "verbose": -1,
        "n_jobs": -1,
    }

    def __init__(
        self,
        representative_quantile: float = 0.10,
        n_trials: int = 40,
        f_min: float = 0.0,
        f_max: float = 12.20,
        n_estimators_max: int = 800,
        early_stopping_rounds: int = 50,
        random_state: int = 42,
    ):
        self.representative_quantile = representative_quantile
        self.n_trials = n_trials
        self.f_min = f_min
        self.f_max = f_max
        self.n_estimators_max = n_estimators_max
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = random_state

        self.best_params: Optional[Dict] = None
        self.study: Optional[optuna.Study] = None

        self.models: Dict[float, lgb.LGBMRegressor] = {}
        self.best_iterations: Dict[float, int] = {}
        self.fitted = False

    # trening jedného modelu pre daný kvantil (s early stopping)
    def _fit_single(
        self,
        X_train: pd.DataFrame,
        y_train_logit: np.ndarray,
        X_val: pd.DataFrame,
        y_val_logit: np.ndarray,
        tau: float,
        params: Dict,
    ) -> Tuple[lgb.LGBMRegressor, int]:
        model = lgb.LGBMRegressor(
            **self.FIXED_PARAMS,
            alpha=tau,
            n_estimators=self.n_estimators_max,
            random_state=self.random_state,
            **params,
        )
        model.fit(
            X_train,
            y_train_logit,
            eval_set=[(X_val, y_val_logit)],
            eval_metric="quantile",
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        best_iter = model.best_iteration_ or self.n_estimators_max
        return model, best_iter

    #  navrhnute parametre
    @staticmethod
    def _suggest_params(trial: optuna.Trial) -> Dict:
        max_depth = trial.suggest_int("max_depth", 3, 10)
        num_leaves_high = min(127, 2**max_depth - 1)
        return {
            "max_depth": max_depth,
            "num_leaves": trial.suggest_int("num_leaves", 7, num_leaves_high),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 200, log=True
            ),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        }

    # ladenie
    def tune(
        self,
        X_train: pd.DataFrame,
        y_train_logit: np.ndarray,
        X_val: pd.DataFrame,
        y_val_logit: np.ndarray,
        y_val_original: np.ndarray,
        verbose: bool = True,
    ) -> Dict:

        tau = self.representative_quantile

        if verbose:
            print(f"      LGBM Optuna tuning: τ={tau:.2f}, " f"{self.n_trials} trialov")

        def objective(trial: optuna.Trial) -> float:
            params = self._suggest_params(trial)
            try:
                model, _ = self._fit_single(
                    X_train, y_train_logit, X_val, y_val_logit, tau, params
                )
                y_pred_logit = model.predict(X_val)
                y_pred = _logit_inverse(y_pred_logit, self.f_min, self.f_max)
                return _pinball_loss(y_val_original, y_pred, tau)
            except Exception as e:

                return float("inf")

        self.study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
        )
        self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        self.best_params = self.study.best_params

        if verbose:
            print(f"  Best val pinball (τ={tau:.2f}) = {self.study.best_value:.4f}")
            print(f"  Best HP: {self.best_params}")

        return self.best_params

    # finalny fit pre všetky kvantily
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train_logit: np.ndarray,
        quantiles: List[float],
        X_val: pd.DataFrame,
        y_val_logit: np.ndarray,
        y_val_original: Optional[np.ndarray] = None,
        tune_first: bool = True,
        verbose: bool = True,
    ) -> "LGBMQuantileModel":
        if tune_first and self.best_params is None:
            if y_val_original is None:
                raise ValueError(
                    "y_val_original musí byť poskytnuté pre ladenie HP "
                    "(pinball loss sa počíta v pôvodnom priestore cien)."
                )
            self.tune(
                X_train,
                y_train_logit,
                X_val,
                y_val_logit,
                y_val_original,
                verbose=verbose,
            )

        if self.best_params is None:
            raise RuntimeError("Chýbajú HP. Zavolaj .tune() alebo nastav .best_params.")

        if verbose:
            print(
                f"     LGBM finálny fit: {len(quantiles)} kvantilov "
                f"so zdieľanými HP"
            )

        self.models = {}
        self.best_iterations = {}
        for tau in quantiles:
            model, best_iter = self._fit_single(
                X_train,
                y_train_logit,
                X_val,
                y_val_logit,
                tau,
                self.best_params,
            )
            self.models[tau] = model
            self.best_iterations[tau] = best_iter

        if verbose:
            mean_iter = np.mean(list(self.best_iterations.values()))
            print(f"    ✓  Priemerný počet stromov (best_iteration): {mean_iter:.0f}")

        self.fitted = True
        return self

    # predikcia kvantilov
    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Optional[List[float]] = None,
        fix_crossing: bool = True,
    ) -> Dict[float, np.ndarray]:

        if not self.fitted:
            raise RuntimeError("Model nie je natrénovaný.")

        if quantiles is None:
            quantiles = sorted(self.models.keys())

        missing = [q for q in quantiles if q not in self.models]
        if missing:
            raise ValueError(
                f"Kvantily {missing} neboli natrénované. "
                f"Dostupné: {sorted(self.models.keys())}"
            )

        result = {}
        for tau in quantiles:
            y_pred_logit = self.models[tau].predict(X)
            result[tau] = _logit_inverse(y_pred_logit, self.f_min, self.f_max)

        if fix_crossing and len(result) > 1:
            result = _fix_quantile_crossing(result)

        return result

    # diagnostika
    def get_feature_importance(self, tau: float = 0.5) -> pd.Series:
        """Feature importance (split count) pre daný kvantil."""
        if tau not in self.models:
            raise ValueError(f"Kvantil {tau} nebol trénovaný.")
        m = self.models[tau]
        return pd.Series(
            m.feature_importances_,
            index=m.feature_name_,
            name=f"importance_q{tau:.2f}",
        ).sort_values(ascending=False)

    def get_feature_importance_mean(self) -> pd.Series:

        if not self.models:
            return pd.Series(dtype=float, name="importance")
        series_list = [
            pd.Series(m.feature_importances_, index=m.feature_name_, name=f"tau_{tau}")
            for tau, m in self.models.items()
        ]
        combined = pd.concat(series_list, axis=1).mean(axis=1)
        combined.name = "importance"
        return combined.sort_values(ascending=False)

    def get_tuning_history(self) -> pd.DataFrame:
        if self.study is None:
            return pd.DataFrame()
        return self.study.trials_dataframe()

    def crossing_rate(
        self,
        X: pd.DataFrame,
        fix_before: bool = False,
    ) -> float:
        preds = self.predict_quantiles(X, fix_crossing=fix_before)
        taus = sorted(preds.keys())
        if len(taus) < 2:
            return 0.0
        pred_mat = np.column_stack([preds[tau] for tau in taus])
        crossings = np.any(np.diff(pred_mat, axis=1) < 0, axis=1)
        return float(crossings.mean())

    def __repr__(self):
        if self.fitted:
            return (
                f"LGBMQuantileModel(fitted, "
                f"τ_rep={self.representative_quantile}, "
                f"n_quantiles={len(self.models)})"
            )
        return f"LGBMQuantileModel(not fitted)"


# ──────────────────────────────────────────────────────────────────────────
# INTEGRÁCIA DO WALK-FORWARD PIPELINE
# ──────────────────────────────────────────────────────────────────────────


def run_lgbm_on_fold(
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
    representative_quantile: float = 0.10,
    n_trials: int = 40,
    verbose: bool = True,
) -> Dict[str, Dict]:

    if df_full is not None and target_logit_col in df_full.columns:
        y_train_logit = df_full.iloc[fold.train_idx][target_logit_col].values
        y_val_logit = df_full.iloc[fold.val_idx][target_logit_col].values
    else:
        y_train_logit = _logit_transform(y_train.values, f_min, f_max)
        y_val_logit = _logit_transform(y_val.values, f_min, f_max)

    model = LGBMQuantileModel(
        representative_quantile=representative_quantile,
        n_trials=n_trials,
        f_min=f_min,
        f_max=f_max,
    )
    model.fit(
        X_train=X_train,
        y_train_logit=y_train_logit,
        quantiles=quantiles,
        X_val=X_val,
        y_val_logit=y_val_logit,
        y_val_original=y_val.values,
        verbose=verbose,
    )

    preds_val = model.predict_quantiles(X_val, quantiles, fix_crossing=True)
    preds_test = model.predict_quantiles(X_test, quantiles, fix_crossing=True)

    if verbose:
        cr_raw = model.crossing_rate(X_test, fix_before=False)
        cr_fix = model.crossing_rate(X_test, fix_before=True)
        print(
            f"    ℹ  Crossing rate: {cr_raw*100:.1f}% (raw) \u2192 {cr_fix*100:.1f}% (po sort)"
        )

    return {
        "lgbm": {
            "val": preds_val,
            "test": preds_test,
            "y_val": y_val.values,
            "y_test": y_test.values,
            "meta": {
                "best_params": model.best_params,
                "best_value_val_pinball": float(model.study.best_value),
                "representative_quantile": representative_quantile,
                "best_iterations": model.best_iterations,
                "tuning_history": model.get_tuning_history(),
                "feature_importance": model.get_feature_importance_mean(),
            },
        }
    }
