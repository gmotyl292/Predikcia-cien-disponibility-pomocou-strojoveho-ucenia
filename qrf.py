"""
qrf.py

Implementácia modelu QRF využíva triedu RandomForestQuantileRegressor z~knižnice sklearn_quantile.
Podobne ako pri modeli LQR, aj v~tomto prípade sa cieľová premenná pred trénovaním transformuje
do neohraničeného logit priestoru. Výhodou tohto prístupu je jeho algoritmická efektivita:
z~jediného natrénovaného lesa je možné extrahovať predikcie
pre ľubovoľný kvantil bez nutnosti konštruovať separátne modely
pre každú hladinu. Navyše, vďaka vnútornej štruktúre odhadu podmienenej distribučnej
funkcie je garantovaná monotónnosť predikcií, čím sa model prirodzene
vyhýba anomáliám v~podobe kríženia kvantilov.

Optimalizácia hyperparametrov prebieha prostredníctvom knižnice Optuna.
Optimalizačný priestor zahŕňa kľúčové štrukturálne parametre lesa, ako sú počet a~maximálna
hĺbka stromov, minimálne počty pozorovaní pre štiepenie a~tvorbu listov,
či podiel náhodne vyberaných prediktorov. Ako selekčné kritérium slúži priemerná pinball strata
na validačnej sade, vyhodnocovaná naprieč ladiacou podmnožinou dolných kvantilov.
Skutočnosť, že predikcie pre celú ladiacu množinu možno získať jediným prechodom štruktúrou lesa,
tento optimalizačný proces významne urýchľuje.

Rovnako ako pri modeli LQR sa aj v~tomto prípade využíva stratifikované subsamplovanie
na zníženie výpočtovej náročnosti ladenia. Namiesto plného trénovacieho datasetu sa
pre každú iteráciu pracuje s~redukovanou podmnožinou (najviac 8000 pozorovaní),
pričom vzorky sú rovnomerne rozdelené podľa hodiny dňa.
"""

import warnings
from typing import Dict, List, Optional

import numpy as np
import optuna
import pandas as pd
from sklearn_quantile import RandomForestQuantileRegressor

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


# ──────────────────────────────────────────────────────────────────────────
# QRF MODEL
# ──────────────────────────────────────────────────────────────────────────


class QRFQuantileModel:

    MAX_FEATURES_OPTIONS = ["sqrt", "log2", 0.5]

    def __init__(
        self,
        n_trials: int = 40,
        tuning_quantiles: Optional[List[float]] = None,
        f_min: float = 0.0,
        f_max: float = 12.20,
        max_train_samples: Optional[int] = 8000,
        random_state: int = 42,
    ):
        if tuning_quantiles is None:
            tuning_quantiles = [round(q, 2) for q in np.arange(0.05, 0.55, 0.05)]

        self.n_trials = n_trials
        self.tuning_quantiles = tuning_quantiles
        self.f_min = f_min
        self.f_max = f_max
        self.max_train_samples = max_train_samples
        self.random_state = random_state

        self.best_params: Optional[Dict] = None
        self.study: Optional[optuna.Study] = None

        self.forest: Optional[RandomForestQuantileRegressor] = None
        self.fitted = False

    # stratifikovane subbsamplovanie
    def _subsample(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        rng_seed: int = 42,
    ):
        if self.max_train_samples is None or len(X) <= self.max_train_samples:
            return X, y

        rng = np.random.default_rng(rng_seed)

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

    # optuna
    @classmethod
    def _suggest_params(cls, trial: optuna.Trial) -> Dict:
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400, step=50),
            "max_depth": trial.suggest_int("max_depth", 5, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 100, log=True),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "max_features": trial.suggest_categorical(
                "max_features", cls.MAX_FEATURES_OPTIONS
            ),
        }

    # jeden les
    def _build_forest(
        self, params: Dict, q: Optional[List[float]] = None
    ) -> RandomForestQuantileRegressor:
        return RandomForestQuantileRegressor(
            q=q if q is not None else [0.5],
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params["min_samples_leaf"],
            min_samples_split=params["min_samples_split"],
            max_features=params["max_features"],
            random_state=self.random_state,
            n_jobs=-1,
        )

    # ladenie optunou
    def tune(
        self,
        X_train: pd.DataFrame,
        y_train_logit: np.ndarray,
        X_val: pd.DataFrame,
        y_val_original: np.ndarray,
        verbose: bool = True,
    ) -> Dict:
        # subsampling pre ladenie
        X_tr_s, y_tr_s = self._subsample(X_train, y_train_logit)
        n_full, n_sub = len(X_train), len(X_tr_s)

        if verbose:
            print(
                f"    ⚙  QRF Optuna: {self.n_trials} trialov × "
                f"{len(self.tuning_quantiles)} kvantilov (agregované)"
            )
            if n_sub < n_full:
                print(f"  Subsamplovanie: {n_full:,} → {n_sub:,} obs pre ladenie")

        def objective(trial: optuna.Trial) -> float:
            params = self._suggest_params(trial)
            try:
                forest = self._build_forest(params, q=self.tuning_quantiles)
                forest.fit(X_tr_s, y_tr_s)

                y_pred_logit_all = forest.predict(X_val)

                losses = []
                for i, tau in enumerate(self.tuning_quantiles):
                    y_pred_logit = (
                        y_pred_logit_all[i]
                        if y_pred_logit_all.ndim == 2
                        else y_pred_logit_all
                    )
                    y_pred = _logit_inverse(y_pred_logit, self.f_min, self.f_max)
                    losses.append(_pinball_loss(y_val_original, y_pred, tau))

                return float(np.mean(losses))
            except Exception as e:
                if verbose:
                    print(f"     Trial zlyhal: {e}")
                return float("inf")

        self.study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
        )
        self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        self.best_params = self.study.best_params

        if verbose:
            print(f"      Best val pinball = {self.study.best_value:.4f}")
            print(f"      Best HP: {self.best_params}")

        return self.best_params

    # finalni fit na plnom datasete
    def fit(
        self,
        X_train: pd.DataFrame,
        y_train_logit: np.ndarray,
        X_val: Optional[pd.DataFrame] = None,
        y_val_original: Optional[np.ndarray] = None,
        tune_first: bool = True,
        verbose: bool = True,
    ) -> "QRFQuantileModel":

        if tune_first and self.best_params is None:
            if X_val is None or y_val_original is None:
                raise ValueError(
                    "X_val a y_val_original musia byť poskytnuté pre ladenie HP."
                )
            self.tune(X_train, y_train_logit, X_val, y_val_original, verbose=verbose)

        if self.best_params is None:
            raise RuntimeError("Chýbajú HP. Zavolaj .tune() alebo nastav .best_params.")

        if verbose:
            print(
                f"     QRF finálny fit na plnom datasete ({len(X_train):,} obs) "
                f"| n_trees={self.best_params['n_estimators']}"
            )

        self.forest = self._build_forest(self.best_params, q=self.tuning_quantiles)
        self.forest.fit(X_train, y_train_logit)

        if hasattr(X_train, "columns"):
            self.feature_names_ = X_train.columns.tolist()
        else:
            self.feature_names_ = [f"feature_{i}" for i in range(X_train.shape[1])]

        self.fitted = True
        return self

    # predikcia kvantilov
    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: List[float],
    ) -> Dict[float, np.ndarray]:
        if not self.fitted:
            raise RuntimeError("Model nie je natrénovaný.")

        self.forest.q = list(quantiles)
        y_pred_logit_all = self.forest.predict(X)

        result = {}
        for i, tau in enumerate(quantiles):
            if y_pred_logit_all.ndim == 2:
                y_pred_logit = y_pred_logit_all[i]
            else:
                y_pred_logit = y_pred_logit_all
            result[float(tau)] = _logit_inverse(y_pred_logit, self.f_min, self.f_max)
        return result

    # diagnostika
    def get_feature_importance(self) -> pd.Series:
        if not self.fitted:
            raise RuntimeError("Model nie je natrénovaný.")
        return pd.Series(
            self.forest.feature_importances_,
            index=self.feature_names_,
            name="importance",
        ).sort_values(ascending=False)

    def get_tuning_history(self) -> pd.DataFrame:
        if self.study is None:
            return pd.DataFrame()
        return self.study.trials_dataframe()

    def __repr__(self):
        if self.fitted:
            return (
                f"QRFQuantileModel(fitted, "
                f"n_trees={self.best_params['n_estimators']})"
            )
        return "QRFQuantileModel(not fitted)"


# ──────────────────────────────────────────────────────────────────────────
# INTEGRÁCIA DO WALK-FORWARD PIPELINE
# ──────────────────────────────────────────────────────────────────────────


def run_qrf_on_fold(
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
    n_trials: int = 40,
    max_train_samples: Optional[int] = 8000,
    verbose: bool = True,
) -> Dict[str, Dict]:

    if df_full is not None and target_logit_col in df_full.columns:
        y_train_logit = df_full.iloc[fold.train_idx][target_logit_col].values
    else:
        y_train_logit = _logit_transform(y_train.values, f_min, f_max)

    model = QRFQuantileModel(
        n_trials=n_trials,
        f_min=f_min,
        f_max=f_max,
        max_train_samples=max_train_samples,
    )
    model.fit(
        X_train=X_train,
        y_train_logit=y_train_logit,
        X_val=X_val,
        y_val_original=y_val.values,
        verbose=verbose,
    )

    preds_val = model.predict_quantiles(X_val, quantiles)
    preds_test = model.predict_quantiles(X_test, quantiles)

    return {
        "qrf": {
            "val": preds_val,
            "test": preds_test,
            "y_val": y_val.values,
            "y_test": y_test.values,
            "meta": {
                "best_params": model.best_params,
                "best_value_val_pinball": float(model.study.best_value),
                "tuning_history": model.get_tuning_history(),
                "feature_importance": model.get_feature_importance(),
            },
        }
    }
