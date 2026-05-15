"""
mlp.py

Implementácia modelu MLP je realizovaná prostredníctvom knižnice PyTorch.
V~tomto prípade sa pre každý kvantil trénuje nezávislá dopredná neurónová sieť, ktorá priamo
minimalizuje asymetrickú pinball stratu pomocou optimalizéra Adam .
Výhodou tohto prístupu je, že cieľová metrika sa optimalizuje priamo počas procesu učenia siete.
Pred samotným trénovaním prechádzajú vstupné príznaky štandardizáciou, pričom škálovacie
parametre sa odhadujú z~trénovacej sady. Architektúra siete pozostáva zo vstupnej vrstvy,
definovaného počtu skrytých vrstiev s~aktivačnou funkciou ReLU a~lineárnej výstupnej vrstvy.
Na rozdiel od predchádzajúcich modelov sieť optimalizuje stratu v~pôvodnom cenovom
priestore a~dodržanie regulačných hraníc sa zabezpečuje záverečným orezaním predikcií.

Optimalizácia hyperparametrov prebieha prostredníctvom knižnice Optuna.
Priestor prehľadávania zahŕňa kľúčové architektonické prvky, ako sú počet skrytých vrstiev a~neurónov,
ale aj trénovacie parametre vrátane rýchlosti učenia, veľkosti dávky , miery L2 regularizácie
a~pravdepodobnosti deaktivácie neurónov. Keďže každý iteratívny krok vyžaduje tréning plnohodnotnej
neurónovej siete, proces ladenia je výpočtovo náročnejší.
Z~tohto dôvodu sa opäť využíva stratégia zdieľaných hyperparametrov, avšak s~tým rozdielom,
že ladenie prebieha výlučne na mediánovom kvantile. Tento výber, odlišný od nízkej hladiny
použitej pri LightGBM, zabezpečuje lepšiu stabilitu výpočtu gradientov počas hľadania architektúry,
keďže neurónové siete sú na extrémnych kvantiloch obzvlášť náchylné na šum.
Nájdená optimálna konfigurácia sa následne aplikuje pri konštrukcii sietí pre všetky ostatné kvantily.

Počas finálneho tréningu jednotlivých sietí sa aktívne využíva mechanizmus včasného zastavenia.
Po každej epoche sa vyhodnocuje pinball strata na validačnej sade a~ak nedôjde k~jej zlepšeniu
počas vopred definovaného počtu iterácií, tréning sa preruší. Táto technika slúži ako mimoriadne
efektívna regularizácia proti preučeniu bez nutnosti fixne definovať celkový počet epoch.
Prípadné kríženia kvantilových kriviek sú pred finálnym výpočtom metrík a~zisku korigované
rovnakým post-hoc zoradením predikcií ako v~prípade stromových ansámblov.
"""

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import optuna
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from metrics import fix_crossing

optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ──────────────────────────────────────────────────────────────────────────
# PINBALL LOSS
# ──────────────────────────────────────────────────────────────────────────


def pinball_loss(
    y_pred: torch.Tensor, y_true: torch.Tensor, tau: float
) -> torch.Tensor:
    u = y_true - y_pred
    return torch.mean(torch.where(u >= 0, tau * u, (tau - 1.0) * u))


def _pinball_loss_np(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    u = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(np.where(u >= 0, tau * u, (tau - 1.0) * u)))


# ──────────────────────────────────────────────────────────────────────────
# MLP SIET
# ──────────────────────────────────────────────────────────────────────────


class _QuantileMLP(nn.Module):

    def __init__(
        self,
        input_dim: int,
        hidden_units: int = 64,
        n_layers: int = 2,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        layers: List[nn.Module] = []

        in_dim = input_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden_units))
            layers.append(nn.ReLU())
            if dropout_rate > 0:
                layers.append(nn.Dropout(p=dropout_rate))
            in_dim = hidden_units

        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ──────────────────────────────────────────────────────────────────────────
# TRÉNOVANIE JEDNÉHO KVANTILU
# ──────────────────────────────────────────────────────────────────────────


def _train_single_quantile(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    tau: float,
    hidden_units: int = 64,
    n_layers: int = 2,
    dropout_rate: float = 0.1,
    weight_decay: float = 1e-4,
    lr: float = 1e-3,
    batch_size: int = 128,
    max_epochs: int = 500,
    patience: int = 20,
    random_state: int = 42,
) -> _QuantileMLP:

    torch.manual_seed(random_state)

    input_dim = X_train.shape[1]
    model = _QuantileMLP(input_dim, hidden_units, n_layers, dropout_rate).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=DEVICE)
    y_val_t = torch.tensor(y_val, dtype=torch.float32, device=DEVICE)

    # early stopping
    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        # trenovacia faza
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = pinball_loss(y_pred, y_batch, tau)
            loss.backward()
            optimizer.step()

        # validacna faza
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = pinball_loss(val_pred, y_val_t, tau).item()

        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


# ──────────────────────────────────────────────────────────────────────────
# HLAVNÁ TRIEDA: MULTI-KVANTILOVÝ MLP
# ──────────────────────────────────────────────────────────────────────────


class MLPQuantileModel:

    def __init__(
        self,
        quantiles: Optional[List[float]] = None,
        n_trials: int = 20,
        tuning_quantile: float = 0.50,
        f_min: float = 0.0,
        f_max: float = 12.20,
        max_epochs: int = 500,
        patience: int = 20,
        random_state: int = 42,
    ):
        if quantiles is None:
            quantiles = [round(q, 2) for q in np.arange(0.05, 0.95, 0.05)]

        self.quantiles = sorted(quantiles)
        self.n_trials = n_trials
        self.tuning_quantile = tuning_quantile
        self.f_min = f_min
        self.f_max = f_max
        self.max_epochs = max_epochs
        self.patience = patience
        self.random_state = random_state

        self.best_params: Optional[Dict] = None
        self.study: Optional[optuna.Study] = None
        self.models_: Dict[float, _QuantileMLP] = {}
        self.scaler_: Optional[StandardScaler] = None
        self.n_features_: Optional[int] = None
        self.fitted = False

    # optuna

    def _suggest_params(self, trial: optuna.Trial) -> Dict:
        return {
            "n_layers": trial.suggest_int("n_layers", 1, 3),
            "units": trial.suggest_categorical("units", [32, 64, 100, 128]),
            "dropout_rate": trial.suggest_float("dropout_rate", 0.0, 0.5, step=0.05),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
        }

    def tune(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        verbose: bool = True,
    ) -> Dict:
        scaler = StandardScaler().fit(X_train.values)
        X_tr_s = scaler.transform(X_train.values)
        X_va_s = scaler.transform(X_val.values)
        tau_tune = self.tuning_quantile

        if verbose:
            print(f"      MLP Optuna: {self.n_trials} trialov " f"| tune τ={tau_tune}")

        def objective(trial: optuna.Trial) -> float:
            params = self._suggest_params(trial)
            try:
                model = _train_single_quantile(
                    X_tr_s,
                    y_train,
                    X_va_s,
                    y_val,
                    tau=tau_tune,
                    hidden_units=params["units"],
                    n_layers=params["n_layers"],
                    dropout_rate=params["dropout_rate"],
                    weight_decay=params["weight_decay"],
                    lr=params["lr"],
                    batch_size=params["batch_size"],
                    max_epochs=self.max_epochs,
                    patience=self.patience,
                    random_state=self.random_state,
                )
                X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=DEVICE)
                with torch.no_grad():
                    y_pred = model(X_va_t).cpu().numpy()
                return _pinball_loss_np(y_val, y_pred, tau_tune)
            except Exception as exc:
                if verbose:
                    print(f"    ⚠  Trial zlyhal: {exc}")
                return float("inf")

        self.study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=self.random_state),
        )
        self.study.optimize(objective, n_trials=self.n_trials, show_progress_bar=False)

        self.best_params = self.study.best_params
        if verbose:
            print(
                f"      Best val pinball (τ={tau_tune}) = {self.study.best_value:.4f}"
            )
            print(f"      Best HP: {self.best_params}")

        return self.best_params

    # finalny fit

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
        tune_first: bool = True,
        verbose: bool = True,
    ) -> "MLPQuantileModel":

        if tune_first and self.best_params is None:
            self.tune(X_train, y_train, X_val, y_val, verbose=verbose)

        if self.best_params is None:
            raise RuntimeError("Chýbajú hyperparametre. Spusti tune().")

        self.scaler_ = StandardScaler().fit(X_train.values)
        X_tr_s = self.scaler_.transform(X_train.values)
        X_va_s = self.scaler_.transform(X_val.values)
        self.n_features_ = X_train.shape[1]

        hp = self.best_params

        if verbose:
            print(
                f"      MLP fit: {len(self.quantiles)} kvantilov "
                f"| arch=({hp['units']},)×{hp['n_layers']} "
                f"| dropout={hp['dropout_rate']:.2f} "
                f"| wd={hp['weight_decay']:.2e} | lr={hp['lr']:.2e}"
            )

        self.models_ = {}
        for tau in self.quantiles:
            model = _train_single_quantile(
                X_tr_s,
                y_train,
                X_va_s,
                y_val,
                tau=tau,
                hidden_units=hp["units"],
                n_layers=hp["n_layers"],
                dropout_rate=hp["dropout_rate"],
                weight_decay=hp["weight_decay"],
                lr=hp["lr"],
                batch_size=hp["batch_size"],
                max_epochs=self.max_epochs,
                patience=self.patience,
                random_state=self.random_state,
            )
            self.models_[tau] = model

            if verbose:
                X_va_t = torch.tensor(X_va_s, dtype=torch.float32, device=DEVICE)
                with torch.no_grad():
                    y_pred = model(X_va_t).cpu().numpy()
                val_pb = _pinball_loss_np(y_val, y_pred, tau)
                print(f"      τ={tau:.2f}  val_pinball={val_pb:.4f}")

        self.fitted = True
        return self

    # oprava predikcii a predikcia

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Optional[List[float]] = None,
        apply_fix_crossing: bool = True,
    ) -> Dict[float, np.ndarray]:

        if not self.fitted:
            raise RuntimeError("Model nie je natrénovaný. Zavolaj .fit().")

        if quantiles is None:
            quantiles = self.quantiles
        quantiles = sorted(quantiles)

        X_s = self.scaler_.transform(X.values)
        X_t = torch.tensor(X_s, dtype=torch.float32, device=DEVICE)

        preds: Dict[float, np.ndarray] = {}
        for tau in quantiles:
            if tau not in self.models_:
                raise ValueError(
                    f"Kvantil {tau} nebol trénovaný. "
                    f"Dostupné: {sorted(self.models_.keys())}"
                )
            with torch.no_grad():
                raw = self.models_[tau](X_t).cpu().numpy()
            preds[tau] = np.clip(raw, self.f_min, self.f_max)

        if apply_fix_crossing and len(preds) > 1:
            preds = fix_crossing(preds)

        return preds

    # diagnostika

    def get_tuning_history(self) -> pd.DataFrame:
        if self.study is None:
            return pd.DataFrame()
        return self.study.trials_dataframe()

    def crossing_rate(self, X: pd.DataFrame, fix_before: bool = False) -> float:
        preds = self.predict_quantiles(X, apply_fix_crossing=fix_before)
        taus = sorted(preds.keys())
        if len(taus) < 2:
            return 0.0
        pred_mat = np.column_stack([preds[tau] for tau in taus])
        crossings = np.any(np.diff(pred_mat, axis=1) < 0, axis=1)
        return float(crossings.mean())

    def __repr__(self) -> str:
        if self.fitted:
            hp = self.best_params or {}
            return (
                f"MLPQuantileModel(fitted, "
                f"arch=({hp.get('units', '?')},)×{hp.get('n_layers', '?')}, "
                f"dropout={hp.get('dropout_rate', '?')}, "
                f"n_quantiles={len(self.quantiles)})"
            )
        return "MLPQuantileModel(not fitted)"


# ──────────────────────────────────────────────────────────────────────────
# INTEGRÁCIA DO WALK-FORWARD PIPELINE
# ──────────────────────────────────────────────────────────────────────────


def run_mlp_on_fold(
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
    n_trials: int = 20,
    verbose: bool = True,
) -> Dict[str, Dict]:
    model = MLPQuantileModel(
        quantiles=quantiles,
        n_trials=n_trials,
        f_min=f_min,
        f_max=f_max,
    )

    model.fit(
        X_train=X_train,
        y_train=y_train.values,
        X_val=X_val,
        y_val=y_val.values,
        tune_first=True,
        verbose=verbose,
    )

    preds_val = model.predict_quantiles(X_val, quantiles, apply_fix_crossing=True)
    preds_test = model.predict_quantiles(X_test, quantiles, apply_fix_crossing=True)

    return {
        "mlp": {
            "val": preds_val,
            "test": preds_test,
            "y_val": y_val.values,
            "y_test": y_test.values,
            "meta": {
                "best_params": model.best_params,
                "best_value_val_pinball": (
                    float(model.study.best_value) if model.study else None
                ),
                "tuning_history": model.get_tuning_history(),
                "n_features": model.n_features_,
            },
        }
    }
