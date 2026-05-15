"""
metrics.py
Evaluačné metriky: pinball loss, pokrytie, simulovaný profit, TOPSIS ranking.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional

from scipy import stats

# pinball loss


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
    u = y_true - q_pred
    loss = np.where(u >= 0, tau * u, (tau - 1.0) * u)
    return float(np.mean(loss))


def mean_pinball_loss(y_true: np.ndarray, q_preds: Dict[float, np.ndarray]) -> float:
    losses = [pinball_loss(y_true, q_preds[tau], tau) for tau in q_preds]
    return float(np.mean(losses))


def pinball_per_quantile(
    y_true: np.ndarray, q_preds: Dict[float, np.ndarray]
) -> pd.Series:
    return pd.Series(
        {tau: pinball_loss(y_true, pred, tau) for tau, pred in q_preds.items()},
        name="pinball_loss",
    )


# kalibracia a pokrytie


def coverage_rate(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> float:
    return float(np.mean(y_true <= q_pred))


def calibration_table(
    y_true: np.ndarray, q_preds: Dict[float, np.ndarray]
) -> pd.DataFrame:
    rows = []
    for tau, pred in sorted(q_preds.items()):
        emp = coverage_rate(y_true, pred, tau)
        rows.append({"nominal": tau, "empirical": emp, "bias": emp - tau})
    return pd.DataFrame(rows).set_index("nominal")


def kupiec_pof_test(y_true: np.ndarray, q_pred: np.ndarray, tau: float) -> Dict:
    from scipy import stats

    n = len(y_true)
    failures = np.sum(y_true > q_pred)
    pi_hat = failures / n
    pi_0 = 1.0 - tau

    if pi_hat == 0 or pi_hat == 1:
        return {
            "tau": tau,
            "n": n,
            "failures": failures,
            "pi_hat": pi_hat,
            "lr_stat": np.nan,
            "p_value": np.nan,
            "reject_h0": False,
        }

    lr = 2.0 * (
        failures * np.log(pi_hat / pi_0)
        + (n - failures) * np.log((1 - pi_hat) / (1 - pi_0))
    )
    p_value = 1.0 - stats.chi2.cdf(lr, df=1)

    return {
        "tau": tau,
        "n": n,
        "failures": int(failures),
        "expected_failures": int(n * pi_0),
        "pi_hat": round(pi_hat, 4),
        "pi_0": round(pi_0, 4),
        "lr_stat": round(lr, 4),
        "p_value": round(p_value, 4),
        "reject_h0": bool(p_value < 0.05),
    }


def kupiec_table(y_true: np.ndarray, q_preds: Dict[float, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(
        [kupiec_pof_test(y_true, q_preds[tau], tau) for tau in sorted(q_preds.keys())]
    ).set_index("tau")


# quantile crossing


def crossing_rate(q_preds: Dict[float, np.ndarray]) -> float:
    taus = sorted(q_preds.keys())
    n = len(next(iter(q_preds.values())))
    crosses = np.zeros(n, dtype=bool)
    for i in range(len(taus) - 1):
        crosses |= q_preds[taus[i]] > q_preds[taus[i + 1]]
    return float(np.mean(crosses))


def fix_crossing(q_preds: Dict[float, np.ndarray]) -> Dict[float, np.ndarray]:
    taus = sorted(q_preds.keys())
    arr = np.stack([q_preds[tau] for tau in taus], axis=1)  # (n, K)
    arr = np.sort(arr, axis=1)
    return {tau: arr[:, i] for i, tau in enumerate(taus)}


# simulovaný profit


def simulate_profit(
    marginal_prices: np.ndarray, bids: np.ndarray, mw: float = 1.0
) -> Dict:
    won = bids <= marginal_prices
    profits = np.where(won, bids * mw, 0.0)

    return {
        "total_profit": float(np.sum(profits)),
        "mean_profit": float(np.mean(profits)),
        "win_rate": float(np.mean(won)),
        "n_won": int(np.sum(won)),
        "n_total": len(bids),
        "mean_bid": float(np.mean(bids)),
        "mean_bid_won": float(np.mean(bids[won])) if won.any() else 0.0,
        "profit_per_win": float(np.mean(profits[won])) if won.any() else 0.0,
    }


def profit_by_quantile(
    marginal_prices: np.ndarray, q_preds: Dict[float, np.ndarray], mw: float = 1.0
) -> pd.DataFrame:
    rows = []
    for tau in sorted(q_preds.keys()):
        s = simulate_profit(marginal_prices, q_preds[tau], mw=mw)
        s["tau"] = tau
        rows.append(s)
    return pd.DataFrame(rows).set_index("tau")


def optimal_tau(marginal_prices: np.ndarray, q_preds: Dict[float, np.ndarray]) -> float:
    df = profit_by_quantile(marginal_prices, q_preds)
    return float(df["total_profit"].idxmax())


# sumarna evaluacia modelu


def evaluate_model(
    y_true: np.ndarray,
    q_preds: Dict[float, np.ndarray],
    model_name: str = "model",
    split_name: str = "test",
) -> pd.DataFrame:
    calib = calibration_table(y_true, q_preds)
    pinball = pinball_per_quantile(y_true, q_preds)
    profit_df = profit_by_quantile(y_true, q_preds)

    result = pd.concat([calib, pinball, profit_df], axis=1)
    result.index.name = "tau"
    result["model"] = model_name
    result["split"] = split_name
    return result


# TOPSIS


def topsis_rank(
    decision_matrix: pd.DataFrame,
    weights: Dict[str, float],
    benefit: Dict[str, bool],
) -> pd.DataFrame:
    criteria = list(weights.keys())
    missing = set(criteria) - set(decision_matrix.columns)
    if missing:
        raise ValueError(f"Kritériá chýbajú v decision_matrix: {missing}")
    if set(criteria) != set(benefit.keys()):
        raise ValueError("Kľúče 'weights' a 'benefit' sa musia zhodovať.")

    A = decision_matrix[criteria].astype(float).copy()

    # normalizacia
    norms = np.sqrt((A**2).sum(axis=0))  # (n_criteria,)
    norms = norms.replace(0, np.nan)  # ochrana pred delením nulou
    R = A / norms  # (m_models × n_criteria)

    # normalizovana matica
    w = pd.Series(weights, name="weight")
    w = w / w.sum()
    V = R * w

    # idealne a antiidealne riesenie
    ideal_pos = {}
    ideal_neg = {}
    for c in criteria:
        if benefit[c]:  # maximalizujeme
            ideal_pos[c] = V[c].max()
            ideal_neg[c] = V[c].min()
        else:  # minimalizujeme
            ideal_pos[c] = V[c].min()
            ideal_neg[c] = V[c].max()

    v_pos = pd.Series(ideal_pos)
    v_neg = pd.Series(ideal_neg)

    # euklidovska vzdialenost od idealneho a antiidealneho riesenia
    S_pos = np.sqrt(((V - v_pos) ** 2).sum(axis=1))  # (m_models,)
    S_neg = np.sqrt(((V - v_neg) ** 2).sum(axis=1))
    # topsis skore
    denom = S_pos + S_neg
    score = S_neg / denom.replace(0, np.nan)  # C* ∈ [0, 1]

    # zoradenie modelov podla skore
    result = pd.DataFrame(
        {
            "S_pos": S_pos,
            "S_neg": S_neg,
            "score": score,
        },
        index=decision_matrix.index,
    )
    result["rank"] = result["score"].rank(ascending=False).astype(int)
    return result.sort_values("rank")


def dm_test(l1: np.ndarray, l2: np.ndarray, h: int = 96) -> dict:
    d = l1 - l2
    n = len(d)
    dbar = np.mean(d)

    # Newey-West HAC estimator long-run variance
    gamma0 = np.mean((d - dbar) ** 2)
    lrv = gamma0

    for k in range(1, h):
        gamma_k = np.mean((d[k:] - dbar) * (d[:-k] - dbar))

        # Bartlettove vahy
        weight = 1.0 - (k / h)

        lrv += 2.0 * weight * gamma_k

    lrv = max(lrv, 1e-12)

    dm_stat = dbar / np.sqrt(lrv / n)
    pval = 2.0 * (1.0 - stats.norm.cdf(abs(dm_stat)))

    return {
        "dm_stat": round(float(dm_stat), 4),
        "p_value": round(float(pval), 4),
        "reject_h0": bool(pval < 0.05),
    }
