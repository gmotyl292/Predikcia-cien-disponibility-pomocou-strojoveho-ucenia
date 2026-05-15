"""
generate_results.py
    python generate_results.py               # aFRR−
    python generate_results.py --direction up   # aFRR+
    python generate_results.py --both           # oba smery

"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Optional

import holidays
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
#  IMPORT Z PROJEKTU
# ═══════════════════════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    F_MIN,
    F_MAX,
    PRICE_CAP_MINUS,
    PRICE_CAP_PLUS,
    QUANTILES,
    MODEL_COLORS,
    FIGURE_DPI,
    FIGURE_FORMAT,
    RESULTS_DIR as CFG_RESULTS_DIR,
    FIGURES_DIR as CFG_FIGURES_DIR,
)
from metrics import (
    kupiec_pof_test,
    topsis_rank as _topsis_rank,
    dm_test as _dm_test,
)

# ═══════════════════════════════════════════════════════════════════════════════
#  KONFIGURÁCIA
# ═══════════════════════════════════════════════════════════════════════════════

RESULTS_DIR_DOWN: Path = PROJECT_ROOT / "results" / "down"
RESULTS_DIR_UP: Path = PROJECT_ROOT / "results" / "up"


RESULTS_FLAT: bool = False

# Výstupný adresár pre tabuľky a grafy
OUTPUT_DIR: Path = PROJECT_ROOT / "output"
TABLE_DIR: Path = OUTPUT_DIR / "tables"
FIG_DIR: Path = OUTPUT_DIR / "figures"

# ═══════════════════════════════════════════════════════════════════════════════
#  KONŠTANTY Z PROJEKTU
# ═══════════════════════════════════════════════════════════════════════════════

# Poradie modelov v tabuľkách a grafoch
MODEL_ORDER = ["naive_dayback", "lqr", "qrf", "lgbm", "mlp"]

MODEL_LABELS = {
    "naive_dayback": "Naive",
    "lqr": "LQR",
    "qrf": "QRF",
    "lgbm": "LightGBM",
    "mlp": "MLP",
}

# Mapovanie: parquet súbor → interný model_name v stĺpci "model"
PARQUET_TO_MODEL: dict[str, str] = {
    "baselines": "naive_dayback",
    "lqr": "lqr",
    "qrf": "qrf",
    "lgbm": "lgbm",
    "mlp": "mlp",
}

# Cenové stropy podľa smeru
PRICE_CAP: dict[str, float] = {
    "down": PRICE_CAP_MINUS,  # 12.20 €/MW
    "up": PRICE_CAP_PLUS,  # 44.00 €/MW
}

DPI = FIGURE_DPI
FMT = FIGURE_FORMAT

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# ═══════════════════════════════════════════════════════════════════════════════
#  NAČÍTANIE DÁT
# ═══════════════════════════════════════════════════════════════════════════════


def _results_dir(direction: str) -> Path:
    if RESULTS_FLAT:
        return CFG_RESULTS_DIR
    return RESULTS_DIR_DOWN if direction == "down" else RESULTS_DIR_UP


def check_results(direction: str) -> bool:
    rdir = _results_dir(direction)
    needed = [
        "baselines_summary.parquet",
        "lqr_summary.parquet",
        "qrf_summary.parquet",
        "lgbm_summary.parquet",
        "mlp_summary.parquet",
    ]


def load_summaries(direction: str) -> pd.DataFrame:
    rdir = _results_dir(direction)
    frames = []
    for key, internal_name in PARQUET_TO_MODEL.items():
        p = rdir / f"{key}_summary.parquet"
        if not p.exists():
            print(f"   {p.name} nenájdený — model preskočený")
            continue
        df = pd.read_parquet(p)
        if "model" in df.columns:
            df["model"] = df["model"].apply(
                lambda v: internal_name if str(v).startswith(key.split("_")[0]) else v
            )
        else:
            df["model"] = internal_name
        frames.append(df)
        print(f"   {p.name}  ({len(df):,} riadkov)")

    if not frames:
        raise FileNotFoundError(f"Žiadne summary súbory v {rdir}")
    df_all = pd.concat(frames)
    df_all.index = df_all.index.astype(float)  # tau ako float
    df_all.index.name = "tau"
    return df_all


def load_predictions(direction: str, model: str, split: str = "test") -> pd.DataFrame:
    rdir = _results_dir(direction)
    dfs = []
    for fold_dir in sorted(rdir.glob("fold_*")):
        p = fold_dir / f"predictions_{model}_{split}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df["fold"] = int(fold_dir.name.split("_")[1])
            dfs.append(df)
    if not dfs:
        raise FileNotFoundError(
            f"Predikcie pre '{model}' ({split}) nenájdené v {rdir}/fold_*/"
        )
    return pd.concat(dfs).sort_index()


def load_feature_importance_model(direction: str, model_tag: str) -> pd.Series:
    p = _results_dir(direction) / f"{model_tag}_feature_importance.parquet"
    if not p.exists():
        raise FileNotFoundError(f"Chýba {p}")
    df = pd.read_parquet(p)
    if "importance" in df.columns:
        return df.groupby(df.index)["importance"].mean().sort_values(ascending=False)
    else:
        return df.iloc[:, 0].groupby(level=0).mean().sort_values(ascending=False)


def load_all_feature_importances(direction: str) -> dict[str, pd.Series]:
    result = {}
    for tag in ["lqr", "qrf", "lgbm"]:  # mlp nemá natívnu FI
        try:
            result[tag] = load_feature_importance_model(direction, tag)
            print(
                f"   {tag}_feature_importance.parquet načítaný "
                f"({len(result[tag])} príznakov)"
            )
        except FileNotFoundError:
            print(f"  ⚠  {tag}_feature_importance.parquet nenájdený — preskočený")
    return result


def q_preds_from_df(df: pd.DataFrame) -> dict[float, np.ndarray]:
    return {
        float(c.split("_")[1]): df[c].values
        for c in sorted(df.columns)
        if c.startswith("q_")
    }


def _tau_star_from_val(df_all, models, quants):
    # ── manualne nastavenie podla najdenych validacnych dat, musi sa to zakazdym odkomentovat pre smer ktory treba
    MANUAL_OVERRIDE = {
        "naive_dayback": 0.20,
        "lqr": 0.15,
        "qrf": 0.15,
        "lgbm": 0.10,
        "mlp": 0.20,
    }  # pre aFRR−

    # MANUAL_OVERRIDE = {
    #     "naive_dayback": 0.10,
    #     "lqr": 0.10,
    #     "qrf": 0.10,
    #     "lgbm": 0.05,
    #     "mlp": 0.20,
    # }  # pre aFRR+

    ts = {}
    for m in models:
        if m in MANUAL_OVERRIDE and MANUAL_OVERRIDE[m] is not None:
            ts[m] = MANUAL_OVERRIDE[m]
            print(f"    {m}: manuálny override τ*={ts[m]:.2f}")
            continue

        sub = df_all[df_all["model"] == m]
        if "val_optimal_tau" not in sub.columns or sub["val_optimal_tau"].isna().all():
            ts[m] = float(sub.groupby(sub.index)["total_profit"].mean().idxmax())
            print(f"    {m}: fallback → τ*={ts[m]:.2f}")
            continue

        fold_taus = (
            sub.dropna(subset=["val_optimal_tau"])
            .groupby("fold")["val_optimal_tau"]
            .first()
        )
        avg = float(fold_taus.mean())
        snapped = max(q for q in quants if q <= avg)
        ts[m] = snapped
        print(
            f"    {m}: fold τ*={fold_taus.to_dict()}  avg={avg:.3f} → floor={snapped:.2f}"
        )
    return ts


# ═══════════════════════════════════════════════════════════════════════════════
#  AGREGÁCIA
# ═══════════════════════════════════════════════════════════════════════════════


def aggregate(df_all: pd.DataFrame, direction: str) -> dict:
    models = [m for m in MODEL_ORDER if m in df_all["model"].unique()]
    quants = sorted(df_all.index.unique().astype(float))

    def _pivot(col):
        return (
            df_all.groupby(["model", df_all.index])[col]
            .mean()
            .unstack("model")
            .reindex(index=quants, columns=models)
        )

    pb = _pivot("pinball_loss")
    ct = _pivot("empirical")
    bt = _pivot("bias")
    pft = _pivot("total_profit")
    wrt = _pivot("win_rate")
    mbt = _pivot("mean_bid")
    ts = _tau_star_from_val(df_all, models, quants)
    # ts = {m: float(pft[m].idxmax()) for m in models}

    avgL, yc, qc, ic = {}, {}, {}, {}
    for m in models:
        try:
            pred_df = load_predictions(direction, m)
            y = pred_df["y_true"].values
            qp = q_preds_from_df(pred_df)
            loss = np.zeros(len(y))
            for tau, q in qp.items():
                u = y - q
                loss += np.where(u >= 0, tau * u, (tau - 1.0) * u)
            loss /= max(len(qp), 1)
            avgL[m] = loss
            yc[m] = y
            qc[m] = qp
            ic[m] = pred_df.index
        except FileNotFoundError:
            avgL[m] = np.array([])
            yc[m] = np.array([])
            qc[m] = {}
            ic[m] = pd.DatetimeIndex([])

    fp = {}
    for m in models:
        fold_means = (
            df_all[df_all["model"] == m]
            .groupby("fold")["pinball_loss"]
            .mean()
            .sort_index()
            .values.tolist()
        )
        fp[m] = fold_means

    return dict(
        pb=pb,
        ct=ct,
        bt=bt,
        pft=pft,
        wrt=wrt,
        mbt=mbt,
        ts=ts,
        avgL=avgL,
        yc=yc,
        qc=qc,
        ic=ic,
        fp=fp,
        models=models,
        quants=quants,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  METRICKÉ FUNKCIE
# ═══════════════════════════════════════════════════════════════════════════════


def _pinball_scalar(y, q, tau):
    u = y - q
    return float(np.mean(np.where(u >= 0, tau * u, (tau - 1) * u)))


def _sim_profit(y, q, mw=1.0):
    won = q <= y
    pr = np.where(won, q * mw, 0.0)
    return {
        "total_profit": float(np.sum(pr)),
        "mean_profit": float(np.mean(pr)),
        "win_rate": float(np.mean(won)),
        "mean_bid": float(np.mean(q)),
    }


def _topsis(a: dict) -> tuple[pd.DataFrame, dict, dict]:
    models = a["models"]
    dm_dict = {
        MODEL_LABELS[m]: {
            "pinball": a["pb"][m].mean(),
            "calib_bias": a["bt"][m].abs().mean(),
            "total_profit": a["pft"].loc[a["ts"][m], m],
            "win_rate": a["wrt"].loc[a["ts"][m], m],
        }
        for m in models
    }
    dm = pd.DataFrame(dm_dict).T
    wts = {"pinball": 0.30, "calib_bias": 0.20, "total_profit": 0.35, "win_rate": 0.15}
    ben = {
        "pinball": False,
        "calib_bias": False,
        "total_profit": True,
        "win_rate": True,
    }
    return _topsis_rank(dm, wts, ben), dm, ben


# ═══════════════════════════════════════════════════════════════════════════════
#  POMOCNÉ FUNKCIE
# ═══════════════════════════════════════════════════════════════════════════════


def lbl(m):
    return MODEL_LABELS.get(m, m)


def col(m):
    return MODEL_COLORS.get(m, "#888888")


def save_tex(content: str, name: str, direction: str):
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    p = TABLE_DIR / f"{name}_{direction}.tex"
    p.write_text(content, encoding="utf-8")
    print(f"    {p.name}")


def save_fig(fig, name: str, direction: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p = FIG_DIR / f"{name}_{direction}.{FMT}"
    fig.savefig(p, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"    {p.name}")


def dir_label(direction: str) -> str:
    return r"aFRR-" if direction == "down" else r"aFRR+"


def dir_label_plain(direction: str) -> str:
    return "aFRR-" if direction == "down" else "aFRR+"


def bold_min(row: pd.Series) -> list[str]:
    mn = row.min()
    return [rf"\textbf{{{v:.4f}}}" if abs(v - mn) < 1e-9 else f"{v:.4f}" for v in row]


# ═══════════════════════════════════════════════════════════════════════════════
#  TABUĽKY
# ═══════════════════════════════════════════════════════════════════════════════


def tab01_pinball(a: dict, direction: str):
    pt = a["pb"]
    models = a["models"]
    quants = a["quants"]
    col_h = " & ".join(lbl(m) for m in models)
    rows = [
        f"    {tau:.2f} & " + " & ".join(bold_min(pt.loc[tau, models])) + r" \\"
        for tau in quants
    ]
    avg_row = "    Priemer & " + " & ".join(bold_min(pt[models].mean())) + r" \\"
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Priemerná pinball strata modelov podľa kvantilu~--- {dir_label(direction)}.
  Hodnoty sú priemerované cez štyri walk-forward foldy.
  Tučne: najnižšia hodnota v~riadku.}}
\label{{tab:pinball-{direction}}}
\small
\begin{{tabular}}{{l {'r' * len(models)}}}
\toprule
$\tau$ & {col_h} \\
\midrule
{chr(10).join(rows)}
\midrule
{avg_row}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab01_pinball",
        direction,
    )


def tab02_calibration(a: dict, direction: str):
    ct, bt = a["ct"], a["bt"]
    models = a["models"]
    quants = a["quants"]
    col_h = " & ".join(lbl(m) for m in models)
    rows = []
    for tau in quants:
        cells = []
        for m in models:
            c = f"{ct.loc[tau, m]:.3f}"
            if abs(bt.loc[tau, m]) > 0.05:
                c = rf"\underline{{{c}}}"
            cells.append(c)
        rows.append(f"    {tau:.2f} & " + " & ".join(cells) + r" \\")
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Empirické pokrytie kvantilov~--- {dir_label(direction)}.
  Každá bunka udáva $\Pr(Y \le \hat{{q}}_{{\tau}})$.
  Podčiarknuté: $|\mathrm{{bias}}| > 0{{\small,}}05$.}}
\label{{tab:calibration-{direction}}}
\small
\begin{{tabular}}{{l {'r' * len(models)}}}
\toprule
$\tau$ & {col_h} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab02_calibration",
        direction,
    )


def tab04_profit(a: dict, direction: str):
    rows = []
    for m in a["models"]:
        t = a["ts"][m]
        rows.append(
            f"    {lbl(m):<10} & {t:.2f} & "
            f"{a['pft'].loc[t, m]:.2f} & "
            f"{a['wrt'].loc[t, m] * 100:.1f} & "
            f"{a['mbt'].loc[t, m]:.2f} \\\\"
        )
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Simulovaný profit pri optimálnom kvantile $\tau^*$~--- {dir_label(direction)}.
  $\tau^*$ maximalizuje celkový profit na testovacích dátach
  (priemer cez walk-forward foldy).}}
\label{{tab:profit-{direction}}}
\small
\begin{{tabular}}{{l c r r r}}
\toprule
Model & $\tau^*$ & Profit (\euro/MW) & Win~rate (\%) & Priem.\ bid (\euro/MW)\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab04_profit",
        direction,
    )


def tab05_summary(a: dict, direction: str):
    rows = []
    for m in a["models"]:
        t = a["ts"][m]
        rows.append(
            f"    {lbl(m):<10} & {a['pb'][m].mean():.4f} & "
            f"{a['bt'][m].abs().mean():.4f} & {t:.2f} & "
            f"{a['pft'].loc[t, m]:.2f} & {a['wrt'].loc[t, m] * 100:.1f} \\\\"
        )
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Súhrnné porovnanie modelov~--- {dir_label(direction)}.
  $\overline{{\mathrm{{PB}}}}$~= priemerná pinball strata.}}
\label{{tab:summary-{direction}}}
\small
\begin{{tabular}}{{l r r c r r}}
\toprule
Model
  & $\overline{{\mathrm{{PB}}}}$
  & $\overline{{|\mathrm{{bias}}|}}$
  & $\tau^*$
  & Profit$_{{\tau^*}}$
  & WR$_{{\tau^*}}$\,(\%)\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab05_summary",
        direction,
    )


def tab06_topsis(a: dict, direction: str):
    res, dm, ben = _topsis(a)
    rows = [
        f"    {model:<10} & {row['S_pos']:.4f} & {row['S_neg']:.4f} & "
        f"{row['score']:.4f} & {int(row['rank'])} \\\\"
        for model, row in res.iterrows()
    ]
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{TOPSIS ranking modelov~--- {dir_label(direction)}.
  Váhy: pinball ($w=0{{\small,}}30$, min), kalibrácia ($w=0{{\small,}}20$, min),
  profit ($w=0{{\small,}}35$, max), win~rate ($w=0{{\small,}}15$, max).
  $C^* \in [0,1]$: vyššia hodnota~= lepší model.}}
\label{{tab:topsis-{direction}}}
\small
\begin{{tabular}}{{l r r r c}}
\toprule
Model & $S^{{+}}$ & $S^{{-}}$ & $C^*$ & Poradie\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab06_topsis",
        direction,
    )


def tab08_feature_importance(direction: str):
    fim_dict = load_all_feature_importances(direction)
    if not fim_dict:
        print("  ⚠  tab08: žiadne FI súbory")
        return

    sections = []
    model_tags_labels = [
        ("lqr", "LQR (priem.\\ $|\\beta_\\tau|$)"),
        ("qrf", "QRF (MDI, priem.\\ cez foldy)"),
        ("lgbm", "LightGBM (priem.\\ split count)"),
    ]
    for tag, caption_label in model_tags_labels:
        if tag not in fim_dict:
            continue
        fi = fim_dict[tag]

        total = fi.sum()
        fi_norm = fi / total if total > 0 else fi
        top10 = fi_norm.head(10)
        rows = [
            f"    {r} & \\texttt{{{f}}} & {v:.4f} \\\\"
            for r, (f, v) in enumerate(top10.items(), 1)
        ]
        sections.append(
            rf"\multicolumn{{3}}{{l}}{{\textbf{{{caption_label}}}}}\\[2pt]"
            + "\n"
            + "\n".join(rows)
        )

    if not sections:
        print("   tab08: žiadne sekcie na zápis")
        return

    sep = "\n" + r"    \addlinespace[4pt]" + "\n"
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Top~10 najdôležitejších príznakov pre každý model~---
  {dir_label(direction)}.
  Dôležitosť je normalizovaná na súčet~1 v~rámci každého modelu.
  Pre LQR ide o~priemernú absolútnu hodnotu koeficientov v~logit-priestore
  (vstupy štandardizované); pre QRF a~LightGBM o~priemernú MDI hodnotu.}}
\label{{tab:fi-per-model-{direction}}}
\small
\begin{{tabular}}{{r l r}}
\toprule
\# & Príznak & Norm.\ dôležitosť\\
\midrule
{sep.join(sections)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab08_feature_importance_per_model",
        direction,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  GRAFY
# ═══════════════════════════════════════════════════════════════════════════════


def fig11_profit_curves(a: dict, direction: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in a["models"]:
        ax.plot(
            a["quants"],
            a["pft"][m].values,
            label=lbl(m),
            color=col(m),
            lw=2,
            marker="o",
            ms=4,
        )
    ax.set_xlabel(r"Kvantil $\tau$")
    ax.set_ylabel("Simulovaný profit (€/MW)")
    # ax.set_title(f"Profit ako funkcia kvantilu — {dir_label_plain(direction)}")
    ax.set_xticks(a["quants"])
    ax.set_xticklabels([f"{t:.2f}" for t in a["quants"]], rotation=45)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "fig11_profit_curves", direction)


def fig12_calibration(a: dict, direction: str):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 0.55], [0, 0.55], "k--", lw=1, alpha=0.5, label="Ideálna")
    n_obs = max(len(v) for v in a["yc"].values() if len(v) > 0) or 2880
    qa = np.array(a["quants"])
    sig = np.sqrt(qa * (1 - qa) / n_obs)
    for m in a["models"]:
        ax.plot(
            a["quants"],
            a["ct"][m].values,
            label=lbl(m),
            color=col(m),
            marker="s",
            ms=5,
            lw=1.5,
        )
    ax.set_xlabel(r"Nominálny $\tau$")
    ax.set_ylabel("Empirické pokrytie")
    # ax.set_title(f"Kalibračný diagram — {dir_label_plain(direction)}")
    ax.set_xlim(0.02, 0.53)
    ax.set_ylim(0.02, 0.53)
    ax.set_aspect("equal")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    save_fig(fig, "fig12_calibration", direction)


def fig13_fan_chart(a: dict, direction: str):
    best = min(a["models"], key=lambda m: a["pb"][m].mean())
    try:
        pred_df = load_predictions(direction, best)
    except FileNotFoundError as e:
        print(f"  ⚠  fig13: {e}")
        return
    last_fold = pred_df["fold"].max()
    window = pred_df[pred_df["fold"] == last_fold].head(1344)
    y = window["y_true"].values
    idx = np.arange(len(y))
    cap = PRICE_CAP.get(direction, F_MAX)

    # ── Filtrovanie na kvantily 0.05 – 0.50 s krokom 0.05 ──────────────────
    target_quantiles = [round(q, 2) for q in np.arange(0.05, 0.51, 0.05)]
    all_q_cols = sorted(c for c in window.columns if c.startswith("q_"))

    def _col_to_float(col: str) -> float:
        return float(col.split("_", 1)[1])

    q_cols = [c for c in all_q_cols if round(_col_to_float(c), 2) in target_quantiles]

    if len(q_cols) < 2:
        print(f"   fig13: nedostatok kvantilov po filtrovaní ({q_cols})")
        return

    fig, ax = plt.subplots(figsize=(13, 4.5))
    cmap = plt.cm.Blues
    n_pairs = len(q_cols) - 1

    for i, qc_name in enumerate(q_cols[:-1]):
        lo = window[qc_name].values
        hi = window[q_cols[i + 1]].values
        ax.fill_between(
            idx,
            lo,
            hi,
            color=cmap(0.35 + 0.5 * i / max(n_pairs, 1)),
            alpha=0.55,
        )

    ax.plot(idx, y, color="black", lw=0.7, alpha=0.85, label="Skutočná cena")
    ax.set_xlabel("Slot (15 min)")
    ax.set_ylabel("Cena (€/MW)")
    # ax.set_title(f"Vejárový graf — {lbl(best)}, {dir_label_plain(direction)}")
    ax.set_ylim(F_MIN, cap + 0.5)
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "fig13_fan_chart", direction)


def fig15_residuals_day(a: dict, direction: str):
    best = min(a["models"], key=lambda m: a["pb"][m].mean())
    ts = a["ts"][best]
    y = a["yc"].get(best, np.array([]))
    qh = a["qc"].get(best, {}).get(ts, np.array([]))
    idx = a["ic"].get(best, pd.DatetimeIndex([]))
    if len(y) == 0:
        print("  ⚠  fig15: žiadne predikcie")
        return
    res = y - qh
    hour = idx.hour
    fig, ax = plt.subplots(figsize=(12, 4))
    bp = ax.boxplot(
        [res[hour == h] for h in range(24)],
        positions=range(24),
        widths=0.65,
        patch_artist=True,
        showfliers=False,
        showmeans=True,
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(col(best))
        patch.set_alpha(0.5)
    ax.axhline(0, color="k", lw=0.8, ls="--", alpha=0.6)
    ax.set_xlabel("Hodina dňa")
    ax.set_ylabel(rf"Rezíduum $y - \hat{{q}}_{{{ts:.2f}}}$ (€/MW)")
    # ax.set_title(f"Denný profil rezíduí — {lbl(best)}, {dir_label_plain(direction)}")
    ax.set_xticks(range(24))
    fig.tight_layout()
    save_fig(fig, "fig15_residuals_day", direction)


def fig16_feature_importance(direction: str):
    try:
        fi = load_feature_importance_model(direction, "qrf")
    except FileNotFoundError:
        print("  ⚠  fig16: qrf_feature_importance.parquet nenájdený")
        return

    total = fi.sum()
    fi_n = (fi / total if total > 0 else fi).head(10).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.barh(
        range(len(fi_n)),
        fi_n.values,
        color=col("qrf"),
        edgecolor="white",
        height=0.65,
    )
    ax.set_yticks(range(len(fi_n)))
    ax.set_yticklabels(fi_n.index, fontsize=9)
    ax.set_xlabel("Normalizovaná dôležitosť (MDI)")
    # ax.set_title(
    #    f"Top 10 príznakov — QRF (MDI), {dir_label_plain(direction)}", fontsize=11
    # )
    ax.set_xlim(0, fi_n.values.max() * 1.18)
    for bar, val in zip(bars, fi_n.values):
        ax.text(
            val + fi_n.values.max() * 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    save_fig(fig, "fig16_feature_importance", direction)


def fig18_profit_heatmap(a: dict, direction: str):
    pt = a["pft"][a["models"]].copy()
    pt.index = [f"{t:.2f}" for t in pt.index]
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(
        pt,
        ax=ax,
        cmap="RdYlGn",
        annot=True,
        fmt=".1f",
        linewidths=0.4,
        cbar_kws={"label": "Profit (€/MW)"},
        xticklabels=[lbl(m) for m in a["models"]],
    )
    ax.set_ylabel(r"$\tau$")
    # ax.set_title(f"Heatmapa profitu — {dir_label_plain(direction)}")
    fig.tight_layout()
    save_fig(fig, "fig18_profit_heatmap", direction)


# ═══════════════════════════════════════════════════════════════════════════════
#  TESTY
# ═══════════════════════════════════════════════════════════════════════════════
def tab22_kupiec_full(a: dict, direction: str):
    rows = []
    for m in a["models"]:
        y, qp = a["yc"].get(m, np.array([])), a["qc"].get(m, {})
        if len(y) == 0:
            rows.append(f"    {lbl(m):<10} & --- & --- \\\\")
            continue

        # Zoznam kvantilov, kde sa H0 NEZAMIETLA (model prešiel testom)
        passed_taus = [
            tau
            for tau in a["quants"]
            if tau in qp and not kupiec_pof_test(y, qp[tau], tau)["reject_h0"]
        ]

        tot = len([tau for tau in a["quants"] if tau in qp])

        # Formátovanie zoznamu do textu
        if passed_taus:
            passed_str = ", ".join([f"{t:.2f}" for t in passed_taus])
        else:
            passed_str = "\\textit{žiadne}"

        rows.append(f"    {lbl(m):<10} & {tot} & {passed_str} \\\\")

    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Kupiecov POF test~--- nezamietnuté kvantily pri $\alpha=0{{\small,}}05$~---
  {dir_label(direction)}. Zobrazené sú konkrétne kvantily, pri ktorých model štatisticky vyhovel testu správnej kalibrácie.}}
\label{{tab:kupiec-full-{direction}}}
\small
\begin{{tabular}}{{l c l}}
\toprule
Model & Testovaných $\tau$ & Nezamietnuté kvantily (vyhoveli)\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab22_kupiec_full",
        direction,
    )


def tab26_baseline_vs_ml(a: dict, direction: str):
    if "naive_dayback" not in a["models"]:
        print("  ⚠  tab26: naive_dayback nenájdený")
        return
    lb = a["avgL"].get("naive_dayback", np.array([]))
    pb_b = a["pb"]["naive_dayback"].mean()
    rows = []
    for m in [x for x in a["models"] if x != "naive_dayback"]:
        lm = a["avgL"].get(m, np.array([]))
        if len(lb) == 0 or len(lm) == 0:
            rows.append(f"    {lbl(m):<10} & --- & --- & --- & --- & --- \\\\")
            continue
        n = min(len(lb), len(lm))
        dm = _dm_test(lb[:n], lm[:n], h=96)
        impr = (pb_b - a["pb"][m].mean()) / pb_b * 100
        rows.append(
            f"    {lbl(m):<10} & {a['pb'][m].mean():.4f} & {impr:+.1f} & "
            f"{dm['dm_stat']:+.3f} & {dm['p_value']:.4f} & "
            f"{'áno' if dm['reject_h0'] else 'nie'} \\\\"
        )
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Porovnanie ML modelov s~naivným baselinom~--- {dir_label(direction)}.
  DM test (Diebold--Mariano) testuje $H_0\colon$ rovnaká predikčná presnosť.
  Korekcia pre autokorelačné lagy $h=96$.}}
\label{{tab:baseline-vs-ml-{direction}}}
\small
\begin{{tabular}}{{l r r r r c}}
\toprule
Model
  & $\overline{{\mathrm{{PB}}}}$
  & Zlepšenie\,(\%)
  & $DM$
  & $p_{{\mathrm{{DM}}}}$
  & Signif.\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab26_baseline_vs_ml",
        direction,
    )


def tab29_day_night(a: dict, direction: str):
    rows = []
    for m in a["models"]:
        ts = a["ts"][m]
        y = a["yc"].get(m)
        qh_ts = a["qc"].get(m, {}).get(ts)
        idx = a["ic"].get(m, pd.DatetimeIndex([]))
        if y is None or len(y) == 0:
            continue
        for period, hr in [
            ("deň (08--20)", range(8, 20)),
            ("noc (20--08)", list(range(20, 24)) + list(range(0, 8))),
        ]:
            mask = np.isin(idx.hour, list(hr))
            yp, qp = y[mask], qh_ts[mask]
            s = _sim_profit(yp, qp)
            pb = _pinball_scalar(yp, qp, ts)
            rows.append(
                f"    {lbl(m):<10} & {period} & {pb:.4f} & "
                f"{s['total_profit']:.2f} & {s['win_rate']*100:.1f} \\\\"
            )
        rows.append(r"    \addlinespace")
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Výkonnosť modelov v~dennom (08:00--20:00) a~nočnom (20:00--08:00)
  období~--- {dir_label(direction)}.}}
\label{{tab:day-night-{direction}}}
\small
\begin{{tabular}}{{l l r r r}}
\toprule
Model & Obdobie & $\overline{{\mathrm{{PB}}}}$ & Profit\,(\euro/MW) & WR\,(\%)\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab29_day_night",
        direction,
    )


def tab30_workday_weekend(a: dict, direction: str):
    svk = holidays.SK()
    rows = []
    for m in a["models"]:
        ts = a["ts"][m]
        y = a["yc"].get(m)
        qh_ts = a["qc"].get(m, {}).get(ts)
        idx = a["ic"].get(m, pd.DatetimeIndex([]))
        if y is None or len(y) == 0:
            continue
        dates = idx.date
        dow = idx.dayofweek
        is_hol = np.array([d in svk for d in dates])
        dayoff = (dow >= 5) | is_hol
        for period, mask in [("pracovný", ~dayoff), ("voľno", dayoff)]:
            if mask.sum() == 0:
                continue
            yp, qp = y[mask], qh_ts[mask]
            s = _sim_profit(yp, qp)
            pb = _pinball_scalar(yp, qp, ts)
            rows.append(
                f"    {lbl(m):<10} & {period} & {pb:.4f} & "
                f"{s['total_profit']:.2f} & {s['win_rate']*100:.1f} \\\\"
            )
        rows.append(r"    \addlinespace")
    save_tex(
        rf"""\begin{{table}}[htbp]
\centering
\caption{{Výkonnosť modelov v~pracovných dňoch a~počas voľna~---
  {dir_label(direction)}.}}
\label{{tab:workday-weekend-{direction}}}
\small
\begin{{tabular}}{{l l r r r}}
\toprule
Model & Deň & $\overline{{\mathrm{{PB}}}}$ & Profit\,(\euro/MW) & WR\,(\%)\\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}""",
        "tab30_workday_weekend",
        direction,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  ORCHESTRÁTOR
# ═══════════════════════════════════════════════════════════════════════════════


def run_direction(direction: str) -> Optional[dict]:
    print(f"\n{'═'*60}")
    print(f"  Generovanie výsledkov — {dir_label_plain(direction)}")
    print(f"  Adresár: {_results_dir(direction)}")
    print(f"{'═'*60}")

    if not check_results(direction):
        return None

    print("\n  Načítavam súhrnné tabuľky...")
    df_all = load_summaries(direction)
    print(f"  Celkovo {len(df_all):,} riadkov")

    print("\n  Agregácia metrík (načítavam aj predikcie z fold_XX/)...")
    a = aggregate(df_all, direction)
    print(f"  Modely: {a['models']}")
    print(f"  Kvantily: {a['quants']}")

    print("\n── TABUĽKY ─────────────────────────────────────────")
    tab01_pinball(a, direction)
    tab02_calibration(a, direction)
    tab04_profit(a, direction)
    tab05_summary(a, direction)
    tab06_topsis(a, direction)
    tab08_feature_importance(direction)

    print("\n── GRAFY ───────────────────────────────────────────")
    fig11_profit_curves(a, direction)
    fig12_calibration(a, direction)
    fig13_fan_chart(a, direction)
    fig15_residuals_day(a, direction)
    fig16_feature_importance(direction)
    fig18_profit_heatmap(a, direction)

    print("\n── ŠTATISTICKÉ TESTY ───────────────────────────────")
    tab22_kupiec_full(a, direction)
    tab26_baseline_vs_ml(a, direction)

    print("\n── SEGMENTÁCIA ─────────────────────────────────────")
    tab29_day_night(a, direction)
    tab30_workday_weekend(a, direction)

    return a


def main():
    parser = argparse.ArgumentParser(description="Generátor výsledkov — aFRR B.2")
    parser.add_argument(
        "--direction",
        choices=["down", "up"],
        default="down",
        help="Smer aukcie (default: down = aFRR−)",
    )
    parser.add_argument(
        "--both",
        action="store_true",
        help="Spusti pre oba smery a vygeneruj fig20 + tab28",
    )
    args = parser.parse_args()

    directions = ["down", "up"] if args.both else [args.direction]
    results = {}

    for d in directions:
        agg = run_direction(d)
        if agg:
            results[d] = agg

    print(f"\n{'═'*60}")
    print(f"  Hotovo!")
    print(f"  Tabuľky: {TABLE_DIR}")
    print(f"  Grafy:   {FIG_DIR}")
    print(f"\n  Vygenerované tabuľky (per smer):")
    core_tables = [
        ("tab01", "Pinball strata per kvantil"),
        ("tab02", "Kalibračná tabuľka"),
        ("tab04", "Simulovaný profit"),
        ("tab05", "Súhrnné porovnanie modelov"),
        ("tab06", "TOPSIS ranking"),
        ("tab08", "Top 10 prediktorov per model"),
        ("tab22", "Kupiecov POF test"),
        ("tab26", "ML vs. naivný baseline (DM test)"),
        ("tab29", "Výkonnosť deň/noc"),
        ("tab30", "Výkonnosť pracovný deň/voľno"),
    ]
    for tag, desc in core_tables:
        for d in directions:
            matches = list(TABLE_DIR.glob(f"{tag}_*_{d}.tex"))
            status = "✓" if matches else "✗ (chýba)"
            print(f"    {status}  {desc} [{d}]")
    if "down" in results and "up" in results:
        print(f"      Direction comparison [oba smery]")
    print(f"{'═'*60}\n")


if __name__ == "__main__":
    main()
