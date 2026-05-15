"""
run_pipeline.py


  python run_pipeline.py --step all --direction both
  python run_pipeline.py --step lgbm --direction up
  python run_pipeline.py --step eda --direction down
  python run_pipeline.py --step compare_eda
  python run_pipeline.py --step all --direction both   # oba smery
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from data_loader import load_dataset, logit_inverse, FEATURE_COLS
from walk_forward import WalkForwardSplitter, split_fold, save_fold_predictions
from baselines import run_baselines_on_fold
from models.lqr import run_lqr_on_fold
from models.lgbm import run_lgbm_on_fold
from models.qrf import run_qrf_on_fold
from models.mlp import run_mlp_on_fold
from metrics import (
    evaluate_model,
    pinball_per_quantile,
    profit_by_quantile,
    calibration_table,
    kupiec_table,
    optimal_tau,
    crossing_rate,
)
from eda import run_full_eda, run_compare_eda

np.random.seed(config.RANDOM_SEED)


# ══════════════════════════════════════════════════════════════════════════
# POMOCNÉ FUNKCIE
# ══════════════════════════════════════════════════════════════════════════


def load_data() -> pd.DataFrame:
    print(
        f"\n {'>'*3} Smer: {config.DIRECTION_LABEL_PLAIN} | "
        f"F_MAX = {config.F_MAX} | Results → {config.RESULTS_DIR}"
    )
    df = load_dataset(config.AFRR_PKL, config.EXCEL_FILE)
    return df


def _safe_run(step_name: str, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except Exception as exc:
        print(f"\n{'!'*60}")
        print(f"  CHYBA v kroku '{step_name}': {exc}")
        traceback.print_exc()
        print(f"  Pokračujem na ďalší krok...")
        print(f"{'!'*60}\n")


def _profit_summary(model_name, preds, fold):
    opt_tau = optimal_tau(preds["y_val"], preds["val"])
    test_profit = profit_by_quantile(preds["y_test"], preds["test"])
    print(
        f"    {model_name:<20} | opt_tau(val)={opt_tau:.2f} | "
        f"profit(test@opt_tau)="
        f"{test_profit.loc[opt_tau, 'total_profit']:.2f} €/MW"
    )


# ══════════════════════════════════════════════════════════════════════════
# KROKY PIPELINE
# ══════════════════════════════════════════════════════════════════════════


def step_eda(df: pd.DataFrame):
    print(f"\n{'═'*60}")
    print(f"  EDA ({config.DIRECTION_LABEL_PLAIN})")
    print(f"{'═'*60}")
    run_full_eda(df, output_dir=config.FIGURES_DIR)


def step_compare_eda():
    print(f"\n{'═'*60}")
    print(f"  POROVNÁVACIA EDA — aFRR− vs. aFRR+")
    print(f"{'═'*60}")
    df_down = load_dataset(config.AFRR_PKL, config.EXCEL_FILE, direction="down")
    df_up = load_dataset(config.AFRR_PKL, config.EXCEL_FILE, direction="up")
    run_compare_eda(df_down, df_up, output_dir=config.FIGURES_COMPARE_DIR)


def step_wf_summary(df: pd.DataFrame):
    print(f"\n{'═'*60}")
    print(f"  Walk-forward prehľad ({config.DIRECTION_LABEL_PLAIN})")
    print(f"{'═'*60}")
    WalkForwardSplitter(df).print_summary()


# baselines


def step_baselines(df: pd.DataFrame):
    print(f"\n{'═'*60}")
    print(f"  BASELINES ({config.DIRECTION_LABEL_PLAIN})")
    print(f"{'═'*60}")

    feature_cols = [
        c for c in df.columns if c not in (config.TARGET_COL, config.TARGET_LOGIT_COL)
    ]
    splitter = WalkForwardSplitter(df)
    folds = splitter.print_summary()
    all_results = []

    for fold in folds:
        print(f"\n── {fold.summary()} ──")
        t0 = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = split_fold(
            df, fold, config.TARGET_COL, feature_cols
        )

        preds_all = run_baselines_on_fold(
            fold, X_tr, y_tr, X_va, y_va, X_te, y_te, quantiles=config.QUANTILES
        )

        for model_name, preds in preds_all.items():
            for sn in ["val", "test"]:
                idx = fold.val_idx if sn == "val" else fold.test_idx
                save_fold_predictions(
                    fold,
                    f"{model_name}_{sn}",
                    df.index[idx],
                    preds[f"y_{sn}"],
                    preds[sn],
                    config.RESULTS_DIR,
                )

            eval_df = evaluate_model(
                preds["y_test"],
                preds["test"],
                model_name,
                f"fold_{fold.fold_id:02d}_test",
            )
            eval_df["fold"] = fold.fold_id
            all_results.append(eval_df)
            _profit_summary(model_name, preds, fold)

        print(f"    {time.time()-t0:.1f}s")

    if all_results:
        summary = pd.concat(all_results)
        summary.to_parquet(config.RESULTS_DIR / "baselines_summary.parquet")
        print(f"\n── Pinball loss (test) [{config.DIRECTION_LABEL_PLAIN}] ──")
        print(
            summary.groupby("model")["pinball_loss"]
            .mean()
            .sort_values()
            .round(4)
            .to_string()
        )
        _plot_profit_curves(summary, "baselines_profit_curves")


# lqr


def step_lqr(df: pd.DataFrame):
    print(f"\n{'═'*60}")
    print(f"  LQR + LASSO ({config.DIRECTION_LABEL_PLAIN})")
    print(f"{'═'*60}")

    feature_cols = [
        c for c in df.columns if c not in (config.TARGET_COL, config.TARGET_LOGIT_COL)
    ]
    splitter = WalkForwardSplitter(df)
    folds = splitter.print_summary()
    all_results, tuning_records, importance_records = [], [], []

    for fold in folds:
        print(f"\n── {fold.summary()} ──")
        t0 = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = split_fold(
            df, fold, config.TARGET_COL, feature_cols
        )

        lqr_preds = run_lqr_on_fold(
            fold=fold,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            X_test=X_te,
            y_test=y_te,
            quantiles=config.QUANTILES,
            target_logit_col=config.TARGET_LOGIT_COL,
            f_min=config.F_MIN,
            f_max=config.F_MAX,
            df_full=df,
        )

        for mn, preds in lqr_preds.items():
            for sn in ["val", "test"]:
                idx = fold.val_idx if sn == "val" else fold.test_idx
                save_fold_predictions(
                    fold,
                    f"{mn}_{sn}",
                    df.index[idx],
                    preds[f"y_{sn}"],
                    preds[sn],
                    config.RESULTS_DIR,
                    extra_meta={"best_alpha": preds["meta"]["best_alpha"]},
                )

            eval_df = evaluate_model(
                preds["y_test"], preds["test"], mn, f"fold_{fold.fold_id:02d}_test"
            )
            eval_df["fold"] = fold.fold_id
            all_results.append(eval_df)

            td = preds["meta"]["tuning_history"].copy()
            td["fold"] = fold.fold_id
            td["best_alpha"] = preds["meta"]["best_alpha"]
            tuning_records.append(td)

            fi = preds["meta"].get("feature_importance")
            if fi is not None and len(fi) > 0:
                fi_df = fi.to_frame(name="importance")
                fi_df["fold"] = fold.fold_id
                importance_records.append(fi_df)

            _profit_summary(mn, preds, fold)
        print(f"   {time.time()-t0:.1f}s")

    if all_results:
        pd.concat(all_results).to_parquet(config.RESULTS_DIR / "lqr_summary.parquet")
        pd.concat(tuning_records).to_parquet(
            config.RESULTS_DIR / "lqr_tuning_history.parquet"
        )
        if importance_records:
            pd.concat(importance_records).to_parquet(
                config.RESULTS_DIR / "lqr_feature_importance.parquet"
            )
        print(f"\n  Uložené do {config.RESULTS_DIR}")


# qrf


def step_qrf(df: pd.DataFrame, n_trials: int = 40):
    print(f"\n{'═'*60}")
    print(f"  QRF ({config.DIRECTION_LABEL_PLAIN}, {n_trials} trialov)")
    print(f"{'═'*60}")

    feature_cols = [
        c for c in df.columns if c not in (config.TARGET_COL, config.TARGET_LOGIT_COL)
    ]
    splitter = WalkForwardSplitter(df)
    folds = splitter.print_summary()
    all_results, tuning_records, importance_records = [], [], []

    for fold in folds:
        print(f"\n── {fold.summary()} ──")
        t0 = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = split_fold(
            df, fold, config.TARGET_COL, feature_cols
        )

        qrf_preds = run_qrf_on_fold(
            fold=fold,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            X_test=X_te,
            y_test=y_te,
            quantiles=config.QUANTILES,
            target_logit_col=config.TARGET_LOGIT_COL,
            f_min=config.F_MIN,
            f_max=config.F_MAX,
            df_full=df,
            n_trials=n_trials,
        )

        for mn, preds in qrf_preds.items():
            for sn in ["val", "test"]:
                idx = fold.val_idx if sn == "val" else fold.test_idx
                save_fold_predictions(
                    fold,
                    f"{mn}_{sn}",
                    df.index[idx],
                    preds[f"y_{sn}"],
                    preds[sn],
                    config.RESULTS_DIR,
                    extra_meta={
                        "best_params": preds["meta"]["best_params"],
                        "best_val_pinball": preds["meta"]["best_value_val_pinball"],
                    },
                )

            eval_df = evaluate_model(
                preds["y_test"], preds["test"], mn, f"fold_{fold.fold_id:02d}_test"
            )
            eval_df["fold"] = fold.fold_id
            all_results.append(eval_df)

            th = preds["meta"]["tuning_history"]
            if not th.empty:
                th = th.copy()
                th["fold"] = fold.fold_id
                tuning_records.append(th)

            fi = preds["meta"]["feature_importance"].to_frame()
            fi["fold"] = fold.fold_id
            importance_records.append(fi)

            _profit_summary(mn, preds, fold)
        print(f"   {time.time()-t0:.1f}s")

    if all_results:
        pd.concat(all_results).to_parquet(config.RESULTS_DIR / "qrf_summary.parquet")
        if tuning_records:
            ta = pd.concat(tuning_records, ignore_index=True)
            for col in ta.select_dtypes(include=["object"]).columns:
                ta[col] = ta[col].astype(str)
            ta.to_parquet(config.RESULTS_DIR / "qrf_tuning_history.parquet")
        if importance_records:
            pd.concat(importance_records).to_parquet(
                config.RESULTS_DIR / "qrf_feature_importance.parquet"
            )
        print(f"\n  Uložené do {config.RESULTS_DIR}")


# lightgbm


def step_lgbm(df: pd.DataFrame, n_trials: int = 40):
    print(f"\n{'═'*60}")
    print(f"  LightGBM ({config.DIRECTION_LABEL_PLAIN}, {n_trials} trialov)")
    print(f"{'═'*60}")

    feature_cols = [
        c for c in df.columns if c not in (config.TARGET_COL, config.TARGET_LOGIT_COL)
    ]
    splitter = WalkForwardSplitter(df)
    folds = splitter.print_summary()
    all_results, tuning_records, importance_records = [], [], []

    for fold in folds:
        print(f"\n── {fold.summary()} ──")
        t0 = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = split_fold(
            df, fold, config.TARGET_COL, feature_cols
        )

        lgbm_preds = run_lgbm_on_fold(
            fold=fold,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            X_test=X_te,
            y_test=y_te,
            quantiles=config.QUANTILES,
            target_logit_col=config.TARGET_LOGIT_COL,
            f_min=config.F_MIN,
            f_max=config.F_MAX,
            df_full=df,
            n_trials=n_trials,
        )

        for mn, preds in lgbm_preds.items():
            for sn in ["val", "test"]:
                idx = fold.val_idx if sn == "val" else fold.test_idx
                save_fold_predictions(
                    fold,
                    f"{mn}_{sn}",
                    df.index[idx],
                    preds[f"y_{sn}"],
                    preds[sn],
                    config.RESULTS_DIR,
                    extra_meta={
                        "best_params": preds["meta"]["best_params"],
                        "best_val_pinball": preds["meta"]["best_value_val_pinball"],
                    },
                )

            eval_df = evaluate_model(
                preds["y_test"], preds["test"], mn, f"fold_{fold.fold_id:02d}_test"
            )
            eval_df["fold"] = fold.fold_id
            all_results.append(eval_df)

            th = preds["meta"]["tuning_history"]
            if not th.empty:
                th = th.copy()
                th["fold"] = fold.fold_id
                tuning_records.append(th)

            fi = preds["meta"].get("feature_importance")
            if fi is not None and len(fi) > 0:
                fi_df = fi.to_frame(name="importance")
                fi_df["fold"] = fold.fold_id
                importance_records.append(fi_df)

            _profit_summary(mn, preds, fold)
        print(f"   {time.time()-t0:.1f}s")

    if all_results:
        pd.concat(all_results).to_parquet(config.RESULTS_DIR / "lgbm_summary.parquet")
        if tuning_records:
            ta = pd.concat(tuning_records, ignore_index=True)
            for col in ta.select_dtypes(include=["object"]).columns:
                ta[col] = ta[col].astype(str)
            ta.to_parquet(config.RESULTS_DIR / "lgbm_tuning_history.parquet")
        if importance_records:
            pd.concat(importance_records).to_parquet(
                config.RESULTS_DIR / "lgbm_feature_importance.parquet"
            )
        print(f"\n  Uložené do {config.RESULTS_DIR}")


# mlp


def step_mlp(df: pd.DataFrame, n_trials: int = 30):
    print(f"\n{'═'*60}")
    print(f"  MLP ({config.DIRECTION_LABEL_PLAIN}, {n_trials} trialov)")
    print(f"{'═'*60}")

    feature_cols = [
        c for c in df.columns if c not in (config.TARGET_COL, config.TARGET_LOGIT_COL)
    ]
    splitter = WalkForwardSplitter(df)
    folds = splitter.print_summary()
    all_results, tuning_records = [], []

    for fold in folds:
        print(f"\n── {fold.summary()} ──")
        t0 = time.time()
        X_tr, y_tr, X_va, y_va, X_te, y_te = split_fold(
            df, fold, config.TARGET_COL, feature_cols
        )

        mlp_preds = run_mlp_on_fold(
            fold=fold,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            X_test=X_te,
            y_test=y_te,
            quantiles=config.QUANTILES,
            target_logit_col=config.TARGET_LOGIT_COL,
            f_min=config.F_MIN,
            f_max=config.F_MAX,
            df_full=df,
            n_trials=n_trials,
        )

        for mn, preds in mlp_preds.items():
            for sn in ["val", "test"]:
                idx = fold.val_idx if sn == "val" else fold.test_idx
                save_fold_predictions(
                    fold,
                    f"{mn}_{sn}",
                    df.index[idx],
                    preds[f"y_{sn}"],
                    preds[sn],
                    config.RESULTS_DIR,
                    extra_meta={
                        "best_params": preds["meta"]["best_params"],
                        "best_val_pinball": preds["meta"]["best_value_val_pinball"],
                        "n_features": preds["meta"]["n_features"],
                    },
                )

            eval_df = evaluate_model(
                preds["y_test"], preds["test"], mn, f"fold_{fold.fold_id:02d}_test"
            )
            eval_df["fold"] = fold.fold_id
            all_results.append(eval_df)

            th = preds["meta"]["tuning_history"]
            if not th.empty:
                th = th.copy()
                th["fold"] = fold.fold_id
                tuning_records.append(th)

            _profit_summary(mn, preds, fold)
        print(f"   {time.time()-t0:.1f}s")

    if all_results:
        pd.concat(all_results).to_parquet(config.RESULTS_DIR / "mlp_summary.parquet")
        if tuning_records:
            ta = pd.concat(tuning_records, ignore_index=True)
            for col in ta.select_dtypes(include=["object"]).columns:
                ta[col] = ta[col].astype(str)
            ta.to_parquet(config.RESULTS_DIR / "mlp_tuning_history.parquet")
        print(f"\n  Uložené do {config.RESULTS_DIR}")


# ══════════════════════════════════════════════════════════════════════════
# PIPELINE PRE JEDEN SMER
# ══════════════════════════════════════════════════════════════════════════


STEP_MAP = {
    "eda": step_eda,
    "wf_summary": step_wf_summary,
    "baselines": step_baselines,
    "lqr": step_lqr,
    "lgbm": step_lgbm,
    "qrf": step_qrf,
    "mlp": step_mlp,
}

ALL_MODEL_STEPS = ["baselines", "lqr", "lgbm", "qrf", "mlp"]


def run_for_direction(direction: str, step: str):
    """
    Spustí zadaný krok pre jeden smer.
    Pri step="all" spustí všetko, pri chybe preskočí na ďalší krok.
    """
    config.set_direction(direction)
    print(f"\n{'#'*60}")
    print(f"  PIPELINE — {config.DIRECTION_LABEL_PLAIN}")
    print(f"  F_MAX = {config.F_MAX}  |  Výstup: {config.RESULTS_DIR}")
    print(f"{'#'*60}")

    df = load_data()

    if step == "all":
        _safe_run("eda", step_eda, df)
        _safe_run("wf_summary", step_wf_summary, df)
        for model_step in ALL_MODEL_STEPS:
            _safe_run(model_step, STEP_MAP[model_step], df)
    elif step in STEP_MAP:
        STEP_MAP[step](df)
    else:
        print(f"  Neznámy krok: {step}")


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="aFRR ML pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
  python run_pipeline.py --step all --direction both
  python run_pipeline.py --step lgbm --direction up
  python run_pipeline.py --step compare_eda
  python run_pipeline.py --step eda --direction down
""",
    )
    parser.add_argument(
        "--step",
        choices=[
            "eda",
            "compare_eda",
            "wf_summary",
            "baselines",
            "lqr",
            "lgbm",
            "qrf",
            "mlp",
            "all",
        ],
        default="all",
        help="Ktorý krok spustiť (default: all)",
    )
    parser.add_argument(
        "--direction",
        "-d",
        choices=["down", "up", "both"],
        default="down",
        help="Smer aukcie: down=aFRR−, up=aFRR+, both=oba postupne (default: down)",
    )

    args = parser.parse_args()

    t_global = time.time()

    if args.step == "compare_eda":
        step_compare_eda()
        print(f"\n Hotovo ({time.time()-t_global:.0f}s).")
        return

    directions = ["down", "up"] if args.direction == "both" else [args.direction]

    for d in directions:
        run_for_direction(d, args.step)

    if args.direction == "both" and args.step == "all":
        _safe_run("compare_eda", step_compare_eda)

    elapsed = time.time() - t_global
    print(f"\n{'='*60}")
    print(f"  PIPELINE DOKONČENÝ ({elapsed:.0f}s)")
    print(f"  Smery: {', '.join(directions)}")
    print(f"  Krok:  {args.step}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
