"""
eda.py

Exploratívna analýza dát pre aFRR trh.
"""

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import config

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
plt.rcParams.update(
    {
        "figure.dpi": config.FIGURE_DPI,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
    }
)

COLOR_DOWN = "#3498db"
COLOR_UP = "#e74c3c"


def _save(fig, name, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{name}.png"
    fig.savefig(path, dpi=config.FIGURE_DPI)
    print(f"  Uložený: {path}")
    plt.close(fig)
    return path


# ══════════════════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════════════════


def plot_target_distribution(df, target_col, output_dir):
    y = df[target_col].dropna()
    price_cap = config.get_price_cap(config.DIRECTION)
    cap_pct = (y >= price_cap * 0.99).mean() * 100
    color = COLOR_DOWN if config.DIRECTION == "down" else COLOR_UP

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(y, bins=80, density=True, color=color, alpha=0.6, label="hustota")
    y.plot.kde(ax=ax, color="#1a252f", lw=1.8, label="KDE")
    ax.axvline(
        price_cap, color="#e74c3c", ls="--", lw=1.5, label=f"Strop {price_cap} €/MW"
    )
    for p, ls in [(0.1, ":"), (0.25, "-."), (0.5, "-")]:
        v = y.quantile(p)
        ax.axvline(
            v,
            color="#7f8c8d",
            ls=ls,
            lw=1.2,
            alpha=0.8,
            label=f"Q{int(p*100)} = {v:.2f}",
        )
    ax.set_xlim(max(0, y.min() - 0.5), price_cap * 1.05)
    ax.set_xlabel("Marg_Price (€/MW)")
    ax.set_ylabel("Hustota pravdepodobnosti")
    # ax.set_title(f"Distribúcia marginálnej ceny ({config.DIRECTION_LABEL_PLAIN})")
    ax.legend(fontsize=8)
    ax.text(
        0.97,
        0.97,
        f"Pri strope: {cap_pct:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=0.7),
    )
    fig.tight_layout()
    _save(fig, "01_target_distribution", output_dir)


def plot_seasonal_profiles(df, target_col, output_dir):
    ts = df.index
    df_s = df[[target_col]].copy()
    df_s["hodina"] = ts.hour
    df_s["slot"] = ts.hour * 4 + ts.minute // 15
    df_s["den_tyzdna"] = ts.dayofweek
    den_labels = ["Po", "Ut", "St", "Št", "Pi", "So", "Ne"]
    color = COLOR_DOWN if config.DIRECTION == "down" else COLOR_UP

    # Heatmapa
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    pivot = df_s.pivot_table(
        values=target_col, index="hodina", columns="den_tyzdna", aggfunc="mean"
    )
    pivot.columns = den_labels
    sns.heatmap(
        pivot,
        ax=ax1,
        cmap="YlOrRd",
        annot=False,
        linewidths=0.5,
        cbar_kws={"label": "€/MW"},
    )
    ax1.set_title(f"Priemerná cena: Hodina × Deň ({config.DIRECTION_LABEL_PLAIN})")
    ax1.set_xlabel("Deň v týždni")
    ax1.set_ylabel("Hodina dňa")
    ax1.tick_params(axis="y", rotation=0)
    fig1.tight_layout()
    _save(fig1, "02a_seasonal_heatmap", output_dir)

    # Denný profil
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    daily = df_s.groupby("slot")[target_col]
    x = np.arange(96)
    ax2.fill_between(
        x,
        daily.quantile(0.25),
        daily.quantile(0.75),
        alpha=0.3,
        color=color,
        label="IQR",
    )
    ax2.plot(x, daily.median(), color="#2c3e50", lw=2.5, label="Medián")
    ax2.set_xticks(np.arange(0, 96, 4))
    ax2.set_xticklabels(
        [f"{h:02d}:00" for h in range(24)], rotation=45, ha="right", fontsize=9
    )
    ax2.set_xlim(0, 95)
    ax2.set_title(f"Denný profil ({config.DIRECTION_LABEL_PLAIN})")
    ax2.set_xlabel("Čas dňa")
    ax2.set_ylabel("Marginálna cena (€/MW)")
    ax2.legend()
    fig2.tight_layout()
    _save(fig2, "02b_seasonal_daily_profile", output_dir)


def plot_feature_correlations(df, target_col, top_n, output_dir):
    feat_cols = [c for c in df.columns if c != target_col]
    corrs = df[feat_cols].corrwith(df[target_col]).dropna()
    corrs = corrs.reindex(corrs.abs().sort_values(ascending=False).index)
    top = corrs.head(top_n)

    fig, ax = plt.subplots(figsize=(9, top_n * 0.3 + 1.5))
    colors = ["#e74c3c" if v > 0 else "#3498db" for v in top.values]
    ax.barh(range(len(top)), top.values, color=colors, alpha=0.8)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Pearsonova korelácia s Marg_Price")
    # ax.set_title(f"Top {top_n} prediktorov ({config.DIRECTION_LABEL_PLAIN})")
    for i, v in enumerate(top.values):
        ax.text(
            v + 0.005 * np.sign(v),
            i,
            f"{v:.3f}",
            va="center",
            fontsize=7,
            color="#2c3e50",
        )
    fig.tight_layout()
    _save(fig, "03_feature_correlations", output_dir)


def run_full_eda(df, target_col="Marg_Price", output_dir=None):
    if output_dir is None:
        output_dir = config.FIGURES_DIR
    output_dir = Path(output_dir)
    price_cap = config.get_price_cap(config.DIRECTION)

    print(f"\n{'='*60}")
    print(f"  EDA — {config.DIRECTION_LABEL_PLAIN} — {len(df):,} obs")
    print(f"  Strop: {price_cap} €/MW | Výstup: {output_dir}")
    print(f"{'='*60}\n")

    y = df[target_col]
    for k, v in {
        "count": len(y),
        "mean": f"{y.mean():.3f}",
        "std": f"{y.std():.3f}",
        "min": f"{y.min():.3f}",
        "median": f"{y.median():.3f}",
        "max": f"{y.max():.3f}",
        "% at cap": f"{(y >= price_cap * 0.99).mean() * 100:.2f}%",
    }.items():
        print(f"  {k:<12}: {v}")
    print()

    df_clean = df.drop(columns=["Marg_Price_logit"], errors="ignore")
    plot_target_distribution(df_clean, target_col, output_dir)
    plot_seasonal_profiles(df_clean, target_col, output_dir)
    plot_feature_correlations(df_clean, target_col, top_n=10, output_dir=output_dir)
    print(f"\n  EDA hotová ({config.DIRECTION_LABEL_PLAIN}).\n")


# ══════════════════════════════════════════════════════════════════════════
# GRAFY VEDĽA SEBA
# ══════════════════════════════════════════════════════════════════════════


def compare_target_distributions(df_down, df_up, target_col, output_dir):
    y_d = df_down[target_col].dropna()
    y_u = df_up[target_col].dropna()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # aFRR−
    ax = axes[0]
    ax.hist(y_d, bins=80, density=True, color=COLOR_DOWN, alpha=0.6)
    y_d.plot.kde(ax=ax, color="#1a252f", lw=1.8)
    ax.axvline(
        config.PRICE_CAP_MINUS,
        color="#e74c3c",
        ls="--",
        lw=1.5,
        label=f"Strop {config.PRICE_CAP_MINUS}",
    )
    cap_pct = (y_d >= config.PRICE_CAP_MINUS * 0.99).mean() * 100
    ax.text(
        0.97,
        0.97,
        f"Pri strope: {cap_pct:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=0.7),
    )
    ax.set_xlim(max(0, y_d.min() - 0.5), config.PRICE_CAP_MINUS * 1.1)
    ax.set_xlabel("€/MW")
    ax.set_ylabel("Hustota")
    # ax.set_title("A — aFRR−")
    ax.legend(fontsize=8)

    # aFRR+
    ax = axes[1]
    ax.hist(y_u, bins=80, density=True, color=COLOR_UP, alpha=0.6)
    y_u.plot.kde(ax=ax, color="#1a252f", lw=1.8)
    ax.axvline(
        config.PRICE_CAP_PLUS,
        color="#e74c3c",
        ls="--",
        lw=1.5,
        label=f"Strop {config.PRICE_CAP_PLUS}",
    )
    cap_pct = (y_u >= config.PRICE_CAP_PLUS * 0.99).mean() * 100
    ax.text(
        0.97,
        0.97,
        f"Pri strope: {cap_pct:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", fc="white", alpha=0.7),
    )
    ax.set_xlim(max(0, y_u.min() - 0.5), config.PRICE_CAP_PLUS * 1.05)
    ax.set_xlabel("€/MW")
    # ax.set_title("B — aFRR+")
    ax.legend(fontsize=8)

    # fig.suptitle(
    #     "Porovnanie distribúcií marginálnej ceny: aFRR− vs. aFRR+",
    #     fontsize=14,
    #     fontweight="bold",
    #     y=1.02,
    # )
    fig.tight_layout()
    _save(fig, "compare_01_distributions", output_dir)


def compare_seasonal_heatmaps(df_down, df_up, target_col, output_dir):
    den_labels = ["Po", "Ut", "St", "Št", "Pi", "So", "Ne"]
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, df, label, cmap in [
        (axes[0], df_down, "aFRR−", "Blues"),
        (axes[1], df_up, "aFRR+", "Reds"),
    ]:
        df_s = df[[target_col]].copy()
        df_s["hodina"] = df.index.hour
        df_s["den_tyzdna"] = df.index.dayofweek
        pivot = df_s.pivot_table(
            values=target_col, index="hodina", columns="den_tyzdna", aggfunc="mean"
        )
        pivot.columns = den_labels
        sns.heatmap(
            pivot,
            ax=ax,
            cmap=cmap,
            annot=False,
            linewidths=0.5,
            cbar_kws={"label": "€/MW"},
        )
        # ax.set_title(label, fontsize=13)
        ax.set_xlabel("Deň v týždni")
        ax.set_ylabel("Hodina dňa")
        ax.tick_params(axis="y", rotation=0)

    # fig.suptitle(
    #     "Priemerná cena: Hodina × Deň v týždni", fontsize=14, fontweight="bold", y=1.02
    # )
    fig.tight_layout()
    _save(fig, "compare_02a_heatmaps", output_dir)


def compare_daily_profiles(df_down, df_up, target_col, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(18, 5))

    for ax, df, label, color, cap in [
        (axes[0], df_down, "aFRR−", COLOR_DOWN, config.PRICE_CAP_MINUS),
        (axes[1], df_up, "aFRR+", COLOR_UP, config.PRICE_CAP_PLUS),
    ]:
        slots = df.index.hour * 4 + df.index.minute // 15
        df_s = pd.DataFrame({target_col: df[target_col].values, "slot": slots})
        daily = df_s.groupby("slot")[target_col]
        x = np.arange(96)
        ax.fill_between(
            x,
            daily.quantile(0.25),
            daily.quantile(0.75),
            alpha=0.3,
            color=color,
            label="IQR",
        )
        ax.plot(x, daily.median(), color="#2c3e50", lw=2.5, label="Medián")
        ax.axhline(cap, color="#e74c3c", ls="--", lw=1, alpha=0.7, label=f"Strop {cap}")
        ax.set_xticks(np.arange(0, 96, 4))
        ax.set_xticklabels(
            [f"{h:02d}:00" for h in range(24)], rotation=45, ha="right", fontsize=8
        )
        ax.set_xlim(0, 95)
        ax.set_xlabel("Čas dňa")
        ax.set_ylabel("€/MW")
        # ax.set_title(label, fontsize=13)
        ax.legend(fontsize=8)

    # fig.suptitle(
    #     "Denný profil marginálnej ceny (96 slotov)",
    #     fontsize=14,
    #     fontweight="bold",
    #     y=1.02,
    # )
    fig.tight_layout()
    _save(fig, "compare_02b_daily_profiles", output_dir)


def compare_feature_correlations(df_down, df_up, target_col, top_n, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, top_n * 0.35 + 2))

    for ax, df, label in [
        (axes[0], df_down, "aFRR−"),
        (axes[1], df_up, "aFRR+"),
    ]:
        feat_cols = [c for c in df.columns if c != target_col]
        corrs = df[feat_cols].corrwith(df[target_col]).dropna()
        corrs = corrs.reindex(corrs.abs().sort_values(ascending=False).index)
        top = corrs.head(top_n)
        colors = ["#e74c3c" if v > 0 else "#3498db" for v in top.values]
        ax.barh(range(len(top)), top.values, color=colors, alpha=0.8)
        ax.set_yticks(range(len(top)))
        ax.set_yticklabels(top.index, fontsize=8)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Pearsonova korelácia")
        # ax.set_title(label, fontsize=13)
        for i, v in enumerate(top.values):
            ax.text(v + 0.005 * np.sign(v), i, f"{v:.3f}", va="center", fontsize=7)

    # fig.suptitle(
    #     f"Top {top_n} prediktorov — korelácia s targetom",
    #     fontsize=14,
    #     fontweight="bold",
    #     y=1.02,
    # )
    fig.tight_layout()
    _save(fig, "compare_03_correlations", output_dir)


def compare_dayoff(df_down, df_up, target_col, output_dir):
    if "Day_off" not in df_down.columns or "Day_off" not in df_up.columns:
        print("  ⚠ Day_off stĺpec chýba — preskakujem compare_dayoff")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    for ax, df, label, color in [
        (axes[0], df_down, "aFRR−", COLOR_DOWN),
        (axes[1], df_up, "aFRR+", COLOR_UP),
    ]:
        slots = df.index.hour * 4 + df.index.minute // 15
        df_s = pd.DataFrame(
            {
                target_col: df[target_col].values,
                "Day_off": df["Day_off"].values,
                "slot": slots,
            }
        )
        for dayoff, lbl, col, ls in [
            (0, "Pracovný deň", color, "-"),
            (1, "Víkend / sviatok", "#95a5a6", "--"),
        ]:
            sub = df_s[df_s["Day_off"] == dayoff].groupby("slot")[target_col]
            x = np.arange(96)
            ax.fill_between(
                x, sub.quantile(0.25), sub.quantile(0.75), alpha=0.12, color=col
            )
            ax.plot(x, sub.median(), color=col, ls=ls, lw=2, label=lbl)
        ax.set_xticks(np.arange(0, 96, 8))
        ax.set_xticklabels(
            [f"{h:02d}:00" for h in range(0, 24, 2)], rotation=45, fontsize=8
        )
        ax.set_ylabel("Mediánová cena (€/MW)")
        ax.set_xlabel("Čas dňa")
        # ax.set_title(label, fontsize=13)
        ax.legend(fontsize=9)

    # fig.suptitle(
    #     "Vplyv Day_off na intradenný profil ceny",
    #     fontsize=14,
    #     fontweight="bold",
    #     y=1.02,
    # )
    fig.tight_layout()
    _save(fig, "compare_04_dayoff", output_dir)


def compare_cross_correlation(df_down, df_up, target_col, output_dir):
    s_d = df_down[target_col][~df_down.index.duplicated(keep="first")]
    s_u = df_up[target_col][~df_up.index.duplicated(keep="first")]

    common_idx = s_d.index.intersection(s_u.index)
    if len(common_idx) < 100:
        print("  ⚠ Príliš málo spoločných indexov — preskakujem cross_correlation")
        return

    y_d = s_d.loc[common_idx]
    y_u = s_u.loc[common_idx]
    rho = y_d.corr(y_u)

    df_comb = pd.DataFrame({"down": y_d.values, "up": y_u.values}, index=common_idx)
    df_comb["hour"] = df_comb.index.hour
    hourly_corr = df_comb.groupby("hour").apply(
        lambda g: g["down"].corr(g["up"]), include_groups=False
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(hourly_corr.index, hourly_corr.values, color="#2c3e50", alpha=0.7)
    ax.axhline(rho, color="#e74c3c", ls="--", lw=1.5, label=f"Celková ρ = {rho:.3f}")
    ax.set_xlabel("Hodina dňa")
    ax.set_ylabel("Pearsonova korelácia")
    ax.set_xticks(range(0, 24, 2))
    ax.legend()
    # fig.suptitle(
    #     "Krížová korelácia medzi aFRR− a aFRR+ podľa hodiny",
    #     fontsize=14,
    #     fontweight="bold",
    # )
    fig.tight_layout()
    _save(fig, "compare_05_cross_correlation", output_dir)


def compare_descriptive_stats(df_down, df_up, target_col):
    def _stats(y, label):
        return {
            "smer": label,
            "n": len(y),
            "mean": round(y.mean(), 3),
            "std": round(y.std(), 3),
            "min": round(y.min(), 3),
            "Q10": round(y.quantile(0.10), 3),
            "Q25": round(y.quantile(0.25), 3),
            "median": round(y.median(), 3),
            "Q75": round(y.quantile(0.75), 3),
            "Q90": round(y.quantile(0.90), 3),
            "max": round(y.max(), 3),
            "cv": round(y.std() / y.mean(), 3),
            "skewness": round(y.skew(), 3),
            "kurtosis": round(y.kurtosis(), 3),
        }

    return pd.DataFrame(
        [
            _stats(df_down[target_col].dropna(), "aFRR−"),
            _stats(df_up[target_col].dropna(), "aFRR+"),
        ]
    ).set_index("smer")


def run_compare_eda(df_down, df_up, target_col="Marg_Price", output_dir=None):
    if output_dir is None:
        output_dir = config.FIGURES_COMPARE_DIR
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  POROVNÁVACIA EDA — aFRR− vs. aFRR+")
    print(f"  aFRR−: {len(df_down):,} | aFRR+: {len(df_up):,}")
    print(f"  Výstup: {output_dir}")
    print(f"{'='*60}\n")

    stats = compare_descriptive_stats(df_down, df_up, target_col)
    print("── Deskriptívne štatistiky ──")
    print(stats.to_string())
    print()

    df_d = df_down.drop(columns=["Marg_Price_logit"], errors="ignore")
    df_u = df_up.drop(columns=["Marg_Price_logit"], errors="ignore")

    compare_target_distributions(df_d, df_u, target_col, output_dir)
    compare_seasonal_heatmaps(df_d, df_u, target_col, output_dir)
    compare_daily_profiles(df_d, df_u, target_col, output_dir)
    compare_feature_correlations(
        df_d, df_u, target_col, top_n=10, output_dir=output_dir
    )
    compare_dayoff(df_d, df_u, target_col, output_dir)
    compare_cross_correlation(df_d, df_u, target_col, output_dir)
    print(f"\n  Porovnávacia EDA hotová.\n")


if __name__ == "__main__":
    from data_loader import load_dataset

    for d in ("down", "up"):
        config.set_direction(d)
        df = load_dataset(config.AFRR_PKL, config.EXCEL_FILE)
        run_full_eda(df)

    config.set_direction("down")
    df_down = load_dataset(config.AFRR_PKL, config.EXCEL_FILE, direction="down")
    df_up = load_dataset(config.AFRR_PKL, config.EXCEL_FILE, direction="up")
    run_compare_eda(df_down, df_up)
