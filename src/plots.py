"""
plots.py
========
Generate all figures for the paper.
Covers 7 years of data (2019-2026) with COVID-era annotations.
"""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import FancyBboxPatch
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, precision_recall_curve

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def save_fig(fig, output_dir, name):
    output_dir = Path(output_dir)
    for sub in [output_dir / "figures"]:
        sub.mkdir(parents=True, exist_ok=True)
        fig.savefig(sub / f"{name}.pdf")
        fig.savefig(sub / f"{name}.png")
    print(f"  Saved {name}")


def _load_forecast_csv(output_dir, region, horizon, model="XGBoost", prefer_interval=False):
    """Load a saved forecast file for one region/horizon/model combination."""
    fc_dir = Path(output_dir) / "forecasts"
    candidates = []
    if prefer_interval:
        candidates.extend([
            fc_dir / f"forecast_{region}_h{horizon}_{model}_CPI.csv",
            fc_dir / f"forecast_{region}_h{horizon}_{model}.csv",
        ])
    else:
        candidates.extend([
            fc_dir / f"forecast_{region}_h{horizon}_{model}.csv",
            fc_dir / f"forecast_{region}_h{horizon}_{model}_CPI.csv",
        ])

    for path in candidates:
        if path.exists():
            return pd.read_csv(path)
    return None


def _add_covid_shading(ax, dates):
    """Add grey shading for COVID era (2020-w04 to 2023-w04)."""
    from datetime import datetime
    c_start = datetime(2020, 1, 20)
    c_end = datetime(2023, 1, 30)
    if dates.min() < c_end and dates.max() > c_start:
        ax.axvspan(max(c_start, dates.min()), min(c_end, dates.max()),
                   alpha=0.12, color="grey", label="COVID era")


def _iter_true_segments(mask):
    """Yield contiguous slices for True runs in a boolean mask."""
    start = None
    for idx, is_true in enumerate(mask):
        if is_true and start is None:
            start = idx
        elif not is_true and start is not None:
            yield slice(start, idx)
            start = None
    if start is not None:
        yield slice(start, len(mask))


def fig0_workflow(output_dir):
    """Workflow diagram for the surveillance-to-forecasting pipeline."""
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    boxes = [
        (0.03, 0.28, 0.17, 0.42, "#dceefb", "Raw CNIC PDF bulletins\n2014 onward archive"),
        (0.24, 0.28, 0.17, 0.42, "#e8f3df", "Structured extraction\ntext-layer parsing\nreport validation"),
        (0.45, 0.28, 0.17, 0.42, "#fff2cc", "Processed surveillance data\nweekly alignment\nera labels\nfeature construction"),
        (0.66, 0.28, 0.14, 0.42, "#fce5cd", "Modeling and evaluation\nrolling-origin CV\nrobustness checks"),
        (0.83, 0.28, 0.14, 0.42, "#eadcf8", "Outputs\nforecasts\nintervals\nalerts\nfigures"),
    ]

    for x, y, w, h, color, text in boxes:
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1.2,
            edgecolor="#333333",
            facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10)

    arrow_y = 0.49
    for start, end in [(0.20, 0.24), (0.41, 0.45), (0.62, 0.66), (0.80, 0.83)]:
        ax.annotate(
            "",
            xy=(end, arrow_y),
            xytext=(start, arrow_y),
            arrowprops=dict(arrowstyle="->", lw=1.6, color="#444444"),
        )

    ax.text(0.325, 0.17, "study subset starts at first reliably machine-readable reports", ha="center", fontsize=9)
    ax.text(0.73, 0.17, "naive, Ridge, HistGBT, XGBoost, ARIMA robustness baseline", ha="center", fontsize=9)
    ax.set_title("Computational workflow for the CNIC surveillance-to-forecasting pipeline", fontsize=12)

    plt.tight_layout()
    save_fig(fig, output_dir, "fig0_workflow")
    plt.close()


def fig1_timeseries(df, output_dir):
    """Fig 1: ILI%, positivity rate, ILI-flu% for south and north."""
    df = df.sort_values("start_date").reset_index(drop=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    dates = df["start_date"]

    # Panel A: ILI%
    ax = axes[0]
    _add_covid_shading(ax, dates)
    ax.plot(dates, df["ili_pct_south"], "b-", lw=0.8, label="South")
    ax.plot(dates, df["ili_pct_north"], "r-", lw=0.8, label="North")
    ax.set_ylabel("ILI%")
    ax.set_title("(A) Influenza-like illness percentage")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # Panel B: Positivity rate
    ax = axes[1]
    _add_covid_shading(ax, dates)
    ax.plot(dates, df["pos_rate_south"], "b-", lw=0.8, label="South")
    ax.plot(dates, df["pos_rate_north"], "r-", lw=0.8, label="North")
    ax.set_ylabel("Positivity rate (%)")
    ax.set_title("(B) Influenza virus positivity rate")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)

    # Panel C: ILI-flu%
    ax = axes[2]
    _add_covid_shading(ax, dates)
    ax.plot(dates, df["ili_flu_pct_south"], "b-", lw=0.8, label="South")
    ax.plot(dates, df["ili_flu_pct_north"], "r-", lw=0.8, label="North")
    ax.set_ylabel("ILI-flu%")
    ax.set_title("(C) Influenza-attributable ILI percentage")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=45)

    plt.tight_layout()
    save_fig(fig, output_dir, "fig1_timeseries")
    plt.close()


def fig2_subtype_share(df, output_dir):
    """Fig 2: Stacked area chart of subtype shares over 7 years."""
    df = df.sort_values("start_date").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    dates = df["start_date"]

    cols = ["share_H3", "share_H1", "share_Bvic", "share_Byam"]
    labels = ["A(H3N2)", "A(H1N1)pdm09", "B(Victoria)", "B(Yamagata)"]
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]

    use_cols, use_labels, use_colors = [], [], []
    for c, l, clr in zip(cols, labels, colors):
        if c in df.columns:
            use_cols.append(c)
            use_labels.append(l)
            use_colors.append(clr)

    _add_covid_shading(ax, dates)

    subtype_sum = df[use_cols].sum(axis=1, min_count=len(use_cols))
    reliable = (
        df[use_cols].notna().all(axis=1)
        & df["n_pos_total"].ge(50)
        & subtype_sum.between(0.98, 1.02)
    ).to_numpy()

    first_segment = True
    for seg in _iter_true_segments(reliable):
        seg_dates = dates.iloc[seg]
        seg_vals = df.iloc[seg][use_cols].T.values
        labels = use_labels if first_segment else ["_nolegend_"] * len(use_labels)
        ax.stackplot(seg_dates, seg_vals, labels=labels, colors=use_colors, alpha=0.85)
        first_segment = False

    ax.set_ylabel("Proportion of positive specimens")
    ax.set_title("Influenza subtype composition, 2019\u20132026")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    save_fig(fig, output_dir, "fig2_subtype_share")
    plt.close()


def fig3_model_forecast(df, output_dir):
    """Fig 3: Operational 4-week forecasts and alert probabilities."""
    del df
    alert_path = Path(output_dir).parent / "diagnostics" / "alert" / "alert_predictions.csv"
    alert_df = pd.read_csv(alert_path) if alert_path.exists() else pd.DataFrame()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex="col")
    regions = [("south", "South"), ("north", "North")]

    for col_idx, (region, title) in enumerate(regions):
        ax = axes[0, col_idx]
        fc = _load_forecast_csv(output_dir, region, horizon=4, model="XGBoost")
        if fc is None or fc.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        else:
            x = pd.to_datetime(fc["target_date"]) if "target_date" in fc.columns else np.arange(len(fc))
            if hasattr(x, "min"):
                _add_covid_shading(ax, x)
            ax.plot(x, fc["y_true"], color="black", lw=1.1, label="Observed", zorder=3)
            ax.plot(x, fc["y_pred"], color="#1f77b4", lw=1.2, label="Predicted", zorder=2)
            if "is_transition" in fc.columns:
                trans = fc["is_transition"].fillna(0).astype(bool)
                if trans.any():
                    ax.scatter(
                        x[trans],
                        fc.loc[trans, "y_true"],
                        s=16,
                        color="#d62728",
                        zorder=4,
                        label="Transition week",
                    )
            ax.legend(fontsize=8, loc="upper right")
        ax.set_ylabel("ILI-flu%")
        ax.set_title(f"({chr(65 + col_idx)}) {title} -- 4-week-ahead forecast")
        ax.grid(alpha=0.3)

        ax = axes[1, col_idx]
        sub = alert_df[alert_df["region"] == region].copy()
        if sub.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        else:
            x = pd.to_datetime(sub["origin_date"])
            y_prob = sub["y_prob"].to_numpy()
            y_true = sub["y_true"].astype(int).to_numpy()
            prevalence = y_true.mean()
            ax.plot(x, y_prob, color="#8c2d04", lw=1.4, label="Predicted probability")
            ax.fill_between(x, 0, y_prob, color="#fdd0a2", alpha=0.35)
            if y_true.sum() > 0:
                ax.scatter(
                    x[y_true == 1],
                    np.ones(y_true.sum()),
                    marker="|",
                    s=180,
                    color="#d62728",
                    label="Observed alert event",
                    zorder=4,
                )
            ax.axhline(prevalence, color="#7f7f7f", lw=1.0, ls="--", label=f"Event prevalence = {prevalence:.2f}")
            ax.legend(fontsize=8, loc="upper right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Alert probability")
        ax.set_title(f"({chr(67 + col_idx)}) {title} -- 4-week alert probability")
        ax.grid(alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.set_xlabel("Forecast origin week")

    plt.xticks(rotation=45)
    plt.tight_layout()
    save_fig(fig, output_dir, "fig3_model_forecast")
    plt.close()


def figS3_h1_uncertainty_forecast(output_dir):
    """Supplementary figure: 1-week conditional forecasts with conformal intervals."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)

    for idx, region in enumerate(["south", "north"]):
        ax = axes[idx]
        fc = _load_forecast_csv(output_dir, region, horizon=1, model="XGBoost", prefer_interval=True)
        if fc is None or fc.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        x = pd.to_datetime(fc["target_date"]) if "target_date" in fc.columns else np.arange(len(fc))
        if hasattr(x, "min"):
            _add_covid_shading(ax, x)

        ax.plot(x, fc["y_true"], color="black", lw=1.0, label="Observed", zorder=3)
        ax.plot(x, fc["y_pred"], color="#1f77b4", lw=1.0, label="Predicted", zorder=2)

        if "y_lower" in fc.columns and "y_upper" in fc.columns:
            lo, hi = fc["y_lower"], fc["y_upper"]
            valid = lo.notna() & hi.notna()
            if valid.any():
                first_valid = int(np.where(valid.to_numpy())[0][0])
                for seg in _iter_true_segments(valid.to_numpy()):
                    seg_x = x.iloc[seg] if hasattr(x, "iloc") else x[seg]
                    ax.fill_between(
                        seg_x,
                        lo.iloc[seg],
                        hi.iloc[seg],
                        alpha=0.20,
                        color="#6baed6",
                        label="90% PI" if seg.start == first_valid else "_nolegend_",
                    )

        title = "South" if region == "south" else "North"
        ax.set_ylabel("ILI-flu%")
        ax.set_title(f"({chr(65 + idx)}) {title} -- 1-week conditional forecast")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)

    if isinstance(x, pd.Series):
        axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        axes[1].xaxis.set_major_locator(mdates.YearLocator())
        plt.xticks(rotation=45)
        axes[1].set_xlabel("Target week")
    else:
        axes[1].set_xlabel("Test window (week index)")
    plt.tight_layout()
    save_fig(fig, output_dir, "figS3_h1_uncertainty_forecast")
    plt.close()


def fig4_shap(output_dir):
    """Fig 4: SHAP summary for south and north."""
    model_dir = Path(output_dir) / "models"

    for region in ["south", "north"]:
        pkl = model_dir / f"xgb_{region}_h1.pkl"
        if not pkl.exists():
            continue
        with open(pkl, "rb") as f:
            data = pickle.load(f)

        model = data["model"]
        X = data["X"]

        try:
            import shap
            exp = shap.TreeExplainer(model)
            sv = exp.shap_values(X)
            fig, ax = plt.subplots(figsize=(8, 6))
            shap.summary_plot(sv, X, show=False, max_display=15)
            plt.title(f"SHAP -- {region.capitalize()}")
            plt.tight_layout()
            save_fig(plt.gcf(), output_dir, f"fig4_shap_{region}")
            plt.close("all")
        except Exception as e:
            print(f"  SHAP failed for {region}: {e}")


def figS1_alert_diagnostics(output_dir):
    """Supplementary alert diagnostics: precision-recall and calibration."""
    pred_path = Path(output_dir).parent / "diagnostics" / "alert" / "alert_predictions.csv"
    if not pred_path.exists():
        return

    df = pd.read_csv(pred_path)
    if df.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    regions = [("south", "South"), ("north", "North")]

    for col_idx, (region, title) in enumerate(regions):
        sub = df[df["region"] == region].copy()
        if sub.empty:
            continue

        y_true = sub["y_true"].to_numpy()
        y_prob = sub["y_prob"].to_numpy()
        prevalence = y_true.mean()

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax = axes[0, col_idx]
        ax.plot(recall, precision, color="#1f77b4", lw=1.5, label=f"PR-AUC = {ap:.3f}")
        ax.axhline(prevalence, color="#999999", lw=1.0, ls="--", label=f"Prevalence = {prevalence:.3f}")
        ax.set_title(f"({chr(65 + col_idx)}) {title} alert precision-recall")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower left")

        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=8, strategy="quantile")
        ax = axes[1, col_idx]
        ax.plot([0, 1], [0, 1], color="#999999", lw=1.0, ls="--")
        ax.plot(prob_pred, prob_true, marker="o", color="#d62728", lw=1.5)
        ax.set_title(f"({chr(67 + col_idx)}) {title} alert calibration")
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed frequency")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)

    plt.tight_layout()
    save_fig(fig, output_dir, "figS1_alert_diagnostics")
    plt.close()


def generate_all_figures(data_path: str, output_dir: str):
    """Generate all paper figures."""
    df = pd.read_parquet(data_path)
    df["start_date"] = pd.to_datetime(df["start_date"])
    df = df.sort_values("start_date").reset_index(drop=True)

    print("Generating figures...")
    fig0_workflow(output_dir)
    fig1_timeseries(df, output_dir)
    fig2_subtype_share(df, output_dir)
    fig3_model_forecast(df, output_dir)
    fig4_shap(output_dir)
    figS1_alert_diagnostics(output_dir)
    figS3_h1_uncertainty_forecast(output_dir)
    print("All figures done.")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    generate_all_figures(
        str(base / "data" / "processed" / "weekly_model_ready.parquet"),
        str(base / "outputs"),
    )
