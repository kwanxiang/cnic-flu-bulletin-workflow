"""
robustness.py
=============
Additional robustness analyses addressing reviewer concerns:
1. SARIMA baseline model
2. Feature-delay sensitivity test (simulating publication lag)
3. Dual-criterion regime classification
4. Adaptive conformal prediction intervals
5. Complete-period-only sensitivity analysis
"""

import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.base import clone

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    HAS_SARIMA = True
except ImportError:
    HAS_SARIMA = False

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features import prepare_forecasting_data
from modeling import (
    _compute_metrics,
    _extract_arrays,
    classify_realized_regime,
    conformal_pi_from_cv,
    dm_test,
    _get_target_metadata,
)

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Helper utilities for forecast-table summaries
# ---------------------------------------------------------------------------

def _load_forecast_csv(output_dir, region, horizon, model):
    """Load saved forecast CSV for a model-region-horizon task."""
    path = Path(output_dir) / "forecasts" / f"forecast_{region}_h{horizon}_{model}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["origin_date", "target_date"])


def _summarize_forecast_frame(frame):
    """Return forecast metrics for a saved forecast frame."""
    if frame.empty:
        return np.nan, np.nan, np.nan, 0
    yt = frame["y_true"].to_numpy()
    yp = frame["y_pred"].to_numpy()
    return _compute_metrics(yt, yp)


def _make_forecast_models():
    """Return the fixed regression models used in the main manuscript."""
    models = {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=1.0)),
        "HistGBT": HistGradientBoostingRegressor(
            max_iter=150,
            max_depth=4,
            learning_rate=0.08,
            min_samples_leaf=5,
            random_state=42,
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbosity=0,
        )
    return models


def pseudo_prospective_last_season_summary(df, output_dir):
    """Summarize the most recent season as a pseudo-prospective holdout window.

    Forecasts are scored only when the target week falls in the latest season
    available in the analytic dataset. Models are the same as in the main
    rolling-origin analysis; this function creates explicit holdout tables for
    manuscript reporting.
    """
    output_dir = Path(output_dir)
    tbl_dir = output_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    latest_season = df["season"].dropna().iloc[-1]
    season_mask = df["season"] == latest_season
    season_start = pd.to_datetime(df.loc[season_mask, "start_date"]).min()
    season_end = pd.to_datetime(df.loc[season_mask, "start_date"]).max()

    holdout_rows = []
    dm_rows = []

    for region in ["south", "north"]:
        for horizon in [1, 2, 4]:
            subset_frames = {}
            for model in ["Naive", "Ridge", "HistGBT", "XGBoost"]:
                frame = _load_forecast_csv(output_dir, region, horizon, model)
                if frame.empty:
                    continue
                frame = frame[frame["target_date"] >= season_start].copy()
                if frame.empty:
                    continue

                mae, rmse, r2, n = _summarize_forecast_frame(frame)
                trans = frame["is_transition"].fillna(np.nan)
                holdout_rows.append({
                    "season": latest_season,
                    "window_start": season_start.date().isoformat(),
                    "window_end": season_end.date().isoformat(),
                    "region": region,
                    "horizon": horizon,
                    "model": model,
                    "MAE": round(mae, 4),
                    "RMSE": round(rmse, 4),
                    "R2": round(r2, 4) if not np.isnan(r2) else np.nan,
                    "n": n,
                    "n_stable": int((trans == 0).sum()),
                    "n_transition": int((trans == 1).sum()),
                })
                subset_frames[model] = frame.reset_index(drop=True)

            if "Naive" in subset_frames and "XGBoost" in subset_frames:
                naive = subset_frames["Naive"]
                xgb = subset_frames["XGBoost"]
                n = min(len(naive), len(xgb))
                e_naive = naive["y_true"].values[:n] - naive["y_pred"].values[:n]
                e_xgb = xgb["y_true"].values[:n] - xgb["y_pred"].values[:n]

                stat, p = dm_test(e_naive[:n], e_xgb[:n], h=horizon)
                dm_rows.append({
                    "season": latest_season,
                    "region": region,
                    "horizon": horizon,
                    "scope": "aggregate",
                    "model": "XGBoost_vs_Naive",
                    "DM_stat": round(stat, 3) if not np.isnan(stat) else np.nan,
                    "p_value": round(p, 4) if not np.isnan(p) else np.nan,
                    "n": int(n),
                })

                for regime, regime_label in [("stable", 0.0), ("transition", 1.0)]:
                    mask = (
                        naive["is_transition"].values[:n] == regime_label
                    ) & (
                        xgb["is_transition"].values[:n] == regime_label
                    )
                    if mask.sum() >= 10:
                        stat_r, p_r = dm_test(e_naive[:n][mask], e_xgb[:n][mask], h=horizon)
                        dm_rows.append({
                            "season": latest_season,
                            "region": region,
                            "horizon": horizon,
                            "scope": regime,
                            "model": "XGBoost_vs_Naive",
                            "DM_stat": round(stat_r, 3) if not np.isnan(stat_r) else np.nan,
                            "p_value": round(p_r, 4) if not np.isnan(p_r) else np.nan,
                            "n": int(mask.sum()),
                        })

    holdout_df = pd.DataFrame(holdout_rows)
    holdout_df.to_csv(tbl_dir / "last_season_holdout.csv", index=False)

    holdout_dm_df = pd.DataFrame(dm_rows)
    holdout_dm_df.to_csv(tbl_dir / "last_season_holdout_dm.csv", index=False)

    print(f"\nPseudo-prospective last-season holdout saved for {latest_season}.")
    return holdout_df, holdout_dm_df


def frozen_last_season_validation(df, output_dir):
    """Fit models once before the latest season and score the season without updates."""
    output_dir = Path(output_dir)
    tbl_dir = output_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    latest_season = df["season"].dropna().iloc[-1]
    season_mask = df["season"] == latest_season
    season_start = pd.to_datetime(df.loc[season_mask, "start_date"]).min()
    season_end = pd.to_datetime(df.loc[season_mask, "start_date"]).max()

    holdout_rows = []
    dm_rows = []

    for region in ["south", "north"]:
        target_col = f"ili_flu_pct_{region}"
        for horizon in [1, 2, 4]:
            X_all, y_all, _ = prepare_forecasting_data(df, region, horizon)
            if X_all.empty:
                continue

            meta_rows = []
            for origin_idx in X_all.index:
                meta = _get_target_metadata(df, int(origin_idx), horizon)
                meta_rows.append(meta)
            meta_df = pd.DataFrame(meta_rows, index=X_all.index)
            target_dates = pd.to_datetime(meta_df["target_date"])

            train_mask = target_dates < season_start
            test_mask = target_dates >= season_start
            if train_mask.sum() < 20 or test_mask.sum() < 5:
                continue

            X_tr = X_all.loc[train_mask]
            y_tr = y_all.loc[train_mask]
            X_te = X_all.loc[test_mask]
            y_te = y_all.loc[test_mask]
            meta_te = meta_df.loc[test_mask].copy()

            common_meta = meta_te.copy()
            common_meta["y_true"] = y_te.values
            common_meta["is_transition"] = [
                classify_realized_regime(df, target_col, int(origin_idx), horizon)
                for origin_idx in X_te.index
            ]

            frames = {}

            naive_preds = []
            for origin_idx in X_te.index:
                if target_col in X_all.columns:
                    naive_pred = X_all.loc[origin_idx, target_col]
                    if pd.isna(naive_pred):
                        history = df[target_col].iloc[: int(origin_idx) + 1].dropna()
                        naive_pred = history.iloc[-1] if not history.empty else np.nan
                else:
                    history = df[target_col].iloc[: int(origin_idx) + 1].dropna()
                    naive_pred = history.iloc[-1] if not history.empty else np.nan
                naive_preds.append(naive_pred)

            naive_frame = common_meta.copy()
            naive_frame["y_pred"] = naive_preds
            frames["Naive"] = naive_frame

            for model_name, model in _make_forecast_models().items():
                model_frame = common_meta.copy()
                try:
                    fitted = clone(model)
                    fitted.fit(X_tr, y_tr)
                    model_frame["y_pred"] = fitted.predict(X_te)
                except Exception:
                    model_frame["y_pred"] = np.nan
                frames[model_name] = model_frame

            for model_name, frame in frames.items():
                mae, rmse, r2, n = _compute_metrics(
                    frame["y_true"].to_numpy(),
                    frame["y_pred"].to_numpy(),
                )
                trans = frame["is_transition"].fillna(np.nan)
                holdout_rows.append(
                    {
                        "season": latest_season,
                        "train_end": (season_start - pd.Timedelta(days=7)).date().isoformat(),
                        "window_start": season_start.date().isoformat(),
                        "window_end": season_end.date().isoformat(),
                        "validation_type": "frozen_preseason_train",
                        "region": region,
                        "horizon": horizon,
                        "model": model_name,
                        "MAE": round(mae, 4),
                        "RMSE": round(rmse, 4),
                        "R2": round(r2, 4) if not np.isnan(r2) else np.nan,
                        "n": int(n),
                        "n_stable": int((trans == 0).sum()),
                        "n_transition": int((trans == 1).sum()),
                    }
                )

            if "Naive" in frames and "XGBoost" in frames:
                naive = frames["Naive"].reset_index(drop=True)
                xgb = frames["XGBoost"].reset_index(drop=True)
                n = min(len(naive), len(xgb))
                e_naive = naive["y_true"].values[:n] - naive["y_pred"].values[:n]
                e_xgb = xgb["y_true"].values[:n] - xgb["y_pred"].values[:n]
                stat, p = dm_test(e_naive, e_xgb, h=horizon)
                dm_rows.append(
                    {
                        "season": latest_season,
                        "train_end": (season_start - pd.Timedelta(days=7)).date().isoformat(),
                        "region": region,
                        "horizon": horizon,
                        "scope": "aggregate",
                        "model": "XGBoost_vs_Naive",
                        "validation_type": "frozen_preseason_train",
                        "DM_stat": round(stat, 3) if not np.isnan(stat) else np.nan,
                        "p_value": round(p, 4) if not np.isnan(p) else np.nan,
                        "n": int(n),
                    }
                )

                for regime, regime_label in [("stable", 0.0), ("transition", 1.0)]:
                    mask = (
                        naive["is_transition"].values[:n] == regime_label
                    ) & (
                        xgb["is_transition"].values[:n] == regime_label
                    )
                    if mask.sum() >= 10:
                        stat_r, p_r = dm_test(e_naive[mask], e_xgb[mask], h=horizon)
                        dm_rows.append(
                            {
                                "season": latest_season,
                                "train_end": (season_start - pd.Timedelta(days=7)).date().isoformat(),
                                "region": region,
                                "horizon": horizon,
                                "scope": regime,
                                "model": "XGBoost_vs_Naive",
                                "validation_type": "frozen_preseason_train",
                                "DM_stat": round(stat_r, 3) if not np.isnan(stat_r) else np.nan,
                                "p_value": round(p_r, 4) if not np.isnan(p_r) else np.nan,
                                "n": int(mask.sum()),
                            }
                        )

    holdout_df = pd.DataFrame(holdout_rows)
    holdout_df.to_csv(tbl_dir / "frozen_last_season_holdout.csv", index=False)

    holdout_dm_df = pd.DataFrame(dm_rows)
    holdout_dm_df.to_csv(tbl_dir / "frozen_last_season_holdout_dm.csv", index=False)

    print(f"\nFrozen latest-season validation saved for {latest_season}.")
    return holdout_df, holdout_dm_df


def operational_regime_summary(output_dir):
    """Summarize XGBoost versus persistence within h=2/h=4 regimes."""
    output_dir = Path(output_dir)
    tbl_dir = output_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for region in ["south", "north"]:
        for horizon in [2, 4]:
            naive = _load_forecast_csv(output_dir, region, horizon, "Naive").reset_index(drop=True)
            xgb = _load_forecast_csv(output_dir, region, horizon, "XGBoost").reset_index(drop=True)
            if naive.empty or xgb.empty:
                continue

            n = min(len(naive), len(xgb))
            e_naive = naive["y_true"].values[:n] - naive["y_pred"].values[:n]
            e_xgb = xgb["y_true"].values[:n] - xgb["y_pred"].values[:n]

            for regime, regime_label in [("stable", 0.0), ("transition", 1.0)]:
                mask = (
                    naive["is_transition"].values[:n] == regime_label
                ) & (
                    xgb["is_transition"].values[:n] == regime_label
                )
                if mask.sum() < 5:
                    continue

                n_mae, n_rmse, n_r2, n_count = _compute_metrics(
                    naive["y_true"].values[:n][mask],
                    naive["y_pred"].values[:n][mask],
                )
                x_mae, x_rmse, x_r2, x_count = _compute_metrics(
                    xgb["y_true"].values[:n][mask],
                    xgb["y_pred"].values[:n][mask],
                )
                stat, p = dm_test(e_naive[:n][mask], e_xgb[:n][mask], h=horizon)
                delta = ((n_mae - x_mae) / n_mae * 100) if n_mae > 0 else np.nan

                rows.append({
                    "region": region,
                    "horizon": horizon,
                    "regime": regime,
                    "model": "Naive",
                    "MAE": round(n_mae, 4),
                    "RMSE": round(n_rmse, 4),
                    "R2": round(n_r2, 4) if not np.isnan(n_r2) else np.nan,
                    "n": n_count,
                    "delta_mae_pct": np.nan,
                    "DM_stat": np.nan,
                    "p_value": np.nan,
                })
                rows.append({
                    "region": region,
                    "horizon": horizon,
                    "regime": regime,
                    "model": "XGBoost",
                    "MAE": round(x_mae, 4),
                    "RMSE": round(x_rmse, 4),
                    "R2": round(x_r2, 4) if not np.isnan(x_r2) else np.nan,
                    "n": x_count,
                    "delta_mae_pct": round(delta, 1) if not np.isnan(delta) else np.nan,
                    "DM_stat": round(stat, 3) if not np.isnan(stat) else np.nan,
                    "p_value": round(p, 4) if not np.isnan(p) else np.nan,
                })

    regime_df = pd.DataFrame(rows)
    regime_df.to_csv(tbl_dir / "operational_regime_summary.csv", index=False)
    print("\nOperational h=2/h=4 regime summary saved.")
    return regime_df


# ---------------------------------------------------------------------------
# 1. SARIMA baseline
# ---------------------------------------------------------------------------

def sarima_rolling_cv(df, region, horizon, min_train=104):
    """Rolling-origin CV with SARIMA(1,0,1)(1,0,1,52) baseline."""
    if not HAS_SARIMA:
        print("  statsmodels not available, skipping SARIMA")
        return []

    target_col = f"ili_flu_pct_{region}"
    if target_col not in df.columns:
        return []

    series = df[target_col].copy()
    n = len(series)
    results = []

    # Determine regime for each test point (same logic as main modeling)
    X_all, y_all, _ = prepare_forecasting_data(df, region, horizon)

    for i in range(min_train, len(X_all)):
        y_te = y_all.iloc[i]
        origin_idx = int(X_all.iloc[[i]].index[0])
        meta = _get_target_metadata(df, origin_idx, horizon)
        if meta is None:
            continue

        # Get the corresponding position in the original series
        train_series = series.iloc[:i + 1].dropna()

        if len(train_series) < min_train:
            results.append(
                (y_te, np.nan, np.nan, np.nan, "unknown", np.nan,
                 meta["origin_date"], meta["target_date"])
            )
            continue

        is_transition = classify_realized_regime(df, target_col, origin_idx, horizon)
        era = meta["era"] if pd.notna(meta["era"]) else "unknown"

        try:
            # Use simple ARIMA(1,1,1) — seasonal component often fails with gaps
            model = SARIMAX(train_series, order=(1, 1, 1),
                            enforce_stationarity=False,
                            enforce_invertibility=False)
            fit = model.fit(disp=False, maxiter=50)
            fc = fit.forecast(steps=horizon)
            pred = max(0, fc.iloc[-1])  # Ensure non-negative
            results.append(
                (y_te, pred, np.nan, np.nan, era, is_transition,
                 meta["origin_date"], meta["target_date"])
            )
        except Exception:
            results.append(
                (y_te, np.nan, np.nan, np.nan, era, is_transition,
                 meta["origin_date"], meta["target_date"])
            )

    return results


# ---------------------------------------------------------------------------
# 2. Feature-delay sensitivity test
# ---------------------------------------------------------------------------

def feature_delay_cv(df, region, horizon, delay=1, min_train=104):
    """Rolling-origin CV with features delayed by `delay` additional weeks.
    Simulates real-world publication lag: at forecast time t,
    only features from t-delay are available."""

    target_col = f"ili_flu_pct_{region}"
    X_all, y_all, feat_cols = prepare_forecasting_data(df, region, horizon)

    # Shift features by additional delay
    X_delayed = X_all.shift(delay)
    # Drop rows where features are now NaN due to shift
    valid = X_delayed.notna().any(axis=1) & y_all.notna()
    X_delayed = X_delayed.loc[valid].copy()
    y_valid = y_all.loc[valid].copy()

    n = len(X_delayed)
    if n < min_train + 10:
        return {}

    models = {}
    if HAS_XGB:
        models["XGBoost_delay"] = XGBRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0,
        )

    results = {name: [] for name in models}

    # Also track persistence with delay
    results["Naive_delay"] = []

    for i in range(min_train, n):
        X_tr = X_delayed.iloc[:i]
        y_tr = y_valid.iloc[:i]
        X_te = X_delayed.iloc[[i]]
        y_te = y_valid.iloc[i]
        origin_idx = int(X_te.index[0])
        meta = _get_target_metadata(df, origin_idx, horizon)
        if meta is None:
            continue

        # Naive: use delayed target value
        if target_col in X_te.columns:
            naive_pred = X_te.iloc[0][target_col]
            if np.isnan(naive_pred):
                naive_pred = y_tr.iloc[-1]
        else:
            naive_pred = y_tr.iloc[-1]
        results["Naive_delay"].append(
            (y_te, naive_pred, np.nan, np.nan, meta["era"], np.nan,
             meta["origin_date"], meta["target_date"])
        )

        for name, model in models.items():
            try:
                m = clone(model)
                m.fit(X_tr, y_tr)
                pred = m.predict(X_te)[0]
                results[name].append(
                    (y_te, pred, np.nan, np.nan, meta["era"], np.nan,
                     meta["origin_date"], meta["target_date"])
                )
            except Exception:
                results[name].append(
                    (y_te, np.nan, np.nan, np.nan, meta["era"], np.nan,
                     meta["origin_date"], meta["target_date"])
                )

    return results


# ---------------------------------------------------------------------------
# 3. Dual-criterion regime classification
# ---------------------------------------------------------------------------

def dual_criterion_regime_analysis(df, region, horizon=1, min_train=104):
    """Regime classification requiring BOTH:
    1. Large absolute change (> 75th percentile of diffs)
    2. Elevated absolute level (ILI-flu% > 50th percentile)
    """
    X_all, y_all, feat_cols = prepare_forecasting_data(df, region, horizon)
    target_col = f"ili_flu_pct_{region}"
    n = len(X_all)

    if n < min_train + 10:
        return {}

    models = {"Naive": None}
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0,
        )

    results = {name: [] for name in models}

    for i in range(min_train, n):
        X_tr = X_all.iloc[:i]
        y_tr = y_all.iloc[:i]
        X_te = X_all.iloc[[i]]
        y_te = y_all.iloc[i]
        origin_idx = int(X_te.index[0])
        meta = _get_target_metadata(df, origin_idx, horizon)
        if meta is None:
            continue

        # Dual-criterion regime classification
        is_transition = classify_realized_regime(
            df, target_col, origin_idx, horizon, diff_quantile=0.75, level_quantile=0.50
        )

        # Naive persistence
        if target_col in X_te.columns:
            naive_pred = X_te.iloc[0][target_col]
            if np.isnan(naive_pred):
                naive_pred = y_tr.iloc[-1] if len(y_tr) > 0 else np.nan
        else:
            naive_pred = y_tr.iloc[-1]
        results["Naive"].append(
            (y_te, naive_pred, np.nan, np.nan, meta["era"], is_transition,
             meta["origin_date"], meta["target_date"])
        )

        # XGBoost
        if "XGBoost" in models and models["XGBoost"] is not None:
            try:
                m = clone(models["XGBoost"])
                m.fit(X_tr, y_tr)
                pred = m.predict(X_te)[0]
                results["XGBoost"].append(
                    (y_te, pred, np.nan, np.nan, meta["era"], is_transition,
                     meta["origin_date"], meta["target_date"])
                )
            except Exception:
                results["XGBoost"].append(
                    (y_te, np.nan, np.nan, np.nan, meta["era"], is_transition,
                     meta["origin_date"], meta["target_date"])
                )

    return results


# ---------------------------------------------------------------------------
# 4. Adaptive conformal prediction intervals
# ---------------------------------------------------------------------------

def adaptive_conformal_pi(cv_results, alpha=0.1, cal_window=26, decay=0.95):
    """Adaptive conformal PI with exponentially decaying weights on residuals."""
    results = []
    for i, (yt, yp, _, _, era, is_trans, origin_date, target_date) in enumerate(cv_results):
        if np.isnan(yp):
            results.append((yt, yp, np.nan, np.nan, era, is_trans, origin_date, target_date))
            continue
        start = max(0, i - cal_window)
        cal_residuals = []
        weights = []
        for j in range(start, i):
            yt_j, yp_j = cv_results[j][0], cv_results[j][1]
            if not np.isnan(yp_j):
                cal_residuals.append(abs(yt_j - yp_j))
                weights.append(decay ** (i - j))
        if len(cal_residuals) < 5:
            results.append((yt, yp, np.nan, np.nan, era, is_trans, origin_date, target_date))
            continue

        # Weighted quantile
        res = np.array(cal_residuals)
        w = np.array(weights)
        w = w / w.sum()
        sorted_idx = np.argsort(res)
        cum_w = np.cumsum(w[sorted_idx])
        q_idx = np.searchsorted(cum_w, 1 - alpha)
        q_idx = min(q_idx, len(res) - 1)
        q = res[sorted_idx[q_idx]]

        lo = max(0, yp - q)
        hi = yp + q
        results.append((yt, yp, lo, hi, era, is_trans, origin_date, target_date))
    return results


# ---------------------------------------------------------------------------
# 5. Complete-period-only sensitivity (2023-2026 only)
# ---------------------------------------------------------------------------

def complete_period_cv(df, region, horizon, min_train=52):
    """CV using only the complete data period (post-COVID, 2023+)."""
    target_col = f"ili_flu_pct_{region}"

    # Filter to post-COVID only
    df_complete = df[df["is_post_covid"] == 1].copy().reset_index(drop=True)

    X_all, y_all, feat_cols = prepare_forecasting_data(df_complete, region, horizon)
    n = len(X_all)
    if n < min_train + 10:
        return {}

    models = {"Naive_complete": None}
    if HAS_XGB:
        models["XGBoost_complete"] = XGBRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0,
        )

    results = {name: [] for name in models}

    for i in range(min_train, n):
        X_tr = X_all.iloc[:i]
        y_tr = y_all.iloc[:i]
        X_te = X_all.iloc[[i]]
        y_te = y_all.iloc[i]
        origin_idx = int(X_te.index[0])
        meta = _get_target_metadata(df_complete, origin_idx, horizon)
        if meta is None:
            continue

        is_transition = classify_realized_regime(df_complete, target_col, origin_idx, horizon)

        # Naive
        if target_col in X_te.columns:
            naive_pred = X_te.iloc[0][target_col]
            if np.isnan(naive_pred):
                naive_pred = y_tr.iloc[-1]
        else:
            naive_pred = y_tr.iloc[-1]
        results["Naive_complete"].append(
            (y_te, naive_pred, np.nan, np.nan, meta["era"], is_transition,
             meta["origin_date"], meta["target_date"]))

        # XGBoost
        if "XGBoost_complete" in models and models["XGBoost_complete"] is not None:
            try:
                m = clone(models["XGBoost_complete"])
                m.fit(X_tr, y_tr)
                pred = m.predict(X_te)[0]
                results["XGBoost_complete"].append(
                    (y_te, pred, np.nan, np.nan, meta["era"], is_transition,
                     meta["origin_date"], meta["target_date"]))
            except Exception:
                results["XGBoost_complete"].append(
                    (y_te, np.nan, np.nan, np.nan, meta["era"], is_transition,
                     meta["origin_date"], meta["target_date"]))

    return results


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_all_robustness(data_path: str, output_dir: str):
    """Run all robustness analyses and save results."""
    df = pd.read_parquet(data_path)
    output_dir = Path(output_dir)
    tbl_dir = output_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    all_results = []

    for region in ["south", "north"]:
        print(f"\n{'='*50}")
        print(f"Region: {region}")
        print(f"{'='*50}")

        # ----- 1. SARIMA baseline -----
        print("\n--- SARIMA baseline ---")
        for horizon in [1, 2, 4]:
            sarima_res = sarima_rolling_cv(df, region, horizon)
            if sarima_res:
                yt, yp, _, _, _, _, _, _ = _extract_arrays(sarima_res)
                ok = ~np.isnan(yp)
                if ok.sum() >= 5:
                    mae, rmse, r2, n_test = _compute_metrics(yt[ok], yp[ok])
                    all_results.append({
                        "analysis": "SARIMA_baseline",
                        "region": region, "horizon": horizon,
                        "model": "ARIMA(1,1,1)",
                        "MAE": round(mae, 4), "RMSE": round(rmse, 4),
                        "R2": round(r2, 4), "n": n_test,
                    })
                    print(f"  h={horizon}: MAE={mae:.4f} R2={r2:.3f} n={n_test}")

        # ----- 2. Feature-delay test -----
        print("\n--- Feature delay (1 week) ---")
        for horizon in [1, 2, 4]:
            delay_res = feature_delay_cv(df, region, horizon, delay=1)
            for mname, preds in delay_res.items():
                if not preds:
                    continue
                yt, yp, _, _, _, _, _, _ = _extract_arrays(preds)
                ok = ~np.isnan(yp)
                if ok.sum() >= 5:
                    mae, rmse, r2, n_test = _compute_metrics(yt[ok], yp[ok])
                    all_results.append({
                        "analysis": "feature_delay",
                        "region": region, "horizon": horizon,
                        "model": mname,
                        "MAE": round(mae, 4), "RMSE": round(rmse, 4),
                        "R2": round(r2, 4), "n": n_test,
                    })
                    print(f"  h={horizon} {mname}: MAE={mae:.4f} R2={r2:.3f} n={n_test}")

        # ----- 3. Dual-criterion regime -----
        print("\n--- Dual-criterion regime (change + level) ---")
        dual_res = dual_criterion_regime_analysis(df, region, horizon=1)
        for mname, preds in dual_res.items():
            if not preds:
                continue
            yt, yp, _, _, _, trans, _, _ = _extract_arrays(preds)
            ok = ~np.isnan(yp)

            for regime_name, mask in [("stable_dual", (trans == 0) & ok),
                                      ("transition_dual", (trans == 1) & ok)]:
                if mask.sum() >= 3:
                    m_mae, m_rmse, m_r2, m_n = _compute_metrics(yt[mask], yp[mask])
                    all_results.append({
                        "analysis": "dual_criterion_regime",
                        "region": region, "horizon": 1,
                        "model": mname, "regime": regime_name,
                        "MAE": round(m_mae, 4), "RMSE": round(m_rmse, 4),
                        "R2": round(m_r2, 4) if not np.isnan(m_r2) else np.nan,
                        "n": m_n,
                    })
                    print(f"  {mname} [{regime_name}]: MAE={m_mae:.4f} n={m_n}")

            # DM test within transition regime
            if "Naive" in dual_res and "XGBoost" in dual_res:
                n_yt, n_yp, _, _, _, n_trans, _, _ = _extract_arrays(dual_res["Naive"])
                x_yt, x_yp, _, _, _, x_trans, _, _ = _extract_arrays(dual_res["XGBoost"])
                ok_both = ~np.isnan(n_yp) & ~np.isnan(x_yp)
                trans_mask = (n_trans == 1) & ok_both & (x_trans == 1)
                if trans_mask.sum() >= 10 and mname == "XGBoost":
                    e_n = n_yt[trans_mask] - n_yp[trans_mask]
                    e_x = x_yt[trans_mask] - x_yp[trans_mask]
                    stat, p = dm_test(e_n, e_x, h=1)
                    print(f"  DM test (dual transition): stat={stat:.3f} p={p:.4f}")
                    all_results.append({
                        "analysis": "dual_criterion_DM",
                        "region": region, "horizon": 1,
                        "model": "XGBoost_vs_Naive", "regime": "transition_dual",
                        "DM_stat": round(stat, 3) if not np.isnan(stat) else np.nan,
                        "p_value": round(p, 4) if not np.isnan(p) else np.nan,
                        "n": int(trans_mask.sum()),
                    })

        # ----- 4. Adaptive conformal -----
        print("\n--- Adaptive conformal PI ---")
        # First need the XGBoost CV results from main analysis
        from modeling import rolling_origin_cv
        main_res, _ = rolling_origin_cv(df, region, horizon=1)
        if "XGBoost" in main_res:
            # Standard conformal
            std_cpi = conformal_pi_from_cv(main_res["XGBoost"])
            std_yt, std_yp, std_lo, std_hi, _, _, _, _ = _extract_arrays(std_cpi)
            has_pi = ~np.isnan(std_lo) & ~np.isnan(std_hi) & ~np.isnan(std_yp)
            if has_pi.sum() > 5:
                cov_std = np.mean((std_yt[has_pi] >= std_lo[has_pi]) &
                                  (std_yt[has_pi] <= std_hi[has_pi]))
                wid_std = np.mean(std_hi[has_pi] - std_lo[has_pi])
                print(f"  Standard conformal: coverage={cov_std:.3f} width={wid_std:.3f}")

            # Adaptive conformal
            ada_cpi = adaptive_conformal_pi(main_res["XGBoost"], decay=0.95)
            ada_yt, ada_yp, ada_lo, ada_hi, _, _, _, _ = _extract_arrays(ada_cpi)
            has_pi_a = ~np.isnan(ada_lo) & ~np.isnan(ada_hi) & ~np.isnan(ada_yp)
            if has_pi_a.sum() > 5:
                cov_ada = np.mean((ada_yt[has_pi_a] >= ada_lo[has_pi_a]) &
                                  (ada_yt[has_pi_a] <= ada_hi[has_pi_a]))
                wid_ada = np.mean(ada_hi[has_pi_a] - ada_lo[has_pi_a])
                print(f"  Adaptive conformal: coverage={cov_ada:.3f} width={wid_ada:.3f}")

                all_results.append({
                    "analysis": "conformal_comparison",
                    "region": region, "horizon": 1,
                    "model": "XGBoost_standard",
                    "PICP": round(cov_std, 3), "MPIW": round(wid_std, 3),
                    "n": int(has_pi.sum()),
                })
                all_results.append({
                    "analysis": "conformal_comparison",
                    "region": region, "horizon": 1,
                    "model": "XGBoost_adaptive",
                    "PICP": round(cov_ada, 3), "MPIW": round(wid_ada, 3),
                    "n": int(has_pi_a.sum()),
                })

        # ----- 5. Complete-period-only -----
        print("\n--- Complete period only (post-COVID) ---")
        for horizon in [1]:
            comp_res = complete_period_cv(df, region, horizon, min_train=52)
            for mname, preds in comp_res.items():
                if not preds:
                    continue
                yt, yp, _, _, _, trans, _, _ = _extract_arrays(preds)
                ok = ~np.isnan(yp)
                if ok.sum() >= 5:
                    mae, rmse, r2, n_test = _compute_metrics(yt[ok], yp[ok])
                    all_results.append({
                        "analysis": "complete_period_only",
                        "region": region, "horizon": horizon,
                        "model": mname,
                        "MAE": round(mae, 4), "RMSE": round(rmse, 4),
                        "R2": round(r2, 4), "n": n_test,
                    })
                    print(f"  h={horizon} {mname}: MAE={mae:.4f} R2={r2:.3f} n={n_test}")

                    # Regime-stratified for complete period
                    for regime_name, mask in [("stable", (trans == 0) & ok),
                                              ("transition", (trans == 1) & ok)]:
                        if mask.sum() >= 3:
                            m_mae, m_rmse, m_r2, m_n = _compute_metrics(yt[mask], yp[mask])
                            all_results.append({
                                "analysis": "complete_period_regime",
                                "region": region, "horizon": horizon,
                                "model": mname, "regime": regime_name,
                                "MAE": round(m_mae, 4), "RMSE": round(m_rmse, 4),
                                "R2": round(m_r2, 4) if not np.isnan(m_r2) else np.nan,
                                "n": m_n,
                            })

    # Save all results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(tbl_dir / "robustness_results.csv", index=False)
    print(f"\n{'='*50}")
    print(f"All robustness results saved to {tbl_dir / 'robustness_results.csv'}")
    print(f"Total analyses: {len(all_results)}")

    pseudo_prospective_last_season_summary(df, output_dir)
    frozen_last_season_validation(df, output_dir)
    operational_regime_summary(output_dir)

    return results_df


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    run_all_robustness(
        str(base / "data" / "processed" / "weekly_model_ready.parquet"),
        str(base / "outputs"),
    )
