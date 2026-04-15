"""
modeling.py
===========
Training pipeline with rolling-origin CV, regime-stratified evaluation,
Diebold-Mariano tests, conformal prediction intervals, and power analysis.
Designed for ~370 week dataset spanning 2019-2026 (pre-COVID through post-COVID).
"""

import warnings
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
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

import sys
sys.path.insert(0, str(Path(__file__).parent))
from features import prepare_forecasting_data

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------

def _get_target_metadata(df, origin_idx, horizon):
    """Return target-week metadata for a forecast origin."""
    target_idx = origin_idx + horizon
    if target_idx >= len(df):
        return None
    target_row = df.iloc[target_idx]
    origin_row = df.iloc[origin_idx]
    return {
        "target_idx": target_idx,
        "origin_date": origin_row.get("start_date", pd.NaT),
        "target_date": target_row.get("start_date", pd.NaT),
        "era": target_row.get("era", "unknown"),
    }


def classify_realized_regime(df, target_col, origin_idx, horizon, diff_quantile=0.75,
                             level_quantile=None):
    """Classify the realized target week as stable or transition.

    The threshold is estimated from target observations available up to the
    forecast origin. The label itself is assigned ex post to the realized
    target week for evaluation stratification.
    """
    meta = _get_target_metadata(df, origin_idx, horizon)
    if meta is None or meta["target_idx"] <= 0:
        return np.nan

    history = df[target_col].iloc[: origin_idx + 1].dropna()
    if len(history) < 3:
        return np.nan

    train_diffs = history.diff().abs().dropna()
    if len(train_diffs) == 0:
        return np.nan

    current_val = df[target_col].iloc[meta["target_idx"]]
    prev_val = df[target_col].iloc[meta["target_idx"] - 1]
    if np.isnan(current_val) or np.isnan(prev_val):
        return np.nan

    is_transition = abs(current_val - prev_val) > train_diffs.quantile(diff_quantile)
    if level_quantile is not None:
        level_threshold = history.quantile(level_quantile)
        is_transition = is_transition and current_val > level_threshold
    return float(bool(is_transition))


# ---------------------------------------------------------------------------
# Rolling-origin cross-validation
# ---------------------------------------------------------------------------

def rolling_origin_cv(df, region, horizon, min_train=104):
    """Expanding-window CV. Returns dict of model_name -> list of tuples.

    Each tuple:
    (y_true, y_pred, y_lower, y_upper, era, is_transition, origin_date, target_date)
    """
    X_all, y_all, feat_cols = prepare_forecasting_data(df, region, horizon)
    n = len(X_all)
    if n < min_train + 10:
        print(f"  Insufficient data for {region} h={horizon}: {n}")
        return {}, feat_cols

    # Need the current (non-shifted) target for naive persistence
    target_col = f"ili_flu_pct_{region}"

    models = {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), Ridge(alpha=1.0)),
        "HistGBT": HistGradientBoostingRegressor(
            max_iter=150, max_depth=4, learning_rate=0.08,
            min_samples_leaf=5, random_state=42,
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(
            n_estimators=150, max_depth=4, learning_rate=0.08,
            min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbosity=0,
        )

    results = {name: [] for name in models}
    results["Naive"] = []

    for i in range(min_train, n):
        X_tr = X_all.iloc[:i]
        y_tr = y_all.iloc[:i]
        X_te = X_all.iloc[[i]]
        y_te = y_all.iloc[i]
        origin_idx = int(X_te.index[0])
        meta = _get_target_metadata(df, origin_idx, horizon)
        if meta is None:
            continue

        era = meta["era"] if pd.notna(meta["era"]) else "unknown"
        is_transition = classify_realized_regime(df, target_col, origin_idx, horizon)

        # --- Naive persistence: y_hat_{t+h} = y_t ---
        if target_col in X_te.columns:
            naive_pred = X_te.iloc[0][target_col]
            if np.isnan(naive_pred):
                train_target = X_all[target_col].iloc[:i].dropna()
                naive_pred = train_target.iloc[-1] if len(train_target) > 0 else np.nan
        else:
            naive_pred = y_tr.iloc[-1]

        results["Naive"].append(
            (y_te, naive_pred, np.nan, np.nan, era, is_transition,
             meta["origin_date"], meta["target_date"])
        )

        for name, model in models.items():
            try:
                m = clone(model)
                m.fit(X_tr, y_tr)
                pred = m.predict(X_te)[0]
                results[name].append(
                    (y_te, pred, np.nan, np.nan, era, is_transition,
                     meta["origin_date"], meta["target_date"])
                )
            except Exception:
                results[name].append(
                    (y_te, np.nan, np.nan, np.nan, era, is_transition,
                     meta["origin_date"], meta["target_date"])
                )

    # Conformal PI for best model (only at h=1)
    if horizon == 1:
        best = "XGBoost" if HAS_XGB else "HistGBT"
        if best in results:
            cpi = conformal_pi_from_cv(results[best])
            results[f"{best}_CPI"] = cpi

    return results, feat_cols


# ---------------------------------------------------------------------------
# Conformal prediction intervals
# ---------------------------------------------------------------------------

def conformal_pi_from_cv(cv_results, alpha=0.1, cal_window=26):
    """Post-hoc conformal PI using rolling residuals from CV predictions."""
    results = []
    for i, (yt, yp, _, _, era, is_trans, origin_date, target_date) in enumerate(cv_results):
        if np.isnan(yp):
            results.append((yt, yp, np.nan, np.nan, era, is_trans, origin_date, target_date))
            continue
        start = max(0, i - cal_window)
        cal_residuals = []
        for j in range(start, i):
            yt_j, yp_j = cv_results[j][0], cv_results[j][1]
            if not np.isnan(yp_j):
                cal_residuals.append(abs(yt_j - yp_j))
        if len(cal_residuals) < 5:
            results.append((yt, yp, np.nan, np.nan, era, is_trans, origin_date, target_date))
            continue
        q = np.quantile(cal_residuals, 1 - alpha)
        lo = max(0, yp - q)
        hi = yp + q
        results.append((yt, yp, lo, hi, era, is_trans, origin_date, target_date))
    return results


# ---------------------------------------------------------------------------
# Diebold-Mariano test
# ---------------------------------------------------------------------------

def dm_test(e1, e2, h=1):
    """DM test with Newey-West HAC variance."""
    d = e1**2 - e2**2
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    d_bar = np.mean(d)
    gamma0 = np.var(d, ddof=1)
    bw = max(1, h - 1)
    for k in range(1, bw + 1):
        w = 1 - k / (bw + 1)
        gk = np.mean((d[k:] - d_bar) * (d[:-k] - d_bar))
        gamma0 += 2 * w * gk
    se = np.sqrt(gamma0 / n)
    if se < 1e-12:
        return np.nan, np.nan
    stat = d_bar / se
    from scipy.stats import norm
    p = 2 * (1 - norm.cdf(abs(stat)))
    return stat, p


def power_analysis_dm(d_values, alpha=0.05, target_power=0.80):
    """Post-hoc power analysis for DM test."""
    from scipy.stats import norm
    n = len(d_values[~np.isnan(d_values)])
    if n < 10:
        return np.nan, np.nan
    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(target_power)
    min_d = (z_alpha + z_beta) / np.sqrt(n)
    achieved_d = abs(np.mean(d_values)) / np.std(d_values, ddof=1) if np.std(d_values, ddof=1) > 0 else 0
    return min_d, achieved_d


# ---------------------------------------------------------------------------
# Helper: extract arrays from results
# ---------------------------------------------------------------------------

def _extract_arrays(preds):
    """Extract numpy arrays from prediction tuples."""
    yt = np.array([p[0] for p in preds])
    yp = np.array([p[1] for p in preds])
    yl = np.array([p[2] for p in preds])
    yu = np.array([p[3] for p in preds])
    eras = [p[4] for p in preds]
    trans = np.array([p[5] for p in preds], dtype=float)
    origin_dates = pd.to_datetime([p[6] for p in preds])
    target_dates = pd.to_datetime([p[7] for p in preds])
    return yt, yp, yl, yu, eras, trans, origin_dates, target_dates


def _compute_metrics(yt, yp):
    """Compute MAE, RMSE, R2 from arrays."""
    ok = ~np.isnan(yp)
    if ok.sum() < 5:
        return np.nan, np.nan, np.nan, 0
    yt_v, yp_v = yt[ok], yp[ok]
    mae = np.mean(np.abs(yt_v - yp_v))
    rmse = np.sqrt(np.mean((yt_v - yp_v) ** 2))
    ss_res = np.sum((yt_v - yp_v) ** 2)
    ss_tot = np.sum((yt_v - yt_v.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return mae, rmse, r2, int(ok.sum())


# ---------------------------------------------------------------------------
# Main training & evaluation
# ---------------------------------------------------------------------------

def train_and_evaluate(data_path: str, output_dir: str):
    """Run full training pipeline."""
    df = pd.read_parquet(data_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_perf = []
    all_regime_perf = []
    all_era_perf = []
    all_forecasts = {}
    all_power = []

    for region in ["south", "north"]:
        for horizon in [1, 2, 4]:
            print(f"\n=== {region} h={horizon} ===")
            results, feat_cols = rolling_origin_cv(df, region, horizon)
            if not results:
                continue

            for mname, preds in results.items():
                if not preds:
                    continue
                yt, yp, yl, yu, eras, trans, origin_dates, target_dates = _extract_arrays(preds)
                ok = ~np.isnan(yp)
                if ok.sum() < 5:
                    continue

                mae, rmse, r2, n_test = _compute_metrics(yt, yp)

                # Coverage
                has_pi = ~np.isnan(yl) & ~np.isnan(yu) & ok
                if has_pi.sum() > 5:
                    cov = np.mean(
                        (yt[has_pi] >= yl[has_pi]) &
                        (yt[has_pi] <= yu[has_pi])
                    )
                    wid = np.mean(yu[has_pi] - yl[has_pi])
                else:
                    cov, wid = np.nan, np.nan

                perf = {
                    "region": region, "horizon": horizon,
                    "model": mname,
                    "MAE": round(mae, 4),
                    "RMSE": round(rmse, 4),
                    "R2": round(r2, 4),
                    "PICP": round(cov, 3) if not np.isnan(cov) else np.nan,
                    "MPIW": round(wid, 4) if not np.isnan(wid) else np.nan,
                    "n_test": n_test,
                }
                all_perf.append(perf)
                print(f"  {mname}: MAE={mae:.4f} R2={r2:.3f} n={n_test}")

                # --- Regime-stratified evaluation ---
                if mname not in ["XGBoost_CPI", "XGBoost_CQR"]:
                    for regime_name, mask in [("stable", (trans == 0) & ok),
                                              ("transition", (trans == 1) & ok)]:
                        if mask.sum() >= 3:
                            m_mae, m_rmse, m_r2, m_n = _compute_metrics(
                                yt[mask], yp[mask]
                            )
                            all_regime_perf.append({
                                "region": region, "horizon": horizon,
                                "model": mname, "regime": regime_name,
                                "MAE": round(m_mae, 4),
                                "RMSE": round(m_rmse, 4),
                                "R2": round(m_r2, 4) if not np.isnan(m_r2) else np.nan,
                                "n": m_n,
                            })

                # --- Era-stratified evaluation ---
                if mname not in ["XGBoost_CPI", "XGBoost_CQR"]:
                    eras_arr = np.array(eras)
                    for era_name in ["pre_covid", "covid", "post_covid"]:
                        era_mask = (eras_arr == era_name) & ok
                        if era_mask.sum() >= 3:
                            e_mae, e_rmse, e_r2, e_n = _compute_metrics(
                                yt[era_mask], yp[era_mask]
                            )
                            all_era_perf.append({
                                "region": region, "horizon": horizon,
                                "model": mname, "era": era_name,
                                "MAE": round(e_mae, 4),
                                "RMSE": round(e_rmse, 4),
                                "R2": round(e_r2, 4) if not np.isnan(e_r2) else np.nan,
                                "n": e_n,
                            })

                fc_key = f"{region}_h{horizon}_{mname}"
                all_forecasts[fc_key] = pd.DataFrame({
                    "y_true": yt[ok], "y_pred": yp[ok],
                    "y_lower": yl[ok], "y_upper": yu[ok],
                    "era": np.array(eras)[ok],
                    "is_transition": trans[ok],
                    "origin_date": origin_dates[ok],
                    "target_date": target_dates[ok],
                })

    # Save performance tables
    tbl_dir = output_dir / "tables"
    tbl_dir.mkdir(parents=True, exist_ok=True)

    perf_df = pd.DataFrame(all_perf)
    perf_df.to_csv(tbl_dir / "model_performance.csv", index=False)

    if all_regime_perf:
        regime_df = pd.DataFrame(all_regime_perf)
        regime_df.to_csv(tbl_dir / "regime_performance.csv", index=False)
        print("\nRegime-stratified performance saved.")

    if all_era_perf:
        era_df = pd.DataFrame(all_era_perf)
        era_df.to_csv(tbl_dir / "era_performance.csv", index=False)
        print("Era-stratified performance saved.")

    # Save forecasts
    fc_dir = output_dir / "forecasts"
    fc_dir.mkdir(parents=True, exist_ok=True)
    for key, fdf in all_forecasts.items():
        fdf.to_csv(fc_dir / f"forecast_{key}.csv", index=False)

    # DM tests (with Bonferroni correction)
    run_dm_tests(all_forecasts, tbl_dir)

    # Final SHAP model
    train_final_model(df, output_dir)

    return perf_df


def run_dm_tests(all_forecasts, tbl_dir):
    """Run pre-specified DM tests against persistence with horizon-specific families."""
    rows = []
    test_plan = {
        1: ["Ridge", "HistGBT", "XGBoost"],
        2: ["XGBoost"],
        4: ["XGBoost"],
    }
    bonferroni_alpha = {
        horizon: 0.05 / (len(models) * 2)
        for horizon, models in test_plan.items()
    }

    for region in ["south", "north"]:
        for horizon in [1, 2, 4]:
            naive_key = f"{region}_h{horizon}_Naive"
            if naive_key not in all_forecasts:
                continue
            nf = all_forecasts[naive_key]
            e_naive = (nf["y_true"] - nf["y_pred"]).values

            for mname in test_plan[horizon]:
                mk = f"{region}_h{horizon}_{mname}"
                if mk not in all_forecasts:
                    continue
                mf = all_forecasts[mk]
                n = min(len(e_naive), len(mf))
                e_model = (mf["y_true"].values[:n] - mf["y_pred"].values[:n])

                stat, p = dm_test(e_naive[:n], e_model[:n], h=horizon)

                d_vals = e_naive[:n] ** 2 - e_model[:n] ** 2
                min_d, achieved_d = power_analysis_dm(d_vals)

                bonf_sig = ""
                if not np.isnan(p):
                    bonf_sig = "yes" if p < bonferroni_alpha[horizon] else "no"

                rows.append({
                    "region": region, "horizon": horizon,
                    "model": mname, "scope": "aggregate",
                    "DM_stat": round(stat, 3) if not np.isnan(stat) else np.nan,
                    "p_value": round(p, 4) if not np.isnan(p) else np.nan,
                    "bonferroni_sig": bonf_sig,
                    "bonferroni_alpha": round(bonferroni_alpha[horizon], 4),
                    "n": n,
                    "min_detectable_d": round(min_d, 3) if not np.isnan(min_d) else np.nan,
                    "achieved_d": round(achieved_d, 3) if not np.isnan(achieved_d) else np.nan,
                })

                if horizon == 1:
                    for regime, regime_label in [("transition", True), ("stable", False)]:
                        mask_n = nf["is_transition"].values[:n] == float(regime_label)
                        mask_m = mf["is_transition"].values[:n] == float(regime_label)
                        mask = mask_n & mask_m
                        if mask.sum() >= 10:
                            stat_r, p_r = dm_test(e_naive[:n][mask], e_model[:n][mask], h=1)
                            rows.append({
                                "region": region, "horizon": horizon,
                                "model": mname, "scope": regime,
                                "DM_stat": round(stat_r, 3) if not np.isnan(stat_r) else np.nan,
                                "p_value": round(p_r, 4) if not np.isnan(p_r) else np.nan,
                                "bonferroni_sig": "",
                                "bonferroni_alpha": np.nan,
                                "n": int(mask.sum()),
                                "min_detectable_d": np.nan,
                                "achieved_d": np.nan,
                            })

    if rows:
        dm_df = pd.DataFrame(rows)
        agg_mask = dm_df["scope"] == "aggregate"
        if agg_mask.any():
            agg = dm_df.loc[agg_mask, "p_value"].dropna().sort_values()
            total_tests = int(len(agg))
            sig_idx = []
            if total_tests > 0:
                thresholds = 0.05 * np.arange(1, total_tests + 1) / total_tests
                passed = agg.values <= thresholds
                if passed.any():
                    max_rank = np.where(passed)[0].max()
                    sig_idx = agg.index[: max_rank + 1]
            dm_df["bh_fdr_sig"] = ""
            dm_df.loc[agg_mask, "bh_fdr_sig"] = "no"
            if len(sig_idx) > 0:
                dm_df.loc[sig_idx, "bh_fdr_sig"] = "yes"
        dm_df.to_csv(tbl_dir / "dm_tests.csv", index=False)
        print(f"\nDM tests saved ({len(rows)} rows across {int((dm_df['scope'] == 'aggregate').sum())} aggregate comparisons).")


def train_final_model(df, output_dir):
    """Train final XGBoost on all data for SHAP."""
    output_dir = Path(output_dir)
    for region in ["south", "north"]:
        X, y, fc = prepare_forecasting_data(df, region, horizon=1)
        if len(X) < 20:
            continue
        if HAS_XGB:
            model = XGBRegressor(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                min_child_weight=3, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=0,
            )
        else:
            model = HistGradientBoostingRegressor(
                max_iter=300, max_depth=5, learning_rate=0.05,
                min_samples_leaf=5, random_state=42,
            )
        model.fit(X, y)
        md = output_dir / "models"
        md.mkdir(parents=True, exist_ok=True)
        with open(md / f"xgb_{region}_h1.pkl", "wb") as f:
            pickle.dump({"model": model, "features": fc, "X": X}, f)
        print(f"  Final model saved: {region}")


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    train_and_evaluate(
        str(base / "data" / "processed" / "weekly_model_ready.parquet"),
        str(base / "outputs"),
    )
