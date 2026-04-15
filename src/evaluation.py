"""
evaluation.py
=============
Alert-model evaluation for the CNIC forecasting workflow.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

from features import get_feature_cols


def _build_alert_design(df: pd.DataFrame, region: str, horizon: int):
    """Prepare rolling alert-classification inputs with origin-specific thresholds."""
    target_col = f"ili_flu_pct_{region}"
    feature_cols = [c for c in get_feature_cols(region) if c in df.columns]

    rows = []
    labels = []
    thresholds = []
    origin_dates = []

    target = df[target_col]
    for i in range(len(df)):
        history = target.iloc[: i + 1].dropna()
        future = target.iloc[i + 1 : i + 1 + horizon]
        if history.empty:
            continue
        if len(future) != horizon or future.isna().any():
            continue
        threshold = float(history.quantile(0.75))
        rows.append(i)
        labels.append(int(float(future.max()) >= threshold))
        thresholds.append(threshold)
        origin_dates.append(df.iloc[i]["start_date"])

    X = df.iloc[rows][feature_cols].copy()
    y = pd.Series(labels, index=X.index, name=f"alert_{region}_h{horizon}")
    meta = pd.DataFrame(
        {
            "start_date": origin_dates,
            "alert_threshold": thresholds,
        },
        index=X.index,
    )
    return X, y, meta


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not mask.any():
            continue
        bin_acc = y_true[mask].mean()
        bin_conf = y_prob[mask].mean()
        ece += mask.mean() * abs(bin_acc - bin_conf)
    return float(ece)


def _classification_operational_summary(frame: pd.DataFrame, scope: str) -> dict:
    """Summarize alert burden and confusion-matrix style operational metrics."""
    y_true = frame["y_true"].astype(int).to_numpy()
    y_pred = frame["y_pred"].astype(int).to_numpy()
    n_total = int(len(frame))
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    n_event = int(y_true.sum())
    n_review = int(y_pred.sum())

    precision = tp / n_review if n_review else np.nan
    recall = tp / n_event if n_event else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    review_rate = n_review / n_total if n_total else np.nan
    false_review_rate = fp / n_total if n_total else np.nan

    return {
        "scope": scope,
        "n_total": n_total,
        "n_event": n_event,
        "n_review": n_review,
        "review_rate": round(review_rate, 3) if not np.isnan(review_rate) else np.nan,
        "review_weeks_per_100": round(review_rate * 100, 1) if not np.isnan(review_rate) else np.nan,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 3) if not np.isnan(precision) else np.nan,
        "recall": round(recall, 3) if not np.isnan(recall) else np.nan,
        "specificity": round(specificity, 3) if not np.isnan(specificity) else np.nan,
        "npv": round(npv, 3) if not np.isnan(npv) else np.nan,
        "false_review_weeks_per_100": round(false_review_rate * 100, 1) if not np.isnan(false_review_rate) else np.nan,
    }


def _classification_metric_summary(frame: pd.DataFrame) -> dict:
    """Summarize discrimination and calibration metrics for a prediction frame."""
    y_true = frame["y_true"].astype(int).to_numpy()
    y_prob = frame["y_prob"].astype(float).to_numpy()
    y_pred = frame["y_pred"].astype(int).to_numpy()

    auc = roc_auc_score(y_true, y_prob) if y_true.min() != y_true.max() else np.nan
    pr_auc = average_precision_score(y_true, y_prob) if y_true.sum() > 0 else np.nan
    f1 = f1_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, y_prob)
    ece = _expected_calibration_error(y_true, y_prob, n_bins=10)

    return {
        "AUC": round(auc, 3) if not np.isnan(auc) else np.nan,
        "PR_AUC": round(pr_auc, 3) if not np.isnan(pr_auc) else np.nan,
        "F1": round(f1, 3),
        "Brier": round(brier, 4),
        "ECE": round(ece, 4),
        "n_alert": int(y_true.sum()),
        "n_total": int(len(y_true)),
    }


def _summarize_operational_review(pred_df: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    """Summarize default-threshold review burden overall and in the latest season."""
    season_lookup = (
        df[["start_date", "season"]]
        .drop_duplicates()
        .rename(columns={"start_date": "origin_date"})
        .copy()
    )
    season_lookup["origin_date"] = pd.to_datetime(season_lookup["origin_date"])

    pred = pred_df.copy()
    pred["origin_date"] = pd.to_datetime(pred["origin_date"])
    pred = pred.merge(season_lookup, on="origin_date", how="left")

    latest_season = pred["season"].dropna().iloc[-1] if pred["season"].notna().any() else None
    rows = []
    for region in ["south", "north"]:
        region_df = pred[pred["region"] == region].copy()
        if region_df.empty:
            continue

        rows.append({"region": region, **_classification_operational_summary(region_df, "aggregate")})
        if latest_season is not None:
            latest_df = region_df[region_df["season"] == latest_season].copy()
            if not latest_df.empty:
                rows.append(
                    {
                        "region": region,
                        **_classification_operational_summary(latest_df, str(latest_season)),
                    }
                )

    return pd.DataFrame(rows)


def _summarize_workload_tradeoff(
    pred_df: pd.DataFrame,
    review_rates: tuple[float, ...] = (0.20, 0.30),
) -> pd.DataFrame:
    """Summarize precision/recall when reviewing only the highest-risk weeks."""
    rows = []
    for region in ["south", "north"]:
        region_df = pred_df[pred_df["region"] == region].copy()
        if region_df.empty:
            continue

        region_df = region_df.sort_values("y_prob", ascending=False).reset_index(drop=True)
        n_total = int(len(region_df))
        n_event = int(region_df["y_true"].sum())
        for review_rate in review_rates:
            n_review = max(1, int(round(n_total * review_rate)))
            top = region_df.iloc[:n_review]
            tp = int(top["y_true"].sum())
            precision = tp / n_review if n_review else np.nan
            recall = tp / n_event if n_event else np.nan
            prob_threshold = float(top["y_prob"].iloc[-1])
            rows.append(
                {
                    "region": region,
                    "review_rate_target": round(review_rate, 2),
                    "review_weeks_per_100": round(review_rate * 100, 1),
                    "n_review": n_review,
                    "tp": tp,
                    "precision": round(precision, 3) if not np.isnan(precision) else np.nan,
                    "recall": round(recall, 3) if not np.isnan(recall) else np.nan,
                    "probability_threshold": round(prob_threshold, 4),
                }
            )
    return pd.DataFrame(rows)


def _latest_season_bounds(df: pd.DataFrame) -> tuple[str, pd.Timestamp, pd.Timestamp]:
    """Return label and start/end dates for the latest season in the dataset."""
    latest_season = df["season"].dropna().iloc[-1]
    season_mask = df["season"] == latest_season
    season_start = pd.to_datetime(df.loc[season_mask, "start_date"]).min()
    season_end = pd.to_datetime(df.loc[season_mask, "start_date"]).max()
    return latest_season, season_start, season_end


def _make_alert_model(scale_pos_weight: float):
    if HAS_XGB:
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            verbosity=0,
        )
    return HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.05,
        max_iter=200,
        random_state=42,
    )


def frozen_latest_season_alert_validation(df: pd.DataFrame, output_dir: str):
    """Fit the alert model once before the latest season and score the full season."""
    output_dir = Path(output_dir)
    tbl = output_dir / "tables"
    tbl.mkdir(parents=True, exist_ok=True)
    diag = output_dir.parent / "diagnostics" / "alert"
    diag.mkdir(parents=True, exist_ok=True)

    latest_season, season_start, season_end = _latest_season_bounds(df)
    rows = []
    prediction_rows = []

    for region in ["south", "north"]:
        X_all, y_all, meta_all = _build_alert_design(df, region, horizon=4)
        meta_all = meta_all.copy()
        meta_all["start_date"] = pd.to_datetime(meta_all["start_date"])
        train_mask = meta_all["start_date"] < season_start
        test_mask = meta_all["start_date"] >= season_start
        if train_mask.sum() < 20 or test_mask.sum() < 5:
            continue

        X_tr = X_all.loc[train_mask]
        y_tr = y_all.loc[train_mask]
        X_te = X_all.loc[test_mask]
        y_te = y_all.loc[test_mask]
        meta_te = meta_all.loc[test_mask]

        n_pos = int(y_tr.sum())
        n_neg = int((1 - y_tr).sum())
        if min(n_pos, n_neg) < 3:
            continue

        model = _make_alert_model(scale_pos_weight=n_neg / max(n_pos, 1))
        model.fit(X_tr, y_tr)
        y_prob = model.predict_proba(X_te)[:, 1].astype(float)
        y_pred = (y_prob >= 0.5).astype(int)

        pred_df = pd.DataFrame(
            {
                "region": region,
                "horizon": 4,
                "model": "XGBoost_classifier" if HAS_XGB else "HistGBT_classifier",
                "validation_type": "frozen_preseason_train",
                "season": latest_season,
                "train_end": (season_start - pd.Timedelta(days=7)).date().isoformat(),
                "origin_date": meta_te["start_date"].to_numpy(),
                "alert_threshold": meta_te["alert_threshold"].to_numpy(),
                "y_true": y_te.to_numpy(),
                "y_prob": y_prob,
                "y_pred": y_pred,
            }
        )
        prediction_rows.append(pred_df)

        metric_summary = _classification_metric_summary(pred_df)
        operational_summary = _classification_operational_summary(pred_df, latest_season)
        rows.append(
            {
                "region": region,
                "horizon": 4,
                "model": "XGBoost_classifier" if HAS_XGB else "HistGBT_classifier",
                "validation_type": "frozen_preseason_train",
                "season": latest_season,
                "train_end": (season_start - pd.Timedelta(days=7)).date().isoformat(),
                "window_start": season_start.date().isoformat(),
                "window_end": season_end.date().isoformat(),
                **metric_summary,
                "n_review": operational_summary["n_review"],
                "review_rate": operational_summary["review_rate"],
                "review_weeks_per_100": operational_summary["review_weeks_per_100"],
                "tp": operational_summary["tp"],
                "fp": operational_summary["fp"],
                "fn": operational_summary["fn"],
                "tn": operational_summary["tn"],
                "precision": operational_summary["precision"],
                "recall": operational_summary["recall"],
                "specificity": operational_summary["specificity"],
                "npv": operational_summary["npv"],
                "false_review_weeks_per_100": operational_summary["false_review_weeks_per_100"],
            }
        )

    frozen_df = pd.DataFrame(rows)
    frozen_df.to_csv(tbl / "frozen_alert_last_season.csv", index=False)

    if prediction_rows:
        pd.concat(prediction_rows, ignore_index=True).to_csv(
            diag / "frozen_alert_last_season_predictions.csv",
            index=False,
        )
    else:
        pd.DataFrame().to_csv(diag / "frozen_alert_last_season_predictions.csv", index=False)

    return frozen_df


def evaluate_alerts(df: pd.DataFrame, output_dir: str, min_train: int = 104):
    """Evaluate direct 4-week high-activity alert models under rolling-origin CV."""
    output_dir = Path(output_dir)
    results = []
    prediction_rows = []

    for region in ["south", "north"]:
        X_all, y_all, meta_all = _build_alert_design(df, region, horizon=4)
        if len(X_all) < min_train + 10:
            continue

        y_true_all = []
        y_prob_all = []
        y_pred_all = []

        for i in range(min_train, len(X_all)):
            X_tr = X_all.iloc[:i]
            y_tr = y_all.iloc[:i]
            X_te = X_all.iloc[[i]]
            y_te = int(y_all.iloc[i])

            n_pos = int(y_tr.sum())
            n_neg = int((1 - y_tr).sum())
            if min(n_pos, n_neg) < 3:
                continue

            model = _make_alert_model(scale_pos_weight=n_neg / max(n_pos, 1))
            model.fit(X_tr, y_tr)
            prob = float(model.predict_proba(X_te)[0, 1])
            pred = int(prob >= 0.5)

            y_true_all.append(y_te)
            y_prob_all.append(prob)
            y_pred_all.append(pred)
            prediction_rows.append(
                {
                    "region": region,
                    "horizon": 4,
                    "model": "XGBoost_classifier" if HAS_XGB else "HistGBT_classifier",
                    "origin_date": meta_all.iloc[i]["start_date"],
                    "alert_threshold": meta_all.iloc[i]["alert_threshold"],
                    "y_true": y_te,
                    "y_prob": prob,
                    "y_pred": pred,
                }
            )

        if len(y_true_all) < 10:
            continue

        y_true = np.array(y_true_all)
        y_prob = np.array(y_prob_all)
        y_pred = np.array(y_pred_all)

        auc = roc_auc_score(y_true, y_prob) if y_true.min() != y_true.max() else np.nan
        pr_auc = average_precision_score(y_true, y_prob) if y_true.sum() > 0 else np.nan
        f1 = f1_score(y_true, y_pred, zero_division=0)
        brier = brier_score_loss(y_true, y_prob)
        ece = _expected_calibration_error(y_true, y_prob, n_bins=10)

        results.append({
            "region": region,
            "horizon": 4,
            "model": "XGBoost_classifier" if HAS_XGB else "HistGBT_classifier",
            "AUC": round(auc, 3) if not np.isnan(auc) else np.nan,
            "PR_AUC": round(pr_auc, 3) if not np.isnan(pr_auc) else np.nan,
            "F1": round(f1, 3),
            "Brier": round(brier, 4),
            "ECE": round(ece, 4),
            "n_alert": int(y_true.sum()),
            "n_total": int(len(y_true)),
        })

    alert_df = pd.DataFrame(results)
    tbl = output_dir / "tables"
    tbl.mkdir(parents=True, exist_ok=True)
    alert_df.to_csv(tbl / "alert_performance.csv", index=False)
    diag = output_dir.parent / "diagnostics" / "alert"
    diag.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame(prediction_rows)
    pred_df.to_csv(diag / "alert_predictions.csv", index=False)

    operational_df = _summarize_operational_review(pred_df, df)
    operational_df.to_csv(tbl / "alert_operational_metrics.csv", index=False)

    workload_df = _summarize_workload_tradeoff(pred_df)
    workload_df.to_csv(tbl / "alert_workload_tradeoff.csv", index=False)

    frozen_latest_season_alert_validation(df, output_dir)

    print("Alert performance saved.")
    return alert_df


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    data_path = base / "data" / "processed" / "weekly_model_ready.parquet"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing dataset: {data_path}")
    df = pd.read_parquet(data_path)
    evaluate_alerts(df, base / "outputs")
