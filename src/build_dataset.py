"""
build_dataset.py
================
Read extracted weekly data, compute derived variables including COVID-era
regime indicators, and produce model-ready dataset.
Covers 2019-w01 through 2026-w08 (~370 weeks).
"""

import numpy as np
import pandas as pd
from datetime import date, timedelta
from pathlib import Path

from data_corrections import apply_verified_report_corrections


def assign_era(year, week):
    """Assign epidemiological era based on year/week.
    pre_covid:  before 2020-w04 (before Wuhan lockdown)
    covid:      2020-w04 through 2023-w04 (zero-COVID period)
    post_covid: 2023-w05 onward (post-reopening)
    """
    if pd.isna(year) or pd.isna(week):
        return np.nan
    y, w = int(year), int(week)
    if y < 2020:
        return "pre_covid"
    if y == 2020 and w < 4:
        return "pre_covid"
    if y < 2023:
        return "covid"
    if y == 2023 and w <= 4:
        return "covid"
    return "post_covid"


def assign_season(year, week):
    """Assign influenza season label, e.g. '2024-2025'.
    Season runs from week 40 of year N to week 39 of year N+1.
    """
    if pd.isna(year) or pd.isna(week):
        return np.nan
    y, w = int(year), int(week)
    if w >= 40:
        return f"{y}-{y+1}"
    else:
        return f"{y-1}-{y}"


def iso_week_bounds(year, week):
    """Return canonical Monday/Sunday dates for an ISO epidemiological week."""
    try:
        start = date.fromisocalendar(int(year), int(week), 1)
    except (TypeError, ValueError):
        return pd.NaT, pd.NaT
    end = start + timedelta(days=6)
    return pd.Timestamp(start), pd.Timestamp(end)


def reconcile_subtype_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Repair obvious subtype-count inconsistencies before share construction."""
    df = df.copy()
    tol = 1e-9
    n_pos_total = df["n_pos_total"] if "n_pos_total" in df.columns else pd.Series(np.nan, index=df.index)

    families = [
        ("n_A_total", ["n_A_H1_total", "n_A_H3_total", "n_A_unsub_total"]),
        ("n_B_total", ["n_B_vic_total", "n_B_yam_total"]),
    ]

    for parent_col, child_cols in families:
        child_cols = [c for c in child_cols if c in df.columns]
        if parent_col not in df.columns or not child_cols:
            continue

        # If a single child is grossly implausible, infer it from the parent and siblings.
        for child_col in child_cols:
            other_cols = [c for c in child_cols if c != child_col]
            other_sum = df[other_cols].fillna(0).sum(axis=1) if other_cols else pd.Series(0.0, index=df.index)
            suspicious = (
                df[parent_col].notna()
                & df[child_col].notna()
                & (df[child_col] > n_pos_total.fillna(np.inf) + 20)
                & (other_sum <= df[parent_col] + tol)
            )
            repaired = (df[parent_col] - other_sum).clip(lower=0)
            df.loc[suspicious, child_col] = repaired.loc[suspicious]

        child_sum = df[child_cols].fillna(0).sum(axis=1)
        has_children = df[child_cols].notna().any(axis=1)

        # If the subtype breakdown is self-consistent and only modestly exceeds the parent,
        # trust the detailed breakdown over the undercounted family total.
        promote_parent = (
            has_children
            & df[parent_col].notna()
            & (child_sum > df[parent_col] + tol)
            & (child_sum <= n_pos_total.fillna(child_sum) + 20)
        )
        df.loc[promote_parent, parent_col] = child_sum.loc[promote_parent]

    if {"n_A_total", "n_B_total", "n_pos_total"}.issubset(df.columns):
        family_sum = df["n_A_total"].fillna(0) + df["n_B_total"].fillna(0)
        # Small discrepancies are resolved in favour of the more detailed type totals.
        promote_total = (
            df["n_A_total"].notna()
            & df["n_B_total"].notna()
            & df["n_pos_total"].notna()
            & (family_sum > df["n_pos_total"] + tol)
            & (family_sum <= df["n_pos_total"] + 20)
        )
        df.loc[promote_total, "n_pos_total"] = family_sum.loc[promote_total]

    return df


def build_dataset(input_path: str, output_path: str):
    """Build model-ready dataset from extracted weekly data."""
    df = pd.read_parquet(input_path)
    df = apply_verified_report_corrections(df)

    df = df.sort_values(["year", "week"]).reset_index(drop=True)
    df = reconcile_subtype_counts(df)

    canonical_dates = df.apply(
        lambda r: iso_week_bounds(r["year"], r["week"]),
        axis=1,
        result_type="expand",
    )
    df["start_date"] = canonical_dates[0]
    df["end_date"] = canonical_dates[1]

    # --- Era and season labels ---
    df["era"] = df.apply(lambda r: assign_era(r["year"], r["week"]), axis=1)
    df["season"] = df.apply(lambda r: assign_season(r["year"], r["week"]), axis=1)

    # Binary era dummies for modeling
    df["is_covid"] = (df["era"] == "covid").astype(int)
    df["is_post_covid"] = (df["era"] == "post_covid").astype(int)

    # --- ILI-flu% composite target ---
    for region in ["south", "north"]:
        ili = df[f"ili_pct_{region}"]
        pos = df[f"pos_rate_{region}"]
        df[f"ili_flu_pct_{region}"] = ili * pos / 100

    # National average
    df["ili_flu_pct_total"] = (
        (df["ili_pct_south"] + df["ili_pct_north"]) / 2
        * df.get("pos_rate_total", 0) / 100
    )

    # --- Subtype shares ---
    for name, num_col in [
        ("share_A", "n_A_total"),
        ("share_H3", "n_A_H3_total"),
        ("share_H1", "n_A_H1_total"),
        ("share_B", "n_B_total"),
        ("share_Bvic", "n_B_vic_total"),
        ("share_Byam", "n_B_yam_total"),
    ]:
        if num_col in df.columns:
            valid = df["n_pos_total"] > 0
            valid &= df[num_col].notna()
            valid &= df[num_col] <= df["n_pos_total"] + 1e-9
            df[name] = np.where(
                valid,
                df[num_col] / df["n_pos_total"],
                np.nan,
            )
        else:
            df[name] = np.nan

    # Clip shares to [0, 1]
    share_cols = [c for c in df.columns if c.startswith("share_")]
    df[share_cols] = df[share_cols].clip(0, 1)

    # --- Seasonal encoding ---
    df["weekofyear_sin"] = np.sin(2 * np.pi * df["week"] / 52)
    df["weekofyear_cos"] = np.cos(2 * np.pi * df["week"] / 52)

    # --- Momentum and lag features ---
    key_indicators = [
        "ili_pct_south", "ili_pct_north",
        "pos_rate_south", "pos_rate_north", "pos_rate_total",
        "ili_flu_pct_south", "ili_flu_pct_north",
        "n_pos_total",
    ]
    for col in key_indicators:
        if col not in df.columns:
            continue
        df[f"{col}_diff_1"] = df[col].diff(1)
        df[f"{col}_diff_2"] = df[col].diff(2)
        df[f"{col}_ma_3"] = df[col].rolling(3, min_periods=1).mean()
        df[f"{col}_ma_5"] = df[col].rolling(5, min_periods=1).mean()
        prev = df[col].shift(1)
        df[f"{col}_pct_change_1"] = np.where(
            prev.abs() > 1e-9, (df[col] - prev) / prev, np.nan
        )

    # --- Outbreak weekly increment ---
    if "ili_outbreaks_cum_total" in df.columns:
        df["ili_outbreaks_week_increment"] = df["ili_outbreaks_cum_total"].diff(1)
        df.loc[
            df["ili_outbreaks_week_increment"] < 0,
            "ili_outbreaks_week_increment",
        ] = np.nan

    # --- Dominant subtype ---
    df["dominant_subtype"] = "Mixed"
    df.loc[df["share_H3"] > 0.5, "dominant_subtype"] = "H3N2"
    df.loc[df["share_H1"] > 0.5, "dominant_subtype"] = "H1N1pdm09"
    df.loc[df["share_Bvic"] > 0.5, "dominant_subtype"] = "B(Victoria)"
    df.loc[df["share_Byam"] > 0.5, "dominant_subtype"] = "B(Yamagata)"

    # --- Alert labels ---
    for region in ["south", "north"]:
        col = f"ili_flu_pct_{region}"
        if col not in df.columns:
            continue
        thresh = df[col].quantile(0.75)
        for h in [2, 4]:
            acol = f"alert_{region}_h{h}"
            df[acol] = np.nan
            for i in range(len(df)):
                future = df[col].iloc[i + 1 : i + 1 + h]
                if len(future) == h and future.notna().all():
                    df.loc[df.index[i], acol] = float(future.max() >= thresh)

    # --- Save ---
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Model-ready dataset: {out}")
    print(f"  Shape: {df.shape}")
    print(f"  Eras: {df['era'].value_counts().to_dict()}")
    print(f"  Date range: {df['start_date'].min()} -- {df['start_date'].max()}")
    return df


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    build_dataset(
        str(base / "data" / "processed" / "weekly_extracted.parquet"),
        str(base / "data" / "processed" / "weekly_model_ready.parquet"),
    )
