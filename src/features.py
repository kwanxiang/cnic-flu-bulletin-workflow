"""
features.py
===========
Feature selection and preparation for modeling.
Supports both south and north regions with era-aware features.
Tree models (XGBoost, HistGBT) handle NaN natively -- no row dropping for features.
"""

import numpy as np
import pandas as pd


FEATURE_COLS_SOUTH = [
    "ili_pct_south", "ili_pct_north",
    "pos_rate_south", "pos_rate_north", "pos_rate_total",
    "ili_flu_pct_south", "ili_flu_pct_north",
    "n_test_total", "n_pos_total",
    "share_A", "share_H3", "share_H1", "share_B", "share_Bvic",
    "weekofyear_sin", "weekofyear_cos",
    "is_covid", "is_post_covid",
    # Momentum
    "ili_flu_pct_south_diff_1", "ili_flu_pct_south_diff_2",
    "ili_flu_pct_south_ma_3", "ili_flu_pct_south_ma_5",
    "pos_rate_south_diff_1", "pos_rate_south_ma_3",
    "ili_pct_south_diff_1", "ili_pct_south_ma_3",
]

FEATURE_COLS_NORTH = [
    "ili_pct_south", "ili_pct_north",
    "pos_rate_south", "pos_rate_north", "pos_rate_total",
    "ili_flu_pct_south", "ili_flu_pct_north",
    "n_test_total", "n_pos_total",
    "share_A", "share_H3", "share_H1", "share_B", "share_Bvic",
    "weekofyear_sin", "weekofyear_cos",
    "is_covid", "is_post_covid",
    # Momentum
    "ili_flu_pct_north_diff_1", "ili_flu_pct_north_diff_2",
    "ili_flu_pct_north_ma_3", "ili_flu_pct_north_ma_5",
    "pos_rate_north_diff_1", "pos_rate_north_ma_3",
    "ili_pct_north_diff_1", "ili_pct_north_ma_3",
]


def get_feature_cols(region: str) -> list:
    if region == "south":
        return FEATURE_COLS_SOUTH
    elif region == "north":
        return FEATURE_COLS_NORTH
    raise ValueError(f"Unknown region: {region}")


def prepare_forecasting_data(df: pd.DataFrame, region: str, horizon: int):
    """Prepare X, y for forecasting. Target = ili_flu_pct shifted by horizon.
    Only drops rows where target is NaN -- tree models handle missing features."""
    target_col = f"ili_flu_pct_{region}"
    feature_cols = get_feature_cols(region)
    available = [c for c in feature_cols if c in df.columns]

    y = df[target_col].shift(-horizon)
    X = df[available].copy()

    # Only require target to be non-null; tree models handle NaN features
    valid = y.notna()
    X = X.loc[valid].copy()
    y = y.loc[valid].copy()

    return X, y, available
