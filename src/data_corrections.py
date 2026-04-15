from pathlib import Path

import pandas as pd


KEY_COLS = ["filename", "start_date", "year", "week"]


def _normalize_start_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.strftime("%Y-%m-%d")


def apply_verified_report_corrections(
    df: pd.DataFrame,
    corrections_path: str = None,
) -> pd.DataFrame:
    """Apply manually verified row-level corrections from official weekly reports."""
    df = df.copy()

    if corrections_path is None:
        corrections_path = (
            Path(__file__).resolve().parent.parent
            / "data"
            / "raw"
            / "verified_report_corrections.csv"
        )
    corrections_path = Path(corrections_path)
    if not corrections_path.exists():
        return df

    corr = pd.read_csv(corrections_path)
    if corr.empty:
        return df

    if "start_date" in df.columns:
        df["_corr_start_date"] = _normalize_start_date(df["start_date"])
    if "start_date" in corr.columns:
        corr["_corr_start_date"] = _normalize_start_date(corr["start_date"])

    for _, row in corr.iterrows():
        mask = pd.Series(True, index=df.index)
        matched = False

        if "_corr_start_date" in df.columns and "_corr_start_date" in corr.columns:
            if pd.notna(row["_corr_start_date"]):
                mask &= df["_corr_start_date"].eq(row["_corr_start_date"])
                matched = True

        if not matched:
            for col in ["filename", "year", "week"]:
                if col in df.columns and col in corr.columns and pd.notna(row[col]):
                    mask &= df[col].eq(row[col])
                    matched = True

        if not matched or not mask.any():
            continue

        for col in corr.columns:
            if col in KEY_COLS or col == "_corr_start_date" or col not in df.columns:
                continue
            val = row[col]
            if pd.notna(val):
                df.loc[mask, col] = val

    drop_cols = [c for c in ["_corr_start_date"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    return df
