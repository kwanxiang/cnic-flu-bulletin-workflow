"""
manual_validate_extraction.py
=============================
Compare a manually transcribed validation set against the extracted weekly data.
"""

from pathlib import Path

import pandas as pd


FIELDS = [
    "report_issue",
    "ili_pct_south",
    "ili_pct_north",
    "n_test_total",
    "n_pos_south",
    "n_pos_north",
]


def _era_label(year: int, week: int) -> str:
    """Map epidemiological week to the manuscript's three-era scheme."""
    if (year == 2019 and week >= 7) or (year == 2020 and week <= 3):
        return "pre_covid"
    if (year > 2020 and year < 2023) or (year == 2020 and week >= 4) or (year == 2023 and week <= 4):
        return "covid"
    return "post_covid"


def _match_values(source_val, extracted_val) -> bool:
    if pd.isna(source_val) and pd.isna(extracted_val):
        return True
    if pd.isna(source_val) or pd.isna(extracted_val):
        return False
    return abs(float(source_val) - float(extracted_val)) < 1e-9


def validate_extraction(base_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    diag_dir = base_dir / "diagnostics" / "extraction_validation"
    source_path = diag_dir / "manual_validation_source_values.csv"
    extracted_path = base_dir / "data" / "processed" / "weekly_extracted.csv"

    source_df = pd.read_csv(source_path)
    extracted_df = pd.read_csv(extracted_path)

    merged = source_df.merge(
        extracted_df[["filename", *FIELDS]],
        on="filename",
        how="left",
        suffixes=("_source", "_extracted"),
        validate="one_to_one",
    )

    rows = []
    for _, row in merged.iterrows():
        for field in FIELDS:
            source_val = row[f"{field}_source"]
            extracted_val = row[f"{field}_extracted"]
            rows.append(
                {
                    "filename": row["filename"],
                    "field": field,
                    "source_value": source_val,
                    "extracted_value": extracted_val,
                    "exact_match": _match_values(source_val, extracted_val),
                }
            )

    results_df = pd.DataFrame(rows)

    summary_df = (
        results_df.groupby("field", as_index=False)
        .agg(n_checked=("exact_match", "size"), n_match=("exact_match", "sum"))
    )
    summary_df["exact_match_rate_pct"] = (summary_df["n_match"] / summary_df["n_checked"] * 100).round(1)

    overall = pd.DataFrame(
        [
            {
                "field": "overall",
                "n_checked": int(results_df.shape[0]),
                "n_match": int(results_df["exact_match"].sum()),
                "exact_match_rate_pct": round(results_df["exact_match"].mean() * 100, 1),
            }
        ]
    )
    summary_df = pd.concat([summary_df, overall], ignore_index=True)

    results_df.to_csv(diag_dir / "manual_validation_results.csv", index=False)
    summary_df.to_csv(diag_dir / "manual_validation_summary.csv", index=False)
    return results_df, summary_df


def summarize_report_level_audit(base_dir: Path) -> pd.DataFrame:
    """Summarize parser success and core-field completeness across reports."""
    diag_dir = base_dir / "diagnostics" / "extraction_validation"
    extracted_path = base_dir / "data" / "processed" / "weekly_extracted.csv"
    log_path = base_dir / "data" / "processed" / "extraction_log.csv"

    extracted_df = pd.read_csv(extracted_path)
    log_df = pd.read_csv(log_path)

    extracted_df["era"] = extracted_df.apply(
        lambda row: _era_label(int(row["year"]), int(row["week"])),
        axis=1,
    )

    merged = extracted_df.merge(
        log_df[["filename", "success"]],
        on="filename",
        how="left",
        validate="one_to_one",
    )

    rows = []
    for era_name, frame in [("overall", merged), *merged.groupby("era", sort=False)]:
        row = {
            "scope": era_name,
            "n_reports": int(len(frame)),
            "parser_success_n": int(frame["success"].fillna(False).sum()),
            "parser_success_pct": round(frame["success"].fillna(False).mean() * 100, 1),
        }
        for field in FIELDS:
            non_missing = frame[field].notna()
            row[f"{field}_n"] = int(non_missing.sum())
            row[f"{field}_pct"] = round(non_missing.mean() * 100, 1)
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(diag_dir / "automated_audit_summary.csv", index=False)
    return summary_df


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    results, summary = validate_extraction(base)
    audit = summarize_report_level_audit(base)
    print(results.head().to_string(index=False))
    print(summary.to_string(index=False))
    print(audit.to_string(index=False))
