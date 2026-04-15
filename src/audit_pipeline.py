"""
audit_pipeline.py
=================
Run a lightweight submission QA audit over data, outputs, and manuscript assets.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def _check(condition: bool, message: str, failures: list[str]) -> str:
    status = "PASS" if condition else "FAIL"
    if not condition:
        failures.append(message)
    return f"- [{status}] {message}"


def _load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def run_audit(base_dir: Path) -> Path:
    subset = _load_csv(base_dir / "data" / "raw" / "study_subset.csv")
    data_dir = base_dir / "data" / "processed"
    out_dir = base_dir / "outputs"
    diag_dir = base_dir / "diagnostics" / "extraction_validation"
    man_dir = base_dir / "manuscript"

    extracted = pd.read_parquet(data_dir / "weekly_extracted.parquet")
    model_ready = pd.read_parquet(data_dir / "weekly_model_ready.parquet")
    model_perf = _load_csv(out_dir / "tables" / "model_performance.csv")
    regime_perf = _load_csv(out_dir / "tables" / "regime_performance.csv")
    dm_tests = _load_csv(out_dir / "tables" / "dm_tests.csv")
    alert_perf = _load_csv(out_dir / "tables" / "alert_performance.csv")
    robust = _load_csv(out_dir / "tables" / "robustness_results.csv")
    validation_summary = _load_csv(diag_dir / "manual_validation_summary.csv")

    failures: list[str] = []
    lines = ["# Submission QA Audit", ""]
    expected_n = int(subset.shape[0])
    expected_start = tuple(subset[["year", "week"]].iloc[0])
    expected_end = tuple(subset[["year", "week"]].iloc[-1])

    lines.append("## Data integrity")
    lines.append(_check(extracted.shape[0] == expected_n, f"Extracted dataset contains {expected_n} weekly reports.", failures))
    lines.append(_check(extracted[["year", "week"]].drop_duplicates().shape[0] == extracted.shape[0], "Each year-week appears once in extracted data.", failures))
    lines.append(_check(extracted["filename"].nunique() == extracted.shape[0], "Each source filename appears once in extracted data.", failures))
    lines.append(_check(tuple(extracted[["year", "week"]].iloc[0]) == expected_start, f"Extracted data start at {expected_start[0]}-w{expected_start[1]:02d}.", failures))
    lines.append(_check(tuple(extracted[["year", "week"]].iloc[-1]) == expected_end, f"Extracted data end at {expected_end[0]}-w{expected_end[1]:02d}.", failures))
    lines.append(_check((extracted["n_pos_total"].fillna(0) + 1e-9 >= extracted[["n_pos_south", "n_pos_north"]].fillna(0).sum(axis=1)).all(), "National positives are not smaller than regional positive sums.", failures))
    lines.append(_check(extracted["pos_rate_total"].dropna().between(0, 100).all(), "Total positivity rates are bounded in [0, 100].", failures))
    if {"n_A_total", "n_B_total", "n_pos_total"}.issubset(extracted.columns):
        family_mask = extracted["n_A_total"].notna() & extracted["n_B_total"].notna() & extracted["n_pos_total"].notna()
        lines.append(_check((extracted.loc[family_mask, "n_A_total"] + extracted.loc[family_mask, "n_B_total"] <= extracted.loc[family_mask, "n_pos_total"] + 1e-9).all(), "A+B totals do not exceed national positives.", failures))
    if {"n_A_H1_total", "n_A_H3_total", "n_A_unsub_total", "n_A_total"}.issubset(extracted.columns):
        a_mask = extracted["n_A_total"].notna()
        lines.append(_check((extracted.loc[a_mask, "n_A_H1_total"].fillna(0) + extracted.loc[a_mask, "n_A_H3_total"].fillna(0) + extracted.loc[a_mask, "n_A_unsub_total"].fillna(0) <= extracted.loc[a_mask, "n_A_total"] + 1e-9).all(), "A-type subtype totals do not exceed A-type totals.", failures))
    if {"n_B_vic_total", "n_B_yam_total", "n_B_total"}.issubset(extracted.columns):
        b_mask = extracted["n_B_total"].notna()
        lines.append(_check((extracted.loc[b_mask, "n_B_vic_total"].fillna(0) + extracted.loc[b_mask, "n_B_yam_total"].fillna(0) <= extracted.loc[b_mask, "n_B_total"] + 1e-9).all(), "B-lineage totals do not exceed B-type totals.", failures))

    lines.append("")
    lines.append("## Model-ready dataset")
    start_dates = pd.to_datetime(model_ready["start_date"])
    lines.append(_check(model_ready.shape[0] == expected_n, f"Model-ready dataset contains {expected_n} rows.", failures))
    lines.append(_check(start_dates.is_monotonic_increasing, "Model-ready start_date is monotonically increasing.", failures))
    lines.append(_check(model_ready["era"].isin(["pre_covid", "covid", "post_covid"]).all(), "All model-ready rows have a valid era label.", failures))
    lines.append(_check(model_ready["ili_flu_pct_south"].notna().sum() == extracted["pos_rate_south"].notna().sum(), "South composite target count matches available southern positivity reports.", failures))
    lines.append(_check(model_ready["ili_flu_pct_north"].notna().sum() == extracted["pos_rate_north"].notna().sum(), "North composite target count matches available northern positivity reports.", failures))

    lines.append("")
    lines.append("## Manual extraction validation")
    overall_match = validation_summary.loc[validation_summary["field"] == "overall", "exact_match_rate_pct"]
    overall_match_pct = float(overall_match.iloc[0]) if not overall_match.empty else np.nan
    lines.append(_check(np.isfinite(overall_match_pct), "Manual validation summary includes an overall match rate.", failures))
    lines.append(_check(overall_match_pct >= 99.0, "Manual validation overall exact-match rate is at least 99.0%.", failures))

    lines.append("")
    lines.append("## Tables")
    lines.append(_check(not model_perf.empty, "model_performance.csv is present and non-empty.", failures))
    lines.append(_check(not regime_perf.empty, "regime_performance.csv is present and non-empty.", failures))
    lines.append(_check(not dm_tests.empty, "dm_tests.csv is present and non-empty.", failures))
    lines.append(_check(not alert_perf.empty, "alert_performance.csv is present and non-empty.", failures))
    lines.append(_check(not robust.empty, "robustness_results.csv is present and non-empty.", failures))
    lines.append(_check({"AUC", "PR_AUC", "F1", "Brier", "ECE", "n_alert", "n_total"}.issubset(alert_perf.columns), "Alert table contains AUC, PR_AUC, F1, Brier, ECE, n_alert, and n_total.", failures))

    lines.append("")
    lines.append("## Figures and manuscript assets")
    required_paths = [
        out_dir / "figures" / "fig0_workflow.pdf",
        out_dir / "figures" / "fig1_timeseries.pdf",
        out_dir / "figures" / "fig2_subtype_share.pdf",
        out_dir / "figures" / "fig3_model_forecast.pdf",
        out_dir / "figures" / "figS1_alert_diagnostics.pdf",
        man_dir / "manuscript.tex",
        man_dir / "supplementary.tex",
        man_dir / "cover_letter.tex",
        man_dir / "highlights.txt",
        man_dir / "title_page.txt",
        man_dir / "manuscript.pdf",
        man_dir / "supplementary.pdf",
    ]
    for path in required_paths:
        lines.append(_check(path.exists(), f"{path.relative_to(base_dir)} exists.", failures))

    lines.append("")
    lines.append("## Summary")
    if failures:
        lines.append(f"Audit failed with {len(failures)} issue(s).")
        lines.extend(f"- {msg}" for msg in failures)
    else:
        lines.append("All audited checks passed.")

    report_path = base_dir / "diagnostics" / "submission_qa_audit.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    report = run_audit(base)
    print(f"Audit written to {report}")
