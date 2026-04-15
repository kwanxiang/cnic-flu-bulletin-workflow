"""Assess how reliably PDFs can be structured by year and week."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from extract_reports import extract_pdf_text, parse_report


CORE_FIELDS = [
    "ili_pct_south",
    "ili_pct_north",
    "n_test_total",
    "n_pos_total",
]


def _assess_single(pdf_path_str: str) -> dict:
    pdf_path = Path(pdf_path_str)
    text = extract_pdf_text(str(pdf_path))
    rec = parse_report(text, pdf_path.name)
    year = int(str(rec.get("year") or pdf_path.stem[:4]))
    missing_core = sum(pd.isna(rec.get(field)) for field in CORE_FIELDS)
    return {
        "filename": pdf_path.name,
        "year": year,
        "week": rec.get("week"),
        "text_chars": len(text),
        "missing_core_fields": missing_core,
        "core_extractable": int(missing_core == 0),
        "has_ili_south": int(not pd.isna(rec.get("ili_pct_south"))),
        "has_ili_north": int(not pd.isna(rec.get("ili_pct_north"))),
        "has_n_test_total": int(not pd.isna(rec.get("n_test_total"))),
        "has_n_pos_total": int(not pd.isna(rec.get("n_pos_total"))),
        "has_pos_rate_south": int(not pd.isna(rec.get("pos_rate_south"))),
        "has_pos_rate_north": int(not pd.isna(rec.get("pos_rate_north"))),
    }


def _first_stable_week(group: pd.DataFrame) -> int | None:
    ok = group["core_extractable"].fillna(0).astype(int).tolist()
    weeks = group["week"].tolist()
    for idx in range(len(ok)):
        if all(ok[idx:]):
            return int(weeks[idx])
    return None


def assess_extractability(
    start_year: int | None = None,
    end_year: int | None = None,
    workers: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    project_root = Path(__file__).resolve().parent.parent
    raw_root = project_root.parent / "raw_data" / "cnic_weekly_reports" / "all_pdfs"
    out_dir = project_root / "diagnostics" / "extractability"
    out_dir.mkdir(parents=True, exist_ok=True)

    pdf_paths = []
    for pdf_path in sorted(raw_root.glob("*.pdf")):
        if pdf_path.name.startswith("._"):
            continue
        try:
            year = int(pdf_path.stem[:4])
        except ValueError:
            continue
        if start_year is not None and year < start_year:
            continue
        if end_year is not None and year > end_year:
            continue
        pdf_paths.append(pdf_path)

    rows = []
    if workers <= 1:
        for pdf_path in pdf_paths:
            rows.append(_assess_single(str(pdf_path)))
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_assess_single, str(pdf_path)) for pdf_path in pdf_paths]
            for future in as_completed(futures):
                rows.append(future.result())

    by_file = pd.DataFrame(rows).sort_values(["year", "week", "filename"]).reset_index(drop=True)
    by_year = (
        by_file.groupby("year", as_index=False)
        .agg(
            n_reports=("filename", "count"),
            core_extractable_reports=("core_extractable", "sum"),
            ili_south_reports=("has_ili_south", "sum"),
            ili_north_reports=("has_ili_north", "sum"),
            n_test_reports=("has_n_test_total", "sum"),
            n_pos_reports=("has_n_pos_total", "sum"),
            pos_rate_south_reports=("has_pos_rate_south", "sum"),
            pos_rate_north_reports=("has_pos_rate_north", "sum"),
        )
    )
    by_year["core_extractable_rate"] = by_year["core_extractable_reports"] / by_year["n_reports"]
    stable_weeks = (
        by_file.groupby("year", as_index=False)
        .apply(lambda group: pd.Series({"first_stable_week": _first_stable_week(group)}))
        .reset_index(drop=True)
    )
    by_year = by_year.merge(stable_weeks, on="year", how="left")

    by_file.to_csv(out_dir / "extractability_by_file.csv", index=False)
    by_year.to_csv(out_dir / "extractability_by_year.csv", index=False)
    print(f"Saved diagnostics to {out_dir}")
    return by_file, by_year


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-year", type=int, default=None)
    parser.add_argument("--end-year", type=int, default=None)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    assess_extractability(
        start_year=args.start_year,
        end_year=args.end_year,
        workers=args.workers,
    )
