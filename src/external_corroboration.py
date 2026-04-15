from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

from data_corrections import apply_verified_report_corrections


def build_external_corroboration(base_dir: str):
    base = Path(base_dir)
    cnic_path = base / "data" / "processed" / "weekly_extracted.csv"
    flunet_path = base / "data" / "raw" / "flunet_china.csv"
    if not cnic_path.exists():
        raise FileNotFoundError(f"Missing CNIC extracted data: {cnic_path}")
    if not flunet_path.exists():
        raise FileNotFoundError(f"Missing FluNet China file: {flunet_path}")

    cnic = pd.read_csv(cnic_path)
    cnic = apply_verified_report_corrections(cnic)
    cnic["start_date"] = pd.to_datetime(cnic["start_date"])
    cnic["cn_pos_rate_total"] = pd.to_numeric(cnic["pos_rate_total"], errors="coerce")
    cnic["cn_pos_rate_recalc"] = np.where(
        pd.to_numeric(cnic["n_test_total"], errors="coerce") > 0,
        pd.to_numeric(cnic["n_pos_total"], errors="coerce")
        / pd.to_numeric(cnic["n_test_total"], errors="coerce")
        * 100,
        np.nan,
    )

    flu = pd.read_csv(flunet_path)
    flu["start_date"] = pd.to_datetime(flu["ISO_WEEKSTARTDATE"])
    flu["who_n_test_total"] = pd.to_numeric(flu["SPEC_PROCESSED_NB"], errors="coerce")
    flu["who_n_pos_total"] = pd.to_numeric(flu["INF_ALL"], errors="coerce").fillna(0)
    flu["who_pos_rate_total"] = np.where(
        flu["who_n_test_total"] > 0,
        flu["who_n_pos_total"] / flu["who_n_test_total"] * 100,
        np.nan,
    )

    merged = cnic[
        [
            "start_date",
            "year",
            "week",
            "cn_pos_rate_total",
            "cn_pos_rate_recalc",
            "n_test_total",
            "n_pos_total",
        ]
    ].merge(
        flu[
            [
                "start_date",
                "ISO_YEAR",
                "ISO_WEEK",
                "who_n_test_total",
                "who_n_pos_total",
                "who_pos_rate_total",
            ]
        ],
        on="start_date",
        how="inner",
    )

    valid = merged["cn_pos_rate_total"].notna() & merged["who_pos_rate_total"].notna()
    comp = merged.loc[valid].copy()

    cn_thr = comp["cn_pos_rate_total"].quantile(0.75)
    who_thr = comp["who_pos_rate_total"].quantile(0.75)
    comp["cn_high"] = (comp["cn_pos_rate_total"] >= cn_thr).astype(int)
    comp["who_high"] = (comp["who_pos_rate_total"] >= who_thr).astype(int)

    summary = pd.DataFrame(
        [
            {
                "n_overlap_weeks": int(len(comp)),
                "date_start": comp["start_date"].min().date().isoformat(),
                "date_end": comp["start_date"].max().date().isoformat(),
                "pearson_r": round(comp["cn_pos_rate_total"].corr(comp["who_pos_rate_total"]), 3),
                "spearman_rho": round(
                    comp["cn_pos_rate_total"].rank().corr(comp["who_pos_rate_total"].rank()),
                    3,
                ),
                "mae_pct_points": round(
                    (comp["cn_pos_rate_total"] - comp["who_pos_rate_total"]).abs().mean(),
                    3,
                ),
                "median_abs_diff_pct_points": round(
                    (comp["cn_pos_rate_total"] - comp["who_pos_rate_total"]).abs().median(),
                    3,
                ),
                "high_week_kappa": round(cohen_kappa_score(comp["who_high"], comp["cn_high"]), 3),
                "high_week_f1": round(f1_score(comp["who_high"], comp["cn_high"]), 3),
                "high_week_precision": round(precision_score(comp["who_high"], comp["cn_high"]), 3),
                "high_week_recall": round(recall_score(comp["who_high"], comp["cn_high"]), 3),
            }
        ]
    )

    comp["season_year"] = np.where(
        comp["start_date"].dt.month >= 10,
        comp["start_date"].dt.year,
        comp["start_date"].dt.year - 1,
    )
    peak_rows = []
    for season_year, frame in comp.groupby("season_year"):
        if len(frame) < 20:
            continue
        cn_peak_idx = frame["cn_pos_rate_total"].idxmax()
        who_peak_idx = frame["who_pos_rate_total"].idxmax()
        cn_peak = frame.loc[cn_peak_idx, "start_date"]
        who_peak = frame.loc[who_peak_idx, "start_date"]
        peak_rows.append(
            {
                "season": f"{season_year}-{season_year + 1}",
                "n_overlap_weeks": int(len(frame)),
                "cn_peak_week": cn_peak.date().isoformat(),
                "who_peak_week": who_peak.date().isoformat(),
                "abs_peak_diff_days": int(abs((cn_peak - who_peak).days)),
            }
        )
    peak_df = pd.DataFrame(peak_rows)

    tbl_dir = base / "outputs" / "tables"
    diag_dir = base / "diagnostics" / "external_corroboration"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(tbl_dir / "flunet_corroboration_summary.csv", index=False)
    peak_df.to_csv(tbl_dir / "flunet_peak_timing.csv", index=False)
    comp.to_csv(diag_dir / "flunet_corroboration_series.csv", index=False)
    print("FluNet corroboration outputs saved.")
    return summary, peak_df, comp


if __name__ == "__main__":
    base = Path(__file__).resolve().parent.parent
    build_external_corroboration(base)
